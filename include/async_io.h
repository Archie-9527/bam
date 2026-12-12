#ifndef BAM_ASYNC_IO_H
#define BAM_ASYNC_IO_H

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <async_io_device.cuh>

namespace bam_async {

struct ReaderOptions {
    uint32_t page_bytes = 4096;
    uint32_t cache_slots = 128;
    uint32_t cache_ways = 4;
    uint32_t request_count = 1024;
    SqMode sq_mode = SqMode::direct;
    uint32_t sq_batch = 32;
    uint64_t sq_wait_ns = 4000;
    uint32_t extra_batch = 1;
    uint64_t extra_wait_ns = 4000;
    bool sq_publish_profile = false;
    bool sq_publish_breakdown = false;
    uint32_t stage_stride = 0;
    uint32_t controller_extra_threshold = 0;
};

struct ReaderAudit {
    std::vector<QueueStats> queues;
    uint64_t live_requests = 0;
    uint64_t slot_references = 0;
    uint64_t held_cids = 0;
    bool protocol_error = false;
    bool device_drained = false;
    detail::SqPublishHistogram sq_publish_histogram{};
    detail::SqPublishBreakdown sq_publish_breakdown{};
};

// Owns a read-only cache and the async software state. The controller and its
// fresh QPs are dedicated to this reader. They must outlive it. Destroy the
// owner only after the application and both service roles have synchronized.
class PageReader {
public:
    PageReader(const Controller& controller, const std::vector<Range>& ranges,
               const ReaderOptions& options = {});
    PageReader(const PageReader&) = delete;
    PageReader& operator=(const PageReader&) = delete;

    DeviceReader device_view() const { return view_; }
    ReaderAudit audit() const;

private:
    DmaPtr data_, lists_;
    BufferPtr prps_, ranges_, slots_, sets_, requests_, control_, queues_, commands_, ready_times_;
    BufferPtr sq_publish_histograms_;
    BufferPtr sq_publish_breakdowns_;
    BufferPtr follow_up_entries_, controller_follow_up_;
    DeviceReader view_;
    size_t command_count_ = 0;
};

namespace detail {

inline void check_cuda(cudaError_t status, const char* operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

template <typename T>
inline BufferPtr upload(const std::vector<T>& values, uint32_t gpu)
{
    auto result = createBuffer(values.size() * sizeof(T), gpu);
    check_cuda(cudaMemcpy(result.get(), values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice),
               "Upload async I/O metadata");
    return result;
}

inline bool is_power_of_two(size_t value)
{
    return value && !(value & (value - 1));
}

inline uint64_t dma_address(const nvm_dma_t& dma, size_t offset)
{
    const size_t index = offset / dma.page_size;
    if (index >= dma.n_ioaddrs)
        throw std::runtime_error("Async page cache DMA mapping is shorter than its allocation");
    return dma.ioaddrs[index] + offset % dma.page_size;
}

}  // namespace detail

inline PageReader::PageReader(const Controller& controller, const std::vector<Range>& ranges,
                              const ReaderOptions& options)
{
    using namespace detail;
    const uint32_t gpu = controller.deviceId;
    const size_t mps = controller.ctrl->page_size;
    const size_t bytes = options.page_bytes;
    const size_t block_bytes = controller.ns.lba_data_size;
    if (!is_power_of_two(mps) || mps < 4096 || !is_power_of_two(bytes) ||
        !block_bytes || bytes % block_bytes || bytes / block_bytes > UINT16_MAX ||
        controller.ns.metadata_size ||
        (controller.info.max_data_size && bytes > controller.info.max_data_size))
        throw std::invalid_argument("Invalid async I/O page geometry for this controller or namespace");
    const size_t list_entries = bytes <= mps ? 0 : bytes / mps - 1;
    if (list_entries > mps / sizeof(uint64_t))
        throw std::invalid_argument("Async page size requires a chained PRP list");
    if (!options.cache_ways || !options.cache_slots || options.cache_slots % options.cache_ways ||
        !options.request_count || ranges.empty() || ranges.size() >= UINT32_MAX || !controller.n_qps ||
        (options.sq_mode != SqMode::direct && options.sq_mode != SqMode::dedicated) ||
        (options.sq_mode == SqMode::dedicated && (!options.sq_batch || !options.sq_wait_ns)))
        throw std::invalid_argument("Invalid async I/O cache or service configuration");
    if (!options.extra_batch || options.extra_batch > max_extra_batch ||
        ((options.extra_batch > 1 || options.controller_extra_threshold) && !options.extra_wait_ns))
        throw std::invalid_argument("Invalid async I/O follow-up READ batch configuration");
    const size_t blocks_per_page = bytes / block_bytes;
    for (const auto& range : ranges) {
        if (!range.page_count || range.first_lba >= controller.ns.size ||
            range.page_count > (controller.ns.size - range.first_lba) / blocks_per_page)
            throw std::invalid_argument("An async I/O range exceeds its namespace");
    }

    std::vector<Queue> queue_views(controller.n_qps);
    size_t timestamp_count = 0;
    for (uint32_t q = 0; q < controller.n_qps; ++q) {
        const auto& qp = *controller.h_qps[q];
        if (qp.sq.qs < 4 || qp.cq.qs < 2 || qp.sq.qs > 65536 || qp.cq.qs > 65536 ||
            !is_power_of_two(qp.sq.qs) || !is_power_of_two(qp.cq.qs))
            throw std::invalid_argument("Async I/O requires power-of-two queue depths with an SQ reserve");
        auto& queue = queue_views[q];
        queue.cid_count = std::min(qp.sq.qs, qp.cq.qs);
        queue.extra_head = queue.extra_tail = none;
        command_count_ += queue.cid_count;
        timestamp_count += qp.sq.qs;
    }

    constexpr size_t dma_granularity = 1u << 16;
    if (options.cache_slots > (std::numeric_limits<size_t>::max() - dma_granularity) / bytes)
        throw std::invalid_argument("Async page cache allocation overflows");
    data_ = createDma(controller.ctrl, NVM_PAGE_ALIGN(options.cache_slots * bytes, dma_granularity), gpu);
    if (data_->page_size != mps)
        throw std::runtime_error("Unexpected async page cache DMA page size");

    std::vector<Prp> prps(options.cache_slots);
    if (list_entries > 1) {
        const size_t list_bytes = options.cache_slots * mps;
        lists_ = createDma(controller.ctrl, NVM_PAGE_ALIGN(list_bytes, dma_granularity), gpu);
        if (lists_->page_size != mps)
            throw std::runtime_error("Unexpected async PRP list DMA page size");
        std::vector<uint64_t> entries(list_bytes / sizeof(uint64_t));
        for (size_t slot = 0; slot < prps.size(); ++slot) {
            prps[slot] = {dma_address(*data_, slot * bytes), dma_address(*lists_, slot * mps)};
            auto* list = entries.data() + slot * (mps / sizeof(uint64_t));
            for (size_t i = 0; i < list_entries; ++i)
                list[i] = dma_address(*data_, slot * bytes + (i + 1) * mps);
        }
        check_cuda(cudaMemcpy(lists_->vaddr, entries.data(), list_bytes, cudaMemcpyHostToDevice),
                   "Upload async PRP lists");
    } else {
        for (size_t slot = 0; slot < prps.size(); ++slot) {
            const size_t offset = slot * bytes;
            prps[slot] = {dma_address(*data_, offset),
                          list_entries ? dma_address(*data_, offset + mps) : 0};
        }
    }

    commands_ = createBuffer(command_count_ * sizeof(Command), gpu);
    if (options.controller_extra_threshold) {
        follow_up_entries_ = createBuffer(command_count_ * sizeof(FollowUpEntry), gpu);
        controller_follow_up_ = createBuffer(sizeof(ControllerFollowUp), gpu);
    }
    const bool profile_sq = options.sq_publish_profile || options.sq_publish_breakdown;
    bool timestamp_sq = options.sq_mode == SqMode::dedicated || profile_sq;
#ifdef BAM_IO_PROFILE
    timestamp_sq = true;
#endif
    if (timestamp_sq)
        ready_times_ = createBuffer(timestamp_count * sizeof(uint64_t), gpu);
    if (profile_sq)
        sq_publish_histograms_ = upload(std::vector<SqPublishHistogram>(controller.n_qps), gpu);
    if (options.sq_publish_breakdown)
        sq_publish_breakdowns_ = upload(std::vector<SqPublishBreakdown>(controller.n_qps), gpu);
    auto* cmd = static_cast<Command*>(commands_.get());
    auto* follow_up_entry = static_cast<FollowUpEntry*>(follow_up_entries_.get());
    auto* stamp = static_cast<uint64_t*>(ready_times_.get());
    auto* histograms = static_cast<SqPublishHistogram*>(sq_publish_histograms_.get());
    auto* breakdowns = static_cast<SqPublishBreakdown*>(sq_publish_breakdowns_.get());
    for (uint32_t q = 0; q < controller.n_qps; ++q) {
        queue_views[q].commands = cmd;
        cmd += queue_views[q].cid_count;
        if (follow_up_entry) {
            queue_views[q].follow_up_entries = follow_up_entry;
            follow_up_entry += queue_views[q].cid_count;
        }
        if (stamp) {
            queue_views[q].ready_times = stamp;
            stamp += controller.h_qps[q]->sq.qs;
        }
        if (histograms)
            queue_views[q].sq_publish_histogram = &histograms[q];
        if (breakdowns)
            queue_views[q].sq_publish_breakdown = &breakdowns[q];
    }

    prps_ = upload(prps, gpu);
    ranges_ = upload(ranges, gpu);
    queues_ = upload(queue_views, gpu);
    slots_ = createBuffer(options.cache_slots * sizeof(Slot), gpu);
    sets_ = createBuffer((options.cache_slots / options.cache_ways) * sizeof(Set), gpu);
    requests_ = createBuffer(options.request_count * sizeof(Request), gpu);
    control_ = createBuffer(sizeof(Control), gpu);
    view_.qps_ = controller.d_qps;
    view_.queues_ = static_cast<Queue*>(queues_.get());
    view_.sets_ = static_cast<Set*>(sets_.get());
    view_.slots_ = static_cast<Slot*>(slots_.get());
    view_.requests_ = static_cast<Request*>(requests_.get());
    view_.prps_ = static_cast<Prp*>(prps_.get());
    view_.ranges_ = static_cast<Range*>(ranges_.get());
    view_.data_ = static_cast<const uint8_t*>(data_->vaddr);
    view_.control_ = static_cast<Control*>(control_.get());
    view_.controller_follow_up_ = static_cast<ControllerFollowUp*>(controller_follow_up_.get());
    view_.queue_count_ = controller.n_qps;
    view_.range_count_ = uint32_t(ranges.size());
    view_.set_count_ = options.cache_slots / options.cache_ways;
    view_.ways_ = options.cache_ways;
    view_.request_count_ = options.request_count;
    view_.page_bytes_ = options.page_bytes;
    view_.blocks_per_page_ = uint32_t(blocks_per_page);
    view_.sq_mode_ = options.sq_mode;
    view_.sq_batch_ = options.sq_batch;
    view_.sq_wait_ns_ = options.sq_wait_ns;
    view_.extra_batch_ = options.extra_batch;
    view_.extra_wait_ns_ = options.extra_wait_ns;
    view_.controller_extra_threshold_ = options.controller_extra_threshold;
    view_.stage_stride_ = options.stage_stride;
}

inline ReaderAudit PageReader::audit() const
{
    using namespace detail;
    ReaderAudit result;
    std::vector<Queue> queues(view_.queue_count_);
    std::vector<Slot> slots(size_t(view_.set_count_) * view_.ways_);
    std::vector<Request> requests(view_.request_count_);
    std::vector<Command> commands(command_count_);
    Control control{};
    check_cuda(cudaMemcpy(queues.data(), queues_.get(), queues.size() * sizeof(Queue), cudaMemcpyDeviceToHost),
               "Read async queue statistics");
    check_cuda(cudaMemcpy(slots.data(), slots_.get(), slots.size() * sizeof(Slot), cudaMemcpyDeviceToHost),
               "Audit async cache references");
    check_cuda(cudaMemcpy(requests.data(), requests_.get(), requests.size() * sizeof(Request), cudaMemcpyDeviceToHost),
               "Audit async request records");
    check_cuda(cudaMemcpy(commands.data(), commands_.get(), commands.size() * sizeof(Command), cudaMemcpyDeviceToHost),
               "Audit async CIDs");
    check_cuda(cudaMemcpy(&control, control_.get(), sizeof(control), cudaMemcpyDeviceToHost),
               "Read async controller state");
    for (auto& queue : queues) {
        queue.stats.sqe_copy.samples = queue.stats.sqe_construct.samples;
        result.queues.push_back(queue.stats);
    }
    if (sq_publish_histograms_) {
        std::vector<SqPublishHistogram> histograms(queues.size());
        check_cuda(cudaMemcpy(histograms.data(), sq_publish_histograms_.get(),
                              histograms.size() * sizeof(SqPublishHistogram), cudaMemcpyDeviceToHost),
                   "Read SQ publish delay histograms");
        for (const auto& histogram : histograms)
            for (unsigned i = 0; i < sq_publish_delay_buckets; ++i)
                result.sq_publish_histogram.counts[i] += histogram.counts[i];
    }
    if (sq_publish_breakdowns_) {
        std::vector<SqPublishBreakdown> breakdowns(queues.size());
        check_cuda(cudaMemcpy(breakdowns.data(), sq_publish_breakdowns_.get(),
                              breakdowns.size() * sizeof(SqPublishBreakdown), cudaMemcpyDeviceToHost),
                   "Read SQ publish delay breakdowns");
        auto& total = result.sq_publish_breakdown;
        for (const auto& split : breakdowns) {
            total.predecessor_ns += split.predecessor_ns;
            total.publisher_ns += split.publisher_ns;
            total.predecessor_samples += split.predecessor_samples;
            for (unsigned i = 0; i < sq_publish_delay_buckets; ++i) {
                total.predecessor.counts[i] += split.predecessor.counts[i];
                total.publisher.counts[i] += split.publisher.counts[i];
            }
        }
    }
    for (const auto& slot : slots)
        result.slot_references += slot.refs;
    for (const auto& request : requests)
        result.live_requests += (request.tag & 3u) != request_free;
    for (const auto& command : commands)
        result.held_cids += command.state != command_free;
    result.protocol_error = control.protocol_error != 0;
    result.device_drained = control.device_drained != 0;
    return result;
}

}  // namespace bam_async

#endif
