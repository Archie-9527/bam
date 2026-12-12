#ifndef BAM_ASYNC_IO_DEVICE_CUH
#define BAM_ASYNC_IO_DEVICE_CUH

#include <cuda_runtime.h>
#include <cuda/atomic>
#include <cstring>
#include <bam_io_profile.h>
#include <ctrl.h>
#include <nvm_cmd.h>
#include <nvm_cqe.h>

namespace bam_async {

using RangeId = uint32_t;
using PageNo = uint64_t;

struct Range {
    uint64_t first_lba;
    uint64_t page_count;
};

enum class ReadStatus : uint8_t { Success, Pending, Busy, Failed, InvalidHandle };
enum class SqMode : uint8_t { direct, dedicated };
constexpr uint32_t max_extra_batch = 64;

struct ReadHandle {
    uint32_t request_index = UINT32_MAX;
    uint64_t generation = 0;
};

struct ReadResult {
    ReadStatus status;
    ReadHandle handle{};
};

struct SqLockStats {
    uint64_t attempts;
    uint64_t failures;
};

struct StageTiming {
    uint64_t samples;
    uint64_t ns;

    __host__ __device__ void add(uint64_t elapsed) { ++samples; ns += elapsed; }
    __host__ __device__ void merge(const StageTiming& other) { samples += other.samples; ns += other.ns; }
};

struct QueueStats {
    uint64_t main_cqes;
    uint64_t extra_cqes;
    uint64_t extra_covered;
    uint64_t device_errors;
    uint64_t sq_slots_reclaimed;
    uint64_t sq_published;
    uint64_t sq_doorbells;
    uint64_t cq_doorbells;
    uint64_t phase_checks;
    uint64_t phase_misses;
    uint64_t sq_ready_wait_ns;
    uint64_t sq_ready_wait_max_ns;
    uint32_t live_loads;
    uint32_t peak_loads;
    uint32_t cancelled_loads;
    uint32_t max_extra_covered;
    StageTiming sqe_construct, sqe_copy, sq_publish, sq_mmio, cq_busy, cq_empty, cq_mmio;
    uint64_t cq_sampled_cqes;
};

namespace detail {

template <typename T>
using Atomic = cuda::atomic_ref<T, cuda::thread_scope_device>;

using cuda::std::memory_order_acq_rel;
using cuda::std::memory_order_acquire;
using cuda::std::memory_order_relaxed;
using cuda::std::memory_order_release;

constexpr uint32_t none = UINT32_MAX;
constexpr uint32_t admission_closed = 1u << 31;
constexpr unsigned reserve_attempts = 8;
constexpr unsigned cq_budget = 16;
constexpr uint32_t sq_publish_sample_stride = 64;
constexpr unsigned sq_publish_delay_buckets = 8 * (64 - 6);

struct SqPublishHistogram {
    uint64_t counts[sq_publish_delay_buckets];
};

struct SqPublishBreakdown {
    SqPublishHistogram predecessor;
    SqPublishHistogram publisher;
    uint64_t prefix_ready_ns;
    uint64_t predecessor_ns;
    uint64_t publisher_ns;
    uint64_t predecessor_samples;
};

// 16 ns buckets below 128 ns, then eight buckets per power of two.
__device__ inline unsigned sq_publish_delay_bucket(uint64_t ns)
{
    if (ns < 128)
        return unsigned(ns >> 4);
    const unsigned exponent = 63 - __clzll(ns);
    return 8 * (exponent - 6) + unsigned((ns >> (exponent - 3)) & 7u);
}

enum SlotState : uint32_t { slot_empty, slot_loading, slot_readable, slot_failed };
enum CommandState : uint32_t { command_free, command_reserved, command_main, command_deferred, command_extra };
enum RequestState : uint64_t { request_free, request_reserved, request_live, request_claimed };

struct Slot {
    PageNo page;
    RangeId range;
    uint32_t generation;
    uint32_t state;
    uint32_t refs;
    uint16_t nvme_status;
};

struct Set {
    uint32_t lock;
    uint32_t victim;
};

struct Request {
    uint64_t tag;
    void* dst;
    uint32_t slot;
};

struct Command {
    uint32_t state;
    uint32_t slot;
    uint32_t generation;
    uint32_t next;
    uint64_t lba;
};

struct Prp {
    uint64_t first;
    uint64_t second;
};

struct FollowUpEntry {
    uint64_t sequence;
    uint64_t ready_ns;
};

struct ControllerFollowUp {
    uint64_t observed;
    uint64_t covered;
    uint64_t cutoff;
    uint32_t in_flight;
    uint32_t failed_status;
};

struct Queue {
    Command* commands;
    FollowUpEntry* follow_up_entries;
    uint64_t* ready_times;
    SqPublishHistogram* sq_publish_histogram;
    SqPublishBreakdown* sq_publish_breakdown;
    uint64_t extra_since_ns;
    uint32_t cid_count;
    uint32_t cid_cursor;
    uint32_t extra_head;
    uint32_t extra_tail;
    uint32_t extra_pending;
    QueueStats stats;
};

struct Control {
    uint32_t admission;
    uint32_t request_cursor;
    uint32_t protocol_error;
    uint32_t device_drained;
};

__device__ inline void ring(volatile uint32_t* doorbell, uint32_t value)
{
    asm volatile("st.mmio.relaxed.sys.global.u32 [%0], %1;"
                 :: "l"(doorbell), "r"(value) : "memory");
}

__device__ inline bool controller_has_drained(const QueuePair& qp)
{
    if (!qp.cq.controller_status)
        return false;
    uint32_t value;
    asm volatile("ld.mmio.relaxed.sys.global.u32 %0, [%1];"
                 : "=r"(value) : "l"(qp.cq.controller_status) : "memory");
    return (value & 1u) == 0;
}

// A ticket is taken only after every other fallible reservation. Its writer
// must fill the SQE and mark it ready, even if admission closes concurrently.
__device__ inline bool reserve_sq(nvm_queue_t& sq, bool extra, uint32_t& ticket)
{
    ticket = sq.in_ticket.load(memory_order_relaxed);
    const uint32_t head = sq.head.load(memory_order_acquire);
    const uint32_t limit = sq.qs_minus_1 - static_cast<uint32_t>(!extra);
    return ticket - head < limit &&
           sq.in_ticket.compare_exchange_strong(ticket, ticket + 1, memory_order_relaxed);
}

__device__ inline void unlock(uint32_t& lock)
{
    Atomic<uint32_t>(lock).store(0, memory_order_release);
}

__device__ inline uint64_t request_tag(uint64_t generation, RequestState state)
{
    return (generation << 2) | state;
}

__device__ inline uint32_t page_hash(RangeId range, PageNo page)
{
    // Mix the high page bits and the range into the same cache set and QP key.
    uint32_t key = uint32_t(page) ^ uint32_t(page >> 32) ^ (range * 0x9e3779b9u);
    key ^= key >> 16;
    key *= 0x7feb352du;
    key ^= key >> 15;
    key *= 0x846ca68bu;
    return key ^ (key >> 16);
}

}  // namespace detail

class PageReader;

// Copy this view into the GPU application kernel. The owner outlives the
// kernel and every handle. SQ/CQ roles are permanently assigned per QP.
class DeviceReader {
public:
    __device__ ReadResult async_read_page(RangeId range, PageNo page, void* dst,
                                          size_t dst_capacity, SqLockStats* sq_lock_stats = nullptr) const;
    __device__ ReadStatus check_and_load_page(ReadHandle handle,
                                            uint16_t* nvme_status = nullptr) const;

    __device__ void stop_accepting() const;
    __device__ bool accepting() const;
    __device__ void run_cq(uint32_t qp_index) const;
    __device__ void run_sq(uint32_t qp_index) const;

    __host__ __device__ uint32_t queue_count() const { return queue_count_; }
    __host__ __device__ uint32_t page_bytes() const { return page_bytes_; }

private:
    friend class PageReader;

    QueuePair* qps_{};
    detail::Queue* queues_{};
    detail::Set* sets_{};
    detail::Slot* slots_{};
    detail::Request* requests_{};
    const detail::Prp* prps_{};
    const Range* ranges_{};
    const uint8_t* data_{};
    detail::Control* control_{};
    detail::ControllerFollowUp* controller_follow_up_{};
    uint32_t queue_count_{};
    uint32_t range_count_{};
    uint32_t set_count_{};
    uint32_t ways_{};
    uint32_t request_count_{};
    uint32_t page_bytes_{};
    uint32_t blocks_per_page_{};
    SqMode sq_mode_{};
    uint32_t sq_batch_{};
    uint64_t sq_wait_ns_{};
    uint32_t extra_batch_ = 1;
    uint64_t extra_wait_ns_{};
    uint32_t controller_extra_threshold_{};
    uint32_t stage_stride_{};

    __device__ ReadResult submit(RangeId range, PageNo page, void* dst, SqLockStats* sq_lock_stats) const;
    __device__ ReadHandle reserve_request() const;
    __device__ void release_request(ReadHandle handle) const;
    __device__ void activate_request(ReadHandle handle, uint32_t slot, void* dst) const;
    __device__ void copy_page(uint32_t slot, void* dst) const;
    __device__ uint32_t reserve_cid(detail::Queue& queue) const;
    __device__ void write_sqe(uint32_t q, uint32_t ticket, uint32_t cid, bool extra) const;
    __device__ bool publish(uint32_t q, SqLockStats* sq_lock_stats = nullptr, bool time = false) const;
    __device__ void record_sq_publish(uint32_t q, uint32_t tail, uint32_t count) const;
    __device__ bool consume_cq(uint32_t q, bool time) const;
    __device__ bool submit_extra(uint32_t q) const;
    __device__ bool submit_controller_extra(uint32_t q) const;
    __device__ bool retire_controller_extra(detail::Queue& queue) const;
    __device__ void complete_controller_extra(detail::Queue& queue, uint16_t status) const;
    __device__ void finish(detail::Queue& queue, uint32_t cid, bool success, uint16_t status) const;
    __device__ void finish_extra(detail::Queue& queue, uint32_t cid, uint16_t status) const;
    __device__ bool admission_drained() const;
    __device__ void protocol_failure() const;
    __device__ void cancel_drained_queue(uint32_t q) const;
};

__device__ inline void DeviceReader::stop_accepting() const
{
    using namespace detail;
    Atomic<uint32_t>(control_->admission).fetch_or(admission_closed, memory_order_acq_rel);
}

__device__ inline bool DeviceReader::accepting() const
{
    using namespace detail;
    return !(Atomic<uint32_t>(control_->admission).load(memory_order_acquire) & admission_closed);
}

__device__ inline bool DeviceReader::admission_drained() const
{
    using namespace detail;
    return Atomic<uint32_t>(control_->admission).load(memory_order_acquire) == admission_closed;
}

__device__ inline ReadHandle DeviceReader::reserve_request() const
{
    using namespace detail;
    const uint32_t first = Atomic<uint32_t>(control_->request_cursor).fetch_add(1, memory_order_relaxed);
    for (uint32_t i = 0; i < reserve_attempts && i < request_count_; ++i) {
        const uint32_t index = (first + i) % request_count_;
        Atomic<uint64_t> tag(requests_[index].tag);
        uint64_t old = tag.load(memory_order_relaxed);
        if ((old & 3u) != request_free || (old >> 2) == (UINT64_MAX >> 2))
            continue;
        const uint64_t generation = (old >> 2) + 1;
        if (tag.compare_exchange_strong(old, request_tag(generation, request_reserved), memory_order_acquire,
                                        memory_order_relaxed))
            return {index, generation};
    }
    return {};
}

__device__ inline void DeviceReader::release_request(ReadHandle handle) const
{
    using namespace detail;
    Atomic<uint64_t>(requests_[handle.request_index].tag)
        .store(request_tag(handle.generation, request_free), memory_order_release);
}

__device__ inline void DeviceReader::activate_request(ReadHandle handle, uint32_t slot, void* dst) const
{
    using namespace detail;
    auto& request = requests_[handle.request_index];
    request.slot = slot;
    request.dst = dst;
    Atomic<uint64_t>(request.tag).store(request_tag(handle.generation, request_live), memory_order_release);
}

__device__ inline uint32_t DeviceReader::reserve_cid(detail::Queue& queue) const
{
    using namespace detail;
    const uint32_t first = Atomic<uint32_t>(queue.cid_cursor).fetch_add(1, memory_order_relaxed);
    for (uint32_t i = 0; i < reserve_attempts && i < queue.cid_count; ++i) {
        const uint32_t cid = (first + i) & (queue.cid_count - 1);
        uint32_t free = command_free;
        if (Atomic<uint32_t>(queue.commands[cid].state)
                .compare_exchange_strong(free, command_reserved, memory_order_acquire, memory_order_relaxed))
            return cid;
    }
    return none;
}

__device__ inline void DeviceReader::copy_page(uint32_t slot, void* dst) const
{
    const auto* src = data_ + size_t(slot) * page_bytes_;
    memcpy(dst, src, page_bytes_);
}

__device__ inline ReadResult DeviceReader::async_read_page(RangeId range, PageNo page, void* dst,
                                                         size_t dst_capacity, SqLockStats* sq_lock_stats) const
{
    using namespace detail;
    if (!dst || dst_capacity < page_bytes_ || range >= range_count_ || page >= ranges_[range].page_count)
        return {ReadStatus::Failed};

    Atomic<uint32_t> admission(control_->admission);
    const uint32_t active = admission.fetch_add(1, memory_order_acquire);
    const auto result = (active & admission_closed) ? ReadResult{ReadStatus::Failed}
                                                   : submit(range, page, dst, sq_lock_stats);
    admission.fetch_sub(1, memory_order_release);
    return result;
}

__device__ inline ReadResult DeviceReader::submit(RangeId range, PageNo page, void* dst,
                                                SqLockStats* sq_lock_stats) const
{
    using namespace detail;
    const uint32_t hash = page_hash(range, page);
    const uint32_t set_index = hash % set_count_;
    auto& set = sets_[set_index];
    uint32_t unlocked = 0;
    if (!Atomic<uint32_t>(set.lock).compare_exchange_strong(unlocked, 1, memory_order_acquire,
                                                          memory_order_relaxed))
        return {ReadStatus::Busy};

    uint32_t hit = none;
    uint32_t victim = none;
    uint32_t free_slot = none;
    uint32_t hit_state = slot_empty;
    for (uint32_t i = 0; i < ways_; ++i) {
        const uint32_t slot_index = set_index * ways_ + (set.victim + i) % ways_;
        auto& slot = slots_[slot_index];
        const uint32_t state = Atomic<uint32_t>(slot.state).load(memory_order_acquire);
        if ((state == slot_loading || state == slot_readable) && slot.range == range && slot.page == page) {
            hit = slot_index;
            hit_state = state;
            break;
        }
        if (state == slot_loading || Atomic<uint32_t>(slot.refs).load(memory_order_acquire))
            continue;
        if (state != slot_readable && free_slot == none)
            free_slot = slot_index;
        else if (victim == none)
            victim = slot_index;
    }
    if (free_slot != none)
        victim = free_slot;

    if (hit_state == slot_readable) {
        Atomic<uint32_t> refs(slots_[hit].refs);
        refs.fetch_add(1, memory_order_relaxed);
        unlock(set.lock);
        copy_page(hit, dst);
        refs.fetch_sub(1, memory_order_release);
        return {ReadStatus::Success};
    }
    if (hit == none && victim == none) {
        unlock(set.lock);
        return {ReadStatus::Busy};
    }
    const auto handle = reserve_request();
    if (!handle.generation) {
        unlock(set.lock);
        return {ReadStatus::Busy};
    }
    if (hit != none) {
        Atomic<uint32_t>(slots_[hit].refs).fetch_add(1, memory_order_relaxed);
        activate_request(handle, hit, dst);
        unlock(set.lock);
        return {ReadStatus::Pending, handle};
    }

    const uint32_t q = (hash ^ (hash >> 16)) % queue_count_;
    auto& queue = queues_[q];
    const uint32_t cid = reserve_cid(queue);
    uint32_t ticket;
    if (cid == none || !reserve_sq(qps_[q].sq, false, ticket)) {
        if (cid != none)
            Atomic<uint32_t>(queue.commands[cid].state).store(command_free, memory_order_release);
        release_request(handle);
        unlock(set.lock);
        return {ReadStatus::Busy};
    }

    auto& slot = slots_[victim];
    slot.range = range;
    slot.page = page;
    ++slot.generation;
    Atomic<uint32_t>(slot.refs).store(1, memory_order_relaxed);
    auto& command = queue.commands[cid];
    command.slot = victim;
    command.generation = slot.generation;
    command.lba = ranges_[range].first_lba + page * blocks_per_page_;
    command.next = none;

    const uint32_t live = Atomic<uint32_t>(queue.stats.live_loads).fetch_add(1, memory_order_relaxed) + 1;
    Atomic<uint32_t>(slot.state).store(slot_loading, memory_order_release);
    activate_request(handle, victim, dst);
    set.victim = (victim % ways_ + 1) % ways_;
    unlock(set.lock);

    Atomic<uint32_t> peak(queue.stats.peak_loads);
    uint32_t old = peak.load(memory_order_relaxed);
    while (old < live && !peak.compare_exchange_strong(old, live, memory_order_relaxed)) {
    }
    write_sqe(q, ticket, cid, false);
    if (sq_mode_ == SqMode::direct)
        publish(q, sq_lock_stats);
    return {ReadStatus::Pending, handle};
}

__device__ inline ReadStatus DeviceReader::check_and_load_page(ReadHandle handle,
                                                              uint16_t* nvme_status) const
{
    using namespace detail;
    if (!handle.generation || handle.generation > (UINT64_MAX >> 2) ||
        handle.request_index >= request_count_)
        return ReadStatus::InvalidHandle;

    const uint64_t live = request_tag(handle.generation, request_live);
    const uint64_t claimed = request_tag(handle.generation, request_claimed);
    auto& request = requests_[handle.request_index];
    Atomic<uint64_t> tag(request.tag);
    uint64_t old = live;
    if (!tag.compare_exchange_strong(old, claimed, memory_order_acquire, memory_order_relaxed))
        return old == claimed ? ReadStatus::Pending : ReadStatus::InvalidHandle;

    auto& slot = slots_[request.slot];
    const uint32_t state = Atomic<uint32_t>(slot.state).load(memory_order_acquire);
    if (state == slot_loading) {
        tag.store(live, memory_order_release);
        return ReadStatus::Pending;
    }
    if (nvme_status)
        *nvme_status = slot.nvme_status;
    if (state == slot_readable)
        copy_page(request.slot, request.dst);
    Atomic<uint32_t>(slot.refs).fetch_sub(1, memory_order_release);
    release_request(handle);
    return state == slot_readable ? ReadStatus::Success : ReadStatus::Failed;
}

__device__ inline void DeviceReader::write_sqe(uint32_t q, uint32_t ticket, uint32_t cid, bool extra) const
{
    using namespace detail;
    auto& qp = qps_[q];
    auto& queue = queues_[q];
    auto& command = queue.commands[cid];
    const auto prp = prps_[command.slot];
    const uint32_t pos = ticket & qp.sq.qs_minus_1;
    const bool time = !extra && stage_stride_ && ticket % stage_stride_ == q % stage_stride_;
    const uint64_t build_begin = time ? bam_io_timestamp() : 0;
    nvm_cmd_t entry{};
    nvm_cmd_header(&entry, uint16_t(cid), NVM_IO_READ, qp.nvmNamespace);
    nvm_cmd_data_ptr(&entry, prp.first, extra ? 0 : prp.second);
    nvm_cmd_rw_blks(&entry, command.lba, uint16_t(extra ? 1 : blocks_per_page_));
    const uint64_t build_end = time ? bam_io_timestamp() : 0;
    Atomic<uint32_t>(command.state).store(extra ? command_extra : command_main, memory_order_release);
    auto* sqe = static_cast<volatile nvm_cmd_t*>(qp.sq.vaddr) + pos;
    const uint64_t copy_begin = time ? bam_io_timestamp() : 0;
#pragma unroll
    for (uint32_t i = 0; i < 16; ++i)
        sqe->dword[i] = entry.dword[i];
    const uint64_t copy_end = time ? bam_io_timestamp() : 0;

    // A different lane may ring the doorbell. Publish DMA bytes before the ready mark.
    __threadfence_system();
    bool timestamp = sq_mode_ == SqMode::dedicated || queue.sq_publish_breakdown ||
                     (queue.sq_publish_histogram && ((ticket ^ q) & (sq_publish_sample_stride - 1)) == 0);
#ifdef BAM_IO_PROFILE
    timestamp = true;
#endif
    if (timestamp)
        queue.ready_times[pos] = bam_io_timestamp();
    qp.sq.tail_mark[pos].val.store(1, memory_order_release);
    if (time) {
        Atomic<uint64_t>(queue.stats.sqe_construct.samples).fetch_add(1, memory_order_relaxed);
        Atomic<uint64_t>(queue.stats.sqe_construct.ns).fetch_add(build_end - build_begin, memory_order_relaxed);
        Atomic<uint64_t>(queue.stats.sqe_copy.ns).fetch_add(copy_end - copy_begin, memory_order_relaxed);
    }
}

__device__ inline void DeviceReader::record_sq_publish(uint32_t q, uint32_t tail, uint32_t count) const
{
    using namespace detail;
    auto& queue = queues_[q];
    const uint32_t mask = qps_[q].sq.qs_minus_1;
    uint32_t sample = (q - tail) & (sq_publish_sample_stride - 1);
    // Snapshot before the doorbell allows the device to reclaim these slots.
    const uint64_t stamp = bam_io_timestamp();
    auto& total = *queue.sq_publish_histogram;
    if (auto* split = queue.sq_publish_breakdown) {
        uint64_t ready_prefix = split->prefix_ready_ns;
        for (uint32_t i = 0; i < count; ++i) {
            const uint64_t ready = queue.ready_times[(tail + i) & mask];
            // Include predecessors from earlier doorbells and keep the maximum in ticket order.
            if (ready > ready_prefix)
                ready_prefix = ready;
            if (i == sample) {
                const uint64_t predecessor = ready_prefix - ready;
                const uint64_t publisher = stamp - ready_prefix;
                ++total.counts[sq_publish_delay_bucket(stamp - ready)];
                ++split->predecessor.counts[sq_publish_delay_bucket(predecessor)];
                ++split->publisher.counts[sq_publish_delay_bucket(publisher)];
                split->predecessor_ns += predecessor;
                split->publisher_ns += publisher;
                split->predecessor_samples += predecessor != 0;
                sample += sq_publish_sample_stride;
            }
        }
        split->prefix_ready_ns = ready_prefix;
    } else {
        for (; sample < count; sample += sq_publish_sample_stride) {
            const uint64_t ready = queue.ready_times[(tail + sample) & mask];
            ++total.counts[sq_publish_delay_bucket(stamp - ready)];
        }
    }
}

__device__ inline bool DeviceReader::publish(uint32_t q, SqLockStats* sq_lock_stats, bool time) const
{
    using namespace detail;
    auto& sq = qps_[q].sq;
    auto& queue = queues_[q];
    if (Atomic<uint32_t>(control_->protocol_error).load(memory_order_relaxed) ||
        Atomic<uint32_t>(control_->device_drained).load(memory_order_acquire))
        return false;

    uint32_t unlocked = 0;
    const bool acquired = sq.tail_lock.compare_exchange_strong(unlocked, 1, memory_order_acquire,
                                                               memory_order_relaxed);
    if (sq_lock_stats) {
        ++sq_lock_stats->attempts;
        sq_lock_stats->failures += !acquired;
    }
    if (!acquired)
        return false;
    const uint64_t began = time ? bam_io_timestamp() : 0;
    const uint32_t tail = sq.tail.load(memory_order_relaxed);
    uint32_t count = 0;
    while (count < sq.qs_minus_1 &&
           sq.tail_mark[(tail + count) & sq.qs_minus_1].val.load(memory_order_acquire))
        ++count;

    uint64_t now = 0;
    bool flush = count != 0;
    if (flush && sq_mode_ == SqMode::dedicated && count < sq_batch_ && accepting()) {
        now = bam_io_timestamp();
        flush = now - queue.ready_times[tail & sq.qs_minus_1] >= sq_wait_ns_;
    }
    if (flush) {
#ifdef BAM_IO_PROFILE
        now = bam_io_timestamp();
#endif
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t pos = (tail + i) & sq.qs_minus_1;
#ifdef BAM_IO_PROFILE
            const uint64_t elapsed = now - queue.ready_times[pos];
            queue.stats.sq_ready_wait_ns += elapsed;
            if (elapsed > queue.stats.sq_ready_wait_max_ns)
                queue.stats.sq_ready_wait_max_ns = elapsed;
#endif
            sq.tail_mark[pos].val.store(0, memory_order_relaxed);
        }
        // CQ may see the completion as soon as the MMIO write reaches the controller.
        sq.tail.store(tail + count, memory_order_release);
        __threadfence_system();
        const uint32_t first_sample = (q - tail) & (sq_publish_sample_stride - 1);
        if (queue.sq_publish_breakdown || (queue.sq_publish_histogram && first_sample < count))
            record_sq_publish(q, tail, count);
        const uint32_t doorbell = (tail + count) & sq.qs_minus_1;
        if (time) {
            const auto stamp = bam_io_timed_doorbell(sq.db, doorbell);
            queue.stats.sq_publish.add(stamp.before_ns - began);
            queue.stats.sq_mmio.add(stamp.after_ns - stamp.before_ns);
        } else {
            ring(sq.db, doorbell);
        }
        queue.stats.sq_published += count;
        ++queue.stats.sq_doorbells;
    }
    sq.tail_lock.store(0, memory_order_release);
    return flush;
}

__device__ inline void DeviceReader::protocol_failure() const
{
    using namespace detail;
    stop_accepting();
    Atomic<uint32_t>(control_->protocol_error).store(1, memory_order_release);
}

__device__ inline void DeviceReader::finish(detail::Queue& queue, uint32_t cid,
                                           bool success, uint16_t status) const
{
    using namespace detail;
    auto& command = queue.commands[cid];
    auto& slot = slots_[command.slot];
    slot.nvme_status = status;
    Atomic<uint32_t>(command.state).store(command_free, memory_order_release);
    Atomic<uint32_t>(slot.state).store(success ? slot_readable : slot_failed, memory_order_release);
    Atomic<uint32_t>(queue.stats.live_loads).fetch_sub(1, memory_order_release);
}

__device__ inline void DeviceReader::finish_extra(detail::Queue& queue, uint32_t cid,
                                                 uint16_t status) const
{
    using namespace detail;
    uint32_t covered = 0;
    do {
        // The CID can be reused as soon as finish releases it.
        const uint32_t next = queue.commands[cid].next;
        finish(queue, cid, status == 0, status);
        cid = next;
        ++covered;
    } while (cid != none);
    queue.stats.extra_covered += covered;
    if (covered > queue.stats.max_extra_covered)
        queue.stats.max_extra_covered = covered;
}

__device__ inline bool DeviceReader::consume_cq(uint32_t q, bool time) const
{
    using namespace detail;
    auto& qp = qps_[q];
    auto& queue = queues_[q];
    auto& cq = qp.cq;
    auto& sq = qp.sq;
    const auto* entries = static_cast<const volatile nvm_cpl_t*>(cq.vaddr);
    const uint32_t start = cq.head.load(memory_order_relaxed);
    uint32_t head = start;
    uint32_t first_observed = none;
    uint32_t observed_count = 0;
    const uint64_t began = time ? bam_io_timestamp() : 0;
    for (uint32_t i = 0; i < cq_budget && i < cq.qs_minus_1; ++i) {
        const auto& entry = entries[head & cq.qs_minus_1];
        const uint32_t dw3 = entry.dword[3];
#ifdef BAM_IO_PROFILE
        ++queue.stats.phase_checks;
#endif
        if (!bam_nvme::phase_matches(dw3, head, cq.qs_log2)) {
#ifdef BAM_IO_PROFILE
            ++queue.stats.phase_misses;
#endif
            break;
        }
        const uint32_t dw2 = entry.dword[2];
        const auto cqe = bam_nvme::decode_completion(dw2, dw3);
        const uint32_t sq_head = sq.head.load(memory_order_relaxed);
        const uint32_t advance = bam_nvme::sq_head_distance(sq_head, cqe.sqhd, sq.qs_minus_1);
        if (cqe.sqid != qp.qp_id || cqe.cid >= queue.cid_count || cqe.sqhd >= sq.qs ||
            advance > sq.tail.load(memory_order_acquire) - sq_head) {
            printf("Invalid async CQE qp=%u head=%u dw2=%08x dw3=%08x\n", q, head, dw2, dw3);
            protocol_failure();
            break;
        }
        auto& command = queue.commands[cqe.cid];
        const uint32_t state = Atomic<uint32_t>(command.state).load(memory_order_acquire);
        if ((state != command_main && state != command_extra) || command.slot >= set_count_ * ways_ ||
            slots_[command.slot].generation != command.generation) {
            printf("Async CQE has no live command qp=%u cid=%u state=%u\n", q, unsigned(cqe.cid), state);
            protocol_failure();
            break;
        }

        sq.head.store(sq_head + advance, memory_order_release);
        queue.stats.sq_slots_reclaimed += advance;
        ++head;
        if (cqe.status)
            ++queue.stats.device_errors;

        if (state == command_extra) {
            ++queue.stats.extra_cqes;
            if (controller_follow_up_)
                complete_controller_extra(queue, cqe.status);
            else
                finish_extra(queue, cqe.cid, cqe.status);
            continue;
        }
        ++queue.stats.main_cqes;
        if (cqe.status) {
            finish(queue, cqe.cid, false, cqe.status);
            continue;
        }

        // Keep the CID and DMA target until a follow-up covers this main READ.
        command.next = none;
        if (queue.extra_pending == 0) {
            queue.extra_head = cqe.cid;
            if (!controller_follow_up_ && extra_batch_ > 1)
                queue.extra_since_ns = bam_io_timestamp();
        } else {
            queue.commands[queue.extra_tail].next = cqe.cid;
        }
        queue.extra_tail = cqe.cid;
        ++queue.extra_pending;
        Atomic<uint32_t>(command.state).store(command_deferred, memory_order_relaxed);
        if (controller_follow_up_) {
            if (!observed_count)
                first_observed = cqe.cid;
            ++observed_count;
        }
    }
    if (observed_count) {
        const uint64_t ready_ns = bam_io_timestamp();
        // Assign one contiguous sequence range per CQ poll. Only this CQ lane
        // reads the entries, so it can write their sequences after announcing
        // that it has observed all the main CQEs in this poll.
        uint64_t sequence = Atomic<uint64_t>(controller_follow_up_->observed)
                                .fetch_add(observed_count, memory_order_acq_rel);
        for (uint32_t cid = first_observed; cid != none; cid = queue.commands[cid].next)
            queue.follow_up_entries[cid] = {++sequence, ready_ns};
    }
    if (head == start) {
        if (time)
            queue.stats.cq_empty.add(bam_io_timestamp() - began);
        return false;
    }
    const uint32_t doorbell = head & cq.qs_minus_1;
    if (time) {
        const auto stamp = bam_io_timed_doorbell(cq.db, doorbell);
        queue.stats.cq_busy.add(stamp.before_ns - began);
        queue.stats.cq_mmio.add(stamp.after_ns - stamp.before_ns);
        queue.stats.cq_sampled_cqes += head - start;
    } else {
        ring(cq.db, doorbell);
    }
    cq.head.store(head, memory_order_release);
    ++queue.stats.cq_doorbells;
    return true;
}

__device__ inline bool DeviceReader::submit_extra(uint32_t q) const
{
    using namespace detail;
    auto& queue = queues_[q];
    bool progress = false;
    for (unsigned i = 0; i < cq_budget && queue.extra_pending; ++i) {
        const uint32_t count = queue.extra_pending;
        if (count < extra_batch_ && accepting() &&
            bam_io_timestamp() - queue.extra_since_ns < extra_wait_ns_)
            break;
        uint32_t ticket;
        if (!reserve_sq(qps_[q].sq, true, ticket))
            break;

        // Detach exactly the successful main CQEs covered by this follow-up.
        // CQEs observed after its submission will belong to a later batch.
        const uint32_t cid = queue.extra_head;
        uint32_t last = cid;
        const uint32_t batch = count < extra_batch_ ? count : extra_batch_;
        for (uint32_t i = 1; i < batch; ++i)
            last = queue.commands[last].next;
        queue.extra_head = queue.commands[last].next;
        queue.commands[last].next = none;
        queue.extra_pending -= batch;
        if (queue.extra_head == none)
            queue.extra_tail = none;
        // Retaining the original timestamp for a remainder can only flush it sooner.
        write_sqe(q, ticket, cid, true);
        progress = true;
    }
    return progress;
}

__device__ inline bool DeviceReader::submit_controller_extra(uint32_t q) const
{
    using namespace detail;
    auto& queue = queues_[q];
    auto& follow_up = *controller_follow_up_;
    Atomic<uint32_t> in_flight(follow_up.in_flight);
    if (!queue.extra_pending || in_flight.load(memory_order_relaxed) ||
        Atomic<uint32_t>(follow_up.failed_status).load(memory_order_acquire))
        return false;

    const uint32_t cid = queue.extra_head;
    const auto entry = queue.follow_up_entries[cid];
    Atomic<uint64_t> covered(follow_up.covered);
    Atomic<uint64_t> observed(follow_up.observed);
    const uint64_t covered_now = covered.load(memory_order_acquire);
    if (entry.sequence <= covered_now ||
        (observed.load(memory_order_relaxed) - covered_now < controller_extra_threshold_ &&
         accepting() && bam_io_timestamp() - entry.ready_ns < extra_wait_ns_))
        return false;

    uint32_t idle = 0;
    if (!in_flight.compare_exchange_strong(idle, 1, memory_order_acquire, memory_order_relaxed))
        return false;

    const uint64_t current = covered.load(memory_order_relaxed);
    const uint64_t cutoff = observed.load(memory_order_acquire);
    uint32_t ticket;
    if (entry.sequence <= current ||
        Atomic<uint32_t>(follow_up.failed_status).load(memory_order_relaxed) ||
        (current != covered_now && cutoff - current < controller_extra_threshold_ &&
         accepting() && bam_io_timestamp() - entry.ready_ns < extra_wait_ns_) ||
        !reserve_sq(qps_[q].sq, true, ticket)) {
        unlock(follow_up.in_flight);
        return false;
    }
    // The representative remains at this queue's head. Later observations
    // belong to another batch, even if the SQ lane has yet to ring the doorbell.
    follow_up.cutoff = cutoff;
    write_sqe(q, ticket, cid, true);
    return true;
}

__device__ inline void DeviceReader::complete_controller_extra(detail::Queue& queue, uint16_t status) const
{
    using namespace detail;
    auto& follow_up = *controller_follow_up_;
    if (status) {
        // Keep the last successful watermark. Fail reads beyond it once their
        // main CQEs arrive and close admission so their slots cannot be reused.
        stop_accepting();
        Atomic<uint32_t>(follow_up.failed_status).store(status, memory_order_release);
    } else {
        Atomic<uint64_t> covered(follow_up.covered);
        const uint32_t count = uint32_t(follow_up.cutoff - covered.load(memory_order_relaxed));
        if (count > queue.stats.max_extra_covered)
            queue.stats.max_extra_covered = count;
        covered.store(follow_up.cutoff, memory_order_release);
    }
    unlock(follow_up.in_flight);
}

__device__ inline bool DeviceReader::retire_controller_extra(detail::Queue& queue) const
{
    using namespace detail;
    if (!queue.extra_pending)
        return false;
    auto& follow_up = *controller_follow_up_;
    const uint16_t fail = uint16_t(Atomic<uint32_t>(follow_up.failed_status).load(memory_order_acquire));
    const uint64_t covered = Atomic<uint64_t>(follow_up.covered).load(memory_order_acquire);
    bool progress = false;
    for (unsigned i = 0; i < cq_budget && queue.extra_pending; ++i) {
        const uint32_t cid = queue.extra_head;
        const bool success = queue.follow_up_entries[cid].sequence <= covered;
        if (!success && !fail)
            break;
        queue.extra_head = queue.commands[cid].next;
        if (!--queue.extra_pending)
            queue.extra_tail = none;
        finish(queue, cid, success, success ? 0 : fail);
        queue.stats.extra_covered += success;
        progress = true;
    }
    return progress;
}

__device__ inline void DeviceReader::cancel_drained_queue(uint32_t q) const
{
    using namespace detail;
    auto& queue = queues_[q];
    // Admission is closed and all ticket owners have left. RDY=0 was observed
    // using SwarmIO's contract that it stays set until peer DMA is drained.
    for (uint32_t cid = 0; cid < queue.cid_count; ++cid) {
        if (Atomic<uint32_t>(queue.commands[cid].state).load(memory_order_acquire) != command_free) {
            finish(queue, cid, false, 0);
            ++queue.stats.cancelled_loads;
        }
    }
    queue.extra_head = queue.extra_tail = none;
    queue.extra_pending = 0;
}

__device__ inline void DeviceReader::run_cq(uint32_t q) const
{
    using namespace detail;
    auto& queue = queues_[q];
    unsigned polls = 0;
    while (true) {
        if ((++polls & 4095u) == 0 && controller_has_drained(qps_[q])) {
            stop_accepting();
            Atomic<uint32_t>(control_->device_drained).store(1, memory_order_release);
        }
        if (Atomic<uint32_t>(control_->device_drained).load(memory_order_acquire)) {
            if (admission_drained()) {
                cancel_drained_queue(q);
                return;
            }
        } else if (!Atomic<uint32_t>(control_->protocol_error).load(memory_order_acquire)) {
            bool progress = consume_cq(q, stage_stride_ && polls % stage_stride_ == q % stage_stride_);
            if (!Atomic<uint32_t>(control_->protocol_error).load(memory_order_acquire)) {
                if (controller_follow_up_) {
                    progress |= retire_controller_extra(queue);
                    progress |= submit_controller_extra(q);
                } else {
                    progress |= submit_extra(q);
                }
                // In direct mode a producer can lose the doorbell lock just as
                // the publisher reaches a hole. The CQ lane closes that race.
                if (sq_mode_ == SqMode::direct)
                    progress |= publish(q);
                if (admission_drained() && !Atomic<uint32_t>(queue.stats.live_loads).load(memory_order_acquire))
                    return;
                if (progress)
                    continue;
            }
        }
        __nanosleep(64);
    }
}

__device__ inline void DeviceReader::run_sq(uint32_t q) const
{
    using namespace detail;
    auto& queue = queues_[q];
    uint32_t rounds = 0;
    while (!Atomic<uint32_t>(control_->protocol_error).load(memory_order_acquire) &&
           !Atomic<uint32_t>(control_->device_drained).load(memory_order_acquire)) {
        if (admission_drained() && !Atomic<uint32_t>(queue.stats.live_loads).load(memory_order_acquire))
            return;
        const bool time = stage_stride_ && ++rounds % stage_stride_ == q % stage_stride_;
        if (!publish(q, nullptr, time))
            __nanosleep(64);
    }
}

}  // namespace bam_async

#endif
