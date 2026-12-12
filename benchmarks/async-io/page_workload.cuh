#ifndef BAM_ASYNC_PAGE_WORKLOAD_CUH
#define BAM_ASYNC_PAGE_WORKLOAD_CUH

#include <async_io.h>
#include "throughput_pages.h"

namespace async_page_bench {

constexpr uint32_t worker_groups = 2;
constexpr uint32_t sample_stride = 64;

struct WorkerStats {
    uint64_t hits;
    uint64_t pending;
    uint64_t completed;
    uint64_t busy;
    uint64_t queries;
    uint64_t failures;
    uint64_t mismatches;
    bam_async::SqLockStats sq_lock;
    bam_async::StageTiming submit_accepted, submit_busy, check_pending, check_complete;
};

struct Pending {
    bam_async::ReadHandle handle;
    uint32_t page;
    uint64_t started_ns;
};

struct Workload {
    bam_async::DeviceReader reader;
    Pending* requests;
    uint8_t* destinations;
    const uint8_t* reference;
    WorkerStats* stats;
    uint64_t* latency;
    uint32_t* workers_left;
    uint32_t requests_per_worker;
    uint32_t pages;
    uint32_t window;
    uint32_t samples_per_worker;
    uint32_t workers;
    bool sq_publish_profile;
    uint32_t stage_stride;
    uint32_t* service_sms;
};

template <bool throughput>
__device__ inline void run_worker(const Workload& work, uint32_t worker)
{
    using bam_async::ReadStatus;
    const uint32_t qps = work.reader.queue_count();
    const uint32_t bytes = work.reader.page_bytes();
    const size_t base = size_t(worker) * work.window;
    auto* pending = work.requests + base;
    WorkerStats stats{};
    uint32_t issued = 0;
    uint32_t completed = 0;
    uint32_t submit_calls = 0;
    bool stopped = false;
    while (completed < issued || (!stopped && issued < work.requests_per_worker)) {
        bool progress = false;
        if (!stopped && issued < work.requests_per_worker && issued - completed < work.window) {
            const uint32_t pos = issued % work.window;
            auto* dst = work.destinations + (base + pos) * bytes;
            // The API checks intentionally let the two application groups share pages.
            const uint32_t page = throughput ? throughput_page(issued * work.workers + worker, work.pages)
                                             : (worker % qps + issued) % work.pages;
            const uint64_t start = work.latency && issued % sample_stride == 0 ? bam_io_timestamp() : 0;
            const bool time_submit = work.stage_stride && (submit_calls++ + worker) % work.stage_stride == 0;
            const uint64_t submit_begin = time_submit ? bam_io_timestamp() : 0;
            const auto result = work.reader.async_read_page(0, page, dst, bytes,
                work.sq_publish_profile ? &stats.sq_lock : nullptr);
            if (time_submit) {
                auto& timing = result.status == ReadStatus::Busy ? stats.submit_busy : stats.submit_accepted;
                timing.add(bam_io_timestamp() - submit_begin);
            }
            if (result.status == ReadStatus::Busy) {
                ++stats.busy;
            } else if (result.status == ReadStatus::Failed) {
                ++stats.failures;
                stopped = true;
            } else {
                pending[pos] = {result.handle, page, start};
                stats.hits += result.status == ReadStatus::Success;
                stats.pending += result.status == ReadStatus::Pending;
                ++issued;
                progress = true;
            }
        }

        if (completed < issued) {
            const uint32_t pos = completed % work.window;
            const auto& item = pending[pos];
            ReadStatus status = ReadStatus::Success;
            if (item.handle.generation) {
                const bool time_check = work.stage_stride && (stats.queries + worker) % work.stage_stride == 0;
                ++stats.queries;
                const uint64_t check_start = time_check ? bam_io_timestamp() : 0;
                status = work.reader.check_and_load_page(item.handle);
                if (time_check) {
                    auto& timing = status == ReadStatus::Pending ? stats.check_pending : stats.check_complete;
                    timing.add(bam_io_timestamp() - check_start);
                }
            }
            if (status != ReadStatus::Pending) {
                if (work.latency && completed % sample_stride == 0) {
                    work.latency[size_t(worker) * work.samples_per_worker + completed / sample_stride] =
                        bam_io_timestamp() - item.started_ns;
                }
                if (status != ReadStatus::Success)
                    ++stats.failures;
                else if (work.reference) {
                    const auto* actual = work.destinations + (base + pos) * bytes;
                    const auto* expected = work.reference + size_t(item.page) * bytes;
                    for (uint32_t i = 0; i < bytes; ++i) {
                        if (actual[i] != expected[i]) {
                            if (!stats.mismatches) {
                                printf("page mismatch worker=%u request=%u page=%u offset=%u got=%u expected=%u\n",
                                       worker, completed, item.page, i, unsigned(actual[i]), unsigned(expected[i]));
                            }
                            ++stats.mismatches;
                            break;
                        }
                    }
                }
                ++stats.completed;
                ++completed;
                progress = true;
            }
        }
        if (!progress)
            __nanosleep(64);
    }
    work.stats[worker] = stats;
    bam_async::detail::Atomic<uint32_t> remaining(*work.workers_left);
    if (remaining.fetch_sub(1, cuda::std::memory_order_acq_rel) == 1)
        work.reader.stop_accepting();
}

template <bool throughput>
__global__ void run_pages(Workload work, uint32_t blocks_per_group, bool dedicated)
{
    const uint32_t group = blockIdx.x / blocks_per_group;
    const uint32_t q = (blockIdx.x % blocks_per_group) * blockDim.x + threadIdx.x;
    const uint32_t service_groups = dedicated ? 2 : 1;
    if (throughput && group >= service_groups) {
        const uint32_t worker = (blockIdx.x - service_groups * blocks_per_group) * blockDim.x + threadIdx.x;
        if (worker < work.workers)
            run_worker<true>(work, worker);
        return;
    }
    if (q >= work.reader.queue_count())
        return;
    if (work.service_sms && group < service_groups && threadIdx.x == 0) {
        uint32_t sm = 0;
#ifdef __CUDA_ARCH__
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
#endif
        work.service_sms[blockIdx.x] = sm;
    }
    if (group == 0)
        work.reader.run_cq(q);
    else if (dedicated && group == 1)
        work.reader.run_sq(q);
    else
        run_worker<false>(work, (group - service_groups) * work.reader.queue_count() + q);
}

}  // namespace async_page_bench

#endif
