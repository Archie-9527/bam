#ifndef BAM_IO_PROFILE_H
#define BAM_IO_PROFILE_H

#include <cstdint>

enum BamSqLockPath : uint32_t {
    bam_sq_lock_acquired = 1u,
    bam_sq_lock_peer_immediate = 2u,
    bam_sq_lock_peer_polled = 4u,
};

struct BamIoSample {
    uint64_t ticket_start_ns;
    uint64_t slot_ready_ns;
    uint64_t sqe_ready_ns;
    uint64_t cq_poll_ns;
    uint64_t cq_phase_misses;
    uint64_t cq_other_cids;
    uint64_t sq_tail_lock_waits;
    uint64_t sq_tail_lock_attempts;
    uint64_t sq_tail_lock_failures;
    uint32_t ticket;
    uint32_t cq_status;
    bool extra_read;
    bool completed;
    uint32_t sq_lock_path;
    uint64_t sq_mark_to_return_ns;
    uint64_t sq_productive_locks;
    uint64_t sq_empty_locks;
    uint64_t sq_lock_scan_ns;
    uint64_t sq_lock_to_db_ns;
    uint64_t sq_mmio_instruction_ns;
    uint64_t sqe_copy_ns;
    uint64_t cq_mmio_samples;
    uint64_t cq_mmio_ns;
};

struct BamSqThreadStats {
    uint64_t construct_samples;
    uint64_t construct_ns;
    uint32_t paths;
};

struct BamIoMmioTiming {
    uint64_t before_ns;
    uint64_t after_ns;
};

struct BamIoDoorbellSample {
    BamIoMmioTiming timing;
    uint32_t first;
    uint32_t end;
};

struct BamIoProfileView {
    BamIoSample* samples;
    uint64_t* publish_ns;
    unsigned long long* doorbell_counts;
    BamIoDoorbellSample* sq_mmio;
    BamIoDoorbellSample* cq_mmio;
    const uint64_t* histogram_offsets;
    const uint32_t* controller_offsets;
    uint32_t first_ticket;
    uint32_t ticket_count;
    uint32_t stride;
    uint32_t samples_per_queue;
    uint64_t* sq_ready_ns;
    BamSqThreadStats* sq_threads;
};

inline __device__ uint64_t bam_io_timestamp()
{
#ifdef __CUDA_ARCH__
    uint64_t value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value) :: "memory");
    return value;
#else
    return 0;
#endif
}

inline __device__ BamIoMmioTiming bam_io_timed_doorbell(volatile uint32_t* db, uint32_t value)
{
    BamIoMmioTiming timing{};
#ifdef __CUDA_ARCH__
    // Time the issuer's instruction interval without fencing the posted write.
    asm volatile("{\n\t"
                 ".reg .u64 before, after;\n\t"
                 "mov.u64 before, %%globaltimer;\n\t"
                 "st.mmio.relaxed.sys.global.u32 [%2], %3;\n\t"
                 "mov.u64 after, %%globaltimer;\n\t"
                 "mov.u64 %0, before;\n\t"
                 "mov.u64 %1, after;\n\t"
                 "}"
                 : "=l"(timing.before_ns), "=l"(timing.after_ns)
                 : "l"(db), "r"(value) : "memory");
#else
    (void)db;
    (void)value;
#endif
    return timing;
}

struct BamIoProbe {
    const BamIoProfileView* view;
    uint32_t queue_index;
    BamIoSample sample{};
    uint64_t sample_index = 0;
    bool sampled = false;
    uint32_t* thread_sq_paths = nullptr;

    inline __device__ void select_ticket(uint32_t ticket, uint64_t start_ns)
    {
        const uint32_t relative = ticket - view->first_ticket;
        if (relative >= view->ticket_count)
            return;

        // Pick one ticket per group. Changing the offset avoids always
        // sampling the same lane when a warp submits consecutive tickets.
        const uint32_t group = relative / view->stride;
        uint32_t mix = (group + 1u) * 1664525u + (queue_index + 1u) * 1013904223u;
        mix ^= mix >> 16;
        if (relative % view->stride != mix % view->stride)
            return;

        sampled = true;
        sample_index = uint64_t{queue_index} * view->samples_per_queue + group;
        sample.ticket = ticket;
        sample.ticket_start_ns = start_ns;
    }

    inline __device__ bool records_publication(uint32_t first, uint32_t end) const
    {
        return first < view->first_ticket + view->ticket_count && end > view->first_ticket;
    }

    inline __device__ void record_sq_ready(uint32_t ticket)
    {
        const uint32_t end = view->first_ticket + view->ticket_count;
        if (ticket >= end)
            return;
        const uint64_t stamp = bam_io_timestamp();
        view->sq_ready_ns[uint64_t{queue_index} * end + ticket] = stamp;
        if (sampled)
            sample.sqe_ready_ns = stamp;
    }

    inline __device__ uint64_t doorbell_index(uint32_t end) const
    {
        const uint32_t limit = view->first_ticket + view->ticket_count;
        const uint32_t last = (end < limit ? end : limit) - 1;
        // Index by the last entry in the window, but preserve the full batch in the sample.
        return uint64_t{queue_index} * view->ticket_count + (last - view->first_ticket);
    }

    inline __device__ void record_sq_doorbell(uint32_t end, uint32_t count, uint64_t timestamp,
                                               BamIoMmioTiming timing) const
    {
        atomicAdd(&view->doorbell_counts[view->histogram_offsets[queue_index] + count], 1ULL);
        if (timestamp != 0) {
            const uint64_t index = doorbell_index(end);
            view->publish_ns[index] = timestamp;
            if (timing.before_ns != 0)
                view->sq_mmio[index] = {timing, end - count, end};
        }
    }

    inline __device__ void record_cq_doorbell(uint32_t first, uint32_t end,
                                               BamIoMmioTiming timing) const
    {
        view->cq_mmio[doorbell_index(end)] = {timing, first, end};
    }

    inline __device__ void record_completion(uint64_t poll_ns, uint64_t phase_misses,
                                             uint64_t other_cids, uint32_t status)
    {
        sample.cq_poll_ns = poll_ns;
        sample.cq_phase_misses = phase_misses;
        sample.cq_other_cids = other_cids;
        sample.cq_status = status;
        sample.completed = true;
        view->samples[sample_index] = sample;
    }
};

#endif
