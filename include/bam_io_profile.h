#ifndef BAM_IO_PROFILE_H
#define BAM_IO_PROFILE_H

#include <cstdint>

struct BamIoSample {
    uint64_t ticket_start_ns;
    uint64_t slot_ready_ns;
    uint64_t sqe_ready_ns;
    uint64_t cq_poll_ns;
    uint64_t cq_phase_misses;
    uint64_t cq_other_cids;
    uint64_t sq_tail_lock_waits;
    uint32_t ticket;
    uint32_t cq_status;
    bool extra_read;
    bool completed;
};

struct BamIoProfileView {
    BamIoSample* samples;
    uint64_t* publish_ns;
    unsigned long long* doorbell_counts;
    const uint64_t* histogram_offsets;
    const uint32_t* controller_offsets;
    uint32_t first_ticket;
    uint32_t ticket_count;
    uint32_t stride;
    uint32_t samples_per_queue;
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

struct BamIoProbe {
    const BamIoProfileView* view;
    uint32_t queue_index;
    BamIoSample sample{};
    uint64_t sample_index = 0;
    bool sampled = false;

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

    inline __device__ void record_doorbell(uint32_t end, uint32_t count, uint64_t timestamp) const
    {
        atomicAdd(&view->doorbell_counts[view->histogram_offsets[queue_index] + count], 1ULL);
        if (timestamp != 0) {
            const uint32_t limit = view->first_ticket + view->ticket_count;
            const uint32_t last = (end < limit ? end : limit) - 1;
            // The last ticket encodes the boundary of the published batch.
            const uint64_t base = uint64_t{queue_index} * view->ticket_count;
            view->publish_ns[base + last - view->first_ticket] = timestamp;
        }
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
