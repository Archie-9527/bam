#ifndef BAM_ASYNC_IO_BENCH_COMPLETION_H
#define BAM_ASYNC_IO_BENCH_COMPLETION_H

#include <cstdint>

#ifdef __CUDACC__
#define BAM_BENCH_HD __host__ __device__
#else
#define BAM_BENCH_HD
#endif

namespace async_bench {

struct Completion {
    uint16_t sqid;
    uint16_t sqhd;
    uint16_t cid;
    uint16_t status;
};

BAM_BENCH_HD constexpr bool phase_matches(uint32_t dw3, uint32_t head, uint32_t log_depth)
{
    return ((dw3 >> 16) & 1u) == (1u ^ ((head >> log_depth) & 1u));
}

BAM_BENCH_HD constexpr Completion decode_completion(uint32_t dw2, uint32_t dw3)
{
    return {static_cast<uint16_t>(dw2 >> 16), static_cast<uint16_t>(dw2),
            static_cast<uint16_t>(dw3), static_cast<uint16_t>((dw3 >> 17) & 0x7ffu)};
}

BAM_BENCH_HD constexpr uint32_t sq_head_distance(uint32_t head, uint32_t sqhd, uint32_t mask)
{
    return (sqhd - head) & mask;
}

}  // namespace async_bench

#undef BAM_BENCH_HD
#endif
