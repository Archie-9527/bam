#ifndef BAM_ASYNC_THROUGHPUT_PAGES_H
#define BAM_ASYNC_THROUGHPUT_PAGES_H

#include <cstdint>

namespace async_page_bench {

#ifdef __CUDACC__
__host__ __device__
#endif
constexpr uint32_t throughput_page(uint32_t ordinal, uint32_t pages)
{
    // XOR-shifts and multiplication by odd numbers are bijections on the
    // configured power-of-two range. Each timed request visits a distinct LBA.
    const uint32_t mask = pages - 1;
    uint32_t page = (ordinal ^ 0xa511e9b3u) & mask;
    page = ((page ^ (page >> 9)) * 0x7feb352du) & mask;
    page = ((page ^ (page >> 7)) * 0x846ca68bu) & mask;
    return page ^ (page >> 11);
}

}  // namespace async_page_bench

#endif
