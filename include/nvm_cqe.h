#ifndef BAM_NVM_CQE_H
#define BAM_NVM_CQE_H

#include <cstdint>

#ifdef __CUDACC__
#define BAM_NVME_HD __host__ __device__
#else
#define BAM_NVME_HD
#endif

namespace bam_nvme {

struct Completion {
    uint16_t sqid;
    uint16_t sqhd;
    uint16_t cid;
    uint16_t status;
};

BAM_NVME_HD constexpr bool phase_matches(uint32_t dw3, uint32_t head, uint32_t log_depth)
{
    return ((dw3 >> 16) & 1u) == (1u ^ ((head >> log_depth) & 1u));
}

BAM_NVME_HD constexpr Completion decode_completion(uint32_t dw2, uint32_t dw3)
{
    return {static_cast<uint16_t>(dw2 >> 16), static_cast<uint16_t>(dw2),
            static_cast<uint16_t>(dw3), static_cast<uint16_t>((dw3 >> 17) & 0x7ffu)};
}

BAM_NVME_HD constexpr uint32_t sq_head_distance(uint32_t head, uint32_t sqhd, uint32_t mask)
{
    return (sqhd - head) & mask;
}

}  // namespace bam_nvme

#undef BAM_NVME_HD
#endif
