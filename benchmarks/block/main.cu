/**
 * @file
 * @brief BaM 块级 I/O 微基准，在 CUDA kernel 中生成 NVMe 请求并统计吞吐。
 */
#include <cuda.h>
#include <nvm_ctrl.h>
#include <nvm_types.h>
#include <nvm_queue.h>
#include <nvm_util.h>
#include <nvm_admin.h>
#include <nvm_error.h>
#include <nvm_cmd.h>
#include <string>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <atomic>
#include <csignal>
#include <map>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <ctrl.h>
#include <buffer.h>
#include "settings.h"
#include <event.h>
#include <queue.h>
#include <nvm_parallel_queue.h>
#include <nvm_io.h>
#include <page_cache.h>
#include <util.h>
#include <iostream>
#include <fstream>
#include <byteswap.h>
#ifdef __DIS_CLUSTER__
#include <sisci_api.h>
#endif
#include <nvml.h>
#include <algorithm>
#include <numeric>
#include <curand_kernel.h>
#ifdef BAM_IO_PROFILE
#include "io_profile.h"
#endif

using error = std::runtime_error;
using std::string;

static volatile std::sig_atomic_t stopRequested = 0;

static void request_stop(int)
{
    stopRequested = 1;
}

static void stop_swarmio(const std::vector<Controller*>& ctrls)
{
    for (Controller* ctrl : ctrls) {
        // Clear CC.EN to request a drain. Keep the BAR and GPU mappings live.
        auto* bar = static_cast<volatile char*>(ctrl->ctrl->mm_ptr);
        *reinterpret_cast<volatile uint32_t*>(bar + 0x14) &= ~1u;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

//uint32_t n_ctrls = 1;
const char* const sam_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9"};
const char* const intel_ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9"};
//const char* const ctrls_paths[] = {"/dev/libnvm0", "/dev/libnvm1", "/dev/libnvm2", "/dev/libnvm3", "/dev/libnvm4", "/dev/libnvm5", "/dev/libnvm6", "/dev/libnvm7", "/dev/libnvm8", "/dev/libnvm9", "/dev/libnvm10", "/dev/libnvm11", "/dev/libnvm12", "/dev/libnvm13", "/dev/libnvm14", "/dev/libnvm15", "/dev/libnvm16", "/dev/libnvm17", "/dev/libnvm18", "/dev/libnvm19", "/dev/libnvm20", "/dev/libnvm21", "/dev/libnvm22", "/dev/libnvm23", "/dev/libnvm24","/dev/libnvm25", "/dev/libnvm26", "/dev/libnvm27", "/dev/libnvm28", "/dev/libnvm29", "/dev/libnvm30", "/dev/libnvm31"};


#define SIZE (8*4096)

#ifdef LATENCY_BREAKDOWN
int get_sm_clock(int cudaDevice) {
    nvmlReturn_t result;
    nvmlDevice_t device;
    unsigned int smClock = 0;

    result = nvmlInit();
    if (result != NVML_SUCCESS) {
        std::cerr << "NVML init failed: " << nvmlErrorString(result)
                  << std::endl;
        return -1;
    }

    result = nvmlDeviceGetHandleByIndex(cudaDevice, &device);
    if (result != NVML_SUCCESS) {
        std::cerr << "Failed to get handle for GPU: " << nvmlErrorString(result)
                  << std::endl;
        nvmlShutdown();
        return -1;
    }

    result = nvmlDeviceGetClockInfo(device, NVML_CLOCK_SM, &smClock);
    if (result != NVML_SUCCESS) {
        std::cerr << "Failed to get SM clock: " << nvmlErrorString(result)
                  << std::endl;
        nvmlShutdown();
        return -1;
    }

    nvmlShutdown();
    return static_cast<int>(smClock);
}
#endif

__global__
void print_cache_kernel(page_cache_d_t* pc) {
    uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;

    if (tid == 0) {
        hexdump(pc->base_addr, SIZE);
    }
}

__global__
void new_kernel(ulonglong4* dst, ulonglong4* src, size_t num) {
    warp_memcpy<ulonglong4>(dst, src, num);

}
/*
__device__ void read_data(page_cache_t* pc, QueuePair* qp, const uint64_t starting_lba, const uint64_t n_blocks, const unsigned long long pc_entry) {
    //uint64_t starting_lba = starting_byte >> qp->block_size_log;
    //uint64_t rem_bytes = starting_byte & qp->block_size_minus_1;
    //uint64_t end_lba = CEIL((starting_byte+num_bytes), qp->block_size);

    //uint16_t n_blocks = CEIL(num_bytes, qp->block_size, qp->block_size_log);



    nvm_cmd_t cmd;
    uint16_t cid = get_cid(&(qp->sq));
    //printf("cid: %u\n", (unsigned int) cid);


    nvm_cmd_header(&cmd, cid, NVM_IO_READ, qp->nvmNamespace);
    uint64_t prp1 = pc->prp1[pc_entry];
    uint64_t prp2 = 0;
    if (pc->prps)
        prp2 = pc->prp2[pc_entry];
    //printf("tid: %llu\tstart_lba: %llu\tn_blocks: %llu\tprp1: %p\n", (unsigned long long) threadIdx.x, (unsigned long long) starting_lba, (unsigned long long) n_blocks, (void*) prp1);
    nvm_cmd_data_ptr(&cmd, prp1, prp2);
    nvm_cmd_rw_blks(&cmd, starting_lba, n_blocks);
    uint16_t sq_pos = sq_enqueue(&qp->sq, &cmd);

    uint32_t cq_pos = cq_poll(&qp->cq, cid);
    sq_dequeue(&qp->sq, sq_pos);
    cq_dequeue(&qp->cq, cq_pos);


    put_cid(&qp->sq, cid);


}

*/
/**
 * @brief 每个 GPU 线程访问由线程索引决定的 LBA，并重复指定次数。
 */
__global__ __launch_bounds__(64,32)
void sequential_access_kernel(Controller** ctrls, page_cache_d_t* pc,  uint32_t req_size, uint32_t n_reqs, unsigned long long* req_count, uint32_t num_ctrls, uint64_t reqs_per_thread, uint32_t access_type, uint8_t* access_type_assignment) {
    //printf("in threads\n");
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t laneid = lane_id();
    uint32_t bid = blockIdx.x;
    uint32_t smid = get_smid();

    uint32_t ctrl;
    uint32_t queue;
    if (laneid == 0) {
        ctrl = pc->ctrl_counter->fetch_add(1, cuda::std::memory_order_relaxed) % (pc->n_ctrls);
        queue = ctrls[ctrl]->queue_counter.fetch_add(1, cuda::std::memory_order_relaxed) %  (ctrls[ctrl]->n_qps);
        // queue = smid % (ctrls[ctrl]->n_qps);
    }
    ctrl =  __shfl_sync(0xFFFFFFFF, ctrl, 0);
    queue =  __shfl_sync(0xFFFFFFFF, queue, 0);



    if (tid < n_reqs) {
        uint64_t start_block = tid*req_size;
        //uint64_t start_block = (tid*req_size) >> ctrls[ctrl]->d_qps[queue].block_size_log;
        //start_block = tid;
        uint64_t n_blocks = req_size; /// ctrls[ctrl].ns.lba_data_size;;
        //printf("tid: %llu\tstart_block: %llu\tn_blocks: %llu\n", (unsigned long long) tid, (unsigned long long) start_block, (unsigned long long) n_blocks);
        uint8_t opcode;
        for (size_t i = 0; i < reqs_per_thread; i++) {
            if (access_type == MIXED) {
                opcode = access_type_assignment[tid];
                access_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid, opcode);
            }
            else if (access_type == READ) {
                read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);

            }
            else {
                write_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
            }
        }
        //read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
        //read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
        //read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
        //__syncthreads();
        //read_data(pc, (ctrls[ctrl].d_qps)+(queue),start_block*2, n_blocks, tid);
        //printf("tid: %llu finished\n", (unsigned long long) tid);

    }

}

#if defined(LATENCY_BREAKDOWN) && !defined(BAM_IO_PROFILE)
/**
 * @brief 带 d_clks 参数的随机访问入口，按请求索引传入延迟采样槽。
 */
template <bool BlockLeader>
__global__ //__launch_bounds__(64,32)
void random_access_kernel(Controller** ctrls, page_cache_d_t* pc,  uint32_t n_blocks, uint32_t n_reqs, unsigned long long* req_count, uint32_t num_ctrls, uint64_t max_lba, uint64_t reqs_per_thread, uint32_t access_type, uint8_t* access_type_assignment, ulonglong4* d_clks) {
#else
/**
 * @brief 各 GPU 线程生成一个随机起始 LBA 并在请求循环中复用。
 * @details 每个 warp 的 lane 0 选择一个控制器和队列，再广播给其他 lane。
 * 读测试由各线程调用 read_data，直接以线程索引选择接收数据的缓存槽。
 */
template <bool BlockLeader>
__global__ //__launch_bounds__(64,32)
void random_access_kernel(Controller** ctrls, page_cache_d_t* pc,  uint32_t n_blocks, uint32_t n_reqs, unsigned long long* req_count, uint32_t num_ctrls, uint64_t max_lba, uint64_t reqs_per_thread, uint32_t access_type, uint8_t* access_type_assignment
#ifdef BAM_IO_PROFILE
                          , const BamIoProfileView* profile
#endif
                          ) {
#endif

    //printf("in threads\n");
    uint64_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (BlockLeader) {
        if (threadIdx.x != 0)
            return;
        tid = blockIdx.x;
    }
    uint32_t laneid = lane_id();
    uint32_t bid = blockIdx.x;
    uint32_t smid = get_smid();

    uint32_t ctrl;
    uint32_t queue;
    if (BlockLeader || laneid == 0) {
	//ctrl = smid % (pc->n_ctrls);
        ctrl = pc->ctrl_counter->fetch_add(1, cuda::std::memory_order_relaxed) % (pc->n_ctrls);
        queue = ctrls[ctrl]->queue_counter.fetch_add(1, cuda::std::memory_order_relaxed) %  (ctrls[ctrl]->n_qps);
        //queue = smid % (ctrls[ctrl]->n_qps);
    }
    if constexpr (!BlockLeader) {
        ctrl = __shfl_sync(0xFFFFFFFF, ctrl, 0);
        queue = __shfl_sync(0xFFFFFFFF, queue, 0);
    }
#ifdef BAM_IO_PROFILE
    const uint32_t queue_index = profile->controller_offsets[ctrl] + queue;
    BamSqThreadStats thread_stats{};
    auto* track_paths = profile->sq_threads ? &thread_stats.paths : nullptr;
#endif

#if defined(LATENCY_BREAKDOWN) && !defined(BAM_IO_PROFILE)
    ulonglong4 clks;
#endif
    curandState state;
    curand_init(1234, tid, 0, &state);

    if (tid < n_reqs) {
        uint64_t start_block = (uint64_t)(curand_uniform_double(&state) * max_lba);
        //uint64_t start_block = (tid*req_size) >> ctrls[ctrl]->d_qps[queue].block_size_log;
        //start_block = tid;
        //printf("tid: %llu\tstart_block: %llu\tn_blocks: %llu\n", (unsigned long long) tid, (unsigned long long) start_block, (unsigned long long) n_blocks);

        uint8_t opcode;
        for (size_t i = 0; i < reqs_per_thread; i++) {
            if (access_type == MIXED) {
                opcode = access_type_assignment[tid];
                access_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid, opcode);
            }
            else if (access_type == READ) {
#ifdef BAM_IO_PROFILE
                // Give different GPU lanes different offsets in the per-thread sample interval.
                const bool time_construct = track_paths && i % profile->stride == tid % profile->stride;
                thread_stats.construct_samples += time_construct;
                read_data(pc, ctrls[ctrl]->d_qps + queue, start_block, n_blocks, tid, profile, queue_index,
                          track_paths, time_construct ? &thread_stats.construct_ns : nullptr);
#elif defined(LATENCY_BREAKDOWN)
                uint64_t idx = i * n_reqs + tid;
                read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid, &d_clks[idx]);
#else
                read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
#endif

            }
            else {
                write_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
            }
        }
#ifdef BAM_IO_PROFILE
        if (track_paths)
            profile->sq_threads[tid] = thread_stats;
#endif
        //read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
        //read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
        //read_data(pc, (ctrls[ctrl]->d_qps)+(queue),start_block, n_blocks, tid);
        //__syncthreads();
        //read_data(pc, (ctrls[ctrl].d_qps)+(queue),start_block*2, n_blocks, tid);
        //printf("tid: %llu finished\n", (unsigned long long) tid);

    }

}


/**
 * @brief 创建控制器和 GPU 数据区，运行块级 I/O kernel 并统计吞吐。
 * @param argc 参数数量。
 * @param argv 命令行参数，包含线程数、队列配置和访问模式。
 * @return 成功时返回 0。
 */
int main(int argc, char** argv) {

    Settings settings;
    try
    {
        settings.parseArguments(argc, argv);
    }
    catch (const string& e)
    {
        fprintf(stderr, "%s\n", e.c_str());
        fprintf(stderr, "%s\n", Settings::usageString(argv[0]).c_str());
        return 1;
    }


    if (settings.blockLeader && (!settings.random || settings.accessType != READ || settings.blkSize != 64)) {
        fprintf(stderr, "--block_leader requires random reads and --blk_size=64\n");
        return 1;
    }
    const uint64_t b_size = settings.blkSize;
    const uint64_t g_size = (settings.numThreads + b_size - 1) / b_size;
    const uint64_t n_threads = b_size * g_size;
    const uint64_t n_submitters = settings.blockLeader ? g_size : n_threads;
#ifdef BAM_IO_PROFILE
    if (!settings.random || settings.accessType != READ) {
        fprintf(stderr, "BAM_IO_PROFILE collects random reads only\n");
        return 1;
    }
    // Each logical read can submit at most one additional physical READ.
    if (n_submitters == 0 || settings.numReqs > UINT32_MAX / 2u / n_submitters ||
        settings.ioProfileSkip + settings.ioProfileTickets > UINT32_MAX) {
        fprintf(stderr, "I/O profile run or timing window exceeds the 32-bit SQ ticket range\n");
        return 1;
    }
#endif

    cudaDeviceProp properties;
    if (cudaGetDeviceProperties(&properties, settings.cudaDevice) != cudaSuccess)
    {
        fprintf(stderr, "Failed to get CUDA device properties\n");
        return 1;
    }

    try {

        const char* input_f;

        input_f = settings.input;

        void* map_in;
        int fd_in;
        struct stat sb_in;

        if (input_f != nullptr) {
            if((fd_in = open(input_f, O_RDWR)) == -1){
                fprintf(stderr, "Input file cannot be opened\n");
                return 1;
            }

            fstat(fd_in, &sb_in);

            map_in = mmap(NULL, sb_in.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_in, 0);

            if((map_in == (void*)-1)){
                fprintf(stderr,"Input file map failed %d\n",map_in);
                return 1;
            }

            close(fd_in);
        }
        cuda_err_chk(cudaSetDevice(settings.cudaDevice));
        const char* faultExit = std::getenv("BAM_SWARMIO_FAULT_EXIT");
        const bool swarmioFaultExit = faultExit && std::strcmp(faultExit, "1") == 0;
        const auto* defaultPaths = settings.ssdtype == 0 ? sam_ctrls_paths : intel_ctrls_paths;
        std::vector<Controller*> ctrls(settings.n_ctrls);
        for (size_t i = 0; i < settings.n_ctrls; ++i) {
            const char* path = settings.controllerPath ? settings.controllerPath : defaultPaths[i];
            ctrls[i] = new Controller(path, settings.nvmNamespace, settings.cudaDevice, settings.queueDepth,
                                      settings.numQueues, swarmioFaultExit);
        }

        //auto dma = createDma(ctrl.ctrl, NVM_PAGE_ALIGN(64*1024*10, 1UL << 16), settings.cudaDevice, settings.adapter, settings.segmentId);

        //std::cout << dma.get()->vaddr << std::endl;
        //QueuePair h_qp(ctrl, settings, 1);
        //std::cout << "in main: " << std::hex << h_qp.sq.cid << "raw: " << h_qp.sq.cid<< std::endl;
        //std::memset(&h_qp, 0, sizeof(QueuePair));
        //prepareQueuePair(h_qp, ctrl, settings, 1);
        //const uint32_t ps, const uint64_t np, const uint64_t c_ps, const Settings& settings, const Controller& ctrl)
        //
        /*
        Controller** d_ctrls;
        cuda_err_chk(cudaMalloc(&d_ctrls, n_ctrls*sizeof(Controller*)));
        for (size_t i = 0; i < n_ctrls; i++)
            cuda_err_chk(cudaMemcpy(d_ctrls+i, &(ctrls[i]->d_ctrl), sizeof(Controller*), cudaMemcpyHostToDevice));
        */
        uint64_t page_size = settings.pageSize;
        uint64_t n_pages = settings.numPages;
        uint64_t total_cache_size = (page_size * n_pages);
        //uint64_t n_pages = total_cache_size/page_size;
        //
        if (n_pages < n_submitters) {
            std::cerr << "Please provide at least one page per submitting thread.\n";
            exit(1);
        }


        page_cache_t h_pc(page_size, n_pages, settings.cudaDevice, ctrls[0][0], (uint64_t) 64, ctrls);
        std::cout << "finished creating cache\n";

        //QueuePair* d_qp;
        page_cache_d_t* d_pc = (page_cache_d_t*) (h_pc.d_pc_ptr);
        #define TYPE uint64_t
        uint64_t n_blocks = settings.numBlks;
        //uint64_t t_size = n_blocks * sizeof(TYPE);

        // range_t<uint64_t> h_range((uint64_t)0, (uint64_t)n_elems, (uint64_t)0, (uint64_t)(t_size/page_size), (uint64_t)0, (uint64_t)page_size, &h_pc, settings.cudaDevice);
        // range_t<uint64_t>* d_range = (range_t<uint64_t>*) h_range.d_range_ptr;

        // std::vector<range_t<uint64_t>*> vr(1);
        // vr[0] = & h_range;
        // //(const uint64_t num_elems, const uint64_t disk_start_offset, const std::vector<range_t<T>*>& ranges, Settings& settings)
        // array_t<uint64_t> a(n_elems, 0, vr, settings.cudaDevice);


        //std::cout << "finished creating range\n";

        uint32_t nlb = page_size >> ctrls[0]->blk_size_log; /**< 每条主请求的逻辑块数，由 benchmark 页大小和 namespace 块长换算。 */
        uint64_t max_lba = ((n_blocks * page_size) >> ctrls[0]->blk_size_log) - 1;

        unsigned long long* d_req_count;
        cuda_err_chk(cudaMalloc(&d_req_count, sizeof(unsigned long long)));
        cuda_err_chk(cudaMemset(d_req_count, 0, sizeof(unsigned long long)));

        char st[15];
        cuda_err_chk(cudaDeviceGetPCIBusId(st, 15, settings.cudaDevice));
        std::cout << st << std::endl;

        uint8_t* access_assignment;
        uint8_t* d_access_assignment = NULL;
        if (settings.accessType == 2) {
            access_assignment = (uint8_t*) malloc(n_threads*sizeof(uint8_t));
            for (size_t i = 0; i < n_threads; i++)
                access_assignment[i] = (((rand() % 100) + 1) <= settings.ratio) ? NVM_IO_READ : NVM_IO_WRITE;

            cuda_err_chk(cudaMalloc(&d_access_assignment, n_threads*sizeof(uint8_t)));
            cuda_err_chk(cudaMemcpy(d_access_assignment, access_assignment, n_threads*sizeof(uint8_t), cudaMemcpyHostToDevice));
        }

#ifdef BAM_IO_PROFILE
        if (settings.ioProfileSqBreakdown || settings.ioProfileSqLock) {
            for (const auto* ctrl : ctrls) {
                if (ctrl->n_qps != settings.numQueues)
                    throw std::runtime_error("SQ diagnostics require the requested QP count");
                for (uint32_t q = 0; q < ctrl->n_qps; ++q)
                    if (ctrl->h_qps[q]->sq.qs != settings.queueDepth ||
                        ctrl->h_qps[q]->cq.qs != settings.queueDepth)
                        throw std::runtime_error("SQ diagnostics require the requested SQ and CQ depths");
            }
        }
        BlockIoProfile profile(ctrls, settings.cudaDevice, settings.ioProfileSkip,
                               settings.ioProfileTickets, settings.ioProfileStride, settings.ioProfileMmio,
                               settings.ioProfileSqBreakdown, settings.ioProfileSqLock ? n_submitters : 0);
#elif defined(LATENCY_BREAKDOWN)
        uint64_t n_total_reqs = n_submitters * settings.numReqs;
        ulonglong4* clks;
        ulonglong4* d_clks;
        if (settings.random) {
            clks = (ulonglong4*)malloc(n_total_reqs * sizeof(ulonglong4));
            cuda_err_chk(cudaMalloc(&d_clks, n_total_reqs * sizeof(ulonglong4)));
        }
#endif
        if (swarmioFaultExit) {
            std::signal(SIGINT, request_stop);
            std::signal(SIGTERM, request_stop);
        }
        Event before;
        std::cout << "atlaunch kernel\n";
        if (settings.random) {
            if (settings.blockLeader) {
                random_access_kernel<true><<<g_size, b_size>>>(h_pc.pdt.d_ctrls, d_pc, nlb, n_submitters,
                    d_req_count, settings.n_ctrls, max_lba, settings.numReqs, settings.accessType, d_access_assignment
#ifdef BAM_IO_PROFILE
                    , profile.device_view()
#elif defined(LATENCY_BREAKDOWN)
                    , d_clks
#endif
                    );
            } else {
                random_access_kernel<false><<<g_size, b_size>>>(h_pc.pdt.d_ctrls, d_pc, nlb, n_submitters,
                    d_req_count, settings.n_ctrls, max_lba, settings.numReqs, settings.accessType, d_access_assignment
#ifdef BAM_IO_PROFILE
                    , profile.device_view()
#elif defined(LATENCY_BREAKDOWN)
                    , d_clks
#endif
                    );
            }
        } else
            sequential_access_kernel<<<g_size, b_size>>>(h_pc.pdt.d_ctrls, d_pc, nlb, n_threads, d_req_count, settings.n_ctrls, settings.numReqs, settings.accessType, d_access_assignment);
        Event after;

        //print_cache_kernel<<<1,1>>>(d_pc);
        //new_kernel<<<1,1>>>();
        //uint8_t* ret_array = (uint8_t*) malloc(n_pages*page_size);

        //cuda_err_chk(cudaMemcpy(ret_array, h_pc.base_addr,page_size*n_pages, cudaMemcpyDeviceToHost));
        cudaError_t runStatus;
        if (swarmioFaultExit) {
            bool stopping = false;
            do {
                runStatus = cudaEventQuery(after.event);
                const bool controllerFailed = std::any_of(ctrls.begin(), ctrls.end(), [](Controller* ctrl) {
                    return (*ctrl->controller_status() & 3u) != 1u;
                });
                if (!stopping &&
                    (stopRequested || controllerFailed ||
                     (runStatus != cudaSuccess && runStatus != cudaErrorNotReady))) {
                    std::cerr << "Stopping I/O. Waiting for SwarmIO to drain before releasing DMA mappings."
                              << std::endl;
                    stop_swarmio(ctrls);
                    stopping = true;
                }
                if (runStatus == cudaErrorNotReady)
                    usleep(1000);
            } while (runStatus == cudaErrorNotReady);
            if (stopping) {
                for (Controller* ctrl : ctrls) {
                    while (*ctrl->controller_status() & 1u)
                        usleep(10000);
                    delete ctrl;
                }
                if (runStatus != cudaSuccess)
                    std::cerr << cudaGetErrorString(runStatus) << std::endl;
                return EXIT_FAILURE;
            }
        } else {
            runStatus = cudaDeviceSynchronize();
        }
        cuda_err_chk(runStatus);
        if (input_f != nullptr) {
            cuda_err_chk(cudaMemcpy(map_in, h_pc.pdt.base_addr,  std::min((uint64_t)sb_in.st_size, total_cache_size), cudaMemcpyDeviceToHost));
            munmap(map_in, sb_in.st_size);
        }

        double elapsed = after - before;
        uint64_t ios = n_submitters * settings.numReqs; /**< 主请求循环数，额外 READ 由 GPU 端独立计数。 */
        uint64_t data = ios*page_size;
        double iops = ((double)ios)/(elapsed/1000000);
        double bandwidth = (((double)data)/(elapsed/1000000))/(1024ULL*1024ULL*1024ULL);
        std::cout << std::dec << "Elapsed Time: " << elapsed << "\tNumber of Ops: "<< ios << "\tData Size (bytes): " << data << std::endl;
        std::cout << std::dec << "Ops/sec: " << iops << "\tEffective Bandwidth(GB/S): " << bandwidth << std::endl;
#ifdef BAM_IO_PROFILE
        uint64_t extra_reads = 0;
        cuda_err_chk(cudaMemcpy(&extra_reads, h_pc.pdt.extra_reads, sizeof(extra_reads), cudaMemcpyDeviceToHost));
#endif
        h_pc.print_reset_stats();
        //std::cout << std::dec << ctrls[0]->ns.lba_data_size << std::endl;

        //std::ofstream ofile("../data", std::ios::binary | std::ios::trunc);
        //ofile.write((char*)ret_array, data);
        //ofile.close();

        for (size_t i = 0 ; i < settings.n_ctrls; i++)
            delete ctrls[i];
#ifdef BAM_IO_PROFILE
        profile.write_csvs(settings.ioProfilePrefix, ios, extra_reads, n_threads, b_size,
                           settings.blockLeader, page_size, elapsed);
#endif
        //hexdump(ret_array, n_pages*page_size);
/*
        cudaFree(d_qp);
        cudaFree(d_pc);
        cudaFree(d_req_count);
        free(ret_array);
*/

        //std::cout << "END\n";

        //std::cout << RAND_MAX << std::endl;

#if defined(LATENCY_BREAKDOWN) && !defined(BAM_IO_PROFILE)
        if (settings.random) {
            int smClock = get_sm_clock(settings.cudaDevice);

            if (smClock >= 0) {
                cuda_err_chk(cudaMemcpy(clks, d_clks,
                                        n_total_reqs * sizeof(ulonglong4),
                                        cudaMemcpyDeviceToHost));
                cuda_err_chk(cudaDeviceSynchronize());

                std::vector<double> slats(n_total_reqs);
                std::vector<double> clats(n_total_reqs);
                for (size_t i = 0; i < n_total_reqs; i++) {
                    slats[i] = (double)(clks[i].y - clks[i].x)/1000.0;
                    clats[i] = (double)(clks[i].z - clks[i].y)/1000.0;
                }
                std::sort(slats.begin(), slats.end());
                std::sort(clats.begin(), clats.end());

                auto percentile = [](const std::vector<double>& v,
                                    double p) -> double {
                    size_t idx = static_cast<size_t>(p * v.size() / 100.0);
                    if (idx >= v.size())
                        idx = v.size() - 1;
                    return v[idx];
                };

                double avg_slat = std::accumulate(slats.begin(), slats.end(), 0.0) / slats.size();
                double avg_clat = std::accumulate(clats.begin(), clats.end(), 0.0) / clats.size();

                // std::cout << "SM clock (MHz): " << smClock << std::endl;
                std::cout << "slat (usec): avg=" << avg_slat << std::endl;
                std::cout << "p10,p20,p30,p40,p50,p60,p70,p80,p90,p95,p99,p99.5" << std::endl;
                std::cout << percentile(slats, 10) << ","
                          << percentile(slats, 20) << ","
                          << percentile(slats, 30) << ","
                          << percentile(slats, 40) << ","
                          << percentile(slats, 50) << ","
                          << percentile(slats, 60) << ","
                          << percentile(slats, 70) << ","
                          << percentile(slats, 80) << ","
                          << percentile(slats, 90) << ","
                          << percentile(slats, 95) << ","
                          << percentile(slats, 99) << ","
                          << percentile(slats, 99.9) << std::endl;
                std::cout << "clat (usec): avg=" << avg_clat << std::endl;
                std::cout << "p10,p20,p30,p40,p50,p60,p70,p80,p90,p95,p99,p99.5" << std::endl;
                std::cout << percentile(clats, 10) << ","
                          << percentile(clats, 20) << ","
                          << percentile(clats, 30) << ","
                          << percentile(clats, 40) << ","
                          << percentile(clats, 50) << ","
                          << percentile(clats, 60) << ","
                          << percentile(clats, 70) << ","
                          << percentile(clats, 80) << ","
                          << percentile(clats, 90) << ","
                          << percentile(clats, 95) << ","
                          << percentile(clats, 99) << ","
                          << percentile(clats, 99.9) << std::endl;
            }
        }
#endif
    }
    catch (const error& e) {
        fprintf(stderr, "Unexpected error: %s\n", e.what());
        return 1;
    }



}
