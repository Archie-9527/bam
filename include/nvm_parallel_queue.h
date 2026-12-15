/**
 * @file
 * @brief GPU 线程共享 NVMe SQ/CQ 时的预约、发布、轮询与回收。
 */
#ifndef __NVM_PARALLEL_QUEUE_H_
#define __NVM_PARALLEL_QUEUE_H_

#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif


//#ifndef __CUDACC__
//#define __device__
//#define __host__
//#define __forceinline__ inline
//#endif

#include "host_util.h"
#include "nvm_types.h"
#include "nvm_util.h"
#include <cuda/atomic>
#include <cuda/std/atomic>
#ifdef BAM_IO_PROFILE
#include "bam_io_profile.h"
#endif
#define LOCKED   1
#define UNLOCKED 0

__forceinline__ __device__ uint64_t get_id(uint64_t x, uint64_t y) {
    //return (x >> y);
    return (x >> y) * 2;  // (x/2^y) *2
}



/// @brief 块级测试等待进度时，发现 SwarmIO 已停止并排空后结束当前 GPU 线程。
inline __device__ void check_swarmio_fault(const nvm_queue_t* q, uint32_t& spins)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    // Match the 4096-spin baseline cadence for CSTS MMIO reads only.
    if (q->controller_status && (++spins & 4095) == 0) {
        uint32_t status;
        asm volatile("ld.mmio.relaxed.sys.global.u32 %0, [%1];"
                     : "=r"(status) : "l"(q->controller_status) : "memory");
        // With this opt-in, RDY=0 means SwarmIO has confirmed the drain.
        if (!(status & 1u))
            asm volatile("exit;" ::: "memory");
    }
#endif
}

/**
 * @brief 为一条在途命令申请尚未占用的 CID。
 * @param[in,out] sq 该命令所属的提交队列。
 * @return 该 SQ 上成功占用的命令标识。
 */
inline __device__
uint16_t get_cid(nvm_queue_t* sq) {
    bool not_found = true;
    uint16_t id;
    uint32_t spins = 0;

    do {
        id = sq->cid_ticket.fetch_add(1, cuda::std::memory_order_relaxed) & (65535);
        //printf("in thread: %p\n", (void*) ((sq->cid)+id));
        uint64_t old = sq->cid[id].val.fetch_or(LOCKED, cuda::std::memory_order_acquire);
        not_found = old == LOCKED;
        if (not_found)
            check_swarmio_fault(sq, spins);
        //if (not_found)
        //       printf("still looking\n");
    } while (not_found);


    return id;

}

/**
 * @brief 释放已完成命令的 CID，允许其他 GPU 线程复用。
 * @param[in,out] sq 该命令所属的提交队列。
 * @param id 待归还的 CID。
 */
inline __device__
void put_cid(nvm_queue_t* sq, uint16_t id) {
    sq->cid[id].val.store(UNLOCKED, cuda::std::memory_order_release);
}

/**
 * @brief 从 SQ 尾位置统计连续就绪、可一次发布的槽位。
 * @param[in,out] q 提交环。
 * @param cur_tail 当前发布边界。
 * @return 本次可以推进的槽数。
 */
inline __device__
uint32_t move_tail(nvm_queue_t* q, uint32_t cur_tail) {
    uint32_t count = 0;




    bool pass = true;
    while (pass ) {
        //uint32_t count_copy = count;
        pass = (((cur_tail+count+1) & q->qs_minus_1) != (q->head.load(cuda::std::memory_order_relaxed) & q->qs_minus_1 ));
        if (pass) {
            pass = ((q->tail_mark[(cur_tail+count)&q->qs_minus_1].val.exchange(UNLOCKED, cuda::std::memory_order_relaxed)) == LOCKED);
            if (pass)
                count++;
        }

    }

    q->head_lock.fetch_add(1, cuda::std::memory_order_acq_rel);
    return (count);
}

/**
 * @brief 汇总 CQ 队首连续已消费的槽，并用最新的 SQ head 信息回收 SQ 槽。
 * @param[in,out] q 完成环。
 * @param cur_head 当前消费边界。
 * @param[in,out] sq 与该 CQ 配对的提交环。
 * @return 本次可以推进的 CQ 槽数。
 */
inline __device__
uint32_t move_head_cq(nvm_queue_t* q, uint32_t cur_head, nvm_queue_t* sq) {
    uint32_t count = 0;
    (void) sq;

    bool pass = true;
    //uint32_t old_head;
    while (pass) {
        uint32_t loc = (cur_head+count++)&q->qs_minus_1;
        pass = (q->head_mark[loc].val.exchange(UNLOCKED, cuda::std::memory_order_relaxed)) == LOCKED;
	//uint32_t cpl_entry = ((nvm_cpl_t*)q->vaddr)[loc].dword[3];
        //uint32_t cid = (cpl_entry & 0x0000ffff);
        //put_cid(sq, cid);
        /* if (pass) { */
        /*     uint32_t cpl_entry = ((nvm_cpl_t*)q->vaddr)[loc].dword[3]; */
        /*     uint32_t cid = (cpl_entry & 0x0000ffff); */
        /*     q->clean_cid[count-1] = cid; */
        /* } */

    }
    count -= 1;
    if (count) {
        uint32_t loc_ = (cur_head + (count -1)) & q->qs_minus_1;
        uint32_t cpl_entry = ((nvm_cpl_t*)q->vaddr)[loc_].dword[2];
        uint16_t new_sq_head =  (cpl_entry & 0x0000ffff);
        uint32_t sq_move_count = 0;
        uint32_t cur_sq_head = sq->head.load(cuda::std::memory_order_relaxed);
        uint32_t loc = cur_sq_head & sq->qs_minus_1;
        //printf("+++new_sq_head: %llu\tcur_sq_head: %llu\tloc: %llu\tcpl_entry: %llx\n", (unsigned long long) new_sq_head, (unsigned long long) cur_sq_head, (unsigned long long) loc, (unsigned long long) cpl_entry);

        if (loc != new_sq_head) {
            for (; loc != new_sq_head; sq_move_count++, loc= ((loc+1)  & sq->qs_minus_1)) {
                sq->tickets[loc].val.fetch_add(1, cuda::std::memory_order_relaxed);
            }
            //printf("---new_sq_head: %llu\tcur_sq_head: %llu\tloc: %llu\tsq_move_count: %llu\n", (unsigned long long) new_sq_head, (unsigned long long) cur_sq_head, (unsigned long long) loc, (unsigned long long) sq_move_count);

            sq->head.fetch_add(sq_move_count, cuda::std::memory_order_acq_rel);
        }
    }
    return (count);

}

inline __device__
void clean_cids(nvm_queue_t* cq, nvm_queue_t* sq, uint32_t count) {
    for (size_t i  = 0; i < count; i++) {
        put_cid(sq, cq->clean_cid[i]);
    }
}

inline __device__
uint32_t move_head_sq(nvm_queue_t* q, uint32_t cur_head) {
    uint32_t count = 0;
//    uint32_t cur_head = q->head.load(cuda::std::memory_order_acquire);

    bool pass = true;
    //uint32_t old_head;
    while (pass) {
//        count++;

        uint64_t loc = (cur_head + count)&q->qs_minus_1;
        pass = (q->head_mark[loc].val.exchange(UNLOCKED, cuda::std::memory_order_relaxed)) == LOCKED;
        if (pass) {
            //uint32_t old_cur_head = cur_head;
            //cur_head = q->head.fetch_add(1, cuda::std::memory_order_acq_rel);
            q->tickets[loc].val.fetch_add(1, cuda::std::memory_order_relaxed);

            //cur_head++;
            count++;


        }


    }
//    if (count)
//	q->head.fetch_add(count, cuda::std::memory_order_release);
    /* for (uint32_t i = 0; i < count; i++) */
    /*     q->tickets[(cur_head + i) & q->qs_minus_1].val.fetch_add(1, cuda::std::memory_order_release); */
    return (count);

}

typedef ulonglong4 copy_type;

/**
 * @brief 用 ticket 预约 SQ 槽，写入命令并协作发布连续的就绪区间。
 * @param[in,out] sq 目的提交队列。
 * @param cmd 待写入的 NVMe SQE。
 * @param pc_tail 可选的额外 READ 协调计数器。
 * @param[out] cur_pc_tail 提供 pc_tail 时，用于记录所观察到的计数。
 * @return 该命令在 SQ 中的环内槽号。
 * @details 写好命令后设置 tail_mark。持有 tail_lock 的线程推进连续就绪的区间，并通过 MMIO 写 SQ doorbell。
 */
inline __device__
uint16_t sq_enqueue(nvm_queue_t* sq, nvm_cmd_t* cmd, cuda::atomic<uint64_t, cuda::thread_scope_device>* pc_tail =NULL, uint64_t * cur_pc_tail=NULL
#ifdef BAM_IO_PROFILE
                    , BamIoProbe* probe = nullptr
#endif
                    ) {

    //uint32_t mask = __activemask();
    //uint32_t active_count = __popc(mask);
    //uint32_t leader = __ffs(mask) - 1;
    //uint32_t lane = lane_id();
    uint32_t ticket;
#ifdef BAM_IO_PROFILE
    const uint64_t ticket_start_ns = probe ? bam_io_timestamp() : 0;
#endif
    ticket = sq->in_ticket.fetch_add(1, cuda::std::memory_order_relaxed);
#ifdef BAM_IO_PROFILE
    if (probe)
        probe->select_ticket(ticket, ticket_start_ns);
    const bool sampled = probe && probe->sampled;
    const bool track_lock = probe && probe->thread_sq_paths;
    const bool time_lock = sampled && track_lock;
    bool acquired_lock = false;
#endif
    /* if (lane == leader) { */
    /*     ticket = sq->in_ticket.fetch_add(active_count, cuda::std::memory_order_acquire); */
    /* } */

    /* ticket = __shfl_sync(mask, ticket, leader); */
    /* ticket += __popc(mask & ((1 << lane) - 1)); */

    uint32_t pos = ticket & (sq->qs_minus_1);
    uint64_t id = get_id(ticket, sq->qs_log2);

    //uint64_t k = 0;
    unsigned int ns = 8;
    uint32_t spins = 0;
    while ((sq->tickets[pos].val.load(cuda::std::memory_order_relaxed) != id) ) {
        check_swarmio_fault(sq, spins);
        /*if (k++ % 100 == 0)   {
            printf("tid: %llu\tpos: %llu\tticket: %llu\tid: %llu\ttickets_pos: %llu\tqueue_head: %llu\tqueue_tail: %llu\n",
                   (unsigned long long) threadIdx.x, (unsigned long long) pos,
                   (unsigned long long)ticket, (unsigned long long)id, (unsigned long long) (sq->tickets[pos].val.load(cuda::std::memory_order_acquire)),
                   (unsigned long long)(sq->head.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)), (unsigned long long)(sq->tail.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)));
                   }*/
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
    }

    ns = 8;
    while ((sq->tickets[pos].val.load(cuda::std::memory_order_acquire) != id) ) {
        check_swarmio_fault(sq, spins);
        /*if (k++ % 100 == 0)   {
            printf("tid: %llu\tpos: %llu\tticket: %llu\tid: %llu\ttickets_pos: %llu\tqueue_head: %llu\tqueue_tail: %llu\n",
                   (unsigned long long) threadIdx.x, (unsigned long long) pos,
                   (unsigned long long)ticket, (unsigned long long)id, (unsigned long long) (sq->tickets[pos].val.load(cuda::std::memory_order_acquire)),
                   (unsigned long long)(sq->head.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)), (unsigned long long)(sq->tail.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)));
                   }*/
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
    }

//    ulonglong4* queue_loc = ((ulonglong4*)(((nvm_cmd_t*)(sq->vaddr)) + pos));
//    ulonglong4* cmd_ = ((ulonglong4*)(cmd->dword));
//#pragma unroll
//    for (uint32_t i = 0; i < 64/sizeof(ulonglong4); i++) {
//        queue_loc[i] = cmd_[i];
//    }


/*     while (((pos+1) & sq->qs_minus_1) == (sq->head.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1))) { */
/* #if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__)) */
/*         __nanosleep(100); */
/* #endif */
/*     } */

#ifdef BAM_IO_PROFILE
    if (sampled)
        probe->sample.slot_ready_ns = bam_io_timestamp();
#endif
    copy_type* queue_loc = ((copy_type*)(((nvm_cmd_t*)(sq->vaddr)) + pos));
    copy_type* cmd_ = ((copy_type*)(cmd->dword));
    //printf("+++tid: %llu\tcid: %llu\tsq_loc: %llx\tpos: %llu\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) (cmd->dword[0] >> 16), (unsigned long long) queue_loc, (unsigned long long) pos);

    //printf("sq->loc: %p\n", queue_loc);
    //queue_loc[0] =   *((ulonglong4*) (cmd->dword+0));
    //queue_loc[1] =   *((ulonglong4*) (cmd->dword+8));
    //queue_loc->dword[0] = cmd->dword[0];
    //queue_loc->dword[1] = cmd->dword[1];
    //queue_loc->dword[6] = cmd->dword[6];
    //queue_loc->dword[7] = cmd->dword[7];

    //*((ulonglong4*) (queue_loc->dword+8)) =   *((ulonglong4*) (cmd->dword+8));
    //queue_loc->dword[8] = cmd->dword[8];
    //queue_loc->dword[9] = cmd->dword[9];
    //queue_loc->dword[10] = cmd->dword[10];
    //queue_loc->dword[11] = cmd->dword[11];
    //queue_loc->dword[12] = cmd->dword[12];

#ifdef BAM_IO_PROFILE
    const uint64_t copy_ns = time_lock ? bam_io_timestamp() : 0;
#endif
#pragma unroll
    for (uint32_t i = 0; i < 64/sizeof(copy_type); i++) {
        queue_loc[i] = cmd_[i];
    }
#ifdef BAM_IO_PROFILE
    if (time_lock)
        probe->sample.sqe_copy_ns = bam_io_timestamp() - copy_ns;
    if (sampled && !probe->view->sq_ready_ns)
        probe->sample.sqe_ready_ns = bam_io_timestamp();
#endif




    //uint32_t new_tail = pos;
    /*
    bool proceed = false;
    do {

        uint32_t cur_head = sq->head.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1);

        uint32_t check = (cur_head - 1)  & (sq->qs_minus_1);
        //uint32_t cur_head_mod = cur_head & (sq->qs_minus_1);
        //uint32_t size = (cur_head > new_tail) ? (sq->qs - cur_head + new_tail) : (new_tail - cur_head);
        proceed = check != pos;
        printf("here pos: %llu\n", (unsigned long long) pos);
    } while(!proceed);
    */
    //sq->tickets[pos].val.store(id + 1, cuda::std::memory_order_release);
    if (pc_tail) {
        *cur_pc_tail = pc_tail->load(cuda::std::memory_order_relaxed);
    }
#ifdef BAM_IO_PROFILE
    if (probe && probe->view->sq_ready_ns)
        probe->record_sq_ready(ticket);
    const uint64_t marked_ns = time_lock ? bam_io_timestamp() : 0;
#endif
    sq->tail_mark[pos].val.store(LOCKED, cuda::std::memory_order_release);
    /*     while (((pos+1) & sq->qs_minus_1) == (sq->head.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1))) { */
/* #if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__)) */
/*         __nanosleep(100); */
/* #endif */
/*     } */
    bool cont = true;
    ns = 8;
    cont = sq->tail_mark[pos].val.load(cuda::std::memory_order_relaxed) == LOCKED;
#ifdef BAM_IO_PROFILE
    const bool entered_poll = cont;
#endif
    while(cont) {
        check_swarmio_fault(sq, spins);
        bool new_cont = sq->tail_lock.load(cuda::std::memory_order_relaxed) == LOCKED;
        if (!new_cont) {
            new_cont = sq->tail_lock.fetch_or(LOCKED, cuda::std::memory_order_acquire) == LOCKED;
#ifdef BAM_IO_PROFILE
            if (sampled && (probe->view->sq_ready_ns || time_lock)) {
                ++probe->sample.sq_tail_lock_attempts;
                probe->sample.sq_tail_lock_failures += new_cont;
            }
#endif
            if(!new_cont) {
#ifdef BAM_IO_PROFILE
                acquired_lock = track_lock;
                const uint64_t acquired_ns = time_lock ? bam_io_timestamp() : 0;
#endif
                uint32_t cur_tail = sq->tail.load(cuda::std::memory_order_relaxed);

                uint32_t tail_move_count = move_tail(sq, cur_tail);
#ifdef BAM_IO_PROFILE
                const uint64_t scanned_ns = time_lock && tail_move_count ? bam_io_timestamp() : 0;
                if (time_lock && !tail_move_count)
                    ++probe->sample.sq_empty_locks;
                uint64_t doorbell_ns = 0;
                BamIoMmioTiming mmio{};
#endif

                if (tail_move_count) {
                    uint32_t new_tail = cur_tail + tail_move_count;
                    uint32_t new_db = (new_tail) & (sq->qs_minus_1);
                    if (pc_tail) {
                        *cur_pc_tail = pc_tail->load(cuda::std::memory_order_acquire);
                    }
//                    *(sq->db) = new_db;
#ifdef BAM_IO_PROFILE
                    const bool in_window = probe && probe->records_publication(cur_tail, new_tail);
                    if (time_lock) {
                        const auto issue = bam_io_timed_doorbell(sq->db, new_db);
                        ++probe->sample.sq_productive_locks;
                        probe->sample.sq_lock_scan_ns += scanned_ns - acquired_ns;
                        probe->sample.sq_lock_to_db_ns += issue.before_ns - acquired_ns;
                        probe->sample.sq_mmio_instruction_ns += issue.after_ns - issue.before_ns;
                        if (in_window) {
                            doorbell_ns = issue.before_ns;
                            if (probe->view->sq_mmio)
                                mmio = issue;
                        }
                    } else if (in_window && probe->view->sq_mmio) {
                        mmio = bam_io_timed_doorbell(sq->db, new_db);
                        doorbell_ns = mmio.before_ns;
                    } else {
                        if (in_window)
                            doorbell_ns = bam_io_timestamp();
#endif
                        asm volatile ("st.mmio.relaxed.sys.global.u32 [%0], %1;" :: "l"(sq->db),"r"(new_db) : "memory");
#ifdef BAM_IO_PROFILE
                    }
#endif

                    //sq->tail_copy.store(new_tail, cuda::std::memory_order_release);
//	            printf("wrote SQ_db: %llu\tcur_tail: %llu\tmove_count: %llu\tsq_tail: %llu\tsq_head: %llu\n", (unsigned long long) new_db, (unsigned long long) cur_tail, (unsigned long long) tail_move_count, (unsigned long long) (new_tail),  (unsigned long long)(sq->head.load(cuda::std::memory_order_acquire)));
                    sq->tail.store(new_tail, cuda::std::memory_order_release);
                    //cont = false;
                }
                sq->tail_lock.store(UNLOCKED, cuda::std::memory_order_release);
#ifdef BAM_IO_PROFILE
                if (probe && tail_move_count)
                    probe->record_sq_doorbell(cur_tail + tail_move_count, tail_move_count, doorbell_ns, mmio);
#endif
            }
        }
#ifdef BAM_IO_PROFILE
        if (sampled && new_cont)
            ++probe->sample.sq_tail_lock_waits;
#endif
        cont = sq->tail_mark[pos].val.load(cuda::std::memory_order_relaxed) == LOCKED;
        if (cont) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
            __nanosleep(ns);
            if (ns < 256) {
                ns *= 2;
            }
#endif
        }

    }



#ifdef BAM_IO_PROFILE
    if (track_lock) {
        const auto path = acquired_lock ? bam_sq_lock_acquired
                                        : (entered_poll ? bam_sq_lock_peer_polled : bam_sq_lock_peer_immediate);
        *probe->thread_sq_paths |= path;
        if (time_lock) {
            probe->sample.sq_lock_path = path;
            probe->sample.sq_mark_to_return_ns = bam_io_timestamp() - marked_ns;
        }
    }
#endif
    sq->tickets[pos].val.fetch_add(1, cuda::std::memory_order_acq_rel);
    return pos;

}

inline __device__
void sq_dequeue(nvm_queue_t* sq, uint16_t pos) {

    sq->head_mark[pos].val.store(LOCKED, cuda::std::memory_order_relaxed);
    bool cont = true;
    unsigned int ns = 8;
    cont = sq->head_mark[pos].val.load(cuda::std::memory_order_relaxed) == LOCKED;
    while (cont) {
            bool new_cont = sq->head_lock.exchange(LOCKED, cuda::std::memory_order_acquire) == LOCKED;
            if (!new_cont){
                uint32_t cur_head = sq->head.load(cuda::std::memory_order_relaxed);;

                uint32_t head_move_count = move_head_sq(sq, cur_head);
                //(void) head_move_count;
                if (head_move_count) {
                    sq->head.store(cur_head + head_move_count, cuda::std::memory_order_relaxed);
                    //for (uint16_t i = 0; i < head_move_count; i++)
                    //   sq->tickets[(cur_head+i) & sq->qs_minus_1].val.fetch_add(1, cuda::std::memory_order_release);
                    //cont = false;
  //              printf("sq cur_head: %llu\thead_move_count: %llu\tnew_head: %llu\n", (unsigned long long) cur_head, (unsigned long long) head_move_count, (unsigned long long) (cur_head+head_move_count));

                }

                /* if (head_move_count) { */
                /*     uint32_t new_head = cur_head + head_move_count; */
                /*     //printf("sq new_head: %llu\n", (unsigned long long) new_head); */
                /*     sq->head.store(new_head, cuda::std::memory_order_release); */
                /* } */
                sq->head_lock.store(UNLOCKED, cuda::std::memory_order_release);
            }
            cont = sq->head_mark[pos].val.load(cuda::std::memory_order_relaxed) == LOCKED;
            if (cont) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
                __nanosleep(ns);
                if (ns < 256) {
                    ns *= 2;
                }
#endif

            }
    }



}

/**
 * @brief 自当前 CQ head 起轮询，匹配待等候的 CID 和所处轮次的 phase。
 * @param cq 待轮询的完成环。
 * @param search_cid 目标命令标识。
 * @param[out] loc_ 匹配 CQE 的逻辑位置，包含环回轮次。
 * @param[out] cq_head 此次匹配时观察到的 CQ head。
 * @return 匹配 CQE 的环内槽号。
 * @warning 命中时会写入两个输出参数，调用者须传有效指针。当前轮询没有请求超时退出。
 */
inline __device__
uint32_t cq_poll(nvm_queue_t* cq, uint16_t search_cid, uint32_t* loc_ = NULL, uint32_t* cq_head = NULL
#ifdef BAM_IO_PROFILE
                 , BamIoProbe* probe = nullptr
#endif
                 ) {
    uint64_t j = 0;
    uint32_t spins = 0;
    unsigned int ns = 8;
#ifdef BAM_IO_PROFILE
    const bool sampled = probe && probe->sampled;
    const uint64_t poll_start_ns = sampled ? bam_io_timestamp() : 0;
    uint64_t phase_misses = 0;
    uint64_t other_cids = 0;
#endif
    //uint64_t tid = threadIdx.x + blockIdx.x * blockDim.x;
    //printf("---tid: %llu\tcid: %llu\tcq_start: %llx\n", (unsigned long long) (threadIdx.x+blockIdx.x*blockDim.x), (unsigned long long) (search_cid), (uint64_t) cq->vaddr);
    while (true) {
        check_swarmio_fault(cq, spins);
        uint32_t head = cq->head.load(cuda::std::memory_order_relaxed);

        for (size_t i = 0; i < cq->qs_minus_1; i++) {
            uint32_t cur_head = head + i;
            bool search_phase = ((~(cur_head >> cq->qs_log2)) & 0x01);
            uint32_t loc = cur_head & (cq->qs_minus_1);
            uint32_t cpl_entry = ((nvm_cpl_t*)cq->vaddr)[loc].dword[3];
            uint32_t cid = (cpl_entry & 0x0000ffff);
            bool phase = (cpl_entry & 0x00010000) >> 16;
#ifdef BAM_IO_PROFILE
            if (sampled) {
                phase_misses += (phase != search_phase);
                other_cids += (phase == search_phase && cid != search_cid);
            }
#endif
//             if (j % 10000000 == 0)

/*                 printf("qs_log2: %llu\thead: %llu\tcur_head: %llu\tsearch_cid: %llu\tsearch_phase: %llu\tcq->loc: %p\tcq->qs: %llu\ti: %llu\tj: %llu\tcid: %llu\tphase:%llu\tmark: %llu\n",
                        (unsigned long long) cq->qs_log2,
                        (unsigned long long)head, (unsigned long long) cur_head, (unsigned long long) search_cid, (unsigned long long) search_phase, ((volatile nvm_cpl_t*)cq->vaddr)+loc,
                        (unsigned long long) cq->qs, (unsigned long long) i, (unsigned long long) j, (unsigned long long) cid, (unsigned long long) phase,
                        (unsigned long long) cq->head_mark[loc].val.load(cuda::std::memory_order_acquire));
*/
//            if ((cid == search_cid) && (phase == search_phase) && (cq->head_mark[loc].load(cuda::std::memory_order_acquire) == UNLOCKED)){
            if ((cid == search_cid) && (phase == search_phase)){
                 //if ((cpl_entry >> 17) != 0)
                 //     printf("NVM Error: %llx\tcid: %llu\n", (unsigned long long) (cpl_entry >> 17), (unsigned long long) search_cid);
                if (cq_head)
                    *cq_head = head;
                if (loc_)
                    *loc_ = cur_head;
#ifdef BAM_IO_PROFILE
                if (sampled)
                    probe->record_completion(bam_io_timestamp() - poll_start_ns,
                                             phase_misses, other_cids, cpl_entry >> 17);
#endif
                return loc;
            }
            if (phase != search_phase)
                break;
            //__nanosleep(1000);
        }
        j++;
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
         __nanosleep(ns);
         if (ns < 256) {
             ns *= 2;
         }
#endif
    }
}

/**
 * @brief 标记一个 CQE 已消费，合并推进 CQ head 并用 MMIO 归还 CQ 空间。
 * @param[in,out] cq 目标完成环。
 * @param pos 已消费 CQE 的环内槽号。
 * @param[in,out] sq 用 CQE 的 SQ head 信息更新的提交队列。
 * @param loc_ cq_poll 返回的完成项逻辑位置。
 * @param cur_head_ cq_poll 匹配时观察到的 CQ head。
 * @param probe 可选插桩上下文，用于记录 CQ doorbell 写入耗时。
 */
inline __device__
void cq_dequeue(nvm_queue_t* cq, uint16_t pos, nvm_queue_t* sq, uint32_t loc_ = 0, uint32_t cur_head_ = 0
#ifdef BAM_IO_PROFILE
                , BamIoProbe* probe = nullptr
#endif
                ) {
    cq->tail.fetch_add(1, cuda::std::memory_order_acq_rel);

    unsigned int ns = 8;
    uint32_t spins = 0;
    while ((cq->pos_locks[pos].val.load(cuda::std::memory_order_relaxed) != 0) ) {
        check_swarmio_fault(cq, spins);
        /*if (k++ % 100 == 0)   {
            printf("tid: %llu\tpos: %llu\tticket: %llu\tid: %llu\ttickets_pos: %llu\tqueue_head: %llu\tqueue_tail: %llu\n",
                   (unsigned long long) threadIdx.x, (unsigned long long) pos,
                   (unsigned long long)ticket, (unsigned long long)id, (unsigned long long) (sq->tickets[pos].val.load(cuda::std::memory_order_acquire)),
                   (unsigned long long)(sq->head.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)), (unsigned long long)(sq->tail.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)));
                   }*/
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
    }

    ns = 8;
    while ((cq->pos_locks[pos].val.fetch_or(1, cuda::std::memory_order_acquire) != 0) ) {
        check_swarmio_fault(cq, spins);
        /*if (k++ % 100 == 0)   {
            printf("tid: %llu\tpos: %llu\tticket: %llu\tid: %llu\ttickets_pos: %llu\tqueue_head: %llu\tqueue_tail: %llu\n",
                   (unsigned long long) threadIdx.x, (unsigned long long) pos,
                   (unsigned long long)ticket, (unsigned long long)id, (unsigned long long) (sq->tickets[pos].val.load(cuda::std::memory_order_acquire)),
                   (unsigned long long)(sq->head.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)), (unsigned long long)(sq->tail.load(cuda::std::memory_order_acquire) & (sq->qs_minus_1)));
                   }*/
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
    }

    //uint32_t pos = cq_poll(cq, cid);
    cq->head_mark[pos].val.store(LOCKED, cuda::std::memory_order_release);


    bool cont = true;
    ns = 8;
    cont = cq->head_mark[pos].val.load(cuda::std::memory_order_relaxed) == LOCKED;
    while (cont) {
            check_swarmio_fault(cq, spins);
            bool new_cont = cq->head_lock.fetch_or(LOCKED, cuda::std::memory_order_acquire) == LOCKED;
            if (!new_cont) {
                uint32_t cur_head = cq->head.load(cuda::std::memory_order_relaxed);;

                uint32_t head_move_count = move_head_cq(cq, cur_head, sq);
#ifdef BAM_IO_PROFILE
                BamIoMmioTiming mmio{};
#endif
                //printf("cq head_move_count: %llu\n", (unsigned long long) head_move_count);

                if (head_move_count) {
                    uint32_t new_head = cur_head + head_move_count;

                    uint32_t new_db = (new_head) & (cq->qs_minus_1);

                    //*(cq->db) = new_db;
#ifdef BAM_IO_PROFILE
                    const bool sample_mmio = probe && probe->sampled && probe->thread_sq_paths;
                    if (sample_mmio || (probe && probe->view->cq_mmio && probe->records_publication(cur_head, new_head))) {
                        mmio = bam_io_timed_doorbell(cq->db, new_db);
                        if (sample_mmio) {
                            ++probe->sample.cq_mmio_samples;
                            probe->sample.cq_mmio_ns += mmio.after_ns - mmio.before_ns;
                        }
                    } else
#endif
                        asm volatile ("st.mmio.relaxed.sys.global.u32 [%0], %1;" :: "l"(cq->db),"r"(new_db) : "memory");

		    //cq->head_copy.store(new_head, cuda::std::memory_order_release);
//                    printf("wrote CQ_db: %llu\tcur_head: %llu\tmove_count: %llu\tcq_head: %llu\tcq_tail: %llu\n", (unsigned long long) new_db, (unsigned long long) cur_head, (unsigned long long) head_move_count, (unsigned long long) (new_head),  (unsigned long long)(cq->tail.load(cuda::std::memory_order_acquire)));
                    cq->head.store(new_head, cuda::std::memory_order_release);//axed);

                    //clean_cids(cq, sq, head_move_count);
                    //cont = false;
                }
                cq->head_lock.store(UNLOCKED, cuda::std::memory_order_release);
#ifdef BAM_IO_PROFILE
                if (mmio.before_ns != 0 && probe->view->cq_mmio && probe->records_publication(cur_head, cur_head + head_move_count))
                    probe->record_cq_doorbell(cur_head, cur_head + head_move_count, mmio);
#endif
            }
            cont = cq->head_mark[pos].val.load(cuda::std::memory_order_relaxed) == LOCKED;
            if (cont) {
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
                __nanosleep(ns);
                if (ns < 256) {
                    ns *= 2;
                }
#endif
            }
    }


	uint64_t j = 0;
    uint32_t new_head = cq->head.load(cuda::std::memory_order_relaxed);
    ns = 8;
//    uint32_t cur_head_mod = cur_head_ & (cq->qs_minus_1);
    do {
        check_swarmio_fault(cq, spins);
        //      uint32_t new_head_mod = new_head & (cq->qs_minus_1);

        if (new_head > cur_head_) {
            if ((loc_ >= cur_head_) && (loc_ < new_head))
                break;


        }
        else if (new_head < cur_head_) {
            if ((loc_ >= cur_head_))
                break;
            if (loc_ < new_head)
                break;
        }

        j++;
        new_head = cq->head.load(cuda::std::memory_order_relaxed);
#if defined(__CUDACC__) && (__CUDA_ARCH__ >= 700 || !defined(__CUDA_ARCH__))
        __nanosleep(ns);
        if (ns < 256) {
            ns *= 2;
        }
#endif
    } while(true);

    cq->pos_locks[pos].val.store(0, cuda::std::memory_order_release);
#ifdef BAM_IO_PROFILE
    if (probe && probe->sampled && probe->sample.cq_mmio_samples)
        probe->view->samples[probe->sample_index] = probe->sample;
#endif
}

//#ifndef __CUDACC__
//#undef __device__
//#undef __host__
//#undef __forceinline__
//#endif

#endif // __NVM_PARALLEL_QUEUE_H_
