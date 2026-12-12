#include <cuda_runtime.h>
#include <cuda/atomic>

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <csignal>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <bam_io_profile.h>
#include <ctrl.h>
#include <event.h>
#include <nvm_cmd.h>
#include <nvm_parallel_queue.h>

#include <nvm_cqe.h>

#include "page_workload.cuh"

namespace async_bench {

using bam_nvme::decode_completion;
using bam_nvme::phase_matches;
using bam_nvme::sq_head_distance;

constexpr uint32_t page_bytes = 4096;
constexpr uint32_t cid_count = 65536;
constexpr uint32_t latency_stride = 64;

enum class Mode { queue, saturation, verify, page, page_verify, throughput };
enum CommandStage : uint32_t { free_command, main_read, waiting_for_extra, extra_read };
enum SlotState : uint32_t { pending, needs_extra, complete, failed };

using AtomicWord = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;

struct Command {
    uint32_t stage;
    uint32_t slot;
};

struct Slot {
    uint32_t state;
    uint32_t request;
    uint32_t page;
    uint16_t cid;
    uint64_t started_ns;
};

struct QueueStats {
    uint32_t published;
    uint32_t terminal;
    uint32_t main_submitted;
    uint32_t extra_submitted;
    uint32_t full_waves;
    uint32_t extra_in_full_waves;
    uint32_t consumed;
    uint32_t cid_released;
    uint32_t leaked_cids;
    uint32_t sq_slots_reclaimed;
    uint32_t cq_doorbells;
    uint32_t device_errors;
    uint32_t first_device_status;
    uint32_t injected_errors;
    uint32_t failed_requests;
    uint32_t checked_pages;
    uint32_t mismatched_pages;
    uint64_t phase_checks;
    uint64_t phase_misses;
};

struct Bench {
    QueuePair* qps;
    Command* commands;
    Slot* slots;
    QueueStats* stats;
    const uint64_t* prp;
    const uint32_t* data;
    const uint32_t* reference;
    uint64_t* latency;
    uint64_t first_lba;
    uint32_t qps_count;
    uint32_t window;
    uint32_t requests;
    uint32_t pages;
    uint32_t blocks_per_page;
    uint32_t samples_per_qp;
    bool extra;
    bool inject_error;
};

__device__ void submit_read(const Bench& bench, uint32_t q, uint32_t slot_idx, bool extra)
{
    auto& qp = bench.qps[q];
    const size_t index = static_cast<size_t>(q) * bench.window + slot_idx;
    auto& slot = bench.slots[index];
    auto& command = bench.commands[static_cast<size_t>(q) * cid_count + slot.cid];

    nvm_cmd_t cmd{};
    nvm_cmd_header(&cmd, slot.cid, NVM_IO_READ, qp.nvmNamespace);
    nvm_cmd_data_ptr(&cmd, bench.prp[index], 0);
    nvm_cmd_rw_blks(&cmd, bench.first_lba + uint64_t(slot.page) * bench.blocks_per_page,
                    extra ? 1 : bench.blocks_per_page);
    command.slot = slot_idx;
    AtomicWord(command.stage).store(extra ? extra_read : main_read, cuda::std::memory_order_release);
    sq_enqueue(&qp.sq, &cmd);
}

__device__ void verify_page(const Bench& bench, uint32_t q, uint32_t offset, const Slot& slot)
{
    const uint32_t words = page_bytes / sizeof(uint32_t);
    const auto* actual = bench.data + (static_cast<size_t>(q) * bench.window + offset) * words;
    const auto* expected = bench.reference + static_cast<size_t>(slot.page) * words;
    auto& stats = bench.stats[q];
    ++stats.checked_pages;
    for (uint32_t word = 0; word < words; ++word) {
        if (actual[word] != expected[word]) {
            if (stats.mismatched_pages++ == 0) {
                printf("data mismatch qp=%u request=%u page=%u word=%u got=%08x expected=%08x\n",
                       q, slot.request, slot.page, word, actual[word], expected[word]);
            }
            break;
        }
    }
}

__device__ void produce(const Bench& bench, uint32_t q)
{
    auto& qp = bench.qps[q];
    auto& stats = bench.stats[q];
    auto* slots = bench.slots + static_cast<size_t>(q) * bench.window;
    uint32_t spins = 0;

    for (uint32_t first = 0, wave = 0; first < bench.requests; ++wave) {
        const uint32_t remaining = bench.requests - first;
        const uint32_t count = remaining < bench.window ? remaining : bench.window;
        const uint32_t end = first + count;

        // One producer per QP. The window leaves one SQ slot beyond the ordinary budget.
        for (uint32_t i = 0; i < count; ++i) {
            check_swarmio_fault(&qp.sq, spins);
            auto& slot = slots[i];
            slot.state = pending;
            slot.request = first + i;
            slot.page = (q + i + wave) % bench.pages;
            slot.cid = get_cid(&qp.sq);
            slot.started_ns = slot.request % latency_stride == 0 ? bam_io_timestamp() : 0;
            submit_read(bench, q, i, false);
            ++stats.main_submitted;
        }
        if (bench.extra) {
            if (count == bench.window)
                ++stats.full_waves;
            AtomicWord(stats.published).store(end, cuda::std::memory_order_release);

            // CQ owns completion. The producer alone publishes both kinds of SQE.
            for (uint32_t i = 0; i < count; ++i) {
                uint32_t state;
                while ((state = AtomicWord(slots[i].state).load(cuda::std::memory_order_acquire)) == pending) {
                    check_swarmio_fault(&qp.sq, spins);
                    __nanosleep(64);
                }
                if (state == needs_extra) {
                    submit_read(bench, q, i, true);
                    ++stats.extra_submitted;
                    stats.extra_in_full_waves += count == bench.window;
                }
            }
        }

        // Leave all per-request results untouched until CQ drains this entire wave.
        while (AtomicWord(stats.terminal).load(cuda::std::memory_order_acquire) < end) {
            check_swarmio_fault(&qp.sq, spins);
            __nanosleep(64);
        }
        for (uint32_t i = 0; i < count; ++i) {
            if (AtomicWord(slots[i].state).load(cuda::std::memory_order_acquire) == failed)
                ++stats.failed_requests;
            else if (bench.reference)
                verify_page(bench, q, i, slots[i]);
        }
        first = end;
    }
}

__device__ void consume(const Bench& bench, uint32_t q)
{
    auto& qp = bench.qps[q];
    auto& cq = qp.cq;
    auto& sq = qp.sq;
    auto& stats = bench.stats[q];
    auto* slots = bench.slots + static_cast<size_t>(q) * bench.window;
    auto* commands = bench.commands + static_cast<size_t>(q) * cid_count;
    const auto* entries = static_cast<const volatile nvm_cpl_t*>(cq.vaddr);
    const uint32_t budget = cq.qs_minus_1 < 8 ? cq.qs_minus_1 : 8;
    uint32_t head = 0;
    uint32_t terminal = 0;
    uint32_t admitted = 0;
    uint32_t spins = 0;

    while (terminal < bench.requests) {
        check_swarmio_fault(&cq, spins);
        if (bench.extra && terminal == admitted) {
            const uint32_t remaining = bench.requests - terminal;
            const uint32_t wave_end = terminal + (remaining < bench.window ? remaining : bench.window);
            // Force a full initial burst for each wave before allowing SQ reclamation.
            if (AtomicWord(stats.published).load(cuda::std::memory_order_acquire) < wave_end) {
                __nanosleep(64);
                continue;
            }
            admitted = wave_end;
        }

        const uint32_t start = head;
        for (uint32_t i = 0; i < budget; ++i) {
            const auto& entry = entries[head & cq.qs_minus_1];
            const uint32_t dw3 = entry.dword[3];
            ++stats.phase_checks;
            if (!phase_matches(dw3, head, cq.qs_log2)) {
                ++stats.phase_misses;
                break;
            }
            const auto cqe = decode_completion(entry.dword[2], dw3);
            auto& command = commands[cqe.cid];
            const auto stage = AtomicWord(command.stage).load(cuda::std::memory_order_acquire);
            const uint32_t sq_head = sq.head.load(cuda::std::memory_order_relaxed);
            const uint32_t advance = sq_head_distance(sq_head, cqe.sqhd, sq.qs_minus_1);
            if (cqe.sqid != qp.qp_id || cqe.sqhd >= sq.qs || advance > bench.window ||
                (stage != main_read && stage != extra_read) || command.slot >= bench.window) {
                printf("invalid CQE qp=%u head=%u sqid=%u sqhd=%u cid=%u stage=%u sq_head=%u\n",
                       q, head, unsigned(cqe.sqid), unsigned(cqe.sqhd), unsigned(cqe.cid), stage, sq_head);
                // Leave mappings live. The host watchdog will request a controller drain.
                return;
            }

            // Reclaim SQ slots by SQHD, independently of the completed command's CID.
            for (uint32_t j = 0; j < advance; ++j)
                sq.tickets[(sq_head + j) & sq.qs_minus_1].val.fetch_add(1, cuda::std::memory_order_relaxed);
            if (advance)
                sq.head.store(sq_head + advance, cuda::std::memory_order_release);
            stats.sq_slots_reclaimed += advance;
            ++stats.consumed;

            auto& slot = slots[command.slot];
            const bool injected = !cqe.status && bench.inject_error && q == 0 && slot.request == 0;
            if (cqe.status && stats.device_errors++ == 0)
                stats.first_device_status = cqe.status;
            stats.injected_errors += injected;
            if (!cqe.status && !injected && bench.extra && stage == main_read) {
                AtomicWord(command.stage).store(waiting_for_extra, cuda::std::memory_order_relaxed);
                AtomicWord(slot.state).store(needs_extra, cuda::std::memory_order_release);
            } else {
                if (slot.request % latency_stride == 0) {
                    bench.latency[static_cast<size_t>(q) * bench.samples_per_qp +
                                  slot.request / latency_stride] = bam_io_timestamp() - slot.started_ns;
                }
                AtomicWord(command.stage).store(free_command, cuda::std::memory_order_relaxed);
                put_cid(&sq, cqe.cid);
                ++stats.cid_released;
                AtomicWord(slot.state).store(cqe.status || injected ? failed : complete,
                                             cuda::std::memory_order_release);
                ++terminal;
            }
            ++head;
        }

        if (head != start) {
            const uint32_t doorbell = head & cq.qs_minus_1;
            asm volatile("st.mmio.relaxed.sys.global.u32 [%0], %1;"
                         :: "l"(cq.db), "r"(doorbell) : "memory");
            cq.head.store(head, cuda::std::memory_order_release);
            ++stats.cq_doorbells;
            AtomicWord(stats.terminal).store(terminal, cuda::std::memory_order_release);
        } else {
            __nanosleep(64);
        }
    }
}

__global__ void run_benchmark(Bench bench, uint32_t cq_blocks)
{
    const bool service = blockIdx.x < cq_blocks;
    const uint32_t block = service ? blockIdx.x : blockIdx.x - cq_blocks;
    const uint32_t q = block * blockDim.x + threadIdx.x;
    if (q >= bench.qps_count)
        return;
    if (service)
        consume(bench, q);
    else
        produce(bench, q);
}

__global__ void audit_cids(Bench bench)
{
    const uint32_t q = blockIdx.x;
    auto& sq = bench.qps[q].sq;
    auto* commands = bench.commands + static_cast<size_t>(q) * cid_count;
    uint32_t leaked = 0;
    for (uint32_t cid = threadIdx.x; cid < cid_count; cid += blockDim.x) {
        leaked += sq.cid[cid].val.load(cuda::std::memory_order_relaxed) != UNLOCKED ||
                  AtomicWord(commands[cid].stage).load(cuda::std::memory_order_relaxed) != free_command;
    }
    if (leaked)
        atomicAdd(&bench.stats[q].leaked_cids, leaked);
}

}  // namespace async_bench

namespace {

using namespace async_bench;

struct Options {
    std::string device;
    std::string reference;
    Mode mode = Mode::queue;
    uint64_t lba = 0;
    uint32_t gpu = 0;
    uint32_t nsid = 1;
    uint32_t qps = 1;
    uint32_t queue_depth = 16;
    uint32_t window = 0;
    uint32_t requests = 256;
    uint32_t pages = 16;
    uint32_t threads = 0;
    uint32_t block_threads = 64;
    uint32_t cq_blocks = 1;
    uint32_t timeout_seconds = 60;
    bool inject_error = false;
    bam_async::ReaderOptions reader;
};

bool page_mode(Mode mode) { return mode == Mode::page || mode == Mode::page_verify || mode == Mode::throughput; }
bool verifies_data(Mode mode) { return mode == Mode::verify || mode == Mode::page_verify; }

void usage()
{
    std::cout << "nvm-async-io-bench --device /dev/libnvm0 [options]\n"
              << "  --mode queue|saturation|verify|page|page-verify|throughput   default: queue\n"
              << "  --gpu N --nsid N --qps N --queue-depth N --requests N\n"
              << "  --window N                      limit in-flight requests per application lane in page modes\n"
              << "                                  limit DMA slots per QP in queue/saturation/verify\n"
              << "  --threads N --block-threads N   throughput application lanes and CUDA block size\n"
              << "  --io-bytes 512|4096             main READ size in throughput mode (default: 4096)\n"
              << "  --cq-blocks 1|2 --lba N --pages N --timeout-seconds N\n"
              << "  --reference FILE                required in verify and page-verify modes\n"
              << "  --sq-mode direct|dedicated --sq-batch N --sq-wait-us N  (page modes)\n"
              << "  --sq-publish-profile          sample SQ publish delay and count app tail-lock CAS\n"
              << "  --sq-publish-breakdown        split SQ delay into predecessor and publisher wait\n"
              << "  --stage-profile-stride N      sample device stages and record service block placement\n"
              << "  --extra-batch N --extra-wait-us N   follow-up READ limits per QP (page modes, defaults: 1 and 4)\n"
              << "  --controller-extra-threshold N    group main CQEs across QPs (page modes, opt-in)\n"
              << "  --cache-slots N --cache-ways N --request-slots N        (page modes)\n"
              << "  --inject-error                  queue mode only\n"
              << "  Defaults: gpu=0 nsid=1 qps=1 queue-depth=16 requests=256 per QP or application lane\n"
              << "            cq-blocks=1 lba=0 pages=16 timeout-seconds=60\n";
}

uint64_t number(const std::string& value, const std::string& option, uint64_t min, uint64_t max)
{
    uint64_t result = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, result);
    if (parsed.ec != std::errc{} || parsed.ptr != end || result < min || result > max)
        throw std::runtime_error("Invalid value for " + option + ": " + value);
    return result;
}

bool power_of_two(uint32_t value)
{
    return value && (value & (value - 1)) == 0;
}

Options parse(int argc, char** argv)
{
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--sq-publish-profile" || option == "--sq-publish-breakdown") {
            opts.reader.sq_publish_profile = true;
            if (option == "--sq-publish-breakdown")
                opts.reader.sq_publish_breakdown = true;
            continue;
        }
        if (option == "--inject-error") {
            opts.inject_error = true;
            continue;
        }
        if (++i == argc)
            throw std::runtime_error("Missing value for " + option);
        const std::string value = argv[i];
        if (option == "--device")
            opts.device = value;
        else if (option == "--reference")
            opts.reference = value;
        else if (option == "--mode") {
            if (value == "queue")
                opts.mode = Mode::queue;
            else if (value == "saturation")
                opts.mode = Mode::saturation;
            else if (value == "verify")
                opts.mode = Mode::verify;
            else if (value == "page")
                opts.mode = Mode::page;
            else if (value == "page-verify")
                opts.mode = Mode::page_verify;
            else if (value == "throughput")
                opts.mode = Mode::throughput;
            else
                throw std::runtime_error("Invalid mode: " + value);
        } else if (option == "--gpu")
            opts.gpu = number(value, option, 0, INT32_MAX);
        else if (option == "--nsid")
            opts.nsid = number(value, option, 1, UINT32_MAX - 1u);
        else if (option == "--qps")
            opts.qps = number(value, option, 1, 256);
        else if (option == "--queue-depth")
            opts.queue_depth = number(value, option, 4, 4096);
        else if (option == "--window")
            opts.window = number(value, option, 1, 4096);
        else if (option == "--requests")
            opts.requests = number(value, option, 1, UINT32_MAX / 4u);
        else if (option == "--threads")
            opts.threads = number(value, option, 1, UINT32_MAX);
        else if (option == "--block-threads")
            opts.block_threads = number(value, option, 32, 1024);
        else if (option == "--io-bytes") {
            const auto bytes = number(value, option, 512, page_bytes);
            if (bytes != 512 && bytes != page_bytes)
                throw std::runtime_error("--io-bytes must be 512 or 4096");
            opts.reader.page_bytes = uint32_t(bytes);
        } else if (option == "--cq-blocks")
            opts.cq_blocks = number(value, option, 1, 2);
        else if (option == "--lba")
            opts.lba = number(value, option, 0, UINT64_MAX);
        else if (option == "--pages")
            opts.pages = number(value, option, 2, 1u << 30);
        else if (option == "--timeout-seconds")
            opts.timeout_seconds = number(value, option, 1, 86400);
        else if (option == "--sq-mode") {
            if (value == "direct")
                opts.reader.sq_mode = bam_async::SqMode::direct;
            else if (value == "dedicated")
                opts.reader.sq_mode = bam_async::SqMode::dedicated;
            else
                throw std::runtime_error("Invalid SQ mode: " + value);
        } else if (option == "--sq-batch")
            opts.reader.sq_batch = number(value, option, 1, 65535);
        else if (option == "--sq-wait-us")
            opts.reader.sq_wait_ns = number(value, option, 1, 1000000) * 1000;
        else if (option == "--stage-profile-stride")
            opts.reader.stage_stride = number(value, option, 1, 1048576);
        else if (option == "--extra-batch")
            opts.reader.extra_batch = number(value, option, 1, bam_async::max_extra_batch);
        else if (option == "--extra-wait-us")
            opts.reader.extra_wait_ns = number(value, option, 1, 1000000) * 1000;
        else if (option == "--controller-extra-threshold")
            opts.reader.controller_extra_threshold = number(value, option, 1, UINT32_MAX);
        else if (option == "--cache-slots")
            opts.reader.cache_slots = number(value, option, 1, 65536);
        else if (option == "--cache-ways")
            opts.reader.cache_ways = number(value, option, 1, 32);
        else if (option == "--request-slots")
            opts.reader.request_count = number(value, option, 1, 1048576);
        else
            throw std::runtime_error("Unknown argument: " + option);
    }
    if (opts.device.empty())
        throw std::runtime_error("--device is required");
    if (!power_of_two(opts.queue_depth))
        throw std::runtime_error("--queue-depth must be a power of two");
    if (verifies_data(opts.mode) != !opts.reference.empty())
        throw std::runtime_error("--reference is required and only accepted in verify and page-verify modes");
    if (opts.inject_error && opts.mode != Mode::queue)
        throw std::runtime_error("--inject-error is available only in queue mode");
    if (opts.reader.sq_publish_profile && !page_mode(opts.mode))
        throw std::runtime_error("SQ publish diagnostics are available only in page modes");
    if (opts.reader.stage_stride && opts.mode != Mode::throughput)
        throw std::runtime_error("Stage diagnostics require throughput mode");
    if (!page_mode(opts.mode) && (opts.reader.extra_batch != 1 || opts.reader.extra_wait_ns != 4000 ||
                                  opts.reader.controller_extra_threshold))
        throw std::runtime_error("Follow-up READ batching is available only in page modes");
    if (opts.mode == Mode::throughput) {
#ifdef BAM_IO_PROFILE
        throw std::runtime_error("Throughput mode requires a BAM_IO_PROFILE=OFF build");
#endif
        if (!opts.threads || opts.block_threads % 32 || opts.cq_blocks != 1)
            throw std::runtime_error("Throughput requires --threads and a warp-aligned --block-threads; service blocks are computed automatically");
        if (!power_of_two(opts.pages) || uint64_t(opts.threads) * opts.requests > opts.pages)
            throw std::runtime_error("Throughput requires power-of-two --pages covering --threads * --requests unique reads");
    } else {
        if (opts.threads || opts.block_threads != 64)
            throw std::runtime_error("--threads and --block-threads are available only in throughput mode");
        if (opts.reader.page_bytes != page_bytes)
            throw std::runtime_error("512 B reads are available only in throughput mode");
        if (opts.pages > 65536)
            throw std::runtime_error("--pages exceeds the limit for this mode");
    }
    return opts;
}

std::vector<uint32_t> read_reference(const Options& opts)
{
    if (!verifies_data(opts.mode))
        return {};

    const size_t bytes = static_cast<size_t>(opts.pages) * page_bytes;
    std::vector<uint32_t> data(bytes / sizeof(uint32_t));
    std::ifstream file(opts.reference, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(bytes))
        throw std::runtime_error("Reference file must contain exactly --pages * 4096 bytes");
    file.seekg(0);
    auto* raw = reinterpret_cast<char*>(data.data());
    if (!file.read(raw, bytes))
        throw std::runtime_error("Failed to read reference file");
    for (size_t i = 0; i < opts.pages; ++i) {
        if (std::memcmp(raw + i * page_bytes, raw + ((i + 1) % opts.pages) * page_bytes, page_bytes) == 0)
            throw std::runtime_error("Adjacent reference pages, including the wrap pair, must differ");
    }
    return data;
}

void check_cuda(cudaError_t result, const char* operation)
{
    if (result != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(result));
}

template <typename T>
BufferPtr zeroed_device_array(size_t count, uint32_t gpu)
{
    const size_t bytes = count * sizeof(T);
    auto buffer = createBuffer(bytes, gpu);
    check_cuda(cudaMemset(buffer.get(), 0, bytes), "Initialize benchmark buffer");
    return buffer;
}

volatile std::sig_atomic_t stop_requested = 0;

void request_stop(int)
{
    stop_requested = 1;
}

bool wait_for_benchmark(Controller& ctrl, cudaEvent_t done, uint32_t seconds)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    auto result = cudaEventRecord(done);
    const char* reason = nullptr;

    if (result != cudaSuccess) {
        reason = cudaGetErrorString(result);
    } else {
        while (!reason) {
            result = cudaEventQuery(done);
            if (stop_requested)
                reason = "Interrupted";
            else if ((*ctrl.controller_status() & 3u) != 1u)
                reason = "Controller stopped or reported a fault";
            else if (result == cudaSuccess)
                return true;
            else if (result != cudaErrorNotReady)
                reason = cudaGetErrorString(result);
            else if (std::chrono::steady_clock::now() >= deadline)
                reason = "Benchmark timed out";
            else
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    std::cerr << reason << ". Requesting SwarmIO drain before releasing DMA mappings." << std::endl;
    auto* bar = static_cast<volatile char*>(ctrl.ctrl->mm_ptr);
    *reinterpret_cast<volatile uint32_t*>(bar + 0x14) &= ~1u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    while (*ctrl.controller_status() & 1u)
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    result = cudaDeviceSynchronize();
    if (result != cudaSuccess)
        std::cerr << cudaGetErrorString(result) << '\n';
    return false;
}

bool report(const Options& opts, const Bench& bench, std::vector<uint64_t>& latency,
            const std::vector<QueueStats>& queues, double elapsed)
{
    uint64_t consumed = 0, reclaimed = 0, cq_doorbells = 0, checks = 0, misses = 0;
    uint64_t main = 0, extra = 0, full_waves = 0, extra_in_full_waves = 0;
    uint64_t cid_released = 0, leaked_cids = 0, checked = 0, mismatches = 0;
    uint64_t device_errors = 0, injected = 0, failed = 0;
    bool ok = true;

    for (uint32_t q = 0; q < queues.size(); ++q) {
        const auto& s = queues[q];
        const uint32_t expected_injected = opts.inject_error && q == 0;
        const bool queue_ok = s.main_submitted == opts.requests &&
            s.extra_submitted == (bench.extra ? opts.requests : 0) &&
            s.consumed == s.main_submitted + s.extra_submitted &&
            s.sq_slots_reclaimed == s.consumed && s.cq_doorbells > 0 &&
            s.terminal == opts.requests && s.cid_released == opts.requests && !s.leaked_cids &&
            !s.device_errors && s.injected_errors == expected_injected &&
            s.failed_requests == expected_injected &&
            s.checked_pages == (opts.mode == Mode::verify ? opts.requests : 0) &&
            !s.mismatched_pages &&
            (opts.mode != Mode::saturation ||
             (s.full_waves > 0 && s.extra_in_full_waves == s.full_waves * bench.window));
        if (!queue_ok) {
            std::cerr << "qp=" << q << " failed invariants"
                      << " main=" << s.main_submitted << " extra=" << s.extra_submitted
                      << " cqe=" << s.consumed << " sq_reclaimed=" << s.sq_slots_reclaimed
                      << " terminal=" << s.terminal << " cid_released=" << s.cid_released
                      << " leaked_cids=" << s.leaked_cids << " failed=" << s.failed_requests
                      << " nvme_status=" << s.first_device_status
                      << " checked=" << s.checked_pages << " mismatches=" << s.mismatched_pages << '\n';
            ok = false;
        }
        main += s.main_submitted;
        extra += s.extra_submitted;
        consumed += s.consumed;
        reclaimed += s.sq_slots_reclaimed;
        cq_doorbells += s.cq_doorbells;
        checks += s.phase_checks;
        misses += s.phase_misses;
        full_waves += s.full_waves;
        extra_in_full_waves += s.extra_in_full_waves;
        cid_released += s.cid_released;
        leaked_cids += s.leaked_cids;
        device_errors += s.device_errors;
        injected += s.injected_errors;
        failed += s.failed_requests;
        checked += s.checked_pages;
        mismatches += s.mismatched_pages;
    }

    std::cout << "main=" << main << " extra=" << extra << " cqe=" << consumed
              << " sq_reclaimed=" << reclaimed << " cid_released=" << cid_released
              << " leaked_cids=" << leaked_cids << " cq_doorbells=" << cq_doorbells << '\n'
              << "phase_checks=" << checks << " phase_misses=" << misses
              << " full_waves=" << full_waves << " extra_in_full_waves=" << extra_in_full_waves << '\n'
              << "device_errors=" << device_errors << " injected_errors=" << injected
              << " failed_requests=" << failed << " checked_pages=" << checked
              << " mismatched_pages=" << mismatches << '\n';
    if (ok && elapsed > 0 && !latency.empty()) {
        std::sort(latency.begin(), latency.end());
        const size_t rank99 = latency.size() - latency.size() / 100;
        std::cout << "kernel_us=" << elapsed << " logical_iops=" << main * 1e6 / elapsed
                  << " samples=" << latency.size() << " submit_to_terminal_p99_ns="
                  << latency[rank99 - 1] << '\n';
    }
    std::cout << (ok ? "PASS\n" : "FAIL\n");
    return ok;
}

struct CapacityLimit : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct PageLaunch {
    uint32_t threads;
    uint32_t service_blocks;
    uint32_t app_blocks;
    uint32_t grid;
    uint32_t workers;
    bool dedicated;
    uint32_t blocks_per_sm;
};

PageLaunch page_launch(const cudaDeviceProp& props, const Options& opts, uint32_t qps)
{
    using namespace async_page_bench;
    const bool throughput = opts.mode == Mode::throughput;
    const bool dedicated = opts.reader.sq_mode == bam_async::SqMode::dedicated;
    const uint32_t threads = throughput ? opts.block_threads :
        ((qps + opts.cq_blocks * 32 - 1) / (opts.cq_blocks * 32)) * 32;
    const uint32_t blocks = (qps + threads - 1) / threads;
    const uint32_t service = blocks * (1 + uint32_t(dedicated));
    const uint32_t workers = throughput ? opts.threads : worker_groups * qps;
    const uint32_t app = throughput ? (workers + threads - 1) / threads : worker_groups * blocks;
    int active = 0;
    const auto kernel = throughput ? run_pages<true> : run_pages<false>;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kernel, threads, 0),
               "Calculate cooperative page grid capacity");
    const uint32_t capacity = uint32_t(active) * props.multiProcessorCount;
    if (service + app > capacity) {
        if (throughput) {
            const uint32_t limit = capacity > service ? (capacity - service) * threads : 0;
            throw CapacityLimit("CAPACITY app_threads=" + std::to_string(workers) +
                                " max_app_threads=" + std::to_string(limit));
        }
        throw std::runtime_error("Page producers and queue services do not fit in the cooperative grid");
    }
    return {threads, blocks, app, service + app, workers, dedicated, uint32_t(active)};
}

void print_stage(const char* name, const bam_async::StageTiming& time, uint64_t units = 0)
{
    std::cout << "stage_metric=" << name << " samples=" << time.samples << " total_ns=" << time.ns
              << " units=" << (units ? units : time.samples) << '\n';
}

uint64_t sq_delay_percentile(const bam_async::detail::SqPublishHistogram& histogram,
                             uint64_t samples, unsigned percentile)
{
    if (!samples)
        return 0;
    uint64_t remaining = (samples * percentile + 99) / 100;
    unsigned bucket = 0;
    while (remaining > histogram.counts[bucket])
        remaining -= histogram.counts[bucket++];
    if (bucket < 8)
        return (bucket + 1) * 16 - 1;
    const uint64_t width = uint64_t(1) << (bucket / 8 + 3);
    return ((8 + bucket % 8) * width) | (width - 1);
}

bool run_page_benchmark(Controller& ctrl, const cudaDeviceProp& props, const Options& opts,
                        const std::vector<uint32_t>& reference)
{
    using namespace async_page_bench;
    const bool throughput = opts.mode == Mode::throughput;
    const uint32_t window = opts.window ? opts.window : 4;
    auto layout = page_launch(props, opts, ctrl.n_qps);
    const uint32_t workers = layout.workers;
    if (throughput) {
        if (ctrl.n_qps != opts.qps)
            throw std::runtime_error("The controller could not create the requested throughput QPs");
        for (uint32_t q = 0; q < ctrl.n_qps; ++q) {
            if (ctrl.h_qps[q]->sq.qs != opts.queue_depth || ctrl.h_qps[q]->cq.qs != opts.queue_depth)
                throw std::runtime_error("The controller could not create the requested throughput queue depth");
        }
    }

    bam_async::PageReader reader(ctrl, {{opts.lba, opts.pages}}, opts.reader);
    const size_t outstanding = size_t(workers) * window;
    auto requests = zeroed_device_array<Pending>(outstanding, opts.gpu);
    auto destinations = createBuffer(outstanding * opts.reader.page_bytes, opts.gpu);
    auto stats = zeroed_device_array<WorkerStats>(workers, opts.gpu);
    auto remaining = createBuffer(sizeof(workers), opts.gpu);
    check_cuda(cudaMemcpy(remaining.get(), &workers, sizeof(workers), cudaMemcpyHostToDevice),
               "Initialize page worker count");
    BufferPtr gold, latency;
    BufferPtr service_sms;
    const uint32_t service_blocks = layout.service_blocks * (1 + uint32_t(layout.dedicated));
    if (opts.reader.stage_stride)
        service_sms = zeroed_device_array<uint32_t>(service_blocks, opts.gpu);
    uint32_t samples_per_worker = 0;
    if (!reference.empty()) {
        gold = createBuffer(reference.size() * sizeof(uint32_t), opts.gpu);
        check_cuda(cudaMemcpy(gold.get(), reference.data(), reference.size() * sizeof(uint32_t), cudaMemcpyHostToDevice),
                   "Upload reference pages");
    }
#ifdef BAM_IO_PROFILE
    samples_per_worker = (opts.requests + sample_stride - 1) / sample_stride;
    latency = zeroed_device_array<uint64_t>(size_t(workers) * samples_per_worker, opts.gpu);
#endif
    Workload work{reader.device_view(), static_cast<Pending*>(requests.get()),
                  static_cast<uint8_t*>(destinations.get()), static_cast<const uint8_t*>(gold.get()),
                  static_cast<WorkerStats*>(stats.get()), static_cast<uint64_t*>(latency.get()),
                  static_cast<uint32_t*>(remaining.get()), opts.requests, opts.pages, window, samples_per_worker,
                  workers, opts.reader.sq_publish_profile, opts.reader.stage_stride,
                  static_cast<uint32_t*>(service_sms.get())};
    char gpu_pci[32]{};
    check_cuda(cudaDeviceGetPCIBusId(gpu_pci, sizeof(gpu_pci), opts.gpu), "Query benchmark GPU BDF");
    std::cout << "mode=" << (throughput ? "throughput" : reference.empty() ? "page" : "page-verify")
              << " io_bytes=" << opts.reader.page_bytes << " lba_bytes=" << ctrl.blk_size
              << " gpu=" << opts.gpu << " gpu_pci=" << gpu_pci
              << " sq_mode=" << (layout.dedicated ? "dedicated" : "direct")
              << " actual_qps=" << ctrl.n_qps << " sq_depth=" << ctrl.h_qps[0]->sq.qs
              << " cq_depth=" << ctrl.h_qps[0]->cq.qs << " cq_blocks=" << layout.service_blocks
              << " sq_blocks=" << (layout.dedicated ? layout.service_blocks : 0)
              << " app_blocks=" << layout.app_blocks << " app_threads=" << workers
              << " threads_per_block=" << layout.threads << " window_per_worker=" << window
              << " requests_per_worker=" << opts.requests << " first_lba=" << opts.lba
              << " cache_slots=" << opts.reader.cache_slots << " cache_ways=" << opts.reader.cache_ways
              << " request_slots=" << opts.reader.request_count << " pages=" << opts.pages
              << " sq_batch=" << opts.reader.sq_batch << " sq_wait_ns=" << opts.reader.sq_wait_ns
              << " extra_batch=" << opts.reader.extra_batch << " extra_wait_ns=" << opts.reader.extra_wait_ns
              << " controller_extra_threshold=" << opts.reader.controller_extra_threshold
              << std::endl;

    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    Event end;
    Event start;
    void* args[] = {&work, &layout.service_blocks, &layout.dedicated};
    const auto kernel = throughput ? run_pages<true> : run_pages<false>;
    check_cuda(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(kernel), layout.grid, layout.threads, args),
               "Launch page I/O workload");
    if (!wait_for_benchmark(ctrl, end.event, opts.timeout_seconds))
        return false;
    const double elapsed = end - start;

    const auto audit = reader.audit();
    std::vector<WorkerStats> worker_stats(workers);
    check_cuda(cudaMemcpy(worker_stats.data(), stats.get(), workers * sizeof(WorkerStats), cudaMemcpyDeviceToHost),
               "Read page worker results");
    WorkerStats total{};
    for (const auto& worker : worker_stats) {
        total.hits += worker.hits;
        total.pending += worker.pending;
        total.completed += worker.completed;
        total.busy += worker.busy;
        total.queries += worker.queries;
        total.failures += worker.failures;
        total.mismatches += worker.mismatches;
        total.sq_lock.attempts += worker.sq_lock.attempts;
        total.sq_lock.failures += worker.sq_lock.failures;
        total.submit_accepted.merge(worker.submit_accepted);
        total.submit_busy.merge(worker.submit_busy);
        total.check_pending.merge(worker.check_pending);
        total.check_complete.merge(worker.check_complete);
    }
    uint64_t main = 0, extra = 0, published = 0, reclaimed = 0, sq_db = 0, cq_db = 0;
    uint64_t extra_covered = 0;
    uint32_t max_extra_covered = 0;
    uint64_t errors = 0, peak_live = 0, active_qps = 0;
    bool drained = true;
#ifdef BAM_IO_PROFILE
    uint64_t cq_checks = 0, cq_misses = 0, sq_wait = 0, max_wait = 0;
#endif
    for (const auto& q : audit.queues) {
        active_qps += q.main_cqes != 0;
        main += q.main_cqes;
        extra += q.extra_cqes;
        extra_covered += q.extra_covered;
        max_extra_covered = std::max(max_extra_covered, q.max_extra_covered);
        published += q.sq_published;
        reclaimed += q.sq_slots_reclaimed;
        sq_db += q.sq_doorbells;
        cq_db += q.cq_doorbells;
        errors += q.device_errors;
        peak_live = std::max<uint64_t>(peak_live, q.peak_loads);
        drained &= !q.live_loads && !q.cancelled_loads && q.sq_published == q.main_cqes + q.extra_cqes &&
                   q.sq_published == q.sq_slots_reclaimed;
#ifdef BAM_IO_PROFILE
        cq_checks += q.phase_checks;
        cq_misses += q.phase_misses;
        sq_wait += q.sq_ready_wait_ns;
        max_wait = std::max(max_wait, q.sq_ready_wait_max_ns);
#endif
    }
    const uint64_t merged = total.pending >= main ? total.pending - main : 0;
    const bool cold = !throughput || (!total.hits && !merged && main == total.completed);
    const uint64_t max_coverage = opts.reader.controller_extra_threshold ? main : opts.reader.extra_batch;
    const bool covered = extra && extra <= main && extra_covered == main &&
                         max_extra_covered <= max_coverage && main <= extra * max_extra_covered;
    const bool ok = drained && covered && main <= total.pending &&
                    total.completed == uint64_t(workers) * opts.requests &&
                    total.hits + total.pending == total.completed && !total.failures && !total.mismatches &&
                    !audit.live_requests && !audit.slot_references && !audit.held_cids &&
                    !audit.protocol_error && !audit.device_drained && !errors && cold;
    std::cout << "completed=" << total.completed << " hits=" << total.hits << " merged=" << merged
              << " busy=" << total.busy << " app_queries=" << total.queries << " failed=" << total.failures
              << " mismatches=" << total.mismatches << '\n'
              << "main=" << main << " extra=" << extra << " extra_covered=" << extra_covered
              << " max_extra_covered=" << max_extra_covered << " cqe=" << main + extra
              << " sq_published=" << published << " sq_reclaimed=" << reclaimed
              << " sq_doorbells=" << sq_db << " cq_doorbells=" << cq_db
              << " max_cids_per_qp=" << peak_live << " active_qps=" << active_qps << '\n'
              << "held_cids=" << audit.held_cids << " live_requests=" << audit.live_requests
              << " slot_references=" << audit.slot_references << " protocol_error=" << audit.protocol_error
              << " device_errors=" << errors << '\n';
    if (elapsed > 0) {
        std::cout << "kernel_us=" << elapsed << " logical_iops=" << total.completed * 1e6 / elapsed
                  << " physical_iops=" << published * 1e6 / elapsed << '\n';
    }
    if (opts.reader.stage_stride) {
        bam_async::QueueStats stats{};
        for (const auto& q : audit.queues) {
            stats.sqe_construct.merge(q.sqe_construct);
            stats.sqe_copy.merge(q.sqe_copy);
            stats.sq_publish.merge(q.sq_publish);
            stats.sq_mmio.merge(q.sq_mmio);
            stats.cq_busy.merge(q.cq_busy);
            stats.cq_empty.merge(q.cq_empty);
            stats.cq_mmio.merge(q.cq_mmio);
            stats.cq_sampled_cqes += q.cq_sampled_cqes;
        }
        print_stage("sqe_construct", stats.sqe_construct);
        print_stage("sqe_copy", stats.sqe_copy);
        print_stage("sq_publish_work", stats.sq_publish);
        print_stage("sq_mmio_instruction", stats.sq_mmio);
        print_stage("cq_consume_batch", stats.cq_busy, stats.cq_sampled_cqes);
        print_stage("cq_poll_empty", stats.cq_empty);
        print_stage("cq_mmio_instruction", stats.cq_mmio);
        print_stage("app_submit_accepted", total.submit_accepted);
        print_stage("app_submit_busy", total.submit_busy);
        print_stage("app_check_pending", total.check_pending);
        print_stage("app_check_complete", total.check_complete);
        cudaFuncAttributes attributes{};
        check_cuda(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(kernel)),
                   "Query page kernel resources");
        std::cout << "kernel_resources=1 registers_per_thread=" << attributes.numRegs
                  << " static_smem_bytes_per_block=" << attributes.sharedSizeBytes
                  << " local_bytes_per_thread=" << attributes.localSizeBytes
                  << " gpu_sms=" << props.multiProcessorCount
                  << " max_threads_per_sm=" << props.maxThreadsPerMultiProcessor
                  << " max_blocks_per_sm=" << layout.blocks_per_sm << '\n';
        std::vector<uint32_t> sms(service_blocks);
        check_cuda(cudaMemcpy(sms.data(), service_sms.get(), sms.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost),
                   "Read service SM placement");
        for (uint32_t block = 0; block < sms.size(); ++block)
            std::cout << "service_block=" << block << " role=" << (block < layout.service_blocks ? "cq" : "sq")
                      << " sm_id=" << sms[block] << '\n';
    }
    if (opts.reader.sq_publish_profile) {
        const auto& histogram = audit.sq_publish_histogram;
        uint64_t samples = 0;
        for (uint64_t count : histogram.counts)
            samples += count;
        std::cout << "app_sq_tail_cas_attempts=" << total.sq_lock.attempts
                  << " app_sq_tail_cas_failures=" << total.sq_lock.failures
                  << " sq_publish_samples=" << samples
                  << " sq_ready_to_db_p50_ns=" << sq_delay_percentile(histogram, samples, 50)
                  << " sq_ready_to_db_p99_ns=" << sq_delay_percentile(histogram, samples, 99) << '\n';
        if (opts.reader.sq_publish_breakdown) {
            const auto& split = audit.sq_publish_breakdown;
            std::cout << "sq_predecessor_wait_samples=" << split.predecessor_samples
                      << " sq_predecessor_wait_mean_ns=" << (samples ? double(split.predecessor_ns) / samples : 0)
                      << " sq_publisher_wait_mean_ns=" << (samples ? double(split.publisher_ns) / samples : 0)
                      << " sq_predecessor_wait_p50_ns=" << sq_delay_percentile(split.predecessor, samples, 50)
                      << " sq_predecessor_wait_p99_ns=" << sq_delay_percentile(split.predecessor, samples, 99)
                      << " sq_publisher_wait_p50_ns=" << sq_delay_percentile(split.publisher, samples, 50)
                      << " sq_publisher_wait_p99_ns=" << sq_delay_percentile(split.publisher, samples, 99) << '\n';
        }
    }
#ifdef BAM_IO_PROFILE
    std::cout << "phase_checks=" << cq_checks << " phase_misses=" << cq_misses
              << " mean_sq_ready_wait_ns=" << (published ? sq_wait / published : 0)
              << " max_sq_ready_wait_ns=" << max_wait << '\n';
    if (ok) {
        std::vector<uint64_t> samples(size_t(workers) * samples_per_worker);
        check_cuda(cudaMemcpy(samples.data(), latency.get(), samples.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost),
                   "Download page request latencies");
        std::sort(samples.begin(), samples.end());
        std::cout << "submit_to_consumed_p99_ns=" << samples[samples.size() - samples.size() / 100 - 1] << '\n';
    }
#endif
    std::cout << (ok ? "PASS\n" : "FAIL\n");
    return ok;
}

bool run(const Options& opts)
{
    const auto reference = read_reference(opts);
    check_cuda(cudaSetDevice(opts.gpu), "Select CUDA device");
    cudaDeviceProp props{};
    check_cuda(cudaGetDeviceProperties(&props, opts.gpu), "Query CUDA device");
    if (!props.cooperativeLaunch)
        throw std::runtime_error("The benchmark requires cooperative kernel launch");
    if (opts.mode == Mode::throughput)
        page_launch(props, opts, opts.qps);  // Reject residency limits before resetting the controller.

    // The watchdog depends on SwarmIO holding CSTS.RDY until DMA is drained.
    std::cout << "stage=queue_setup requested_qps=" << opts.qps
              << " requested_depth=" << opts.queue_depth << std::endl;
    Controller ctrl(opts.device.c_str(), opts.nsid, opts.gpu, opts.queue_depth, opts.qps, true);
    if (!ctrl.n_qps)
        throw std::runtime_error("The controller created no queue pairs");
    const uint32_t io_bytes = page_mode(opts.mode) ? opts.reader.page_bytes : page_bytes;
    if (!ctrl.blk_size || io_bytes % ctrl.blk_size || !ctrl.page_size ||
        ctrl.page_size % io_bytes || ctrl.ns.metadata_size) {
        throw std::runtime_error("Requires metadata-free reads in whole logical blocks that fit within one controller page"
                                 " (io_bytes=" + std::to_string(io_bytes) +
                                 " lba_bytes=" + std::to_string(ctrl.blk_size) +
                                 " controller_page_bytes=" + std::to_string(ctrl.page_size) +
                                 " metadata_bytes=" + std::to_string(ctrl.ns.metadata_size) + ")");
    }
    const uint32_t blocks_per_page = io_bytes / ctrl.blk_size;
    if (opts.lba >= ctrl.ns.size || uint64_t(opts.pages) * blocks_per_page > ctrl.ns.size - opts.lba)
        throw std::runtime_error("Read region exceeds the namespace");
    if (page_mode(opts.mode))
        return run_page_benchmark(ctrl, props, opts, reference);

    const auto& first = *ctrl.h_qps[0];
    const uint32_t sq_depth = first.sq.qs;
    const uint32_t cq_depth = first.cq.qs;
    if (sq_depth < 4 || cq_depth < 4 || !power_of_two(sq_depth) || !power_of_two(cq_depth))
        throw std::runtime_error("Actual SQ and CQ depths must be powers of two of at least four");
    for (uint32_t q = 0; q < ctrl.n_qps; ++q) {
        if (ctrl.h_qps[q]->sq.qs != sq_depth || ctrl.h_qps[q]->cq.qs != cq_depth)
            throw std::runtime_error("All QPs must use the same SQ and CQ depths");
    }

    const uint32_t max_window = std::min(sq_depth - 2, cq_depth - 1);
    if (opts.window > max_window)
        throw std::runtime_error("--window exceeds the actual queue limit of " + std::to_string(max_window));
    const uint32_t window = opts.window ? opts.window : max_window;
    if (opts.mode == Mode::saturation && opts.requests < window)
        throw std::runtime_error("Saturation mode requires at least window requests per QP");
    if (opts.mode == Mode::verify && opts.requests <= window)
        throw std::runtime_error("Verify mode requires more than window requests to reuse DMA slots");

    const uint32_t threads = ((ctrl.n_qps + opts.cq_blocks * 32 - 1) / (opts.cq_blocks * 32)) * 32;
    uint32_t cq_blocks = (ctrl.n_qps + threads - 1) / threads;
    const uint32_t grid = 2 * cq_blocks;
    int blocks_per_sm = 0;
    check_cuda(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, run_benchmark, threads, 0),
               "Calculate cooperative grid capacity");
    if (grid > uint32_t(blocks_per_sm) * props.multiProcessorCount)
        throw std::runtime_error("CQ and producer blocks do not fit in the cooperative residency budget");

    const size_t slot_count = static_cast<size_t>(ctrl.n_qps) * window;
    const size_t data_bytes = slot_count * page_bytes;
    constexpr size_t mapping_granularity = 1UL << 16;
    const size_t payload_dma_bytes = NVM_PAGE_ALIGN(data_bytes, mapping_granularity);
    const size_t queue_dma_bytes = static_cast<size_t>(ctrl.n_qps) *
        (NVM_PAGE_ALIGN(sq_depth * sizeof(nvm_cmd_t), mapping_granularity) +
         NVM_PAGE_ALIGN(cq_depth * sizeof(nvm_cpl_t), mapping_granularity));
    std::cout << "stage=payload_map actual_qps=" << ctrl.n_qps << " sq_depth=" << sq_depth
              << " cq_depth=" << cq_depth << " window=" << window << " max_window=" << max_window
              << " queue_dma_bytes=" << queue_dma_bytes << " payload_dma_bytes=" << payload_dma_bytes
              << std::endl;
    auto dma = createDma(ctrl.ctrl, payload_dma_bytes, opts.gpu);
    if (!dma->page_size || dma->page_size % page_bytes || dma->n_ioaddrs < (data_bytes - 1) / dma->page_size + 1)
        throw std::runtime_error("The DMA mapping cannot cover all benchmark slots");
    std::vector<uint64_t> addresses(slot_count);
    for (size_t i = 0; i < slot_count; ++i) {
        const size_t offset = i * page_bytes;
        addresses[i] = dma->ioaddrs[offset / dma->page_size] + offset % dma->page_size;
    }
    auto prp = createBuffer(addresses.size() * sizeof(uint64_t), opts.gpu);
    check_cuda(cudaMemcpy(prp.get(), addresses.data(), addresses.size() * sizeof(uint64_t), cudaMemcpyHostToDevice),
               "Upload slot PRP addresses");

    auto commands = zeroed_device_array<Command>(static_cast<size_t>(ctrl.n_qps) * cid_count, opts.gpu);
    auto slots = zeroed_device_array<Slot>(slot_count, opts.gpu);
    auto stats = zeroed_device_array<QueueStats>(ctrl.n_qps, opts.gpu);
    const uint32_t samples_per_qp = (opts.requests + latency_stride - 1) / latency_stride;
    const size_t sample_count = static_cast<size_t>(ctrl.n_qps) * samples_per_qp;
    auto samples = zeroed_device_array<uint64_t>(sample_count, opts.gpu);
    BufferPtr gold;
    if (!reference.empty()) {
        gold = createBuffer(reference.size() * sizeof(uint32_t), opts.gpu);
        check_cuda(cudaMemcpy(gold.get(), reference.data(), reference.size() * sizeof(uint32_t), cudaMemcpyHostToDevice),
                   "Upload reference pages");
    }

    Bench bench{ctrl.d_qps, static_cast<Command*>(commands.get()), static_cast<Slot*>(slots.get()),
                static_cast<QueueStats*>(stats.get()), static_cast<const uint64_t*>(prp.get()),
                static_cast<const uint32_t*>(dma->vaddr), static_cast<const uint32_t*>(gold.get()),
                static_cast<uint64_t*>(samples.get()), opts.lba, ctrl.n_qps, window, opts.requests,
                opts.pages, blocks_per_page, samples_per_qp, opts.mode != Mode::queue, opts.inject_error};

    const char* mode = opts.mode == Mode::queue ? "queue" : opts.mode == Mode::saturation ? "saturation" : "verify";
    std::cout << "mode=" << mode << " requested_qps=" << opts.qps << " actual_qps=" << ctrl.n_qps
              << " sq_depth=" << sq_depth << " cq_depth=" << cq_depth << " window=" << window
              << " cq_blocks=" << cq_blocks << " producer_blocks=" << cq_blocks
              << " threads_per_block=" << threads << " requests_per_qp=" << opts.requests
              << " first_lba=" << opts.lba << " pages=" << opts.pages << std::endl;

    std::signal(SIGINT, request_stop);
    std::signal(SIGTERM, request_stop);
    Event end;
    Event start;
    void* args[] = {&bench, &cq_blocks};
    check_cuda(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(run_benchmark), grid, threads, args),
               "Launch async I/O microbenchmark");
    if (!wait_for_benchmark(ctrl, end.event, opts.timeout_seconds))
        return false;

    const double elapsed = end - start;
    audit_cids<<<ctrl.n_qps, 128>>>(bench);
    check_cuda(cudaGetLastError(), "Launch CID audit");
    std::vector<QueueStats> results(ctrl.n_qps);
    std::vector<uint64_t> latency(sample_count);
    check_cuda(cudaMemcpy(results.data(), stats.get(), results.size() * sizeof(QueueStats), cudaMemcpyDeviceToHost),
               "Download counters");
    check_cuda(cudaMemcpy(latency.data(), samples.get(), latency.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost),
               "Download latency samples");
    return report(opts, bench, latency, results, elapsed);
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc == 1 || (argc == 2 && std::string(argv[1]) == "--help")) {
        usage();
        return argc == 1 ? 1 : 0;
    }
    try {
        return run(parse(argc, argv)) ? 0 : 1;
    } catch (const CapacityLimit& e) {
        std::cerr << e.what() << '\n';
        return 77;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
