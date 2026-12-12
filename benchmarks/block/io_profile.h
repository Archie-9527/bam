#ifndef BAM_BLOCK_IO_PROFILE_H
#define BAM_BLOCK_IO_PROFILE_H

#include <bam_io_profile.h>
#include <buffer.h>
#include <ctrl.h>
#include <algorithm>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

class BlockIoProfile {
    struct SqDelayStats {
        std::vector<uint64_t> samples;

        void write(std::ostream& out)
        {
            if (samples.empty()) {
                out << ",0,0,0";
                return;
            }
            std::sort(samples.begin(), samples.end());
            const auto percentile = [&](size_t p) { return samples[(samples.size() * p + 99) / 100 - 1]; };
            const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
            out << ',' << sum / samples.size() << ',' << percentile(50) << ',' << percentile(99);
        }
    };

    struct Queue {
        size_t controller;
        uint16_t qid;
        uint16_t cqid;
        uint32_t depth;
        uint64_t histogram_offset;
    };

    std::vector<Queue> queues;
    uint64_t histogram_size = 0;
    BufferPtr samples, publish_times, doorbells, histogram_offsets, controller_offsets, gpu_view;
    BufferPtr sq_mmio, cq_mmio, sq_ready, sq_paths;
    size_t lock_threads = 0;
    BamIoProfileView view{};

    template <typename T>
    static BufferPtr allocate(size_t count, uint32_t gpu)
    {
        if (count > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::runtime_error("I/O profile buffer size overflow");
        const size_t bytes = count * sizeof(T);
        BufferPtr buffer = createBuffer(bytes, gpu);
        cuda_err_chk(cudaMemset(buffer.get(), 0, bytes));
        return buffer;
    }

    template <typename T>
    static std::vector<T> read_buffer(const T* device, size_t count)
    {
        std::vector<T> values(count);
        cuda_err_chk(cudaMemcpy(values.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost));
        return values;
    }

    static std::ofstream output_csv(const std::string& path)
    {
        std::ofstream out(path);
        if (!out)
            throw std::runtime_error("Cannot open I/O profile output " + path);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        return out;
    }

    void write_doorbell_latency(std::ofstream& out, const BamIoDoorbellSample* device_samples,
                                bool submission) const
    {
        const auto records = read_buffer(device_samples, queues.size() * view.ticket_count);
        const uint32_t limit = view.first_ticket + view.ticket_count;
        for (size_t q = 0; q < queues.size(); ++q) {
            const Queue& queue = queues[q];
            for (uint32_t i = 0; i < view.ticket_count; ++i) {
                const auto& sample = records[q * view.ticket_count + i];
                const auto& timing = sample.timing;
                if (timing.before_ns == 0)
                    continue;
                if (sample.first >= sample.end || sample.first >= limit || sample.end <= view.first_ticket ||
                    timing.after_ns < timing.before_ns)
                    throw std::runtime_error("Invalid I/O profile doorbell sample");
                out << queue.controller << ',' << (submission ? queue.qid : queue.cqid)
                    << ',' << (submission ? "SQ" : "CQ") << ',' << sample.first << ',' << sample.end
                    << ',' << sample.end - sample.first << ',' << timing.before_ns << ',' << timing.after_ns
                    << ',' << timing.after_ns - timing.before_ns << '\n';
            }
        }
    }

    void write_sq_lock(const std::string& prefix, const std::vector<BamIoSample>& records) const
    {
        const auto thread_stats = read_buffer(view.sq_threads, lock_threads);
        uint64_t build_samples = 0, build_ns = 0;
        for (const auto& worker : thread_stats) {
            build_samples += worker.construct_samples;
            build_ns += worker.construct_ns;
        }
        auto stages = output_csv(prefix + "-construct.csv");
        stages << "samples,total_ns\n" << build_samples << ',' << build_ns << '\n';
        auto out = output_csv(prefix + "-sq-lock.csv");
        out << "path,threads_with_path,threads_exclusive,sampled_sqes,mean_mark_to_return_ns,"
               "sampled_lock_attempts,sampled_lock_failures,sampled_lock_wait_rounds,"
               "sampled_productive_locks,sampled_empty_locks,mean_lock_to_scan_end_ns,"
               "mean_lock_to_db_ns,mean_mmio_instruction_ns\n";
        const BamSqLockPath paths[] = {bam_sq_lock_acquired, bam_sq_lock_peer_immediate, bam_sq_lock_peer_polled};
        const char* names[] = {"acquired", "peer_immediate", "peer_polled"};
        for (unsigned i = 0; i < 3; ++i) {
            const auto path = paths[i];
            uint64_t threads = 0, exclusive = 0, samples = 0, mark = 0;
            uint64_t attempts = 0, failures = 0, waits = 0, productive = 0, empty = 0;
            uint64_t scan = 0, doorbell = 0, mmio = 0;
            for (const auto& worker : thread_stats) {
                const uint32_t flags = worker.paths;
                threads += (flags & path) != 0;
                // Classify each thread once: ever acquired, otherwise ever polled, otherwise immediate.
                const auto category = (flags & bam_sq_lock_acquired) ? bam_sq_lock_acquired :
                                      (flags & bam_sq_lock_peer_polled) ? bam_sq_lock_peer_polled :
                                      (flags & bam_sq_lock_peer_immediate) ? bam_sq_lock_peer_immediate : 0u;
                exclusive += category == path;
            }
            for (const auto& sample : records) {
                if (!sample.completed || sample.sq_lock_path != path)
                    continue;
                ++samples;
                mark += sample.sq_mark_to_return_ns;
                attempts += sample.sq_tail_lock_attempts;
                failures += sample.sq_tail_lock_failures;
                waits += sample.sq_tail_lock_waits;
                productive += sample.sq_productive_locks;
                empty += sample.sq_empty_locks;
                scan += sample.sq_lock_scan_ns;
                doorbell += sample.sq_lock_to_db_ns;
                mmio += sample.sq_mmio_instruction_ns;
            }
            const auto mean = [](uint64_t sum, uint64_t count) { return count ? double(sum) / count : 0.; };
            out << names[i] << ',' << threads << ',' << exclusive << ',' << samples << ',' << mean(mark, samples)
                << ',' << attempts << ',' << failures << ',' << waits << ',' << productive << ',' << empty
                << ',' << mean(scan, productive) << ',' << mean(doorbell, productive) << ',' << mean(mmio, productive)
                << '\n';
        }
    }

public:
    BlockIoProfile(const std::vector<Controller*>& ctrls, uint32_t gpu,
                   uint32_t first_ticket, uint32_t ticket_count, uint32_t stride, bool time_mmio,
                   bool sq_breakdown = false, size_t sq_lock_threads = 0)
        : lock_threads(sq_lock_threads)
    {
        std::vector<uint32_t> ctrl_offsets;
        std::vector<uint64_t> hist_offsets;
        for (size_t i = 0; i < ctrls.size(); ++i) {
            ctrl_offsets.push_back(queues.size());
            for (size_t q = 0; q < ctrls[i]->n_qps; ++q) {
                const auto& qp = *ctrls[i]->h_qps[q];
                const auto& sq = qp.sq;
                queues.push_back({i, sq.no, qp.cq.no, sq.qs, histogram_size});
                hist_offsets.push_back(histogram_size);
                histogram_size += uint64_t{sq.qs} + 1;
            }
        }
        if (queues.empty())
            throw std::runtime_error("I/O profiling requires at least one SQ");

        view.first_ticket = first_ticket;
        view.ticket_count = ticket_count;
        view.stride = stride;
        view.samples_per_queue = (uint64_t{ticket_count} + stride - 1) / stride;
        samples = allocate<BamIoSample>(queues.size() * view.samples_per_queue, gpu);
        publish_times = allocate<uint64_t>(queues.size() * ticket_count, gpu);
        doorbells = allocate<unsigned long long>(histogram_size, gpu);
        histogram_offsets = allocate<uint64_t>(hist_offsets.size(), gpu);
        controller_offsets = allocate<uint32_t>(ctrl_offsets.size(), gpu);
        cuda_err_chk(cudaMemcpy(histogram_offsets.get(), hist_offsets.data(),
                                hist_offsets.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
        cuda_err_chk(cudaMemcpy(controller_offsets.get(), ctrl_offsets.data(),
                                ctrl_offsets.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
        view.samples = static_cast<BamIoSample*>(samples.get());
        view.publish_ns = static_cast<uint64_t*>(publish_times.get());
        view.doorbell_counts = static_cast<unsigned long long*>(doorbells.get());
        if (sq_breakdown) {
            const size_t end = uint64_t{first_ticket} + ticket_count;
            sq_ready = allocate<uint64_t>(queues.size() * end, gpu);
            view.sq_ready_ns = static_cast<uint64_t*>(sq_ready.get());
        }
        if (lock_threads) {
            sq_paths = allocate<BamSqThreadStats>(lock_threads, gpu);
            view.sq_threads = static_cast<BamSqThreadStats*>(sq_paths.get());
        }
        if (time_mmio) {
            sq_mmio = allocate<BamIoDoorbellSample>(queues.size() * ticket_count, gpu);
            cq_mmio = allocate<BamIoDoorbellSample>(queues.size() * ticket_count, gpu);
            view.sq_mmio = static_cast<BamIoDoorbellSample*>(sq_mmio.get());
            view.cq_mmio = static_cast<BamIoDoorbellSample*>(cq_mmio.get());
        }
        view.histogram_offsets = static_cast<const uint64_t*>(histogram_offsets.get());
        view.controller_offsets = static_cast<const uint32_t*>(controller_offsets.get());
        gpu_view = allocate<BamIoProfileView>(1, gpu);
        cuda_err_chk(cudaMemcpy(gpu_view.get(), &view, sizeof(view), cudaMemcpyHostToDevice));
    }

    const BamIoProfileView* device_view() const { return static_cast<const BamIoProfileView*>(gpu_view.get()); }

    void write_csvs(const std::string& prefix, uint64_t logical_reads, uint64_t extra_reads,
                    uint64_t threads, uint64_t block_size, bool block_leader,
                    uint64_t io_size, double elapsed_us) const
    {
        auto times = read_buffer(view.publish_ns, queues.size() * view.ticket_count);
        const auto records = read_buffer(view.samples, queues.size() * view.samples_per_queue);
        const auto counts = read_buffer(view.doorbell_counts, histogram_size);
        const size_t ready_end = uint64_t{view.first_ticket} + view.ticket_count;
        std::vector<uint64_t> ready_prefix;
        if (view.sq_ready_ns)
            ready_prefix = read_buffer(view.sq_ready_ns, queues.size() * ready_end);
        uint64_t total_doorbells = 0;
        uint64_t published_sqes = 0;
        for (const Queue& queue : queues) {
            for (uint32_t batch = 1; batch <= queue.depth; ++batch) {
                const uint64_t count = counts[queue.histogram_offset + batch];
                total_doorbells += count;
                published_sqes += count * batch;
            }
        }
        if (published_sqes != logical_reads + extra_reads)
            throw std::runtime_error("I/O profile SQE count differs from main plus extra READs");

        auto req_out = output_csv(prefix + "-requests.csv");
        req_out << "controller,qid,ticket,read_kind,cq_status,cqe_checks,cqe_phase_misses,cqe_other_cids,"
                   "cq_poll_ns,sq_slot_wait_ns,sqe_write_ns,sq_publish_wait_ns,sq_tail_lock_waits,"
                   "ticket_start_ns,slot_ready_ns,sqe_ready_ns,sq_doorbell_ns";
        if (view.sq_ready_ns)
            req_out << ",sq_tail_lock_attempts,sq_tail_lock_failures,sq_prefix_ready_ns,"
                       "sq_predecessor_wait_ns,sq_publisher_wait_ns";
        if (view.sq_threads)
            req_out << ",sqe_copy_ns,cq_mmio_samples,cq_mmio_ns";
        req_out << '\n';
        auto db_out = output_csv(prefix + "-doorbells.csv");
        db_out << "controller,qid,sq_depth,sqes_per_doorbell,doorbell_count\n";
        size_t sample_count = 0;
        uint64_t lock_attempts = 0, lock_failures = 0, lock_waits = 0, predecessor_samples = 0;
        SqDelayStats total_delay, predecessor_delay, publisher_delay;

        for (size_t q = 0; q < queues.size(); ++q) {
            const Queue& queue = queues[q];
            const size_t time_base = q * view.ticket_count;
            const size_t ready_base = q * ready_end;
            if (view.sq_ready_ns) {
                uint64_t prefix = 0;
                bool missing = false;
                for (size_t i = 0; i < ready_end; ++i) {
                    auto& ready = ready_prefix[ready_base + i];
                    if (!ready) {
                        missing = true;
                        continue;
                    }
                    if (missing)
                        throw std::runtime_error("I/O profile is missing a predecessor SQE timestamp");
                    ready = prefix = std::max(prefix, ready);
                }
            }
            uint64_t next_publication = 0;
            // Each batch timestamp was stored at its last ticket. Fill the
            // earlier entries of that batch by walking backward.
            for (size_t i = view.ticket_count; i > 0; --i) {
                uint64_t& timestamp = times[time_base + i - 1];
                if (timestamp != 0)
                    next_publication = timestamp;
                else
                    timestamp = next_publication;
            }

            const size_t sample_base = q * view.samples_per_queue;
            for (size_t i = 0; i < view.samples_per_queue; ++i) {
                const BamIoSample& sample = records[sample_base + i];
                if (!sample.completed)
                    continue;

                const uint32_t relative = sample.ticket - view.first_ticket;
                if (relative >= view.ticket_count)
                    throw std::runtime_error("I/O profile sample ticket is outside its timing window");
                const uint64_t publication = times[time_base + relative];
                if (publication == 0 || publication < sample.sqe_ready_ns ||
                    sample.sqe_ready_ns < sample.slot_ready_ns || sample.slot_ready_ns < sample.ticket_start_ns)
                    throw std::runtime_error("I/O profile sample has a missing or unordered timestamp");

                const uint64_t checks = sample.cq_phase_misses + sample.cq_other_cids + 1;
                req_out << queue.controller << ',' << queue.qid << ',' << sample.ticket << ','
                        << (sample.extra_read ? "extra" : "main") << ',' << sample.cq_status << ','
                        << checks << ',' << sample.cq_phase_misses << ',' << sample.cq_other_cids << ','
                        << sample.cq_poll_ns << ',' << sample.slot_ready_ns - sample.ticket_start_ns << ','
                        << sample.sqe_ready_ns - sample.slot_ready_ns << ',' << publication - sample.sqe_ready_ns
                        << ',' << sample.sq_tail_lock_waits << ',' << sample.ticket_start_ns << ','
                        << sample.slot_ready_ns << ',' << sample.sqe_ready_ns << ',' << publication;
                if (view.sq_ready_ns) {
                    const uint64_t prefix = ready_prefix[ready_base + sample.ticket];
                    if (prefix < sample.sqe_ready_ns || publication < prefix)
                        throw std::runtime_error("I/O profile sample has an unordered SQ prefix timestamp");
                    lock_attempts += sample.sq_tail_lock_attempts;
                    lock_failures += sample.sq_tail_lock_failures;
                    lock_waits += sample.sq_tail_lock_waits;
                    predecessor_samples += prefix != sample.sqe_ready_ns;
                    total_delay.samples.push_back(publication - sample.sqe_ready_ns);
                    predecessor_delay.samples.push_back(prefix - sample.sqe_ready_ns);
                    publisher_delay.samples.push_back(publication - prefix);
                    req_out << ',' << sample.sq_tail_lock_attempts << ',' << sample.sq_tail_lock_failures
                            << ',' << prefix << ',' << prefix - sample.sqe_ready_ns << ',' << publication - prefix;
                }
                if (view.sq_threads)
                    req_out << ',' << sample.sqe_copy_ns << ',' << sample.cq_mmio_samples << ',' << sample.cq_mmio_ns;
                req_out << '\n';
                ++sample_count;
            }

            for (uint32_t batch = 1; batch <= queue.depth; ++batch) {
                const uint64_t count = counts[queue.histogram_offset + batch];
                if (count != 0)
                    db_out << queue.controller << ',' << queue.qid << ',' << queue.depth << ','
                           << batch << ',' << count << '\n';
            }
        }
        req_out.close();
        db_out.close();
        if (view.sq_threads)
            write_sq_lock(prefix, records);

        if (view.sq_mmio) {
            auto latency_out = output_csv(prefix + "-doorbell-latency.csv");
            latency_out << "controller,qid,queue_type,first_index,end_index,entries_per_doorbell,"
                           "mmio_start_ns,mmio_end_ns,mmio_write_ns\n";
            write_doorbell_latency(latency_out, view.sq_mmio, true);
            write_doorbell_latency(latency_out, view.cq_mmio, false);
            latency_out.close();
        }

        auto run_out = output_csv(prefix + "-run.csv");
        run_out << "threads,block_size,block_leader,io_bytes,qps,logical_reads,extra_reads,"
                   "published_sqes,sq_doorbells,sampled_reads,ticket_skip,ticket_window,sample_stride,elapsed_us";
        if (view.sq_ready_ns)
            run_out << ",sample_sq_tail_lock_attempts,sample_sq_tail_lock_failures,sample_sq_tail_lock_waits,"
                       "sq_predecessor_wait_samples,sq_ready_to_db_mean_ns,sq_ready_to_db_p50_ns,"
                       "sq_ready_to_db_p99_ns,sq_predecessor_wait_mean_ns,sq_predecessor_wait_p50_ns,"
                       "sq_predecessor_wait_p99_ns,sq_publisher_wait_mean_ns,sq_publisher_wait_p50_ns,"
                       "sq_publisher_wait_p99_ns";
        run_out << '\n';
        run_out << threads << ',' << block_size << ',' << block_leader << ',' << io_size << ',' << queues.size()
                << ',' << logical_reads << ',' << extra_reads << ',' << published_sqes << ',' << total_doorbells
                << ',' << sample_count << ',' << view.first_ticket << ',' << view.ticket_count
                << ',' << view.stride << ',' << elapsed_us;
        if (view.sq_ready_ns) {
            run_out << ',' << lock_attempts << ',' << lock_failures << ',' << lock_waits << ',' << predecessor_samples;
            total_delay.write(run_out);
            predecessor_delay.write(run_out);
            publisher_delay.write(run_out);
        }
        run_out << '\n';
        run_out.close();
    }
};

#endif
