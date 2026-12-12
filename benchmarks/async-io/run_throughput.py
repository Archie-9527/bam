#!/usr/bin/env python3
"""Sweep the BaM async read API on an already bound single-DSA SwarmIO instance."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import re
import shlex
import signal
import stat
import statistics
import subprocess
import sys
from pathlib import Path


PARAMETERS = Path("/sys/module/swarmio/parameters")
SWARMIO_IDS = ("0x0c51", "0x0110")
DEFAULT_OPS = {512: 2**22, 4096: 2**20}
MODULE_KNOBS = (
    "dsa_num_devs", "dsa_num_grps_per_dev", "dsa_num_wqs_per_grp",
    "dsa_num_engs_per_grp", "dsa_wq_sizes", "dsa_wq_priorities",
    "disp_using_dma", "worker_using_dma", "num_service_units",
    "num_workers_per_service_unit", "cpus", "num_sched_insts", "io_unit_shift",
    "read_sched_delay", "read_min_delay", "dma_batch_size",
    "num_dma_descs_per_disp", "num_dma_descs_per_worker", "prepare_unload",
)


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def numbers(value):
    return sorted({positive(item.strip()) for item in value.split(",")})


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--device", type=Path, required=True)
    parser.add_argument("--bdf", required=True, help="PCI BDF of the intended SwarmIO instance")
    parser.add_argument("--out", type=Path, required=True, help="new result directory")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--nsid", type=positive, default=1)
    parser.add_argument("--lba", type=int, default=0, help="first LBA of the read-only test region")
    parser.add_argument("--threads", type=numbers, default=[64, 256, 1024, 4096, 8192, 16384, 32768, 65536])
    parser.add_argument("--qps", type=numbers, default=[32, 128, 256])
    parser.add_argument("--queue-depths", type=numbers, default=[512])
    parser.add_argument("--io-bytes", type=numbers, default=[512, 4096], help="main READ sizes; 512 B runs first")
    parser.add_argument("--ops", type=positive, help="fixed logical reads per trial for every selected size")
    parser.add_argument("--ops-512", type=positive, help="override --ops for 512 B (default: 4194304)")
    parser.add_argument("--ops-4096", type=positive, help="override --ops for 4 KiB (default: 1048576)")
    parser.add_argument("--repeats", type=positive, default=3)
    parser.add_argument("--peak-fraction", type=float, default=0.95)
    parser.add_argument("--block-threads", type=positive, default=64)
    parser.add_argument("--window", type=positive, default=1)
    parser.add_argument("--cache-slots", type=positive, default=8192)
    parser.add_argument("--cache-ways", type=positive, default=4)
    parser.add_argument("--request-slots", type=positive, default=65536)
    parser.add_argument("--sq-mode", choices=("direct", "dedicated"), default="dedicated")
    parser.add_argument("--sq-batch", type=positive, default=32)
    parser.add_argument("--sq-wait-us", type=positive, default=4)
    parser.add_argument("--sq-publish-profile", action="store_true",
                        help="sample SQ publish latency and count application tail-lock CAS")
    parser.add_argument("--sq-publish-breakdown", action="store_true",
                        help="profile SQ publish and split the delay at the ready prefix")
    parser.add_argument("--stage-profile-stride", type=positive,
                        help="sample device stages and report service placement")
    parser.add_argument("--extra-batch", type=positive, default=1, help="max main READs per follow-up on each QP")
    parser.add_argument("--extra-wait-us", type=positive, default=4, help="wait limit for a partial follow-up batch")
    parser.add_argument("--controller-extra-threshold", type=positive, default=0,
                        help="group main CQEs across all QPs on the controller once this count is reached")
    parser.add_argument("--timeout-seconds", type=positive, default=600)
    parser.add_argument("--dry-run", action="store_true", help="print the matrix without accessing devices")
    args = parser.parse_args(argv)
    if args.gpu < 0 or not 0 <= args.lba < 2**64 or not 1 <= args.nsid < 2**32 - 1:
        parser.error("invalid GPU, namespace or LBA")
    if not re.fullmatch(r"[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]", args.bdf):
        parser.error("--bdf must be a full PCI address, for example 0001:10:00.0")
    args.bdf = args.bdf.lower()
    if any(size not in DEFAULT_OPS for size in args.io_bytes):
        parser.error("--io-bytes must select 512, 4096, or both")
    args.ops_by_size = {size: getattr(args, f"ops_{size}") or args.ops or DEFAULT_OPS[size]
                        for size in args.io_bytes}
    for size, ops in args.ops_by_size.items():
        if not 2 <= ops <= 2**30 or any(ops % n for n in args.threads):
            parser.error(f"{size} B trial ops must be divisible by every thread count and in [2, 2^30]")
    if not 0 < args.peak_fraction <= 1:
        parser.error("--peak-fraction must be in (0, 1]")
    if max(args.qps) > 256 or any(d < 4 or d > 4096 or d & (d - 1) for d in args.queue_depths):
        parser.error("QP counts must be at most 256 and queue depths powers of two in [4, 4096]")
    if not 32 <= args.block_threads <= 1024 or args.block_threads % 32:
        parser.error("--block-threads must be warp-aligned and in [32, 1024]")
    if (args.window > 4096 or args.cache_slots > 65536 or args.cache_ways > 32
            or args.cache_slots % args.cache_ways or args.request_slots > 1048576
            or args.sq_batch > 65535 or args.sq_wait_us > 1000000 or args.timeout_seconds > 86400):
        parser.error("invalid benchmark resource configuration")
    if args.extra_batch > 64 or args.extra_wait_us > 1000000:
        parser.error("follow-up batch must be in [1, 64] and wait in [1, 1000000] us")
    if args.controller_extra_threshold > 2**32 - 1:
        parser.error("controller follow-up threshold must fit in a uint32")
    args.pages_by_size = {size: 1 << (ops - 1).bit_length() for size, ops in args.ops_by_size.items()}
    return args


def check_bound_instance(device, bdf):
    node = device.resolve(strict=True)
    info = node.stat()
    if not stat.S_ISCHR(info.st_mode):
        raise RuntimeError(f"{node} must be a libnvm character device")
    entry = Path("/sys/class/misc") / node.name
    if (entry / "dev").read_text().strip() != f"{os.major(info.st_rdev)}:{os.minor(info.st_rdev)}":
        raise RuntimeError(f"{node} does not match the registered misc device")
    pci = (entry / "device").resolve(strict=True)
    ids = tuple((pci / key).read_text().strip().lower() for key in ("vendor", "device"))
    if pci.name != bdf or ids != SWARMIO_IDS:
        raise RuntimeError(f"{node} resolves to {pci.name} {ids}, expected SwarmIO at {bdf}")
    params = {key: (PARAMETERS / key).read_text().strip()
              for key in MODULE_KNOBS if (PARAMETERS / key).exists()}
    if (params.get("dsa_num_devs") != "1" or params.get("disp_using_dma") != "Y"
            or params.get("worker_using_dma") != "Y"):
        raise RuntimeError("Expected one DSA with dispatcher DMA and payload DMA enabled")
    if params.get("prepare_unload", "0") != "0":
        raise RuntimeError("SwarmIO is preparing to unload")
    return params


def command(args, size, qps, qd, threads):
    options = {
        "device": args.device, "mode": "throughput", "gpu": args.gpu, "nsid": args.nsid,
        "io-bytes": size, "lba": args.lba, "pages": args.pages_by_size[size], "qps": qps, "queue-depth": qd,
        "threads": threads, "block-threads": args.block_threads, "requests": args.ops_by_size[size] // threads,
        "window": args.window, "cache-slots": args.cache_slots, "cache-ways": args.cache_ways,
        "request-slots": args.request_slots, "sq-mode": args.sq_mode, "sq-batch": args.sq_batch,
        "sq-wait-us": args.sq_wait_us, "extra-batch": args.extra_batch, "extra-wait-us": args.extra_wait_us,
        "timeout-seconds": args.timeout_seconds,
    }
    cmd = [str(args.binary.resolve())]
    for key, value in options.items():
        cmd.extend(("--" + key, str(value)))
    if threshold := getattr(args, "controller_extra_threshold", 0):
        cmd.extend(("--controller-extra-threshold", str(threshold)))
    if args.sq_publish_breakdown:
        cmd.append("--sq-publish-breakdown")
    elif args.sq_publish_profile:
        cmd.append("--sq-publish-profile")
    if args.stage_profile_stride:
        cmd.extend(("--stage-profile-stride", str(args.stage_profile_stride)))
    return cmd


def rows_from_log(text, size, qps, qd, threads, ops, pages, extra_batch, extra_wait_us,
                  sq_publish_profile=False, sq_publish_breakdown=False, controller_extra_threshold=0):
    keys = ("mode=", "completed=", "main=", "held_cids=", "kernel_us=", "app_sq_tail_cas_attempts=",
            "sq_predecessor_wait_samples=")
    values = dict(token.split("=", 1) for line in text.splitlines() if line.startswith(keys)
                  for token in line.split() if "=" in token)
    if "PASS" not in text.splitlines() or values.get("mode") != "throughput":
        raise ValueError("missing throughput PASS")
    extra = int(values["extra"])
    max_covered = int(values["max_extra_covered"])
    max_coverage = ops if controller_extra_threshold else extra_batch
    if not 1 <= max_covered <= max_coverage or not extra <= ops <= extra * max_covered:
        raise ValueError("invalid follow-up READ count or batch coverage")
    if int(values.get("controller_extra_threshold", 0)) != controller_extra_threshold:
        raise ValueError("reported controller follow-up threshold does not match the requested threshold")
    physical_ops = ops + extra
    expected = {
        "io_bytes": size, "actual_qps": qps, "sq_depth": qd, "cq_depth": qd, "app_threads": threads,
        "pages": pages, "requests_per_worker": ops // threads,
        "extra_batch": extra_batch, "extra_wait_ns": extra_wait_us * 1000,
        "completed": ops, "main": ops, "extra_covered": ops, "cqe": physical_ops,
        "sq_published": physical_ops, "sq_reclaimed": physical_ops,
        "hits": 0, "merged": 0, "failed": 0, "held_cids": 0, "live_requests": 0,
        "slot_references": 0, "protocol_error": 0, "device_errors": 0,
    }
    for key, want in expected.items():
        if int(values[key]) != want:
            raise ValueError(f"{key}={values[key]}, expected {want}")
    lba_bytes = int(values["lba_bytes"])
    if lba_bytes <= 0 or size % lba_bytes:
        raise ValueError(f"{size} B READ does not cover an integer number of {lba_bytes} B logical blocks")
    elapsed = float(values["kernel_us"])
    logical = float(values["logical_iops"])
    physical = float(values["physical_iops"])
    if not all(math.isfinite(x) and x > 0 for x in (elapsed, logical, physical)):
        raise ValueError("invalid duration or IOPS")
    # Kernel times and rates are rounded independently in the executable.
    if not (math.isclose(logical, 1e6 * ops / elapsed, rel_tol=1e-4)
            and math.isclose(physical, 1e6 * physical_ops / elapsed, rel_tol=1e-4)):
        raise ValueError("inconsistent logical and physical IOPS")
    row = dict(logical_iops=logical, physical_iops=physical, kernel_us=elapsed, lba_bytes=lba_bytes,
               busy=int(values["busy"]), active_qps=int(values["active_qps"]),
               max_cids_per_qp=int(values["max_cids_per_qp"]),
               sq_doorbells=int(values["sq_doorbells"]), gpu_pci=values["gpu_pci"],
               extra_reads=extra, mean_main_reads_per_extra=ops / extra, max_extra_covered=max_covered)
    if sq_publish_profile or sq_publish_breakdown:
        fields = ("app_sq_tail_cas_attempts", "app_sq_tail_cas_failures", "sq_publish_samples",
                  "sq_ready_to_db_p50_ns", "sq_ready_to_db_p99_ns")
        row.update({key: int(values[key]) for key in fields})
        attempts, failures, samples, p50, p99 = (row[key] for key in fields)
        if (attempts != (ops if values["sq_mode"] == "direct" else 0)
                or not 0 <= failures <= attempts or not 0 <= samples <= physical_ops
                or not 0 <= p50 <= p99 or bool(samples) != bool(p50)):
            raise ValueError("invalid SQ publish profile")
    if sq_publish_breakdown:
        blocked = int(values["sq_predecessor_wait_samples"])
        if not 0 <= blocked <= row["sq_publish_samples"]:
            raise ValueError("invalid SQ predecessor wait count")
        row["sq_predecessor_wait_samples"] = blocked
        for stage in ("predecessor", "publisher"):
            prefix = f"sq_{stage}_wait_"
            mean = float(values[prefix + "mean_ns"])
            p50, p99 = (int(values[prefix + key]) for key in ("p50_ns", "p99_ns"))
            if not math.isfinite(mean) or mean < 0 or not 0 <= p50 <= p99:
                raise ValueError(f"invalid SQ {stage} wait")
            row.update({prefix + "mean_ns": mean, prefix + "p50_ns": p50, prefix + "p99_ns": p99})
    return row


def launch(cmd, logfile):
    with logfile.open("w") as log, subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as job:
        try:
            return job.wait()
        except KeyboardInterrupt:
            print("Interrupting the benchmark and waiting for its device drain.", file=sys.stderr, flush=True)
            if job.poll() is None:
                job.send_signal(signal.SIGINT)
            while True:
                try:
                    job.wait()
                    break
                except KeyboardInterrupt:
                    continue
            raise


def point_metrics(trials, repeats):
    groups = {}
    for trial in trials:
        if trial["status"] == "ok":
            key = trial["io_bytes"], trial["qps"], trial["queue_depth"], trial["threads"]
            groups.setdefault(key, []).append(trial)
    results = []
    for (size, qps, qd, threads), rows in sorted(groups.items()):
        if len(rows) != repeats:
            continue
        rates = [item["logical_iops"] for item in rows]
        median = statistics.median(rates)
        results.append(dict(io_bytes=size, qps=qps, queue_depth=qd, threads=threads, trials=len(rows),
                            median_logical_iops=median, min_logical_iops=min(rates), max_logical_iops=max(rates),
                            median_physical_iops=statistics.median(item["physical_iops"] for item in rows),
                            median_main_reads_per_extra=statistics.median(item["mean_main_reads_per_extra"]
                                                                         for item in rows),
                            median_active_qps=statistics.median(item["active_qps"] for item in rows),
                            median_busy=statistics.median(item["busy"] for item in rows),
                            median_gib_s=median * size / 2**30))
    return results


def pick_peak(points, fraction):
    top = max(points, key=lambda item: (item["median_logical_iops"], -item["threads"]))
    target = top["median_logical_iops"] * fraction
    knee = min((item for item in points if item["median_logical_iops"] >= target),
               key=lambda item: (item["threads"], -item["median_logical_iops"]))
    return top, knee, target


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        if fields:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


def write_results(args, trials):
    write_csv(args.out / "trials.csv", trials)
    points = point_metrics(trials, args.repeats)
    write_csv(args.out / "summary.csv", points)
    shapes = {}
    for item in points:
        shapes.setdefault((item["io_bytes"], item["qps"], item["queue_depth"]), []).append(item)
    per_shape = []
    for (size, qps, qd), rows in sorted(shapes.items()):
        top, knee, _ = pick_peak(rows, args.peak_fraction)
        per_shape.append(dict(io_bytes=size, qps=qps, queue_depth=qd, best_threads=top["threads"],
                              peak_logical_iops=top["median_logical_iops"],
                              first_near_peak_threads=knee["threads"],
                              largest_measured_threads=max(item["threads"] for item in rows)))
    write_csv(args.out / "geometry-summary.csv", per_shape)
    by_size = {}
    for size in args.io_bytes:
        rows = [item for item in points if item["io_bytes"] == size]
        result = dict(completed_points=len(rows))
        if rows:
            top, knee, target = pick_peak(rows, args.peak_fraction)
            shape = shapes[(size, top["qps"], top["queue_depth"])]
            result.update(highest=top, min_threads_at_fraction=knee, threshold_iops=target,
                          at_largest_measured_threads=top["threads"] == max(item["threads"] for item in shape))
        by_size[str(size)] = result
    report = dict(completed_points=len(points), threshold_fraction=args.peak_fraction, by_io_bytes=by_size)
    if len(by_size) == 1:
        report.update(next(iter(by_size.values())))
    (args.out / "peak.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def run(args):
    points = list(itertools.product(args.io_bytes, args.qps, args.queue_depths, args.threads))
    if args.dry_run:
        for size, qps, qd, threads in points:
            print(f"{args.repeats}x {shlex.join(command(args, size, qps, qd, threads))}")
        return 0

    args.binary = args.binary.resolve(strict=True)
    args.device = args.device.resolve(strict=True)
    params = check_bound_instance(args.device, args.bdf)
    args.out.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                          capture_output=True, text=True, check=False).stdout.strip()
    manifest = dict(options=vars(args), swarmio=params, bam_head=head,
                    binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest())
    (args.out / "config.json").write_text(json.dumps(manifest, indent=2, default=str) + "\n")

    trials = []
    try:
        for size, qps, qd, threads in points:
            cmd = command(args, size, qps, qd, threads)
            ops, pages = args.ops_by_size[size], args.pages_by_size[size]
            for repeat in range(1, args.repeats + 1):
                if check_bound_instance(args.device, args.bdf) != params:
                    raise RuntimeError("SwarmIO module configuration changed during the sweep")
                stem = f"b{size}-t{threads}-qp{qps}-qd{qd}-run{repeat}"
                log = args.out / (stem + ".log")
                trial = dict(io_bytes=size, qps=qps, queue_depth=qd, threads=threads, repeat=repeat,
                             logical_ops=ops, pages=pages, log=log.name, status="interrupted")
                print(f"{stem}: {ops} reads", flush=True)
                trials.append(trial)
                rc = launch(cmd, log)
                contents = log.read_text(errors="replace")
                if rc == 77 and (capacity := re.search(r"^CAPACITY .*max_app_threads=(\d+)$", contents, re.M)):
                    trial.update(status="capacity", max_app_threads=int(capacity.group(1)))
                    print(capacity.group(0), flush=True)
                    break
                trial["status"] = "failed"
                if rc:
                    raise RuntimeError(f"Benchmark exited with {rc}; see {log}")
                try:
                    trial.update(rows_from_log(contents, size, qps, qd, threads, ops, pages,
                                               args.extra_batch, args.extra_wait_us, args.sq_publish_profile,
                                               args.sq_publish_breakdown, args.controller_extra_threshold))
                except (KeyError, ValueError) as error:
                    raise RuntimeError(f"Invalid result in {log}: {error}") from error
                trial["status"] = "ok"
                print(f"  {trial['logical_iops']:,.0f} logical IOPS", flush=True)
    finally:
        report = write_results(args, trials)

    missing = False
    for size, result in report["by_io_bytes"].items():
        if not result["completed_points"]:
            print(f"{size} B: no complete throughput points", file=sys.stderr)
            missing = True
            continue
        top, knee = result["highest"], result["min_threads_at_fraction"]
        print(f"{size} B peak: {top['median_logical_iops']:,.0f} logical IOPS at "
              f"{top['threads']} threads, {top['qps']} QP, QD {top['queue_depth']}")
        print(f"{size} B first point reaching {args.peak_fraction:.1%}: {knee['threads']} threads, "
              f"{knee['qps']} QP, QD {knee['queue_depth']}")
        if result["at_largest_measured_threads"]:
            print(f"{size} B peak is at the largest measured thread count for its QP/QD; saturation is unconfirmed.")
    return 1 if missing else 0


def interrupt(_signum, _frame):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupt)
    try:
        sys.exit(run(parse_args()))
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
