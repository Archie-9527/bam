# BaM 异步 I/O Microbenchmark

nvm-async-io-bench 使用实际的 SwarmIO NVMe SQ/CQ 和 GPU DMA 映射。它为每个在途请求预分配独立的 4 KiB DMA 槽，由一个 CQ lane 顺序处理一个 QP 的完成项。应用侧和 CQ 侧在同一个 cooperative kernel 内运行。

程序沿用 BaM 的 CID 分配与 SQ 发布路径。每个 QP 只有一个 SQ 生产 lane。它负责发布主 READ 和附加 READ，CQ lane 负责轮询、回收和更新软件状态。三种模式共用这一队列实现。

| 模式 | 负载 | 检查 |
| --- | --- | --- |
| queue | 每轮提交一组主 READ。生产者等整轮终态到齐才读取各请求结果。 | CQ phase 回绕、SQHD 回收、每 QP 独立 CID、CID 复用、软件错误交付。 |
| saturation | 每轮先提交满普通请求额度，再开放 CQ 消费。成功的主 READ 各跟一条附加 READ。 | 满额时 SQ 和 CQ 能继续推进，附加 READ 发出，全部请求和 CID 归还。 |
| verify | 与 saturation 的 READ 路径相同，GPU 在软件终态发布后逐页比对原始数据。 | 不同 LBA、槽内数据被读过后的复用、附加 READ 后的 GPU 数据可见性。 |

普通请求窗口默认为实际的 min(SQ 深度 − 2, CQ 深度 − 1)。通过 --window 可在保持硬件队列深度的同时限制每 QP 的在途请求和 DMA 槽数量。对等深 SQ/CQ，窗口在 SQ 环保留空槽之外再留一个提交位置。saturation 分轮提交，有意让生产者先耗尽普通请求额度。它覆盖主 READ 与附加 READ 在同一轮交错完成。正式异步接口中的多生产者资源争用仍需单独验证。

## 编译

在服务器的 BaM 源码目录，从已有的 CUDA 构建目录编译新目标。以下命令沿用交接文档里的 build-profile-cuda13 目录，可替换为已配置好的 BaM 构建目录。

~~~bash
cmake --build build-profile-cuda13 --target async-io-benchmark-module --parallel
build-profile-cuda13/bin/nvm-async-io-bench --help
~~~

程序会初始化和重置指定的实验控制器，测试请求只发 READ。运行前确认 --device 指向当前 SwarmIO 实例，并停止该 namespace 上的其他应用。超时、收到 SIGINT/SIGTERM 或发现控制器故障时，程序沿用 SwarmIO 的 CC.EN / CSTS.RDY 排空约定，等待确认后才释放映射。该入口面向已实现此约定的 SwarmIO 设备。

## 按顺序执行

以下命令假设实验区从 LBA 0 开始，已有至少 16 个 4 KiB 页可读。若实验区使用其他起始地址，在每条命令中加 --lba 和对应 LBA。

~~~bash
set -o pipefail
bench=build-profile-cuda13/bin/nvm-async-io-bench
device=/dev/libnvm0
out="results/async-io-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
git rev-parse HEAD | tee "$out/bam-head.txt"
~~~

**1. 队列回绕、CID 复用与多 QP**

~~~bash
sudo "$bench" --device "$device" --mode queue \
  --qps 1 --queue-depth 8 --requests 66048 --timeout-seconds 180 \
  2>&1 | tee "$out/01-wrap-cid-reuse.log"

sudo "$bench" --device "$device" --mode queue \
  --qps 32 --queue-depth 16 --requests 1024 \
  2>&1 | tee "$out/02-multi-qp.log"

sudo "$bench" --device "$device" --mode queue \
  --qps 1 --queue-depth 8 --requests 256 --inject-error \
  2>&1 | tee "$out/03-error-delivery.log"
~~~

第一条在同一个 QP 上跨过 65,536 个 CID。第二条检查实际创建的 QP 数，只有实际创建 32 QP 才算覆盖目标规模。第三条在第一个成功的物理 CQE 上注入一次软件失败，保留原始设备状态，预期 injected_errors=1、failed_requests=1、device_errors=0。这一步验证软件错误交付，真实设备错误 CQE 需要另测。

**2. 满载和附加 READ**

~~~bash
sudo "$bench" --device "$device" --mode saturation \
  --qps 1 --queue-depth 8 --requests 1024 \
  2>&1 | tee "$out/04-saturation-1qp.log"

sudo "$bench" --device "$device" --mode saturation \
  --qps 32 --queue-depth 512 --requests 2048 \
  2>&1 | tee "$out/05-saturation-32qp.log"
~~~

检查 full_waves 大于 0，且每个满额轮次的附加 READ 都已发出。没有设备错误时，每个请求恰好对应一条主 READ 和一条附加 READ。

**3. GPU 上逐页校验数据**

空的 SwarmIO 盘也可以测试。先向同一个虚拟盘的保留 LBA 区间写入 16 个不同的 4 KiB 测试页，保留写入源文件作为参考。直接操作块设备即可，无需创建文件系统。benchmark 仍只发 READ。SwarmIO 构建需启用实际 payload 传输，即 CONFIG_SWARMIO_WORKER_SKIP_IO=n。

先在 BaM 目录生成参考文件，再用项目脚本将同一个虚拟控制器暂时切回 Linux nvme 驱动。保持 SwarmIO 实例运行。以下 BDF 采用实验脚本的示例值，按服务器实际的虚拟控制器修改。切换前先结束使用 libnvm 的测试进程。

~~~bash
reference="$(realpath "$out")/known-pages.raw"
python3 - "$reference" <<'PYTHON'
import hashlib
import sys
from pathlib import Path

pages = [hashlib.shake_256(f"bam-async-io-page-{i}".encode()).digest(4096)
         for i in range(16)]
Path(sys.argv[1]).write_bytes(b"".join(pages))
PYTHON

swarmio_root=$(git -C .. rev-parse --show-toplevel)
bdf=0001:10:00.0
sudo bash "$swarmio_root/scripts/load_bam.sh" -u "$bdf"
sudo udevadm settle
lsblk -o NAME,PATH,MODEL,SIZE,LOG-SEC,MOUNTPOINT
~~~

将下面的 ns 改成该 BDF 对应的未挂载实验 namespace，例如 /dev/nvme2n1。下面的写入只覆盖从 4 MiB 偏移开始的 64 KiB 保留区间。命令先校验块设备的 sysfs 路径属于指定的 BDF，再写入并从盘上直接读回比对。只在比对成功后切回 libnvm。

~~~bash
ns=/dev/nvmeXn1
ns_path=$(readlink -f "/sys/class/block/$(basename "$ns")")
if [[ -b "$ns" && "$ns_path" == *"/$bdf/"* ]] &&
   sector_bytes=$(sudo blockdev --getss "$ns") &&
   (( sector_bytes > 0 && 4096 % sector_bytes == 0 )) &&
   sudo dd if="$reference" of="$ns" bs=4096 seek=1024 count=16 \
     oflag=direct conv=notrunc,fsync status=none &&
   (sudo dd if="$ns" bs=4096 skip=1024 count=16 iflag=direct status=none |
     cmp "$reference" -); then
  lba=$((4 * 1024 * 1024 / sector_bytes))
  printf 'Fixture verified at LBA %s\n' "$lba"
  sudo bash "$swarmio_root/scripts/load_bam.sh" "$bdf"
else
  echo "Fixture setup failed. Check the namespace, BDF and payload configuration." >&2
fi
~~~

512 B 逻辑块对应 lba=8192。重新绑定后确认 device 仍指向这个实例的 libnvm 设备，然后在同一 shell 中运行 GPU 校验。

~~~bash

sudo "$bench" --device "$device" --mode verify --reference "$reference" \
  --lba "$lba" --pages 16 --qps 1 --queue-depth 16 --requests 256 \
  2>&1 | tee "$out/06-verify-1qp.log"

sudo "$bench" --device "$device" --mode verify --reference "$reference" \
  --lba "$lba" --pages 16 --qps 32 --queue-depth 512 --requests 2048 \
  2>&1 | tee "$out/07-verify-32qp.log"
~~~

两次运行都应输出 PASS。checked_pages 应等于实际 QP 数乘以每 QP 的请求数，mismatched_pages 应为 0。同一槽下一轮会读相邻页，比较覆盖整个 4 KiB。单次 PASS 只说明当前 GPU、SwarmIO 构建和实验负载下的结果。

**4. 对比 256 QP 时的 CQ 驻留布局**

~~~bash
for blocks in 1 2; do
  sudo "$bench" --device "$device" --mode queue \
    --qps 256 --queue-depth 512 --window 32 --requests 8192 --cq-blocks "$blocks" \
    2>&1 | tee "$out/08-layout-$blocks-block.log"
done
~~~

256 QP、QD 512 下，默认窗口 510 会映射 510 MiB 的 DMA 数据区，加上约 32 MiB 的 SQ/CQ 映射。这里两组统一使用窗口 32，把数据区降为 32 MiB。如果暂时使用没有 --window 的旧二进制，可以把两组的 --queue-depth 一起改为 32，对应窗口 30。日志在初始化队列和映射数据区前分别打印 stage=queue_setup 和 stage=payload_map。若仍报 Cannot allocate memory，用最后一条 stage 定位失败阶段，并保留 nvidia-smi -q -d MEMORY 的 BAR1 Total/Free 和内核日志。两组必须用相同的实际窗口和 QP 数。

确认两次 actual_qps 都是 256，分别对应 1 个 256 线程的 CQ block 和 2 个 128 线程的 CQ block。两次都保持一个 lane 对应一个 CQ，同时启动相同数量的生产者线程，生产者 block 同样按 1 或 2 个分组。对比 kernel_us、logical_iops、phase_checks、phase_misses，以及每 QP 每 64 个请求采样一次的 submit_to_terminal_p99_ns。P99 从主 READ 进入 SQ 提交路径前计到 CQ 处理终态，包含设备执行和轮询时间。phase_misses 统计遇到未就绪队首的次数，包括一轮已有收获后遇到的队首。驱动写入 CQE 的精确时间没有被采集。

所有模式都逐 QP 校验物理命令、CQE、SQ 回收与逻辑完成计数，另在计时结束后扫描 CID 分配器和命令表确认没有泄漏。成功返回 0 并打印 PASS。若输出 FAIL 或超时，保留此轮日志和对应 SwarmIO 日志。
