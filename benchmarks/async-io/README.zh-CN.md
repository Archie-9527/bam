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

保留当前 SwarmIO 实例及其 libnvm 绑定。实验 06、07 使用预先准备好的原始参考文件，文件内容要与同一个 SwarmIO 实例上指定 LBA 区间逐字节一致。16 个 4 KiB 页共 65,536 字节，相邻页以及首尾页需要不同。verify 只提交 READ。

共享服务器上跳过驱动切换和 libnvm 模块重载。重载 libnvm 时，驱动也会探测其他当前未绑定的 NVMe 设备。空盘没有对应的参考数据时，把 06、07 记为未执行。其他实验仍可用来判断 CQ 消费和资源回收，数据可见性与 LBA 内容的验收留待补测。

运行前通过 sysfs 确认当前字符设备对应预期的 SwarmIO PCI BDF。以下步骤只读取 sysfs。

~~~bash
node=$(basename "$(readlink -e "$device")")
pci=$(readlink -e "/sys/class/misc/$node/device")
printf 'Mapped PCI device: %s\n' "$pci"
cat "$pci/vendor" "$pci/device"
~~~

当前 SwarmIO 的 PCI vendor/device 标识为 0x0c51 / 0x0110。还需核对路径末尾的 BDF 与启动日志中的测试设备相同。已知参考数据就绪后，将以下两个变量设为实际文件和对应起始 LBA。

~~~bash
reference=/path/to/known-pages.raw
lba=8192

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

## 完整页读取路径

旧的 queue、saturation、verify 模式继续用来隔离测试物理队列。page 和 page-verify 通过公开的 BaM 异步页接口运行，同一个 kernel 内有专用 CQ lane 和发请求的应用 lane。dedicated 模式还为每个 SQ 分配一个专用发布 lane。

### GPU 应用接入

在主机端包含 include/async_io.h，使用一个新建的 Controller 和后备范围来创建 PageReader。每个 Range 定义起始 LBA 和页数。单控制器的映射与 BaM 的连续 range 一致，页号按每页包含的逻辑块数转换成 LBA。页大小默认为 4096 字节，超过一个 NVMe 内存页时按需生成 PRP2 或一级 PRP list。

~~~cpp
bam_async::ReaderOptions config;
config.sq_mode = bam_async::SqMode::dedicated;
bam_async::PageReader reader(controller, {{first_lba, page_count}}, config);
auto device_reader = reader.device_view();
~~~

把 device_reader 按值传入应用的 cooperative kernel。每个 QP 恰好安排一个 lane 执行 run_cq(q)。dedicated 模式下额外安排一个 lane 执行 run_sq(q)。按 kernel 的 block 大小和资源用量约束 cooperative grid 的驻留容量。benchmark 的 run_pages 演示了这种角色分配。

应用 lane 调用 async_read_page(range, page, dst, dst_capacity)。缓存命中当场复制并返回 Success。Pending 返回一个句柄，应用可以继续计算或提交其他页，稍后调用 check_and_load_page(handle)。同一页的在途请求共享底层读，各自保留独立的目标缓冲区，在句柄结束前保证目标有效。Busy 表示本次提交没有被接收，可以重试。Failed 表示参数、停止状态或设备错误。已经消费的句柄返回 InvalidHandle。句柄仅可交给发出它的 reader。

普通提交预留一个 SQ 位置给附加 READ。主 READ 成功后，CQ lane 把加载放入该 QP 的待处理队列。默认每个实际缺页发一条附加 READ。设置 `--extra-batch` 后，同一个 QP 中已收到成功 CQE 的多个主 READ 可以共用一条附加 READ。它复用批首的 CID 和 DMA 目标，完成后才发布整批页的状态。附加 READ 失败时，整批都收到该 NVMe 错误。未凑满的批次在 `--extra-wait-us` 到期或停止接收请求后可以提交，实际门铃还受 SQ 发布时机约束。合并到同页的应用请求共用该次加载。持有待消费句柄时，缓存页保持固定。

设置 `--controller-extra-threshold N` 或 `ReaderOptions::controller_extra_threshold` 可以在一个控制器的多个 QP 间共享附加 READ。每个 CQ lane 按轮询批次发布已观察到的主 CQE。任意有待处理请求的 CQ lane 可以发起附加 READ，发起前截取控制器完成序号。全控制器最多有一条附加 READ 在途，各 CQ lane 在它成功后释放自己队列中已覆盖的请求。`N` 是跨 QP 的触发阈值，实际覆盖数以命令发布前截取的序号为准。否则由 `--extra-wait-us` 或停止接收请求触发，逐 QP 的 `--extra-batch` 仅控制原有策略。跨 QP 附加 READ 失败时，reader 停止接收新请求。上次成功覆盖的加载仍可读，其余加载在各自主 READ 收尾后返回失败。

跨 QP 模式沿用 BaM 同控制器附加 READ 的 DMA 可见性机制。先在目标平台用 `page-verify` 和独立准备的参考数据校验负载，再用 `throughput` 比较 `median_logical_iops`、`median_physical_iops` 和 `median_main_reads_per_extra`。对照组沿用逐 QP 策略，在实验组命令中增加 `--controller-extra-threshold 1024` 即可保持其他参数一致。

direct 模式由提交者尝试发布已连续就绪的 SQE，CQ lane 会补发遗留的连续区间。dedicated 模式由专用 SQ lane 在凑够 --sq-batch、等待达到 --sq-wait-us 或停止接收时写 doorbell。尚未就绪的 ticket 保留在发布边界之后。

应用收尾时调用 stop_accepting()，继续查询并消费所有已经接收的句柄。服务 lane 排空后退出。同步 kernel 结束后可调用 reader.audit() 检查未归还 CID、请求记录和缓存引用，然后释放 reader 与 Controller。与 SwarmIO 联调时让 Controller 启用故障状态映射，host watchdog 申请排空后，CQ 服务在确认 CSTS.RDY 清零时完成尚未结束的失败请求。一个 reader 独占其 QP 和 DMA 槽，旧同步接口应使用独立的队列和缓存。

### 在现有绑定下跑通页接口

以下命令保持现有的 SwarmIO 和 libnvm 绑定。page 模式可在空盘上检查 API 和完成流程。设置较少的缓存槽和较多的后备页可以覆盖淘汰和 Busy 重试。page 模式不比对 payload。

~~~bash
for sq_mode in direct dedicated; do
  sudo "$bench" --device "$device" --mode page \
    --qps 32 --queue-depth 512 --window 4 --requests 2048 --pages 16 \
    --cache-slots 8 --cache-ways 4 --request-slots 64 \
    --sq-mode "$sq_mode" --sq-batch 32 --sq-wait-us 4 \
    2>&1 | tee "$out/page-$sq_mode.log"
done
~~~

这里的 --window 是每个应用 lane 的在途句柄上限。两组应用 lane 访问同一个页序列，每条请求拥有独立的目标槽。判通过程检查主和附加 READ 的完成数、物理提交与回收数，以及最终的 held_cids、live_requests 和 slot_references。hits 是直接命中的次数，merged 是合并到其他缺页加载的应用请求数。

已通过独立方式准备好第 3 节的参考数据后，给上述命令加 --lba "$lba" --reference "$reference"，把模式改为 page-verify，bitwise 校验应用目标缓冲区。BAM_IO_PROFILE=ON 额外输出应用完成等待 P99、SQ ready 至发布的平均和最大等待、CQ phase 检查及其 miss。BAM_IO_PROFILE=OFF 用于吞吐对照。

## 单 DSA 异步读吞吐扫描

throughput 模式测量完整异步读 API。GPU 应用线程通过 async_read_page() 发请求，通过 check_and_load_page() 消费句柄和复制页数据。专用 CQ 和可选的专用 SQ lane 不计入提交线程数。--threads 是实际启动并发起请求的 GPU 应用 lane 数。--block-threads 固定 CUDA block 大小，默认 64。--window 是每个应用 lane 的在途句柄上限，扫线程时保持固定。

沿用之前 SwarmIO 单 DSA 吞吐测试的参数轴和统计口径。每轮固定主请求总数，每个线程点运行三次，按中位数报告。SQ 模式、每线程窗口、GPU、DSA、缓存槽数和每种粒度的读区间在一个结果集内固定。每轮对请求地址使用确定性的伪随机排列，每个地址最多读取一次。测试覆盖缺页读取，日志要求 hits=0、merged=0。旧 BaM 吞吐测试在 128 MiB 范围里重复每线程选定的 LBA，两组地址负载有差异。

扫描脚本默认先测 512 B 再测 4 KiB。只测主要粒度时指定 --io-bytes 512。默认每轮 512 B 运行 4,194,304 个主请求，覆盖 2 GiB；4 KiB 运行 1,048,576 个主请求，覆盖 4 GiB。用 --ops 同时覆盖两种粒度的请求数，也可以用 --ops-512 和 --ops-4096 分别指定。每种粒度的总请求数必须能被扫描中的每个线程数整除。空盘即可运行，测试保持只读。

在 512 B LBA 的 namespace 上，512 B 的主 READ 读 1 个逻辑块，4 KiB 的主 READ 读 8 个逻辑块。两种模式的附加 READ 都读 1 个逻辑块。512 B 测试需要 namespace 本身支持 512 B 逻辑块。

### 保持当前绑定并编译

使用已加载的单 DSA SwarmIO 吞吐配置与 libnvm 字符设备。dispatcher 和 worker 的 DSA DMA 都应处于开启状态。扫描脚本只读核对 SwarmIO 模块参数、字符设备及其 PCI BDF，保留当前配置和绑定。运行前结束占用同一虚拟控制器的其他 benchmark。吞吐使用无插桩的 SwarmIO 模块和 BAM_IO_PROFILE=OFF 的 BaM 二进制。

在服务器的 BaM 目录执行。从已配置好的 CUDA 构建目录编译，以下以 build-cuda13 为例。

~~~bash
build=build-cuda13
cmake -S . -B "$build" -DBAM_IO_PROFILE=OFF
cmake --build "$build" --target async-io-benchmark-module --parallel

bench="$build/bin/nvm-async-io-bench"
device=/dev/libnvm0
bdf=0001:10:00.0
~~~

将 bdf 改为这轮 SwarmIO 虚拟盘的实际 PCI 地址。先跑 4 个线程点，一次重复用于冒烟。加 --dry-run 可仅查看命令矩阵。

~~~bash
sudo python3 benchmarks/async-io/run_throughput.py \
  --binary "$bench" --device "$device" --bdf "$bdf" \
  --io-bytes 512,4096 \
  --threads 64,256,1024,4096 --qps 32 --queue-depths 512 \
  --ops 65536 --repeats 1 --out "results/async-single-smoke-$(date +%Y%m%d-%H%M%S)"
~~~

### 正式扫描和结果

~~~bash
sudo python3 benchmarks/async-io/run_throughput.py \
  --binary "$bench" --device "$device" --bdf "$bdf" \
  --io-bytes 512,4096 --ops-512 4194304 --ops-4096 1048576 \
  --threads 64,256,1024,4096,8192,16384,32768,65536 \
  --qps 32,64,128,256 --queue-depths 512 \
  --window 1 --sq-mode dedicated --repeats 3 \
  --out "results/async-single-throughput-$(date +%Y%m%d-%H%M%S)"
~~~

需要覆盖旧测试的 QD 矩阵时，使用 --queue-depths 256,512,1024。如果最高点位于该 QP/QD 已测线程数的上界，结果只能说明当前扫描范围内的最高值。可以在临近峰值处细化线程步长，或把窗口、SQ 模式作为下一组固定参数来测。

| 文件 | 内容 |
| --- | --- |
| config.json | BaM HEAD、二进制哈希、SwarmIO 参数和扫描条件 |
| trials.csv 与每轮日志 | READ 粒度、实际线程/QP/QD、逻辑和物理 IOPS、实际有完成的 QP 数、重试次数、资源回收和附加 READ 覆盖数 |
| summary.csv | 分粒度和配置记录逻辑 IOPS 中位数和最小/最大值、物理 IOPS 中位数、有效带宽和每条附加 READ 平均覆盖数的中位数 |
| geometry-summary.csv | 各粒度、QP/QD 下的峰值线程数及首次达到该配置峰值 95% 的线程数 |
| peak.json | 按 512 B 和 4 KiB 分别报告最高逻辑 IOPS 和配置、达到该粒度峰值 95% 的最小已测线程数，以及峰值是否落在扫描上界 |

主结果用逻辑 IOPS，等于应用完成的请求数除以 kernel 时长。有效带宽按主 READ 粒度换算，物理 IOPS 单独统计主 READ 与附加 READ。GPU 无法让指定线程和 SQ/CQ 服务同时驻留时，该点记录为 capacity 并排除在峰值之外。日志会保留当前 block 几何可驻留的提交线程数上限。

### SQ 发布诊断

用 `BAM_IO_PROFILE=OFF` 编译，在吞吐脚本上加 `--sq-publish-profile`。每轮日志和 `trials.csv` 会记录以下字段。

| 字段 | 含义 |
| --- | --- |
| `app_sq_tail_cas_attempts`、`app_sq_tail_cas_failures` | 应用线程尝试获取 SQ tail 锁的 CAS 次数和失败次数。计数由每个应用线程本地累加。 |
| `sq_publish_samples` | 每个 QP 每 64 个 SQ ticket 采 1 个，包含主 READ 和附加 READ。 |
| `sq_ready_to_db_p50_ns`、`sq_ready_to_db_p99_ns` | 从写入就绪标记前到发布侧 MMIO 写之前的 GPU 时间差分位数，按直方图区间上界报告。样本数为零时两个字段都是 0。 |

保持应用线程数、在途窗口和 block 大小相同，对照 `direct` 与 `dedicated --sq-batch 1`。`dedicated` 的应用线程 CAS 计数为零。延迟测量针对 GPU 发布侧，控制器收到门铃的时刻另需设备侧采样。吞吐基线用关闭采样的结果。

将采样开关换成 `--sq-publish-breakdown` 可进一步拆分等待。对同一 QP 中的 SQ ticket `i`，记 `R[i]` 为它的就绪时间，`P[i] = max(R[0..i])` 为截至该 ticket 的前缀全部就绪的时间，`D[i]` 为发布它的门铃写入前的时间。

- `sq_predecessor_wait_*` 统计 `P[i] - R[i]`，衡量等待前序 SQE 就绪的时间。`sq_predecessor_wait_samples` 是有正等待的样本数。
- `sq_publisher_wait_*` 统计 `D[i] - P[i]`，包含前缀就绪后的发布等待、扫描和 fence 的一部分，以及配置的凑批等待。

两段使用同一批采样 SQE，均值可相加，百分位需要分别解读。分位数使用直方图区间上界，零延迟落在 0–15 ns 桶。拆分需要为每条 SQE 取时间戳，并在写门铃前额外遍历 batch，因此用同样的插桩配置对照两种模式，用无插桩结果报告吞吐。

### 4096 次故障轮询与附加 READ 合批对照

先用 `d9d0486` 构建二进制并运行第一轮。这个提交只改了 CQ lane 读取控制器故障状态的间隔，每 4096 次循环读取一次。第二轮切到包含合批实现的提交，重新构建后运行同一条命令，追加 `--extra-batch 8 --extra-wait-us 4`，并为 `--out` 指定新的目录。保持同一 SwarmIO 实例、GPU、LBA、线程数和 SQ 配置。

~~~bash
sudo python3 benchmarks/async-io/run_throughput.py \
  --binary "$bench" --device "$device" --bdf "$bdf" \
  --io-bytes 512,4096 --qps 256 --queue-depths 512 --threads 4096 \
  --out results/async-fault-polls-4096
~~~

用 `median_logical_iops` 对比应用吞吐，用 `median_main_reads_per_extra` 判断实际合批程度。该值为 1 时，每个主 READ 仍对应一条附加 READ。每轮日志中的 `extra_covered` 应等于 `main`，`cqe`、`sq_published` 和 `sq_reclaimed` 都应等于 `main + extra`。吞吐只校验完成与回收。已有参考区间时，可给 `page-verify` 加同样的合批参数校验 GPU 读出的 4 KiB 数据。
