# 训练性能采集

在已有 EnNeuro 环境中，可一次安装系统采集、NVTX 和 MCP 的可选依赖。MCP 入口使用 Python 3.10 或更新版本。

```powershell
python -m pip install -r requirements-profiling.txt
$env:PYTHONPATH = (Resolve-Path code).Path
```

新增的完整接口参考见[Profiling README](../code/eneuro/profiling/README.md)，按场景组织的训练脚本和 AutoML 代码见[使用示例](profiling_examples.md)。

## Trainer 与自定义训练

```python
from eneuro.profiling import ProfileConfig, ProfileSession

config = ProfileConfig(
    output_dir="artifacts/profiles",
    sample_interval=0.5,
    batch_every=10,
    nvtx=True,
    cuda_timing=True,
)
trainer.fit(train_loader, val_loader, device="cuda", profiling=config)
print(trainer.profile_path)
print(trainer.profile_report["metrics"])
```

`profiling` 接受 `True`、`False`、`ProfileConfig` 或配置字典。省略时继承当前进程中外层的 `ProfileSession`，普通调用默认关闭。显式传入 `False` 可关闭本次调用的统计会话。去掉 `output_dir` 时，可从 Python 读取内存报告。

Trainer 自动统计训练、验证、样本数和样本吞吐。阶段计时每隔 `batch_every` 个批次记录一次，从各轮的首批开始，覆盖 DataLoader 等待、输入转移、前向、损失、反向和优化器更新。`batch_every=0` 可关闭报告中的批次统计。开启 NVTX 后，时间线仍会按批次标记这些阶段。`system_metrics=False` 可单独关闭后台系统采样，`gpu=False` 可关闭 GPU 资源采样。

自定义训练循环可用相同配置标记业务阶段并复用已有计数器。

```python
with ProfileSession(config, name="custom-train", metadata={"model": "MyModel"}) as profile:
    with profile.span("forward", cuda=True):
        prediction = model(batch)
    profile.count("examples", len(batch))
    profile.mark("epoch_end", epoch=1)
    # 已使用 EnNeuro DeviceAllocator 时，可记录其分配器统计。
    profile.observe("device_allocator", allocator.stats())
```

`observe()` 保留每个名称的最近一次指标。例如 `DeviceAllocator.stats()` 可提供分配器维护的 `peak_live_bytes`、池命中率和传输字节。`system_snapshot()` 适用于独立读取当前资源，Web 系统状态接口使用同一采集器。

## 源码接口

以下模块均位于 `code/eneuro/profiling/`。

| 模块 | Python 接口 | 功能 |
| --- | --- | --- |
| `collectors.py` | `SystemCollector`、`system_snapshot()`、`process_snapshot()`、`cuda_device_memory()` | 主机及进程 CPU、内存和 I/O，多张物理 GPU 的 NVML 或 `nvidia-smi` 数据，以及当前 CuPy 逻辑设备的整卡显存 |
| `cuda.py` | `cuda_device_name()`、`cuda_allocator_memory()` | CUDA 可见设备名称，以及 PyTorch、Paddle、TensorFlow 各自分配器的已分配、保留和峰值字节数 |
| `session.py`、`timing.py` | `ProfileConfig`、`ProfileSession`、`current_profile()`、`CudaEventTimer` | 后台采样、训练和自定义阶段计时、CUDA 事件、样本吞吐、标记、观测值和 JSON/JSONL 报告 |
| `nsight.py` | `NVTX`、`cuda_profiler_capture()`、`discover_nsight()`、`nsight_command()` | NVTX 标记、定段抓取、Nsight CLI 发现与 `nsys profile`、`nsys stats`、`ncu` 命令参数 |
| `distributed.py` | `summarize_timings()`、`benchmark_metrics()`、`worker_loss_trace()` | 复用 PS/Ring 日志，计算各角色耗时、通信、屏障等待、吞吐和按样本加权的 loss |
| `perf.py` | `perf_stat()` | Linux PMU 硬件计数器，由卷积缓存基准复用 |
| `mcp_server.py` | `create_server()` | 启动 stdio 服务，暴露下文列出的七个工具 |

`process_snapshot()` 适用于只需当前进程 CPU 和内存的脚本，无需等待系统 CPU 基线。Windows / Linux 在可用时提供 `rss_lifetime_peak_bytes`，其时间范围从进程启动起算。运行区间内的采样峰值可读取 `peaks.process.rss_bytes`。旧 `TimeMeter` 的计时用途可迁移到 `ProfileSession.span()`。

`cuda_allocator_memory()` 的用量来自所选框架的分配器。`cuda_device_memory()` 从当前 CUDA 逻辑设备读取整卡用量。跨框架 DonkeyCar 对照脚本复用这些入口，并按原有批次频率采样。

## AutoML 与分布式

```python
from eneuro.agent import create_search

result = create_search("random", executor, n_trials=10, profiling=config).run()
print(result.to_dict()["profiling"])
```

`create_search`、`run_evaluation` 和 `run_timed_search` 共用 `profiling` 参数。报告关联候选配置、试验时间窗和最终重训。`run_evaluation` 和 `run_timed_search` 在未指定 `output_dir` 时，把采集文件写入原输出目录的 `profiling/` 子目录。仓库的 MNIST 和车模 AutoML 脚本支持 `--profile`、`--profile-interval`、`--profile-nvtx` 和 `--profile-cuda-timing`。

`launch_distributed(..., profiling=config)` 汇总 PS 或 Ring 的既有指标日志，包括各 rank 的阶段耗时、通信字节、样本数和 PS 屏障等待。采集进程的 CPU 和 RSS 对应 launcher，整机及整卡指标覆盖所在机器。详见[分布式训练性能采集](../code/eneuro/distributed/README.md)。

## 报告口径

| 字段 | 含义 |
| --- | --- |
| `<run_id>.json` | 原子更新的状态、配置、采样峰值、均值、阶段统计、标记和可用性信息 |
| `<run_id>.samples.jsonl` | 可流式读取的主机、进程和各 GPU 快照。每行含 Unix 纳秒时间戳及运行内的 `offset_ns` |
| `peaks.gpus` | 按 GPU UUID（可用时）聚合的采样最大值。显存字段分别记录整卡和当前进程，`index` 为物理 GPU 编号 |
| `peaks.cupy_default_pool` | 按 CUDA 逻辑设备编号聚合已采样批次的 CuPy 默认池已用和保留显存 |
| `timings.*.wall_ms` / `thread_cpu_ms` / `cuda_ms` | 墙钟、当前线程 CPU、当前 CUDA 流事件计时，含次数、均值、总和和极值 |

系统采样优先使用 psutil 和 NVML。GPU 采集可回退到 `nvidia-smi`。驱动未提供的指标（例如部分 Windows WDDM 环境的进程显存）为 `null`，峰值中没有对应条目。采样间隔内的瞬时峰值可能漏采。极短的运行可能只留下一个快照，该快照中的 CPU 使用率可能缺少时间基线。GPU 利用率是驱动给出的设备活动比例，SM occupancy 和内核硬件计数器可通过 Nsight Compute 采集。

CUDA Event 计时默认关闭，启用后在同一当前流记录事件，延迟到退出时汇总未完成的事件。报告中的墙钟与 CUDA 流时间可用于定位不同阶段，嵌套范围会重叠。DataLoader 预取模式下，`data_wait` 衡量训练线程取数据的等待时间。

在受限的 Windows 运行环境中，可把 `CUPY_CACHE_DIR` 指向当前会话可写的目录。CuPy 或 NVRTC 发生 CUDA 工具链版本错误时，按仓库 `AGENTS.md` 临时切换到 CUDA 12.6。

## MCP 客户端

启动 stdio 服务时，把 `--profile-dir` 指向训练使用的 `output_dir`。以下配置可改成客户端的 MCP 配置格式并填入绝对路径。

```json
{
  "mcpServers": {
    "eneuro-profiling": {
      "command": "C:/path/to/python.exe",
      "args": ["-m", "eneuro.profiling.mcp_server", "--profile-dir", "C:/repo/artifacts/profiles"],
      "env": {"PYTHONPATH": "C:/repo/code"}
    }
  }
}
```

- `get_system_snapshot` 读取本机资源。进程字段对应 MCP 服务进程。
- `list_profiles`、`get_profile`、`get_profile_samples` 读取训练运行和时间序列。
- `analyze_profile` 按平均墙钟和 CUDA 流耗时对 Trainer 阶段排序，并返回资源和吞吐数据。
- `get_nsight_tools` 发现本机 Nsight CLI，`plan_nsight` 生成 argv。训练代码负责设置采集配置。

SDK、工具声明和传输文档见 [MCP Python SDK](https://py.sdk.modelcontextprotocol.io/v1/)。

## Nsight Systems 与 Compute

### 验证训练与推理时间线

在仓库根目录和可运行 EnNeuro CUDA 的 Python 环境中执行。脚本自动定位 `nsys`，通过 EnNeuro 的 DataLoader、Trainer、Evaluator 和模型前向运行小型卷积网络，检查 SQLite 报告中的阶段标记、实际 GPU kernel 与双向拷贝。默认输出到 `tmp/nsight-nvtx/`。用 `--backend rawmodule` 可进一步核对自研 ReLU 的 NVTX 标记和 GPU kernel。

```powershell
python code/profile_nvtx.py
python code/profile_nvtx.py --backend rawmodule --workers 2
```

独立安装的 `nvtx` 将标记放在 `eneuro` domain。CuPy 提供 NVTX 时也可直接使用，标记出现在默认 domain。框架默认关闭 NVTX。在启动 Python 前设置 `ENEURO_NVTX=1` 可为整个进程打开标记，无需开启后台指标采样、CUDA Event 计时或 JSON 报告。`ProfileConfig(nvtx=True)` 可在现有统计会话中打开标记，`batch_every` 仍控制统计报告的批次采样频率。

### 采集真实车辆工作负载

两个示例都限制为一次候选试验和两轮最终重训。可查看第二轮重训以减少 CUDA 模块首次加载的影响。Car Behavioral Cloning 的 `--data-dir` 指向包含 `driving_log.csv` 和 `IMG` 的目录。DonkeyCar 的 `--data-dir` 指向包含 `id_angle.jpg` 的目录。

```powershell
$env:PYTHONPATH = (Resolve-Path code).Path
$env:ENEURO_NVTX = "1"
$nsys = python -c "from eneuro.profiling.nsight import discover_nsight; print(discover_nsight()['nsys'] or 'nsys')"
New-Item -ItemType Directory -Path tmp/nsight-nvtx -Force | Out-Null
$traceStamp = Get-Date -Format 'yyyyMMdd_HHmmss_fff'

& $nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output="tmp/nsight-nvtx/car_$traceStamp" python demos/automl_car_cuda.py --data-dir 'D:/Undergraduate/WZH/EnNeuro/car_behavioral_cloning_data/data_merged' --cameras center --max-samples 128 --trials 1 --epochs 1 --refit-epochs 2 --output "tmp/nsight-nvtx/car_run_$traceStamp"

& $nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --output="tmp/nsight-nvtx/donkey_$traceStamp" python demos/automl_donkeycar_cuda.py --data-dir 'D:/Undergraduate/WZH/EnNeuro/Enneuro-Project/tests/test_donkey/data' --max-samples 128 --trials 1 --epochs 1 --refit-epochs 2 --output "tmp/nsight-nvtx/donkey_run_$traceStamp"
```

### 判断 GPU 是否仍有优化空间

打开 `.nsys-rep`，选取预热和卷积算法选择之后的连续批次，展开 CPU 线程中的 NVTX、CUDA API 和 GPU stream 行。对比时保持模型、样本数与验证口径一致，记录吞吐、每批耗时和 GPU 活动。

| 时间线表现 | 可以沿哪些标记追踪 |
| --- | --- |
| 相邻批次间反复出现 GPU 空档 | 查看 `data_wait` 和 DataLoader 线程的 `data/read_batch`、`data/collate`，检查读入和组批是否赶上训练。 |
| 拷贝和同步占据大量关键路径 | 对照 `transfer`、`cuda/copy/H2D`、`cuda/copy/D2H`、CUDA API 中的同步调用与 GPU 拷贝行，检查计算与传输是否重叠，以及 Host 读取结果是否导致等待。 |
| GPU 上密集出现短 kernel，间隙跟随 CPU 提交 | 查看 `forward`、`backward`、`optimizer`、算子范围与 CUDA API，量化每批 kernel 数和发射间隔。对比不同批大小或算子实现时确认吞吐是否提高。 |
| kernel 持续占据时间线但吞吐提升有限 | 在 Nsight Systems 的 GPU Metrics 查看 SM Active、SM Occupancy 和 DRAM 吞吐等可用指标，用 Nsight Compute 检查代表性 kernel 的 occupancy、带宽或计算瓶颈。 |

NVTX 表示主机线程作用域，GPU 实际时长取自 CUDA stream。验证脚本输出最后一个 `train` 主机范围内的 kernel 活动时间比例，先截取窗口内的 GPU kernel 区间，再合并跨流重叠。该比例描述时间线覆盖，SM 活跃程度、warp 占用及拷贝引擎活动分别使用对应指标。使用默认的两轮执行可跳过首轮启动开销；实测仍应检查所选窗口内是否有 JIT、内存池扩容或数据缓存预热。

GPU 硬件计数器的可用设备可用 `& $nsys profile --gpu-metrics-devices=help` 查询。支持且具备权限时，采集命令可加 `--gpu-metrics-devices=0`。所需权限与指标含义见 [Nsight Systems 指南](https://docs.nvidia.com/nsight-systems/UserGuide/#gpu-metrics)。

### NVTX 代码位置

| 范围 | 源码 |
| --- | --- |
| 标记开关、后端和采集会话 | [标记实现](../code/eneuro/_nvtx.py)、[会话](../code/eneuro/profiling/session.py)、[Nsight 接口](../code/eneuro/profiling/nsight.py) |
| 数据读取、预取、训练和评估 | [DataLoader](../code/eneuro/data/dataloader.py)、[Trainer 和 Evaluator](../code/eneuro/train/trainer.py) |
| 模型层、自动微分和优化器 | [Layer](../code/eneuro/nn/module.py)、[Tensor 和 Function](../code/eneuro/base/core.py)、[优化器](../code/eneuro/nn/optim.py) |
| CUDA 算子、内核提交、内存与同步 | [算子](../code/eneuro/base/functions.py)、[CUDA 派发](../code/eneuro/base/cuda/dispatch.py)、[原生算子接口](../code/eneuro/utils/cuda_ops.py)、[显存分配器](../code/eneuro/utils/dev_memory.py) |
| AutoML 试验和重训 | [试验阶段](../code/eneuro/agent/_profiling.py)、[搜索](../code/eneuro/agent/search.py)、[CPU 执行器](../code/eneuro/agent/executors.py)、[CUDA MNIST](../code/eneuro/agent/mnist_cuda_executor.py)、[Car Behavioral Cloning](../code/eneuro/agent/car_executor.py)、[DonkeyCar](../code/eneuro/agent/donkeycar_executor.py) |
| 分布式进程和通信 | [启动器](../code/eneuro/distributed/launcher.py)、[Worker](../code/eneuro/distributed/worker.py)、[Ring](../code/eneuro/distributed/ring.py)、[PS 服务端](../code/eneuro/distributed/server.py)、[PS 客户端](../code/eneuro/distributed/client.py) |
| 计算图、服务和可解释性入口 | [图优化](../code/eneuro/ao/graphoptimizer.py)、[图执行](../code/eneuro/ao/executor.py)、[推理服务](../code/serving/predictor.py)、[Web 训练任务](../code/web_server/services/task_manager.py)、[GradCAM](../code/eneuro/explainability/gradcam.py)、[Guided Backprop](../code/eneuro/explainability/guided_backprop.py) |
| 回归验证 | [Nsight 验证脚本](../code/profile_nvtx.py)、[NVTX 回归测试](../code/tests/test_training_nsight.py) |

### Python CLI 接口

Python 脚本可用相同的命令生成接口启动采集和导出统计。

```python
import subprocess
import sys
from eneuro.profiling.nsight import nsight_command

argv = nsight_command("nsys", [sys.executable, "train_script.py"], output="train_trace")
subprocess.run(argv, check=True)
subprocess.run(nsight_command("nsys_stats", report="train_trace.nsys-rep"), check=True)
```

`nsys` 默认跟踪 CUDA 和 NVTX。只抓取指定区段时，在训练代码中用 `cuda_profiler_capture()` 包住区段，并给 `nsight_command("nsys", ...)` 传入 `capture_cuda=True`。分析指定内核时使用 `ncu`，可配 `nvtx_include="eneuro@forward/"`（独立 NVTX）或 `"forward/"`（CuPy NVTX），并用 `launch_skip`、`launch_count` 控制抓取范围。具体权限与参数见 [Nsight Systems 指南](https://docs.nvidia.com/nsight-systems/UserGuide/) 和 [Nsight Compute CLI 指南](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。
