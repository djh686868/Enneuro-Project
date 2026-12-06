# ResNet18 多任务单机多 Worker 性能测试

在同一台 CPU 主机上使用 EnNeuro 的 `code/eneuro/distributed`，分别以参数服务器（PS）和 Ring Allreduce 训练 ResNet18。模型读取 `car_behavioral_cloning_data` 的 center、left、right 三路相机图像和 speed，预测 steering、throttle、brake 三个连续目标。

测试脚本为 `code/tests/test_distributed_resnet18.py`，本次未修改 `code/eneuro` 框架源码。

## 结果

每个作业执行 12 次 SGD 更新。1、2、4 个 Worker 时，Ring 的训练吞吐量分别为 PS 的 2.07 倍、2.35 倍和 2.73 倍；4 个 Worker 的端到端作业耗时从 37.83 秒降至 22.78 秒。三次独立作业的样本标准差均不超过均值的 6%。

| Worker 进程数 | PS 训练吞吐量（样本/秒） | Ring 训练吞吐量（样本/秒） | Ring / PS | PS 作业耗时（秒） | Ring 作业耗时（秒） |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7.1 ± 0.2 | 14.7 ± 0.1 | 2.07× | 18.68 ± 0.40 | 10.28 ± 0.06 |
| 2 | 6.8 ± 0.1 | 16.0 ± 0.1 | 2.35× | 21.79 ± 0.10 | 12.50 ± 0.06 |
| 4 | 4.5 ± 0.2 | 12.3 ± 0.1 | 2.73× | 37.83 ± 1.33 | 22.78 ± 0.50 |

吞吐量按 96 个样本除以首个 Worker 训练步开始至最后一个训练步结束的墙钟时间计算。作业计时从调用 `launch` 到返回，包含 Windows 创建进程、加载 CSV 与三路图像、初始化、训练、收集结果和退出。逐次计时和指标见 [`metrics/resnet18-multitask/results.csv`](../metrics/resnet18-multitask/results.csv)，汇总表见同目录的 `summary.md`。

PS 的吞吐量随 Worker 数增加而下降：4 个 Worker 时 PUSH 往返平均占 Worker 训练步累计时间的 79.7%，聚合与参数回传成为瓶颈。Ring 在 4 个 Worker 下的梯度规约占 38.9%，作业耗时仍明显低于 PS。

吞吐量对比、同步占比和逐步 loss 图分别位于：

- [`metrics/resnet18-multitask/throughput.png`](../metrics/resnet18-multitask/throughput.png)
- [`metrics/resnet18-multitask/communication_ratio.png`](../metrics/resnet18-multitask/communication_ratio.png)
- [`metrics/resnet18-multitask/loss_curves.png`](../metrics/resnet18-multitask/loss_curves.png)

## 更新结果

按相同 Worker 数与重复序号配成 9 对。每个作业执行 12 次 SGD 更新，每步按 Worker 实际样本数求全局 batch 的加权平均 MSE。两种后端逐步 loss 的最大绝对差和全部可训练参数的最大绝对差在 9 对中均为 0。逐对误差见 [`metrics/resnet18-multitask/equivalence.csv`](../metrics/resnet18-multitask/equivalence.csv)。

`test_distributed_resnet18.py` 中的双 Worker 等价性测试另外用 8 个样本、全局 batch 4 对比单进程按相同 rank 分片聚合的结果，逐步 loss 与最终可训练参数均一致。

BatchNorm 的运行统计量未在两个后端之间同步，因此等价性比较只覆盖可训练参数；推理前应重新统计或在单进程环境中评估。

## 测量条件

- 2026-12-06，Windows 11（10.0.26300），Intel Core i7-14650HX，24 个逻辑处理器。Python 3.11.9、NumPy 2.4.6，每个进程的 BLAS 线程数为 1。Worker 在单机 CPU 上通过回环 TCP 通信。
- 从 `driving_log.csv` 按行等间距抽取 96 条记录，每条记录读取 center、left、right 三张图像，缩放到 64×64；speed 除以 30 后广播为一个常数通道。输入张量形状为 `(10, 64, 64)`，输出为 `(3,)`。
- 固定 seed 42、全局 batch 8、学习率 1e-4、SGD，运行 1 个 epoch。1、2、4 Worker 各自每步处理 8、4、2 条记录。相同 Worker 数的三次配对依次按 PS→Ring、Ring→PS、PS→Ring 顺序执行。
- PS 的 PUSH 计时包含服务器等待、聚合及参数更新；Ring 计时包含梯度打包、邻居间交换、等待和平均，本地优化器更新单独计入训练步。端到端和训练吞吐量均涵盖两种实现完整的参数更新开销。
- 这些数据描述该模型和本机 CPU 进程的扩展性。跨主机链路、GPU 集合通信和更大模型需要分别测量。

## 数据目录

默认读取仓库内：

`code/tests/testdata/car_behavioral_cloning_data/data`

也可以在命令行传入包含 `driving_log.csv` 和 `IMG/` 的数据目录：

- 仓库内：`D:\gzs\gitHub\Enneuro-Project\code\tests\testdata\car_behavioral_cloning_data\data`
- 外部：`D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data` 下的 `data` 目录

## 复现

在已安装项目依赖的环境中，从仓库的 `code` 目录运行。输出目录包含逐次 CSV、逐步 loss、配对误差、汇总表和图表。

```powershell
Set-Location code
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python tests/test_distributed_resnet18.py --benchmark --backends ps ring --workers 1 2 4 --repeats 3 --samples 96 --batch-size 8 --epochs 1 --image-size 64 --data-dir "D:\gzs\gitHub\Enneuro-Project\code\tests\testdata\car_behavioral_cloning_data\data" --output "D:\gzs\gitHub\Enneuro-Project\metrics\resnet18-multitask"
```

等价性测试：

```powershell
Set-Location code
python -m unittest tests.test_distributed_resnet18 -v
```
