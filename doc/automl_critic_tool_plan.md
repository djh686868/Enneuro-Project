# EnNeuro Agent 架构复核与 Critic、Tool 实现计划

复核日期为 2026-12-02。基线是 `agent` 工作区的 `a2b97c2` 及当时未提交的 Agent 改动。当前已有可运行的串行搜索、可选 Critic、复跑校验及专业 Agent 反馈接入。建议先让判定能追溯到实测证据，再拆出串行的训练子进程和四个工具动作，最后接通具备等价性验证的训练恢复。

## 当前架构

| 环节 | 已接入的行为 | 与 Critic 和 Tool 有关的边界 |
| --- | --- | --- |
| 入口与触发 | 三个 CUDA demo 通过 `_cli.run_from_sources` 接收直接启动、状态快照或 JSONL inbox 事件，再进入 `run_timed_search`。`EventListener` 按 `event_id` 在当前监听进程内去重。CPU MNIST 和支持 CPU/CUDA 的车辆定次 demo 走 `run_evaluation`。 | 外部 `ExperimentEvent` 负责触发搜索。候选训练证据在另一条链路产生。`--critic` 已接到 CUDA 限时路径。 [入口](../code/eneuro/agent/_cli.py) · [触发事件](../code/eneuro/agent/events.py) · [定次评估](../code/eneuro/agent/evaluation.py) |
| Planner 与调度 | `_SequentialSearch` 以 `observe → decide → execute → feedback` 串行运行随机、局部、进化和贝叶斯策略。`ExpertAdvisor` 读取 GPU 监控、算子优化、PS 训练、迁移学习与 Benchmark 报告，其中 Benchmark 参考配置和 GPU 降批大小建议可改变候选。`MedianPruner` 在 epoch 回调按同轮历史验证值决定剪枝，限时外层管理墙钟预算。 | 通用候选校验、验证后 `Action` 分发、配置变更后的重新排队尚待接线。专业报告提供候选建议与分析，当前试验的实测采集由执行路径完成。 [搜索](../code/eneuro/agent/search.py) · [专家建议](../code/eneuro/agent/expert_advisor.py) · [剪枝](../code/eneuro/agent/pruner.py) |
| 训练与评测 | CUDA MNIST、Car Behavioral Cloning 及继承车辆执行器的 DonkeyCar 支持 `execute`。启用 Critic、剪枝或进度记录时走 `execute_with_progress`。训练、内层验证和检查点写入由同进程执行器完成。胜者单独重训，再在外层留出集评分。 | CUDA 入口尚未把 trial 放进独立训练子进程，因而没有子进程退出码。`evaluate_final` 的外层分数应继续留在报告，避免给 Planner 或 Pruner 提供测试集反馈。 [MNIST 执行器](../code/eneuro/agent/mnist_cuda_executor.py) · [车辆执行器](../code/eneuro/agent/car_executor.py) · [DonkeyCar 执行器](../code/eneuro/agent/donkeycar_executor.py) |
| 采集与判定 | 启用 `--critic` 时，`TrialVerification` 记录训练日志、验证曲线、检查点和可取得的显存占用。`TrialCritic` 检查日志和曲线的 epoch 对齐、评测协议、非有限值、loss 连续抬升、显存阈值和最终目标。初检通过且预算允许时，同配置复跑一次，计入搜索墙钟。 | `observed` 从期望协议复制，再覆盖执行器提供的同名字段。缺失的字段可能看起来已核对。MNIST 当前报告划分样本数，仍需划分标识来验证同一批样本。检查点目前只检查可读且非空。 [判定](../code/eneuro/agent/critic.py) · [证据与复跑](../code/eneuro/agent/verification.py) |
| 状态与报告 | 输出包括 `events.jsonl`、`critic_history.jsonl`、每次尝试的证据及 `report.json`。`critic.active` 持有最后通过验证的候选引用，`best_config` 按已完成且目标有限的候选排名。 | 失败时的 `rollback` 事件记录保留的 `active`，下一候选仍独立初始化。实际加载模型、优化器和训练进度需要恢复入口。验证包装目前会把多类执行异常压成候选失败，超时也可进入 Critic 的失败分支。 [限时流程](../code/eneuro/agent/timed_search.py) · [报告与状态](../code/eneuro/agent/verification.py) · [序列化](../code/eneuro/utils/serializer.py) |

[早期 AutoML 调度计划](automl_agent_next_plan.md) 仍可作为阶段晋级和 Hyperband 的参考，其中的实现基线早于当前 Pruner 和 Critic 工作区。课件依据为《AutoPilot（2）·反思与工具》第 72、81、90、94、99、110 页。

## Critic、Verifier 与流程分工

```mermaid
flowchart LR
    P[搜索策略和专业建议] --> V[Verifier 校验配置]
    V --> S[串行派发]
    S --> T[训练与采集工具]
    T --> E[Shared Store 中的试验证据]
    E --> C[Critic 判定]
    C --> R[Verifier 复核证据与动作]
    R --> F[Flow 分支]
    F --> S
    F --> O[报告与人工确认]
```

- **Shared Store。** 首版沿用单次运行目录、`TrialResult` 和现有事件日志。由派发端分配稳定的 `run_id`、`trial_id` 和 `attempt_id`，取代验证包装的独立计数，分别保存期望请求和独立实测证据。每项判定引用证据事件或文件记录。未采集字段进入 `unknowns`，已确认的缺失、错配或坏文件记为校验失败。证据文件写完后再发布终态，保留中途失败产生的可用日志。
- **Critic。** 保留 `TrialCritic` 的只读规则和现有复跑语义，补充结构化原因码、证据引用及结论范围。能识别的事实包括非有限值、明确 OOM、终止和协议错配。退出码单独只能说明进程状态，显存读数说明采样时的资源状态。涉及模型、配置或环境的归因，以已采到的原因证据为准。MedianPruner 的淘汰作为正常 `early_stop`，仍保留进度和原因。
- **Verifier。** 派发前在 `prep` 校验候选配置的字段、类型、有限值和合法范围。将 `ExpertAdvisor._in_space` 的检查提炼到共用校验入口，继续以 `SearchSpace` 为准，并核对 worker、数据入口和剩余预算。专家建议无效时可回退到已校验的搜索候选。运行后的复核检查证据是否属于本次尝试、是否支持判定及拟议动作所需的前置条件。必需证据缺失时阻止候选进入排名，由 Reporter 记录原因。可选指标缺失则保留 `unknowns`。
- **Flow 与调度。** 先在 `timed_search.py` 的现有串行循环接入结构化分支。通过则提交搜索反馈，剪枝则记录并继续，明确的单候选故障在资源释放后可继续派发。预算耗尽、本轮数据或后端初始化失败走运行终止。改配置后的候选以新 ID 排队，记录来源、原因和预算，并重新经过 Verifier。课件第 90 页给出四类不可逆动作需人工确定，清单留待课程补充，首版将此类请求报告给人工处理。

首版判定结构建议保留现有 `status` 和 `reason`，补充 `reason_code`、`evidence_refs` 和 `unknowns`。动作单独记录 `kind`、判定引用和目标候选，例如 `continue`、`stop_trial`、`stop_run` 或 `report`。有恢复能力后再增加 `restore_checkpoint`，避免同一个 `rollback` 字段同时表示引用保留和实际状态恢复。

## Tool 的四个入口

| 动作 | 建议实现与复用 | 输入、输出和验收重点 |
| --- | --- | --- |
| 启动训练 | 为现有执行器增加内部 worker 入口，每次尝试由父进程串行启动一个独立子进程。复用现有执行器、数据加载和训练代码。 | 传结构化请求与独立输出目录，回传 epoch 进度、终态、stderr 引用和真实退出码。父进程管理截止时间和资源清理，epoch 边界保留 MedianPruner 停止反馈。重放采用同一配置及相同评测上下文，单独记账。 |
| 采集指标 | 训练侧沿用 epoch 回调，逐步补入梯度范数、NaN 或已识别的 OOM 信号。资源侧复用 `profiling` 的采样能力，在 worker 内读取进程指标，或为采集器显式传入 worker PID。 | 保存时间戳、步骤、采样来源、设备标识和读数范围。设备级显存区分于本进程占用，设备/采集器缺失进入 `unknowns`。支持显存、利用率和温度，梯度范数按启用的采集频率记录。 [采集器](../code/eneuro/profiling/collectors.py) |
| 运行评测 | 从现有验证逻辑提取可独立启动的受控评测入口。保留训练回调中的内层验证供现有剪枝使用，独立评测检查候选工件。 | 明确评测集版本或数据清单指纹、划分标识、指标方向、评测入口版本与实际种子。记录内层验证和外层留出评分的阶段，只有合格的内层结果进入搜索反馈。 |
| 读取检查点 | 复用现有二进制序列化。worker 写入检查点后发布 JSON 清单，记录格式版本、epoch 或 step、文件大小、摘要和训练上下文。只读工具核对清单与工件。 | 核对工件来源、摘要、训练步、模型配置和数据划分。现有 `.bin` 使用 pickle，仅对当前工作流自产并通过校验的工件启用受控加载，在加载后核对内部 epoch 或 step。同配置同数据的续训恢复优化器、随机状态和数据顺序。改配置后排队的新候选独立初始化。 [二进制序列化](../code/eneuro/utils/serializer.py) |

`prep` 读请求并校验，`exec` 执行已注册的动作并返回结果，`post` 落盘并发布事件。设备探测和后端错误识别放在工具层。首个闭环采用本地工具接口，第 110 页的 MCP 可在出现多个调用端共享工具的需求时评估。

## 实现顺序与验收

| 阶段 | 改动位置与交付物 | 通过条件 |
| --- | --- | --- |
| 1. 补齐现有判定链 | `protocol.py`、`critic.py`、`verification.py`、`timed_search.py`。把期望与实测证据分开，补充原因码、`unknowns`、候选校验及结构化分支。保持现有复跑和旧入口行为。 | 注入种子或划分错配、必需字段缺失、NaN、明确 OOM、正常剪枝与复跑超时。检查有据可查，并验证超时占预算、剪枝和失败结果不进入排名。 |
| 2. 接通 MNIST 串行工具 | `mnist_cuda_executor.py` 和 worker 入口。四个动作首轮贯通，`timed_search` 负责进度、截止、派发和报告。 | 用小样本验证自然退出、非零退出、挂起后按截止终止、评测协议和故障日志。开关剪枝各运行一次，检查同时只有一个训练 worker、外层测试独立，候选、复跑和外层重训的实耗可在报告中分别核对与汇总。 |
| 3. 迁移车辆并接恢复 | 将共用工具接到 `car_executor.py` 与 DonkeyCar。接入真实恢复前，继续报告 `active` 引用。恢复通过后再允许 Flow 路由到已校验的检查点。 | 两套车辆数据分别跑小样本冒烟。比较固定种子下连续训练与中途保存后恢复的 epoch、模型状态、优化器状态和验证目标。坏检查点或上下文不匹配停止恢复并报告。 |

首批交付以阶段 1 和 2 为范围。阶段 3 的恢复等价性也可为后续 Successive Halving 或 Hyperband 提供基础。开展多阶段调度前，需要先证明恢复和预算记账正确。

## 运行现有验证

本次 Agent 回归通过 81 项。CUDA 课程脚本在 EnNeuro 环境使用 CuPy 13.3.0，并将缓存放入工作区后，MNIST、Car Behavioral Cloning 和 DonkeyCar 三项小样本验证通过。每项均有一次初跑和一次复跑，并完成外层留出评分。

以下命令可从任意目录执行。CUDA 命令在带 CuPy 的 EnNeuro Python 环境中运行。课程脚本会用一轮训练检查事件去重、候选与复跑通过、检查点存在和外层评分。新增的子进程边界、检查点内部校验和真实恢复由各阶段用例验收。

```powershell
& 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\run_agent_tests.ps1'

$agentCondaEnv = 'C:\Users\Administrator\.conda\envs\EnNeuro'
$env:PATH = "$agentCondaEnv;$agentCondaEnv\Library\bin;$agentCondaEnv\Scripts;" + $env:PATH
$env:CUPY_CACHE_DIR = 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\.pytest_cache\cupy'

& 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\.worktrees\automl-basic-agent\tests\run_agent_course_cuda.ps1' `
    -Dataset all `
    -MnistData 'D:\Undergraduate\WZH\EnNeuro\tmp\Enneuro-Project\code\tests\testdata\MNIST_data\mnist.pkl' `
    -CarData 'D:\Undergraduate\WZH\EnNeuro\car_behavioral_cloning_data' `
    -DonkeyData 'D:\Undergraduate\WZH\EnNeuro\Enneuro-Project\tests\test_donkey\data'
```
