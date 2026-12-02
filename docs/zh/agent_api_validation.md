# 统一 Agent API 验证记录

本文档记录统一 FastAPI 的自动化回归、正式部署检查及三类真实小规模链路验证。记录不包含服务令牌、
API Key、服务器用户目录、固定端口或模型绝对路径。小样本结果只用于确认接口、调度、进度、事件和
结果链路，不用于比较模型能力或得出正式性能结论。

## 验证基线

- 验证日期：2026-12-02
- 正式部署代码版本：`77824b6`
- 部署环境标识：`production`
- 服务形式：统一 FastAPI，由系统服务托管
- 已启用后端：`capability`、`agent`、`performance`
- 被测模型：本地 OpenAI 兼容的 Qwen2.5-0.5B-Instruct 服务

正式服务已经切换至 `77824b6`。`/health` 返回 `status=ok`、正确的 `revision`、部署环境、启动时间和
三类已启用后端；服务进程处于运行状态，并已配置随系统启动。这里记录的是正式运行代码版本，后续仅
修改文档时不改变该部署版本。

## 自动化回归

执行以下检查：

```text
python -m ruff check evalscope/agent_api tests/agent_api
python -m ruff format --check evalscope/agent_api tests/agent_api
git diff --check
python -m pytest tests/agent_api -v --tb=short
```

检查结果：Ruff 静态检查和格式检查通过，`git diff --check` 通过，Agent API 自动化测试共 **105 项通过**。
测试覆盖请求校验、统一任务生命周期、Capability/Agent/Performance 后端、状态与进度、结果、事件、
失败隔离和兼容接口。

## Capability 真实小规模任务

通过统一 `POST /v1/jobs` 接口，使用本地 OpenAI 兼容模型服务运行 `gsm8k`，样本数为 3。

```text
job_id: job_6e61b11c42ab46b98a6ce3d4241ce79c
任务终态: completed
Benchmark 状态: completed
计划/处理/成功/失败/评分样本: 3/3/3/0/3
任务进度: queued -> running_model -> completed (3/3)
accuracy:mean: 0.3333
```

任务事件依次覆盖排队、Benchmark 排队与启动、阶段切换、逐样本进度、Benchmark 完成和任务完成：

```text
job.queued -> benchmark.queued -> job.stage_changed -> benchmark.started
-> job.stage_changed -> benchmark.progress_updated -> benchmark.completed
-> job.stage_changed -> job.completed
```

结果接口返回独立 Benchmark 指标、实际样本统计、产物引用和空错误列表。准确率仅来自 3 条样本，不能
作为模型能力结论。

## Agent 真实小规模任务

通过同一统一接口运行 `general_fc/default`，样本数为 1。该任务用于验证工具调用 Benchmark 的配置
转换、执行、结果与事件链路。

```text
job_id: job_88a2e9639a4a42669b5abd234437e345
任务终态: completed
成功/失败 Benchmark: 1/0
整体进度: queued -> running_model (0/1) -> completed (1/1)
Benchmark 状态: queued -> running -> completed
结果错误: 0
本次 tool_call_f1/schema_accuracy: 0.0/0.0
```

任务事件序列：

```text
job.queued -> benchmark.queued -> job.stage_changed -> benchmark.started
-> benchmark.completed -> job.progress_updated -> job.completed
```

结果包含 `task_type`、`status`、按 Benchmark 汇总的指标、性能统计和 `errors`。任务正常完成说明真实
Agent 链路已打通；单样本得分为 0 只反映本次模型输出，不代表接口失败。当前 Agent 的整体进度可准确
显示完成的 Benchmark 数；单个 Benchmark 终态仍可能显示 `current=0`、`total=null`，应以其状态、
整体进度和结果可用性判断是否完成。

## Performance 真实小规模任务

使用同一本地 OpenAI 兼容模型服务运行 `openqa`，请求数为 3，并发数为 1，启用流式输出。

```text
job_id: job_bb9c7f941a864cca84cda74dc5e622cf
任务终态: completed
任务进度: queued -> running_model (0/3) -> completed (3/3)
成功/失败请求: 3/0
请求吞吐量: 8.1588 req/s
平均延迟: 0.1225 s
平均首 Token 延迟（TTFT）: 10.10 ms
平均每 Token 输出耗时（TPOT）: 7.49 ms
平均 Token 间延迟（ITL）: 7.49 ms
平均输出 Token: 16.0
P50/P90/P99 总延迟: 0.1202/0.1279/0.1279 s
```

任务事件序列：

```text
job.queued -> job.stage_changed -> performance.started
-> job.progress_updated -> job.completed
```

结果接口返回请求总数、成功和失败数、吞吐量、延迟、流式指标、分位数及产物引用。第一版底层 Perf
没有逐请求回调，因此运行中显示计划总数但 `current=0`；终态会根据真实结果更新为 `3/3`。以上数据
只验证压测链路和字段语义，不代表正式性能结论。

## 结论与已知限制

本轮确认三类任务均可通过同一 FastAPI 完成提交、状态轮询、结果获取和增量事件查询，且正式部署版本
与验证版本一致。后续扩大测试规模前仍需注意：

- Agent 不同 Benchmark 可能需要 BFCL 扩展包、用户模拟模型或 Docker 等额外环境；
- Agent 单 Benchmark 的样本级 `current/total` 尚不完整，但任务级 Benchmark 进度可用；
- Performance 运行中暂不提供逐请求进度，只在终态根据结果回填真实请求数；
- 运行中的 Agent 和 Performance 第一版暂不支持实际中止，取消语义仍属于已知限制；
- 正式质量或性能结论必须使用更大样本、稳定负载和重复实验，不能引用本页的冒烟测试数值。
