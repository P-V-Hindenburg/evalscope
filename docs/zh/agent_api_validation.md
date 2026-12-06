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

检查结果：Ruff 静态检查和格式检查通过，`git diff --check` 通过，Agent API 自动化测试共 **116 项通过**。
测试覆盖请求校验、统一任务生命周期、Capability/Agent/Performance 后端、状态与进度、结果、事件、
失败隔离和兼容接口。

## 任务持久化第一阶段验证

第一阶段使用 SQLite 持久化任务快照，不改变 Capability、Agent 和 Performance 的执行实现。专项验证覆盖：

- 创建任务后原 `job_id`、规范化请求、整体与分 Benchmark 状态、结果和取消意图均已落盘；
- 重建任务管理器和 FastAPI 应用后，原 `job_id` 仍能通过状态、结果与事件接口查询；
- JSONL 事件序号沿用已有记录，不因应用重建而重置；
- 数据库使用 WAL、文件权限为 `0600`，只保存凭据引用，不保存解析后的模型密钥；
- 未配置 `EVALSCOPE_JOB_DB_PATH` 时继续采用原内存行为；
- 第一阶段不会自动续跑重启时未完成的任务。

第二阶段在同一持久化事务中保存 `(调用方, Idempotency-Key, 请求哈希, job_id)`，专项验证覆盖相同请求
重放、不同请求冲突、16 个并发重试只启动一次、服务重建后按键查询，以及非法键校验。新增持久化与
幂等专项测试 9 项，并与全部 Agent API 回归测试、Ruff 和差异检查一起执行。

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

## 2026-12-03 正式服务集成验收

本轮直接通过正式 systemd 服务和统一 `POST /v1/jobs` 入口验证，服务运行版本仍为 `77824b6`。

公共接口检查结果：

- `/health`、`/docs`、`/openapi.json` 均可访问；
- 无令牌和错误令牌访问受保护接口均返回 401，正确令牌返回 200；
- 非白名单模型地址返回 `ENDPOINT_NOT_ALLOWED`；
- 未知凭据返回 `CREDENTIAL_REFERENCE_UNKNOWN`；
- 未知 Benchmark 由预检返回结构化 `PREFLIGHT_VALIDATION_FAILED`；
- 事件以 5 条分页读取，共 8 页，序号唯一且递增；从最终游标重复读取返回空列表且游标不前进。

Capability 中等规模组合任务：

```text
job_id: job_76e6ea90e83842f7897c23dae67afd7e
Benchmark: gsm8k + hellaswag + ifeval
每项样本数: 10
任务终态: completed
计划/处理/成功/失败/评分样本: 30/30/30/0/30
Benchmark 状态: 三项均 completed
错误列表: 空
事件数: 40，最后事件为 job.completed
```

执行过程中三个 Benchmark 按请求顺序分别保持 `queued -> running -> completed`，整体进度稳定从
`0/30` 增长至 `30/30`。另用统一默认值 5 和 HellaSwag 单项覆盖值 8 验证配置优先级，最终 GSM8K
处理 5 条、HellaSwag 处理 8 条，总计 `13/13`，说明默认数量和单项覆盖互不干扰。

统一入口冒烟任务：

```text
Agent: general_fc/default 1 条，completed，整体进度 1/1，errors 为空
Performance: openqa 3 请求，并发 1，completed，成功/失败请求 3/0，整体进度 3/3
```

两项任务同时提交后均能正常执行和收尾，说明共享任务管理器的两个工作槽可以服务不同任务类型。

本轮首先由预检发现统一环境缺少 IFEval 的 `langdetect`，安装 `langdetect==1.0.9` 后依赖检查通过。
随后发现 NLTK 数据目录具有组写权限，NLTK 3.10.4 出于安全原因拒绝加载已有 `punkt_tab`，造成首次
IFEval 10 条中 1 条未评分。移除该目录的组和其他用户写权限后复跑，IFEval 恢复为处理、成功和评分
均为 `10/10`。环境变更已记录在仓库外的集成环境变更记录中。

原生产物问题已完成定位：当 `model_id` 是绝对模型路径时，EvalScope 会把它直接用于拼接产物目录，
导致路径跳出任务 `work_dir`，因此 API 返回的任务内产物引用与实际位置不一致。适配层现在保留原始
`model_id` 用于模型请求和统一结果，同时只为原生缓存目录生成安全的相对标识。绝对路径模型的真实
GSM8K 1 条回归已确认 prediction、review、JSON report 和 HTML 均落在对应任务目录中。

## Qwen3-VL 与 POPE 真实验证

启动本地 `Qwen3-VL-8B-Instruct` OpenAI 兼容服务后，先发送一条包含 base64 图片的直接请求，服务
返回 HTTP 200 并正确识别纯红测试图。随后通过正式 FastAPI 运行 POPE `popular` 子集 5 条：

```text
job_id: job_860e6fd312714446872f56cd9fc6d64e
任务终态: completed
Benchmark 状态: completed
计划/处理/成功/失败/评分样本: 5/5/5/0/5
accuracy/precision/recall/f1: 0.8/1.0/0.6667/0.8
事件数: 13，最后事件为 job.completed
```

模型服务收到 5 次正式图片推理请求，均返回 HTTP 200。任务目录中已确认存在配置、日志、进度、
prediction JSONL、review JSONL、JSON report 和 HTML report，说明 VLM 图片输入、状态、结果、事件与
原生产物链路均正常。5 条样本仅用于接口验收，不能作为模型能力结论。

## 结论与已知限制

本轮确认三类任务均可通过同一 FastAPI 完成提交、状态轮询、结果获取和增量事件查询，且正式部署版本
与验证版本一致。后续扩大测试规模前仍需注意：

- Agent 不同 Benchmark 可能需要 BFCL 扩展包、用户模拟模型或 Docker 等额外环境；
- Agent 单 Benchmark 的样本级 `current/total` 尚不完整，但任务级 Benchmark 进度可用；
- Performance 运行中暂不提供逐请求进度，只在终态根据结果回填真实请求数；
- 运行中的 Agent 和 Performance 第一版暂不支持实际中止，取消语义仍属于已知限制；
- 正式质量或性能结论必须使用更大样本、稳定负载和重复实验，不能引用本页的冒烟测试数值。


## 持久化、幂等与恢复回归

自动化回归覆盖 SQLite schema 升级、私有文件权限、任务和取消意图恢复、幂等并发重试、租约互斥、
执行 attempt、逐 Benchmark 结果快照、Capability 未完成项筛选与结果合并，以及 Performance 独立
执行窗口。完整 `tests/agent_api` 回归通过后才允许提交；正式服务切换和生产重启演练不属于本次代码修改。


## 2026-12-06 重启恢复真实验收

在独立端口和独立 SQLite 数据库上对提交 `3b0e3d1` 进行了强制终止与重启验证，未切换正式服务：

- Capability：`gsm8k` 完成、`hellaswag` 运行中时终止 API。重启后沿用原 `job_id`，进入 attempt 2，
  `gsm8k` 未重复执行，只恢复 `hellaswag`；最终两项均为 `completed`，各处理 5 条。
- Agent：`general_fc/default` 运行中终止 API。重启后沿用原 `job_id` 从 attempt 2 重新执行该未完成
  Benchmark，最终 5 条完成，结果与错误结构正常。当前环境只有 `general_fc` 的最小依赖，多 Agent
  Benchmark 的已完成项保留由自动化回归覆盖。
- Performance：20 请求、并发 1 的非流式窗口运行中终止 API。重启后进入 attempt 2，在独立
  `attempt-2` 目录完整重跑，最终进度 `20/20`；结果只包含第二次完整窗口，不混算中断窗口。
- 三类任务的事件序号在重启前后连续，均包含 attempt 1、`job.recovering` 和 attempt 2。

验收中发现恢复完成后 `message` 仍残留“recovering interrupted execution”，已在后续提交中清空终态
恢复提示并增加回归断言。Performance 模型端点不支持流式响应，因此有效验收使用 `stream=false`；
首次流式请求按预期在连接检查阶段失败，不计入恢复结论。
