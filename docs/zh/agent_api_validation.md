# 统一 Agent API 验证记录

本文档记录合并前的小规模真实链路验证。记录不包含服务令牌、API Key、服务器用户目录、固定端口或模型
绝对路径。小样本结果只用于确认接口和任务生命周期，不用于比较模型能力或性能。

## 自动化回归

执行以下检查：

```text
python -m ruff check evalscope/agent_api tests/agent_api
python -m ruff format --check evalscope/agent_api tests/agent_api
git diff --check
python -m pytest tests/agent_api -v --tb=short
```

检查结果：Ruff 检查通过，22 个文件格式正确，`git diff --check` 通过，Agent API 测试共
95 项通过。

## Agent 小规模任务

使用本地 OpenAI 兼容模型服务运行 `general_fc/default`，样本数为 1。

```text
job_id: job_700c283dec094e7d8d0480c83ceedd85
任务终态: completed
结果状态: completed
成功 Benchmark: 1
失败 Benchmark: 0
任务进度: queued -> running_model (0/1) -> completed (1/1)
Benchmark 状态: queued -> running -> completed
```

任务事件序列：

```text
job.queued
benchmark.queued
job.stage_changed
benchmark.started
benchmark.completed
job.progress_updated
job.progress_updated
job.completed
```

结果包含 `status`、`summary` 和 `errors` 字段。本次任务的 `errors` 为空。

## Performance 小规模任务

使用同一本地 OpenAI 兼容模型服务运行 `openqa` 数据集，请求数为 3，并发数为 1，启用流式输出。

```text
job_id: job_824b978f947a45b0b706fb9c31c54eb7
任务终态: completed
任务进度: queued -> running_model (0/3) -> completed (3/3)
成功/失败请求: 3/0
请求吞吐量: 16.2838 req/s
平均延迟: 0.0614 s
平均首 Token 延迟: 9.54 ms
平均每 Token 输出耗时: 7.40 ms
平均 Token 间延迟: 7.40 ms
P50 总延迟: 0.0611 s
P90 总延迟: 0.0621 s
P99 总延迟: 0.0621 s
```

任务事件序列：

```text
job.queued
job.stage_changed
performance.started
job.progress_updated
job.completed
```

以上数据仅用于验证真实链路、进度统计和结果字段，不代表正式性能结论。
