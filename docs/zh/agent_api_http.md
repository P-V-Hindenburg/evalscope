# EvalScope 统一 FastAPI 接口

本文档描述 EvalScope 对外提供的统一异步任务接口。接口复用 EvalScope 原有 Benchmark、数据加载、
模型调用、评分和性能压测能力，FastAPI 只负责认证、参数校验和任务生命周期管理。

当前统一接口支持三类任务：

| `task_type` | 用途 | 典型输入 |
|---|---|---|
| `capability` | LLM/VLM 能力评测 | Benchmark、子集、样本数量、Judge |
| `agent` | Agent/工具调用能力评测 | Agent Benchmark、子集、重复次数 |
| `performance` | OpenAI 兼容模型服务压测 | 请求数、并发数、速率、输出长度 |

推荐调用流程：

```text
提交任务 -> 获得 job_id -> 查询状态/事件 -> 获取结果
                                      \-> 需要时取消任务
```

## 1. 服务地址与在线文档

本文档使用占位地址，不绑定具体服务器。部署完成后设置实际 API 地址：

```bash
export API_BASE='https://api.example.com'
```

FastAPI 自动生成的在线文档：

```text
Swagger UI: ${API_BASE}/docs
ReDoc:      ${API_BASE}/redoc
OpenAPI:    ${API_BASE}/openapi.json
```

健康检查不需要认证：

```bash
curl -sS "$API_BASE/health"
```

成功响应：

```json
{
  "status": "ok",
  "service": "evalscope-agent-api",
  "version": "0.0.0_dev"
}
```

## 2. 认证与服务端环境变量

除 `/health` 和文档页面外，`/v1/*` 请求都必须携带 Bearer Token：

```text
Authorization: Bearer <EVALSCOPE_SERVICE_TOKEN>
```

环境文件应位于仓库外，例如：

```text
/path/to/evalscope.env
```

示例配置：

```ini
EVALSCOPE_SERVICE_TOKEN=<随机生成的服务令牌>
EVALSCOPE_ALLOWED_ENDPOINT_HOSTS=model.example.com
EVALSCOPE_CREDENTIAL_MAP='{"primary-model":"MODEL_API_KEY"}'
MODEL_API_KEY=<模型服务密钥>
```

- `EVALSCOPE_SERVICE_TOKEN`：调用 FastAPI 使用的服务令牌。
- `EVALSCOPE_ALLOWED_ENDPOINT_HOSTS`：模型和 Judge 地址的主机白名单。
- `EVALSCOPE_CREDENTIAL_MAP`：将请求中的逻辑凭据名映射到服务端环境变量。
- `MODEL_API_KEY`：模型服务密钥；变量名可以调整，但必须与凭据映射一致。

加载调用变量：

```bash
set -a
source /path/to/evalscope.env
set +a

export API_BASE='https://api.example.com'
export PYTHON='/path/to/venv/bin/python'
```

不要在请求 JSON、代码、文档、日志或 Git 提交中写入真实 API Key。调用方只传
`credential_ref`，服务端在执行任务前解析对应密钥。

## 3. 接口总览

### 3.1 推荐的统一任务接口

| 方法与路径 | 作用 |
|---|---|
| `POST /v1/jobs` | 提交 capability、agent 或 performance 任务 |
| `GET /v1/jobs/by-idempotency-key/{key}` | 使用提交幂等键找回原任务 |
| `GET /v1/jobs/{job_id}` | 查询任务状态和进度 |
| `GET /v1/jobs/{job_id}/result` | 获取任务结果 |
| `GET /v1/jobs/{job_id}/events` | 按游标增量查询事件 |
| `DELETE /v1/jobs/{job_id}` | 取消任务 |

### 3.2 Benchmark 与预检接口

| 方法与路径 | 作用 |
|---|---|
| `GET /v1/benchmarks` | 查询 LLM/VLM Benchmark 注册信息 |
| `GET /v1/benchmarks/{benchmark_id}` | 查询单个 Benchmark 详情 |
| `POST /v1/evaluations/preflight` | capability 评测前检查，不执行推理 |

### 3.3 capability 兼容接口

以下接口为已有调用方保留。新接入建议使用 `/v1/jobs`。

| 方法与路径 | 作用 |
|---|---|
| `POST /v1/evaluations` | 提交 capability 评测 |
| `GET /v1/evaluations/{job_id}` | 查询 capability 状态 |
| `GET /v1/evaluations/{job_id}/result` | 获取 capability 结果 |
| `GET /v1/evaluations/{job_id}/events` | 查询 capability 事件 |
| `DELETE /v1/evaluations/{job_id}` | 取消整个 capability 任务 |
| `POST /v1/evaluations/{job_id}/cancellations` | 取消指定 Benchmark |

## 4. 统一提交接口

### 4.1 请求和响应外层结构

请求：

```json
{
  "task_type": "capability | agent | performance",
  "config": {}
}
```

`task_type` 决定 `config` 的参数模型。三类任务不能混用业务字段，多余字段会返回 HTTP 422。

成功提交返回 HTTP 202：

```json
{
  "job_id": "job_0123456789abcdef",
  "task_type": "performance",
  "status": "queued"
}
```

保存任务 ID：

```bash
export JOB_ID=$(printf '%s' "$RESPONSE" |
  "$PYTHON" -c "import json,sys; print(json.load(sys.stdin)['job_id'])")
```

### 4.2 幂等提交与响应丢失恢复

推荐每次逻辑提交生成一个稳定的 `Idempotency-Key`，网络超时或响应丢失后重试时复用同一个值：

```bash
curl -i -sS -X POST "$API_BASE/v1/jobs" \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  -H "Idempotency-Key: $REQUEST_ID" \
  -H 'Content-Type: application/json' \
  -d @request.json
```

键长度为 1～255，只允许字母、数字、点、下划线、冒号和连字符，且必须以字母或数字开头。当前部署使用
单一服务令牌，因此键在该服务认证域内全局唯一。

- 相同键与相同规范化请求：返回原 `job_id`，响应头包含 `Idempotent-Replayed: true`；
- 相同键与不同请求：返回 HTTP 409 `IDEMPOTENCY_KEY_REUSED`；
- 多个并发重试：SQLite 唯一约束保证只创建并启动一个任务；
- 服务重启后：仍可复用同一键重试，或通过以下接口找回任务：

```bash
curl -sS \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/jobs/by-idempotency-key/$REQUEST_ID"
```

幂等键只用于识别“同一次逻辑提交”，不能在修改请求内容后继续复用。未配置持久化数据库时，带
`Idempotency-Key` 的提交返回 503，避免给出无法跨重启保证的伪幂等语义。

### 4.3 公共模型目标字段

capability 和 agent 使用相同的目标模型字段：

| 字段 | 类型 | 必填 | 说明 |
|---|---:|---:|---|
| `model_id` | string | 是 | 模型服务接受的模型名称或本地模型路径 |
| `api_url` | string | 是 | OpenAI 兼容接口地址，主机必须在白名单中 |
| `credential_ref` | string | 是 | 服务端凭据映射中的逻辑名称 |
| `eval_type` | string | 否 | 默认 `openai_api` |
| `modality` | string | 否 | `text` 或 `multimodal`，默认 `text` |

模型目标示例：

```json
{
  "model_id": "example-model",
  "api_url": "https://model.example.com/v1/chat/completions",
  "credential_ref": "primary-model",
  "eval_type": "openai_api",
  "modality": "text"
}
```

## 5. LLM/VLM 能力评测

`task_type=capability` 调用 EvalScope 原生 Benchmark、数据加载、模型推理和评分流程。

### 5.1 最小请求

```bash
RESPONSE=$(curl -sS -X POST "$API_BASE/v1/jobs" \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "task_type": "capability",
    "config": {
      "target": {
        "model_id": "example-model",
        "api_url": "https://model.example.com/v1/chat/completions",
        "credential_ref": "primary-model",
        "eval_type": "openai_api",
        "modality": "text"
      },
      "benchmarks": ["gsm8k"],
      "limit_per_subset": 1,
      "dataset_hub": "modelscope",
      "generation": {
        "temperature": 0.0,
        "max_tokens": 512
      },
      "eval_batch_size": 1,
      "ignore_errors": true,
      "seed": 42
    }
  }')

echo "$RESPONSE" | "$PYTHON" -m json.tool
```

### 5.2 capability 参数

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---:|---|
| `target` | object | 无 | 被评测模型，必填 |
| `benchmarks` | string[] | 无 | Benchmark ID，至少一个且不能重复 |
| `limit_per_subset` | int/float/null | null | 整数表示每子集条数；浮点数表示 `(0,1]` 比例 |
| `benchmark_options` | object | `{}` | 为指定 Benchmark 选择子集或覆盖数量 |
| `dataset_hub` | string/null | null | `modelscope` 或 `huggingface` |
| `generation` | object | 默认生成配置 | 温度、输出长度、超时和重试参数 |
| `runtime` | object | 默认运行配置 | 任务、清理、沙箱和预检时限 |
| `judge` | object/null | null | 需要 Judge 的 Benchmark 使用 |
| `eval_batch_size` | int | `1` | 推理批大小，最小为 1 |
| `ignore_errors` | bool | `true` | 单样本失败时是否继续 |
| `seed` | int | `42` | 随机种子 |

单 Benchmark 覆盖示例：

```json
{
  "benchmarks": ["gsm8k", "mmmu"],
  "limit_per_subset": 10,
  "benchmark_options": {
    "mmmu": {
      "subsets": ["Accounting", "Biology"],
      "limit_per_subset": 2
    }
  }
}
```

HTTP 请求不能指定 `work_dir`、`use_cache`、`dataset_args` 或其他服务端路径。

## 6. Agent 评测

`task_type=agent` 用于工具调用和 Agent Benchmark。首个链路测试建议使用静态的
`general_fc/default`，它不需要 Docker、用户模拟模型或 BFCL 扩展包。

### 6.1 最小请求

```bash
RESPONSE=$(curl -sS -X POST "$API_BASE/v1/jobs" \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "task_type": "agent",
    "config": {
      "target": {
        "model_id": "example-model",
        "api_url": "https://model.example.com/v1/chat/completions",
        "credential_ref": "primary-model",
        "eval_type": "openai_api"
      },
      "benchmarks": ["general_fc"],
      "benchmark_options": {
        "general_fc": {
          "subsets": ["default"],
          "limit_per_subset": 1
        }
      },
      "dataset_hub": "modelscope",
      "generation": {
        "temperature": 0.0,
        "max_tokens": 256
      },
      "eval_batch_size": 1,
      "repeats": 1,
      "ignore_errors": true,
      "seed": 42
    }
  }')

echo "$RESPONSE" | "$PYTHON" -m json.tool
```

### 6.2 Agent 参数

| 字段 | 类型 | 默认值 | 说明 |
|---|---:|---:|---|
| `target` | object | 无 | 被评测 Agent 模型，必填 |
| `benchmarks` | string[] | 无 | Agent 类 Benchmark，至少一个 |
| `benchmark_options` | object | `{}` | 每个 Benchmark 的 `subsets` 和 `limit_per_subset` |
| `limit_per_subset` | int/float/null | null | 全局每子集数量或比例 |
| `dataset_hub` | string | `modelscope` | `modelscope` 或 `huggingface` |
| `generation` | object | 默认生成配置 | 模型生成参数 |
| `eval_batch_size` | int | `1` | 推理批大小 |
| `repeats` | int | `1` | 每个样本重复次数，最小为 1 |
| `ignore_errors` | bool | `true` | 单样本失败时是否继续 |
| `seed` | int | `42` | 随机种子 |

服务会校验 Benchmark 的 `category` 必须是 `agent`，并校验子集是否存在。HTTP 接口不接受
`dataset_args`、`work_dir`、`use_cache` 或 `rerun_review`，输出目录由服务端分配。

不同 Agent Benchmark 可能还需要额外依赖或环境：

- `general_fc`：静态函数调用评测，适合最小验收。
- `bfcl_v3`/`bfcl_v4`：需要安装 `bfcl-eval`。
- `tau2_bench`/`tau3_bench`：需要对应扩展包和用户模拟模型。
- SWE/Terminal 类 Benchmark：通常需要 Docker 和更长执行时间。

## 7. 性能压测

`task_type=performance` 调用 EvalScope Perf，对 OpenAI 兼容模型端点发起负载。

### 7.1 小规模压测请求

```bash
RESPONSE=$(curl -sS -X POST "$API_BASE/v1/jobs" \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "task_type": "performance",
    "config": {
      "target": {
        "model_id": "example-model",
        "api_url": "https://model.example.com/v1/chat/completions",
        "credential_ref": "primary-model",
        "api": "openai"
      },
      "dataset": "openqa",
      "number": 5,
      "parallel": 2,
      "rate": -1,
      "open_loop": false,
      "warmup_num": 0,
      "stream": true,
      "max_tokens": 16,
      "temperature": 0.0,
      "prompt": "请用一句话介绍人工智能。",
      "seed": 42
    }
  }')

echo "$RESPONSE" | "$PYTHON" -m json.tool
```

### 7.2 性能参数

| 字段 | 类型 | 默认值 | 约束或说明 |
|---|---:|---:|---|
| `target.model_id` | string | 无 | 模型 ID，必填 |
| `target.api_url` | string | 无 | 完整推理接口地址，必填 |
| `target.credential_ref` | string | 无 | 服务端凭据引用，必填 |
| `target.api` | string | `openai` | EvalScope Perf API 类型 |
| `dataset` | string | `openqa` | 内置性能测试数据集 |
| `number` | int/int[] | `100` | 每组请求数，范围 1 到 1000 |
| `parallel` | int/int[] | `1` | 闭环并发数，范围 1 到 32 |
| `rate` | float/float[] | `-1` | 开环到达率；`-1` 表示不限制 |
| `open_loop` | bool | `false` | `false` 使用并发数，`true` 使用请求速率 |
| `duration` | float/null | null | 压测秒数，最大 1800 |
| `warmup_num` | int/float | `0` | 预热数量 |
| `stream` | bool | `true` | 开启后可统计 TTFT、ITL 和 TPOT |
| `max_tokens` | int | `128` | 最大输出 Token，范围 1 到 2048 |
| `min_tokens` | int/null | null | 最小输出 Token，不能大于 `max_tokens` |
| `min_prompt_length` | int | `0` | 最小输入长度 |
| `max_prompt_length` | int | `2048` | 最大输入长度 |
| `prompt` | string/null | null | 固定测试提示词 |
| `temperature` | float | `0.0` | 范围 0 到 2 |
| `seed` | int/null | `42` | 随机种子 |

批量扫描时 `number` 与闭环的 `parallel`，或开环的 `rate`，数组长度必须一致：

```json
{
  "number": [100, 100, 100],
  "parallel": [1, 2, 4],
  "open_loop": false
}
```

HTTP 接口不接受客户端提供的 `dataset_path`、`tokenizer_path`、`output_dir`、
`no_timestamp` 或 `no_test_connection`。

## 8. 查询任务状态

```bash
curl -sS \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/jobs/$JOB_ID" |
  "$PYTHON" -m json.tool
```

响应示例：

```json
{
  "job_id": "job_0123456789abcdef",
  "task_type": "agent",
  "status": "running_model",
  "created_at": "2026-12-01T09:00:00Z",
  "updated_at": "2026-12-01T09:00:01Z",
  "progress": {
    "current": 1,
    "total": 3,
    "percent": 33.3,
    "total_is_estimate": false,
    "current_benchmark": "tau2_bench",
    "completed_groups": 1,
    "total_groups": 3,
    "current_group": 2,
    "current_group_benchmarks": ["tau2_bench"],
    "stage": "running_model"
  },
  "benchmarks": [
    {
      "benchmark_id": "general_fc",
      "status": "completed",
      "current": 0,
      "total": null,
      "percent": 100.0,
      "result_available": false,
      "message": null
    },
    {
      "benchmark_id": "tau2_bench",
      "status": "running",
      "current": 0,
      "total": null,
      "percent": 0.0,
      "result_available": false,
      "message": null
    },
    {
      "benchmark_id": "tau3_bench",
      "status": "queued",
      "current": 0,
      "total": null,
      "percent": 0.0,
      "result_available": false,
      "message": null
    }
  ],
  "result_available": false,
  "message": null
}
```

任务状态：

```text
queued
validating
loading_dataset
running_model
running_judge
scoring
generating_report
cancellation_requested
completed
partial_success
failed
cancelled
```

终态为 `completed`、`partial_success`、`failed` 或 `cancelled`。客户端轮询间隔建议为 2 秒。

进度字段按任务类型解释：

- `capability`：`current/total` 表示已处理样本数和计划样本数。
- `agent`：`current/total` 表示已结束和总 Benchmark 数；Benchmark 按请求顺序执行，未开始项保持
  `queued`，当前项为 `running`，结束后分别进入 `completed` 或 `failed`。单项失败不会阻止后续项，
  有成功也有失败时任务终态为 `partial_success`。
- `performance`：运行中的 `total` 为配置中各轮 `number` 的计划总和。第一版底层 Perf 尚未提供逐请求回调，
  因此运行中 `current=0`、`percent=0`；终态从 Perf 指标汇总实际请求数并更新 `current/total`。如果底层结果
  没有请求计数字段，则返回 `current=0`、`total=null`、`percent=0`，只通过 `stage` 表示任务已结束。

```bash
while true; do
  STATUS_JSON=$(curl -sS \
    -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
    "$API_BASE/v1/jobs/$JOB_ID")

  STATUS=$(printf '%s' "$STATUS_JSON" |
    "$PYTHON" -c "import json,sys; print(json.load(sys.stdin)['status'])")
  echo "status=$STATUS"

  case "$STATUS" in
    completed|partial_success|failed|cancelled) break ;;
  esac
  sleep 2
done
```

## 9. 获取结果

```bash
curl -sS \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/jobs/$JOB_ID/result" \
  > "/tmp/$JOB_ID-result.json"
```

- 任务尚未完成：HTTP 202，返回当前任务类型和状态。
- 有结果：HTTP 200，返回与 `task_type` 对应的结果模型。
- 任务失败或取消且没有结果：HTTP 409，错误码 `JOB_TERMINATED_WITHOUT_RESULT`。

### 9.1 capability 结果

主要字段：

```json
{
  "run_id": "job_...",
  "status": "completed",
  "benchmarks": [
    {
      "benchmark_id": "gsm8k",
      "model_id": "/path/to/model",
      "status": "completed",
      "metrics": []
    }
  ],
  "sample_summary": {
    "planned": 1,
    "processed": 1,
    "successful": 1,
    "failed": 0,
    "skipped": 0,
    "scored": 1,
    "error_counts": {}
  },
  "artifacts": [],
  "errors": []
}
```

### 9.2 Agent 结果

```json
{
  "task_type": "agent",
  "status": "partial_success",
  "summary": {
    "tau2_bench": {}
  },
  "errors": {
    "general_fc": {
      "error_type": "RuntimeError",
      "message": "benchmark execution failed"
    }
  },
  "artifacts": {
    "root": "outputs/agent_evaluation/job_...",
    "benchmark_roots": {
      "general_fc": "outputs/agent_evaluation/job_.../general_fc",
      "tau2_bench": "outputs/agent_evaluation/job_.../tau2_bench"
    }
  },
  "provenance": {
    "evalscope_version": "0.0.0_dev",
    "model_id": "example-model",
    "api_url": "https://model.example.com/v1/chat/completions",
    "eval_type": "openai_api",
    "dataset_hub": "modelscope",
    "benchmarks": ["general_fc", "tau2_bench"]
  }
}
```

`summary` 按 Benchmark 保存成功结果，`errors` 按 Benchmark 保存失败类型和脱敏消息。`status` 在全部成功时
为 `completed`，部分成功时为 `partial_success`，全部失败时为 `failed`。`summary` 保留 EvalScope 原始结构，
其中包含指标、样本数和性能统计。`general_fc` 常见指标为
`tool_call_f1`、`schema_accuracy`、`count_finish_reason_tool_call` 和
`count_successful_tool_call`。

### 9.3 性能压测结果

```json
{
  "task_type": "performance",
  "summary": {
    "parallel_2_number_5": {
      "metrics": {
        "Total Requests": 5,
        "Success Requests": 5,
        "Failed Requests": 0,
        "Req Throughput (req/s)": 12.974,
        "Avg Latency (s)": 0.1307,
        "Avg TTFT (ms)": 16.86,
        "Avg TPOT (ms)": 7.59,
        "Avg ITL (ms)": 7.59
      },
      "percentiles": {
        "rows": []
      }
    }
  },
  "artifacts": {
    "output_dir": "outputs/performance/job_.../..."
  },
  "provenance": {
    "evalscope_version": "0.0.0_dev",
    "model_id": "example-model",
    "api_url": "https://model.example.com/v1/chat/completions",
    "api": "openai",
    "dataset": "openqa"
  }
}
```

提取 P50、P90 和 P99：

```bash
"$PYTHON" - "/tmp/$JOB_ID-result.json" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1], encoding='utf-8'))
run = next(iter(result['summary'].values()))
for row in run['percentiles']['rows']:
    if row['Percentiles'] in {'50%', '90%', '99%'}:
        print(json.dumps(row, ensure_ascii=False, indent=2))
PY
```

TTFT、ITL 和 TPOT 依赖流式响应。压测请求应使用 `"stream": true`，否则这些字段可能为空。

## 10. 查询事件

```bash
curl -sS \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/jobs/$JOB_ID/events?after_cursor=0&limit=100" |
  "$PYTHON" -m json.tool
```

响应：

```json
{
  "job_id": "job_...",
  "events": [
    {
      "sequence": 1,
      "timestamp": "2026-12-01T09:00:00Z",
      "type": "job.queued",
      "level": "info",
      "message": "performance task queued",
      "data": {
        "task_type": "performance"
      }
    }
  ],
  "next_cursor": 1,
  "has_more": false
}
```

- 只返回 `sequence > after_cursor` 的事件。
- 客户端保存 `next_cursor`，用于下一次增量查询。
- `has_more=true` 时应继续读取下一页。
- 游标早于保留历史时返回 HTTP 410 `EVENT_CURSOR_EXPIRED`。
- 游标超过最新事件时返回 HTTP 409 `EVENT_CURSOR_AHEAD`。

Agent 任务会发布 `benchmark.started`、`benchmark.completed`、`benchmark.failed` 和
`job.progress_updated`，事件数据包含 Benchmark ID、顺序和总数。Performance 第一版发布
`performance.started` 以及任务终态事件；底层 Perf 暂无逐请求回调，因此不会发布不准确的逐请求事件。

## 11. 取消任务

```bash
curl -i -sS -X DELETE \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/jobs/$JOB_ID"
```

成功接受返回 HTTP 202：

```json
{
  "job_id": "job_...",
  "accepted": true,
  "status": "cancellation_requested"
}
```

取消语义：

- `capability`：运行中可请求取消，任务先进入 `cancellation_requested`，随后进入 `cancelled`。
- `agent` 和 `performance`：排队和运行中的任务都可请求取消。运行中的后端在独立进程组内执行，取消时先发送
  终止信号，超过宽限期仍未退出则强制结束；确认进程退出后任务进入 `cancelled`。
- Agent 取消结果会保留已经完成或失败的 Benchmark 结果，并将当前及尚未开始的 Benchmark 标记为
  `cancelled`。Performance 第一版不提供逐请求结果快照，取消结果中的 `metrics_partial=true`，且 `summary`
  可能为空；输出目录中已经落盘的原始文件仍会保留。
- 已经处于终态的任务返回 HTTP 409 `JOB_ALREADY_TERMINAL`。
- 不存在的任务返回 HTTP 404 `JOB_NOT_FOUND`。

兼容接口支持取消 capability 中的指定 Benchmark：

```bash
curl -sS -X POST "$API_BASE/v1/evaluations/$JOB_ID/cancellations" \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"benchmarks": ["gsm8k"]}'
```

## 12. Benchmark 查询与 capability 预检

查询所有 LLM/VLM Benchmark：

```bash
curl -sS \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/benchmarks"
```

支持查询参数：

```text
capability=<能力标签>
modality=<模态>
verified_only=true|false
```

查询详情：

```bash
curl -sS \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/benchmarks/gsm8k"
```

capability 预检使用与 capability 的 `config` 相同的对象，但不带统一外层：

```bash
curl -sS -X POST "$API_BASE/v1/evaluations/preflight" \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{
    "target": {
      "model_id": "example-model",
      "api_url": "https://model.example.com/v1/chat/completions",
      "credential_ref": "primary-model",
      "eval_type": "openai_api",
      "modality": "text"
    },
    "benchmarks": ["gsm8k"],
    "limit_per_subset": 1
  }'
```

预检检查 Benchmark、凭据、依赖、磁盘、模型端点和数据源，不执行正式样本推理。

## 13. 错误响应

所有 HTTP 错误使用统一结构：

```json
{
  "error": {
    "code": "JOB_NOT_FOUND",
    "message": "unknown job_id: job_xxx",
    "retryable": false,
    "details": null
  }
}
```

常见错误：

| HTTP | `code` | 含义 |
|---:|---|---|
| 400 | `ENDPOINT_NOT_ALLOWED` | `api_url` 主机不在白名单 |
| 400 | `CREDENTIAL_REFERENCE_UNKNOWN` | `credential_ref` 未登记 |
| 400 | `INVALID_JOB_REQUEST` | Benchmark、子集或业务参数无效 |
| 401 | `AUTHENTICATION_REQUIRED` | 缺少 Bearer Token |
| 401 | `INVALID_SERVICE_TOKEN` | 服务令牌错误 |
| 404 | `JOB_NOT_FOUND` | 任务不存在，或部署未启用持久化且进程已经重启 |
| 404 | `IDEMPOTENCY_KEY_NOT_FOUND` | 幂等键没有对应任务 |
| 409 | `IDEMPOTENCY_KEY_REUSED` | 同一个幂等键对应了不同请求 |
| 409 | `JOB_ALREADY_TERMINAL` | 对终态任务执行取消 |
| 409 | `JOB_CANCELLATION_NOT_AVAILABLE` | 当前运行阶段不支持取消 |
| 409 | `JOB_TERMINATED_WITHOUT_RESULT` | 任务失败或取消且没有结果 |
| 409 | `EVENT_CURSOR_AHEAD` | 事件游标超前 |
| 410 | `EVENT_CURSOR_EXPIRED` | 事件游标早于保留历史 |
| 422 | `REQUEST_VALIDATION_FAILED` | JSON 字段、类型或范围不符合模型 |
| 503 | `SERVICE_TOKEN_NOT_CONFIGURED` | 服务端未配置服务令牌 |
| 503 | `ENDPOINT_ALLOWLIST_NOT_CONFIGURED` | 服务端未配置端点白名单 |
| 503 | `CREDENTIAL_UNAVAILABLE` | 已登记凭据没有对应环境变量值 |
| 503 | `IDEMPOTENCY_UNAVAILABLE` | 未启用持久化数据库，无法提供可靠幂等语义 |

## 14. 部署参考

公共接口不依赖固定目录、端口或进程管理方式。Uvicorn 与 systemd 的可替换占位符示例见
[统一 Agent API 部署示例](agent_api_deployment.md)。生产环境应由部署方决定监听地址、端口、用户、
虚拟环境和环境文件位置。

## 15. 当前限制

- 配置 `EVALSCOPE_JOB_DB_PATH` 后，任务状态、结果索引、取消意图和幂等键会持久化；调度器仍在单个
  FastAPI 进程内，因此必须使用一个 Uvicorn worker。
- 服务重启后旧 `job_id`、事件和已有结果可以继续查询；服务通过租约保证单一执行者，并自动恢复未完成任务。Capability 和 Agent 从未完成的 Benchmark 继续，Performance 使用新的 attempt 目录重跑完整窗口，避免跨窗口混算指标。
- Performance 运行中取消不会生成逐请求指标快照，取消结果以 `metrics_partial=true` 明确标识。
- `artifacts` 返回服务器本地路径，尚未提供远程文件下载接口。
- 客户端不能指定服务端数据路径、Tokenizer 路径或输出目录。
- 事件通过游标轮询获取，当前不提供 Webhook 或 SSE。
- Agent 第一版提供当前 Benchmark、已结束 Benchmark 数和逐项终态事件，不提供逐样本实时进度。
- Performance 第一版只提供任务开始与终态事件，不提供逐请求实时进度；终态数量从 Perf 结果指标汇总。
- 小样本用于验证链路，不应作为正式模型能力或性能结论。

## 16. 已验证链路

真实小规模回归的配置和脱敏结果记录见[统一 Agent API 验证记录](agent_api_validation.md)。验证记录只说明
接口链路是否贯通，不作为正式模型能力或性能结论。


## 17. 重启恢复与执行尝试

启用 `EVALSCOPE_JOB_DB_PATH` 后，每个任务会持久化请求、状态、取消意图、逐 Benchmark 终态结果、
幂等键和执行尝试。状态响应中的 `attempt` 表示当前执行次数，`recovery_reason` 说明恢复原因。服务重启时：

- `capability` 和 `agent` 保留已完成、失败或取消的 Benchmark，只调度尚未结束的 Benchmark；
- `performance` 不合并不同压测窗口，新的 attempt 在独立目录中重跑整个窗口；
- 模型端点暂时不可用时保持 `recovering`，端点恢复后继续，取消意图仍然优先；
- SQLite 租约和心跳保证同一任务同一时刻只有一个服务实例拥有执行权；
- JSONL 事件使用文件锁分配连续序号，旧游标可继续读取，并用 `attempt.started` 区分执行尝试。

恢复是 Benchmark 粒度，不是单样本断点续跑。一个 Benchmark 在中断前尚未形成终态结果时，会从该
Benchmark 开头重新执行。Performance 的吞吐和延迟只来自同一次完整 attempt。
