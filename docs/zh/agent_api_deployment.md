# 统一 Agent API 部署示例

本文档给出不绑定具体服务器的 Uvicorn 与 systemd 示例。部署前必须将尖括号占位符替换为实际值，
环境文件应保存在 Git 仓库之外。

## 1. 安装依赖

基础能力评测按项目主安装方式安装。启用 Performance 压测后端时，还必须安装：

    <VENV_PATH>/bin/python -m pip install -r requirements/perf.txt

如果虚拟环境由 uv 创建且没有内置 pip，则使用：

    uv pip install --python <VENV_PATH>/bin/python -r requirements/perf.txt

部署前可检查关键可选依赖：

    <VENV_PATH>/bin/python -c "import sse_starlette; print('Performance dependencies: OK')"

如果依赖缺失，/health 会把 performance 列入 unavailable_backends，提交 Performance
任务时返回 503 PERFORMANCE_DEPENDENCY_UNAVAILABLE，不会把必然失败的任务加入队列。

Capability Benchmark 可能有各自的可选依赖，部署后应先调用预检接口。以 IFEval 为例：

    uv pip install --python <VENV_PATH>/bin/python -r evalscope/benchmarks/ifeval/requirements.txt

IFEval 还会使用 NLTK 数据。确认 `punkt_tab` 已安装，并确保数据目录不能由组用户或其他用户写入，
否则新版 NLTK 会拒绝加载可能被篡改的数据：

    chmod -R go-w <NLTK_DATA_DIR>
    <VENV_PATH>/bin/python -m nltk.downloader -d <NLTK_DATA_DIR> punkt_tab

## 2. 环境文件

在 `<CONFIG_DIR>/evalscope.env` 中配置：

```ini
EVALSCOPE_SERVICE_TOKEN=<随机生成的服务令牌>
EVALSCOPE_ALLOWED_ENDPOINT_HOSTS=<模型服务主机名>
EVALSCOPE_CREDENTIAL_MAP='{"primary-model":"MODEL_API_KEY"}'
MODEL_API_KEY=<模型服务密钥>
EVALSCOPE_SERVICE_REVISION=<部署的Git提交短哈希>
EVALSCOPE_DEPLOYMENT_ENVIRONMENT=<环境名称，例如production或staging>
EVALSCOPE_JOB_DB_PATH=<STATE_DIR>/jobs.sqlite3
```

建议仅允许服务用户读取：

```bash
chmod 600 <CONFIG_DIR>/evalscope.env
mkdir -p <STATE_DIR>
chmod 700 <STATE_DIR>
```

`EVALSCOPE_JOB_DB_PATH` 启用 SQLite 任务记录。服务会在返回 HTTP 202 前保存任务 ID、规范化请求、
状态、分 Benchmark 状态、结果索引和取消意图。数据库中只保存 `credential_ref`，不保存解析后的密钥。
如果不配置该变量，服务继续使用原来的纯内存模式。

启用数据库后，统一提交接口还接受 `Idempotency-Key` 请求头。当前服务使用单一服务令牌，因此键在该
服务认证域内全局唯一；建议调用方使用 UUID 或自身稳定的请求 ID。相同键和相同请求返回原任务，相同键
对应不同请求时返回 `409 IDEMPOTENCY_KEY_REUSED`。可通过
`GET /v1/jobs/by-idempotency-key/<KEY>` 找回原任务。未配置数据库时使用该请求头会返回 503，而不是提供
无法跨重启保证的内存幂等。

## 3. 手动启动

```bash
cd <REPO_ROOT>
set -a
source <CONFIG_DIR>/evalscope.env
set +a

<VENV_PATH>/bin/python -m uvicorn evalscope.agent_api.service.app:app \
  --host <LISTEN_HOST> \
  --port <LISTEN_PORT> \
  --workers 1
```

启用 SQLite 后，服务重启仍可使用原 `job_id` 查询状态、事件和结果，并自动恢复未完成任务。任务通过
数据库租约和心跳维持单一执行权；当前部署仍要求一个 Uvicorn worker，以避免进程内调度器产生额外竞争。对外暴露服务时，
应在 Uvicorn 前配置 TLS 终止、访问控制和反向代理，不要直接把开发监听端口暴露到公网。

## 4. systemd 示例

创建 `/etc/systemd/system/evalscope-agent-api.service`：

```ini
[Unit]
Description=EvalScope Unified Agent FastAPI
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=<SERVICE_USER>
WorkingDirectory=<REPO_ROOT>
EnvironmentFile=<CONFIG_DIR>/evalscope.env
ExecStart=<VENV_PATH>/bin/python -m uvicorn evalscope.agent_api.service.app:app --host <LISTEN_HOST> --port <LISTEN_PORT> --workers 1
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

加载并启动：

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now evalscope-agent-api
sudo systemctl status evalscope-agent-api --no-pager
```

更新代码或环境变量后重启：

```bash
sudo systemctl restart evalscope-agent-api
sudo journalctl -u evalscope-agent-api -n 100 --no-pager
```

## 5. 验证

```bash
export API_BASE='https://api.example.com'

curl -sS "$API_BASE/health"
curl -sS \
  -H "Authorization: Bearer $EVALSCOPE_SERVICE_TOKEN" \
  "$API_BASE/v1/jobs/<JOB_ID>"
```

线上文档地址为 `${API_BASE}/docs`，OpenAPI 契约地址为 `${API_BASE}/openapi.json`。

健康检查会返回当前服务版本、Git revision、启动时间和后端可用性，例如：

```json
{
  "status": "ok",
  "service": "evalscope-agent-api",
  "version": "0.0.0_dev",
  "revision": "110f4d0",
  "started_at": "2026-12-02T10:00:00Z",
  "enabled_backends": ["capability", "agent", "performance"],
  "unavailable_backends": {},
  "environment": "production"
}
```
