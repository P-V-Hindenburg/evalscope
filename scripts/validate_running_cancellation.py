#!/usr/bin/env python3
# ruff: noqa: E402
"""Run real Agent and Performance cancellation acceptance checks."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional
from urllib.request import Request, urlopen

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from evalscope.agent_api import ModelTarget
from evalscope.agent_api import jobs as jobs_module
from evalscope.agent_api.jobs import EvaluationJob, EvaluationJobManager
from evalscope.agent_api.schemas import AgentEvaluationConfig, PerformanceTarget, PerformanceTestConfig

TERMINAL_STATUSES = {'completed', 'partial_success', 'failed', 'cancelled'}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--model',
        default='/home/evalagent/zhq/models/Qwen2.5-0.5B-Instruct',
        help='Model identifier and local tokenizer path.',
    )
    parser.add_argument(
        '--api-url',
        default='http://127.0.0.1:8801/v1/chat/completions',
        help='OpenAI-compatible chat completions endpoint.',
    )
    parser.add_argument('--api-key', default='EMPTY', help='Model endpoint API key.')
    parser.add_argument('--credential-ref', default='local', help='Logical credential reference used by configs.')
    parser.add_argument('--performance-requests', type=int, default=500)
    parser.add_argument('--performance-parallel', type=int, default=1)
    parser.add_argument('--agent-benchmark', default='general_fc')
    parser.add_argument('--agent-limit', type=int, default=100)
    parser.add_argument('--cancel-delay', type=float, default=2.0)
    parser.add_argument('--timeout', type=float, default=180.0)
    parser.add_argument('--output-root', default='/tmp/evalscope-running-cancellation-acceptance')
    parser.add_argument('--skip-model-probe', action='store_true')
    return parser.parse_args()


def _wait_until(check: Callable[[], Optional[object]], timeout: float, description: str) -> object:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = check()
        if value:
            return value
        time.sleep(0.2)
    raise TimeoutError(f'timed out waiting for {description}')


def _worker_pids() -> set[int]:
    pids = set()
    proc_root = Path('/proc')
    if not proc_root.exists():
        return pids
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if 'evalscope.agent_api.worker' in command:
            pids.add(int(entry.name))
    return pids


def _probe_model(args: argparse.Namespace) -> None:
    payload = {
        'model': args.model,
        'messages': [{'role': 'user', 'content': 'Reply with exactly OK.'}],
        'temperature': 0,
        'max_tokens': 8,
        'stream': False,
    }
    request = Request(
        args.api_url,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json', 'Authorization': f'Bearer {args.api_key}'},
        method='POST',
    )
    with urlopen(request, timeout=60) as response:
        body = json.loads(response.read().decode('utf-8'))
    content = body.get('choices', [{}])[0].get('message', {}).get('content')
    if not content:
        raise RuntimeError(f'model probe returned no assistant content: {body}')
    print(f'Model probe PASS: {content!r}', flush=True)


def _wait_for_running(
    manager: EvaluationJobManager,
    job_id: str,
    predicate: Callable[[EvaluationJob], bool],
    timeout: float,
) -> EvaluationJob:
    def check() -> Optional[EvaluationJob]:
        job = manager.status(job_id, refresh=False)
        if job.status in TERMINAL_STATUSES:
            raise RuntimeError(f'job {job_id} became {job.status} before cancellation: {job.message}')
        return job if predicate(job) else None

    return _wait_until(check, timeout, f'job {job_id} to enter a running state')


def _wait_for_terminal(manager: EvaluationJobManager, job_id: str, timeout: float) -> EvaluationJob:
    def check() -> Optional[EvaluationJob]:
        job = manager.status(job_id, refresh=False)
        return job if job.status in TERMINAL_STATUSES else None

    return _wait_until(check, timeout, f'job {job_id} to become terminal')


def _assert_cancellation_events(manager: EvaluationJobManager, job_id: str) -> None:
    event_types = [event.type for event in manager.events(job_id, limit=1000).events]
    if 'job.cancellation_requested' not in event_types:
        raise AssertionError(f'job {job_id} has no job.cancellation_requested event: {event_types}')
    if 'job.cancelled' not in event_types:
        raise AssertionError(f'job {job_id} has no job.cancelled event: {event_types}')


def _cancel_active_job(manager: EvaluationJobManager, job_id: Optional[str]) -> None:
    if not job_id:
        return
    job = manager.status(job_id, refresh=False)
    if job.status not in TERMINAL_STATUSES:
        manager.cancel(job_id)


def _run_performance(args: argparse.Namespace, output_root: Path) -> dict:
    manager = EvaluationJobManager(max_workers=1)
    job_id = None
    try:
        config = PerformanceTestConfig(
            target=PerformanceTarget(
                model_id=args.model,
                api_url=args.api_url,
                credential_ref=args.credential_ref,
                tokenizer_path=args.model,
            ),
            dataset='openqa',
            number=args.performance_requests,
            parallel=args.performance_parallel,
            max_tokens=128,
            stream=True,
            output_dir=str(output_root / 'performance'),
            no_timestamp=True,
        )
        job_id = manager.submit_task('performance', config, lambda _: args.api_key)
        print(f'Performance job submitted: {job_id}', flush=True)
        _wait_for_running(manager, job_id, lambda job: job.status == 'running_model', args.timeout)
        print('Performance job entered running_model', flush=True)
        time.sleep(args.cancel_delay)
        before_cancel = manager.status(job_id, refresh=False)
        if before_cancel.status in TERMINAL_STATUSES:
            raise RuntimeError(
                f'Performance job became {before_cancel.status} before cancellation: {before_cancel.message}'
            )
        if not manager.cancel(job_id):
            raise AssertionError(f'Performance cancellation was rejected for {job_id}')
        print('Performance cancellation requested', flush=True)
        requested_status = manager.status(job_id, refresh=False).status
        job = _wait_for_terminal(manager, job_id, args.timeout)
        if job.status != 'cancelled':
            raise AssertionError(f'Performance job ended as {job.status}: {job.message}')
        if job.result is None or job.result.status != 'cancelled':
            raise AssertionError(f'Performance result is not cancelled: {job.result}')
        if not job.result.metrics_partial:
            raise AssertionError('Performance cancellation result must set metrics_partial=true')
        _assert_cancellation_events(manager, job_id)
        return {
            'job_id': job_id,
            'request_status': requested_status,
            'final_status': job.status,
            'result_status': job.result.status,
            'metrics_partial': job.result.metrics_partial,
            'progress': job.progress.model_dump(mode='json'),
        }
    finally:
        _cancel_active_job(manager, job_id)
        manager._executor.shutdown(wait=True)


def _run_agent(args: argparse.Namespace, output_root: Path) -> dict:
    manager = EvaluationJobManager(max_workers=1)
    job_id = None
    try:
        config = AgentEvaluationConfig(
            target=ModelTarget(
                model_id=args.model,
                api_url=args.api_url,
                credential_ref=args.credential_ref,
                eval_type='openai_api',
            ),
            benchmarks=[args.agent_benchmark],
            limit_per_subset=args.agent_limit,
            work_dir=str(output_root / 'agent'),
        )
        job_id = manager.submit_task('agent', config, lambda _: args.api_key)
        print(f'Agent job submitted: {job_id}', flush=True)
        _wait_for_running(
            manager,
            job_id,
            lambda job: any(state.status == 'running' for state in job.benchmarks),
            args.timeout,
        )
        print('Agent benchmark entered running', flush=True)
        time.sleep(args.cancel_delay)
        if not manager.cancel(job_id):
            raise AssertionError(f'Agent cancellation was rejected for {job_id}')
        print('Agent cancellation requested', flush=True)
        requested_status = manager.status(job_id, refresh=False).status
        job = _wait_for_terminal(manager, job_id, args.timeout)
        if job.status != 'cancelled':
            raise AssertionError(f'Agent job ended as {job.status}: {job.message}')
        if job.result is None or job.result.status != 'cancelled':
            raise AssertionError(f'Agent result is not cancelled: {job.result}')
        unfinished = [state.benchmark_id for state in job.benchmarks if state.status != 'cancelled']
        if unfinished:
            raise AssertionError(f'Agent benchmarks were not cancelled: {unfinished}')
        _assert_cancellation_events(manager, job_id)
        return {
            'job_id': job_id,
            'request_status': requested_status,
            'final_status': job.status,
            'result_status': job.result.status,
            'benchmarks': [state.model_dump(mode='json') for state in job.benchmarks],
            'progress': job.progress.model_dump(mode='json'),
        }
    finally:
        _cancel_active_job(manager, job_id)
        manager._executor.shutdown(wait=True)


def main() -> int:
    args = _parse_args()
    output_root = Path(args.output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    print(f'Using EvalScope code: {Path(jobs_module.__file__).resolve()}', flush=True)
    baseline_workers = _worker_pids()
    if not args.skip_model_probe:
        _probe_model(args)
    performance = _run_performance(args, output_root)
    print('Performance cancellation PASS', flush=True)
    print(json.dumps(performance, ensure_ascii=False, indent=2), flush=True)
    agent = _run_agent(args, output_root)
    print('Agent cancellation PASS', flush=True)
    print(json.dumps(agent, ensure_ascii=False, indent=2), flush=True)
    time.sleep(1)
    leftovers = _worker_pids() - baseline_workers
    if leftovers:
        raise AssertionError(f'worker subprocesses remain after cancellation: {sorted(leftovers)}')
    print('Worker cleanup PASS', flush=True)
    print('RUNNING CANCELLATION ACCEPTANCE: PASS', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
