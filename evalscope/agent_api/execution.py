"""Cancellable subprocess execution for Agent and Performance tasks."""

import json
import os
import queue
import signal
import subprocess
import sys
import threading
from collections import deque
from typing import Callable, Literal, Optional

from pydantic import SecretStr

from .adapter import CredentialResolver
from .schemas import AgentEvaluationConfig, AgentEvaluationResult, PerformanceTestConfig, PerformanceTestResult

_IPC_PREFIX = '__EVALSCOPE_AGENT_API_IPC__:'
SimpleTaskType = Literal['agent', 'performance']
SimpleTaskConfig = AgentEvaluationConfig | PerformanceTestConfig
SimpleTaskResult = AgentEvaluationResult | PerformanceTestResult
ProgressCallback = Callable[[dict], None]


class IsolatedTaskCancelled(RuntimeError):
    """Raised after a cancelled subprocess and its descendants have stopped."""


class IsolatedTaskExecutionError(RuntimeError):
    """Raised when an isolated backend fails before returning a result."""


def _worker_command() -> list[str]:
    return [sys.executable, '-m', 'evalscope.agent_api.worker']


def _terminate_process(process: subprocess.Popen[str], grace_seconds: float) -> None:
    """Stop a worker process group, escalating when graceful termination stalls."""

    if process.poll() is not None:
        return
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGTERM)
        else:
            process.terminate()
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=grace_seconds)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        if os.name == 'posix':
            os.killpg(process.pid, signal.SIGKILL)
        else:
            process.kill()
    except ProcessLookupError:
        return
    process.wait(timeout=grace_seconds)


def _consume_packet(
    line: str,
    progress_callback: Optional[ProgressCallback],
    state: dict,
) -> None:
    if not line.startswith(_IPC_PREFIX):
        return
    try:
        packet = json.loads(line[len(_IPC_PREFIX) :])
    except json.JSONDecodeError as exc:
        state['error'] = f'worker returned invalid IPC JSON: {exc}'
        return
    packet_type = packet.get('type')
    if packet_type == 'progress':
        if progress_callback is not None:
            progress_callback(packet['event'])
        return
    if packet_type == 'result':
        state['result'] = packet.get('result')
        return
    if packet_type == 'error':
        error_type = packet.get('error_type') or 'RuntimeError'
        message = packet.get('message') or 'isolated worker failed'
        state['error'] = f'{error_type}: {message}'


def run_isolated_task(
    task_type: SimpleTaskType,
    config: SimpleTaskConfig,
    credential_resolver: CredentialResolver,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_event: Optional[threading.Event] = None,
    termination_grace_seconds: float = 5.0,
) -> SimpleTaskResult:
    """Run a backend in a process group that can be terminated safely."""

    if task_type == 'agent' and not isinstance(config, AgentEvaluationConfig):
        raise TypeError('agent tasks require AgentEvaluationConfig')
    if task_type == 'performance' and not isinstance(config, PerformanceTestConfig):
        raise TypeError('performance tasks require PerformanceTestConfig')
    resolved = credential_resolver(config.target.credential_ref)
    credential = resolved.get_secret_value() if isinstance(resolved, SecretStr) else resolved
    if not credential:
        raise ValueError('target credential resolved to an empty value')

    popen_kwargs = {
        'stdin': subprocess.PIPE,
        'stdout': subprocess.PIPE,
        'stderr': subprocess.PIPE,
        'text': True,
        'encoding': 'utf-8',
        'bufsize': 1,
    }
    if os.name == 'posix':
        popen_kwargs['start_new_session'] = True
    elif hasattr(subprocess, 'CREATE_NEW_PROCESS_GROUP'):
        popen_kwargs['creationflags'] = subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen(_worker_command(), **popen_kwargs)
    if process.stdin is None or process.stdout is None or process.stderr is None:
        _terminate_process(process, termination_grace_seconds)
        raise IsolatedTaskExecutionError('failed to open worker IPC streams')

    stdout_lines: queue.Queue[str] = queue.Queue()
    stdout_done = threading.Event()
    stderr_tail: deque[str] = deque(maxlen=20)

    def read_stdout() -> None:
        try:
            for line in process.stdout:
                stdout_lines.put(line.rstrip('\r\n'))
        finally:
            stdout_done.set()

    def read_stderr() -> None:
        for line in process.stderr:
            stderr_tail.append(line.rstrip('\r\n'))

    stdout_thread = threading.Thread(target=read_stdout, name='evalscope-simple-task-stdout', daemon=True)
    stderr_thread = threading.Thread(target=read_stderr, name='evalscope-simple-task-stderr', daemon=True)
    stdout_thread.start()
    stderr_thread.start()
    payload = {
        'task_type': task_type,
        'config': config.model_dump(mode='json'),
        'credential': credential,
    }
    state: dict = {}
    try:
        process.stdin.write(json.dumps(payload, ensure_ascii=False))
        process.stdin.close()
        while True:
            if cancel_event is not None and cancel_event.is_set():
                _terminate_process(process, termination_grace_seconds)
                stdout_thread.join(timeout=termination_grace_seconds)
                while not stdout_lines.empty():
                    _consume_packet(stdout_lines.get_nowait(), progress_callback, state)
                raise IsolatedTaskCancelled('task cancelled by caller')
            try:
                line = stdout_lines.get(timeout=0.1)
            except queue.Empty:
                if process.poll() is not None and stdout_done.is_set():
                    break
                continue
            _consume_packet(line, progress_callback, state)

        return_code = process.wait()
        while not stdout_lines.empty():
            _consume_packet(stdout_lines.get_nowait(), progress_callback, state)
        if cancel_event is not None and cancel_event.is_set():
            raise IsolatedTaskCancelled('task cancelled by caller')
        if state.get('error'):
            raise IsolatedTaskExecutionError(state['error'])
        if state.get('result') is None:
            detail = f'isolated worker exited with status {return_code}'
            if stderr_tail:
                detail += '; no structured result was returned'
            raise IsolatedTaskExecutionError(detail)
        result_type = AgentEvaluationResult if task_type == 'agent' else PerformanceTestResult
        return result_type.model_validate(state['result'])
    except (BrokenPipeError, OSError) as exc:
        raise IsolatedTaskExecutionError(f'isolated worker IPC failed: {exc}') from exc
    finally:
        if process.poll() is None:
            _terminate_process(process, termination_grace_seconds)
        stdout_thread.join(timeout=termination_grace_seconds)
        stderr_thread.join(timeout=termination_grace_seconds)
