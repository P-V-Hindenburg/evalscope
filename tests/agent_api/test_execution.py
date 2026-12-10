import subprocess
import sys
import threading

import pytest

from evalscope.agent_api import ModelTarget
from evalscope.agent_api.execution import IsolatedTaskCancelled, _terminate_process, run_isolated_task
from evalscope.agent_api.schemas import AgentEvaluationConfig


def test_isolated_task_stops_when_cancelled(monkeypatch, tmp_path) -> None:
    config = AgentEvaluationConfig(
        target=ModelTarget(
            model_id='test-model',
            api_url='https://example.test/v1',
            credential_ref='test-key',
        ),
        benchmarks=['general_fc'],
        work_dir=str(tmp_path),
    )
    cancel_event = threading.Event()
    cancel_event.set()
    monkeypatch.setattr(
        'evalscope.agent_api.execution._worker_command',
        lambda: [sys.executable, '-c', 'import time; time.sleep(30)'],
    )

    with pytest.raises(IsolatedTaskCancelled):
        run_isolated_task('agent', config, lambda _: 'secret', cancel_event=cancel_event)


def test_terminate_process_escalates_after_grace_period(monkeypatch) -> None:
    class FakeProcess:
        pid = 123

        def __init__(self):
            self.terminated = False
            self.killed = False
            self.wait_count = 0

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True

        def wait(self, timeout):
            self.wait_count += 1
            if self.wait_count == 1:
                raise subprocess.TimeoutExpired('worker', timeout)
            return -1

    process = FakeProcess()
    monkeypatch.setattr('evalscope.agent_api.execution.os.name', 'nt')

    _terminate_process(process, grace_seconds=0.01)

    assert process.terminated is True
    assert process.killed is True
    assert process.wait_count == 2
