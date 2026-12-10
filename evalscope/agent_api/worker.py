"""Private subprocess entry point for cancellable Agent and Performance tasks."""

import json
import sys
from typing import Any

from .backends import run_agent_evaluation, run_performance_test
from .execution import _IPC_PREFIX
from .schemas import AgentEvaluationConfig, PerformanceTestConfig


def _send(packet: dict[str, Any]) -> None:
    sys.stdout.write(f'{_IPC_PREFIX}{json.dumps(packet, ensure_ascii=False)}\n')
    sys.stdout.flush()


def main() -> int:
    """Read one task from stdin and publish structured progress and result packets."""

    payload = json.loads(sys.stdin.read())
    task_type = payload['task_type']
    credential = payload['credential']
    try:
        if task_type == 'agent':
            config = AgentEvaluationConfig.model_validate(payload['config'])
            result = run_agent_evaluation(
                config,
                lambda _: credential,
                progress_callback=lambda event: _send({'type': 'progress', 'event': event}),
            )
        elif task_type == 'performance':
            config = PerformanceTestConfig.model_validate(payload['config'])
            result = run_performance_test(config, lambda _: credential)
        else:
            raise ValueError(f'unsupported isolated task type: {task_type}')
    except Exception as exc:
        message = str(exc).replace(credential, '**********') if credential else str(exc)
        _send({'type': 'error', 'error_type': type(exc).__name__, 'message': message})
        return 1
    _send({'type': 'result', 'result': result.model_dump(mode='json')})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
