import pytest
from pydantic import TypeAdapter, ValidationError

from evalscope.agent_api.service.schemas import (
    AgentJobRequest,
    CapabilityJobRequest,
    JobRequest,
    PerformanceJobRequest,
)

_ADAPTER = TypeAdapter(JobRequest)


def _target() -> dict:
    return {
        'model_id': 'test-model',
        'api_url': 'https://example.test/v1',
        'credential_ref': 'test-key',
    }


@pytest.mark.parametrize(
    ('payload', 'expected_type'),
    [
        (
            {'task_type': 'capability', 'config': {'target': _target(), 'benchmarks': ['gsm8k']}},
            CapabilityJobRequest,
        ),
        (
            {'task_type': 'agent', 'config': {'target': _target(), 'benchmarks': ['tau2_bench']}},
            AgentJobRequest,
        ),
        (
            {
                'task_type': 'performance',
                'config': {'target': _target(), 'number': 2, 'parallel': 1},
            },
            PerformanceJobRequest,
        ),
    ],
)
def test_job_request_uses_task_type_discriminator(payload: dict, expected_type: type) -> None:
    request = _ADAPTER.validate_python(payload)

    assert isinstance(request, expected_type)


@pytest.mark.parametrize(
    'payload',
    [
        {'task_type': 'unknown', 'config': {}},
        {'task_type': 'agent', 'config': {'target': _target(), 'number': 2, 'parallel': 1}},
        {
            'task_type': 'performance',
            'config': {'target': _target(), 'benchmarks': ['tau2_bench']},
        },
    ],
)
def test_job_request_rejects_unknown_or_mismatched_configs(payload: dict) -> None:
    with pytest.raises(ValidationError):
        _ADAPTER.validate_python(payload)


@pytest.mark.parametrize(
    'task_type, unsafe_field',
    [
        ('agent', {'work_dir': '/tmp/client-controlled'}),
        ('agent', {'use_cache': '/tmp/client-controlled'}),
        ('performance', {'output_dir': '/tmp/client-controlled'}),
        ('performance', {'dataset_path': '/tmp/client-controlled.jsonl'}),
    ],
)
def test_job_request_rejects_server_owned_paths(task_type: str, unsafe_field: dict) -> None:
    config = {'target': _target(), **unsafe_field}
    if task_type == 'agent':
        config['benchmarks'] = ['tau2_bench']

    with pytest.raises(ValidationError):
        _ADAPTER.validate_python({'task_type': task_type, 'config': config})


def test_safe_configs_accept_server_owned_output_paths_during_conversion() -> None:
    agent = _ADAPTER.validate_python(
        {'task_type': 'agent', 'config': {'target': _target(), 'benchmarks': ['tau2_bench']}}
    )
    performance = _ADAPTER.validate_python(
        {'task_type': 'performance', 'config': {'target': _target(), 'number': 2, 'parallel': 1}}
    )

    assert agent.config.to_domain(work_dir='/srv/eval/agent-job').work_dir == '/srv/eval/agent-job'
    assert performance.config.to_domain(output_dir='/srv/eval/perf-job').output_dir == '/srv/eval/perf-job'
