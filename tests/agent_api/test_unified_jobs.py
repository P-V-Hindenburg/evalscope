from evalscope.agent_api import EvaluationRequest, ModelTarget
from evalscope.agent_api.jobs import EvaluationJobManager
from evalscope.agent_api.schemas import (
    AgentEvaluationArtifacts,
    AgentEvaluationConfig,
    AgentEvaluationProvenance,
    AgentEvaluationResult,
    PerformanceArtifacts,
    PerformanceProvenance,
    PerformanceTarget,
    PerformanceTestConfig,
    PerformanceTestResult,
)


def _model_target() -> ModelTarget:
    return ModelTarget(
        model_id='test-model',
        api_url='https://example.test/v1',
        credential_ref='test-key',
    )


def test_submit_keeps_capability_compatibility(monkeypatch) -> None:
    manager = EvaluationJobManager(max_workers=1)
    request = EvaluationRequest(target=_model_target(), benchmarks=['gsm8k'])
    captured = {}

    def fake_run(job_id, submitted, resolver):
        captured['job_id'] = job_id
        captured['request'] = submitted
        captured['secret'] = resolver('test-key')

    monkeypatch.setattr(manager, '_run', fake_run)

    job_id = manager.submit(request, lambda _: 'secret')
    manager._futures[job_id].result(timeout=2)

    assert job_id.startswith('eval_')
    assert manager.status(job_id, refresh=False).task_type == 'capability'
    assert captured == {'job_id': job_id, 'request': request, 'secret': 'secret'}


def test_submit_agent_task_uses_agent_backend(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1)
    config = AgentEvaluationConfig(
        target=_model_target(),
        benchmarks=['tau2_bench'],
        work_dir=str(tmp_path / 'agent'),
    )
    expected = AgentEvaluationResult(
        summary={'tau2_bench': {'score': 1.0}},
        artifacts=AgentEvaluationArtifacts(root=config.work_dir, benchmark_roots={'tau2_bench': config.work_dir}),
        provenance=AgentEvaluationProvenance(
            evalscope_version='test',
            model_id=config.target.model_id,
            api_url=config.target.api_url,
            eval_type=config.target.eval_type,
            dataset_hub=config.dataset_hub,
            benchmarks=config.benchmarks,
        ),
    )

    submitted_configs = []
    monkeypatch.setattr(
        'evalscope.agent_api.jobs.run_agent_evaluation',
        lambda submitted, _: submitted_configs.append(submitted) or expected,
    )

    job_id = manager.submit_task('agent', config, lambda _: 'secret')
    manager._futures[job_id].result(timeout=2)
    job = manager.status(job_id)

    assert job.task_type == 'agent'
    assert job.status == 'completed'
    assert job.result == expected
    assert [state.status for state in job.benchmarks] == ['completed']
    assert submitted_configs[0].work_dir == str(tmp_path / 'agent' / job_id)


def test_submit_performance_task_uses_performance_backend(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1)
    config = PerformanceTestConfig(
        target=PerformanceTarget(
            model_id='test-model',
            api_url='https://example.test/v1',
            credential_ref='test-key',
        ),
        number=2,
        parallel=1,
        output_dir=str(tmp_path / 'performance'),
    )
    expected = PerformanceTestResult(
        summary={'throughput': 2.0},
        artifacts=PerformanceArtifacts(output_dir=config.output_dir),
        provenance=PerformanceProvenance(
            evalscope_version='test',
            model_id=config.target.model_id,
            api_url=config.target.api_url,
            api=config.target.api,
            dataset=config.dataset,
        ),
    )

    submitted_configs = []
    monkeypatch.setattr(
        'evalscope.agent_api.jobs.run_performance_test',
        lambda submitted, _: submitted_configs.append(submitted) or expected,
    )

    job_id = manager.submit_task('performance', config, lambda _: 'secret')
    manager._futures[job_id].result(timeout=2)
    job = manager.status(job_id)

    assert job.task_type == 'performance'
    assert job.status == 'completed'
    assert job.result == expected
    assert job.benchmarks == []
    assert submitted_configs[0].output_dir == str(tmp_path / 'performance' / job_id)


def test_simple_task_failure_sets_failed_status(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1)
    config = PerformanceTestConfig(
        target=PerformanceTarget(
            model_id='test-model',
            api_url='https://example.test/v1',
            credential_ref='test-key',
        ),
        number=1,
        parallel=1,
        output_dir=str(tmp_path),
    )

    def fail(_config, _resolver):
        raise RuntimeError('performance failed')

    monkeypatch.setattr('evalscope.agent_api.jobs.run_performance_test', fail)

    job_id = manager.submit_task('performance', config, lambda _: 'secret')
    manager._futures[job_id].result(timeout=2)
    job = manager.status(job_id)

    assert job.status == 'failed'
    assert job.message == 'performance failed'


def test_submit_task_rejects_config_type_mismatch() -> None:
    manager = EvaluationJobManager(max_workers=1)
    config = EvaluationRequest(target=_model_target(), benchmarks=['gsm8k'])

    try:
        manager.submit_task('agent', config, lambda _: 'secret')
    except TypeError as exc:
        assert str(exc) == 'agent tasks require AgentEvaluationConfig'
    else:
        raise AssertionError('expected a task/config type mismatch')
