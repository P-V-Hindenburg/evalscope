import threading

from evalscope.agent_api import EvaluationRequest, ModelTarget
from evalscope.agent_api.execution import IsolatedTaskCancelled
from evalscope.agent_api.jobs import EvaluationJobManager
from evalscope.agent_api.schemas import (
    AgentBenchmarkError,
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
    manager = EvaluationJobManager(max_workers=1, isolate_simple_tasks=False)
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
    manager = EvaluationJobManager(max_workers=1, isolate_simple_tasks=False)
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
        lambda submitted, _, progress_callback=None: submitted_configs.append(submitted) or expected,
    )

    job_id = manager.submit_task('agent', config, lambda _: 'secret')
    manager._futures[job_id].result(timeout=2)
    job = manager.status(job_id)

    assert job.task_type == 'agent'
    assert job.status == 'completed'
    assert job.result == expected
    assert [state.status for state in job.benchmarks] == ['completed']
    assert job.progress.current == 1
    assert job.progress.total == 1
    assert submitted_configs[0].work_dir == str(tmp_path / 'agent' / job_id)


def test_submit_performance_task_uses_performance_backend(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1, isolate_simple_tasks=False)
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
        summary={'parallel_1_number_2': {'metrics': {'total_requests': 2, 'request_throughput': 2.0}}},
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
    assert job.progress.current == 2
    assert job.progress.total == 2


def test_performance_task_omits_unknown_terminal_counts(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1, isolate_simple_tasks=False)
    config = PerformanceTestConfig(
        target=PerformanceTarget(
            model_id='test-model',
            api_url='https://example.test/v1',
            credential_ref='test-key',
        ),
        number=3,
        parallel=1,
        output_dir=str(tmp_path),
    )
    result = PerformanceTestResult(
        summary={'unstructured': {'metrics': {}}},
        artifacts=PerformanceArtifacts(output_dir=str(tmp_path)),
        provenance=PerformanceProvenance(
            evalscope_version='test',
            model_id=config.target.model_id,
            api_url=config.target.api_url,
            api=config.target.api,
            dataset=config.dataset,
        ),
    )
    monkeypatch.setattr('evalscope.agent_api.jobs.run_performance_test', lambda *_: result)

    job_id = manager.submit_task('performance', config, lambda _: 'secret')
    manager._futures[job_id].result(timeout=2)
    job = manager.status(job_id, refresh=False)

    assert job.status == 'completed'
    assert job.progress.current == 0
    assert job.progress.total is None
    assert job.progress.percent == 0.0


def test_agent_task_tracks_each_benchmark_and_returns_partial_success(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1, isolate_simple_tasks=False)
    config = AgentEvaluationConfig(
        target=_model_target(),
        benchmarks=['general_fc', 'tau2_bench'],
        work_dir=str(tmp_path / 'agent'),
    )

    def fake_run(submitted, _resolver, progress_callback=None) -> AgentEvaluationResult:
        progress_callback({'event': 'plan', 'total_benchmarks': 2})
        first_state = manager.status(next(iter(manager._jobs)), refresh=False)
        assert [state.status for state in first_state.benchmarks] == ['queued', 'queued']

        progress_callback(
            {
                'event': 'benchmark_started',
                'benchmark_id': 'general_fc',
                'benchmark_index': 1,
                'total_benchmarks': 2,
            }
        )
        running_state = manager.status(next(iter(manager._jobs)), refresh=False)
        assert [state.status for state in running_state.benchmarks] == ['running', 'queued']

        error = {'error_type': 'RuntimeError', 'message': 'general_fc failed'}
        progress_callback(
            {
                'event': 'benchmark_failed',
                'benchmark_id': 'general_fc',
                'benchmark_index': 1,
                'total_benchmarks': 2,
                'error': error,
            }
        )
        progress_callback(
            {
                'event': 'benchmark_started',
                'benchmark_id': 'tau2_bench',
                'benchmark_index': 2,
                'total_benchmarks': 2,
            }
        )
        progress_callback(
            {
                'event': 'benchmark_completed',
                'benchmark_id': 'tau2_bench',
                'benchmark_index': 2,
                'total_benchmarks': 2,
            }
        )
        return AgentEvaluationResult(
            status='partial_success',
            summary={'tau2_bench': {'score': 1.0}},
            errors={'general_fc': AgentBenchmarkError(**error)},
            artifacts=AgentEvaluationArtifacts(
                root=submitted.work_dir,
                benchmark_roots={name: f'{submitted.work_dir}/{name}' for name in submitted.benchmarks},
            ),
            provenance=AgentEvaluationProvenance(
                evalscope_version='test',
                model_id=submitted.target.model_id,
                api_url=submitted.target.api_url,
                eval_type=submitted.target.eval_type,
                dataset_hub=submitted.dataset_hub,
                benchmarks=submitted.benchmarks,
            ),
        )

    monkeypatch.setattr('evalscope.agent_api.jobs.run_agent_evaluation', fake_run)

    job_id = manager.submit_task('agent', config, lambda _: 'secret')
    manager._futures[job_id].result(timeout=2)
    job = manager.status(job_id, refresh=False)

    assert job.status == 'partial_success'
    assert [state.status for state in job.benchmarks] == ['failed', 'completed']
    assert all(state.result_available for state in job.benchmarks)
    assert job.progress.current == 2
    assert job.progress.total == 2
    event_types = [event.type for event in manager.events(job_id).events]
    assert event_types.count('benchmark.started') == 2
    assert 'benchmark.failed' in event_types
    assert 'benchmark.completed' in event_types
    assert 'job.partial_success' in event_types


def test_simple_task_failure_sets_failed_status(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1, isolate_simple_tasks=False)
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
    manager = EvaluationJobManager(max_workers=1, isolate_simple_tasks=False)
    config = EvaluationRequest(target=_model_target(), benchmarks=['gsm8k'])

    try:
        manager.submit_task('agent', config, lambda _: 'secret')
    except TypeError as exc:
        assert str(exc) == 'agent tasks require AgentEvaluationConfig'
    else:
        raise AssertionError('expected a task/config type mismatch')


def test_running_agent_cancellation_preserves_completed_benchmark(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1)
    started = threading.Event()
    release = threading.Event()
    config = AgentEvaluationConfig(
        target=_model_target(),
        benchmarks=['general_fc', 'tau2_bench'],
        work_dir=str(tmp_path / 'agent'),
    )

    def fake_isolated(task_type, submitted, resolver, *, progress_callback, cancel_event):
        assert task_type == 'agent'
        assert resolver('test-key') == 'secret'
        progress_callback({'event': 'plan', 'total_benchmarks': 2})
        progress_callback(
            {
                'event': 'benchmark_started',
                'benchmark_id': 'general_fc',
                'benchmark_index': 1,
                'total_benchmarks': 2,
            }
        )
        progress_callback(
            {
                'event': 'benchmark_completed',
                'benchmark_id': 'general_fc',
                'benchmark_index': 1,
                'total_benchmarks': 2,
                'result': {'summary': {'score': 1.0}},
            }
        )
        progress_callback(
            {
                'event': 'benchmark_started',
                'benchmark_id': 'tau2_bench',
                'benchmark_index': 2,
                'total_benchmarks': 2,
            }
        )
        started.set()
        assert cancel_event.wait(timeout=2)
        assert release.wait(timeout=2)
        raise IsolatedTaskCancelled('cancelled')

    monkeypatch.setattr('evalscope.agent_api.jobs.run_isolated_task', fake_isolated)
    job_id = manager.submit_task('agent', config, lambda _: 'secret')
    assert started.wait(timeout=2)

    assert manager.cancel(job_id) is True
    assert manager.status(job_id, refresh=False).status == 'cancellation_requested'
    assert manager.cancel(job_id) is True
    release.set()
    manager._futures[job_id].result(timeout=2)

    job = manager.status(job_id, refresh=False)
    assert job.status == 'cancelled'
    assert [state.status for state in job.benchmarks] == ['completed', 'cancelled']
    assert job.result is not None
    assert job.result.status == 'cancelled'
    assert job.result.summary == {'general_fc': {'score': 1.0}}
    assert job.progress.current == 1
    assert job.progress.total == 2
    assert job.progress.percent == 50.0


def test_running_performance_cancellation_returns_partial_result(monkeypatch, tmp_path) -> None:
    manager = EvaluationJobManager(max_workers=1)
    started = threading.Event()
    config = PerformanceTestConfig(
        target=PerformanceTarget(
            model_id='test-model',
            api_url='https://example.test/v1',
            credential_ref='test-key',
        ),
        number=10,
        parallel=1,
        output_dir=str(tmp_path / 'performance'),
    )

    def fake_isolated(task_type, submitted, resolver, *, progress_callback=None, cancel_event):
        assert task_type == 'performance'
        started.set()
        assert cancel_event.wait(timeout=2)
        raise IsolatedTaskCancelled('cancelled')

    monkeypatch.setattr('evalscope.agent_api.jobs.run_isolated_task', fake_isolated)
    job_id = manager.submit_task('performance', config, lambda _: 'secret')
    assert started.wait(timeout=2)

    assert manager.cancel(job_id) is True
    manager._futures[job_id].result(timeout=2)

    job = manager.status(job_id, refresh=False)
    assert job.status == 'cancelled'
    assert job.result is not None
    assert job.result.status == 'cancelled'
    assert job.result.metrics_partial is True
    assert job.progress.current == 0
    assert job.progress.total == 10
