import threading
import time
from concurrent.futures import Future
from pathlib import Path

from evalscope.agent_api.contracts import (
    BenchmarkResult,
    EvaluationRequest,
    EvaluationResult,
    ModelTarget,
    SampleSummary,
)
from evalscope.agent_api.jobs import EvaluationJobManager
from evalscope.agent_api.schemas import PerformanceTarget, PerformanceTestConfig


def _target():
    return ModelTarget(
        model_id='model', api_url='https://example.test/v1', credential_ref='key'
    )


def _disable(manager, monkeypatch):
    pending = Future()
    monkeypatch.setattr(manager._executor, 'submit', lambda *args, **kwargs: pending)


def test_capability_recovery_only_schedules_unfinished_benchmarks(tmp_path, monkeypatch):
    manager = EvaluationJobManager()
    _disable(manager, monkeypatch)
    config = EvaluationRequest(
        target=_target(), benchmarks=['gsm8k', 'hellaswag'], work_dir=str(tmp_path)
    )
    job_id = manager.submit(config, lambda _: 'secret')
    manager._update_benchmark(job_id, 'gsm8k', status='completed', result_available=True)

    recovered = manager._recovery_config(job_id, 'capability', manager._requests[job_id])

    assert recovered.benchmarks == ['hellaswag']


def test_capability_recovery_merges_saved_and_new_results(tmp_path, monkeypatch):
    manager = EvaluationJobManager()
    _disable(manager, monkeypatch)
    config = EvaluationRequest(
        target=_target(), benchmarks=['gsm8k', 'hellaswag'], work_dir=str(tmp_path)
    )
    job_id = manager.submit(config, lambda _: 'secret')
    first = BenchmarkResult(
        benchmark_id='gsm8k', model_id='model', status='completed',
        processed_samples=1, succeeded_samples=1, artifact_root=str(tmp_path / 'gsm8k')
    )
    manager._save_unit_result(job_id, 'gsm8k', first.model_dump(mode='json'))
    second = BenchmarkResult(
        benchmark_id='hellaswag', model_id='model', status='completed',
        processed_samples=1, succeeded_samples=1, artifact_root=str(tmp_path / 'hellaswag')
    )
    current = EvaluationResult(
        run_id=job_id, status='completed', benchmarks=[second],
        sample_summary=SampleSummary(), artifacts=[]
    )

    merged = manager._merge_capability_result(job_id, current)

    assert [item.benchmark_id for item in merged.benchmarks] == ['gsm8k', 'hellaswag']
    assert merged.sample_summary.processed == 2


def test_performance_recovery_uses_fresh_attempt_directory(tmp_path, monkeypatch):
    manager = EvaluationJobManager()
    _disable(manager, monkeypatch)
    config = PerformanceTestConfig(
        target=PerformanceTarget(model_id='model', api_url='https://example.test/v1', credential_ref='key'), dataset='dummy', output_dir=str(tmp_path), number=1
    )
    job_id = manager.submit_task('performance', config, lambda _: 'secret')
    manager._update(job_id, attempt=2)

    recovered = manager._recovery_config(job_id, 'performance', manager._requests[job_id])

    assert Path(recovered.output_dir).name == 'attempt-2'


def test_restart_recovers_only_unfinished_unit_with_same_job_id(tmp_path, monkeypatch):
    database = tmp_path / 'jobs.sqlite3'
    first_manager = EvaluationJobManager(store_path=str(database))
    _disable(first_manager, monkeypatch)
    config = EvaluationRequest(
        target=_target(), benchmarks=['gsm8k', 'hellaswag'], work_dir=str(tmp_path / 'out')
    )
    job_id = first_manager.submit(config, lambda _: 'secret')
    first = BenchmarkResult(
        benchmark_id='gsm8k', model_id='model', status='completed',
        processed_samples=1, succeeded_samples=1, artifact_root=str(tmp_path / 'gsm8k')
    )
    first_manager._save_unit_result(job_id, 'gsm8k', first.model_dump(mode='json'))
    first_manager._update_benchmark(
        job_id, 'gsm8k', status='completed', result_available=True
    )
    first_manager._update_benchmark(job_id, 'hellaswag', status='running')
    first_manager._update(job_id, status='running_model')

    restored = EvaluationJobManager(store_path=str(database), heartbeat_interval_seconds=0.01)
    monkeypatch.setattr(restored, '_wait_for_recovery_endpoint', lambda *args: True)
    submitted = []

    def fake_run(request, _resolver, **kwargs):
        submitted.append(list(request.benchmarks))
        second = BenchmarkResult(
            benchmark_id='hellaswag', model_id='model', status='completed',
            processed_samples=1, succeeded_samples=1, artifact_root=str(tmp_path / 'hellaswag')
        )
        kwargs['progress_callback']({
            'event': 'benchmark_completed', 'benchmark_id': 'hellaswag',
            'current': 1, 'total': 1, 'percent': 100.0,
            'result': second.model_dump(mode='json')
        })
        return EvaluationResult(
            run_id=job_id, status='completed', benchmarks=[second],
            sample_summary=SampleSummary(processed=1, successful=1), artifacts=[]
        )

    monkeypatch.setattr('evalscope.agent_api.jobs.run_evaluation', fake_run)
    restored.recover_pending(lambda _: 'secret')
    restored._futures[job_id].result(timeout=2)
    job = restored.status(job_id, refresh=False)

    assert job.job_id == job_id
    assert submitted == [['hellaswag']]
    assert job.status == 'completed'
    assert job.message is None
    assert job.attempt == 1
    assert [item.benchmark_id for item in job.result.benchmarks] == ['gsm8k', 'hellaswag']
    sequences = [event.sequence for event in restored.events(job_id, limit=100).events]
    assert sequences == list(range(1, len(sequences) + 1))


def test_two_recovery_managers_keep_a_single_executor(tmp_path, monkeypatch):
    database = tmp_path / 'jobs.sqlite3'
    initial = EvaluationJobManager(store_path=str(database))
    _disable(initial, monkeypatch)
    config = EvaluationRequest(
        target=_target(), benchmarks=['gsm8k'], work_dir=str(tmp_path / 'out')
    )
    job_id = initial.submit(config, lambda _: 'secret')
    initial._update_benchmark(job_id, 'gsm8k', status='running')
    initial._update(job_id, status='running_model')

    first = EvaluationJobManager(
        store_path=str(database), lease_ttl_seconds=1.0, heartbeat_interval_seconds=0.01
    )
    second = EvaluationJobManager(
        store_path=str(database), lease_ttl_seconds=1.0, heartbeat_interval_seconds=0.01
    )
    monkeypatch.setattr(first, '_wait_for_recovery_endpoint', lambda *args: True)
    monkeypatch.setattr(second, '_wait_for_recovery_endpoint', lambda *args: True)
    calls = 0
    calls_lock = threading.Lock()

    def fake_run(request, _resolver, **kwargs):
        nonlocal calls
        with calls_lock:
            calls += 1
        time.sleep(0.1)
        item = BenchmarkResult(
            benchmark_id='gsm8k', model_id='model', status='completed',
            processed_samples=1, succeeded_samples=1, artifact_root=str(tmp_path / 'gsm8k')
        )
        return EvaluationResult(
            run_id=job_id, status='completed', benchmarks=[item],
            sample_summary=SampleSummary(processed=1, successful=1), artifacts=[]
        )

    monkeypatch.setattr('evalscope.agent_api.jobs.run_evaluation', fake_run)
    first.recover_pending(lambda _: 'secret')
    second.recover_pending(lambda _: 'secret')
    first._futures[job_id].result(timeout=3)
    second._futures[job_id].result(timeout=3)

    assert calls == 1
    assert first.status(job_id, refresh=False).status == 'completed'
    assert second.status(job_id, refresh=False).status == 'completed'
