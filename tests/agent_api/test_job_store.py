import os
import sqlite3
from concurrent.futures import Future

from fastapi.testclient import TestClient

from evalscope.agent_api import EvaluationRequest, ModelTarget
from evalscope.agent_api.contracts import EvaluationResult, SampleSummary
from evalscope.agent_api.jobs import EvaluationJobManager
from evalscope.agent_api.service.app import create_app
from evalscope.agent_api.service.settings import ServiceSettings
from evalscope.agent_api.store import JobStore


def _request(tmp_path, benchmarks=None):
    return EvaluationRequest(
        target=ModelTarget(
            model_id='test-model',
            api_url='https://example.test/v1',
            credential_ref='model-key',
        ),
        benchmarks=benchmarks or ['gsm8k'],
        work_dir=str(tmp_path / 'outputs'),
    )


def _disable_execution(manager, monkeypatch):
    pending = Future()
    monkeypatch.setattr(manager._executor, 'submit', lambda *args, **kwargs: pending)
    return pending


def test_manager_restores_status_result_request_and_events(tmp_path, monkeypatch):
    database = tmp_path / 'state' / 'jobs.sqlite3'
    manager = EvaluationJobManager(store_path=str(database))
    _disable_execution(manager, monkeypatch)

    job_id = manager.submit(_request(tmp_path), lambda _: 'resolved-secret')
    result = EvaluationResult(
        run_id=job_id,
        status='completed',
        benchmarks=[],
        sample_summary=SampleSummary(planned=1, processed=1, successful=1, scored=1),
        artifacts=[],
    )
    manager._update_benchmark(
        job_id,
        'gsm8k',
        status='completed',
        current=1,
        total=1,
        percent=100.0,
        result_available=True,
    )
    manager._update(job_id, status='completed', result=result)

    restored = EvaluationJobManager(store_path=str(database))
    job = restored.status(job_id, refresh=False)

    assert job.status == 'completed'
    assert job.result == result
    assert job.benchmarks[0].status == 'completed'
    assert restored._requests[job_id].target.credential_ref == 'model-key'
    assert restored.events(job_id).events[0].type == 'job.queued'
    assert job_id not in restored._futures

    database_text = database.read_bytes()
    assert b'resolved-secret' not in database_text


def test_cancel_intent_survives_manager_restart(tmp_path, monkeypatch):
    database = tmp_path / 'jobs.sqlite3'
    manager = EvaluationJobManager(store_path=str(database))
    _disable_execution(manager, monkeypatch)
    job_id = manager.submit(_request(tmp_path, ['gsm8k', 'hellaswag']), lambda _: 'secret')

    assert manager.cancel(job_id, benchmarks=['hellaswag'])
    assert manager.cancel(job_id)

    restored = EvaluationJobManager(store_path=str(database))
    assert restored._cancel_events[job_id].is_set()
    assert restored._benchmark_cancel_events[job_id]['hellaswag'].is_set()
    assert not restored._benchmark_cancel_events[job_id]['gsm8k'].is_set()
    assert restored.status(job_id, refresh=False).status == 'cancellation_requested'


def test_job_store_uses_wal_and_private_permissions(tmp_path):
    database = tmp_path / 'private' / 'jobs.sqlite3'
    JobStore(str(database))

    with sqlite3.connect(database) as connection:
        assert connection.execute('PRAGMA journal_mode').fetchone()[0] == 'wal'
        assert connection.execute('PRAGMA user_version').fetchone()[0] == JobStore.SCHEMA_VERSION

    assert os.stat(database).st_mode & 0o777 == 0o600


def test_service_settings_reads_job_database_path(monkeypatch, tmp_path):
    database = tmp_path / 'jobs.sqlite3'
    monkeypatch.setenv('EVALSCOPE_JOB_DB_PATH', str(database))

    assert ServiceSettings.from_environment().job_db_path == str(database)


def test_http_status_survives_application_recreation(tmp_path, monkeypatch):
    database = tmp_path / 'jobs.sqlite3'
    manager = EvaluationJobManager(store_path=str(database))
    _disable_execution(manager, monkeypatch)
    job_id = manager.submit(_request(tmp_path), lambda _: 'secret')
    manager._update(job_id, status='failed', message='test terminal state')

    settings = ServiceSettings(
        service_token='service-secret',
        allowed_endpoint_hosts=frozenset({'example.test'}),
        job_db_path=str(database),
    )
    recreated_app = create_app(settings=settings, credential_resolver=lambda _: 'secret')
    response = TestClient(recreated_app).get(
        f'/v1/jobs/{job_id}',
        headers={'Authorization': 'Bearer service-secret'},
    )

    assert response.status_code == 200
    assert response.json()['job_id'] == job_id
    assert response.json()['status'] == 'failed'

    recreated_manager = EvaluationJobManager(store_path=str(database))
    assert not recreated_manager.cancel(job_id)
    assert recreated_manager.status(job_id, refresh=False).status == 'failed'
