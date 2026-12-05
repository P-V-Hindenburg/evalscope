import os
import sqlite3
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from evalscope.agent_api import EvaluationRequest, ModelTarget
from evalscope.agent_api.contracts import EvaluationResult, SampleSummary
from evalscope.agent_api.jobs import EvaluationJobManager
from evalscope.agent_api.service.app import create_app
from evalscope.agent_api.service.settings import ServiceSettings
from evalscope.agent_api.store import IdempotencyConflictError, JobStore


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


def test_job_store_upgrades_schema_v1_without_dropping_jobs(tmp_path):
    database = tmp_path / 'jobs.sqlite3'
    with sqlite3.connect(database) as connection:
        connection.executescript(
            """
            CREATE TABLE jobs (
                job_id TEXT PRIMARY KEY,
                task_type TEXT NOT NULL,
                request_json TEXT NOT NULL,
                job_json TEXT NOT NULL,
                run_root TEXT NOT NULL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );
            CREATE TABLE job_units (
                job_id TEXT NOT NULL,
                benchmark_id TEXT NOT NULL,
                state_json TEXT NOT NULL,
                cancel_requested INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (job_id, benchmark_id)
            );
            PRAGMA user_version = 1;
            """
        )
        connection.execute(
            """
            INSERT INTO jobs VALUES (
                'existing-job', 'capability', '{}', '{}', '/tmp/run', 0,
                '2026-12-05T00:00:00Z', '2026-12-05T00:00:00Z'
            )
            """
        )

    JobStore(str(database))

    with sqlite3.connect(database) as connection:
        assert connection.execute('PRAGMA user_version').fetchone()[0] == 4
        assert connection.execute('SELECT job_id FROM jobs').fetchone()[0] == 'existing-job'
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert 'idempotency_keys' in tables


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


def test_idempotent_submission_reuses_job_and_rejects_different_request(tmp_path, monkeypatch):
    database = tmp_path / 'jobs.sqlite3'
    manager = EvaluationJobManager(store_path=str(database))
    submitted = []
    monkeypatch.setattr(manager._executor, 'submit', lambda *args, **kwargs: submitted.append(args) or Future())
    request = _request(tmp_path)

    first_job_id, first_replayed = manager.submit_task_idempotent(
        'capability', request, lambda _: 'secret', idempotency_key='request-001'
    )
    second_job_id, second_replayed = manager.submit_task_idempotent(
        'capability', request, lambda _: 'secret', idempotency_key='request-001'
    )

    assert first_job_id == second_job_id
    assert not first_replayed
    assert second_replayed
    assert len(submitted) == 1
    assert manager.find_by_idempotency_key('request-001') == first_job_id

    restored = EvaluationJobManager(store_path=str(database))
    restored_job_id, restored_replayed = restored.submit_task_idempotent(
        'capability', request, lambda _: 'secret', idempotency_key='request-001'
    )
    assert restored_job_id == first_job_id
    assert restored_replayed
    assert restored_job_id not in restored._futures

    different = request.model_copy(update={'benchmarks': ['hellaswag']})
    with pytest.raises(IdempotencyConflictError):
        manager.submit_task_idempotent(
            'capability', different, lambda _: 'secret', idempotency_key='request-001'
        )


def test_concurrent_idempotent_retries_start_only_one_task(tmp_path, monkeypatch):
    manager = EvaluationJobManager(store_path=str(tmp_path / 'jobs.sqlite3'))
    submitted = []
    submitted_lock = threading.Lock()

    def fake_submit(*args, **kwargs):
        with submitted_lock:
            submitted.append(args)
        return Future()

    monkeypatch.setattr(manager._executor, 'submit', fake_submit)
    request = _request(tmp_path)

    def retry():
        return manager.submit_task_idempotent(
            'capability', request, lambda _: 'secret', idempotency_key='concurrent-001'
        )[0]

    with ThreadPoolExecutor(max_workers=8) as executor:
        job_ids = list(executor.map(lambda _: retry(), range(16)))

    assert len(set(job_ids)) == 1
    assert len(submitted) == 1


def test_http_idempotency_replay_conflict_and_lookup(tmp_path, monkeypatch):
    database = tmp_path / 'jobs.sqlite3'
    manager = EvaluationJobManager(store_path=str(database))
    _disable_execution(manager, monkeypatch)
    settings = ServiceSettings(
        service_token='service-secret',
        allowed_endpoint_hosts=frozenset({'example.test'}),
        job_db_path=str(database),
    )
    credential_available = True

    def resolver(_):
        if not credential_available:
            raise AssertionError('idempotent replay must not resolve credentials again')
        return 'secret'

    client = TestClient(create_app(settings=settings, credential_resolver=resolver, job_manager=manager))
    headers = {
        'Authorization': 'Bearer service-secret',
        'Idempotency-Key': 'http-request-001',
    }
    payload = {
        'task_type': 'capability',
        'config': {
            'target': {
                'model_id': 'test-model',
                'api_url': 'https://example.test/v1',
                'credential_ref': 'model-key',
            },
            'benchmarks': ['gsm8k'],
            'limit_per_subset': 1,
        },
    }

    first = client.post('/v1/jobs', headers=headers, json=payload)
    credential_available = False
    replay = client.post('/v1/jobs', headers=headers, json=payload)
    lookup = client.get(
        '/v1/jobs/by-idempotency-key/http-request-001',
        headers={'Authorization': 'Bearer service-secret'},
    )
    conflicting_payload = {
        **payload,
        'config': {**payload['config'], 'limit_per_subset': 2},
    }
    conflict = client.post('/v1/jobs', headers=headers, json=conflicting_payload)

    assert first.status_code == 202
    assert replay.status_code == 202
    assert replay.headers['Idempotent-Replayed'] == 'true'
    assert replay.json()['job_id'] == first.json()['job_id']
    assert lookup.status_code == 200
    assert lookup.json()['job_id'] == first.json()['job_id']
    assert conflict.status_code == 409
    assert conflict.json()['error']['code'] == 'IDEMPOTENCY_KEY_REUSED'



def _store_payload(job_id):
    timestamp = '2026-12-05T00:00:00+00:00'
    return {
        'job_id': job_id, 'task_type': 'capability', 'status': 'queued',
        'created_at': timestamp, 'updated_at': timestamp,
        'progress': {'stage': 'queued'},
        'benchmarks': [{'benchmark_id': 'gsm8k', 'status': 'queued'}],
        'result': None, 'message': None, 'attempt': 0,
        'recovery_reason': None, 'recovery_supported': False,
    }

def test_job_store_lease_is_exclusive_and_attempts_are_durable(tmp_path):
    import time

    store = JobStore(str(tmp_path / 'jobs.sqlite3'))
    job = _store_payload('lease-job')
    store.create_job(job=job, request=_request(tmp_path).model_dump(mode='json'), run_root=str(tmp_path / 'run'))

    assert store.acquire_lease('lease-job', 'owner-a', 0.05) is True
    assert store.acquire_lease('lease-job', 'owner-b', 0.05) is False
    attempt = store.start_attempt('lease-job', 'owner-a', job['created_at'])
    assert attempt == 1
    assert store.heartbeat_attempt('lease-job', attempt, 'owner-a') is True
    time.sleep(0.06)
    assert store.acquire_lease('lease-job', 'owner-b', 1.0) is True
    store.finish_attempt('lease-job', attempt, 'owner-a', 'interrupted', job['updated_at'], 'LEASE_EXPIRED')
    store.release_lease('lease-job', 'owner-b')


def test_job_store_persists_unit_results(tmp_path):
    store = JobStore(str(tmp_path / 'jobs.sqlite3'))
    job = _store_payload('unit-job')
    store.create_job(job=job, request=_request(tmp_path).model_dump(mode='json'), run_root=str(tmp_path / 'run'))
    payload = {'benchmark_id': 'gsm8k', 'status': 'completed'}
    store.save_unit_result('unit-job', 'gsm8k', payload, job['updated_at'])

    assert store.load_unit_results('unit-job') == {'gsm8k': payload}
    assert store.get_record('unit-job')['unit_results'] == {'gsm8k': payload}
