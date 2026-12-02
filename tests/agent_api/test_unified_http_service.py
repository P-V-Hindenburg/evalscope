import importlib
from datetime import datetime, timezone

from fastapi.testclient import TestClient

from evalscope.agent_api import EvaluationRequest
from evalscope.agent_api.events import EventPage, RunEvent
from evalscope.agent_api.jobs import EvaluationJob, JobProgress
from evalscope.agent_api.schemas import (
    AgentEvaluationConfig,
    PerformanceArtifacts,
    PerformanceProvenance,
    PerformanceTestResult,
)
from evalscope.agent_api.service.app import create_app
from evalscope.agent_api.service.settings import ServiceSettings


class UnifiedJobManager:
    def __init__(self) -> None:
        now = datetime.now(timezone.utc)
        self.job = EvaluationJob(
            job_id='job_test',
            task_type='performance',
            status='queued',
            created_at=now,
            updated_at=now,
            progress=JobProgress(),
        )
        self.submitted = None

    def submit_task(self, task_type, config, resolver):
        self.submitted = (task_type, config)
        assert resolver(config.target.credential_ref) == 'secret'
        self.job = self.job.model_copy(update={'task_type': task_type})
        return self.job.job_id

    def status(self, job_id, refresh=True):
        if job_id != self.job.job_id:
            raise KeyError(job_id)
        return self.job

    def cancel(self, job_id, benchmarks=None):
        if job_id != self.job.job_id:
            raise KeyError(job_id)
        self.job = self.job.model_copy(update={'status': 'cancelled'})
        return True

    def events(self, job_id, after_cursor=0, limit=100):
        if job_id != self.job.job_id:
            raise KeyError(job_id)
        events = []
        if after_cursor == 0:
            events = [
                RunEvent(
                    sequence=1,
                    timestamp=datetime.now(timezone.utc),
                    type='job.queued',
                    message='queued',
                )
            ]
        return EventPage(
            job_id=job_id,
            events=events,
            next_cursor=1 if events else after_cursor,
            has_more=False,
        )


def _client(manager: UnifiedJobManager) -> TestClient:
    settings = ServiceSettings(
        service_token='service-secret',
        allowed_endpoint_hosts=frozenset({'example.test'}),
    )
    return TestClient(
        create_app(
            settings=settings,
            credential_resolver=lambda _: 'secret',
            job_manager=manager,
        )
    )


def _headers() -> dict:
    return {'Authorization': 'Bearer service-secret'}


def _target() -> dict:
    return {
        'model_id': 'test-model',
        'api_url': 'https://example.test/v1/chat/completions',
        'credential_ref': 'test-key',
    }


def test_submit_performance_job_uses_unified_manager() -> None:
    manager = UnifiedJobManager()
    response = _client(manager).post(
        '/v1/jobs',
        headers=_headers(),
        json={
            'task_type': 'performance',
            'config': {'target': _target(), 'number': 2, 'parallel': 1},
        },
    )

    assert response.status_code == 202
    assert response.json() == {'job_id': 'job_test', 'task_type': 'performance', 'status': 'queued'}
    assert manager.submitted[0] == 'performance'
    assert manager.submitted[1].number == 2


def test_submit_capability_job_uses_unified_manager() -> None:
    manager = UnifiedJobManager()
    response = _client(manager).post(
        '/v1/jobs',
        headers=_headers(),
        json={
            'task_type': 'capability',
            'config': {'target': _target(), 'benchmarks': ['gsm8k'], 'limit_per_subset': 1},
        },
    )

    assert response.status_code == 202
    assert response.json()['task_type'] == 'capability'
    assert manager.submitted[0] == 'capability'
    assert isinstance(manager.submitted[1], EvaluationRequest)


def test_submit_agent_job_uses_unified_manager(monkeypatch) -> None:
    manager = UnifiedJobManager()
    app_module = importlib.import_module('evalscope.agent_api.service.app')
    monkeypatch.setattr(app_module, 'validate_agent_evaluation', lambda _: {})

    response = _client(manager).post(
        '/v1/jobs',
        headers=_headers(),
        json={
            'task_type': 'agent',
            'config': {'target': _target(), 'benchmarks': ['tau2_bench'], 'limit_per_subset': 1},
        },
    )

    assert response.status_code == 202
    assert response.json()['task_type'] == 'agent'
    assert manager.submitted[0] == 'agent'
    assert isinstance(manager.submitted[1], AgentEvaluationConfig)


def test_submit_job_reuses_auth_allowlist_and_safe_paths() -> None:
    manager = UnifiedJobManager()
    client = _client(manager)
    payload = {
        'task_type': 'performance',
        'config': {'target': _target(), 'number': 1, 'parallel': 1},
    }

    unauthenticated = client.post('/v1/jobs', json=payload)
    payload['config']['target']['api_url'] = 'https://blocked.test/v1/chat/completions'
    blocked = client.post('/v1/jobs', headers=_headers(), json=payload)
    payload['config']['target']['api_url'] = 'https://example.test/v1/chat/completions'
    payload['config']['output_dir'] = '/tmp/client-controlled'
    unsafe = client.post('/v1/jobs', headers=_headers(), json=payload)

    assert unauthenticated.status_code == 401
    assert blocked.status_code == 400
    assert blocked.json()['error']['code'] == 'ENDPOINT_NOT_ALLOWED'
    assert unsafe.status_code == 422


def test_unified_status_pending_result_events_and_cancel() -> None:
    manager = UnifiedJobManager()
    client = _client(manager)

    status_response = client.get('/v1/jobs/job_test', headers=_headers())
    result_response = client.get('/v1/jobs/job_test/result', headers=_headers())
    events_response = client.get('/v1/jobs/job_test/events', headers=_headers())
    cancel_response = client.delete('/v1/jobs/job_test', headers=_headers())

    assert status_response.status_code == 200
    assert status_response.json()['task_type'] == 'performance'
    assert result_response.status_code == 202
    assert result_response.json()['task_type'] == 'performance'
    assert events_response.json()['events'][0]['type'] == 'job.queued'
    assert cancel_response.status_code == 202
    assert cancel_response.json()['status'] == 'cancelled'


def test_unified_result_returns_backend_result() -> None:
    manager = UnifiedJobManager()
    manager.job = manager.job.model_copy(
        update={
            'status': 'completed',
            'result': PerformanceTestResult(
                summary={'throughput': 3.0},
                artifacts=PerformanceArtifacts(output_dir='outputs/performance/job_test'),
                provenance=PerformanceProvenance(
                    evalscope_version='test',
                    model_id='test-model',
                    api_url='https://example.test/v1/chat/completions',
                    api='openai',
                    dataset='openqa',
                ),
            ),
        }
    )

    response = _client(manager).get('/v1/jobs/job_test/result', headers=_headers())

    assert response.status_code == 200
    assert response.json()['task_type'] == 'performance'
    assert response.json()['summary']['throughput'] == 3.0


def test_unified_routes_return_structured_unknown_job_errors() -> None:
    response = _client(UnifiedJobManager()).get('/v1/jobs/missing', headers=_headers())

    assert response.status_code == 404
    assert response.json()['error']['code'] == 'JOB_NOT_FOUND'


def test_running_simple_job_reports_cancellation_limit() -> None:
    manager = UnifiedJobManager()
    manager.job = manager.job.model_copy(update={'status': 'running_model'})
    manager.cancel = lambda job_id, benchmarks=None: False

    response = _client(manager).delete('/v1/jobs/job_test', headers=_headers())

    assert response.status_code == 409
    assert response.json()['error']['code'] == 'JOB_CANCELLATION_NOT_AVAILABLE'


def test_performance_dependency_failure_is_rejected_before_queueing(monkeypatch) -> None:
    manager = UnifiedJobManager()
    app_module = importlib.import_module('evalscope.agent_api.service.app')
    dependency_error = importlib.import_module(
        'evalscope.agent_api.backends'
    ).PerformanceDependencyError
    monkeypatch.setattr(
        app_module,
        'validate_performance_dependencies',
        lambda: (_ for _ in ()).throw(
            dependency_error('missing Performance dependencies: sse_starlette')
        ),
    )
    response = _client(manager).post(
        '/v1/jobs',
        headers=_headers(),
        json={
            'task_type': 'performance',
            'config': {'target': _target(), 'number': 1, 'parallel': 1},
        },
    )
    assert response.status_code == 503
    assert response.json()['error']['code'] == 'PERFORMANCE_DEPENDENCY_UNAVAILABLE'
    assert manager.submitted is None
