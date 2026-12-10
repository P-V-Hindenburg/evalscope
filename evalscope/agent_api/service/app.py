"""FastAPI application exposing the agent-facing evaluation API."""

import subprocess
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi import Path as ApiPath
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from evalscope.version import __version__

from ..adapter import EvaluationValidationError, resolve_credentials, validate_evaluation
from ..backends import (
    AgentEvaluationValidationError,
    PerformanceDependencyError,
    build_performance_arguments,
    missing_performance_dependencies,
    validate_agent_evaluation,
    validate_performance_dependencies,
)
from ..catalog import BenchmarkNotFoundError, get_benchmark, list_benchmarks
from ..contracts import BenchmarkInfo, EvaluationRequest, EvaluationResult, PreflightResult
from ..events import EventCursorAheadError, EventCursorExpiredError
from ..jobs import EvaluationJobManager, TaskConfig, TaskResult, TaskType
from ..preflight import preflight_evaluation
from ..store import IdempotencyConflictError
from .auth import build_auth_dependency
from .credentials import (
    CredentialReferenceError,
    CredentialUnavailableError,
    EnvironmentCredentialResolver,
)
from .schemas import (
    ApiError,
    ApiErrorResponse,
    CancellationResponse,
    CapabilityJobRequest,
    EvaluationStatusResponse,
    EventPageResponse,
    HealthResponse,
    HttpEvaluationRequest,
    JobCancellationResponse,
    JobRequest,
    PartialCancellationRequest,
    PendingJobResultResponse,
    PendingResultResponse,
    SubmitEvaluationResponse,
    SubmitJobResponse,
)
from .settings import ServiceSettings


def _detect_revision() -> str:
    """Resolve the current Git revision without making health depend on Git."""
    try:
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            capture_output=True,
            text=True,
            timeout=1,
        )
    except (OSError, subprocess.SubprocessError):
        return 'unknown'
    return result.stdout.strip() or 'unknown'


def _error_content(code: str, message: str, *, retryable: bool = False, details=None) -> dict:
    return ApiErrorResponse(
        error=ApiError(code=code, message=message, retryable=retryable, details=details)
    ).model_dump(mode='json', exclude_none=True)


def _raise_http_error(status_code: int, code: str, message: str, *, retryable: bool = False) -> None:
    raise HTTPException(
        status_code=status_code,
        detail={'code': code, 'message': message, 'retryable': retryable},
    )


def _validate_endpoint_host(url: str, settings: ServiceSettings) -> None:
    if not settings.allowed_endpoint_hosts:
        _raise_http_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            'ENDPOINT_ALLOWLIST_NOT_CONFIGURED',
            'EVALSCOPE_ALLOWED_ENDPOINT_HOSTS is not configured',
        )
    hostname = (urlparse(url).hostname or '').lower()
    if hostname not in settings.allowed_endpoint_hosts:
        _raise_http_error(
            status.HTTP_400_BAD_REQUEST,
            'ENDPOINT_NOT_ALLOWED',
            f'endpoint host {hostname!r} is not allowed',
        )


def _to_domain_request(payload: HttpEvaluationRequest, settings: ServiceSettings) -> EvaluationRequest:
    _validate_endpoint_host(payload.target.api_url, settings)
    if payload.judge:
        _validate_endpoint_host(payload.judge.api_url, settings)
    try:
        return payload.to_domain()
    except ValidationError as exc:
        _raise_http_error(
            422,
            'REQUEST_VALIDATION_FAILED',
            'evaluation request validation failed',
            retryable=False,
        )
        raise exc  # pragma: no cover


def _to_domain_job_request(payload: JobRequest, settings: ServiceSettings) -> tuple[TaskType, TaskConfig]:
    """Convert a safe HTTP job request to its backend contract."""

    _validate_endpoint_host(payload.config.target.api_url, settings)
    if isinstance(payload, CapabilityJobRequest) and payload.config.judge:
        _validate_endpoint_host(payload.config.judge.api_url, settings)
    try:
        return payload.task_type, payload.config.to_domain()
    except ValidationError as exc:
        _raise_http_error(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            'REQUEST_VALIDATION_FAILED',
            'job request validation failed',
        )
        raise exc  # pragma: no cover


def _validate_job_config(task_type: TaskType, config: TaskConfig, resolver) -> None:
    """Validate a unified job before it consumes a worker slot."""

    try:
        if task_type == 'capability':
            if not isinstance(config, EvaluationRequest):
                raise TypeError('capability tasks require EvaluationRequest')
            validate_evaluation(config)
            resolve_credentials(config, resolver)
            return
        if task_type == 'agent':
            validate_agent_evaluation(config)
            resolver(config.target.credential_ref)
            return
        validate_performance_dependencies()
        build_performance_arguments(config, resolver)
    except PerformanceDependencyError as exc:
        _raise_http_error(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            'PERFORMANCE_DEPENDENCY_UNAVAILABLE',
            str(exc),
        )
    except CredentialReferenceError as exc:
        _raise_http_error(status.HTTP_400_BAD_REQUEST, 'CREDENTIAL_REFERENCE_UNKNOWN', str(exc))
    except CredentialUnavailableError as exc:
        _raise_http_error(status.HTTP_503_SERVICE_UNAVAILABLE, 'CREDENTIAL_UNAVAILABLE', str(exc))
    except (EvaluationValidationError, AgentEvaluationValidationError, TypeError, ValueError) as exc:
        _raise_http_error(status.HTTP_400_BAD_REQUEST, 'INVALID_JOB_REQUEST', str(exc))


def create_app(
    *,
    settings: Optional[ServiceSettings] = None,
    credential_resolver=None,
    job_manager: Optional[EvaluationJobManager] = None,
) -> FastAPI:
    """Create an isolated HTTP application around the existing Python API."""

    resolved_settings = settings or ServiceSettings.from_environment()
    resolver = credential_resolver or EnvironmentCredentialResolver.from_environment()
    manager = job_manager or EvaluationJobManager(store_path=resolved_settings.job_db_path)
    authenticate = build_auth_dependency(resolved_settings)
    started_at = datetime.now(timezone.utc)
    revision = resolved_settings.service_revision or _detect_revision()
    unavailable_backends = {}
    missing_perf = missing_performance_dependencies()
    if missing_perf:
        unavailable_backends['performance'] = missing_perf
    enabled_backends = [
        backend for backend in ('capability', 'agent', 'performance') if backend not in unavailable_backends
    ]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if job_manager is None:
            manager.recover_pending(resolver)
        yield

    application = FastAPI(
        title='EvalScope Agent API',
        version='0.1.0',
        description='Asynchronous capability, Agent, and performance tasks for upper-level agents.',
        lifespan=lifespan,
    )

    router = APIRouter(prefix='/v1', dependencies=[Depends(authenticate)])

    @application.exception_handler(HTTPException)
    async def handle_http_exception(_: Request, exc: HTTPException) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, dict) else {}
        content = _error_content(
            code=str(detail.get('code') or 'HTTP_ERROR'),
            message=str(detail.get('message') or exc.detail),
            retryable=bool(detail.get('retryable', False)),
        )
        return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)

    @application.exception_handler(RequestValidationError)
    async def handle_request_validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=_error_content(
                'REQUEST_VALIDATION_FAILED',
                'HTTP request validation failed',
                details=jsonable_encoder(exc.errors()),
            ),
        )

    @application.get('/health', response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            version=__version__,
            revision=revision,
            started_at=started_at,
            enabled_backends=enabled_backends,
            unavailable_backends=unavailable_backends,
            environment=resolved_settings.deployment_environment,
        )

    @router.get('/benchmarks', response_model=list[BenchmarkInfo])
    async def benchmarks(
        capability: Optional[str] = Query(default=None),
        modality: Optional[str] = Query(default=None),
        verified_only: bool = Query(default=False),
    ) -> list[BenchmarkInfo]:
        return list_benchmarks(capability=capability, modality=modality, verified_only=verified_only)

    @router.get('/benchmarks/{benchmark_id}', response_model=BenchmarkInfo)
    async def benchmark_detail(benchmark_id: str) -> BenchmarkInfo:
        try:
            return get_benchmark(benchmark_id)
        except BenchmarkNotFoundError as exc:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'BENCHMARK_NOT_FOUND', str(exc))
            raise exc  # pragma: no cover

    @router.post('/evaluations/preflight', response_model=PreflightResult)
    async def evaluation_preflight(payload: HttpEvaluationRequest) -> PreflightResult:
        request = _to_domain_request(payload, resolved_settings)
        return preflight_evaluation(request, resolver)

    @router.post(
        '/evaluations',
        response_model=SubmitEvaluationResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def submit(payload: HttpEvaluationRequest) -> SubmitEvaluationResponse:
        request = _to_domain_request(payload, resolved_settings)
        try:
            validate_evaluation(request)
            resolve_credentials(request, resolver)
        except CredentialReferenceError as exc:
            _raise_http_error(status.HTTP_400_BAD_REQUEST, 'CREDENTIAL_REFERENCE_UNKNOWN', str(exc))
        except CredentialUnavailableError as exc:
            _raise_http_error(status.HTTP_503_SERVICE_UNAVAILABLE, 'CREDENTIAL_UNAVAILABLE', str(exc))
        except EvaluationValidationError as exc:
            _raise_http_error(status.HTTP_400_BAD_REQUEST, 'INVALID_EVALUATION_REQUEST', str(exc))
        job_id = manager.submit(request, resolver)
        return SubmitEvaluationResponse(job_id=job_id)

    @router.post(
        '/jobs',
        response_model=SubmitJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def submit_job(
        payload: JobRequest,
        response: Response,
        idempotency_key: Optional[str] = Header(
            default=None,
            alias='Idempotency-Key',
            min_length=1,
            max_length=255,
            pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]*$',
        ),
    ) -> SubmitJobResponse:
        task_type, config = _to_domain_job_request(payload, resolved_settings)
        try:
            existing_job_id = (
                manager.resolve_task_idempotency(
                    task_type,
                    config,
                    idempotency_key=idempotency_key,
                )
                if idempotency_key is not None
                else None
            )
            if existing_job_id is not None:
                response.headers['Idempotent-Replayed'] = 'true'
                job = manager.status(existing_job_id, refresh=False)
                return SubmitJobResponse(job_id=existing_job_id, task_type=job.task_type, status=job.status)
        except IdempotencyConflictError as exc:
            _raise_http_error(status.HTTP_409_CONFLICT, 'IDEMPOTENCY_KEY_REUSED', str(exc))
        except RuntimeError as exc:
            _raise_http_error(status.HTTP_503_SERVICE_UNAVAILABLE, 'IDEMPOTENCY_UNAVAILABLE', str(exc))

        _validate_job_config(task_type, config, resolver)
        try:
            if idempotency_key is not None:
                job_id, replayed = manager.submit_task_idempotent(
                    task_type,
                    config,
                    resolver,
                    idempotency_key=idempotency_key,
                )
            else:
                job_id = manager.submit_task(task_type, config, resolver)
                replayed = False
        except IdempotencyConflictError as exc:
            _raise_http_error(status.HTTP_409_CONFLICT, 'IDEMPOTENCY_KEY_REUSED', str(exc))
        except RuntimeError as exc:
            _raise_http_error(status.HTTP_503_SERVICE_UNAVAILABLE, 'IDEMPOTENCY_UNAVAILABLE', str(exc))
        if replayed:
            response.headers['Idempotent-Replayed'] = 'true'
        job = manager.status(job_id, refresh=False)
        return SubmitJobResponse(job_id=job_id, task_type=task_type, status=job.status)

    @router.get('/jobs/by-idempotency-key/{idempotency_key}', response_model=EvaluationStatusResponse)
    async def job_by_idempotency_key(
        idempotency_key: str = ApiPath(
            min_length=1,
            max_length=255,
            pattern=r'^[A-Za-z0-9][A-Za-z0-9._:-]*$',
        ),
    ) -> EvaluationStatusResponse:
        try:
            job_id = manager.find_by_idempotency_key(idempotency_key)
        except RuntimeError as exc:
            _raise_http_error(status.HTTP_503_SERVICE_UNAVAILABLE, 'IDEMPOTENCY_UNAVAILABLE', str(exc))
        if job_id is None:
            _raise_http_error(
                status.HTTP_404_NOT_FOUND,
                'IDEMPOTENCY_KEY_NOT_FOUND',
                f'unknown idempotency key: {idempotency_key}',
            )
        return EvaluationStatusResponse.from_job(manager.status(job_id))

    @router.get('/jobs/{job_id}', response_model=EvaluationStatusResponse)
    async def job_status(job_id: str) -> EvaluationStatusResponse:
        try:
            job = manager.status(job_id)
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        return EvaluationStatusResponse.from_job(job)

    @router.get(
        '/jobs/{job_id}/result',
        response_model=TaskResult | PendingJobResultResponse,
    )
    async def job_result(job_id: str):
        try:
            job = manager.status(job_id)
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        if job.result is not None:
            return job.result
        if job.status in {'failed', 'cancelled'}:
            _raise_http_error(
                status.HTTP_409_CONFLICT,
                'JOB_TERMINATED_WITHOUT_RESULT',
                job.message or f'{job.task_type} job {job.status}',
            )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=PendingJobResultResponse(
                job_id=job_id,
                task_type=job.task_type,
                status=job.status,
            ).model_dump(mode='json'),
        )

    @router.get('/jobs/{job_id}/events', response_model=EventPageResponse)
    async def job_events(
        job_id: str,
        after_cursor: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> EventPageResponse:
        try:
            page = manager.events(job_id, after_cursor=after_cursor, limit=limit)
            return EventPageResponse.model_validate(page.model_dump())
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        except EventCursorExpiredError as exc:
            _raise_http_error(status.HTTP_410_GONE, 'EVENT_CURSOR_EXPIRED', str(exc))
        except EventCursorAheadError as exc:
            _raise_http_error(status.HTTP_409_CONFLICT, 'EVENT_CURSOR_AHEAD', str(exc))

    @router.delete(
        '/jobs/{job_id}',
        response_model=JobCancellationResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def cancel_job(job_id: str) -> JobCancellationResponse:
        try:
            job = manager.status(job_id, refresh=False)
            accepted = manager.cancel(job_id)
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        if not accepted:
            if job.status in {'completed', 'partial_success', 'failed', 'cancelled'}:
                _raise_http_error(
                    status.HTTP_409_CONFLICT,
                    'JOB_ALREADY_TERMINAL',
                    f'job {job_id} is already complete',
                )
            _raise_http_error(
                status.HTTP_409_CONFLICT,
                'JOB_CANCELLATION_NOT_AVAILABLE',
                f'job {job_id} cannot be interrupted in its current state',
            )
        updated = manager.status(job_id, refresh=False)
        return JobCancellationResponse(job_id=job_id, accepted=True, status=updated.status)

    @router.get('/evaluations/{job_id}', response_model=EvaluationStatusResponse)
    async def evaluation_status(job_id: str) -> EvaluationStatusResponse:
        try:
            job = manager.status(job_id)
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        return EvaluationStatusResponse.from_job(job)

    @router.get(
        '/evaluations/{job_id}/result',
        response_model=EvaluationResult | PendingResultResponse,
    )
    async def evaluation_result(job_id: str):
        try:
            job = manager.status(job_id)
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        if job.result is not None:
            return job.result
        if job.status in {'failed', 'cancelled'}:
            _raise_http_error(
                status.HTTP_409_CONFLICT,
                'JOB_TERMINATED_WITHOUT_RESULT',
                job.message or f'evaluation {job.status}',
            )
        return JSONResponse(
            status_code=status.HTTP_202_ACCEPTED,
            content=PendingResultResponse(job_id=job_id, status=job.status).model_dump(mode='json'),
        )

    @router.get('/evaluations/{job_id}/events', response_model=EventPageResponse)
    async def evaluation_events(
        job_id: str,
        after_cursor: int = Query(default=0, ge=0),
        limit: int = Query(default=100, ge=1, le=1000),
    ) -> EventPageResponse:
        try:
            page = manager.events(job_id, after_cursor=after_cursor, limit=limit)
            return EventPageResponse.model_validate(page.model_dump())
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        except EventCursorExpiredError as exc:
            _raise_http_error(status.HTTP_410_GONE, 'EVENT_CURSOR_EXPIRED', str(exc))
        except EventCursorAheadError as exc:
            _raise_http_error(status.HTTP_409_CONFLICT, 'EVENT_CURSOR_AHEAD', str(exc))

    @router.delete(
        '/evaluations/{job_id}',
        response_model=CancellationResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def cancel(job_id: str) -> CancellationResponse:
        try:
            accepted = manager.cancel(job_id)
        except KeyError:
            _raise_http_error(status.HTTP_404_NOT_FOUND, 'JOB_NOT_FOUND', f'unknown job_id: {job_id}')
        if not accepted:
            _raise_http_error(
                status.HTTP_409_CONFLICT,
                'JOB_ALREADY_TERMINAL',
                f'job {job_id} is already complete',
            )
        return CancellationResponse(job_id=job_id, accepted=True)

    @router.post(
        '/evaluations/{job_id}/cancellations',
        response_model=CancellationResponse,
        status_code=status.HTTP_202_ACCEPTED,
    )
    async def cancel_benchmarks(
        job_id: str,
        payload: PartialCancellationRequest,
    ) -> CancellationResponse:
        try:
            accepted = manager.cancel(job_id, benchmarks=payload.benchmarks)
        except KeyError as exc:
            message = str(exc)
            code = 'BENCHMARK_NOT_IN_JOB' if 'benchmarks not part' in message else 'JOB_NOT_FOUND'
            _raise_http_error(status.HTTP_404_NOT_FOUND, code, message)
        if not accepted:
            _raise_http_error(
                status.HTTP_409_CONFLICT,
                'BENCHMARKS_ALREADY_TERMINAL',
                'all requested benchmarks are already terminal',
            )
        return CancellationResponse(job_id=job_id, accepted=True)

    application.include_router(router)
    return application


app = create_app()
