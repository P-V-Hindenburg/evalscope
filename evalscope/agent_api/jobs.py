"""In-process asynchronous facade for LangChain/LangGraph tool calls."""

import hashlib
import json
import re
import socket
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Literal, Optional
from urllib.parse import urlparse
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from evalscope import __version__

from .adapter import CredentialResolver, EvaluationCancelledError, artifact_refs, run_evaluation, sample_summary
from .backends import run_agent_evaluation, run_performance_test
from .contracts import BenchmarkResult, EvaluationError, EvaluationRequest, EvaluationResult
from .events import EventPage, JobEventStore
from .execution import IsolatedTaskCancelled, run_isolated_task
from .schemas import (
    AgentBenchmarkError,
    AgentEvaluationArtifacts,
    AgentEvaluationConfig,
    AgentEvaluationProvenance,
    AgentEvaluationResult,
    PerformanceArtifacts,
    PerformanceProvenance,
    PerformanceTestConfig,
    PerformanceTestResult,
)
from .store import IdempotencyConflictError, JobStore

TaskType = Literal['capability', 'agent', 'performance']
TaskConfig = EvaluationRequest | AgentEvaluationConfig | PerformanceTestConfig
TaskResult = EvaluationResult | AgentEvaluationResult | PerformanceTestResult

JobStatus = Literal[
    'queued',
    'validating',
    'loading_dataset',
    'running_model',
    'running_judge',
    'scoring',
    'generating_report',
    'cancellation_requested',
    'interrupted',
    'recovering',
    'completed',
    'partial_success',
    'failed',
    'cancelled',
]
BenchmarkJobStatus = Literal[
    'queued',
    'running',
    'cancellation_requested',
    'interrupted',
    'recovering',
    'completed',
    'partial_success',
    'failed',
    'cancelled',
]


class JobProgress(BaseModel):
    current: int = 0
    total: Optional[int] = None
    percent: float = 0.0
    total_is_estimate: bool = False
    current_benchmark: Optional[str] = None
    completed_groups: int = 0
    total_groups: Optional[int] = None
    current_group: Optional[int] = None
    current_group_benchmarks: list[str] = Field(default_factory=list)
    stage: JobStatus = 'queued'


class BenchmarkJobState(BaseModel):
    benchmark_id: str
    status: BenchmarkJobStatus = 'queued'
    current: int = 0
    total: Optional[int] = None
    percent: float = 0.0
    result_available: bool = False
    message: Optional[str] = None


class EvaluationJob(BaseModel):
    model_config = ConfigDict(extra='forbid')
    job_id: str
    task_type: TaskType = 'capability'
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    progress: JobProgress = Field(default_factory=JobProgress)
    benchmarks: List[BenchmarkJobState] = Field(default_factory=list)
    result: Optional[TaskResult] = None
    message: Optional[str] = None
    attempt: int = 0
    recovery_reason: Optional[str] = None
    recovery_supported: bool = False


TaskJob = EvaluationJob


class EvaluationJobManager:
    """Thread-safe registry; EvalScope execution stays in cancellable child processes."""

    def __init__(
        self,
        max_workers: int = 2,
        *,
        store_path: Optional[str] = None,
        job_store: Optional[JobStore] = None,
        lease_ttl_seconds: float = 30.0,
        heartbeat_interval_seconds: float = 10.0,
        isolate_simple_tasks: bool = True,
    ):
        if store_path and job_store:
            raise ValueError('store_path and job_store are mutually exclusive')
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix='evalscope-agent')
        self._lock = threading.RLock()
        self._jobs: Dict[str, EvaluationJob] = {}
        self._futures: Dict[str, Future] = {}
        self._cancel_events: Dict[str, threading.Event] = {}
        self._benchmark_cancel_events: Dict[str, Dict[str, threading.Event]] = {}
        self._requests: Dict[str, TaskConfig] = {}
        self._event_stores: Dict[str, JobEventStore] = {}
        self._unit_results: Dict[str, Dict[str, dict]] = {}
        self._store = job_store or (JobStore(store_path) if store_path else None)
        self._owner_id = f'worker_{uuid4().hex}'
        self._lease_ttl_seconds = lease_ttl_seconds
        self._heartbeat_interval_seconds = heartbeat_interval_seconds
        self._isolate_simple_tasks = isolate_simple_tasks
        self._restore_jobs()

    @staticmethod
    def _config_from_record(task_type: TaskType, payload: dict) -> TaskConfig:
        config_types = {
            'capability': EvaluationRequest,
            'agent': AgentEvaluationConfig,
            'performance': PerformanceTestConfig,
        }
        return config_types[task_type].model_validate(payload)

    def _restore_jobs(self) -> None:
        """Rebuild query state without automatically resuming execution."""

        if self._store is None:
            return
        for record in self._store.load_jobs():
            job = EvaluationJob.model_validate(record['job'])
            config = self._config_from_record(job.task_type, record['request'])
            cancel_event = threading.Event()
            if record['cancel_requested']:
                cancel_event.set()
            benchmark_events = {}
            if job.task_type == 'capability':
                cancelled_units = set(record['cancelled_units'])
                benchmark_events = {state.benchmark_id: threading.Event() for state in job.benchmarks}
                for benchmark_id in cancelled_units:
                    if benchmark_id in benchmark_events:
                        benchmark_events[benchmark_id].set()
            self._jobs[job.job_id] = job
            self._requests[job.job_id] = config
            self._cancel_events[job.job_id] = cancel_event
            self._benchmark_cancel_events[job.job_id] = benchmark_events
            self._event_stores[job.job_id] = JobEventStore(job.job_id, record['run_root'])
            self._unit_results[job.job_id] = dict(record.get('unit_results') or {})
            if (
                job.status not in {'completed', 'partial_success', 'failed', 'cancelled', 'interrupted'}
                and not record['cancel_requested']
            ):
                states = [
                    state.model_copy(update={'status': 'interrupted'})
                    if state.status in {'running', 'recovering', 'cancellation_requested'}
                    else state
                    for state in job.benchmarks
                ]
                job = job.model_copy(
                    update={
                        'status': 'interrupted',
                        'updated_at': datetime.now(timezone.utc),
                        'benchmarks': states,
                        'progress': job.progress.model_copy(update={'stage': 'interrupted'}),
                        'message': 'execution was interrupted by service restart',
                        'recovery_reason': 'SERVICE_RESTARTED',
                        'recovery_supported': True,
                    }
                )
                self._jobs[job.job_id] = job
                self._store.save_job(self._job_payload(job))
                if self._store.lease_seconds_remaining(job.job_id) <= 0:
                    self._store.interrupt_running_attempts(job.job_id, job.updated_at.isoformat(), 'SERVICE_RESTARTED')

    @staticmethod
    def _job_payload(job: EvaluationJob) -> dict:
        return job.model_dump(mode='json')

    @staticmethod
    def _request_payload(config: TaskConfig) -> dict:
        return config.model_dump(mode='json')

    def _persist_job_locked(self, job_id: str) -> None:
        if self._store is not None:
            self._store.save_job(self._job_payload(self._jobs[job_id]))

    def submit(self, request: EvaluationRequest, resolver: CredentialResolver) -> str:
        """Submit a capability evaluation through the legacy-compatible API."""

        return self._submit_task('capability', request, resolver, job_id_prefix='eval')[0]

    def submit_task(self, task_type: TaskType, config: TaskConfig, resolver: CredentialResolver) -> str:
        """Submit any supported task type to the shared in-process lifecycle."""

        return self._submit_task(task_type, config, resolver, job_id_prefix='job')[0]

    def submit_task_idempotent(
        self,
        task_type: TaskType,
        config: TaskConfig,
        resolver: CredentialResolver,
        *,
        idempotency_key: str,
        caller_id: str = 'service-token',
    ) -> tuple[str, bool]:
        """Create one durable task per caller/key and return whether it was replayed."""

        if self._store is None:
            raise RuntimeError('durable job storage is required for idempotent submission')
        return self._submit_task(
            task_type,
            config,
            resolver,
            job_id_prefix='job',
            idempotency_key=idempotency_key,
            caller_id=caller_id,
        )

    def find_by_idempotency_key(
        self,
        idempotency_key: str,
        *,
        caller_id: str = 'service-token',
    ) -> Optional[str]:
        if self._store is None:
            raise RuntimeError('durable job storage is required for idempotency lookup')
        return self._store.lookup_idempotency_key(caller_id, idempotency_key)

    def resolve_task_idempotency(
        self,
        task_type: TaskType,
        config: TaskConfig,
        *,
        idempotency_key: str,
        caller_id: str = 'service-token',
    ) -> Optional[str]:
        """Resolve a retry before re-running dependency and credential checks."""

        if self._store is None:
            raise RuntimeError('durable job storage is required for idempotent submission')
        return self._store.resolve_idempotency_key(
            caller_id,
            idempotency_key,
            self._request_hash(task_type, config),
        )

    @staticmethod
    def _request_hash(task_type: TaskType, config: TaskConfig) -> str:
        payload = {
            'task_type': task_type,
            'config': config.model_dump(mode='json'),
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
        return hashlib.sha256(canonical.encode('utf-8')).hexdigest()

    def _submit_task(
        self,
        task_type: TaskType,
        config: TaskConfig,
        resolver: CredentialResolver,
        *,
        job_id_prefix: str,
        idempotency_key: Optional[str] = None,
        caller_id: str = 'service-token',
    ) -> tuple[str, bool]:
        expected_types = {
            'capability': EvaluationRequest,
            'agent': AgentEvaluationConfig,
            'performance': PerformanceTestConfig,
        }
        if task_type not in expected_types:
            raise ValueError(f'unsupported task type: {task_type}')
        if not isinstance(config, expected_types[task_type]):
            raise TypeError(f'{task_type} tasks require {expected_types[task_type].__name__}')

        request_hash = self._request_hash(task_type, config) if idempotency_key is not None else None
        job_id = f'{job_id_prefix}_{uuid4().hex}'
        config = self._isolate_task_output(job_id, task_type, config)
        now = datetime.now(timezone.utc)
        benchmark_ids = list(config.benchmarks) if task_type in {'capability', 'agent'} else []
        benchmark_states = [BenchmarkJobState(benchmark_id=name) for name in benchmark_ids]
        job = EvaluationJob(
            job_id=job_id,
            task_type=task_type,
            status='queued',
            created_at=now,
            updated_at=now,
            benchmarks=benchmark_states,
        )
        run_root = self._run_root(job_id, task_type, config)
        with self._lock:
            if self._store is not None:
                persisted_job_id, created = self._store.create_job(
                    job=self._job_payload(job),
                    request=self._request_payload(config),
                    run_root=run_root,
                    caller_id=caller_id if idempotency_key is not None else None,
                    idempotency_key=idempotency_key,
                    request_hash=request_hash,
                )
                if not created:
                    return persisted_job_id, True
            self._jobs[job_id] = job
            self._cancel_events[job_id] = threading.Event()
            self._benchmark_cancel_events[job_id] = (
                {name: threading.Event() for name in benchmark_ids} if task_type == 'capability' else {}
            )
            self._requests[job_id] = config
            self._event_stores[job_id] = JobEventStore(job_id, run_root)
            self._unit_results[job_id] = {}
        noun = 'evaluation' if task_type == 'capability' else f'{task_type} task'
        self._emit(job_id, 'job.queued', f'{noun} queued', data={'task_type': task_type})
        for name in benchmark_ids:
            self._emit(
                job_id,
                'benchmark.queued',
                f'benchmark {name} queued',
                data={'benchmark_id': name},
            )
        self._schedule_execution(job_id, task_type, config, resolver, recovery=False)
        return job_id, False

    def recover_pending(self, resolver: CredentialResolver) -> None:
        """Schedule durable non-terminal tasks; leases prevent duplicate execution."""
        with self._lock:
            candidates = [
                job_id
                for job_id, job in self._jobs.items()
                if job.status in {'queued', 'interrupted', 'recovering', 'cancellation_requested'}
                and job_id not in self._futures
            ]
        for job_id in candidates:
            config = self._requests[job_id]
            self._schedule_execution(job_id, self._jobs[job_id].task_type, config, resolver, recovery=True)

    def _schedule_execution(
        self,
        job_id: str,
        task_type: TaskType,
        config: TaskConfig,
        resolver: CredentialResolver,
        *,
        recovery: bool,
    ) -> None:
        self._futures[job_id] = self._executor.submit(
            self._execute_with_lease, job_id, task_type, config, resolver, recovery
        )

    def _execute_with_lease(
        self,
        job_id: str,
        task_type: TaskType,
        config: TaskConfig,
        resolver: CredentialResolver,
        recovery: bool,
    ) -> None:
        if self._store is not None:
            while not self._store.acquire_lease(job_id, self._owner_id, self._lease_ttl_seconds):
                if self._cancel_events[job_id].wait(
                    min(max(self._store.lease_seconds_remaining(job_id), 0.1), self._heartbeat_interval_seconds)
                ):
                    self._cancel_before_execution(job_id)
                    return
            record = self._store.get_record(job_id)
            if record is not None:
                durable_job = EvaluationJob.model_validate(record['job'])
                if durable_job.status in {'completed', 'partial_success', 'failed', 'cancelled'}:
                    with self._lock:
                        self._jobs[job_id] = durable_job
                        self._unit_results[job_id] = dict(record.get('unit_results') or {})
                    self._store.release_lease(job_id, self._owner_id)
                    return
            attempt = self._store.start_attempt(job_id, self._owner_id, datetime.now(timezone.utc).isoformat())
        else:
            attempt = self.status(job_id, refresh=False).attempt + 1

        if self._cancel_events[job_id].is_set() and task_type != 'capability':
            self._cancel_before_execution(job_id)
            if self._store is not None:
                self._store.finish_attempt(
                    job_id, attempt, self._owner_id, 'cancelled', datetime.now(timezone.utc).isoformat()
                )
                self._store.release_lease(job_id, self._owner_id)
            return

        if recovery and not self._wait_for_recovery_endpoint(job_id, config, attempt):
            if self._cancel_events[job_id].is_set():
                self._cancel_before_execution(job_id)
                early_status = 'cancelled'
            else:
                self._update(
                    job_id,
                    status='interrupted',
                    recovery_reason='LEASE_LOST',
                    recovery_supported=True,
                    message='execution lease was lost during recovery',
                )
                early_status = 'interrupted'
            if self._store is not None:
                self._store.finish_attempt(
                    job_id, attempt, self._owner_id, early_status, datetime.now(timezone.utc).isoformat()
                )
                self._store.release_lease(job_id, self._owner_id)
            return

        if recovery:
            self._update(
                job_id,
                status='recovering',
                attempt=attempt,
                recovery_reason='SERVICE_RESTARTED',
                recovery_supported=True,
                message='recovering interrupted execution',
            )
            self._emit(
                job_id,
                'job.recovering',
                'recovering interrupted execution',
                data={'attempt': attempt, 'task_type': task_type},
            )
        else:
            self._update(job_id, attempt=attempt, recovery_reason=None, recovery_supported=True)
        self._emit(
            job_id,
            'attempt.started',
            f'execution attempt {attempt} started',
            data={'attempt': attempt, 'owner_id': self._owner_id, 'recovery': recovery},
        )

        stop_heartbeat = threading.Event()
        lease_lost = threading.Event()

        def heartbeat() -> None:
            while not stop_heartbeat.wait(self._heartbeat_interval_seconds):
                if self._store is None:
                    return
                lease_ok = self._store.renew_lease(job_id, self._owner_id, self._lease_ttl_seconds)
                attempt_ok = self._store.heartbeat_attempt(job_id, attempt, self._owner_id)
                if not lease_ok or not attempt_ok:
                    lease_lost.set()
                    self._cancel_events[job_id].set()
                    return

        heartbeat_thread = threading.Thread(target=heartbeat, name=f'evalscope-heartbeat-{job_id}', daemon=True)
        if self._store is not None:
            heartbeat_thread.start()
        try:
            execution_config = self._recovery_config(job_id, task_type, config) if recovery else config
            if execution_config is None:
                self._finalize_from_unit_results(job_id)
            elif task_type == 'capability':
                self._run(job_id, execution_config, resolver)
            else:
                self._run_simple_task(job_id, task_type, execution_config, resolver)
            if lease_lost.is_set():
                self._update(
                    job_id,
                    status='interrupted',
                    recovery_reason='LEASE_LOST',
                    recovery_supported=True,
                    message='execution lease was lost',
                )
        finally:
            stop_heartbeat.set()
            if heartbeat_thread.is_alive():
                heartbeat_thread.join(timeout=self._heartbeat_interval_seconds)
            if self._store is not None:
                final = self.status(job_id, refresh=False)
                self._store.finish_attempt(
                    job_id,
                    attempt,
                    self._owner_id,
                    final.status,
                    datetime.now(timezone.utc).isoformat(),
                    final.recovery_reason,
                )
                self._store.release_lease(job_id, self._owner_id)

    def _wait_for_recovery_endpoint(self, job_id: str, config: TaskConfig, attempt: int) -> bool:
        parsed = urlparse(config.target.api_url)
        host = parsed.hostname
        port = parsed.port or (443 if parsed.scheme == 'https' else 80)
        if not host:
            return True
        announced = False
        while not self._cancel_events[job_id].is_set():
            try:
                with socket.create_connection((host, port), timeout=2.0):
                    if announced:
                        self._emit(
                            job_id,
                            'recovery.endpoint_ready',
                            'model endpoint became reachable',
                            data={'host': host, 'port': port},
                        )
                    return True
            except OSError:
                if not announced:
                    self._update(
                        job_id,
                        status='recovering',
                        recovery_reason='MODEL_ENDPOINT_UNAVAILABLE',
                        recovery_supported=True,
                        message='waiting for model endpoint before recovery',
                    )
                    self._emit(
                        job_id,
                        'recovery.waiting_for_endpoint',
                        'waiting for model endpoint before recovery',
                        level='warning',
                        data={'host': host, 'port': port},
                    )
                    announced = True
                self._cancel_events[job_id].wait(min(5.0, max(self._heartbeat_interval_seconds, 0.1)))
                if self._store is not None:
                    if not self._store.renew_lease(job_id, self._owner_id, self._lease_ttl_seconds):
                        return False
                    self._store.heartbeat_attempt(job_id, attempt, self._owner_id)
        return False

    def _cancel_before_execution(self, job_id: str) -> None:
        job = self.status(job_id, refresh=False)
        if job.task_type == 'capability':
            for state in job.benchmarks:
                if state.status not in {'completed', 'partial_success', 'failed', 'cancelled'}:
                    self._update_benchmark(job_id, state.benchmark_id, status='cancelled')
            self._set_terminal(job_id, 'cancelled', message='cancelled before recovery')
        else:
            self._set_simple_benchmarks(job_id, 'cancelled', message='cancelled before recovery')
            self._set_simple_terminal(job_id, 'cancelled', message='cancelled before recovery')

    @staticmethod
    def _isolate_task_output(job_id: str, task_type: TaskType, config: TaskConfig) -> TaskConfig:
        if task_type == 'agent' and isinstance(config, AgentEvaluationConfig):
            return config.model_copy(update={'work_dir': str(Path(config.work_dir) / job_id)})
        if task_type == 'performance' and isinstance(config, PerformanceTestConfig):
            return config.model_copy(update={'output_dir': str(Path(config.output_dir) / job_id)})
        return config

    @staticmethod
    def _run_root(job_id: str, task_type: TaskType, config: TaskConfig) -> str:
        if task_type == 'capability':
            return config.work_dir or str(Path('outputs') / 'agent-api' / job_id)
        if task_type == 'agent':
            return config.work_dir
        return config.output_dir

    def _save_unit_result(self, job_id: str, benchmark_id: str, result: dict) -> None:
        with self._lock:
            self._unit_results.setdefault(job_id, {})[benchmark_id] = result
            if self._store is not None:
                self._store.save_unit_result(job_id, benchmark_id, result, datetime.now(timezone.utc).isoformat())

    def _recovery_config(self, job_id: str, task_type: TaskType, config: TaskConfig) -> Optional[TaskConfig]:
        if task_type == 'performance':
            attempt = self.status(job_id, refresh=False).attempt
            return config.model_copy(update={'output_dir': str(Path(config.output_dir) / f'attempt-{attempt}')})
        terminal = {'completed', 'partial_success', 'failed', 'cancelled'}
        states = {state.benchmark_id: state.status for state in self.status(job_id, refresh=False).benchmarks}
        pending = [name for name in config.benchmarks if states.get(name) not in terminal]
        if not pending:
            return None
        options = {name: value for name, value in config.benchmark_options.items() if name in pending}
        return config.model_copy(update={'benchmarks': pending, 'benchmark_options': options})

    def _merge_capability_result(self, job_id: str, current: EvaluationResult) -> EvaluationResult:
        stored_payloads = self._unit_results.get(job_id, {})
        saved = {
            name: BenchmarkResult.model_validate({key: value for key, value in payload.items() if key != '_error'})
            for name, payload in stored_payloads.items()
            if 'benchmark_id' in payload
        }
        saved.update({item.benchmark_id: item for item in current.benchmarks})
        original = self._requests[job_id]
        ordered = [saved[name] for name in original.benchmarks if name in saved]
        completed = [item for item in ordered if item.status in {'completed', 'partial_success'}]
        if any(item.status == 'cancelled' for item in ordered):
            status = 'partial_success' if completed else 'cancelled'
        elif any(item.status == 'failed' for item in ordered):
            status = 'partial_success' if completed else 'failed'
        elif any(item.status == 'partial_success' or item.incomplete for item in ordered):
            status = 'partial_success'
        else:
            status = 'completed'
        prior_errors = [
            EvaluationError.model_validate(payload['_error'])
            for payload in stored_payloads.values()
            if payload.get('_error')
        ]
        error_keys = {(item.code, tuple(item.benchmarks)) for item in current.errors}
        errors = list(current.errors) + [
            item for item in prior_errors if (item.code, tuple(item.benchmarks)) not in error_keys
        ]
        return current.model_copy(
            update={
                'status': status,
                'benchmarks': ordered,
                'sample_summary': sample_summary(ordered, {}),
                'artifacts': [artifact_refs(item.artifact_root) for item in ordered if item.artifact_root],
                'errors': errors,
            }
        )

    def _merge_agent_result(self, job_id: str, current: AgentEvaluationResult) -> AgentEvaluationResult:
        if not self._unit_results.get(job_id):
            return current
        summary = {}
        errors = {}
        for name, payload in self._unit_results.get(job_id, {}).items():
            if 'summary' in payload:
                summary[name] = payload['summary']
            if 'error' in payload:
                errors[name] = AgentBenchmarkError.model_validate(payload['error'])
        summary.update(current.summary)
        errors.update(current.errors)
        status = 'completed' if not errors else 'partial_success' if summary else 'failed'
        original = self._requests[job_id]
        benchmark_roots = dict(current.artifacts.benchmark_roots)
        for name in original.benchmarks:
            safe_name = re.sub(r'[^a-zA-Z0-9_.-]+', '-', name).strip('-') or 'benchmark'
            benchmark_roots.setdefault(name, str(Path(original.work_dir) / safe_name))
        return current.model_copy(
            update={
                'status': status,
                'summary': summary,
                'errors': errors,
                'artifacts': current.artifacts.model_copy(
                    update={'root': original.work_dir, 'benchmark_roots': benchmark_roots}
                ),
                'provenance': current.provenance.model_copy(update={'benchmarks': list(original.benchmarks)}),
            }
        )

    def _finalize_from_unit_results(self, job_id: str) -> None:
        existing = self.status(job_id, refresh=False).result
        if existing is not None:
            self._update(job_id, status=existing.status, message=None, recovery_reason=None, recovery_supported=True)
            return
        self._set_simple_terminal(job_id, 'failed', message='no recoverable result snapshot was available')

    def _set_stage(self, job_id: str, stage: JobStatus) -> None:
        job = self.status(job_id, refresh=False)
        if self._cancel_events[job_id].is_set():
            return
        if job.status != stage:
            self._emit(
                job_id,
                'job.stage_changed',
                f'evaluation stage changed to {stage}',
                data={'previous': job.status, 'status': stage},
            )
        self._update(job_id, status=stage, progress=job.progress.model_copy(update={'stage': stage}))

    def _run(self, job_id: str, request: EvaluationRequest, resolver: CredentialResolver) -> None:
        try:
            result = run_evaluation(
                request,
                resolver,
                run_id=job_id,
                cancel_event=self._cancel_events[job_id],
                benchmark_cancel_events=self._benchmark_cancel_events[job_id],
                stage_callback=lambda stage: self._set_stage(job_id, stage),
                progress_callback=lambda event: self._apply_progress_event(job_id, event),
            )
            result = self._merge_capability_result(job_id, result)
            self._refresh_progress(job_id)
            job = self.status(job_id, refresh=False)
            total = result.sample_summary.planned or job.progress.total
            processed = result.sample_summary.processed
            percent = round(processed * 100 / total, 1) if total else job.progress.percent
            terminal_progress = job.progress.model_copy(
                update={
                    'current': processed,
                    'total': total,
                    'percent': percent,
                    'total_is_estimate': False,
                    'current_benchmark': None,
                    'completed_groups': job.progress.total_groups or job.progress.completed_groups,
                    'current_group': None,
                    'current_group_benchmarks': [],
                    'stage': result.status,
                }
            )
            self._update(job_id, status=result.status, result=result, progress=terminal_progress, message=None)
            self._sync_benchmark_results(job_id, result)
            self._emit(
                job_id,
                f'job.{result.status}',
                f'evaluation {result.status}',
                level='warning' if result.status in {'partial_success', 'cancelled'} else 'info',
                data={'status': result.status},
            )
        except EvaluationCancelledError:
            self._set_terminal(job_id, 'cancelled', message='cancelled by caller')
        except Exception as exc:
            self._set_terminal(job_id, 'failed', message=str(exc))

    def _run_simple_task(
        self,
        job_id: str,
        task_type: Literal['agent', 'performance'],
        config: AgentEvaluationConfig | PerformanceTestConfig,
        resolver: CredentialResolver,
    ) -> None:
        try:
            self._set_stage(job_id, 'running_model')
            if task_type == 'agent':
                if not isinstance(config, AgentEvaluationConfig):
                    raise TypeError('agent tasks require AgentEvaluationConfig')

                def progress_callback(event: dict) -> None:
                    self._apply_agent_progress_event(job_id, event)

                if self._isolate_simple_tasks:
                    result: TaskResult = run_isolated_task(
                        task_type,
                        config,
                        resolver,
                        progress_callback=progress_callback,
                        cancel_event=self._cancel_events[job_id],
                    )
                else:
                    result = run_agent_evaluation(config, resolver, progress_callback=progress_callback)
                result = self._merge_agent_result(job_id, result)
                terminal_status = result.status
                total = len(self._requests[job_id].benchmarks)
            else:
                if not isinstance(config, PerformanceTestConfig):
                    raise TypeError('performance tasks require PerformanceTestConfig')
                total = self._performance_request_total(config)
                self._update_progress(job_id, current=0, total=total, percent=0.0, total_is_estimate=False)
                self._emit(
                    job_id,
                    'performance.started',
                    'performance test started',
                    data={'total_requests': total},
                )
                if self._isolate_simple_tasks:
                    result = run_isolated_task(
                        task_type,
                        config,
                        resolver,
                        cancel_event=self._cancel_events[job_id],
                    )
                else:
                    result = run_performance_test(config, resolver)
                terminal_status = result.status
                total = self._performance_completed_requests(result)
            job = self.status(job_id, refresh=False)
            completed = total or 0
            progress = job.progress.model_copy(
                update={
                    'current': completed,
                    'total': total,
                    'percent': 100.0 if total is not None else 0.0,
                    'total_is_estimate': False,
                    'current_benchmark': None,
                    'completed_groups': len(config.benchmarks) if task_type == 'agent' else 0,
                    'current_group': None,
                    'current_group_benchmarks': [],
                    'stage': terminal_status,
                }
            )
            with self._lock:
                if self._cancel_events[job_id].is_set():
                    raise IsolatedTaskCancelled('task cancelled by caller')
                if task_type == 'agent':
                    self._sync_agent_results(job_id, result)
                current = self._jobs[job_id]
                self._jobs[job_id] = current.model_copy(
                    update={
                        'status': terminal_status,
                        'result': result,
                        'progress': progress,
                        'message': None,
                        'updated_at': datetime.now(timezone.utc),
                    }
                )
                self._persist_job_locked(job_id)
            self._emit(
                job_id,
                'job.progress_updated',
                f'{task_type} task progress updated',
                data={
                    'current': completed,
                    'total': total,
                    'percent': 100.0 if total is not None else 0.0,
                    'task_type': task_type,
                },
            )
            self._emit(
                job_id,
                f'job.{terminal_status}',
                f'{task_type} task {terminal_status}',
                level='error'
                if terminal_status == 'failed'
                else 'warning'
                if terminal_status == 'partial_success'
                else 'info',
                data={'status': terminal_status, 'task_type': task_type},
            )
        except IsolatedTaskCancelled:
            self._finalize_simple_cancellation(job_id, message='cancelled by caller')
        except Exception as exc:
            if task_type == 'agent':
                self._set_unfinished_benchmarks_failed(job_id, str(exc))
            self._set_simple_terminal(job_id, 'failed', message=str(exc))

    def _finalize_simple_cancellation(self, job_id: str, *, message: str) -> None:
        """Persist a terminal cancellation result after the worker process exits."""

        cancelled_benchmarks = []
        with self._lock:
            job = self._jobs[job_id]
            if job.status in {'completed', 'partial_success', 'failed', 'cancelled'}:
                return
            config = self._requests[job_id]
            unit_results = dict(self._unit_results.get(job_id, {}))
            states = []
            for state in job.benchmarks:
                payload = unit_results.get(state.benchmark_id, {})
                if state.status in {'completed', 'partial_success', 'failed'}:
                    states.append(state.model_copy(update={'result_available': bool(payload)}))
                    continue
                cancelled_benchmarks.append(state.benchmark_id)
                states.append(
                    state.model_copy(
                        update={
                            'status': 'cancelled',
                            'result_available': bool(payload),
                            'message': message,
                        }
                    )
                )

            if job.task_type == 'agent':
                if not isinstance(config, AgentEvaluationConfig):
                    raise TypeError('agent tasks require AgentEvaluationConfig')
                summary = {name: payload['summary'] for name, payload in unit_results.items() if 'summary' in payload}
                errors = {
                    name: AgentBenchmarkError.model_validate(payload['error'])
                    for name, payload in unit_results.items()
                    if 'error' in payload
                }
                benchmark_roots = {
                    name: str(
                        Path(config.work_dir) / (re.sub(r'[^a-zA-Z0-9_.-]+', '-', name).strip('-') or 'benchmark')
                    )
                    for name in config.benchmarks
                }
                result: TaskResult = AgentEvaluationResult(
                    status='cancelled',
                    summary=summary,
                    errors=errors,
                    artifacts=AgentEvaluationArtifacts(root=config.work_dir, benchmark_roots=benchmark_roots),
                    provenance=AgentEvaluationProvenance(
                        evalscope_version=__version__,
                        model_id=config.target.model_id,
                        api_url=config.target.api_url,
                        eval_type=config.target.eval_type,
                        dataset_hub=config.dataset_hub,
                        benchmarks=list(config.benchmarks),
                    ),
                )
                total = len(config.benchmarks)
                completed = sum(state.status in {'completed', 'partial_success', 'failed'} for state in states)
            else:
                if not isinstance(config, PerformanceTestConfig):
                    raise TypeError('performance tasks require PerformanceTestConfig')
                result = PerformanceTestResult(
                    status='cancelled',
                    metrics_partial=True,
                    summary={},
                    artifacts=PerformanceArtifacts(output_dir=config.output_dir),
                    provenance=PerformanceProvenance(
                        evalscope_version=__version__,
                        model_id=config.target.model_id,
                        api_url=config.target.api_url,
                        api=config.target.api,
                        dataset=config.dataset,
                    ),
                )
                total = self._performance_request_total(config)
                completed = 0
            percent = round(completed * 100 / total, 1) if total else 0.0
            progress = job.progress.model_copy(
                update={
                    'current': completed,
                    'total': total,
                    'percent': percent,
                    'total_is_estimate': False,
                    'current_benchmark': None,
                    'completed_groups': completed if job.task_type == 'agent' else 0,
                    'current_group': None,
                    'current_group_benchmarks': [],
                    'stage': 'cancelled',
                }
            )
            self._jobs[job_id] = job.model_copy(
                update={
                    'status': 'cancelled',
                    'benchmarks': states,
                    'result': result,
                    'progress': progress,
                    'message': message,
                    'updated_at': datetime.now(timezone.utc),
                }
            )
            self._persist_job_locked(job_id)
        for benchmark_id in cancelled_benchmarks:
            self._emit(
                job_id,
                'benchmark.cancelled',
                f'benchmark {benchmark_id} cancelled',
                level='warning',
                data={'benchmark_id': benchmark_id},
            )
        self._emit(
            job_id,
            'job.cancelled',
            message,
            level='warning',
            data={'status': 'cancelled', 'task_type': job.task_type},
        )

    @staticmethod
    def _performance_request_total(config: PerformanceTestConfig) -> int:
        numbers = config.number if isinstance(config.number, list) else [config.number]
        return sum(numbers)

    @staticmethod
    def _performance_completed_requests(result: PerformanceTestResult) -> Optional[int]:
        total = 0
        found = False
        for run in result.summary.values():
            if not isinstance(run, dict):
                continue
            metrics = run.get('metrics')
            if not isinstance(metrics, dict):
                continue
            value = metrics.get('total_requests')
            if value is None:
                value = metrics.get('Total Requests')
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            total += int(value)
            found = True
        return total if found else None

    def _apply_agent_progress_event(self, job_id: str, event: dict) -> None:
        event_name = event.get('event')
        if event_name == 'plan':
            total = int(event.get('total_benchmarks') or 0)
            self._update_progress(
                job_id,
                current=0,
                total=total,
                percent=0.0,
                total_is_estimate=False,
                total_groups=total,
            )
            return

        benchmark_id = event['benchmark_id']
        index = int(event.get('benchmark_index') or 0)
        total = int(event.get('total_benchmarks') or 0)
        if event_name == 'benchmark_started':
            self._update_benchmark(job_id, benchmark_id, status='running')
            self._update_progress(
                job_id,
                current_benchmark=benchmark_id,
                current_group=index,
                current_group_benchmarks=[benchmark_id],
            )
            self._emit(
                job_id,
                'benchmark.started',
                f'benchmark {benchmark_id} started',
                data={'benchmark_id': benchmark_id, 'benchmark_index': index, 'total_benchmarks': total},
            )
            return

        completed = index
        percent = round(completed * 100 / total, 1) if total else 0.0
        if event.get('result') is not None:
            self._save_unit_result(job_id, benchmark_id, event['result'])
        if event_name == 'benchmark_completed':
            self._update_benchmark(job_id, benchmark_id, status='completed', percent=100.0)
            event_type = 'benchmark.completed'
            level = 'info'
            message = f'benchmark {benchmark_id} completed'
            data = {'benchmark_id': benchmark_id}
        elif event_name == 'benchmark_failed':
            error = event.get('error') or {}
            self._update_benchmark(
                job_id,
                benchmark_id,
                status='failed',
                percent=100.0,
                message=error.get('message'),
            )
            event_type = 'benchmark.failed'
            level = 'error'
            message = f'benchmark {benchmark_id} failed'
            data = {'benchmark_id': benchmark_id, 'error': error}
        else:
            return

        self._update_progress(
            job_id,
            current=completed,
            total=total,
            percent=percent,
            completed_groups=completed,
            current_benchmark=None,
            current_group=None,
            current_group_benchmarks=[],
        )
        self._emit(job_id, event_type, message, level=level, data=data)
        self._emit(
            job_id,
            'job.progress_updated',
            'agent task progress updated',
            data={
                'current': completed,
                'total': total,
                'percent': percent,
                'current_benchmark': None,
                'task_type': 'agent',
            },
        )

    def _sync_agent_results(self, job_id: str, result: AgentEvaluationResult) -> None:
        for state in self.status(job_id, refresh=False).benchmarks:
            error = result.errors.get(state.benchmark_id)
            succeeded = state.benchmark_id in result.summary
            status: BenchmarkJobStatus = 'completed' if succeeded and error is None else 'failed'
            message = error.message if error else None
            if not succeeded and error is None:
                message = 'agent backend returned no result for this benchmark'
            self._update_benchmark(
                job_id,
                state.benchmark_id,
                status=status,
                percent=100.0,
                result_available=True,
                message=message,
            )

    def _set_unfinished_benchmarks_failed(self, job_id: str, message: str) -> None:
        job = self.status(job_id, refresh=False)
        for state in job.benchmarks:
            if state.status in {'queued', 'running'}:
                self._update_benchmark(job_id, state.benchmark_id, status='failed', message=message)

    def _set_simple_benchmarks(
        self,
        job_id: str,
        status: BenchmarkJobStatus,
        *,
        result_available: bool = False,
        message: Optional[str] = None,
    ) -> None:
        job = self.status(job_id, refresh=False)
        for state in job.benchmarks:
            self._update_benchmark(
                job_id,
                state.benchmark_id,
                status=status,
                percent=100.0 if status == 'completed' else state.percent,
                result_available=result_available,
                message=message,
            )

    def _set_simple_terminal(self, job_id: str, status: JobStatus, message: Optional[str] = None) -> None:
        job = self.status(job_id, refresh=False)
        progress = job.progress.model_copy(update={'stage': status, 'total_is_estimate': False})
        self._update(job_id, status=status, message=message, progress=progress)
        self._emit(
            job_id,
            f'job.{status}',
            message or f'{job.task_type} task {status}',
            level='error' if status == 'failed' else 'warning',
            data={'status': status, 'task_type': job.task_type},
        )

    def _update(self, job_id: str, **changes) -> None:
        with self._lock:
            current = self._jobs[job_id]
            self._jobs[job_id] = current.model_copy(update={**changes, 'updated_at': datetime.now(timezone.utc)})
            self._persist_job_locked(job_id)

    def _update_progress(self, job_id: str, **changes) -> None:
        """Atomically merge progress events without losing concurrent polling updates."""

        with self._lock:
            current = self._jobs[job_id]
            progress = current.progress.model_copy(update=changes)
            self._jobs[job_id] = current.model_copy(
                update={
                    'progress': progress,
                    'updated_at': datetime.now(timezone.utc),
                }
            )
            self._persist_job_locked(job_id)

    def _emit(self, job_id: str, event_type: str, message: str, **kwargs) -> None:
        self._event_stores[job_id].append(event_type, message, **kwargs)

    def _update_benchmark(self, job_id: str, benchmark_id: str, **changes) -> None:
        with self._lock:
            current = self._jobs[job_id]
            states = []
            found = False
            for state in current.benchmarks:
                if state.benchmark_id == benchmark_id:
                    states.append(state.model_copy(update=changes))
                    found = True
                else:
                    states.append(state)
            if not found:
                raise KeyError(f'benchmark {benchmark_id!r} is not part of job {job_id}')
            self._jobs[job_id] = current.model_copy(
                update={
                    'benchmarks': states,
                    'updated_at': datetime.now(timezone.utc),
                }
            )
            self._persist_job_locked(job_id)

    def _sync_benchmark_results(self, job_id: str, result: EvaluationResult) -> None:
        for item in result.benchmarks:
            current = item.processed_samples
            if current is None:
                current = (item.succeeded_samples or 0) + (item.errored_samples or 0)
            total = item.requested_samples
            percent = round(current * 100 / total, 2) if total else 0.0
            self._update_benchmark(
                job_id,
                item.benchmark_id,
                status=item.status,
                current=current,
                total=total,
                percent=percent,
                result_available=True,
                message=', '.join(item.error_codes) or None,
            )

    def _apply_progress_event(self, job_id: str, event: dict) -> None:
        event_name = event.get('event')
        if event.get('benchmark_id') and event.get('result') is not None:
            payload = dict(event['result'])
            if event.get('error'):
                payload['_error'] = event['error']
            self._save_unit_result(job_id, event['benchmark_id'], payload)
        if event_name == 'plan':
            planned = event.get('planned_samples')
            self._update_progress(
                job_id,
                total=planned,
                total_is_estimate=planned is not None,
                total_groups=event.get('total_groups'),
            )
        elif event_name == 'group_started':
            self._update_progress(
                job_id,
                current_group=event.get('group_index'),
                current_group_benchmarks=list(event.get('benchmarks') or []),
            )
        elif event_name == 'group_completed':
            self._update_progress(
                job_id,
                completed_groups=int(event.get('completed_groups') or 0),
                current_group=None,
                current_group_benchmarks=[],
            )
        elif event_name == 'benchmark_started':
            benchmark_id = event['benchmark_id']
            self._update_benchmark(job_id, benchmark_id, status='running')
            self._emit(
                job_id,
                'benchmark.started',
                f'benchmark {benchmark_id} started',
                data={'benchmark_id': benchmark_id},
            )
        elif event_name == 'benchmark_progress':
            benchmark_id = event['benchmark_id']
            current = int(event.get('current') or 0)
            total = event.get('total')
            percent = float(event.get('percent') or 0.0)
            if event.get('stage'):
                request = self._requests[job_id]
                if isinstance(request, EvaluationRequest):
                    job = self.status(job_id, refresh=False)
                    stage, _ = self._progress_stage(event, request, job.status)
                    if stage != job.status:
                        self._set_stage(job_id, stage)
            self._update_benchmark(
                job_id,
                benchmark_id,
                current=current,
                total=total,
                percent=percent,
            )
            self._emit(
                job_id,
                'benchmark.progress_updated',
                f'benchmark {benchmark_id} progress updated',
                data={
                    'benchmark_id': benchmark_id,
                    'completed_samples': current,
                    'total_samples': total,
                    'percent': percent,
                },
            )
        elif event_name == 'benchmark_completed':
            benchmark_id = event['benchmark_id']
            current = event.get('current')
            total = event.get('total')
            changes = {'status': 'completed', 'result_available': True}
            if current is not None:
                changes['current'] = int(current)
            if total is not None:
                changes['total'] = int(total)
            if event.get('percent') is not None:
                changes['percent'] = float(event['percent'])
            self._update_benchmark(job_id, benchmark_id, **changes)
            self._emit(
                job_id,
                'benchmark.completed',
                f'benchmark {benchmark_id} completed',
                data={'benchmark_id': benchmark_id},
            )
        elif event_name == 'benchmark_failed':
            benchmark_id = event['benchmark_id']
            error = event.get('error') or {}
            changes = {
                'status': 'failed',
                'result_available': True,
                'message': error.get('message'),
            }
            if event.get('current') is not None:
                changes['current'] = int(event['current'])
            if event.get('total') is not None:
                changes['total'] = int(event['total'])
            if event.get('percent') is not None:
                changes['percent'] = float(event['percent'])
            self._update_benchmark(job_id, benchmark_id, **changes)
            self._emit(
                job_id,
                'benchmark.failed',
                f'benchmark {benchmark_id} failed',
                level='error',
                data={'benchmark_id': benchmark_id, 'error': error},
            )
        elif event_name == 'benchmark_cancelled':
            benchmark_id = event['benchmark_id']
            self._update_benchmark(
                job_id,
                benchmark_id,
                status='cancelled',
                result_available=True,
                message=event.get('reason'),
            )
            self._emit(
                job_id,
                'benchmark.cancelled',
                f'benchmark {benchmark_id} cancelled',
                level='warning',
                data={'benchmark_id': benchmark_id, 'reason': event.get('reason')},
            )

    def _set_terminal(self, job_id: str, status: JobStatus, message: Optional[str] = None) -> None:
        self._refresh_progress(job_id)
        job = self.status(job_id, refresh=False)
        progress = job.progress.model_copy(
            update={
                'stage': status,
                'total_is_estimate': False,
                'current_benchmark': None,
                'current_group': None,
                'current_group_benchmarks': [],
            }
        )
        self._update(job_id, status=status, message=message, progress=progress)
        self._emit(
            job_id,
            f'job.{status}',
            message or f'evaluation {status}',
            level='error' if status == 'failed' else 'warning',
            data={'status': status},
        )

    @staticmethod
    def _progress_stage(data: dict, request: EvaluationRequest, fallback: JobStatus):
        stage_data = data.get('stage') or {}
        nodes = [stage_data]
        nodes.extend(stage_data.get('children') or [])
        running = next((node for node in reversed(nodes) if node.get('status') == 'running'), stage_data)
        name = str(running.get('name') or '').lower()
        if 'predict' in name:
            stage = 'running_model'
        elif 'review' in name:
            stage = 'running_judge' if request.judge else 'scoring'
        elif 'score' in name or 'aggregat' in name:
            stage = 'scoring'
        elif 'report' in name:
            stage = 'generating_report'
        else:
            stage = fallback
        return stage, stage_data.get('label')

    @staticmethod
    def _log_progress_fallback(root: Path, fallback: JobStatus, judge_enabled: bool = False):
        """Infer the current stage from the newest event on older EvalScope versions."""

        logs = sorted(root.glob('**/eval_log.log'), key=lambda path: path.stat().st_mtime, reverse=True)
        if not logs:
            return fallback, None
        try:
            lines = logs[0].read_text(encoding='utf-8', errors='replace').splitlines()[-300:]
        except OSError:
            return fallback, None

        current_benchmark = None
        for line in reversed(lines):
            match = re.search(r'Start loading benchmark dataset:\s*([^\s]+)', line)
            if not match:
                match = re.search(r'Evaluating\[([^\]]+)\]', line)
            if match:
                current_benchmark = match.group(1).lower()
                break

        last_aggregate = max(
            (
                index
                for index, line in enumerate(lines)
                if 'predictions complete, aggregating scores' in line or 'Aggregating scores for subset:' in line
            ),
            default=-1,
        )
        model_creations = [index for index, line in enumerate(lines) if 'Creating model ' in line]
        if judge_enabled and len(model_creations) >= 2 and model_creations[-1] > last_aggregate:
            return 'running_judge', current_benchmark

        # Read backwards so an old "Generating report" line cannot override a
        # newer benchmark's loading or prediction event.
        for line in reversed(lines):
            if re.search(r'Evaluating\[[^\]]+\]', line):
                return 'running_model', current_benchmark
            if 'Loading model for prediction' in line or 'Model loaded successfully' in line:
                return 'running_model', current_benchmark
            if 'predictions complete, aggregating scores' in line or 'Aggregating scores for subset:' in line:
                return 'scoring', current_benchmark
            if 'Generating report' in line:
                return 'generating_report', current_benchmark
            if 'Start loading benchmark dataset:' in line:
                return 'loading_dataset', current_benchmark
        return fallback, current_benchmark

    @staticmethod
    def _completed_sample_count(root: Path) -> int:
        """Count samples covered by reports that have already been finalized."""

        completed = 0
        for path in root.glob('**/reports/*/*.json'):
            try:
                report = json.loads(path.read_text(encoding='utf-8'))
                execution = report.get('execution_summary') or {}
                completed += int(execution.get('requested') or report.get('num') or 0)
            except (OSError, ValueError, TypeError):
                continue
        return completed

    def _refresh_progress(self, job_id: str) -> None:
        request = self._requests[job_id]
        if not isinstance(request, EvaluationRequest):
            return
        root = Path(request.work_dir or Path('outputs') / 'agent-api' / job_id)
        files = list(root.glob('**/progress.json'))
        if not files:
            return
        processed = total = 0
        snapshots = []
        for path in files:
            try:
                data = json.loads(path.read_text(encoding='utf-8'))
                processed += int(data.get('processed_count') or 0)
                total += int(data.get('total_count') or 0)
                snapshots.append((path.stat().st_mtime, data))
            except (OSError, ValueError):
                continue
        if not snapshots:
            return
        job = self.status(job_id, refresh=False)
        # A multi-group task must not advertise the first group's total as the
        # whole task total. Prefer the stable plan total. If it is unknowable
        # (full/fractional datasets), expose no total until all groups exist.
        if job.progress.total is not None:
            display_total = job.progress.total
            total_is_estimate = job.progress.total_is_estimate
        elif job.progress.total_groups is not None and len(snapshots) < job.progress.total_groups:
            display_total = None
            total_is_estimate = False
        else:
            display_total = total or None
            total_is_estimate = False
        percent = round(processed * 100 / display_total, 1) if display_total else 0.0
        if total_is_estimate:
            percent = min(percent, 99.9)
        _, latest = max(snapshots, key=lambda item: item[0])
        if latest.get('stage'):
            stage, current_benchmark = self._progress_stage(latest, request, job.status)
        else:
            stage, current_benchmark = self._log_progress_fallback(
                root, job.status, judge_enabled=request.judge is not None
            )
            # Older EvalScope releases only persist the loading event while
            # prediction is in progress. Once the global processed count moves
            # beyond finalized reports, the current benchmark is generating.
            if stage == 'loading_dataset' and processed > self._completed_sample_count(root):
                stage = 'running_model'
        # A progress refresh may race with a whole-job cancellation request.
        # Keep the acknowledgement visible until the worker has actually
        # stopped and publishes the terminal ``cancelled`` state.
        cancel_event = self._cancel_events.get(job_id)
        if cancel_event is not None and cancel_event.is_set():
            stage = 'cancellation_requested'
        self._update(
            job_id,
            status=stage,
            progress=job.progress.model_copy(
                update={
                    'current': processed,
                    'total': display_total,
                    'percent': percent,
                    'total_is_estimate': total_is_estimate,
                    'current_benchmark': current_benchmark,
                    'stage': stage,
                }
            ),
        )

    def status(self, job_id: str, refresh: bool = True) -> EvaluationJob:
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f'unknown job_id: {job_id}')
            terminal = self._jobs[job_id].status in {
                'completed',
                'partial_success',
                'failed',
                'cancelled',
                'interrupted',
            }
            task_type = self._jobs[job_id].task_type
        if refresh and not terminal and task_type == 'capability':
            self._refresh_progress(job_id)
        with self._lock:
            return self._jobs[job_id].model_copy(deep=True)

    def result(self, job_id: str) -> Optional[TaskResult]:
        return self.status(job_id).result

    def cancel(self, job_id: str, benchmarks: Optional[List[str]] = None) -> bool:
        if job_id not in self._cancel_events:
            raise KeyError(f'unknown job_id: {job_id}')
        job = self.status(job_id, refresh=False)
        if job.status in {'completed', 'partial_success', 'failed', 'cancelled'}:
            return False
        if job.task_type != 'capability':
            if benchmarks:
                raise ValueError('benchmark-level cancellation is only supported for capability tasks')
            future = self._futures.get(job_id)
            with self._lock:
                if self._cancel_events[job_id].is_set():
                    return True
                if self._store is not None:
                    self._store.set_cancel_requested(job_id)
                self._update(job_id, status='cancellation_requested', message='cancellation requested')
                for state in job.benchmarks:
                    if state.status in {'queued', 'running'}:
                        self._update_benchmark(job_id, state.benchmark_id, status='cancellation_requested')
                self._cancel_events[job_id].set()
            self._emit(
                job_id,
                'job.cancellation_requested',
                f'{job.task_type} task cancellation requested',
                level='warning',
                data={'task_type': job.task_type},
            )
            if future is None or future.cancel():
                self._finalize_simple_cancellation(job_id, message='cancelled before execution')
            return True
        requested = list(benchmarks or [])
        if requested:
            unknown = sorted(set(requested) - set(self._benchmark_cancel_events[job_id]))
            if unknown:
                raise KeyError(f'benchmarks not part of job {job_id}: {", ".join(unknown)}')
            accepted = False
            state_by_id = {state.benchmark_id: state for state in job.benchmarks}
            for benchmark_id in requested:
                if state_by_id[benchmark_id].status in {'completed', 'partial_success', 'failed', 'cancelled'}:
                    continue
                if self._store is not None:
                    self._store.set_unit_cancel_requested(job_id, benchmark_id)
                self._benchmark_cancel_events[job_id][benchmark_id].set()
                self._update_benchmark(job_id, benchmark_id, status='cancellation_requested')
                self._emit(
                    job_id,
                    'benchmark.cancellation_requested',
                    f'cancellation requested for benchmark {benchmark_id}',
                    level='warning',
                    data={'benchmark_id': benchmark_id},
                )
                accepted = True
            return accepted

        if self._store is not None:
            self._store.set_cancel_requested(job_id)
        self._cancel_events[job_id].set()
        self._emit(job_id, 'job.cancellation_requested', 'evaluation cancellation requested', level='warning')
        self._update(job_id, status='cancellation_requested', message='cancellation requested')
        for state in job.benchmarks:
            if state.status in {'queued', 'running'}:
                self._update_benchmark(job_id, state.benchmark_id, status='cancellation_requested')
        # Do not cancel the executor Future itself. Let the worker observe the
        # cancellation event and create a complete result containing every
        # requested benchmark, including items cancelled before they started.
        return True

    def events(self, job_id: str, after_cursor: int = 0, limit: int = 100) -> EventPage:
        if job_id not in self._event_stores:
            raise KeyError(f'unknown job_id: {job_id}')
        return self._event_stores[job_id].page(after_cursor=after_cursor, limit=limit)


_DEFAULT_MANAGER = EvaluationJobManager()


def submit_evaluation(request: EvaluationRequest, resolver: CredentialResolver) -> str:
    return _DEFAULT_MANAGER.submit(request, resolver)


def get_evaluation_status(job_id: str) -> EvaluationJob:
    return _DEFAULT_MANAGER.status(job_id)


def get_evaluation_result(job_id: str) -> Optional[EvaluationResult]:
    return _DEFAULT_MANAGER.result(job_id)


def cancel_evaluation(job_id: str, benchmarks: Optional[List[str]] = None) -> bool:
    return _DEFAULT_MANAGER.cancel(job_id, benchmarks=benchmarks)


def get_evaluation_events(job_id: str, after_cursor: int = 0, limit: int = 100) -> EventPage:
    return _DEFAULT_MANAGER.events(job_id, after_cursor=after_cursor, limit=limit)
