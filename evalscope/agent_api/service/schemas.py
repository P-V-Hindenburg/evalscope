"""HTTP-only request and response contracts."""

from datetime import datetime
from typing import Annotated, Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..contracts import (
    BenchmarkOptions,
    EvaluationRequest,
    GenerationOptions,
    JudgeProfile,
    ModelTarget,
    RuntimeOptions,
)
from ..events import RunEvent
from ..jobs import BenchmarkJobState, EvaluationJob, JobProgress, JobStatus, TaskType
from ..schemas.agent import AgentBenchmarkOptions, AgentEvaluationConfig
from ..schemas.performance import PerformanceTarget, PerformanceTestConfig


class HttpApiModel(BaseModel):
    """Strict base model for the cross-service HTTP contract."""

    model_config = ConfigDict(extra='forbid')


class HttpEvaluationRequest(HttpApiModel):
    """Remote-safe subset of EvaluationRequest.

    Server filesystem fields are intentionally absent. The service owns work
    directories and cache paths.
    """

    target: ModelTarget
    benchmarks: List[str] = Field(min_length=1)
    limit_per_subset: Optional[int | float] = None
    benchmark_options: dict[str, BenchmarkOptions] = Field(default_factory=dict)
    dataset_hub: Optional[Literal['modelscope', 'huggingface']] = None
    generation: GenerationOptions = Field(default_factory=GenerationOptions)
    runtime: RuntimeOptions = Field(default_factory=RuntimeOptions)
    judge: Optional[JudgeProfile] = None
    eval_batch_size: int = Field(default=1, ge=1)
    ignore_errors: bool = True
    seed: int = 42

    def to_domain(self) -> EvaluationRequest:
        """Validate with the canonical domain contract."""

        return EvaluationRequest.model_validate(self.model_dump())


class HttpAgentBenchmarkOptions(HttpApiModel):
    """Remote-safe Agent dataset selection for one benchmark."""

    subsets: Optional[List[str]] = None
    limit_per_subset: Optional[int | float] = None

    def to_domain(self) -> AgentBenchmarkOptions:
        """Convert safe HTTP fields to the Agent backend contract."""

        return AgentBenchmarkOptions.model_validate(self.model_dump())


class HttpAgentEvaluationConfig(HttpApiModel):
    """Remote-safe Agent evaluation parameters without server paths or cache controls."""

    target: ModelTarget
    benchmarks: List[str] = Field(min_length=1)
    benchmark_options: Dict[str, HttpAgentBenchmarkOptions] = Field(default_factory=dict)
    limit_per_subset: Optional[int | float] = None
    dataset_hub: Literal['modelscope', 'huggingface'] = 'modelscope'
    generation: GenerationOptions = Field(default_factory=GenerationOptions)
    eval_batch_size: int = Field(default=1, ge=1)
    repeats: int = Field(default=1, ge=1)
    ignore_errors: bool = True
    seed: int = 42

    @model_validator(mode='after')
    def _validate_domain_fields(self) -> 'HttpAgentEvaluationConfig':
        self.to_domain()
        return self

    def to_domain(self, *, work_dir: str = 'outputs/agent_evaluation') -> AgentEvaluationConfig:
        """Build the backend config while keeping the output path server-owned."""

        payload = self.model_dump()
        payload['work_dir'] = work_dir
        return AgentEvaluationConfig.model_validate(payload)


class HttpPerformanceTarget(HttpApiModel):
    """Remote-safe performance target without a server tokenizer path."""

    model_id: str
    api_url: str
    credential_ref: str
    api: str = 'openai'


class HttpPerformanceTestConfig(HttpApiModel):
    """Remote-safe load-test parameters without server dataset or output paths."""

    target: HttpPerformanceTarget
    dataset: str = 'openqa'
    number: int | List[int] = 100
    parallel: int | List[int] = 1
    rate: float | List[float] = -1.0
    open_loop: bool = False
    duration: Optional[float] = Field(default=None, gt=0, le=1800)
    warmup_num: int | float = Field(default=0, ge=0)
    stream: bool = True
    max_tokens: int = Field(default=128, ge=1, le=2048)
    min_tokens: Optional[int] = Field(default=None, ge=0, le=2048)
    min_prompt_length: int = Field(default=0, ge=0, le=16384)
    max_prompt_length: int = Field(default=2048, ge=1, le=16384)
    prompt: Optional[str] = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: Optional[int] = 42

    @model_validator(mode='after')
    def _validate_domain_fields(self) -> 'HttpPerformanceTestConfig':
        self.to_domain()
        return self

    def to_domain(self, *, output_dir: str = 'outputs/performance') -> PerformanceTestConfig:
        """Build the backend config while keeping local paths server-owned."""

        payload = self.model_dump()
        payload['target'] = PerformanceTarget.model_validate(payload['target'])
        payload['output_dir'] = output_dir
        return PerformanceTestConfig.model_validate(payload)


class CapabilityJobRequest(HttpApiModel):
    """Unified task submission for LLM/VLM capability evaluation."""

    task_type: Literal['capability']
    config: HttpEvaluationRequest


class AgentJobRequest(HttpApiModel):
    """Unified task submission for Agent evaluation."""

    task_type: Literal['agent']
    config: HttpAgentEvaluationConfig


class PerformanceJobRequest(HttpApiModel):
    """Unified task submission for model performance testing."""

    task_type: Literal['performance']
    config: HttpPerformanceTestConfig


JobRequest = Annotated[
    CapabilityJobRequest | AgentJobRequest | PerformanceJobRequest,
    Field(discriminator='task_type'),
]


class HealthResponse(HttpApiModel):
    status: Literal['ok'] = 'ok'
    service: str = 'evalscope-agent-api'
    version: str
    revision: str
    started_at: datetime
    enabled_backends: List[TaskType]
    unavailable_backends: Dict[TaskType, List[str]] = Field(default_factory=dict)
    environment: Optional[str] = None


class SubmitEvaluationResponse(HttpApiModel):
    job_id: str
    status: JobStatus = 'queued'


class SubmitJobResponse(HttpApiModel):
    """Acknowledgement returned after a unified task is queued."""

    job_id: str
    task_type: TaskType
    status: JobStatus = 'queued'


class EvaluationStatusResponse(HttpApiModel):
    job_id: str
    task_type: TaskType = 'capability'
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    progress: JobProgress
    benchmarks: List[BenchmarkJobState] = Field(default_factory=list)
    result_available: bool = False
    message: Optional[str] = None
    attempt: int = 0
    recovery_reason: Optional[str] = None
    recovery_supported: bool = False

    @classmethod
    def from_job(cls, job: EvaluationJob) -> 'EvaluationStatusResponse':
        """Hide the potentially large result from status polling responses."""

        return cls(
            job_id=job.job_id,
            task_type=job.task_type,
            status=job.status,
            created_at=job.created_at,
            updated_at=job.updated_at,
            progress=job.progress,
            benchmarks=job.benchmarks,
            result_available=job.result is not None,
            message=job.message,
            attempt=job.attempt,
            recovery_reason=job.recovery_reason,
            recovery_supported=job.recovery_supported,
        )


class PendingResultResponse(HttpApiModel):
    job_id: str
    status: JobStatus
    detail: str = 'evaluation result is not ready'


class PendingJobResultResponse(HttpApiModel):
    job_id: str
    task_type: TaskType
    status: JobStatus
    detail: str = 'job result is not ready'


class CancellationResponse(HttpApiModel):
    job_id: str
    accepted: bool
    status: Literal['cancellation_requested'] = 'cancellation_requested'


class JobCancellationResponse(HttpApiModel):
    job_id: str
    accepted: bool
    status: JobStatus


class PartialCancellationRequest(HttpApiModel):
    benchmarks: List[str] = Field(min_length=1)

    @field_validator('benchmarks')
    @classmethod
    def _unique_benchmarks(cls, value: List[str]) -> List[str]:
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError('at least one benchmark is required')
        if len(cleaned) != len(set(cleaned)):
            raise ValueError('benchmarks must not contain duplicates')
        return cleaned


class EventPageResponse(HttpApiModel):
    job_id: str
    events: List[RunEvent]
    next_cursor: int
    has_more: bool


class ApiError(HttpApiModel):
    code: str
    message: str
    retryable: bool = False
    details: Optional[Any] = None


class ApiErrorResponse(HttpApiModel):
    error: ApiError
