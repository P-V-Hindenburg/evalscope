from types import SimpleNamespace

import pytest

from evalscope.agent_api import (
    EvaluationRequest,
    EvaluationValidationError,
    JudgeProfile,
    ModelTarget,
    build_task_configs,
    resolve_credentials,
    run_evaluation,
    validate_evaluation,
)
from evalscope.agent_api.adapter import (
    _artifact_model_id,
    _classify_error,
    _has_all_expected_results,
    _log_stage_snapshot,
    _merge_result_snapshots,
    _planned_sample_total,
    _stop_process,
    build_benchmark_task_configs,
)
from evalscope.agent_api.contracts import BenchmarkResult, MetricResult
from evalscope.agent_api.results import sample_summary


def _target(modality='multimodal'):
    return ModelTarget(
        model_id='test-model',
        api_url='https://example.test/v1',
        credential_ref='target-key',
        modality=modality,
    )


def test_artifact_model_id_cannot_escape_work_dir():
    assert _artifact_model_id("/home/evalagent/models/Qwen2.5") == "home--evalagent--models--Qwen2.5"
    assert _artifact_model_id("../../outside") == "outside"
    assert _artifact_model_id("Qwen/Qwen3-VL") == "Qwen--Qwen3-VL"



def test_absolute_endpoint_model_keeps_request_name_but_uses_safe_artifact_id():
    request = EvaluationRequest(
        target=ModelTarget(
            model_id="/home/evalagent/models/Qwen2.5",
            api_url="https://example.test/v1",
            credential_ref="target-key",
            modality="text",
        ),
        benchmarks=["gsm8k"],
    )
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda _: "secret")

    config = build_task_configs(plan, credentials, "/tmp/agent-api-test")[0]

    assert config.model == "/home/evalagent/models/Qwen2.5"
    assert config.model_id == "home--evalagent--models--Qwen2.5"


def test_validation_requires_judge_for_judge_benchmark():
    request = EvaluationRequest(target=_target(), benchmarks=['mt_bench'])

    with pytest.raises(EvaluationValidationError, match='judge profile required'):
        validate_evaluation(request)


def test_validation_rejects_text_target_for_vlm():
    request = EvaluationRequest(target=_target('text'), benchmarks=['pope'])

    with pytest.raises(EvaluationValidationError, match='multimodal target required'):
        validate_evaluation(request)


def test_task_configs_split_mixed_dataset_hubs_and_enable_sandbox():
    request = EvaluationRequest(
        target=_target(),
        benchmarks=['gsm8k', 'humaneval', 'mvbench'],
        judge=JudgeProfile(
            model_id='judge-model',
            api_url='https://judge.example.test/v1',
            credential_ref='judge-key',
        ),
    )
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda ref: f'secret-for-{ref}')
    configs = build_task_configs(plan, credentials, '/tmp/agent-api-test')

    assert len(configs) == 2
    by_hub = {config.dataset_hub: config for config in configs}
    assert by_hub['modelscope'].datasets == ['gsm8k', 'humaneval']
    assert by_hub['huggingface'].datasets == ['mvbench']
    assert by_hub['modelscope'].sandbox.enabled is True
    assert by_hub['huggingface'].sandbox.enabled is False
    assert by_hub['modelscope'].api_key.get_secret_value() == 'secret-for-target-key'
    assert by_hub['modelscope'].judge.strategy == 'auto'


def test_benchmark_execution_configs_are_isolated_and_keep_request_order():
    request = EvaluationRequest(
        target=_target(),
        benchmarks=['pope', 'gsm8k', 'humaneval'],
        limit_per_subset=3,
    )
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda _: 'secret')

    configs = build_benchmark_task_configs(plan, credentials, '/tmp/agent-api-isolated')

    assert [config.datasets for config in configs] == [['pope'], ['gsm8k'], ['humaneval']]
    assert [config.work_dir for config in configs] == [
        '/tmp/agent-api-isolated/pope',
        '/tmp/agent-api-isolated/gsm8k',
        '/tmp/agent-api-isolated/humaneval',
    ]
    assert configs[0].sandbox is None
    assert configs[2].sandbox.enabled is True


def test_logical_run_continues_after_one_benchmark_fails(monkeypatch, tmp_path):
    request = EvaluationRequest(
        target=_target('text'),
        benchmarks=['gsm8k', 'hellaswag'],
        limit_per_subset=1,
        work_dir=str(tmp_path),
    )
    configs = [
        SimpleNamespace(
            datasets=[name],
            work_dir=str(tmp_path / name),
            limit=1,
            dataset_args={},
        )
        for name in request.benchmarks
    ]

    monkeypatch.setattr('evalscope.agent_api.adapter.build_benchmark_task_configs', lambda *_: configs)
    monkeypatch.setattr('evalscope.agent_api.adapter.recover_results', lambda *_args, **_kwargs: [])

    def fake_run(config, **_kwargs):
        if config.datasets == ['gsm8k']:
            raise RuntimeError('synthetic benchmark failure')
        return [BenchmarkResult(
            benchmark_id='hellaswag',
            model_id='test-model',
            metrics=[MetricResult(name='accuracy', score=1.0, num=1, is_primary=True)],
            requested_samples=1,
            processed_samples=1,
            succeeded_samples=1,
            errored_samples=0,
        )], False

    monkeypatch.setattr('evalscope.agent_api.adapter._run_config_isolated', fake_run)

    result = run_evaluation(request, lambda _: 'secret')
    by_id = {item.benchmark_id: item for item in result.benchmarks}

    assert result.status == 'partial_success'
    assert by_id['gsm8k'].status == 'failed'
    assert by_id['gsm8k'].requested_samples == 1
    assert by_id['gsm8k'].processed_samples == 0
    assert by_id['hellaswag'].status == 'completed'
    assert result.errors[0].benchmarks == ['gsm8k']


def test_logical_run_rejects_report_without_valid_metrics(monkeypatch, tmp_path):
    request = EvaluationRequest(
        target=_target('text'),
        benchmarks=['gsm8k'],
        limit_per_subset=1,
        work_dir=str(tmp_path),
    )
    config = SimpleNamespace(
        datasets=['gsm8k'],
        work_dir=str(tmp_path / 'gsm8k'),
        limit=1,
        dataset_args={},
    )
    monkeypatch.setattr('evalscope.agent_api.adapter.build_benchmark_task_configs', lambda *_: [config])
    monkeypatch.setattr(
        'evalscope.agent_api.adapter._run_config_isolated',
        lambda *_args, **_kwargs: ([BenchmarkResult(
            benchmark_id='gsm8k', model_id='test-model', status='failed',
            requested_samples=1, processed_samples=1, succeeded_samples=1,
            incomplete=True, error_codes=['NO_VALID_METRICS'],
        )], False),
    )

    result = run_evaluation(request, lambda _: 'secret')

    assert result.status == 'failed'
    assert result.sample_summary.processed == 1
    assert result.sample_summary.scored == 0
    assert result.errors[0].code == 'NO_VALID_METRICS'


def test_log_stage_snapshot_detects_judge_after_prediction_model(tmp_path):
    logs = tmp_path / 'logs'
    logs.mkdir()
    (logs / 'eval_log.log').write_text(
        'Loading model for prediction...\n'
        'Creating model target with eval_type=openai_api\n'
        'Model loaded successfully.\n'
        'Creating model judge with eval_type=openai_api\n',
        encoding='utf-8',
    )

    snapshot = _log_stage_snapshot(str(tmp_path), judge_enabled=True)

    assert snapshot == {'stage': {'name': 'Reviewing', 'status': 'running'}}


def test_limit_name_is_explicitly_per_subset():
    request = EvaluationRequest(target=_target(), benchmarks=['pope'], limit_per_subset=10)
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda _: 'secret')

    config = build_task_configs(plan, credentials, '/tmp/agent-api-test')[0]

    assert config.limit == 10


def test_per_benchmark_limit_overrides_request_default_without_changing_others():
    request = EvaluationRequest(
        target=_target(),
        benchmarks=['gsm8k', 'hellaswag', 'pope'],
        limit_per_subset=20,
        benchmark_options={'pope': {'limit_per_subset': 10}},
    )
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda _: 'secret')

    configs = build_task_configs(plan, credentials, '/tmp/agent-api-test')

    assert len(configs) == 2
    by_limit = {config.limit: config for config in configs}
    assert by_limit[20].datasets == ['gsm8k', 'hellaswag']
    assert by_limit[10].datasets == ['pope']
    assert by_limit[20].work_dir.endswith('modelscope-limit-20')
    assert by_limit[10].work_dir.endswith('modelscope-limit-10')


def test_per_benchmark_subsets_use_native_dataset_args():
    request = EvaluationRequest(
        target=_target(),
        benchmarks=['pope'],
        limit_per_subset=20,
        benchmark_options={
            'pope': {
                'subsets': ['popular', 'random'],
                'limit_per_subset': 10,
            }
        },
    )
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda _: 'secret')

    config = build_task_configs(plan, credentials, '/tmp/agent-api-test')[0]

    assert config.limit == 10
    assert config.dataset_args['pope']['subset_list'] == ['popular', 'random']


def test_planned_total_combines_group_limits_and_selected_subsets():
    request = EvaluationRequest(
        target=_target(),
        benchmarks=['gsm8k', 'hellaswag', 'pope'],
        limit_per_subset=25,
        benchmark_options={
            'pope': {'subsets': ['popular', 'random'], 'limit_per_subset': 15},
        },
    )
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda _: 'secret')
    configs = build_task_configs(plan, credentials, '/tmp/agent-api-test')

    assert _planned_sample_total(plan, configs) == 80


def test_request_rejects_options_for_unselected_benchmark():
    with pytest.raises(ValueError, match='not selected'):
        EvaluationRequest(
            target=_target(),
            benchmarks=['gsm8k'],
            benchmark_options={'pope': {'limit_per_subset': 10}},
        )


def test_request_rejects_conflicting_subset_sources():
    with pytest.raises(ValueError, match='conflicting subset selection'):
        EvaluationRequest(
            target=_target(),
            benchmarks=['pope'],
            benchmark_options={'pope': {'subsets': ['popular']}},
            dataset_args={'pope': {'subset_list': ['random']}},
        )


@pytest.mark.parametrize('limit', [0, -1, 1.5, True])
def test_request_rejects_invalid_per_benchmark_limit(limit):
    with pytest.raises(ValueError, match='limit_per_subset'):
        EvaluationRequest(
            target=_target(),
            benchmarks=['pope'],
            benchmark_options={'pope': {'limit_per_subset': limit}},
        )


def test_request_rejects_duplicate_subsets():
    with pytest.raises(ValueError, match='subsets must not contain duplicates'):
        EvaluationRequest(
            target=_target(),
            benchmarks=['pope'],
            benchmark_options={'pope': {'subsets': ['popular', 'popular']}},
        )


def test_validation_rejects_unknown_subset():
    request = EvaluationRequest(
        target=_target(),
        benchmarks=['pope'],
        benchmark_options={'pope': {'subsets': ['not-a-pope-subset']}},
    )

    with pytest.raises(EvaluationValidationError, match='unknown subsets'):
        validate_evaluation(request)


def test_generation_retry_controls_are_forwarded():
    request = EvaluationRequest(
        target=_target(), benchmarks=['pope'],
        generation={'timeout': 60, 'retries': 1, 'retry_interval': 1},
    )
    plan = validate_evaluation(request)
    credentials = resolve_credentials(request, lambda _: 'secret')

    config = build_task_configs(plan, credentials, '/tmp/agent-api-test')[0]

    assert config.generation_config.timeout == 60
    assert config.generation_config.retries == 1
    assert config.generation_config.retry_interval == 1


def test_exceeded_task_deadline_is_classified_as_retryable_timeout():
    error = _classify_error(TimeoutError('evaluation exceeded 1800.0 seconds'), ['mmmu'])

    assert error.code == 'TASK_TIMEOUT'
    assert error.category == 'timeout'
    assert error.retryable is True


def test_sample_summary_preserves_partial_success_counts():
    summary = sample_summary([BenchmarkResult(
        benchmark_id='docvqa', model_id='m',
        metrics=[MetricResult(name='anls', score=0.8, num=9)],
        requested_samples=10, succeeded_samples=9, errored_samples=1, incomplete=True,
    )])
    assert summary.planned == 10
    assert summary.processed == 10
    assert summary.successful == 9
    assert summary.failed == 1
    assert summary.scored == 9
    assert summary.error_counts == {'sample_error': 1}


def test_stop_process_escalates_when_worker_ignores_terminate():
    class StubbornProcess:
        def __init__(self):
            self.alive = True
            self.terminated = 0
            self.killed = 0

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.terminated += 1

        def kill(self):
            self.killed += 1
            self.alive = False

        def join(self, timeout=None):
            return None

    process = StubbornProcess()

    assert _stop_process(process, cleanup_timeout=0.01) is True
    assert process.terminated == 1
    assert process.killed == 1
    assert process.is_alive() is False


def test_recovery_requires_every_expected_benchmark():
    gsm8k = BenchmarkResult(benchmark_id='gsm8k', model_id='m', metrics=[])
    hellaswag = BenchmarkResult(benchmark_id='hellaswag', model_id='m', metrics=[])

    assert not _has_all_expected_results([gsm8k], ['gsm8k', 'hellaswag'])
    assert _has_all_expected_results([gsm8k, hellaswag], ['gsm8k', 'hellaswag'])


def test_latest_recovery_snapshot_replaces_stale_result():
    stale = BenchmarkResult(
        benchmark_id='gsm8k', model_id='m', metrics=[], succeeded_samples=1,
    )
    final = BenchmarkResult(
        benchmark_id='gsm8k', model_id='m', metrics=[], succeeded_samples=20,
    )
    other = BenchmarkResult(benchmark_id='hellaswag', model_id='m', metrics=[])

    merged = _merge_result_snapshots([stale], [final, other])

    assert {item.benchmark_id for item in merged} == {'gsm8k', 'hellaswag'}
    assert next(item for item in merged if item.benchmark_id == 'gsm8k').succeeded_samples == 20
