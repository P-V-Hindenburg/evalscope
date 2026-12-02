from unittest.mock import patch

from evalscope.agent_api import EvaluationRequest, ModelTarget, preflight_evaluation


def test_preflight_can_run_without_network_calls():
    request = EvaluationRequest(
        target=ModelTarget(model_id='m', api_url='https://example.test/v1', credential_ref='key'),
        benchmarks=['gsm8k'],
        runtime={'minimum_free_disk_bytes': 0},
    )
    result = preflight_evaluation(request, lambda _: 'secret', check_network=False)
    assert result.ok is True
    assert {item.name for item in result.checks} >= {'request', 'credentials', 'disk_space'}


def test_preflight_reports_selected_benchmark_optional_dependency():
    request = EvaluationRequest(
        target=ModelTarget(model_id='m', api_url='http://127.0.0.1:8000/v1', credential_ref='key'),
        benchmarks=['ifeval'],
        runtime={'minimum_free_disk_bytes': 0},
    )

    with patch('evalscope.agent_api.preflight.importlib.util.find_spec', return_value=None):
        result = preflight_evaluation(request, lambda _: 'secret', check_network=False)

    assert result.ok is False
    assert result.errors[0].code == 'BENCHMARK_DEPENDENCY_MISSING'
    assert result.errors[0].benchmarks == ['ifeval']
    assert 'langdetect' in result.errors[0].message


def test_preflight_does_not_check_unselected_benchmark_dependencies():
    request = EvaluationRequest(
        target=ModelTarget(model_id='m', api_url='http://127.0.0.1:8000/v1', credential_ref='key'),
        benchmarks=['gsm8k'],
        runtime={'minimum_free_disk_bytes': 0},
    )

    with patch('evalscope.agent_api.preflight.importlib.util.find_spec', return_value=None):
        result = preflight_evaluation(request, lambda _: 'secret', check_network=False)

    assert result.ok is True
