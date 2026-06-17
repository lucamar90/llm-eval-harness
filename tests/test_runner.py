"""Integration tests: load the example suite and run it with the mock provider."""

from pathlib import Path

from llm_eval.providers import get_provider
from llm_eval.report import to_json
from llm_eval.runner import load_suite, run_eval

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "capitals.yaml"


def _run_example():
    name, cases = load_suite(EXAMPLE)
    answers = {c.prompt: (c.mock_response or "") for c in cases}
    return run_eval(name, cases, get_provider("mock", answers=answers))


def test_example_suite_summary():
    report = _run_example()
    assert report.total == 6
    # Only the Australia case is designed to fail in mock mode.
    assert report.passed == 5
    assert round(report.pass_rate, 2) == 0.83


def test_case_passes_only_when_all_graders_pass():
    report = _run_example()
    by_id = {r.case_id: r for r in report.results}
    assert by_id["capital_france"].passed is True
    assert by_id["capital_australia"].passed is False
    # The failing case has two graders, both failing -> score 0.0.
    assert by_id["capital_australia"].score == 0.0


def test_json_report_is_serialisable():
    import json

    report = _run_example()
    payload = json.loads(to_json(report))
    assert payload["summary"]["total"] == 6
    assert payload["summary"]["passed"] == 5
    assert len(payload["results"]) == 6
