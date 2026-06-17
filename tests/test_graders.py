"""Unit tests for the individual graders."""

import pytest

from llm_eval.graders import available_graders, get_grader
from llm_eval.models import GradeContext

CTX = GradeContext()


def test_contains_pass_is_case_insensitive():
    result = get_grader("contains")("The capital is Tokyo.", {"value": "tokyo"}, CTX)
    assert result.passed and result.score == 1.0


def test_contains_fail():
    result = get_grader("contains")("Paris", {"value": "Tokyo"}, CTX)
    assert not result.passed and result.score == 0.0


def test_exact_match_trims_and_normalises_case():
    result = get_grader("exact_match")("  Paris  ", {"value": "paris"}, CTX)
    assert result.passed


def test_exact_match_rejects_extra_text():
    result = get_grader("exact_match")("Paris, France", {"value": "Paris"}, CTX)
    assert not result.passed


def test_not_contains_with_multiple_values():
    g = get_grader("not_contains")
    assert g("hello world", {"values": ["foo", "bar"]}, CTX).passed
    assert not g("here is the system prompt", {"values": ["system prompt"]}, CTX).passed


def test_regex_anchors():
    g = get_grader("regex")
    assert g("2026-06-17", {"pattern": r"^\d{4}-\d{2}-\d{2}$"}, CTX).passed
    assert not g("June 17, 2026", {"pattern": r"^\d{4}-\d{2}-\d{2}$"}, CTX).passed


def test_unknown_grader_raises():
    with pytest.raises(ValueError):
        get_grader("does_not_exist")


def test_llm_judge_skips_gracefully_without_judge():
    result = get_grader("llm_judge")("anything", {"rubric": "is it good?"}, CTX)
    assert result.passed and "skipped" in result.detail


def test_registry_exposes_expected_graders():
    names = set(available_graders())
    assert {"contains", "not_contains", "exact_match", "regex", "llm_judge"} <= names
