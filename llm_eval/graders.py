"""Graders: small functions that score a model response.

A grader is a callable ``(response: str, config: dict, ctx: GradeContext) ->
GraderResult``. Register new graders with the ``@grader("name")`` decorator and
they immediately become usable from suite YAML files via their ``type`` name.

Static graders (``contains``, ``regex``, ...) ignore ``ctx``. The ``llm_judge``
grader uses ``ctx.judge`` to grade with a second model, and degrades gracefully
to a skip when no judge is configured (e.g. offline / mock runs).
"""

from __future__ import annotations

import json
import re
from typing import Callable

from .models import GradeContext, GraderResult

GraderFn = Callable[[str, dict, GradeContext], GraderResult]

_REGISTRY: dict[str, GraderFn] = {}


def grader(name: str) -> Callable[[GraderFn], GraderFn]:
    """Register ``fn`` under ``name`` in the grader registry."""

    def decorator(fn: GraderFn) -> GraderFn:
        _REGISTRY[name] = fn
        return fn

    return decorator


def get_grader(name: str) -> GraderFn:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise ValueError(
            f"Unknown grader {name!r}. Available: {', '.join(available_graders())}"
        ) from None


def available_graders() -> list[str]:
    return sorted(_REGISTRY)


def _norm(text: str, ignore_case: bool) -> str:
    text = text.strip()
    return text.lower() if ignore_case else text


@grader("contains")
def contains(response: str, config: dict, ctx: GradeContext) -> GraderResult:
    """Pass if the response contains the expected substring."""
    expected = config["value"]
    ignore_case = config.get("ignore_case", True)
    ok = _norm(expected, ignore_case) in _norm(response, ignore_case)
    return GraderResult(
        grader="contains",
        passed=ok,
        score=1.0 if ok else 0.0,
        detail=f"expected to contain {expected!r}",
    )


@grader("not_contains")
def not_contains(response: str, config: dict, ctx: GradeContext) -> GraderResult:
    """Pass if the response contains NONE of the forbidden substrings.

    Accepts either ``value`` (single) or ``values`` (list).
    """
    values = config.get("values") or [config["value"]]
    ignore_case = config.get("ignore_case", True)
    hay = _norm(response, ignore_case)
    hits = [v for v in values if _norm(v, ignore_case) in hay]
    ok = not hits
    return GraderResult(
        grader="not_contains",
        passed=ok,
        score=1.0 if ok else 0.0,
        detail="no forbidden terms found" if ok else f"found forbidden: {hits}",
    )


@grader("exact_match")
def exact_match(response: str, config: dict, ctx: GradeContext) -> GraderResult:
    """Pass if the (trimmed) response equals the expected string."""
    expected = config["value"]
    ignore_case = config.get("ignore_case", True)
    ok = _norm(response, ignore_case) == _norm(expected, ignore_case)
    return GraderResult(
        grader="exact_match",
        passed=ok,
        score=1.0 if ok else 0.0,
        detail=f"expected exactly {expected!r}",
    )


@grader("regex")
def regex(response: str, config: dict, ctx: GradeContext) -> GraderResult:
    """Pass if the response matches the given regular expression."""
    pattern = config["pattern"]
    flags = re.IGNORECASE if config.get("ignore_case", True) else 0
    ok = re.search(pattern, response, flags) is not None
    return GraderResult(
        grader="regex",
        passed=ok,
        score=1.0 if ok else 0.0,
        detail=f"expected to match /{pattern}/",
    )


@grader("llm_judge")
def llm_judge(response: str, config: dict, ctx: GradeContext) -> GraderResult:
    """Grade the response with a second model against a free-text rubric.

    Requires a judge provider (``--judge openai|anthropic``). When none is
    configured the grader skips with a pass so suites stay runnable offline.
    """
    if ctx.judge is None:
        return GraderResult(
            grader="llm_judge",
            passed=True,
            score=1.0,
            detail="skipped — no judge provider configured (run with --judge ...)",
        )

    rubric = config["rubric"]
    threshold = float(config.get("threshold", 0.7))
    judge_prompt = (
        "You are grading an AI assistant's answer.\n"
        f"Rubric: {rubric}\n\n"
        f'Answer to grade:\n"""\n{response}\n"""\n\n'
        'Respond with ONLY a JSON object: {"score": <float 0.0-1.0>, "reason": "<short>"}.'
    )
    raw = ctx.judge.complete(judge_prompt, system="You are a strict, fair grader.")
    score, reason = _parse_judge(raw)
    ok = score >= threshold
    return GraderResult(
        grader="llm_judge",
        passed=ok,
        score=score,
        detail=f"judge scored {score:.2f} (threshold {threshold:.2f}) — {reason}",
    )


def _parse_judge(raw: str) -> tuple[float, str]:
    """Extract a 0.0–1.0 score (and reason) from the judge model's output."""
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        data = json.loads(raw[start:end])
        score = max(0.0, min(1.0, float(data.get("score", 0.0))))
        return score, str(data.get("reason", ""))
    except (ValueError, json.JSONDecodeError):
        match = re.search(r"\b(0(?:\.\d+)?|1(?:\.0+)?)\b", raw)
        if match:
            return float(match.group(1)), "parsed score from free text"
        return 0.0, "could not parse judge output"
