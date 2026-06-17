"""Core data structures for the eval harness.

Everything here is a plain dataclass with no third-party dependencies, so the
data model is easy to import, serialise and reason about.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class GraderSpec:
    """A single grading rule attached to a test case.

    ``type`` selects the grader (see ``llm_eval.graders``); ``config`` holds the
    grader-specific options, e.g. ``{"value": "Paris", "ignore_case": True}``.
    """

    type: str
    config: dict[str, Any] = field(default_factory=dict)


@dataclass
class TestCase:
    """One prompt to send to the model plus the rules its answer must satisfy."""

    id: str
    prompt: str
    graders: list[GraderSpec]
    system: str | None = None
    # Consumed only by the offline MockProvider so demos and CI are reproducible
    # without any API key. Ignored by the real providers.
    mock_response: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class GradeContext:
    """Side-channel passed to every grader.

    Carries an optional ``judge`` provider used by the ``llm_judge`` grader.
    Kept as ``Any`` to avoid a hard import cycle with ``llm_eval.providers``.
    """

    judge: Any | None = None


@dataclass
class GraderResult:
    """Outcome of running one grader against one response."""

    grader: str
    passed: bool
    score: float
    detail: str = ""


@dataclass
class CaseResult:
    """Outcome of running every grader of a test case against one response."""

    case_id: str
    prompt: str
    response: str
    grader_results: list[GraderResult]
    latency_ms: float

    @property
    def passed(self) -> bool:
        """A case passes only when all of its graders pass."""
        return all(g.passed for g in self.grader_results)

    @property
    def score(self) -> float:
        """Mean of the per-grader scores (0.0 when there are no graders)."""
        if not self.grader_results:
            return 0.0
        return sum(g.score for g in self.grader_results) / len(self.grader_results)


@dataclass
class EvalReport:
    """Aggregated result of a whole suite run."""

    suite_name: str
    provider: str
    model: str
    results: list[CaseResult]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.score for r in self.results) / len(self.results)

    @property
    def mean_latency_ms(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.latency_ms for r in self.results) / len(self.results)
