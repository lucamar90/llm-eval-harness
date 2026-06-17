"""Load eval suites from YAML and run them against a provider."""

from __future__ import annotations

import time
from pathlib import Path

import yaml

from .graders import get_grader
from .models import CaseResult, EvalReport, GradeContext, GraderSpec, TestCase
from .providers import Provider


def load_suite(path: str | Path) -> tuple[str, list[TestCase]]:
    """Parse a suite YAML file into ``(suite_name, [TestCase, ...])``."""
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "cases" not in data:
        raise ValueError(f"{path}: suite must be a mapping with a 'cases' list.")

    name = data.get("name", path.stem)
    cases: list[TestCase] = []
    for raw in data["cases"]:
        graders = [
            GraderSpec(
                type=g["type"],
                config={k: v for k, v in g.items() if k != "type"},
            )
            for g in raw.get("graders", [])
        ]
        cases.append(
            TestCase(
                id=str(raw["id"]),
                prompt=raw["prompt"],
                graders=graders,
                system=raw.get("system"),
                mock_response=raw.get("mock_response"),
                metadata=raw.get("metadata", {}),
            )
        )
    return name, cases


def run_eval(
    suite_name: str,
    cases: list[TestCase],
    provider: Provider,
    judge: Provider | None = None,
) -> EvalReport:
    """Run every case against ``provider`` and grade each response."""
    ctx = GradeContext(judge=judge)
    results: list[CaseResult] = []

    for case in cases:
        start = time.perf_counter()
        response = provider.complete(case.prompt, system=case.system)
        latency_ms = (time.perf_counter() - start) * 1000.0

        grader_results = [
            get_grader(spec.type)(response, spec.config, ctx) for spec in case.graders
        ]
        results.append(
            CaseResult(
                case_id=case.id,
                prompt=case.prompt,
                response=response,
                grader_results=grader_results,
                latency_ms=latency_ms,
            )
        )

    return EvalReport(
        suite_name=suite_name,
        provider=provider.name,
        model=provider.model,
        results=results,
    )
