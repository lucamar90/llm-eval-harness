"""Render an :class:`EvalReport` to the console, Markdown, or JSON."""

from __future__ import annotations

import json
from dataclasses import asdict

from .models import EvalReport

# Minimal ANSI palette (kept inline to avoid a dependency on `rich`/`colorama`).
GREEN = "\033[32m"
RED = "\033[31m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _c(text: str, color: str, use_color: bool) -> str:
    return f"{color}{text}{RESET}" if use_color else text


def render_console(report: EvalReport, use_color: bool = True) -> str:
    """Human-friendly summary for terminal output."""
    rule = "  " + "─" * 54
    lines = [
        "",
        _c(f"  {report.suite_name}", BOLD, use_color)
        + _c(f"   ({report.provider}:{report.model})", DIM, use_color),
        rule,
    ]

    for r in report.results:
        mark = _c("PASS", GREEN, use_color) if r.passed else _c("FAIL", RED, use_color)
        meta = _c(f"score={r.score:.2f}  {r.latency_ms:.0f}ms", DIM, use_color)
        lines.append(f"  [{mark}]  {r.case_id:<22} {meta}")
        for g in r.grader_results:
            if not g.passed:
                lines.append(_c(f"          ↳ {g.grader}: {g.detail}", DIM, use_color))

    lines.append(rule)
    summary_color = GREEN if report.pass_rate >= 0.8 else RED
    headline = _c(
        f"{report.passed}/{report.total} passed ({report.pass_rate * 100:.0f}%)",
        summary_color,
        use_color,
    )
    detail = _c(
        f"   mean score {report.mean_score:.2f}   mean latency {report.mean_latency_ms:.0f}ms",
        DIM,
        use_color,
    )
    lines.append("  " + headline + detail)
    lines.append("")
    return "\n".join(lines)


def render_markdown(report: EvalReport) -> str:
    """GitHub-flavoured Markdown report (great for PR comments / CI artefacts)."""
    out = [
        f"# Eval report — {report.suite_name}",
        "",
        f"- **Provider:** `{report.provider}:{report.model}`",
        f"- **Pass rate:** {report.passed}/{report.total} ({report.pass_rate * 100:.0f}%)",
        f"- **Mean score:** {report.mean_score:.2f}",
        f"- **Mean latency:** {report.mean_latency_ms:.0f} ms",
        "",
        "| Case | Result | Score | Latency | Failing graders |",
        "|------|--------|-------|---------|-----------------|",
    ]
    for r in report.results:
        result = "✅ pass" if r.passed else "❌ fail"
        fails = ", ".join(g.grader for g in r.grader_results if not g.passed) or "—"
        out.append(
            f"| `{r.case_id}` | {result} | {r.score:.2f} | {r.latency_ms:.0f} ms | {fails} |"
        )
    out.append("")
    return "\n".join(out)


def to_json(report: EvalReport) -> str:
    """Machine-readable report, suitable for diffing across runs."""
    payload = {
        "suite": report.suite_name,
        "provider": report.provider,
        "model": report.model,
        "summary": {
            "total": report.total,
            "passed": report.passed,
            "pass_rate": round(report.pass_rate, 4),
            "mean_score": round(report.mean_score, 4),
            "mean_latency_ms": round(report.mean_latency_ms, 2),
        },
        "results": [
            {
                "case_id": r.case_id,
                "passed": r.passed,
                "score": round(r.score, 4),
                "latency_ms": round(r.latency_ms, 2),
                "response": r.response,
                "graders": [asdict(g) for g in r.grader_results],
            }
            for r in report.results
        ],
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)
