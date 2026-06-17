"""Command-line interface.

Examples::

    llm-eval run examples/capitals.yaml
    llm-eval run examples/capitals.yaml --provider openai --model gpt-4o-mini
    llm-eval run examples/capitals.yaml --judge anthropic --json report.json
    llm-eval graders
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .graders import available_graders
from .providers import get_provider
from .report import render_console, render_markdown, to_json
from .runner import load_suite, run_eval


def _cmd_run(args: argparse.Namespace) -> int:
    suite_name, cases = load_suite(args.suite)

    # The mock provider replays each case's recorded answer for offline runs.
    answers = None
    if args.provider == "mock":
        answers = {c.prompt: (c.mock_response or "I don't know.") for c in cases}
    provider = get_provider(args.provider, model=args.model, answers=answers)

    judge = None
    if args.judge and args.judge != "none":
        judge = get_provider(args.judge, model=args.judge_model)

    report = run_eval(suite_name, cases, provider, judge=judge)

    use_color = sys.stdout.isatty() and not args.no_color
    print(render_console(report, use_color=use_color))

    if args.markdown:
        Path(args.markdown).write_text(render_markdown(report), encoding="utf-8")
        print(f"  Markdown report → {args.markdown}")
    if args.json:
        Path(args.json).write_text(to_json(report), encoding="utf-8")
        print(f"  JSON report → {args.json}")

    # Non-zero exit when any case fails — lets you gate CI on eval results.
    return 0 if report.passed == report.total else 1


def _cmd_graders(args: argparse.Namespace) -> int:
    print("Available graders:")
    for name in available_graders():
        print(f"  - {name}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval",
        description="A tiny, dependency-light harness for evaluating LLM outputs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run an eval suite.")
    run.add_argument("suite", help="Path to a suite YAML file.")
    run.add_argument(
        "--provider",
        default="mock",
        help="Provider under test: mock | openai | anthropic (default: mock).",
    )
    run.add_argument("--model", default=None, help="Override the provider's default model.")
    run.add_argument(
        "--judge",
        default="none",
        help="Provider used by llm_judge graders: none | openai | anthropic (default: none).",
    )
    run.add_argument("--judge-model", default=None, help="Model for the judge provider.")
    run.add_argument("--markdown", default=None, metavar="PATH", help="Write a Markdown report.")
    run.add_argument("--json", default=None, metavar="PATH", help="Write a JSON report.")
    run.add_argument("--no-color", action="store_true", help="Disable ANSI colours.")
    run.set_defaults(func=_cmd_run)

    graders = sub.add_parser("graders", help="List the available graders.")
    graders.set_defaults(func=_cmd_graders)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
