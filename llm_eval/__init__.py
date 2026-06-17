"""llm-eval-harness: a tiny, dependency-light LLM evaluation harness.

Public API:
    >>> from llm_eval import load_suite, run_eval
    >>> from llm_eval.providers import get_provider
    >>> name, cases = load_suite("examples/capitals.yaml")
    >>> report = run_eval(name, cases, get_provider("mock"))
"""

from .models import CaseResult, EvalReport, GraderResult, TestCase
from .runner import load_suite, run_eval

__version__ = "0.1.0"
__all__ = [
    "TestCase",
    "GraderResult",
    "CaseResult",
    "EvalReport",
    "load_suite",
    "run_eval",
]
