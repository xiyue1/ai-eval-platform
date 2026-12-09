# ai-eval-platform/core/__init__.py
from core.base import BaseEvaluator, CaseResult
from core.baseline import archive_report, diff_reports, load_baseline
from core.gate import run_gates
from core.report import build_report, print_report
from core.runner import load_cases, run, validate_all

__all__ = [
    "BaseEvaluator", "CaseResult",
    "load_cases", "validate_all", "run",
    "build_report", "print_report",
    "load_baseline", "diff_reports", "archive_report",
    "run_gates",
]
