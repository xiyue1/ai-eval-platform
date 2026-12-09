# ai-eval-platform/core/runner.py
"""主流程编排：加载 → 校验 → 执行 → 聚合 → 对比 → 归档 → 门禁。"""
from __future__ import annotations

import json
from pathlib import Path

from core.base import BaseEvaluator
from core.baseline import archive_report, diff_reports, load_baseline
from core.gate import run_gates
from core.report import build_report, print_report


def load_cases(path: str) -> list[dict]:
    cases = []
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path} 第 {lineno} 行 JSON 非法: {e.msg} (col {e.colno})\n>>> {line}") from e
    return cases

def validate_all(cases: list[dict], evaluators: dict[str, BaseEvaluator]) -> list[str]:
    """按 type 分派到对应子类的 validate_case。"""
    problems = []
    seen = set()
    for case in cases:
        cid = case.get("id", "<无 id>")
        if cid and cid in seen:
            problems.append(f"{cid}: id 重复")
        seen.add(cid)

        engine = evaluators.get(case.get("type", "agent"))
        if not engine:
            problems.append(f"{cid}: 未知 type -> {case.get('type')}")
            continue
        problems.extend(f"{cid}: {p}" for p in engine.validate_case(case))
    return problems


def run(
    cases_path: str,
    out_path: str,
    evaluators: dict[str, BaseEvaluator],
    mode: str = "regress",
    baseline_path: str | None = None,
    dry_run: bool = False,
    critical_categories: set[str] | None = None,
    min_pass_rate: float = 0.90,
    block_on_regression: bool = True
) -> int:
    """完整评测流程，返回退出码。"""
    # ---- 1. 加载 + 校验 ----
    cases = load_cases(cases_path)
    problems = validate_all(cases, evaluators)
    if problems:
        print("用例格式有问题：")
        for p in problems:
            print("  -", p)
        return 2

    if dry_run:
        print("dry-run：用例格式全部合法 ✅")
        return 0

    # ---- 2. 逐条执行 ----
    print(f"\n🚀 启动评测，模式: [ {mode.upper()} ]")
    print(f"📦 加载用例: {len(cases)} 条\n")

    results = []
    for case in cases:
        engine = evaluators[case.get("type", "agent")]
        print(f"▶️ 评测: {case['id']} ({case.get('category', '-')})")

        result = engine.run_case(case, mode=mode)
        results.append(result.to_dict())

        flag = "PASS" if result.passed else "FAIL"
        print(f"[{flag}] {case['id']} | 耗时: {result.latency_ms}ms")
        for f in result.failures:
            print(f"        └─ {f}")

    # ---- 3. 聚合报告 ----
    report = build_report(results, cases, mode=mode)

    # ---- 4. 基线对比 ----
    out_dir = Path(out_path).resolve().parent
    baseline = load_baseline(out_dir, baseline_path)
    if baseline:
        report["diff_vs_baseline"] = diff_reports(baseline, report)

    # ---- 5. 归档 ----
    archive_report(report, out_dir, out_path)

    # ---- 6. 打印 + 门禁 ----
    print_report(report)
    return run_gates(
        report,
        critical_categories=critical_categories,
        min_pass_rate=min_pass_rate,
        block_on_regression=block_on_regression
    )
