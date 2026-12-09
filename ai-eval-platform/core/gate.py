# ai-eval-platform/core/gate.py
"""发布门禁：三道检查。"""
from __future__ import annotations


def run_gates(
    report: dict,
    critical_categories: set[str] | None = None,
    min_pass_rate: float = 0.90,
    block_on_regression: bool = True
) -> int:
    """执行门禁，返回退出码（0=通过，1=阻断）。

    critical_categories: 零容忍分类（如 {"adversarial"}），空集则跳过门禁1
    """
    # ---- 门禁 1：零容忍分类必须全绿 ----
    if critical_categories:
        for cat in critical_categories:
            stat = report["by_category"].get(cat)
            if not stat:
                continue
            failed = stat["total"] - stat["passed"]
            if failed:
                print(f"\n❌ [{cat}] 用例失败 {failed} 条，阻断发布")
                return 1

    # ---- 门禁 2：总通过率底线 ----
    if report["pass_rate"] < min_pass_rate:
        print(f"\n❌ 通过率 {report['pass_rate']:.2%} 低于 {min_pass_rate:.0%}，阻断发布")
        return 1

    # ---- 门禁 3：基线零退化 ----
    if block_on_regression and report.get("diff_vs_baseline", {}).get("regressions"):
        print("\n❌ 相比基线出现退化，阻断发布")
        return 1

    print("\n✅ 通过门禁")
    return 0
