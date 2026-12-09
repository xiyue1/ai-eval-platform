# ai-eval-platform/scripts/gate_check.py
"""发布门禁独立判定脚本（供 CI 单独一步调用）。

设计意图：把「跑评测」和「判定门禁」拆成两步。
  - run_eval.py --min-pass-rate 0.0  只出报告，永不失败；
  - 本脚本读报告做判定，失败时返回非 0，让 CI job 变红。
好处：即使门禁失败，报告也已经上传成 artifact，能点进去看是哪条挂了。

退出码：
  0 = 门禁通过
  1 = 门禁不通过（报告缺失 / 关键类别挂 / 通过率不足 / 有回退）
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", required=True)
    ap.add_argument("--min-pass-rate", type=float, default=0.90)
    ap.add_argument("--allow-regression", action="store_true",
                    help="允许相对基线出现回退（默认不允许）")
    args = ap.parse_args()

    report_path = Path(args.report)
    if not report_path.exists():
        print("[FAIL] report not found:", report_path)
        return 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    total = report.get("total", 0)
    passed = report.get("passed", 0)
    rate = report.get("pass_rate", 0.0)
    diff = report.get("diff_vs_baseline") or {}
    regressions = diff.get("regressions", [])
    new_cases = diff.get("new_cases", [])

    print("[INFO] mode=%s total=%s passed=%s pass_rate=%.2f%%"
          % (report.get("mode"), total, passed, rate * 100))

    # ---- 门禁 1：关键类别必须全绿（零容忍）----
    for cat in (report.get("critical_categories") or []):
        stat = (report.get("by_category") or {}).get(cat)
        if not stat:
            continue
        failed = stat.get("total", 0) - stat.get("passed", 0)
        if failed:
            print("[FAIL] critical category [%s] failed %d case(s)" % (cat, failed))
            return 1

    # ---- 门禁 2：整体通过率不得低于阈值 ----
    if rate < args.min_pass_rate:
        print("[FAIL] pass_rate %.2f%% < threshold %.0f%%"
              % (rate * 100, args.min_pass_rate * 100))
        return 1

    # ---- 门禁 3：不得相对基线出现回退 ----
    if regressions and not args.allow_regression:
        ids = [r.get("id") for r in regressions]
        print("[FAIL] regressions vs baseline: %d %s" % (len(regressions), ids))
        return 1

    # 新用例只提示，不阻塞（基线还没收录它们）
    if new_cases:
        print("[WARN] new cases not in baseline: %d %s" % (len(new_cases), new_cases))

    print("[OK] gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
