# ai-eval-platform/core/baseline.py
"""基线加载与报告对比。完全通用，不依赖具体系统。"""
from __future__ import annotations

import json
import time
from pathlib import Path


def load_baseline(out_dir: Path, custom_baseline_path: str | None = None) -> dict | None:
    """加载基线报告。

    优先用 custom_baseline_path；否则取 history/ 下最近一次报告。
    """
    if custom_baseline_path:
        p = Path(custom_baseline_path)
        if not p.exists():
            print(f"⚠️ 指定基线不存在: {p}，退化为默认最近一次。")
        else:
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"⚠️ 读取指定基线失败: {e}，退化为默认最近一次。")

    hist_dir = out_dir / "history"
    if not hist_dir.exists():
        return None

    hist_files = sorted(hist_dir.glob("report_*.json"))
    if not hist_files:
        return None

    try:
        return json.loads(hist_files[-1].read_text(encoding="utf-8"))
    except Exception:
        return None


def diff_reports(baseline: dict, current: dict) -> dict:
    """对比两次报告，找出退化 / 修复 / 新增。"""
    base_map = {r["id"]: r for r in baseline.get("results", [])}
    cur_map = {r["id"]: r for r in current.get("results", [])}

    regressions, fixes, new_cases = [], [], []

    for cid, cur in cur_map.items():
        if cid not in base_map:
            new_cases.append(cid)
        elif base_map[cid].get("passed") and not cur.get("passed"):
            regressions.append({"id": cid, "failures": cur.get("failures", [])})
        elif not base_map[cid].get("passed") and cur.get("passed"):
            fixes.append(cid)

    return {
        "pass_rate_delta": current.get("pass_rate", 0.0) - baseline.get("pass_rate", 0.0),
        "regressions": regressions,
        "fixes": fixes,
        "new_cases": new_cases,
    }


def archive_report(report: dict, out_dir: Path, latest_path: str) -> Path:
    """归档到 history/ 并写 latest。返回归档路径。"""
    out_dir.mkdir(parents=True, exist_ok=True)

    run_id = time.strftime("%Y%m%d_%H%M%S")
    archive = out_dir / "history" / f"report_{run_id}.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    Path(latest_path).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return archive
