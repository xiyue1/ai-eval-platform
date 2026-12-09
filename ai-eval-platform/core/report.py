# ai-eval-platform/core/report.py
"""报告聚合：与具体被测系统无关的纯统计逻辑。"""
from __future__ import annotations

def _aggregate_retrieval(results: list[dict]) -> dict:
    """汇总检索层指标，并输出"疑似问题清单"。

    只统计带 hit_rate 字段的结果（即标了 gold 的 RAG 用例）。
    """
    rows = [r for r in results if "hit_rate" in r]
    if not rows:
        return {}

    n = len(rows)
    avg_hit = sum(r["hit_rate"] for r in rows) / n
    avg_prec = sum(r["precision"] for r in rows) / n

    # 归因分类
    low_hit = [r["id"] for r in rows if r["hit_rate"] < 0.5]           # 召回失败
    low_prec = [r["id"] for r in rows if r["precision"] < 0.5]         # 噪音多
    # 关键：hit_rate 高但 recall 低 → 疑似 gold 标注不全 / chunk 太碎
    suspicious = [
        r["id"] for r in rows
        if r["hit_rate"] >= 0.8
        and r.get("l2_scores", {}).get("recall", 1.0) < 0.7
    ]

    return {
        "count": n,
        "avg_hit_rate": round(avg_hit, 4),
        "avg_precision": round(avg_prec, 4),
        "low_hit_rate_cases": low_hit,          # 召回失败清单
        "low_precision_cases": low_prec,        # 噪音清单
        "suspicious_gold_cases": suspicious,    # 疑似标注/chunking 问题
    }

def build_report(
    results: list[dict],
    cases: list[dict],
    mode: str,
    valid_categories: set[str] | None = None,
) -> dict:
    """把逐条结果聚合成报告。

    results: CaseResult.to_dict() 的列表
    cases:   原始用例列表（用于取 source / category）
    """
    total = len(results)
    passed = sum(1 for r in results if r["passed"])

    # 用例 id -> 原始用例，便于取 source/category
    case_map = {c.get("id"): c for c in cases}

    # ---- by_category ----
    by_category: dict[str, dict] = {}
    cats = valid_categories or {c.get("category", "uncategorized") for c in cases}
    for cat in cats:
        subset = [
            r for r in results
            if case_map.get(r["id"], {}).get("category", "uncategorized") == cat
        ]
        by_category[cat] = {
            "total": len(subset),
            "passed": sum(1 for r in subset if r["passed"]),
        }

    # ---- by_source ----
    by_source: dict[str, dict] = {}
    for r in results:
        src = case_map.get(r["id"], {}).get("source", "manual")
        by_source.setdefault(src, {"total": 0, "passed": 0})
        by_source[src]["total"] += 1
        if r["passed"]:
            by_source[src]["passed"] += 1

    # ---- 检索质量统计（只统计有 gold 的 RAG 用例）----
    retrieval_stats = _aggregate_retrieval(results)

    # ---- p95 延迟 ----
    latencies = sorted(r["latency_ms"] for r in results)
    p95 = latencies[int(len(latencies) * 0.95) - 1] if latencies else 0

    # ---- 总成本（没有 cost 字段就当 0）----
    total_cost = round(sum(r.get("cost", 0.0) for r in results), 6)

    return {
        "mode": mode,
        "total": total,
        "passed": passed,
        "pass_rate": passed / total if total else 0.0,
        "by_category": by_category,
        "by_source": by_source,
        "p95_latency_ms": p95,
        "total_cost": total_cost,
        "retrieval_stats": retrieval_stats,
        "results": results,
    }


def print_report(report: dict) -> None:
    """打印报告到控制台。"""
    print("\n===== 评测报告 =====")
    print(f"评测模式      : {report['mode'].upper()}")
    print(f"总通过率      : {report['pass_rate']:.2%}")
    print(f"P95 延迟      : {report['p95_latency_ms']} ms")
    print(f"总成本        : {report['total_cost']} 元")

    print("\n📊 各来源用例通过率：")
    for src, stat in report["by_source"].items():
        rate = stat["passed"] / stat["total"] if stat["total"] else 0.0
        print(f"  - {src}: {rate:.1%} ({stat['passed']}/{stat['total']})")

    rs = report.get("retrieval_stats")
    if rs:
        print("\n🔍 检索质量（仅含 gold 的用例）：")
        print(f"  - 平均 hit_rate : {rs['avg_hit_rate']:.1%}")
        print(f"  - 平均 precision: {rs['avg_precision']:.1%}")
        if rs["low_hit_rate_cases"]:
            print(f"  ⚠️ 召回失败 ({len(rs['low_hit_rate_cases'])} 条): {rs['low_hit_rate_cases']}")
        if rs["low_precision_cases"]:
            print(f"  ⚠️ 噪音过多 ({len(rs['low_precision_cases'])} 条): {rs['low_precision_cases']}")
        if rs.get("suspicious_gold_cases"):
            print(f"  🕵️ 疑似标注/chunking 问题: {rs['suspicious_gold_cases']}")

    if "diff_vs_baseline" in report:
        d = report["diff_vs_baseline"]
        print(f"\n📉 相比上一轮基线：")
        print(f"  - 通过率变化: {d['pass_rate_delta']:+.2%}")
        if d["fixes"]:
            print(f"  - 修复用例: {d['fixes']}")
        if d["new_cases"]:
            print(f"  - 新增用例: {d['new_cases']}")
        if d["regressions"]:
            print(f"  🚨 发现 {len(d['regressions'])} 条退化用例:")
            for r in d["regressions"]:
                print(f"     └─ {r['id']}: {r['failures']}")
