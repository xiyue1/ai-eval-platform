import json
import statistics
import sys
import dataclasses
from pathlib import Path

# 确保能导入 ticket-agent 内部模块
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.config import Settings, load_dotenv
from agent.service import TicketAgent
from deepeval.models import DeepSeekModel
from deepeval.test_case import LLMTestCase, SingleTurnParams

# 引入你的指标注册中心
# 假设你把之前的 LLM_METRIC_REGISTRY 抽离到了某个模块，或者直接在这里定义
# 为了独立性，这里重新初始化一个用于校准的指标
judge = DeepSeekModel(
    model="deepseek-chat",
    api_key="sk-0e207da37cea4bdca40d0d2bbbe7e056",  # 替换你的 Key
    temperature=0  # 裁判本身的温度也要锁定，这是基线
)

from deepeval.metrics import GEval

METRICS = {
    "task_completion": GEval(
        name="任务完成度",
        criteria="""评估 Agent 是否真正解决了用户的原始诉求。
        如果 Agent 的行为状态是 'answer' 或 'needs_confirm'，且最终回答给出了明确解决方案，得分为 1.0。
        如果 Agent 声称无法处理、或者给出了答非所问的回复，得分为 0。""",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.RETRIEVAL_CONTEXT],
        model=judge, threshold=0.8
    )
}


def compute_roc_threshold(records, max_fpr: float = 0.05):
    """如果有 human_pass 数据，在【误杀率 <= max_fpr】的约束下计算最佳 ROC 阈值。

    约束逻辑：
      1. 遍历 roc_curve 给出的所有候选阈值；
      2. 只保留 FPR（误杀率 = 好样本被判坏的比例）<= max_fpr 的候选点；
      3. 在满足约束的点里，选 TPR（= 1 - 漏放率）最高的那个，即漏放率最低；
      4. 若没有任何候选点满足约束，则退化为"FPR 最小的点"，并打印告警。
    """
    try:
        from sklearn.metrics import roc_curve
    except ImportError:
        print("⚠️ 未安装 sklearn，跳过 ROC 阈值计算。如需计算请: pip install scikit-learn")
        return None

    y_true = [r["human_label"] for r in records if r["human_label"] is not None]
    y_scores = [r["mean"] for r in records if r["human_label"] is not None]

    if len(set(y_true)) < 2:
        print("⚠️ human_pass 数据只有一类（全0或全1），无法计算 ROC。")
        return None

    fpr, tpr, thresholds = roc_curve(y_true, y_scores)

    # 1. 先筛出满足 误杀率 <= max_fpr 的候选点
    candidates = [
        (float(t), float(tp), float(fp))
        for t, tp, fp in zip(thresholds, tpr, fpr)
        if fp <= max_fpr
    ]

    if candidates:
        # 2. 在约束内选 TPR 最高（漏放率最低）的点；TPR 相同时取阈值更高的（更严格）
        best = max(candidates, key=lambda x: (x[1], x[0]))
        print(
            f"  🎯 ROC 约束选点: 阈值={best[0]:.3f} | 误杀率={best[2]:.2%} | "
            f"漏放率={1 - best[1]:.2%} (约束: 误杀率<={max_fpr:.0%})"
        )
        return best[0]

    # 3. 没有任何点满足约束，退化为 FPR 最小的点并告警
    fallback_idx = min(range(len(fpr)), key=lambda i: fpr[i])
    print(
        f"  ⚠️ 无候选点满足 误杀率<={max_fpr:.0%}，退化为 FPR 最小点: "
        f"阈值={float(thresholds[fallback_idx]):.3f} | 误杀率={fpr[fallback_idx]:.2%} | "
        f"漏放率={1 - tpr[fallback_idx]:.2%}"
    )
    return float(thresholds[fallback_idx])


def main():
    load_dotenv()
    settings = Settings.from_env()
    agent = TicketAgent(settings)

    # 1. 读取校准集
    calib_file = Path(__file__).resolve().parent / "calibration_set.jsonl"
    if not calib_file.exists():
        print(f"❌ 找不到校准集文件: {calib_file}")
        return

    cases = [json.loads(line) for line in calib_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    records = []
    print(f"🚀 开始裁判校准，共 {len(cases)} 条数据...\n")

    for case in cases:
        metric_name = case.get("metric")
        metric = METRICS.get(metric_name)
        if not metric:
            print(f"⚠️ 未知指标 {metric_name}，跳过用例 {case['id']}")
            continue

        # 【关键控制变量】：先跑一次系统，拿到固定输出
        print(f"▶️ 正在获取系统输出: {case['id']}")
        resp = agent.handle(case["input"], user_id=f"calib-{case['id']}")

        trace_text = f"[执行轨迹] 行为状态:{resp.behavior} | 工具调用:{resp.tools_called} | 执行步数:{resp.steps}"
        test_case = LLMTestCase(
            input=case["input"],
            actual_output=resp.output,
            retrieval_context=[trace_text]
        )

        # 让裁判对这个【固定的输出】连续打分 5 次
        scores = []
        print(f"  ⏳ 裁判正在重复打分 5 次 (评估指标: {metric_name})...")
        for _ in range(5):
            metric.measure(test_case)
            scores.append(metric.score)

        # 计算统计量
        mean_score = statistics.mean(scores)
        std_score = statistics.stdev(scores) if len(scores) > 1 else 0.0

        records.append({
            "case_id": case["id"],
            "metric": metric_name,
            "scores": scores,
            "mean": mean_score,
            "std": std_score,
            "human_label": case.get("human_pass", None)  # 1 或 0
        })
        print(f"  📊 分数: {[round(s, 2) for s in scores]} | 均值: {mean_score:.2f} | 标准差: {std_score:.4f}\n")

    # ==========================================
    # 生成报告 1：稳定性报告
    # ==========================================
    stability_report = {"per_metric": {}}
    all_std_under_01 = True

    for m in set(r["metric"] for r in records):
        m_records = [r for r in records if r["metric"] == m]
        avg_std = statistics.mean([r["std"] for r in m_records])
        max_std = max([r["std"] for r in m_records])
        unstable_cases = [r["case_id"] for r in m_records if r["std"] >= 0.1]

        if max_std >= 0.1:
            all_std_under_01 = False

        stability_report["per_metric"][m] = {
            "avg_std": round(avg_std, 4),
            "max_std": round(max_std, 4),
            "unstable_cases": unstable_cases
        }

    stability_report["verdict"] = "裁判稳定" if all_std_under_01 else "裁判不稳定，需优化 Criteria 或降低 Temperature"

    # ==========================================
    # 生成报告 2：阈值建议
    # ==========================================
    threshold_report = {"per_metric": {}}

    # 如果所有 std 都在 0.1 以下，才计算阈值，否则没意义
    if all_std_under_01:
        for m in set(r["metric"] for r in records):
            m_records = [r for r in records if r["metric"] == m]

            # 统计下限法：取所有样本中 (均值 - 2倍标准差) 的最小值
            mu_minus_2sigma = min([r["mean"] - 2 * r["std"] for r in m_records])

            # 如果有真实标签，计算 ROC 阈值
            roc_opt = compute_roc_threshold(m_records)

            threshold_report["per_metric"][m] = {
                "suggested_min_threshold_statistical": round(max(0.0, mu_minus_2sigma), 3),
                "suggested_roc_optimal": round(roc_opt, 3) if roc_opt is not None else "缺少足够的 human_pass 数据"
            }
    else:
        threshold_report["error"] = "裁判不够稳定，无法生成可信的阈值建议，请先优化裁判。"

    # 3. 写入文件
    out_dir = Path(__file__).resolve().parent
    (out_dir / "judge_stability_report.json").write_text(
        json.dumps(stability_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "threshold_suggestion.json").write_text(
        json.dumps(threshold_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("=" * 50)
    print("✅ 校准完成！产出文件：")
    print(f"1. {out_dir / 'judge_stability_report.json'}")
    print(f"2. {out_dir / 'threshold_suggestion.json'}")
    print("=" * 50)


if __name__ == "__main__":
    main()