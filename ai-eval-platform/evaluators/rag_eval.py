# ai-eval-platform/evaluators/rag_eval.py
"""RAG 评测器：实现 BaseEvaluator 的三个变化点。"""
from __future__ import annotations

import os

from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualRecallMetric,
    FaithfulnessMetric,
)
from deepeval.models import DeepSeekModel
from deepeval.test_case import LLMTestCase

from core.base import BaseEvaluator

_judge = DeepSeekModel(
    model="deepseek-chat",
    api_key=os.getenv("DEEPSEEK_API_KEY", ""),
)

_METRICS = {
    "relevancy": AnswerRelevancyMetric(model=_judge, threshold=0.7),
    "faithfulness": FaithfulnessMetric(model=_judge, threshold=0.7),
    "recall": ContextualRecallMetric(model=_judge, threshold=0.7),
}


class RAGEvaluator(BaseEvaluator):
    """RAG 评测器。"""

    valid_categories = set()             # RAG 无 category 体系，不校验
    critical_categories = set()          # 无对抗分类，门禁1自动跳过
    metric_thresholds = {name: m.threshold for name, m in _METRICS.items()}

    def __init__(self, pipeline=None):
        """pipeline: RAGPipeline 实例（懒加载，避免每次 load）"""
        self._pipeline = pipeline

    def _get_pipeline(self):
        if self._pipeline is None:
            from src.pipeline import RAGPipeline
            self._pipeline = RAGPipeline().load()
        return self._pipeline

    # ---------- 变化点 ①：调系统 ----------
    def call_system(self, case: dict) -> dict:
        top_k = case.get("top_k")
        turns = case.get("turns") or [case["query"]]
        history: list[dict] = []
        turn_traces: list[dict] = []
        last = None
        for i, text in enumerate(turns):
            stream, holder = self._get_pipeline().query_stream(
                text, top_k=top_k, history=history or None)
            output = "".join(stream)
            res = holder["result"]
            contexts = res.contexts
            last = {
                "output": output,
                "retrieval_context": [c.get("text", c.get("content", str(c))) for c in contexts],
                "retrieved_ids": [c.get("chunk_id", "") for c in contexts],
            }
            turn_traces.append({
                "turn": i + 1, "input": text,
                "rewritten_query": getattr(res, "rewritten_query", ""),
                "history_turns": getattr(res, "history_turns", len(history)),
                "retrieved_ids": last["retrieved_ids"], "output": output[:120],
            })
            print(f"    [turn {i + 1}] input={text!r} rewritten={turn_traces[-1]['rewritten_query']!r} "
                  f"ids={last['retrieved_ids']}")
            # 把本轮问答追加进历史，供下一轮使用
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": output})
        last["turns_count"] = len(turns)
        last["turn_traces"] = turn_traces
        return last

    # ---------- 变化点 ②：L1 断言（检索命中）----------
    def check_l1(self, case: dict, actual: dict) -> list[str]:
        gold = case.get("gold_chunks", [])
        if not gold:
            return []
        stats = self._retrieval_stats(case, actual)
        failures = []
        # 硬门禁：一个都没命中 → 直接失败
        if stats["hit_count"] == 0:
            failures.append(
                f"致命检索错误：期望ID {gold}，实际ID {actual.get('retrieved_ids')}"
            )
        # 软门禁（可选）：召回率低于阈值 → 失败
        if stats["hit_rate"] < 0.5:
            failures.append(f"召回率过低：{stats['hit_rate']:.2f} < 0.5")
        return failures

    # ---------- 检索质量指标（hit_rate / precision）----------
    def _retrieval_stats(self, case: dict, actual: dict) -> dict:
        """计算检索层的两个硬指标。

        hit_rate  = 命中的 gold 数 / gold 总数   → 召回完整度（0~1）
        precision = 命中的 gold 数 / 检索返回总数 → 检索纯度（0~1）
        没有 gold 时返回空 dict，不参与统计。
        """
        gold = case.get("gold_chunks", [])
        retrieved = actual.get("retrieved_ids", [])
        if not gold:
            return {}

        hits = [g for g in gold if g in retrieved]
        hit_rate = len(hits) / len(gold)
        precision = len(hits) / len(retrieved) if retrieved else 0.0

        return {
            "hit_rate": round(hit_rate, 4),
            "precision": round(precision, 4),
            "gold_count": len(gold),
            "hit_count": len(hits),
            "retrieved_count": len(retrieved),
            "missed_ids": [g for g in gold if g not in retrieved],  # 漏召回的
            "noise_ids": [r for r in retrieved if r not in gold],  # 噪音
        }


    # ---------- 变化点 ③：L2 打分（返回分数，不是失败列表）----------
    def check_l2(self, case: dict, actual: dict) -> dict[str, float]:
        # 用例没配 llm_metrics 时，默认跑全部三个指标
        metric_names = case.get("llm_metrics") or list(_METRICS.keys())
        last_query = (case.get("turns") or [case.get("query", "")])[-1]
        test_case = LLMTestCase(
            input=last_query,
            actual_output=actual["output"],
            retrieval_context=actual.get("retrieval_context", []),
            expected_output=case.get("reference", ""),
        )
        scores: dict[str, float] = {}
        for name in metric_names:
            metric = _METRICS.get(name)
            if not metric:
                continue
            print(f"    ⏳ [L2] 评估 {name}...")
            metric.measure(test_case)
            scores[name] = metric.score
            print(f"    ✅ [L2] {name} = {metric.score:.2f}")
        return scores

    # ---------- 业务字段 ----------
    def build_extra(self, case: dict, actual: dict) -> dict:
        extra = {
            "category": case.get("category", ""),
            "gold_chunks": case.get("gold_chunks", []),
            "retrieved_ids": actual.get("retrieved_ids", []),
            "output_preview": str(actual.get("output", ""))[:100],
        }
        # 检索质量指标（无 gold 时为空 dict，不影响原结构）
        extra.update(self._retrieval_stats(case, actual))
        return extra

    # ---------- 用例校验 ----------
    def validate_case(self, case: dict) -> list[str]:
        problems = super().validate_case(case)
        has_turns = isinstance(case.get("turns"), list) and case["turns"]
        if not has_turns and "query" not in case:
            problems.append("缺少 query（或 turns）")
        if has_turns and not all(isinstance(t, str) and t.strip() for t in case["turns"]):
            problems.append("turns 里有空轮次")
        if not case.get("reference"):
            problems.append("缺少 reference（L2 裁判需要标准答案）")
        return problems

