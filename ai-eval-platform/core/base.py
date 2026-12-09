# ai-eval-platform/core/base.py
"""评测引擎核心：模板方法模式。

基类固定流程骨架（调用 → L1 → 短路 → L2 → 聚合），
子类只实现三个变化点（call_system / check_l1 / check_l2）。
"""
from __future__ import annotations

import statistics
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CaseResult:
    # ---- 通用层：基类骨架自动填 ----
    """所有被测系统统一的评测结果。

        通用层（基类自动填）：case_id / passed / l1_failures / l2_failures / latency_ms
        业务层（子类通过 build_extra 填）：steps / behavior / cost / retrieved_ids ...
        """
    case_id: str
    passed: bool
    l1_failures: list[str] = field(default_factory=list)
    l2_failures: list[str] = field(default_factory=list)
    latency_ms: int = 0
    raw: dict = field(default_factory=dict)

    # ---- 业务层：子类往这个口袋里塞 ----
    extra: dict = field(default_factory=dict)

    # ---- L2 原始分数（基类自动填，供报告做归因）----
    l2_scores: dict = field(default_factory=dict)

    @property
    def failures(self) -> list[str]:
        return self.l1_failures + self.l2_failures   # 等价于你的 all_failures

    def to_dict(self) -> dict:
        d = {"id": self.case_id, "passed": self.passed,
             "failures": self.failures, "latency_ms": self.latency_ms}
        d.update(self.extra)
        if self.l2_scores:                       # 有分数才写，保持 agent 报告干净
            d["l2_scores"] = self.l2_scores
        return d

class BaseEvaluator(ABC):
    # ---- 子类可覆盖的类属性 ----
    valid_categories: set[str] = set()  # 空集=不校验 category
    critical_categories: set[str] = set()  # 零容忍分类（如 adversarial）
    metric_thresholds: dict[str, float] = {}  # 指标名 -> 阈值
    l2_pass_rate_threshold: float = 0.66  # L2 分数集通过率底线
    @abstractmethod
    def call_system(self, case: dict) -> dict: ...
    """调用被测系统，返回统一结构的 dict。"""

    @abstractmethod
    def check_l1(self, case: dict, actual: dict) -> list[str]: ...
    """确定性断言，返回失败列表（空=通过）。"""

    @abstractmethod
    def check_l2(self, case: dict, actual: dict) -> list[str]: ...
    """LLM 裁判打分，返回 {指标名: 分数}。

           注意：返回的是【分数】不是失败列表，
           因为 deep 模式需要聚合分数集，聚合逻辑在基类。
           """

    def build_extra(self, case: dict, actual: dict) -> dict:
        """可选钩子：子类把业务字段塞进报告。默认不加任何东西。"""
        return {}

    def validate_case(self, case: dict) -> list[str]:
        """用例格式校验，默认只查 id。子类覆盖以加自己的 schema 校验。"""
        problems = []
        if not case.get("id"):
            problems.append("缺少 id")
        if self.valid_categories and case.get("category") not in self.valid_categories:
            problems.append(f"category 非法 -> {case.get('category')}")
        return problems

    def run_case(self, case: dict, mode: str = "regress") -> CaseResult:
        """执行单条用例。

        mode:
          - explore: 只跑 L1，跳过 L2（省钱）
          - deep:    跑 N 次，L1 全绿才进 L2，分数集聚合判定
          - regress: 跑 1 次，L1 + L2 单次判定
        """
        started = time.perf_counter()

        # 采样次数：deep 模式取 case 配置，其余 1 次
        sampling_count = case.get("deep_sampling_count", 3) if mode == "deep" else 1

        # ---------- 阶段一：跑 N 次，收集 L1 通过的 actual ----------
        passed_actuals: list[dict] = []
        l1_failures: list[str] = []
        last_actual: dict = {}

        for i in range(sampling_count):
            if mode == "deep":
                print(f"    🔄 [阶段1] 采样并验证 L1 [{i + 1}/{sampling_count}]...")

            actual = self.call_system(case)
            last_actual = actual

            failures = self.check_l1(case, actual)
            if failures:
                l1_failures.extend([f"采样[{i + 1}] L1失败: {f}" for f in failures])
            else:
                passed_actuals.append(actual)

        # ---------- L1 不全绿 → 直接失败，不烧 L2 ----------
        if len(passed_actuals) < sampling_count:
            if mode == "deep":
                rate = len(passed_actuals) / sampling_count
                print(f"    ⚠️ L1 稳定性未达标 (通过率 {rate:.0%})，跳过 L2（省钱）")
            return self._make_result(
                case, last_actual, started,
                passed=False, l1_failures=l1_failures, l2_failures=[],
            )

        # ---------- explore 模式：L1 全绿即通过 ----------
        if mode == "explore":
            print("    ⏭️ 探索模式：跳过 L2 裁判（省钱）")
            return self._make_result(
                case, last_actual, started,
                passed=True, l1_failures=[], l2_failures=[],
            )

        # ---------- 阶段二：对 N 份 actual 逐一打分，收集分数集 ----------
        metric_names = case.get("llm_metrics", [])
        if not metric_names:
            if mode == "deep":
                print("    ⏭️ 未配置 llm_metrics，跳过 L2。")
            return self._make_result(
                case, last_actual, started,
                passed=True, l1_failures=[], l2_failures=[],
            )

        if mode == "deep":
            print(f"    🧠 [阶段2] L1 全绿，开始 L2 裁判打分...")

        scores_per_metric: dict[str, list[float]] = {m: [] for m in metric_names}
        l2_failures: list[str] = []

        for idx, actual in enumerate(passed_actuals):
            if not actual.get("output", "").strip():
                l2_failures.append(f"第 {idx + 1} 次采样返回空回答")
                continue
            try:
                scores = self.check_l2(case, actual)
            except Exception as e:
                l2_failures.append(f"第 {idx + 1} 次采样裁判异常: {e}")
                continue
            for name, score in scores.items():
                if name in scores_per_metric:
                    scores_per_metric[name].append(score)

        # ---------- 阶段三：分数集聚合判定 ----------
        l2_failures.extend(self.aggregate_l2(scores_per_metric))

        return self._make_result(
            case, last_actual, started,
            passed=not l2_failures, l1_failures=[], l2_failures=l2_failures,
            l2_scores=self._summarize_scores(scores_per_metric),  # ← 新增
        )

        # =====================================================
        # 聚合判定（通用规则，子类可覆盖阈值）
        # =====================================================

    def aggregate_l2(self, scores_per_metric: dict[str, list[float]]) -> list[str]:
        """分数集聚合：中位数达标 或 通过率 >= 阈值，即算通过。"""
        failures = []
        for name, scores in scores_per_metric.items():
            if not scores:
                continue
            threshold = self.metric_thresholds.get(name, 0.7)
            pass_rate = sum(1 for s in scores if s >= threshold) / len(scores)
            median = statistics.median(scores)

            print(f"    📊 [L2聚合] {name} 得分集: {[round(s, 2) for s in scores]} "
                  f"| 中位数: {median:.2f} | 通过率: {pass_rate:.0%}")

            if not (median >= threshold or pass_rate >= self.l2_pass_rate_threshold):
                failures.append(
                    f"L2聚合失败({name}): 中位数 {median:.2f}, 通过率 {pass_rate:.0%}"
                )
        return failures

        # =====================================================
        # 内部：组装 CaseResult
        # =====================================================

    def _summarize_scores(self, scores_per_metric: dict[str, list[float]]) -> dict:
        """把 {指标: [分数列表]} 压成 {指标: 中位数}，写进报告。
        用中位数而不是均值：deep 模式 N 次采样，中位数更能代表典型表现，
        且不受单次异常值影响（和 aggregate_l2 的判定口径一致）。
        """
        return {
            name: round(statistics.median(scores), 4)
            for name, scores in scores_per_metric.items()
            if scores
        }

    def _make_result(
            self, case: dict, actual: dict, started: float,
            passed: bool, l1_failures: list[str], l2_failures: list[str],
            l2_scores: dict | None = None,          # ← 新增，默认 None
    ) -> CaseResult:
        return CaseResult(
            case_id=case.get("id", ""),
            passed=passed,
            l1_failures=l1_failures,
            l2_failures=l2_failures,
            latency_ms=int((time.perf_counter() - started) * 1000),
            raw=actual,
            extra=self.build_extra(case, actual),
            l2_scores=l2_scores or {},              # ← 新增
        )
