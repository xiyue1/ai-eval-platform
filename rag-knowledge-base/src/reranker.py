"""交叉编码器重排（rerank）—— 检索质量的第二级放大器。

双塔 vs 交叉编码器：
    双塔（embedding）：query 和文档各自独立编码成向量再比对，
        可离线建库、在线毫秒级检索，但交互浅，精度有天花板；
    交叉编码器：把 (query, doc) 拼在一起送进模型逐 token 交叉注意力，
        精度显著更高，但必须逐对在线计算，无法预建索引。

所以工程上的标准打法是漏斗结构：
    稠密+BM25 召回 top-20（快而粗） → 交叉编码器精排留 top-7（慢而准）。
    重排只在 20 个候选上算，延迟可控（GPU 上几十毫秒）。

重排的两种用法（rerank_mode，对照实验见实验报告）：
    rank  按重排分直接重新排序——重排说了算；
    fuse  重排分与召回分加权融合。纯 rank 的实测问题：交叉编码器对
          数字+同词型干扰块抵抗力弱，偶尔会把召回器排对的正确块挤下去，
          来源级 hit@1 反而低于不加重排；fuse 保留召回排名作为先验，
          让重排做有限修正而不是全盘推翻。
"""

from __future__ import annotations

import numpy as np

from src.config import CONFIG, ModelConfig


def _minmax(values: np.ndarray) -> np.ndarray:
    """候选集内 min-max 归一化。全相等（如只有一条候选）时返回中性值 0.5。"""
    lo, hi = float(values.min()), float(values.max())
    if hi - lo <= 1e-9:
        return np.full(len(values), 0.5)
    return (values - lo) / (hi - lo)


class Reranker:
    """bge-reranker-base 封装。score 为相关性 logits，越大越相关。"""

    def __init__(self, cfg: ModelConfig | None = None) -> None:
        self.cfg = cfg or CONFIG.models
        from sentence_transformers import CrossEncoder

        import torch
        device = self.cfg.device if torch.cuda.is_available() else "cpu"
        # bge-reranker-base 单语料场景 fp16 精度足够，减半显存、约提 1 倍吞吐
        self.max_length = 512
        self.model = CrossEncoder(
            self.cfg.reranker_model,
            device=device,
            max_length=self.max_length,
            automodel_args={"torch_dtype": torch.float16} if device == "cuda" else {},
        )
        print(f"[reranker] 已加载 {self.cfg.reranker_model} | 设备 {device}")

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        """对候选列表重排，返回 top_k。

        rank 模式直接按重排分排序；fuse 模式把重排分（sigmoid 后候选内
        归一化）与召回分（RRF 优先，无混合检索时退化为向量相似度）加权
        融合。两种模式下都保留原检索分数字段（rrf_score/score）并新增
        rerank_score，便于在界面上对比重排前后的排序变化。
        """
        if not candidates:
            return []
        # 打分同样使用标题+正文的检索表示，与向量编码口径一致。
        # rerank_mode/weight 在调用时读取（而非 __init__ 时固化），实验
        # 脚本和 Web 界面热改配置后无需重载模型即可生效。
        from src.retriever import chunk_repr
        pairs = [(query, chunk_repr(c)) for c in candidates]
        scores = self.model.predict(pairs, batch_size=16)
        scores = np.asarray(scores, dtype=np.float64)
        probs = 1.0 / (1.0 + np.exp(-scores))  # logits → [0,1] 相关概率

        if CONFIG.retrieval.rerank_mode == "fuse":
            rank_scores = np.asarray(
                [c.get("rrf_score", c.get("score", 0.0)) for c in candidates],
                dtype=np.float64)
            weight = float(CONFIG.retrieval.rerank_weight)
            fused = weight * _minmax(probs) + (1.0 - weight) * _minmax(rank_scores)
            ranked = sorted(
                ({**c, "rerank_score": float(p), "fused_score": float(f)}
                 for c, p, f in zip(candidates, probs, fused)),
                key=lambda x: x["fused_score"], reverse=True,
            )
        else:
            ranked = sorted(
                ({**c, "rerank_score": float(s)} for c, s in zip(candidates, scores)),
                key=lambda x: x["rerank_score"], reverse=True,
            )
        return ranked[:top_k]
