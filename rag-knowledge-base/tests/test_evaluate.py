"""评估器单元测试：来源级 / 块级指标与拒答题跳过逻辑（纯计算，不加载模型）。

运行：pytest tests/ -v（在项目根目录）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CONFIG
from src.evaluate import (chunk_query_metrics, evaluate_retrieval,
                          query_metrics)


def make_context(source, chunk_id):
    return {"source": source, "chunk_id": chunk_id, "heading": "", "text": ""}


def test_query_metrics_source_level():
    contexts = [make_context("a.md", "a.md::0000"), make_context("b.md", "b.md::0000")]
    m1 = query_metrics(contexts, relevant=["b.md"], k=1)
    assert m1["hit@1"] == 0.0          # 第一名是 a.md，不算命中
    assert m1["recall@1"] == 0.0 and m1["mrr@1"] == 0.0
    m2 = query_metrics(contexts, relevant=["b.md"], k=2)
    assert m2["hit@2"] == 1.0
    assert m2["recall@2"] == 1.0
    assert m2["mrr@2"] == 0.5          # 首个相关来源排第 2


def test_query_metrics_dedup_keeps_first_rank():
    # 同一来源重复出现时，排名按首次出现位置计
    contexts = [make_context("a.md", "a.md::0000"), make_context("a.md", "a.md::0001")]
    m = query_metrics(contexts, relevant=["a.md"], k=2)
    assert m["mrr@2"] == 1.0


def test_chunk_query_metrics():
    contexts = [make_context("a.md", "a.md::0000"), make_context("a.md", "a.md::0001")]
    m = chunk_query_metrics(contexts, ["a.md::0001"], k=2)
    assert m["chunk_hit@2"] == 1.0
    assert m["chunk_recall@2"] == 1.0


class FakeRetriever:
    """按查询返回固定候选：第 i 块来自 f"{query}.md"。"""

    def search(self, query, k):
        return [make_context(f"{query}.md", f"{query}.md::{i:04d}")
                for i in range(k)]


class FakePipeline:
    retriever = FakeRetriever()
    reranker = None
    cfg = CONFIG


def test_evaluate_skips_refusal_rows():
    eval_set = [
        {"query": "甲", "relevant": ["甲.md"], "reference": "",
         "gold_chunks": ["甲.md::0000"]},
        {"query": "乙", "relevant": [], "reference": "语料外", "gold_chunks": []},
    ]
    m = evaluate_retrieval(FakePipeline(), eval_set, k=2)
    assert m["n_queries"] == 1            # 拒答题不参与检索指标
    assert m["n_refusal_rows"] == 1
    assert m["hit@1"] == 1.0              # 候选第一块来源即 甲.md
    assert m["chunk_hit@1"] == 1.0
