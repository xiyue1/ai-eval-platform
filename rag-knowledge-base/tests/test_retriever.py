"""检索单元测试：RRF 融合排序与重排融合的纯逻辑（不加载任何模型）。

运行：pytest tests/ -v（在项目根目录）
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CONFIG, RetrievalConfig
from src.retriever import HybridRetriever, _tokenize_zh
from src.reranker import _minmax
from src.vector_store import VectorStore


class FakeEmbedder:
    """返回预定查询向量的假 embedder（dim=4）。"""

    dim = 4

    def __init__(self, query_vec):
        self.query_vec = np.asarray(query_vec, dtype=np.float32)

    def encode_query(self, query, use_instruction=True):
        return self.query_vec

    def encode_corpus(self, texts):
        return np.zeros((len(texts), self.dim), dtype=np.float32)


def make_retriever(query_vec, use_hybrid=True):
    """四个假块的检索器：只有 a.md 含"苹果"，但向量侧刻意让 b.md 相似度更高，
    从而验证 RRF 能被 BM25 一路把 a.md 拉回第一。

    语料 4 块而命中词只占 1 块：rank_bm25 的 IDF 在词频过半时为 0，
    语料太小会让 BM25 整路失效，凑不够对照。
    """
    cfg = RetrievalConfig(use_hybrid=use_hybrid, dense_k=2, bm25_k=2,
                          final_k=2, use_rerank=False)
    store = VectorStore(4)
    embeddings = np.asarray(
        [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float32)
    store.metas = [
        {"chunk_id": "a.md::0000", "source": "a.md", "heading": "", "text": "苹果 发布了"},
        {"chunk_id": "b.md::0000", "source": "b.md", "heading": "", "text": "香蕉 上架了"},
        {"chunk_id": "c.md::0000", "source": "c.md", "heading": "", "text": "手机 开售了"},
        {"chunk_id": "d.md::0000", "source": "d.md", "heading": "", "text": "电脑 补货了"},
    ]
    import faiss
    store.index.add(embeddings)
    return HybridRetriever(store, FakeEmbedder(query_vec), cfg)


def test_tokenize_zh_filters_punct():
    tokens = _tokenize_zh("苹果，发布了！")
    assert "苹果" in tokens and "，" not in tokens


def test_rrf_pulls_bm25_hit_to_top():
    ret = make_retriever([1, 0, 0, 0], use_hybrid=True)
    hits = ret.search("苹果", k=2)
    # 纯向量把 b.md 排前，BM25 只有 a.md 命中"苹果"，RRF 后 a.md 应回到第一
    assert hits[0]["source"] == "a.md"


def test_dense_only_keeps_vector_order():
    ret = make_retriever([1, 0, 0, 0], use_hybrid=False)
    hits = ret.search("苹果", k=2)
    assert hits[0]["source"] == "b.md"


def test_rerank_weight_respected_in_minmax():
    vals = np.asarray([1.0, 2.0, 3.0])
    normed = _minmax(vals)
    assert np.allclose(normed, [0.0, 0.5, 1.0])
    # 全相等时退化为中性值，避免除零
    flat = _minmax(np.asarray([2.0, 2.0]))
    assert np.allclose(flat, [0.5, 0.5])


def test_default_rerank_mode_is_fuse():
    # 块级实验的结论：fuse 保留召回先验，块级召回与纯 rank 持平且 MRR 更高
    assert CONFIG.retrieval.rerank_mode == "fuse"
