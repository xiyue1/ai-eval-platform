# 临时脚本，跑完就删
from src.pipeline import RAGPipeline
from src.evaluate import load_eval_set

pipeline = RAGPipeline().load()
ranks = []
for row in load_eval_set():
    if not row.get("gold_chunks"):
        continue
    sq, _ = pipeline.llm.rewrite_query(row["query"])
    cands = pipeline.retriever.search(sq, k=pipeline.cfg.retrieval.dense_k)
    cands = pipeline.reranker.rerank(sq, cands, top_k=len(cands))  # 不截断
    ids = [c["chunk_id"] for c in cands]
    gold = row["gold_chunks"][0]
    r = ids.index(gold) + 1 if gold in ids else -1
    ranks.append(r)
    print(f"{row['query'][:18]:18s} gold排名={r}")

print(f"\n排名分布: 第1名={ranks.count(1)}, 第2名={ranks.count(2)}, 第3名={ranks.count(3)}, 第4+={sum(1 for r in ranks if r>3)}")
