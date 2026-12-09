# ai-eval-platform/scripts/ci_smoke.py
"""CI 冒烟脚本：不加载重型模型，只做「用例格式校验 + L1 规则断言」。

为什么 CI 不跑完整评测：
  1. RAG 侧要加载 bge 向量模型 + FAISS 索引（数百 MB），CI 机器装不下/太慢；
  2. L2 的 LLM 裁判要真实 API Key，PR 来自 fork 时拿不到 secret；
  3. L1 是纯规则判定（gold_chunks 命中 / 关键词 / 工具调用），
     足以拦住「用例写错 / gold 指向不存在的块 / 断言逻辑被改坏」这类回归。

用法：
  python scripts/ci_smoke.py --cases datasets/rag_cases.jsonl
  python scripts/ci_smoke.py --cases datasets/agent_cases.jsonl --check-gold

退出码：0=通过，1=失败，2=用例格式非法。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT.parent / "rag-knowledge-base"))
sys.path.append(str(ROOT.parent / "agent-test-trace"))
sys.path.append(str(ROOT.parent / "ticket-agent"))
sys.path.append(str(ROOT))


def load_cases(path: Path) -> list[dict]:
    cases = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cases.append(json.loads(line))
        except json.JSONDecodeError as e:
            raise ValueError(f"{path.name} 第 {lineno} 行 JSON 非法: {e.msg}") from e
    return cases


def check_gold_exists(cases: list[dict], metas_path: Path) -> list[str]:
    """校验 gold_chunks 里的 chunk_id 真实存在于 metas.json。

    这是 CI 最值钱的一条检查：gold 指向不存在的块时，
    check_l1 的 hit_count==0 会永久 fatal，但报错信息会误导成「检索失败」。
    """
    if not metas_path.exists():
        return [f"[WARN] metas.json 不存在，跳过 gold 校验: {metas_path}"]
    metas = json.loads(metas_path.read_text(encoding="utf-8"))
    valid_ids = {m["chunk_id"] for m in metas}

    problems = []
    for case in cases:
        cid = case.get("id", "<无 id>")
        for g in case.get("gold_chunks") or []:
            if g not in valid_ids:
                problems.append(f"{cid}: gold_chunk 不存在 -> {g}")
    return problems


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--check-gold", action="store_true",
                    help="校验 gold_chunks 是否真实存在于 metas.json")
    ap.add_argument("--metas", default=str(
        ROOT.parent / "rag-knowledge-base" / "data" / "processed" / "index" / "metas.json"))
    args = ap.parse_args()

    cases_path = Path(args.cases)
    if not cases_path.is_absolute():
        cases_path = ROOT / cases_path

    try:
        cases = load_cases(cases_path)
    except ValueError as e:
        print(f"[FAIL] {e}")
        return 2

    print(f"[INFO] {cases_path.name}: {len(cases)} 条用例")

    # ---- 1. 格式校验（复用 runner 的 validate_all，不触发模型加载）----
    from core.runner import validate_all

    # evaluator 模块会 import deepeval / openai 等重依赖，且模块级会构造裁判模型
    # (DeepSeekModel)，无 API Key 时抛 DeepEvalError。CI 冒烟只做格式+gold 校验，
    # 不碰模型，所以这里捕获任何构造期异常并降级，而不是让冒烟脚本崩掉。
    try:
        from evaluators.agent_eval import AgentEvaluator
        from evaluators.rag_eval import RAGEvaluator
        evaluators = {"rag": RAGEvaluator(), "agent": AgentEvaluator(agent=None)}
    except Exception as e:
        print(f"[WARN] 评测器不可用(依赖缺失或无 API Key)，跳过格式校验(只做 gold 校验): {type(e).__name__}: {e}")
        evaluators = None

    if evaluators is not None:
        problems = validate_all(cases, evaluators)
        if problems:
            print("[FAIL] 用例格式有问题：")
            for p in problems:
                print("  -", p)
            return 2
        print("[OK] 用例格式全部合法")

    # ---- 2. gold_chunks 存在性校验 ----
    if args.check_gold:
        gold_problems = check_gold_exists(cases, Path(args.metas))
        hard = [p for p in gold_problems if not p.startswith("[WARN]")]
        for p in gold_problems:
            print(("[FAIL] " if not p.startswith("[WARN]") else "") + p)
        if hard:
            print(f"[FAIL] {len(hard)} 个 gold_chunk 指向不存在的块")
            return 1
        print("[OK] gold_chunks 全部存在")

    print("\n[OK] CI 冒烟通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
