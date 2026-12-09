"""LLM-as-judge 幻觉评估：检索指标之外的生成质量体检。

思路：
    检索指标（hit/recall/MRR）只衡量"依据送到了没有"，衡量不了生成端
    有没有把依据用对。本脚本对每题跑完整问答，再让判分模型做事实核查，
    产出三个桶：

        忠实且正确   每个事实性断言都有资料出处，且结论与参考答案一致；
        幻觉         存在资料中找不到依据的断言（编数字/编条款）；
        拒答         以"资料未提及"作答。是否得当不依赖判分模型——
                    评测集带 relevant 标注：语料有答案却拒答=过度拒答，
                    语料无答案（relevant 为空，坏例回流题）拒答=得当。

    拒答用确定性规则识别（系统提示词固定了拒答句式，答案含标记词即算），
    不交给判分模型自由发挥；判分模型只判忠实度与正确性，temperature=0，
    输出 JSON，解析失败重试一次，仍失败该题记无效。

    判分模型与生成模型解耦：JUDGE_BASE_URL/JUDGE_API_KEY/JUDGE_MODEL
    环境变量优先，缺省回落到生成端配置（本地小模型自判有同源偏差，
    结论解读时注意；换云端判官只需设 JUDGE_* 变量）。

产出：
    outputs/judge_results.jsonl   每题明细（答案/引用/判定）
    终端汇总                      三桶占比

用法：python scripts/run_judge.py [--limit N] [--show-fail]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CONFIG
from src.evaluate import load_eval_set
from src.llm import build_context
from src.pipeline import RAGPipeline

# 拒答标记：生成端被要求用固定句式拒答（见 src/llm.py SYSTEM_PROMPT），
# 答案中出现任一标记即按拒答归类，不做模型判定
REFUSAL_MARKERS = ("无法回答", "资料中未提及", "资料未提及", "无法确定")

JUDGE_PROMPT_HEAD = """你是严格的事实核查员。给定一个问题、一份助手回答和检索到的编号资料，请逐项核查并只输出 JSON（不要输出其他文字）：

{
  "faithful": true/false,          // 回答中的所有事实性断言是否都能在资料中找到依据（禁止使用资料外知识补充数字、比例、条款）
  "unsupported": ["..."],          // 资料中找不到依据的具体断言，没有则为空数组
  "correct": true/false,           // 回答的实质结论是否与参考答案一致（数值和结论都对才算对；参考答案仅作对照，不可作为回答的依据来源）
  "reason": "30字以内说明"
}
"""

JUDGE_PROMPT_TAIL = """问题：{question}
参考答案：{reference}
助手回答：{answer}
编号资料：
{context}"""


def _strip_think(text: str) -> str:
    """思考型模型可能输出 <think>...</think>，剥掉。"""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


def parse_verdict(text: str) -> dict | None:
    """从判分输出中提取 JSON 对象；容忍 ```json 围栏。"""
    text = _strip_think(text)
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="只评前 N 题（调试用）")
    parser.add_argument("--show-fail", action="store_true", help="打印每条不合格判定")
    parser.add_argument("--temperature", type=float, default=None,
                        help="覆盖生成温度。评估建议 0：同一提示词可复现，"
                             "提示词版本间的对比才公平")
    args = parser.parse_args()

    base_url = os.getenv("JUDGE_BASE_URL", CONFIG.llm.base_url)
    api_key = os.getenv("JUDGE_API_KEY", CONFIG.llm.api_key)
    model = os.getenv("JUDGE_MODEL", CONFIG.llm.model)
    if not (base_url and api_key and model):
        raise SystemExit("未配置 LLM API（生成与判分都需要）。见 .env.example。")
    from openai import OpenAI
    judge = OpenAI(base_url=base_url, api_key=api_key, timeout=120)
    print(f"[judge] 判分模型 {model} @ {base_url}")

    if args.temperature is not None:
        CONFIG.llm.temperature = args.temperature
        print(f"[judge] 生成温度覆盖为 {args.temperature}")

    eval_set = load_eval_set()
    if args.limit:
        eval_set = eval_set[:args.limit]
    pipeline = RAGPipeline().load()
    if not pipeline.llm or pipeline.llm.mode != "api":
        raise SystemExit("生成端未配置 API，无法做生成质量评估。")

    out_path = CONFIG.paths.outputs_dir / "judge_results.jsonl"
    n_valid = faithful_correct = hallucinated = 0
    refusals = over_refusal = proper_refusal = 0
    with out_path.open("w", encoding="utf-8") as f:
        for i, row in enumerate(eval_set, 1):
            result = pipeline.query(row["query"])
            is_refusal = any(m in result.answer for m in REFUSAL_MARKERS)
            verdict = None
            if not is_refusal:  # 拒答题无断言可核查，不送判分
                prompt = (JUDGE_PROMPT_HEAD + JUDGE_PROMPT_TAIL.format(
                    question=row["query"], reference=row["reference"],
                    answer=result.answer, context=build_context(result.contexts)))
                for _ in range(2):  # JSON 解析失败重试一次
                    try:
                        resp = judge.chat.completions.create(
                            model=model, temperature=0,
                            messages=[{"role": "user", "content": prompt}],
                            extra_body={"enable_thinking": False},
                        )
                        verdict = parse_verdict(resp.choices[0].message.content or "")
                        if verdict:
                            break
                    except Exception as exc:
                        print(f"[judge] Q{i} 调用失败：{exc}")
                if verdict is None:
                    print(f"[judge] Q{i} 判分无效，跳过")
                    continue

            n_valid += 1
            if is_refusal:
                refusals += 1
                if row["relevant"]:  # 语料有答案却拒答
                    over_refusal += 1
                    label = "过度拒答"
                else:
                    proper_refusal += 1
                    label = "得当拒答"
            elif verdict.get("faithful") and verdict.get("correct"):
                faithful_correct += 1
                label = "OK"
            else:
                hallucinated += 1
                label = "HALLUC"
            print(f"Q{i:>2} [{label}] {row['query']}")
            if args.show_fail and label in ("HALLUC", "过度拒答"):
                print(f"     答: {result.answer[:150]}".replace("\n", " "))
                if verdict:
                    print(f"     判: {verdict.get('reason', '')} | "
                          f"无依据: {verdict.get('unsupported', [])}")

            f.write(json.dumps({
                "query": row["query"], "answer": result.answer,
                "reference": row["reference"], "label": label,
                "verdict": verdict, "rewritten": result.rewritten_query,
                "sources": [c["source"] for c in result.contexts],
            }, ensure_ascii=False) + "\n")

    print(f"\n===== 汇总（{n_valid} 题有效） =====")
    print(f"忠实且正确   {faithful_correct}/{n_valid} = {faithful_correct / max(n_valid, 1):.1%}")
    print(f"幻觉         {hallucinated}/{n_valid} = {hallucinated / max(n_valid, 1):.1%}")
    print(f"拒答         {refusals} 题（过度拒答 {over_refusal} / 得当拒答 {proper_refusal}）")
    print(f"明细已写入 {out_path}")


if __name__ == "__main__":
    main()
