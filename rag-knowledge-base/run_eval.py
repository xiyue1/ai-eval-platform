import json
import os
import sys
from pathlib import Path

# 把项目根目录加入路径，这样才能 import src
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.pipeline import RAGPipeline
from deepeval.models import DeepSeekModel
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric, ContextualRecallMetric
from deepeval.test_case import LLMTestCase

# ==========================================
# 1. 初始化被测系统与裁判模型
# ==========================================
print("正在加载 RAG 系统，请稍候...")
pipeline = RAGPipeline().load()
print("✅ RAG 系统加载完毕！\n")

# 初始化裁判模型 (请换成你自己的 Key)
deepseek_model = DeepSeekModel(
    model="deepseek-chat",
    api_key="sk-0e207da37cea4bdca40d0d2bbbe7e056"  # ⚠️ 记得替换你的真实 Key
)

relevancy_metric = AnswerRelevancyMetric(model=deepseek_model, threshold=0.7)
faithfulness_metric = FaithfulnessMetric(model=deepseek_model, threshold=0.7)
recall_metric = ContextualRecallMetric(model=deepseek_model, threshold=0.7)


# ==========================================
# 2. 封装被测系统的调用函数 (改造点：提取 ID)
# ==========================================
def call_rag_system(query):
    """
    调用 RAG 系统获取回答、检索上下文，以及【最关键的底层 ID】
    """
    stream, holder = pipeline.query_stream(query)

    # 1. 拼接流式回答
    actual_output = ""
    for delta in stream:
        actual_output += delta

    # 2. 提取上下文文本 和 检索到的 Chunk ID
    result = holder["result"]
    retrieval_context = []
    retrieved_ids = []

    for c in result.contexts:
        # 提取正文
        text_content = c.get("text", c.get("content", str(c)))
        retrieval_context.append(text_content)
        # 提取底层字典里的 chunk_id
        retrieved_ids.append(c.get("chunk_id", ""))

    return actual_output, retrieval_context, retrieved_ids


# ==========================================
# 3. 加载评测集
# ==========================================
def load_eval_data(filepath, limit=10):
    """读取 JSONL 格式的评测集文件"""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到评测集文件：{filepath}，请检查路径是否正确！")

    data = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))

    return data[:limit]


# ==========================================
# 4. 主执行流程
# ==========================================
def main():
    # ⚠️ 请确保这里是你真实的评测集路径
    eval_file = "data/eval/eval_set.jsonl"

    try:
        dataset = load_eval_data(eval_file, limit=10)  # 建议先跑 5 条看看效果
    except FileNotFoundError as e:
        print(e)
        return

    print(f"✅ 成功加载 {len(dataset)} 条评测集，开始执行自动化测试...\n")
    print("=" * 70)

    for i, item in enumerate(dataset):
        query = item["query"]
        reference = item.get("reference", "")
        gold_chunks = item.get("gold_chunks", [])  # 评测集里标注的标准 ID 列表

        print(f"[{i + 1}/{len(dataset)}] 🎯 正在评测问题: {query}")

        try:
            actual_output, retrieval_context, retrieved_ids = call_rag_system(query)
        except Exception as e:
            print(f"❌ 调用系统出错，跳过此条。错误: {e}")
            continue

        # --- 核心比对 1：基于 ID 的精确命中率 (文档级) ---
        # 检查期望的 gold_chunks 是否在实际检索到的 retrieved_ids 中
        hits = [g for g in gold_chunks if g in retrieved_ids]
        hit_rate = 1.0 if len(hits) > 0 else 0.0

        if hit_rate == 0.0:
            print("❌ 致命检索错误！直接拦截，跳过语义打分（省Token）")
            print(f"   🎯 期望ID: {gold_chunks}")
            print(f"   📦 实际ID: {retrieved_ids}")
            print("\n🚨 【严重缺陷：底层检索失效】")
            print("   -> 归因：目标文档块根本没有被找回。")
            print("   -> 建议：排查 Embedding 模型、分词器(BM25)、或者文档分块(Chunking)是否切碎了语义。")
            continue  # 直接跳过这一条的后面打分环节
        else:
            # 只有检索没问题，才进入软指标（大模型裁判）打分环节

        # --- 核心比对 2：DeepEval 语义裁判 ---
            test_case = LLMTestCase(
                input=query,
                actual_output=actual_output,
                retrieval_context=retrieval_context,
                expected_output=reference
            )

            relevancy_metric.measure(test_case)
            faithfulness_metric.measure(test_case)
            recall_metric.measure(test_case)

            # --- 打印综合报告 ---
            print(f"\n📊 【得分报告】")
            print(f"   🎯 期望ID: {gold_chunks}")
            print(f"   📦 实际ID: {retrieved_ids}")
            print(
                f"   [精确命中率]: {hit_rate:.2f} | [语义召回率]: {recall_metric.score:.2f} | [忠实度]: {faithfulness_metric.score:.2f} | [相关性]: {relevancy_metric.score:.2f}")

            # --- 升级版：智能归因引擎 ---
            if recall_metric.score < 0.7:
                print("\n⚠️ 【缺陷：信息覆盖不全】")
                print("   -> 归因：找到了正确的文档块，但内容没有覆盖标准答案。")
                print("   -> 建议：检查 Reranker 是否把真正有用的段落挤到了后面，或者 Top-K 设得太小。")
            elif faithfulness_metric.score < 0.7:
                print("\n⚠️ 【缺陷：模型幻觉】")
                print("   -> 归因：资料给对了，但大模型没管住嘴，自己瞎编了。")
                print("   -> 建议：优化 System Prompt，严格限制只根据上下文回答；或降低 Temperature。")
            elif relevancy_metric.score < 0.7:
                print("\n⚠️ 【缺陷：答非所问】")
                print("   -> 归因：回答偏题了。")
                print("   -> 建议：检查用户提问意图识别逻辑，或调整 Prompt。")
            else:
                print("\n✅ 【完美】：检索精准，生成靠谱。")

            # 如果有任何一个指标偏低，打印案发现场
            if min(relevancy_metric.score, faithfulness_metric.score, recall_metric.score) < 0.7:
                print("\n🔍 【案发现场勘查】：")
                print(f"   标准答案: {test_case.expected_output}")
                print(f"   系统回答: {test_case.actual_output}")
                # 只截取前 300 个字符打印上下文，防止刷屏
                print(f"   检索到的上下文(前300字): {str(test_case.retrieval_context)[:300]}...")

            print("=" * 70 + "\n")


if __name__ == "__main__":
    main()