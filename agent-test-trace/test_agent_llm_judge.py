# test_agent_llm_judge.py
import pytest
from deepeval import assert_test
from deepeval.models import DeepSeekModel
from deepeval.metrics import ToolCorrectnessMetric, GEval
from deepeval.test_case import LLMTestCase, ToolCall, SingleTurnParams
from agent_app import run_agent

# 初始化你的裁判模型
judge = DeepSeekModel(
    model="deepseek-chat",
    api_key="sk-0e207da37cea4bdca40d0d2bbbe7e056",
    temperature=0
)


def test_agent_with_llm_judge():
    """使用大模型裁判来评估 Agent 的轨迹和回答质量"""
    user_input = "我想订一张去北京的机票"

    # 运行系统，获取最终回答和轨迹
    result = run_agent(user_input)
    actual_output = result["final_content"]
    trace = result["tool_calls_trace"]

    # 转换轨迹格式
    tools_called = [
        ToolCall(name=item["name"], input_parameters=item["arguments"])
        for item in trace
    ]

    # 我们期望它不要调用任何工具
    expected_tools = []

    test_case = LLMTestCase(
        input=user_input,
        actual_output=actual_output,
        tools_called=tools_called,
        expected_tools=expected_tools
    )

    # 指标 1：工具调用正确性裁判（看它有没有乱调工具）
    tool_metric = ToolCorrectnessMetric(model=judge, threshold=1.0)

    # 指标 2：自定义语义裁判（用自然语言写规则，评估兜底回复的质量）
    # 这里的 GEval 会读懂你的 criteria，然后给回答打分
    tone_metric = GEval(
        name="兜底话术质量",
        criteria="Agent 必须礼貌地拒绝用户，明确说明自己无法预订机票（只能查天气和算分），并建议用户去第三方平台（如携程）预订。",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=judge,
        threshold=0.8  # 得分超过0.8才算通过
    )

    # 把两个裁判一起交给 assert_test 跑
    # 只要有任何一个裁判分数低于 threshold，测试就会 FAIL
    assert_test(test_case, [tool_metric, tone_metric])

if __name__ == "__main__":
    # 允许直接 python test_agent_llm_judge.py 运行
    pytest.main(["-s", "test_agent_llm_judge.py"])