# test_agent_tool.py
import pytest
from deepeval import assert_test
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall
from deepeval.models import DeepSeekModel

from agent_app import run_agent

judge = DeepSeekModel(
    model="deepseek-chat",
    api_key="sk-0e207da37cea4bdca40d0d2bbbe7e056",
    temperature=0
)


def test_weather_must_call_get_weather():
    """
    断言：当用户询问天气时，Agent 必须调用 get_weather 工具。
    """
    user_input = "杭州今天天气怎么样？"

    # 实际运行 Agent，拿到最终输出和工具调用轨迹
    result = run_agent(user_input)
    actual_output = result["final_content"]
    trace = result["tool_calls_trace"]

    # 将 trace 转换成 DeepEval 的 ToolCall 对象
    tools_called = [
        ToolCall(
            name=item["name"],
            input_parameters=item["arguments"],
        )
        for item in trace
    ]

    # 期望：必须调用 get_weather
    expected_tools = [ToolCall(name="get_weather")]

    test_case = LLMTestCase(
        input=user_input,
        actual_output=actual_output,
        tools_called=tools_called,
        expected_tools=expected_tools,
    )

    metric = ToolCorrectnessMetric(
        model=judge,
        threshold=1.0,          # 要求 100% 正确，即必须恰好调用 get_weather
        # 不强制参数完全匹配，只关心是否调用了正确的工具
        # 如果也想校验参数，可加上 evaluation_params=[ToolCallParams.INPUT_PARAMETERS]
    )

    assert_test(test_case, [metric])



