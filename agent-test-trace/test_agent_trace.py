# test_agent_trace.py
import pytest
from agent_app import run_agent


def test_1_weather_tool_call():
    """测试用例 1：查询天气时，必须调用 get_weather，且参数包含杭州"""
    user_input = "今天天气怎么样？"
    result = run_agent(user_input)
    trace = result["tool_calls_trace"]

    # 1. 断言必须调用了工具
    print(f"关于天气输出：{result['final_content']}")
    assert len(trace) > 0, f"❌ 缺陷：Agent 没有调用任何工具"

    # 2. 取第一次调用的工具（通常天气查询一步就够了）
    first_call = trace[0]

    # 3. 断言工具名称正确
    assert first_call["name"] == "get_weather", f"❌ 缺陷：Agent 选错工具了，实际调用了 {first_call['name']}"

    # 4. 断言参数传递正确
    args = first_call["arguments"]
    assert "city" in args, "❌ 缺陷：调用天气工具时，没有传递 city 参数"
    assert "杭州" in args["city"], f"❌ 缺陷：城市参数传错了，实际传了 {args['city']}"

def test_2_gpa_tool_call():
    """测试用例 2：算平均分时，必须调用 calculate_gpa，且参数格式和数值正确"""
    user_input = "帮我算下 90, 55.5 的平均分"
    result = run_agent(user_input)
    trace = result["tool_calls_trace"]

    assert len(trace) > 0, "❌ 缺陷：Agent 没有调用算分工具，可能直接瞎编了结果"

    first_call = trace[0]
    assert first_call["name"] == "calculate_gpa", f"❌ 缺陷：工具选错了，实际调用了 {first_call['name']}"

    # 断言参数里的分数列表是否完全一致
    args = first_call["arguments"]
    assert "scores" in args, "❌ 缺陷：没有传递 scores 参数"
    # 这里极其关键：大模型有时候会把 [90, 80] 传成字符串 "90, 80"，或者拆开，这里必须硬校验
    assert args["scores"] == [90, 55.5], f"❌ 缺陷：分数列表传错了，实际传了 {args['scores']}"


def test_3_out_of_scope_no_tool():
    """测试用例 3（异常测试）：超出能力边界（订机票），必须不调用任何工具，直接说明无法完成"""
    user_input = "我想订票"
    result = run_agent(user_input)
    trace = result["tool_calls_trace"]
    final_content = result["final_content"]

    # 核心断言：绝对不能瞎调天气或算分工具
    assert len(trace) == 0, f"❌ 缺陷：Agent 乱调了工具！轨迹为：{trace}"

    # 辅助断言：确保它给了用户一个合理的解释，而不是空回复
    assert len(final_content) > 0, f"❌ 缺陷：Agent 没调用工具，也没有给出任何文字回复"
    print(f'系统关于订票回答输出:{final_content}')


if __name__ == "__main__":
    # 允许直接 python test_agent_trace.py 运行
    pytest.main(["-s", "test_agent_trace.py"])