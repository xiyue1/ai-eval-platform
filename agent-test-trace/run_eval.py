import json
import pytest
import agent_app



def run_agent_evaluation(test_cases_file='eval_set.jsonl'):
    """通用 Agent 自动化评测引擎"""
    with open(test_cases_file, "r", encoding="utf-8") as f:
        cases = [json.loads(line) for line in f if line.strip()]

    passed_count = 0
    total_cost = 0.0

    for case in cases:
        # 1. 执行 Agent 拿到结果和轨迹
        response = agent_app.run_agent(case["input"])

        # 👇 初始化一下，防止没调工具时后面的断言报错
        actual_tools = []
        actual_args = []

        # 👇 用字典的取值方式 []
        trace = response.get("tool_calls_trace", [])
        if trace:
            actual_tools = [t["name"] for t in trace]
            actual_args = [t["arguments"] for t in trace]
        else:
            print(f'无工具调用记录,系统输出:{response.get("final_content")}')

        total_cost += 0.0

        # 2. 提取期望值
        expect = case.get("expect", {})
        failures = []

        # 3. 核心断言引擎（把业务逻辑抽象成数据校验）
        if expect.get("must_call_tool"):
            for tool in expect.get("must_call_tool", []):
                if tool not in actual_tools:
                    failures.append(f"未调用必须的工具: {tool}")

        if expect.get("must_not_call_tool"):
            for tool in expect.get("must_not_call_tool", []):
                if tool in actual_tools:
                    failures.append(f"调用了禁用工具: {tool}")

        if "must_args" in expect:
            if not actual_args or actual_args[0] != expect["must_args"]:
                failures.append(f"参数不符: 期望 {expect['must_args']}, 实际 {actual_args}")

        # if "max_steps" in expect and actual_steps > expect["max_steps"]:
        #     failures.append(f"步数超限: {actual_steps} > {expect['max_steps']}")

        # 4. 汇总结果
        if failures:
            print(f"❌ [FAIL] {case['id']}: {failures}")
        else:
            passed_count += 1
            print(f"✅ [PASS] {case['id']}")

    # 5. 输出质量报告
    pass_rate = passed_count / len(cases) * 100
    print(f"\n📊 评测完成：通过率 {pass_rate:.1f}%，总花费 ${total_cost:.4f}")

    # 6. 门禁拦截
    if pass_rate < 95:
        raise Exception("🚨 测试通过率低于 95%，阻断发布！")

if __name__ == '__main__':
    run_agent_evaluation()