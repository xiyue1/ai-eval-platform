# agent_demo.py
import os
import json
from openai import OpenAI

client = OpenAI(
    api_key="sk-0e207da37cea4bdca40d0d2bbbe7e056",
    base_url="https://api.deepseek.com",
)

# =========================
# 1. 定义两个假工具函数
# =========================

def get_weather(city: str) -> str:
    """模拟获取天气，实际项目中这里调用真实天气 API。"""
    return json.dumps({"city": city, "temperature": "24℃", "condition": "晴"})

def calculate_gpa(scores: list[float]) -> str:
    """模拟计算 GPA（简单平均分）。"""
    if not scores:
        return json.dumps({"gpa": None, "error": "分数列表为空"})
    avg = sum(scores) / len(scores)
    return json.dumps({"gpa": round(avg, 2), "scores": scores})

# 工具名 → 函数的映射，用于执行模型选择的工具
TOOL_FUNCTIONS = {
    "get_weather": get_weather,
    "calculate_gpa": calculate_gpa,
}

# =========================
# 2. 用 JSON Schema 描述工具（供模型选择）
# =========================

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "获取指定城市的天气信息。当用户询问天气时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如：杭州、北京",
                    }
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_gpa",
            "description": "根据一组分数计算平均 GPA。当用户要求计算 GPA 或平均分时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "scores": {
                        "type": "array",
                        "items": {"type": "number"},
                        "description": "分数列表，例如：[85, 90, 78]",
                    }
                },
                "required": ["scores"],
            },
        },
    },
]

# =========================
# 3. Agent 主循环：调用模型 → 执行工具 → 回传结果
# =========================

def run_agent(user_input: str) -> dict:
    """
    返回一个 dict，包含：
    - final_content: 模型最终的自然语言回复
    - tool_calls_trace: 本次过程中模型调用过的工具列表（用于 Trace 和测试）
    """
    messages = [{"role": "user", "content": user_input}]
    trace = []  # 记录每一次工具调用

    while True:
        response = client.chat.completions.create(
            model="deepseek-flash",          # 可替换为 deepseek-v4-flash 等
            messages=messages,
            tools=tools,
            # 非思考模式，避免 reasoning_content 干扰简化流程
            extra_body={"thinking": {"type": "disabled"}},
        )

        msg = response.choices[0].message

        # 如果没有 tool_calls，说明模型给出了最终回复
        if not msg.tool_calls:

            return {
                "final_content": msg.content or "",
                "tool_calls_trace": trace,
            }

        # 有工具调用：将 assistant 消息（含 tool_calls）追加到历史
        messages.append(msg)

        for tool_call in msg.tool_calls:
            fn_name = tool_call.function.name
            try:
                fn_args = json.loads(tool_call.function.arguments)
            except json.JSONDecodeError:
                fn_args = {}

            # ===== Trace 日志：打印工具名称和参数 =====
            print(f"[Trace] 模型调用工具 -> {fn_name}，参数：{fn_args}")

            # 记录到 trace
            trace.append({"name": fn_name, "arguments": fn_args})

            # 执行对应的假工具
            fn = TOOL_FUNCTIONS.get(fn_name)
            if fn is None:
                tool_result = json.dumps({"error": f"未知工具：{fn_name}"})
            else:
                try:
                    tool_result = fn(**fn_args)
                except Exception as e:
                    tool_result = json.dumps({"error": str(e)})

            # 将工具结果以 role="tool" 消息回传给模型
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            })

# =========================
# 4. 手动运行演示
# =========================

if __name__ == "__main__":
    print("=== 测试 1：询问天气 ===")
    result = run_agent("杭州今天天气怎么样？")
    print("最终回复：", result["final_content"])
    print("工具调用轨迹：", result["tool_calls_trace"])
    print()

    print("=== 测试 2：计算 GPA ===")
    result = run_agent("请帮我计算 [88, 92, 79, 95] 的 GPA。")
    print("最终回复：", result["final_content"])
    print("工具调用轨迹：", result["tool_calls_trace"])


