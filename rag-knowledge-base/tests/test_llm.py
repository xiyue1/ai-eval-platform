"""生成层单元测试：抽取式回退与上下文拼装（离线，不调用任何外部服务）。

运行：pytest tests/ -v（在项目根目录）
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm import LLMClient, build_context


def test_build_context_numbers_and_sources():
    cands = [
        {"source": "a.md", "heading": "条件", "text": "绩点不低于3.0"},
        {"source": "b.md", "heading": "", "text": "名额5人"},
    ]
    ctx = build_context(cands)
    assert "[1] （来源：a.md）[条件] 绩点不低于3.0" in ctx
    assert "[2] （来源：b.md）名额5人" in ctx   # 无标题的块不显示空方括号


def test_extractive_mode_fallback():
    client = LLMClient.__new__(LLMClient)   # 跳过 __init__ 的 API 探测
    client.cfg = None
    client._client = None
    assert client.mode == "extractive"

    # 改写降级：抽取式模式没有 LLM 可用，原样返回
    assert client.rewrite_query("测试问题") == ("测试问题", False)

    # 回答：整体 yield 一次，内容带来源标注
    cands = [{"source": "a.md", "heading": "条件", "text": "绩点不低于3.0"}]
    deltas = list(client.answer_stream("绩点要求", cands))
    assert len(deltas) == 1
    assert "绩点不低于3.0" in deltas[0] and "a.md" in deltas[0]

    text, sec = client.answer("绩点要求", cands)
    assert text == deltas[0] and sec >= 0
