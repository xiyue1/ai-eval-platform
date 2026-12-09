"""大模型生成层 —— 两级回退的答案生成。

三种运行模式（按配置自动选择）：
    api        .env 配置了 LLM_BASE_URL/KEY/MODEL 时启用。
               OpenAI 兼容协议，DeepSeek / 硅基流动 / Ollama 通吃。
    extractive 未配置 API 时的回退：不联网，把 top 检索结果整理成
               带编号引用的“草稿答案”。用于无 Key 联调和演示，
               它同时是评估环节里“纯检索无生成”的基线。

Prompt 设计要点（实测迭代出的两条平衡线）：
    1. 明确指令"只依据给定资料回答"，禁止调动模型自身知识——防线一侧；
    2. 要求引用编号 [n]，答案可溯源到具体片段；
    3. 拒答句式固定为"根据现有资料无法回答该问题"——既是明确用户预期，
       也让评估端可以用字符串匹配确定性地识别拒答（见 scripts/run_judge.py）。
    本地 7B 模型曾把"严谨"执行成过度拒答（38 题评测 31 题拒答，其中大半
    一边复述正确资料一边拒答），提示词第 3-5 条就是针对该失败模式收紧的：
    资料互补须拼答案、条件须对照判断、拒答从严。
"""

from __future__ import annotations

import time

from src.config import CONFIG, LLMConfig

SYSTEM_PROMPT = (
    "你是一个严谨的知识库问答助手。你只能依据下面提供的编号资料回答问题，"
    "禁止使用资料以外的知识。回答要求：\n"
    "1. 用中文回答，先给结论，再作简要说明；\n"
    "2. 引用依据时标注资料编号，如 [1][3]；\n"
    "3. 各编号资料是同一知识库不同章节的片段，内容互补而非矛盾；把它们"
    "拼起来能得出答案时，必须直接给出答案，不得以资料之间存在差异为由回避；\n"
    "4. 资料给出的是条件、门槛或标准时，对照问题中的情形明确判断满足/不满足/"
    "还需同时满足哪些条件，不得因为问题没有直接给出结论就拒答；\n"
    "5. 拒答从严掌握：只有当所有资料都与问题无关时，才回答"
    "“根据现有资料无法回答该问题”。已经依据资料写出内容后，不得再拒答。"
)

# 查询改写的系统提示（见 LLMClient.rewrite_query）
REWRITE_SYSTEM = (
    "你是检索系统的查询改写助手。把用户的口语化问题改写为更适合文档检索的规范表述：\n"
    "1. 保留问题原意，把口语或俗称替换成正式术语（例如“留级”应改写为制度文件中的"
    "正式表述“编入下一年级”）；\n"
    "2. 补全省略的主语与语境，让问题独立可理解；\n"
    "3. 只输出改写后的问题本身，不要解释，不要加引号。\n"
    "问题已经清晰规范时，原样输出。"
)

# 多轮查询改写的系统提示（见 LLMClient.rewrite_query_with_history）
REWRITE_WITH_HISTORY_SYSTEM = (
    "你是检索系统的查询改写助手。根据对话历史，把用户最新一句话改写为"
    "可独立检索的规范问题：\n"
    "1. 补全省略的主语、宾语与限定条件（如「那它呢」「这个要求多少分」）；\n"
    "2. 把口语或俗称替换为正式术语；\n"
    "3. 只输出改写后的问题本身，不要解释，不要加引号。\n"
    "最新一句已完整时原样输出。"
)


def build_context(candidates: list[dict]) -> str:
    """把检索结果拼装成带编号的上下文文本。"""
    parts = []
    for i, c in enumerate(candidates, start=1):
        heading = f"[{c['heading']}] " if c.get("heading") else ""
        parts.append(f"[{i}] （来源：{c['source']}）{heading}{c['text']}")
    return "\n\n".join(parts)


class LLMClient:
    """生成客户端。对外只暴露 answer()，内部自动选择模式。"""

    def __init__(self, cfg: LLMConfig | None = None) -> None:
        self.cfg = cfg or CONFIG.llm
        self._client = None
        if self.cfg.api_ready:
            from openai import OpenAI
            self._client = OpenAI(
                base_url=self.cfg.base_url,
                api_key=self.cfg.api_key,
                timeout=60,
            )
            print(f"[llm] API 模式：{self.cfg.base_url} | 模型 {self.cfg.model}")
        else:
            print("[llm] 未配置 API，使用抽取式回退模式（不调用外部服务）")

    @property
    def mode(self) -> str:
        return "api" if self._client else "extractive"

    # ---- API 模式 ----

    def _chat(self, system: str, user: str, max_tokens: int | None = None) -> str:
        resp = self._client.chat.completions.create(
            model=self.cfg.model,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            temperature=self.cfg.temperature,
            max_tokens=max_tokens or self.cfg.max_tokens,
            # 思考开关仅对思考型模型生效（DashScope qwen3 系约定字段），
            # 非思考型模型会忽略，无副作用
            extra_body={"enable_thinking": self.cfg.enable_thinking},
        )
        return resp.choices[0].message.content or ""

    def rewrite_query(self, query: str) -> tuple[str, bool]:
        """查询改写：口语问题 → 检索友好的规范表述。

        解决的问题：用户说“留级”，制度文件写“编入下一年级”——
        BM25 对同义词零命中，向量相似度也偏弱，导致检索失焦。
        改写后拿规范术语去检索，生成时仍回答用户的原始问题。

        返回 (改写后查询, 是否成功)。任何失败都优雅降级为原查询，
        检索链路不因改写服务故障而不可用。
        """
        if not self._client:
            return query, False  # 抽取式模式无 LLM 可用，直接原样检索
        try:
            out = self._chat(REWRITE_SYSTEM, query, max_tokens=128).strip()
            # 模型偶尔会画蛇添足加引号或前缀，剥掉常见包装
            out = out.strip("“”\"' \n")
            return (out or query), True
        except Exception as exc:  # 网络/限流等，不让改写失败拖垮问答
            print(f"[llm] 查询改写失败，使用原问题检索：{exc}")
            return query, False

    def rewrite_query_with_history(
        self, query: str, history: list[dict] | None = None
    ) -> tuple[str, bool]:
        """多轮查询改写：结合对话历史，把追问改写成可独立检索的问题。

        history 为 OpenAI messages 风格：[{"role": "user"/"assistant", "content": ...}]。
        无历史时退化为单轮 rewrite_query，保证单轮链路行为不变。
        任何失败都优雅降级为原查询，检索链路不因改写服务故障而不可用。
        """
        if not history:
            return self.rewrite_query(query)
        if not self._client:
            # 抽取式模式：把最近几轮拼进查询，保证检索能带上语境
            ctx = "；".join(
                f"{m['role']}：{m['content'][:80]}" for m in history[-4:]
            )
            return f"{ctx}；现在问：{query}", False
        convo = "\n".join(
            f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:200]}"
            for m in history[-6:]
        )
        user_prompt = f"对话历史：\n{convo}\n\n最新一句：{query}\n\n改写为独立问题："
        try:
            out = self._chat(REWRITE_WITH_HISTORY_SYSTEM, user_prompt,
                             max_tokens=128).strip()
            out = out.strip("“”\"' \n")
            return (out or query), True
        except Exception as exc:
            print(f"[llm] 多轮查询改写失败，使用原问题检索：{exc}")
            return query, False

    # ---- 抽取式模式 ----

    @staticmethod
    def _extractive_answer(question: str, candidates: list[dict]) -> str:
        """无 API 回退：直接整理最相关片段作为“草稿答案”。

        说明：这不是真正的生成，只是把 top-3 片段按相关度罗列。
        它的价值在于（a）无 Key 时全链路仍可跑通；（b）作为
        “检索质量”的裸基线，与 LLM 生成效果形成对照。
        """
        if not candidates:
            return ("（未检索到相关内容。请先运行 scripts/ingest.py 构建索引，"
                    "或检查问题是否超出语料范围。）")
        top = candidates[:3]
        lines = [f"【抽取式模式 · 未配置 LLM API】问题：{question}",
                 "", "以下是与问题最相关的原文片段（按相关度排序）：", ""]
        for i, c in enumerate(top, start=1):
            heading = f"[{c['heading']}] " if c.get("heading") else ""
            lines.append(f"[{i}] {heading}{c['text']}")
            lines.append(f"    —— 来源：{c['source']}")
            lines.append("")
        lines.append("提示：在 .env 中配置 LLM API 后可获得连贯的生成式回答。")
        return "\n".join(lines)

    # ---- 对外入口 ----

    def answer_stream(self, question: str, candidates: list[dict]):
        """流式生成：逐段 yield 文本增量。

        界面与命令行用它实现边生成边显示，首字延迟就是检索耗时，
        不必等整段答案生成完。抽取式模式没有流可言，整体 yield 一次。
        """
        if self._client:
            context = build_context(candidates)
            user_prompt = f"问题：{question}\n\n编号资料：\n{context}"
            stream = self._client.chat.completions.create(
                model=self.cfg.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user_prompt}],
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
                extra_body={"enable_thinking": self.cfg.enable_thinking},
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        else:
            yield self._extractive_answer(question, candidates)

    def answer_stream_with_history(
        self, question: str, candidates: list[dict], history: list[dict] | None = None
    ):
        """带对话历史的流式生成。无历史时等价于 answer_stream。

        历史只影响生成阶段的 prompt（让模型知道前文语境），
        检索仍由 rewrite_query_with_history 负责。
        """
        if not history:
            yield from self.answer_stream(question, candidates)
            return
        if self._client:
            context = build_context(candidates)
            convo = "\n".join(
                f"{'用户' if m['role'] == 'user' else '助手'}：{m['content'][:300]}"
                for m in history[-6:]
            )
            user_prompt = (
                f"对话历史：\n{convo}\n\n"
                f"当前问题：{question}\n\n编号资料：\n{context}"
            )
            stream = self._client.chat.completions.create(
                model=self.cfg.model,
                messages=[{"role": "system", "content": SYSTEM_PROMPT},
                          {"role": "user", "content": user_prompt}],
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
                extra_body={"enable_thinking": self.cfg.enable_thinking},
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
        else:
            yield self._extractive_answer(question, candidates)

    def answer(self, question: str, candidates: list[dict]) -> tuple[str, float]:
        """非流式生成。返回 (回答文本, 生成耗时秒)。"""
        t0 = time.perf_counter()
        text = "".join(self.answer_stream(question, candidates))
        return text, time.perf_counter() - t0
