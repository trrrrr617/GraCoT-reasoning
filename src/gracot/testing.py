"""Deterministic test doubles for smoke tests without model downloads."""

from __future__ import annotations

from collections.abc import Sequence

from .llm import ChatMessage


class ScriptedLLM:
    """Return deterministic responses and record prompts for behavioral tests."""

    def __init__(self, default_response: str = "模拟推理结论") -> None:
        self.default_response = default_response
        self.prompts: list[str] = []

    def generate(
        self, prompt: str, history: Sequence[ChatMessage] | None = None
    ) -> str:
        self.prompts.append(prompt)
        if "只输出0或1" in prompt:
            return "1"
        if "数字索引" in prompt:
            return "1"
        if "拆解" in prompt:
            return "比较两个产品的关键差异"
        return self.default_response
