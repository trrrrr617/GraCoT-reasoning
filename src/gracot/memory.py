"""Evidence memory, heuristic cross-reasoning, selection, and iterative reasoning."""

from __future__ import annotations

import logging
import random
from collections.abc import Iterable

from .evidence import parse_indices
from .llm import LLMBackend

logger = logging.getLogger(__name__)


class ReasoningMemory:
    """A cleaned implementation of the historical ``Consider`` memory core."""

    def __init__(self, llm: LLMBackend, goal: str, seed: int = 42) -> None:
        self.llm = llm
        self.goal = goal
        self._random = random.Random(seed)
        self._memory: dict[str, str] = {}

    @property
    def items(self) -> dict[str, str]:
        """Return a copy so callers cannot mutate memory behind the pipeline."""

        return dict(self._memory)

    def ingest(self, messages: Iterable[str]) -> None:
        for message in messages:
            prompt = (
                "只回复整理后的信息。你的最终目标是"
                f"{self.goal}。请将下面这条产品信息压缩为简短、可供后续推理使用的事实—分析记录：\n{message}"
            )
            self._memory[message] = self.llm.generate(prompt).strip()

    def cross_reason(self, passes: int = 2) -> None:
        """Enrich records with paired evidence without self-pairing or global RNG state."""

        if len(self._memory) < 2:
            return
        for _ in range(passes):
            snapshot = dict(self._memory)
            updated = dict(snapshot)
            keys = list(snapshot)
            for key in keys:
                other = self._random.choice([candidate for candidate in keys if candidate != key])
                prompt = (
                    "只输出优化后的结果：请参考另一条相关分析，更新当前事实—分析记录。"
                    "不得引入两条证据均不支持的结论。\n"
                    f"当前记录：{snapshot[key]}\n相关记录：{snapshot[other]}"
                )
                updated[key] = self.llm.generate(prompt).strip()
            self._memory = updated

    def _ordered_keys(self, query: str) -> list[str]:
        keys = list(self._memory)
        if not keys:
            return []
        listing = "\n".join(f"{index}: {key}" for index, key in enumerate(keys, start=1))
        selection_prompt = (
            "请只输出以空格间隔的数字索引：对于问题\n"
            f"{query}\n请列出任何可能会有用处的信息索引：\n{listing}"
        )
        selected = parse_indices(self.llm.generate(selection_prompt), len(keys))
        if not selected:
            logger.warning("Memory selection returned no valid indices; using all records.")
            selected = list(range(1, len(keys) + 1))
        selected_keys = [keys[index - 1] for index in selected]

        ordering_prompt = (
            "请只输出以空格间隔的数字索引：对于问题\n"
            f"{query}\n请给出下列信息在推理时的使用顺序：\n"
            + "\n".join(
                f"{index}: {key}" for index, key in enumerate(selected_keys, start=1)
            )
        )
        ordered = parse_indices(self.llm.generate(ordering_prompt), len(selected_keys))
        if not ordered:
            logger.warning("Memory ordering returned no valid indices; preserving selection order.")
            ordered = list(range(1, len(selected_keys) + 1))
        return [selected_keys[index - 1] for index in ordered]

    def reason(self, query: str) -> str:
        """Consume selected evidence sequentially and return the accumulated conclusions."""

        conclusions: list[str] = []
        for step, key in enumerate(self._ordered_keys(query), start=1):
            previous = "\n".join(conclusions) if conclusions else "暂无"
            prompt = (
                f"只回复第{step}步结论。最终目标是：{query}\n"
                f"此前结论（无需复述）：{previous}\n"
                f"当前证据：{self._memory[key]}"
            )
            conclusions.append(self.llm.generate(prompt).strip())
        return "\n".join(conclusions)
