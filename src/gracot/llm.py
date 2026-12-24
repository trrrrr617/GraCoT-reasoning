"""Model-independent interfaces used by the reasoning pipeline."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

ChatMessage = dict[str, str]


@dataclass(frozen=True)
class GenerationConfig:
    """Decoding settings reported in the manuscript's reference configuration."""

    max_new_tokens: int = 1024
    temperature: float = 0.7
    top_p: float = 0.9
    seed: int = 42
    do_sample: bool = True


class LLMBackend(Protocol):
    """Minimal interface that keeps orchestration independent of model libraries."""

    def generate(
        self, prompt: str, history: Sequence[ChatMessage] | None = None
    ) -> str:
        """Generate a response to one prompt without mutating the supplied history."""
