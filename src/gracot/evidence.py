"""Explicit, testable definitions of the three evidence-budget settings."""

from __future__ import annotations

import re
from collections.abc import Mapping
from enum import Enum

from .llm import LLMBackend

Attributes = Mapping[str, Mapping[str, object]]


class EvidenceSetting(str, Enum):
    """Inference-time evidence settings; these are not component ablations."""

    ZERO = "zero"
    FEW = "few"
    MOST = "most"

    @property
    def description(self) -> str:
        return {
            EvidenceSetting.ZERO: "No retrieved graph attributes are included in the prompt.",
            EvidenceSetting.FEW: "Only LLM-selected, query-relevant graph attributes are included.",
            EvidenceSetting.MOST: "All available product-pair subgraph attributes are included.",
        }[self]


def parse_indices(text: str, upper_bound: int) -> list[int]:
    """Parse one-based indices, removing invalid and duplicate entries."""

    indices: list[int] = []
    for token in re.findall(r"\d+", text):
        index = int(token)
        if 1 <= index <= upper_bound and index not in indices:
            indices.append(index)
    return indices


def select_evidence(
    attributes: Attributes,
    query: str,
    setting: EvidenceSetting,
    selector: LLMBackend | None = None,
) -> dict[str, dict[str, object]]:
    """Select evidence according to an explicit inference-time policy."""

    normalized = {key: dict(value) for key, value in attributes.items()}
    if setting is EvidenceSetting.ZERO:
        return {}
    if setting is EvidenceSetting.MOST:
        return normalized
    if not normalized:
        return {}
    if selector is None:
        raise ValueError("Few-information selection requires an LLM selector.")

    keys = list(normalized)
    listing = "\n".join(f"{index}: {key}" for index, key in enumerate(keys, start=1))
    prompt = (
        "请只输出以空格间隔的数字索引：对于问题\n"
        f"{query}\n请列出解决该问题所需的图属性维度：\n{listing}"
    )
    selected = parse_indices(selector.generate(prompt), len(keys))
    if not selected:
        raise ValueError(
            "Few-information selection returned no valid dimension index; "
            "refusing to silently substitute the Most-information setting."
        )
    return {keys[index - 1]: normalized[keys[index - 1]] for index in selected}
