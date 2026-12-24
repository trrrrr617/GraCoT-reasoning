"""High-level GraCoT product-comparison and requirement-analysis workflows."""

from __future__ import annotations

from dataclasses import dataclass

from .evidence import Attributes, EvidenceSetting, select_evidence
from .llm import LLMBackend
from .memory import ReasoningMemory


@dataclass(frozen=True)
class RequirementAnalysis:
    is_legal: bool
    analysis: str
    failed_intent: str | None = None


class GraCoTPipeline:
    """Coordinate evidence policies and iterative reasoning without global model state."""

    def __init__(self, llm: LLMBackend, seed: int = 42) -> None:
        self.llm = llm
        self.seed = seed

    @staticmethod
    def _messages(attributes: Attributes) -> list[str]:
        messages = []
        for dimension, values in attributes.items():
            if "A" not in values or "B" not in values:
                raise ValueError(f"Dimension '{dimension}' must define both 'A' and 'B'.")
            messages.append(
                f"在{dimension}方面，产品A为{values['A']}，产品B为{values['B']}"
            )
        return messages

    def _memory(self, attributes: Attributes) -> ReasoningMemory:
        memory = ReasoningMemory(
            self.llm, goal="比较两个产品并仅依据所给证据形成结论", seed=self.seed
        )
        memory.ingest(self._messages(attributes))
        return memory

    def compare(
        self,
        attributes: Attributes,
        query: str,
        setting: EvidenceSetting = EvidenceSetting.MOST,
        cross_reasoning_passes: int = 2,
    ) -> str:
        evidence = select_evidence(attributes, query, setting, selector=self.llm)
        if setting is EvidenceSetting.ZERO:
            return self.llm.generate(
                "请在没有检索图属性证据的条件下回答以下问题，并明确说明证据限制：\n" + query
            ).strip()
        memory = self._memory(evidence)
        memory.cross_reason(passes=cross_reasoning_passes)
        return memory.reason(query)

    def analyze_requirement(
        self,
        attributes: Attributes,
        user_input: str,
        setting: EvidenceSetting = EvidenceSetting.MOST,
    ) -> RequirementAnalysis:
        evidence = select_evidence(attributes, user_input, setting, selector=self.llm)
        intents = [
            line.strip(" -\t")
            for line in self.llm.generate(
                "请以换行分隔输出每个语句：将用户输入拆解为多个简单子意愿：\n"
                + user_input
            ).splitlines()
            if line.strip(" -\t")
        ]
        if not intents:
            intents = [user_input]

        memory = self._memory(evidence) if evidence else None
        analyses: list[str] = []
        for intent in intents:
            if memory is None:
                analysis = self.llm.generate(
                    "在没有检索图属性证据的条件下，分析以下需求及其证据限制：\n" + intent
                ).strip()
            else:
                analysis = memory.reason("分析以下需求是否合理，并指出所依据的维度：\n" + intent)
            analyses.append(analysis)
            judgment = self.llm.generate(
                "请只输出0或1。根据以下证据分析，需求合理且有信息支持输出1，否则输出0：\n"
                + analysis
            ).strip()
            if judgment.startswith("0"):
                return RequirementAnalysis(False, analysis, failed_intent=intent)
        return RequirementAnalysis(True, "\n".join(analyses))
