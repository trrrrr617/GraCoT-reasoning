import unittest

from gracot.evidence import EvidenceSetting, select_evidence
from gracot.memory import ReasoningMemory
from gracot.pipeline import GraCoTPipeline
from gracot.testing import ScriptedLLM

ATTRIBUTES = {
    "空间": {"A": "大", "B": "小"},
    "保修": {"A": "3年", "B": "2年"},
}


class EvidenceTests(unittest.TestCase):
    def test_zero_information_supplies_no_attributes(self):
        llm = ScriptedLLM()
        selected = select_evidence(ATTRIBUTES, "家庭使用", EvidenceSetting.ZERO, llm)
        self.assertEqual(selected, {})
        self.assertEqual(llm.prompts, [])

    def test_few_information_uses_selected_dimension(self):
        llm = ScriptedLLM()
        selected = select_evidence(ATTRIBUTES, "家庭使用", EvidenceSetting.FEW, llm)
        self.assertEqual(list(selected), ["空间"])
        self.assertEqual(len(llm.prompts), 1)

    def test_few_information_rejects_invalid_selector_output(self):
        class InvalidIndexLLM(ScriptedLLM):
            def generate(self, prompt, history=None):
                return "not an index"

        with self.assertRaises(ValueError):
            select_evidence(ATTRIBUTES, "家庭使用", EvidenceSetting.FEW, InvalidIndexLLM())

    def test_most_information_retains_all_dimensions(self):
        selected = select_evidence(ATTRIBUTES, "家庭使用", EvidenceSetting.MOST)
        self.assertEqual(selected, ATTRIBUTES)

    def test_pipeline_runs_without_model_dependencies(self):
        result = GraCoTPipeline(ScriptedLLM()).compare(
            ATTRIBUTES, "家庭使用", EvidenceSetting.MOST, cross_reasoning_passes=1
        )
        self.assertEqual(result, "模拟推理结论")

    def test_memory_survives_invalid_index_response(self):
        class InvalidIndexLLM(ScriptedLLM):
            def generate(self, prompt, history=None):
                if "数字索引" in prompt:
                    return "not an index"
                return super().generate(prompt, history)

        memory = ReasoningMemory(InvalidIndexLLM(), goal="比较产品")
        memory.ingest(["产品A空间较大", "产品B空间较小"])
        self.assertEqual(memory.reason("比较空间"), "模拟推理结论\n模拟推理结论")


if __name__ == "__main__":
    unittest.main()
