"""Run a small GraCoT comparison with a mock or local Qwen backend."""

from __future__ import annotations

import argparse

from ..evidence import EvidenceSetting
from ..pipeline import GraCoTPipeline
from ..testing import ScriptedLLM

ATTRIBUTES = {
    "长x宽x高(mm)": {"A": "4450x1760x1790", "B": "4010x1680x1700"},
    "车身结构": {"A": "5门7座MPV", "B": "5门5座SUV"},
    "整车保修期限": {"A": "3年或6万公里", "B": "2年或6万公里"},
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mock", action="store_true", help="Run without downloading a model")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--adapter")
    parser.add_argument("--setting", choices=[item.value for item in EvidenceSetting], default="most")
    parser.add_argument("--query", default="请比较两个产品，并给出有证据支持的家庭使用建议。")
    args = parser.parse_args()

    if args.mock:
        llm = ScriptedLLM()
    else:
        from ..qwen import QwenBackend

        llm = QwenBackend(args.base_model, adapter_path=args.adapter)
    pipeline = GraCoTPipeline(llm)
    result = pipeline.compare(
        ATTRIBUTES, args.query, setting=EvidenceSetting(args.setting)
    )
    print(result)


if __name__ == "__main__":
    main()
