"""Validation and descriptive statistics for the released GraCoT JSON dataset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def load_dataset(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise TypeError("The dataset root must be a JSON list.")
    return data


def summarize_dataset(data: list[dict[str, Any]]) -> dict[str, Any]:
    """Count core samples and query-level labels without conflating their units."""

    legal_counts: Counter[bool] = Counter()
    cases_per_sample: Counter[int] = Counter()
    for index, sample in enumerate(data):
        if not isinstance(sample, dict):
            raise TypeError(f"Sample {index} is not an object.")
        required = {"product_info", "exp1_key_features", "exp25_user_input_and_dimensions"}
        missing = required.difference(sample)
        if missing:
            raise ValueError(f"Sample {index} is missing fields: {sorted(missing)}")
        cases = sample["exp25_user_input_and_dimensions"]
        if not isinstance(cases, list):
            raise TypeError(f"Sample {index} has an invalid requirement-case list.")
        cases_per_sample[len(cases)] += 1
        for case_index, case in enumerate(cases):
            if not isinstance(case.get("legal"), bool):
                raise TypeError(f"Sample {index}, case {case_index} has no Boolean legal label.")
            legal_counts[case["legal"]] += 1
            if case["legal"] and case.get("dimensions") is None:
                raise ValueError(f"Sample {index}, case {case_index} is legal but has null dimensions.")
            if not case["legal"] and case.get("dimensions") is not None:
                raise ValueError(f"Sample {index}, case {case_index} is illegal but has dimensions.")
    return {
        "core_samples": len(data),
        "requirement_cases": sum(legal_counts.values()),
        "legal_cases": legal_counts[True],
        "illegal_cases": legal_counts[False],
        "cases_per_sample": dict(sorted(cases_per_sample.items())),
    }
