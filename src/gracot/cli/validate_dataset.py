"""Validate a released dataset and print unit-aware descriptive statistics."""

from __future__ import annotations

import argparse
import json

from ..dataset import load_dataset, summarize_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", help="Path to data.json")
    args = parser.parse_args()
    summary = summarize_dataset(load_dataset(args.path))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
