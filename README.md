# GraCoT

A cleaned, model-independent reference implementation of **Graph-Aware Chain-of-Thought (GraCoT)** for evidence-grounded product comparison and requirement analysis.

## What is included

- A class-based reasoning memory with fact ingestion, heuristic cross-reasoning, evidence selection, ordering, and iterative reasoning.
- Explicit `Zero` / `Few` / `Most` **inference-time evidence policies**.
- A lazy local Qwen2.5 backend with optional LoRA adapters.
- A configurable LoRA training entry point.
- Dataset validation and transparent KIHR/Precision helpers.
- Deterministic unit tests and a mock demo that require neither a GPU nor a model download.

## Important provenance boundary

This repository is a cleaned reference implementation based on the historical `0.4` source archive. The historical experiments were not managed through a fully standardized workflow: some retained configuration values reflect the working environment rather than the exact reported runs, and some in-situ hard-coded modifications were not preserved. That archive did **not** contain the original table-generation driver, per-case predictions, KIHR hit counts, baseline configuration, trained adapter weights, or complete human-evaluation records. These are limitations of historical experimental archiving, not gaps that can be resolved by guessing or fabricating records. Consequently:

- this cleanup does not claim to regenerate the manuscript's numerical tables by itself;
- no experimental result is hard-coded or presented as newly reproduced;
- no baseline information setting is guessed retrospectively;
- the decoding defaults below follow the manuscript configuration, rather than silently asserting that every historical run used them.

See [`docs/PROVENANCE.md`](docs/PROVENANCE.md) for the refactoring record and [`docs/EXPERIMENT_SETTINGS.md`](docs/EXPERIMENT_SETTINGS.md) for the exact evidence-policy contract.

## Installation

The orchestration and tests use only the Python standard library:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Run the deterministic smoke demo:

```bash
gracot-demo --mock --setting most
```

For local Qwen inference:

```bash
python -m pip install -e '.[model]'
gracot-demo \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --adapter /path/to/lora/adapter \
  --setting few
```

The model is loaded only when `QwenBackend` is instantiated; importing the package does not load a model or read credentials.

## Evidence settings are not component ablations

| Setting | Prompt evidence | Meaning |
|---|---|---|
| `zero` | No retrieved graph attributes | Tests behavior without explicit retrieved evidence |
| `few` | Query-relevant attributes selected by the selector | Tests a bounded evidence budget |
| `most` | All available product-pair subgraph attributes | Tests the full local evidence context |

These settings do **not** enable or disable LoRA, CoT, or KG retrieval. A component ablation requires separate configurations such as `Base`, `Base + LoRA`, `Base + CoT`, and `Full GraCoT`.

## Dataset

Public dataset archive (verified with an unauthenticated HTTP request; the endpoint returns `application/zip`):

<https://anonymous.4open.science/api/repo/GraCOT_data-325C/file/data.zip>

The archive contains `Main.dump`, `BasedOnAIC.dump`, and `data.json`. The direct endpoint is provided so that access does not depend on the repository landing page's browser JavaScript or login state.

After extracting `data.json`, validate its schema and count the two distinct units of analysis:

```bash
gracot-validate-data /path/to/data.json
```

Core product-pair samples and query-level requirement cases are reported separately; query-level cases must not be relabeled as independent KIHR samples.

## Metrics

`gracot.metrics` distinguishes:

- **Dimension KIHR**: `n_d / N_d` for one dimension;
- **Macro complex KIHR**: the unweighted mean of dimension-level KIHR values;
- **Micro KIHR**: pooled hits divided by pooled evaluated cases;
- **Overall KIHR**: the mean of simple and complex KIHR, which must not be labeled as complex KIHR;
- **Precision**: `TP / (TP + FP)`, with no claim that it substitutes for recall or F1.

## LoRA training

```bash
python -m pip install -e '.[training]'
gracot-train \
  --data /path/to/train_memory_core_data.json \
  --output /path/to/lora/memory_core \
  --base-model Qwen/Qwen2.5-7B-Instruct \
  --epochs 10 \
  --learning-rate 2e-4 \
  --batch-size 4 \
  --gradient-accumulation 2 \
  --seed 42
```

Default reference decoding configuration: `temperature=0.7`, `top_p=0.9`, `seed=42`, and `max_new_tokens=1024`.

## Project layout

```text
src/gracot/
├── evidence.py       # Zero/Few/Most evidence policies
├── memory.py         # ReasoningMemory and iterative reasoning
├── pipeline.py       # Product comparison and requirement analysis
├── qwen.py           # Lazy Qwen/LoRA backend
├── metrics.py        # Macro/micro KIHR and Precision
├── dataset.py        # Dataset schema and unit-aware statistics
└── cli/              # Demo, validation, and training commands
tests/                # Dependency-free behavioral and metric tests
docs/                 # Settings contract and provenance notes
```

## Security and large artifacts

Never commit API keys, local virtual environments, IDE state, absolute server paths, trained weights, or Neo4j dumps to the source repository. Use environment variables or command-line arguments for local paths and credentials. The dataset is distributed through the separate anonymous data repository above.
