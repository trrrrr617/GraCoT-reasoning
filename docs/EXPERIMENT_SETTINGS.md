# Experimental settings contract

## Evidence-budget settings

The public implementation makes the three inference-time evidence settings explicit in `gracot.evidence.EvidenceSetting`.

### Zero information

No retrieved product-attribute evidence is passed to the reasoning prompt. The model receives the task query and an instruction to acknowledge the evidence limitation. This is **not** the same concept as zero-shot learning.

### Few information

The selector receives only dimension names and the user query. It returns one-based indices of the dimensions required for the task. Only the corresponding attributes are passed to subsequent reasoning. A malformed selector response raises an explicit error; the implementation never silently substitutes the Most-information setting.

### Most information

All attributes available in the current product-pair subgraph are normalized and supplied without query-based dimension filtering. “Most” therefore means all available local subgraph evidence, not the entire knowledge graph.

## What these settings do not test

They are evidence-budget manipulations, not LoRA, CoT, or KG-retrieval ablations. They cannot identify the independent causal contribution of a model or framework component.

## Baseline comparisons

A controlled baseline comparison must state:

1. the base checkpoint;
2. whether a LoRA adapter is used;
3. the evidence setting and actual prompt evidence;
4. whether iterative selection, cross-reasoning, and chained reasoning are enabled;
5. decoding parameters and random seed.

The historical `0.4` archive does not contain enough information to identify the original Table 3 baseline evidence setting. This repository therefore defines no retrospective baseline label and makes no matched-performance claim. Any future baseline table must use the same evidence setting for the baseline and GraCoT row being compared.
