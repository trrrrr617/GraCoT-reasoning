# Refactoring and provenance notes

## Source

The starting point was the user-supplied historical `0.4.rar` archive. The original archive is preserved outside this repository and is not modified by the cleanup.

## Main corrections

- Replaced import-time model loading and global mutable state with explicit classes and lazy backend initialization.
- Removed a hard-coded hosted-API credential and unused hosted-client imports. The exposed credential must be revoked at the provider.
- Removed the bundled virtual environment, IDE files, bytecode caches, package build artifacts, emoji logging, and machine-specific absolute paths.
- Added input validation, deterministic local random-number generation, robust index parsing, history copying, and dependency-free tests.
- Prevented heuristic cross-reasoning from pairing a record with itself.
- Preserved prior conclusions with separators and corrected iterative step numbering.
- Added explicit evidence-setting, dataset-validation, and metric interfaces.

## Configuration differences that must not be hidden

The historical inference files used `temperature=0.8` and `top_p=0.95`; the manuscript states `0.7` and `0.9`. The cleaned reference configuration follows the manuscript values. This is a configuration normalization, not evidence about which values every historical experiment used.

The historical training file used a mixture of FP16 model loading and optional BF16 training. The cleaned trainer selects BF16 when supported and otherwise FP16, while retaining 4-bit loading, LoRA rank 16, alpha 64, dropout 0.05, and the `q_proj`/`v_proj` targets.

## Missing historical artifacts

The historical experiments were not executed through a fully standardized workflow. Some retained configuration values reflect the working environment rather than the exact settings used for the reported runs, and some in-situ hard-coded modifications were not preserved. This was an oversight in experimental workflow management and archival preservation. Consequently, the source archive is an incomplete record of the original experimental setup; this limitation should not be misrepresented as evidence that the experiments were not conducted.

The supplied archive did not include:

- table-generation or per-case evaluation drivers;
- model predictions and dimension-level hit counts;
- the original Table 3 baseline evidence setting;
- trained LoRA adapter weights;
- complete annotation or human-audit records.

These artifacts cannot be reconstructed by refactoring. No values, labels, logs, or evaluation outcomes have been invented to fill them. Publishing this repository improves readability and executability of the available implementation, but full numerical reproduction additionally requires the missing experimental artifacts.
