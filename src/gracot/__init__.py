"""GraCoT: graph-aware reasoning support for product comparisons."""

from .evidence import EvidenceSetting, select_evidence
from .memory import ReasoningMemory
from .pipeline import GraCoTPipeline, RequirementAnalysis

__all__ = [
    "EvidenceSetting",
    "GraCoTPipeline",
    "ReasoningMemory",
    "RequirementAnalysis",
    "select_evidence",
]

__version__ = "0.1.0"
