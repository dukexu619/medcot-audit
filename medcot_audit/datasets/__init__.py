"""Dataset loaders for the four medical benchmarks used in the paper.

All loaders return a list of dicts with the canonical schema::

    {
        "sample_id": "medqa_0001",
        "question": "stem text with inline options A/B/C/...",
        "options":  {"A": "...", "B": "...", "C": "...", "D": "..."},
        "gold":     "A",
    }

Datasets are loaded from HuggingFace ``datasets`` when available, with
local-cache fallback.
"""
from medcot_audit.datasets.loaders import (
    SUPPORTED_DATASETS,
    load_dataset,
)

__all__ = ["SUPPORTED_DATASETS", "load_dataset"]
