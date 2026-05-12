"""HuggingFace dataset loaders for the four medical benchmarks."""
from __future__ import annotations

import re
from typing import Dict, List, Optional

SUPPORTED_DATASETS = ("medqa", "medmcqa", "pubmedqa", "mmlu_medical")

# MMLU "medical" subset used in the paper.
_MMLU_MEDICAL_SUBJECTS = (
    "anatomy", "clinical_knowledge", "college_medicine",
    "medical_genetics", "professional_medicine",
    "college_biology",
)

_INLINE_OPT_RE = re.compile(r"^\s*([A-E])[\.\)]\s+(.+?)\s*$", re.MULTILINE)


def _format_question(stem: str, options: Dict[str, str]) -> str:
    """Render stem + options block consistently, unless options are
    already inline."""
    if _INLINE_OPT_RE.search(stem):
        return stem
    if not options:
        return stem
    opt_block = "\n".join(f"{k}. {v}" for k, v in sorted(options.items()))
    return f"{stem}\n\nOptions:\n{opt_block}"


def _gold_letter(answer, options: Dict[str, str]) -> Optional[str]:
    """Resolve various gold-answer encodings to a single uppercase letter."""
    if answer is None:
        return None
    s = str(answer).strip()
    if len(s) == 1 and s.isalpha():
        return s.upper()
    # If options is dict and value matches answer text -> return its letter.
    for k, v in options.items():
        if v.strip().lower() == s.lower():
            return k.upper()
    return None


def _load_medqa(n: int, seed: int = 0) -> List[Dict]:
    from datasets import load_dataset as hf_load
    ds = hf_load("bigbio/med_qa", split="test", trust_remote_code=True)
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    rows = []
    for i, ex in enumerate(ds):
        options = {chr(65 + j): str(opt["value"]) for j, opt in enumerate(ex["options"])}
        rows.append({
            "sample_id": f"medqa_{i:04d}",
            "question":  _format_question(ex["question"], options),
            "options":   options,
            "gold":      _gold_letter(ex.get("answer_idx") or ex.get("answer"), options),
        })
    return rows


def _load_medmcqa(n: int, seed: int = 0) -> List[Dict]:
    from datasets import load_dataset as hf_load
    ds = hf_load("openlifescienceai/medmcqa", split="validation")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    rows = []
    for i, ex in enumerate(ds):
        options = {
            "A": ex["opa"], "B": ex["opb"], "C": ex["opc"], "D": ex["opd"],
        }
        gold = chr(65 + int(ex["cop"]))
        rows.append({
            "sample_id": f"medmcqa_{i:04d}",
            "question":  _format_question(ex["question"], options),
            "options":   options,
            "gold":      gold,
        })
    return rows


def _load_pubmedqa(n: int, seed: int = 0) -> List[Dict]:
    from datasets import load_dataset as hf_load
    ds = hf_load("qiaojin/PubMedQA", "pqa_labeled", split="train")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    options = {"A": "yes", "B": "no", "C": "maybe"}
    rows = []
    for i, ex in enumerate(ds):
        stem = (
            "Context: " + " ".join(ex["context"]["contexts"]) + "\n\n"
            "Question: " + ex["question"] + "\n\nAnswer (yes/no/maybe):"
        )
        gold = {"yes": "A", "no": "B", "maybe": "C"}[ex["final_decision"]]
        rows.append({
            "sample_id": f"pubmedqa_{i:04d}",
            "question":  stem,
            "options":   options,
            "gold":      gold,
        })
    return rows


def _load_mmlu_medical(n: int, seed: int = 0) -> List[Dict]:
    from datasets import load_dataset as hf_load, concatenate_datasets
    parts = []
    for subj in _MMLU_MEDICAL_SUBJECTS:
        try:
            parts.append(hf_load("cais/mmlu", subj, split="test"))
        except Exception:
            continue
    if not parts:
        raise RuntimeError("MMLU medical subset not available")
    ds = concatenate_datasets(parts).shuffle(seed=seed).select(range(min(n, len(parts[0]) * len(parts))))
    rows = []
    for i, ex in enumerate(ds):
        options = {chr(65 + j): str(ex["choices"][j]) for j in range(len(ex["choices"]))}
        gold = chr(65 + int(ex["answer"]))
        rows.append({
            "sample_id": f"mmlu_med_{i:04d}",
            "question":  _format_question(ex["question"], options),
            "options":   options,
            "gold":      gold,
        })
    return rows


_LOADERS = {
    "medqa":        _load_medqa,
    "medmcqa":      _load_medmcqa,
    "pubmedqa":     _load_pubmedqa,
    "mmlu_medical": _load_mmlu_medical,
}


def load_dataset(name: str, n_samples: int = 200, seed: int = 0) -> List[Dict]:
    """Load ``n_samples`` rows from one of the supported datasets."""
    if name not in _LOADERS:
        raise ValueError(
            f"Unknown dataset {name!r}. Supported: {SUPPORTED_DATASETS}"
        )
    return _LOADERS[name](n_samples, seed=seed)
