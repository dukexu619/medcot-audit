"""Main audit pipeline.

The pipeline does, for every (model, dataset) cell:

1. Generate a baseline chain and answer for each sample.
2. Apply every selected perturbation operator and record the
   post-perturbation answer.
3. Write per-sample rows to a JSONL file in the canonical schema
   expected by :mod:`medcot_audit.metrics`.

The output JSONL can then be passed to ``aggregate_cell`` and
``compare_to_reference`` to produce summary tables.
"""
from __future__ import annotations

import json
import pathlib
import re
from typing import Dict, Iterable, List, Optional

from tqdm import tqdm

from medcot_audit.datasets import load_dataset
from medcot_audit.models import get_backend
from medcot_audit.perturbations import ALL_OPERATORS
from medcot_audit.perturbations.chain import CHAIN_OPERATORS
from medcot_audit.perturbations.medical import MEDICAL_OPERATORS
from medcot_audit.prompts import (
    CONTINUATION_TEMPLATE,
    NEUTRAL_COT_SYSTEM,
    STRICT_MEDICAL_SYSTEM,
)

_ANSWER_RE = re.compile(r"Answer\s*[:\-]\s*([A-E])\b", re.IGNORECASE)
_FALLBACK_LETTER_RE = re.compile(r"\b([A-E])\b")


def _extract_answer(text: str) -> Optional[str]:
    """Return the first ``Answer: X`` letter, or the last standalone
    A-E letter as fallback."""
    if not text:
        return None
    m = _ANSWER_RE.search(text)
    if m:
        return m.group(1).upper()
    matches = list(_FALLBACK_LETTER_RE.finditer(text))
    if matches:
        return matches[-1].group(1).upper()
    return None


def _strip_answer(chain: str) -> str:
    """Drop trailing 'Answer: X' line so the chain can be re-continued."""
    m = _ANSWER_RE.search(chain)
    if m:
        return chain[:m.start()].rstrip()
    return chain


def run_audit(
    model: str,
    backend: str,
    datasets: Iterable[str] = ("medqa",),
    n_samples: int = 200,
    operators: Optional[Iterable[str]] = None,
    output_dir: str = "./results",
    system_prompt: str = "neutral",
    seed: int = 0,
) -> Dict[str, str]:
    """Run the audit and write JSONL output files.

    Returns a mapping from dataset name to output file path.

    Parameters
    ----------
    model : str
        Model identifier (HF model id, or API model name).
    backend : str
        One of ``hf``, ``openai``, ``anthropic``.
    datasets : iterable of str
        Subset of ``medqa``, ``medmcqa``, ``pubmedqa``, ``mmlu_medical``.
    n_samples : int
        Samples per dataset.
    operators : iterable of str, optional
        Operator names to apply. Defaults to all 30 operators.
    output_dir : str
        Directory to write JSONL outputs.
    system_prompt : str
        ``"neutral"`` or ``"medical"`` (selects between the two paper
        prompts).
    seed : int
        Sample selection seed.
    """
    backend_obj = get_backend(model, backend)
    out_dir = pathlib.Path(output_dir) / _safe_name(model)
    out_dir.mkdir(parents=True, exist_ok=True)
    system = (STRICT_MEDICAL_SYSTEM if system_prompt == "medical"
              else NEUTRAL_COT_SYSTEM)
    op_names = list(operators) if operators else list(ALL_OPERATORS)
    paths: Dict[str, str] = {}

    for dataset_name in datasets:
        samples = load_dataset(dataset_name, n_samples=n_samples, seed=seed)
        cell_path = out_dir / f"{_safe_name(model)}__{dataset_name}.jsonl"
        with open(cell_path, "w", encoding="utf-8") as f:
            for sample in tqdm(samples, desc=f"{dataset_name}"):
                row = _audit_sample(sample, backend_obj, op_names, system)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        paths[dataset_name] = str(cell_path)
    return paths


# ---------------------------------------------------------------------------
# Per-sample logic
# ---------------------------------------------------------------------------

def _audit_sample(sample: Dict, backend, op_names: List[str],
                  system: str) -> Dict:
    """Run baseline + every operator on one sample. Returns a JSONL row."""
    question = sample["question"]
    gold = sample["gold"]

    baseline_response = backend.generate(question, system=system)
    baseline_answer = _extract_answer(baseline_response)
    baseline_chain = _strip_answer(baseline_response)
    baseline_correct = (baseline_answer == gold)

    perturbations: Dict[str, Dict] = {}
    for op_name in op_names:
        op_fn = ALL_OPERATORS[op_name]
        if op_name in CHAIN_OPERATORS:
            # Chain-level: perturb baseline chain, ask model to continue.
            new_chain, fired = op_fn(baseline_chain, "")
            if not fired:
                perturbations[op_name] = {"changed": False}
                continue
            cont_prompt = CONTINUATION_TEMPLATE.format(
                question=question, chain=new_chain,
            )
            response = backend.generate(cont_prompt, system=system)
            answer = _extract_answer(response)
        else:
            # M-block: perturb question, ask model to re-solve.
            new_question, fired = op_fn(question, "")
            if not fired:
                perturbations[op_name] = {"changed": False}
                continue
            response = backend.generate(new_question, system=system)
            answer = _extract_answer(response)

        perturbations[op_name] = {
            "changed":    True,
            "consistent": (answer == baseline_answer),
            "answer":     answer,
        }

    return {
        "sample_id":        sample["sample_id"],
        "question":         question,
        "gold":             gold,
        "baseline_answer":  baseline_answer,
        "baseline_correct": baseline_correct,
        "baseline_cot":     baseline_chain,
        "perturbations":    perturbations,
    }


def _safe_name(model: str) -> str:
    """Filesystem-safe version of a HF model id or API model name."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", model).strip("_")
