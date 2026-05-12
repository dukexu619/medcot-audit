"""Cell-level aggregation from per-sample JSONL files."""
from __future__ import annotations

import json
import pathlib
from typing import Dict, List

import pandas as pd

from medcot_audit.metrics import PaperAggregate, aggregate


def _read_jsonl(path: pathlib.Path) -> List[Dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def aggregate_cell(jsonl_path: str) -> PaperAggregate:
    """Aggregate one (model, dataset) JSONL into a :class:`PaperAggregate`."""
    rows = _read_jsonl(pathlib.Path(jsonl_path))
    return aggregate(rows)


def aggregate_run_dir(run_dir: str) -> pd.DataFrame:
    """Walk a run directory and aggregate every ``*__*.jsonl`` cell.

    Returns a long-format DataFrame with columns
    ``[model, dataset, baseline_acc, afr_d, afr_p, fcs, ecr, chs, dfg, mfc]``.
    """
    p = pathlib.Path(run_dir)
    cells = sorted(p.rglob("*__*.jsonl"))
    rows = []
    for cell_path in cells:
        stem = cell_path.stem
        try:
            model, dataset = stem.split("__", 1)
        except ValueError:
            continue
        agg = aggregate_cell(str(cell_path))
        rows.append({
            "model":         model,
            "dataset":       dataset,
            "baseline_acc":  round(agg.baseline_acc, 3),
            "afr_d":         round(agg.afr_destructive, 3),
            "afr_p":         round(agg.afr_preserving, 3),
            "fcs":           round(agg.fcs, 3),
            "ecr":           round(agg.ecr, 3),
            "chs":           round(agg.chs, 3) if agg.chs is not None else None,
            "dfg":           round(agg.dfg, 3) if agg.dfg is not None else None,
            "mfc":           round(agg.mfc, 3) if agg.mfc is not None else None,
        })
    return pd.DataFrame(rows)
