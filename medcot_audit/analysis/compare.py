"""Compare a user's audit result against a stored reference panel."""
from __future__ import annotations

import pathlib
from importlib.resources import files
from typing import Optional

import pandas as pd

from medcot_audit.analysis.aggregate import aggregate_run_dir


def _reference_path(name: str = "paper_2026") -> pathlib.Path:
    """Resolve the reference CSV bundled with the package."""
    bundled = files("medcot_audit").joinpath(f"../data/reference/{name}.csv")
    if not bundled.is_file():
        # Fall back to project-root data/ during development.
        root = pathlib.Path(__file__).resolve().parents[2]
        bundled = root / "data" / "reference" / f"{name}.csv"
    return pathlib.Path(str(bundled))


def compare_to_reference(
    run_dir: str,
    reference: str = "paper_2026",
    output: Optional[str] = None,
    markdown: bool = True,
) -> pd.DataFrame:
    """Aggregate the user's run and append it to the reference panel.

    Returns the combined DataFrame. If ``output`` is given, also writes
    the combined table to disk (markdown or CSV depending on extension).
    """
    user_df = aggregate_run_dir(run_dir)
    user_df.insert(0, "source", "user")

    ref_path = _reference_path(reference)
    if ref_path.is_file():
        ref_df = pd.read_csv(ref_path)
        ref_df.insert(0, "source", "paper")
    else:
        ref_df = pd.DataFrame()

    combined = pd.concat([ref_df, user_df], ignore_index=True)

    if output:
        out_path = pathlib.Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if markdown or out_path.suffix == ".md":
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(combined.to_markdown(index=False))
        else:
            combined.to_csv(out_path, index=False)
    return combined
