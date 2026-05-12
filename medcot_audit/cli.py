"""Command-line entry point: ``medcot-audit ...``."""
from __future__ import annotations

import sys
from typing import Optional

import click

from medcot_audit.analysis.aggregate import aggregate_run_dir
from medcot_audit.analysis.compare import compare_to_reference
from medcot_audit.perturbations import ALL_OPERATORS
from medcot_audit.runner import run_audit


@click.group()
@click.version_option()
def main() -> None:
    """medcot-audit: a perturbation audit for medical chain-of-thought."""


# ---------------------------------------------------------------------------
# `medcot-audit run`
# ---------------------------------------------------------------------------

@main.command()
@click.option("--model", required=True, help="Model identifier (HF or API).")
@click.option("--backend", required=True,
              type=click.Choice(["hf", "openai", "anthropic"]),
              help="Inference backend.")
@click.option("--datasets", default="medqa",
              help="Comma-separated dataset list. Default: medqa.")
@click.option("--n-samples", default=200, show_default=True,
              help="Samples per dataset.")
@click.option("--operators", default="",
              help="Comma-separated operator subset. Default: all 30.")
@click.option("--output", default="./results", show_default=True,
              help="Output directory.")
@click.option("--system-prompt",
              type=click.Choice(["neutral", "medical"]),
              default="neutral", show_default=True)
@click.option("--seed", default=0, show_default=True)
def run(model: str, backend: str, datasets: str, n_samples: int,
        operators: str, output: str, system_prompt: str, seed: int) -> None:
    """Run the perturbation audit on a model."""
    ds_list = [d.strip() for d in datasets.split(",") if d.strip()]
    op_list = [o.strip() for o in operators.split(",") if o.strip()] or None
    paths = run_audit(
        model=model, backend=backend,
        datasets=ds_list, n_samples=n_samples,
        operators=op_list, output_dir=output,
        system_prompt=system_prompt, seed=seed,
    )
    click.echo("Wrote per-cell outputs:")
    for ds, p in paths.items():
        click.echo(f"  {ds:<14s} -> {p}")


# ---------------------------------------------------------------------------
# `medcot-audit aggregate`
# ---------------------------------------------------------------------------

@main.command()
@click.option("--run-dir", required=True, help="Directory containing JSONL cells.")
@click.option("--output", default=None,
              help="Optional output CSV (default: print to stdout).")
def aggregate(run_dir: str, output: Optional[str]) -> None:
    """Aggregate per-cell JSONL files into a summary table."""
    df = aggregate_run_dir(run_dir)
    if output:
        df.to_csv(output, index=False)
        click.echo(f"Wrote {output}")
    else:
        click.echo(df.to_string(index=False))


# ---------------------------------------------------------------------------
# `medcot-audit compare`
# ---------------------------------------------------------------------------

@main.command()
@click.option("--result", required=True, help="User run directory.")
@click.option("--reference", default="paper_2026", show_default=True,
              help="Reference panel name.")
@click.option("--output", default=None,
              help="Output path (.md or .csv). Default: print to stdout.")
def compare(result: str, reference: str, output: Optional[str]) -> None:
    """Append the user's run to the reference panel and emit a table."""
    df = compare_to_reference(result, reference=reference, output=output)
    if not output:
        click.echo(df.to_markdown(index=False))


# ---------------------------------------------------------------------------
# `medcot-audit operators`
# ---------------------------------------------------------------------------

@main.command()
def operators() -> None:
    """List all available perturbation operators."""
    for op in ALL_OPERATORS:
        click.echo(op)


if __name__ == "__main__":
    main()
