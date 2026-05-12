"""Audit an OpenAI model on all four medical benchmarks.

Set OPENAI_API_KEY first. Then run::

    python examples/02_run_api_model.py
"""
import os

from medcot_audit import run_audit

if not os.environ.get("OPENAI_API_KEY"):
    raise SystemExit("Please set OPENAI_API_KEY in the environment.")

paths = run_audit(
    model="gpt-4o-mini",
    backend="openai",
    datasets=["medqa", "medmcqa", "pubmedqa", "mmlu_medical"],
    n_samples=200,
    output_dir="./results/gpt_4o_mini",
)
print(f"Wrote {len(paths)} cell files under ./results/gpt_4o_mini")
