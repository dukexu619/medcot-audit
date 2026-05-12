"""Audit a local HuggingFace model on MedQA.

Run from the repository root::

    python examples/01_run_local_model.py
"""
from medcot_audit import run_audit

paths = run_audit(
    model="meta-llama/Llama-3.1-8B-Instruct",
    backend="hf",
    datasets=["medqa"],
    n_samples=50,                       # small for a quick demo
    output_dir="./results/llama_3_1_8b",
    system_prompt="neutral",
)
print("Output JSONL files:")
for ds, p in paths.items():
    print(f"  {ds}: {p}")
