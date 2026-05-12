"""Compare your audit output against the paper's 14-model reference panel.

Run after ``01_run_local_model.py`` or ``02_run_api_model.py``::

    python examples/03_compare_to_paper.py
"""
from medcot_audit import compare_to_reference

df = compare_to_reference(
    run_dir="./results/llama_3_1_8b",
    reference="paper_2026",
    output="./comparison.md",
)
print(f"Combined table has {len(df)} rows.")
print("Saved to ./comparison.md")
