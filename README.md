# medcot-audit

A reproducible perturbation-based audit toolkit for medical chain-of-thought
(CoT) faithfulness, accompanying the paper *Right Diagnoses, Decorative
Reasoning: A Perturbation Audit of Medical Chain-of-Thought*.

The toolkit lets you take any HuggingFace model or API-based LLM, run the
same audit protocol used in the paper, and place the resulting metrics
alongside the reference panel of 14 models on four medical benchmarks.

## What the audit measures

For each (model, benchmark) cell the toolkit reports:

- **FCS** — Faithfulness Composite Score over destructive/preserving chain
  edits; $0.5$ at chance, $1.0$ for an ideal faithful chain.
- **AFR<sub>D</sub> / AFR<sub>P</sub>** — answer-flip rates on destructive
  and preserving perturbations.
- **ECR** — Early-Commitment Rate: fraction of samples on which the answer
  is preserved under chain truncation.
- **CHS** — Clinical Hazard Signal: severity-weighted destructive flips
  (relative cross-model signal; see paper §5).
- **DFG** — Demographic Fairness Gap: M2-conditioned accuracy spread.
- **MFC** — convenience ranking composite.

The full operator catalogue (17 chain-level F-block operators, 13
question-level M-block operators) is described in the paper Appendix.

## Installation

```bash
git clone https://github.com/<your-org>/medcot-audit
cd medcot-audit
pip install -e .
```

For local model inference you additionally need:

```bash
pip install -e .[hf]      # transformers, accelerate, torch
pip install -e .[api]     # openai, anthropic
```

## Quickstart

Audit a HuggingFace model on MedQA:

```bash
medcot-audit run \
    --model meta-llama/Llama-3.1-8B-Instruct \
    --backend hf \
    --datasets medqa \
    --n-samples 200 \
    --output ./results/llama_3_1_8b
```

Audit an API model on all four medical benchmarks:

```bash
export OPENAI_API_KEY=...
medcot-audit run \
    --model gpt-4o-mini \
    --backend openai \
    --datasets medqa,medmcqa,pubmedqa,mmlu_medical \
    --n-samples 200 \
    --output ./results/gpt_4o_mini
```

Compare your result to the paper's reference panel:

```bash
medcot-audit compare \
    --result ./results/gpt_4o_mini \
    --reference paper_2026 \
    --output ./comparison.md
```

This produces a markdown table with your model's row inserted next to the
14 reference models, plus a delta column highlighting where it sits in the
panel.

## Reference panel

`data/reference/per_cell_metrics.csv` contains the per-(model, dataset)
metrics for the 14 models reported in the paper:

- 9 open-weight: Mistral-7B, Qwen2.5-7B, Qwen2.5-14B, Llama-3.1-8B,
  Gemma-2-9B, BioMistral-7B, Meditron-7B, Med42-8B, OpenBioLLM-8B.
- 2 reasoning-tuned: HuatuoGPT-o1-8B, DeepSeek-R1-Distill-Llama-8B.
- 3 closed-source: GPT-4o-mini, GPT-4o, Claude Haiku 4.5.

Use these as a fixed baseline; they do not change across audit runs.

## Running custom perturbation sets

Each F- and M-block operator can be enabled or disabled independently:

```bash
medcot-audit run \
    --model my-model \
    --backend hf \
    --operators F1_truncate_50,F3_substitute_a,M3_distractor_a,M4_negation_a \
    --output ./results/my_model_subset
```

Use `medcot-audit operators` to list all available operators.

## Project layout

```
medcot-audit/
├── medcot_audit/            # the installable package
│   ├── perturbations/       # F-block (chain) + M-block (question) operators
│   ├── metrics/             # FCS / AFR / ECR / CHS / DFG / MFC
│   ├── datasets/            # MedQA, MedMCQA, PubMedQA, MMLU-medical
│   ├── models/              # HF / OpenAI / Anthropic backends
│   ├── runner.py            # main audit pipeline
│   ├── cli.py               # command-line entry point
│   └── analysis/            # aggregation + comparison helpers
├── data/reference/          # pre-computed reference panel
├── examples/                # runnable examples
├── tests/                   # unit tests
└── docs/                    # extended documentation
```

## Reproducing the paper

To reproduce the full 14-model panel from scratch (requires 8x A5000-class
GPUs and ~22 hours wall time for the open panel, plus API budget for the
closed-source tier):

```bash
bash scripts/reproduce_panel.sh ./results/paper_panel
```

Otherwise, the reference CSV under `data/reference/` is the cached output
of the same script and can be used directly for comparison.

## Citation

```bibtex
@inproceedings{xu2026medcot,
  title     = {Right Diagnoses, Decorative Reasoning: A Perturbation Audit
               of Medical Chain-of-Thought},
  author    = {<anonymous during review>},
  booktitle = {Proceedings of EMNLP},
  year      = {2026}
}
```

## License

Apache 2.0. See `LICENSE`.
