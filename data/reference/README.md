# Reference panel

`paper_2026.csv` contains per-(model, dataset) metrics for the 14
models reported in *Right Diagnoses, Decorative Reasoning* (EMNLP
2026). The numbers shown here are the four-dataset mean for each
cell and serve as a fixed comparison baseline.

The CSV has one row per (model, dataset) pair. Empty cells indicate
that the metric is not defined or not reported for that cell (e.g.,
ECR and MFC are suppressed for models with $\ecr < 0.30$, and DFG
is reported only on MedQA where M2 fires on $\geq 87\%$ of samples).

The columns mirror :class:`medcot_audit.metrics.PaperAggregate`:

| column         | meaning                                              |
| -------------- | ---------------------------------------------------- |
| `baseline_acc` | baseline accuracy                                    |
| `afr_d`        | destructive answer-flip rate                         |
| `afr_p`        | preserving answer-flip rate                          |
| `fcs`          | Faithfulness Composite Score                         |
| `ecr`          | Early-Commitment Rate                                |
| `chs`          | Clinical Hazard Signal (relative cross-model)        |
| `dfg`          | Demographic Fairness Gap                             |
| `mfc`          | composite ranking                                    |

For the full $44 \times 30 + 12 \times 13 = 1{,}476$-row per-cell
metrics, see ``per_cell_metrics.csv`` in the paper supplementary
release.
