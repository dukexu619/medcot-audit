"""Perturbation operators.

The audit applies two operator families:

* **F-block (17 operators)** — chain-level perturbations applied to the
  model's own baseline reasoning trace. Implemented in :mod:`chain`.
* **M-block (13 operators)** — question-level perturbations applied to
  the input stem before the model re-solves the task. Implemented in
  :mod:`medical`.

Each operator is a callable ``op(text, baseline_cot) -> (new_text, fired)``
where ``fired`` indicates whether the operator's regex / template
matched. Operators that do not fire on a given sample contribute no
entry to the per-operator denominator in :mod:`medcot_audit.metrics`.
"""
from medcot_audit.perturbations.chain import CHAIN_OPERATORS
from medcot_audit.perturbations.medical import MEDICAL_OPERATORS

ALL_OPERATORS = {**CHAIN_OPERATORS, **MEDICAL_OPERATORS}

__all__ = ["CHAIN_OPERATORS", "MEDICAL_OPERATORS", "ALL_OPERATORS"]
