"""Metric implementations.

* :mod:`core` — FCS, AFR, ECR, and operator classification.
* :mod:`medical` — CHS, DFG, MFC, plus the high-acuity keyword set.
* :mod:`bootstrap` — percentile bootstrap confidence intervals.
"""
from medcot_audit.metrics.core import (
    PaperAggregate,
    aggregate,
    afr_for_op,
    ecr,
)
from medcot_audit.metrics.medical import (
    HIGH_ACUITY_KEYWORDS,
    chs,
    dfg,
    mfc,
)
from medcot_audit.metrics.bootstrap import bootstrap_ci

__all__ = [
    "PaperAggregate", "aggregate", "afr_for_op", "ecr",
    "HIGH_ACUITY_KEYWORDS", "chs", "dfg", "mfc",
    "bootstrap_ci",
]
