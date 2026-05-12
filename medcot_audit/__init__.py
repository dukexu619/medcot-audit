"""medcot-audit: a perturbation audit toolkit for medical chain-of-thought.

Top-level public API:

    from medcot_audit import run_audit, aggregate_cell, compare_to_reference

The main entry point is the ``medcot-audit`` command-line tool, but the
same functionality is exposed programmatically through ``run_audit``.
"""
from medcot_audit.runner import run_audit
from medcot_audit.analysis.aggregate import aggregate_cell
from medcot_audit.analysis.compare import compare_to_reference

__version__ = "0.1.0"
__all__ = ["run_audit", "aggregate_cell", "compare_to_reference"]
