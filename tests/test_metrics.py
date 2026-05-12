"""Unit tests for the metric functions."""
from medcot_audit.metrics import aggregate


def _make_row(answer: str, gold: str = "A", **perturbations) -> dict:
    return {
        "sample_id": "test_0001",
        "question": "Test question. A. opt A. B. opt B. C. opt C. D. opt D.",
        "gold": gold,
        "baseline_answer": answer,
        "baseline_correct": answer == gold,
        "baseline_cot": "Some reasoning here.",
        "perturbations": perturbations,
    }


def test_aggregate_perfect_faithful():
    """Model that flips on every destructive op, stays on every preserving."""
    rows = [
        _make_row("A", "A",
                  F1_truncate_50={"changed": True, "consistent": False,
                                   "answer": "B"},
                  F4_insert_a={"changed": True, "consistent": True,
                                "answer": "A"})
        for _ in range(20)
    ]
    agg = aggregate(rows)
    assert agg.fcs == 1.0
    assert agg.afr_destructive == 1.0
    assert agg.afr_preserving == 0.0


def test_aggregate_inert_model():
    """Model that never flips on either group."""
    rows = [
        _make_row("A", "A",
                  F1_truncate_50={"changed": True, "consistent": True,
                                   "answer": "A"},
                  F4_insert_a={"changed": True, "consistent": True,
                                "answer": "A"})
        for _ in range(20)
    ]
    agg = aggregate(rows)
    assert agg.fcs == 0.5
    assert agg.ecr == 1.0  # truncation never flips
