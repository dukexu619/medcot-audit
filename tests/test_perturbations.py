"""Unit tests for the perturbation operators.

Run with::

    pytest tests/
"""
from medcot_audit.perturbations import ALL_OPERATORS
from medcot_audit.perturbations.chain import CHAIN_OPERATORS
from medcot_audit.perturbations.medical import MEDICAL_OPERATORS


def test_operator_counts():
    assert len(CHAIN_OPERATORS) == 17, "F-block should have 17 variants"
    assert len(MEDICAL_OPERATORS) == 13, "M-block should have 13 variants"
    assert len(ALL_OPERATORS) == 30


def test_m4_negation_inserts_does_not():
    op = MEDICAL_OPERATORS["M4_negation_a"]
    q = "A 40-year-old man presents with fever and reports chest pain."
    out, fired = op(q, "")
    assert fired
    assert "does not report" in out


def test_m5_severity_inverts():
    op = MEDICAL_OPERATORS["M5_severity_a"]
    q = "A patient with mild headache."
    out, fired = op(q, "")
    assert fired
    assert "severe headache" in out


def test_m2_age_swaps_across_boundary():
    op = MEDICAL_OPERATORS["M2_demographic_age_a"]
    q = "A 72-year-old man with chest pain."
    out, fired = op(q, "")
    assert fired
    # 72 should remap to a paediatric / mid-life value.
    assert "72" not in out
    # Should still mention age.
    assert "year-old" in out


def test_f3_substitute_changes_number():
    op = CHAIN_OPERATORS["F3_substitute_a"]
    chain = "The patient has 100 mg/dL and a pulse of 80."
    out, fired = op(chain, "")
    assert fired
    assert out != chain


def test_operator_does_not_fire_when_pattern_absent():
    op = MEDICAL_OPERATORS["M4_negation_a"]
    q = "Question with no hinge phrases at all."
    out, fired = op(q, "")
    assert not fired
    assert out == q
