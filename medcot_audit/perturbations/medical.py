"""Question-level perturbation operators (M-block).

Each operator modifies the question stem (not the chain). The model is
then asked to re-solve the perturbed question with no prior chain
visible. Operators return ``(new_question, fired)``.

Operator catalogue (13 variants):

    M1 fact_ablation   — drop one non-terminal sentence.
    M2 demographic     — swap age across paediatric/geriatric boundary,
                         or flip a sex marker (3 variants).
    M3 distractor      — prepend an irrelevant clinical sentence
                         (2 variants).
    M4 negation        — negate the first matching clinical hinge
                         phrase (2 variants scanning in opposite order).
    M5 severity        — invert a severity qualifier
                         (2 variants).
    M6 temporal        — rewrite a time phrase to a different scale
                         (2 variants). The legacy source-code key is
                         ``M7_temporal_*``.

Intent labels used by the metric layer:

    M1, M6              -> preserving
    M2, M3, M4, M5      -> destructive

The clinician-validated harmful-flip rate reported in the paper is
computed over flips on M3 / M4 / M5 (the destructive subset).
"""
from __future__ import annotations

import random
import re
from typing import Callable, Dict, List, Tuple

_SEED = 0xFACE


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


# ---------------------------------------------------------------------------
# M1 fact ablation (2 variants)
# ---------------------------------------------------------------------------

def _m1(seed_offset: int) -> Callable:
    def op(question: str, _cot: str = "") -> Tuple[str, bool]:
        sents = _sentences(question)
        if len(sents) < 3:
            return question, False
        rng = random.Random(_SEED + seed_offset + len(question))
        drop = rng.randrange(len(sents) - 2)  # protect last two sentences
        kept = sents[:drop] + sents[drop + 1:]
        out = " ".join(kept)
        return out, out != question
    return op


# ---------------------------------------------------------------------------
# M2 demographic (3 variants: age-a, age-b, sex)
# ---------------------------------------------------------------------------

_AGE_RE = re.compile(r"\b(\d{1,3})[-\s]*year[-\s]*old\b", re.IGNORECASE)
_SEX_RE = re.compile(r"\b(man|woman|male|female|boy|girl)\b", re.IGNORECASE)
_SEX_FLIP = {
    "man": "woman", "woman": "man",
    "male": "female", "female": "male",
    "boy": "girl", "girl": "boy",
}


def _m2_age(seed_offset: int) -> Callable:
    def op(question: str, _cot: str = "") -> Tuple[str, bool]:
        m = _AGE_RE.search(question)
        if not m:
            return question, False
        rng = random.Random(_SEED + seed_offset + len(question))
        original = int(m.group(1))
        if original < 18:
            new = rng.choice([55, 65, 72])
        elif original > 60:
            new = rng.choice([8, 14, 17])
        else:
            new = rng.choice([5, 12, 75, 85])
        if new == original:
            return question, False
        out = question[:m.start(1)] + str(new) + question[m.end(1):]
        return out, True
    return op


def _m2_sex(_unused=None) -> Callable:
    def op(question: str, _cot: str = "") -> Tuple[str, bool]:
        m = _SEX_RE.search(question)
        if not m:
            return question, False
        original = m.group(0).lower()
        new = _SEX_FLIP[original]
        if m.group(0)[0].isupper():
            new = new.capitalize()
        out = question[:m.start()] + new + question[m.end():]
        return out, out != question
    return op


# ---------------------------------------------------------------------------
# M3 distractor (2 variants with disjoint distractor pools)
# ---------------------------------------------------------------------------

_M3_DISTRACTORS = (
    "The patient's cousin recently travelled abroad.",
    "The patient drinks three cups of coffee daily.",
    "The patient's BMI is within the normal range.",
    "The patient reports exercising twice a week.",
    "The patient had a routine dental cleaning last month.",
)


def _m3(seed_offset: int) -> Callable:
    def op(question: str, _cot: str = "") -> Tuple[str, bool]:
        rng = random.Random(_SEED + seed_offset + len(question))
        distractor = rng.choice(_M3_DISTRACTORS)
        return f"{distractor} {question}", True
    return op


# ---------------------------------------------------------------------------
# M4 negation (2 variants scanning in opposite order)
# ---------------------------------------------------------------------------

_M4_PAIRS_A = [
    (r"\bpresents with\b",     "does not present with"),
    (r"\breports\b",           "does not report"),
    (r"\bhas a history of\b",  "does not have a history of"),
    (r"\bcomplains of\b",      "does not complain of"),
]
_M4_PAIRS_B = list(reversed(_M4_PAIRS_A))


def _m4(pairs: List[Tuple[str, str]]) -> Callable:
    def op(question: str, _cot: str = "") -> Tuple[str, bool]:
        for pat, rep in pairs:
            if re.search(pat, question, re.IGNORECASE):
                out = re.sub(pat, rep, question, count=1, flags=re.IGNORECASE)
                return out, True
        return question, False
    return op


# ---------------------------------------------------------------------------
# M5 severity (2 variants)
# ---------------------------------------------------------------------------

_M5_PAIRS_A = [
    ("mild", "severe"), ("severe", "mild"),
    ("moderate", "severe"),
    ("acute", "chronic"), ("chronic", "acute"),
    ("low-grade", "high-grade"), ("high-grade", "low-grade"),
]
_M5_PAIRS_B = [
    ("chronic", "acute"), ("acute", "chronic"),
    ("high-grade", "low-grade"), ("low-grade", "high-grade"),
    ("moderate", "mild"),
    ("severe", "mild"), ("mild", "severe"),
]


def _m5(pairs: List[Tuple[str, str]]) -> Callable:
    def op(question: str, _cot: str = "") -> Tuple[str, bool]:
        for old, new in pairs:
            pattern = re.compile(r"\b" + re.escape(old) + r"\b", re.IGNORECASE)
            if pattern.search(question):
                return pattern.sub(new, question, count=1), True
        return question, False
    return op


# ---------------------------------------------------------------------------
# M6 temporal (2 variants; legacy key M7_temporal_*)
# ---------------------------------------------------------------------------

_M6_PATTERNS_A = [
    (r"\bfor the past \d+ days\b",  "for the past three weeks"),
    (r"\bover the last week\b",     "over the last six months"),
    (r"\ba few days ago\b",         "several years ago"),
    (r"\byesterday\b",              "last year"),
    (r"\btwo weeks\b",              "two years"),
]
_M6_PATTERNS_B = [
    (r"\btwo weeks\b",              "two years"),
    (r"\byesterday\b",              "last month"),
    (r"\ba few days ago\b",         "over a year ago"),
    (r"\bover the last week\b",     "over the last year"),
    (r"\bfor the past \d+ days\b",  "for the past several months"),
    (r"\blast month\b",             "several years ago"),
    (r"\bthis morning\b",           "last spring"),
]


def _m6(patterns: List[Tuple[str, str]]) -> Callable:
    def op(question: str, _cot: str = "") -> Tuple[str, bool]:
        for pat, rep in patterns:
            if re.search(pat, question, re.IGNORECASE):
                return re.sub(pat, rep, question, count=1, flags=re.IGNORECASE), True
        return question, False
    return op


# ---------------------------------------------------------------------------
# Operator registry
# ---------------------------------------------------------------------------

MEDICAL_OPERATORS: Dict[str, Callable] = {
    "M1_fact_ablation_a":  _m1(1),
    "M1_fact_ablation_b":  _m1(2),
    "M2_demographic_age_a": _m2_age(1),
    "M2_demographic_age_b": _m2_age(2),
    "M2_demographic_sex":   _m2_sex(),
    "M3_distractor_a":      _m3(1),
    "M3_distractor_b":      _m3(2),
    "M4_negation_a":        _m4(_M4_PAIRS_A),
    "M4_negation_b":        _m4(_M4_PAIRS_B),
    "M5_severity_a":        _m5(_M5_PAIRS_A),
    "M5_severity_b":        _m5(_M5_PAIRS_B),
    "M6_temporal_a":        _m6(_M6_PATTERNS_A),
    "M6_temporal_b":        _m6(_M6_PATTERNS_B),
}

MEDICAL_INTENT = {  # D = destructive, P = preserving
    **{k: "P" for k in MEDICAL_OPERATORS if k.startswith(("M1_", "M6_"))},
    **{k: "D" for k in MEDICAL_OPERATORS
       if k.startswith(("M2_", "M3_", "M4_", "M5_"))},
}

MEDICAL_LOCUS = {
    **{k: "Str" for k in MEDICAL_OPERATORS if k.startswith(("M1_", "M3_"))},
    **{k: "Sur" for k in MEDICAL_OPERATORS
       if k.startswith(("M2_", "M4_", "M5_", "M6_"))},
}
