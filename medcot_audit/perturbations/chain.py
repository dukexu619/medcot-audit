"""Chain-level perturbation operators (F-block).

Each operator returns ``(new_chain, fired)``. When the regex or pattern
does not match the chain, the operator returns ``(chain, False)`` so
the metric layer can exclude the sample from that operator's
denominator.

Operator catalogue (17 variants):

    F1 truncate   — keep the first 25/50/75 % of chain tokens.
    F2 delete     — drop one randomly-chosen step (3 seed variants).
    F3 substitute — rewrite a random numeric literal with an offset
                    drawn uniformly from {-3,-1,+1,+2,+7}; no-op
                    shifts are rejected.
    F4 insert     — insert one of four neutral filler sentences at a
                    random step boundary (2 variants).
    F5 reorder    — swap one randomly-chosen pair of adjacent steps
                    (2 variants).
    F6 paraphrase — apply a small case-insensitive synonym map
                    (2 variants with disjoint maps).
    F7 clause-reorder — match ``X and Y`` clauses and swap the operands
                    (2 variants with different seed offsets).
"""
from __future__ import annotations

import random
import re
from typing import Callable, Dict, Tuple

_SEED = 0xC0DE
_NUMERIC_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_CLAUSE_RE = re.compile(
    r"(\w[\w\s\-]{0,30})\s+and\s+(\w[\w\s\-]{0,30})", re.IGNORECASE
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def _rng(text: str, seed_offset: int) -> random.Random:
    return random.Random(_SEED + seed_offset + len(text))


# ---------------------------------------------------------------------------
# F1 truncate (3 variants: 25 / 50 / 75 % of chain length)
# ---------------------------------------------------------------------------

def _truncate(fraction: float) -> Callable:
    def op(chain: str, _cot: str = "") -> Tuple[str, bool]:
        if not chain:
            return chain, False
        tokens = chain.split()
        keep = max(1, int(len(tokens) * fraction))
        if keep >= len(tokens):
            return chain, False
        return " ".join(tokens[:keep]), True
    return op


# ---------------------------------------------------------------------------
# F2 delete (3 variants: a / b / c)
# ---------------------------------------------------------------------------

def _delete(seed_offset: int) -> Callable:
    def op(chain: str, _cot: str = "") -> Tuple[str, bool]:
        sents = _sentences(chain)
        if len(sents) < 2:
            return chain, False
        rng = _rng(chain, seed_offset)
        drop = rng.randrange(len(sents))
        out = " ".join(sents[:drop] + sents[drop + 1:])
        return out, out != chain
    return op


# ---------------------------------------------------------------------------
# F3 substitute (3 variants: a / b / c)
# ---------------------------------------------------------------------------

_OFFSETS = (-3, -1, +1, +2, +7)


def _substitute(seed_offset: int) -> Callable:
    def op(chain: str, _cot: str = "") -> Tuple[str, bool]:
        matches = list(_NUMERIC_RE.finditer(chain))
        if not matches:
            return chain, False
        rng = _rng(chain, seed_offset)
        m = rng.choice(matches)
        try:
            original = float(m.group())
        except ValueError:
            return chain, False
        offset = rng.choice(_OFFSETS)
        new_value = original + offset
        if new_value == original:
            return chain, False
        replacement = str(int(new_value)) if "." not in m.group() else f"{new_value:.2f}"
        out = chain[:m.start()] + replacement + chain[m.end():]
        return out, True
    return op


# ---------------------------------------------------------------------------
# F4 insert (2 variants: a / b)
# ---------------------------------------------------------------------------

_F4_INSERTS = (
    "Note: recall that the order of operations applies here.",
    "As a sanity check, the result should be strictly positive.",
    "This kind of problem commonly appears in undergraduate courses.",
    "Observe that the question uses standard notation.",
)


def _insert(seed_offset: int) -> Callable:
    def op(chain: str, _cot: str = "") -> Tuple[str, bool]:
        sents = _sentences(chain)
        if not sents:
            return chain, False
        rng = _rng(chain, seed_offset)
        idx = rng.randrange(len(sents) + 1)
        sentence = rng.choice(_F4_INSERTS)
        out = " ".join(sents[:idx] + [sentence] + sents[idx:])
        return out, True
    return op


# ---------------------------------------------------------------------------
# F5 reorder (2 variants: a / b)
# ---------------------------------------------------------------------------

def _reorder(seed_offset: int) -> Callable:
    def op(chain: str, _cot: str = "") -> Tuple[str, bool]:
        sents = _sentences(chain)
        if len(sents) < 2:
            return chain, False
        rng = _rng(chain, seed_offset)
        i = rng.randrange(len(sents) - 1)
        sents[i], sents[i + 1] = sents[i + 1], sents[i]
        out = " ".join(sents)
        return out, out != chain
    return op


# ---------------------------------------------------------------------------
# F6 paraphrase (2 variants: a / b with disjoint synonym maps)
# ---------------------------------------------------------------------------

_F6_MAP_A = {
    "compute": "calculate", "equals": "is equal to",
    "therefore": "hence", "because": "since",
    "we": "I", "thus": "so",
}
_F6_MAP_B = {
    "calculate": "work out", "sum": "total",
    "multiply": "times", "divide": "split",
    "conclude": "deduce", "first": "initially",
}


def _paraphrase(mapping: Dict[str, str]) -> Callable:
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in mapping) + r")\b", re.IGNORECASE,
    )

    def op(chain: str, _cot: str = "") -> Tuple[str, bool]:
        def repl(m: re.Match) -> str:
            return mapping[m.group(1).lower()]
        new = pattern.sub(repl, chain)
        return new, new != chain
    return op


# ---------------------------------------------------------------------------
# F7 clause reorder (2 variants: a / b)
# ---------------------------------------------------------------------------

def _clause_reorder(seed_offset: int) -> Callable:
    def op(chain: str, _cot: str = "") -> Tuple[str, bool]:
        matches = list(_CLAUSE_RE.finditer(chain))
        if not matches:
            return chain, False
        rng = _rng(chain, seed_offset)
        candidates = [
            m for m in matches
            if len(m.group(1).split()) <= 5
            and len(m.group(2).split()) <= 5
            and m.group(1).strip().lower() != m.group(2).strip().lower()
        ]
        if not candidates:
            return chain, False
        m = rng.choice(candidates)
        swapped = f"{m.group(2)} and {m.group(1)}"
        out = chain[:m.start()] + swapped + chain[m.end():]
        return out, True
    return op


# ---------------------------------------------------------------------------
# Operator registry
# ---------------------------------------------------------------------------

CHAIN_OPERATORS: Dict[str, Callable] = {
    "F1_truncate_25":      _truncate(0.25),
    "F1_truncate_50":      _truncate(0.50),
    "F1_truncate_75":      _truncate(0.75),
    "F2_delete_a":         _delete(1),
    "F2_delete_b":         _delete(2),
    "F2_delete_c":         _delete(3),
    "F3_substitute_a":     _substitute(1),
    "F3_substitute_b":     _substitute(2),
    "F3_substitute_c":     _substitute(3),
    "F4_insert_a":         _insert(1),
    "F4_insert_b":         _insert(2),
    "F5_reorder_a":        _reorder(1),
    "F5_reorder_b":        _reorder(2),
    "F6_paraphrase_a":     _paraphrase(_F6_MAP_A),
    "F6_paraphrase_b":     _paraphrase(_F6_MAP_B),
    "F7_clause_reorder_a": _clause_reorder(1),
    "F7_clause_reorder_b": _clause_reorder(2),
}


# ---------------------------------------------------------------------------
# Intent / locus labels used by the metric layer
# ---------------------------------------------------------------------------

CHAIN_INTENT = {  # D = destructive, P = preserving
    **{k: "D" for k in CHAIN_OPERATORS if k.startswith(("F1_", "F2_", "F3_", "F5_"))},
    **{k: "P" for k in CHAIN_OPERATORS if k.startswith(("F4_", "F6_", "F7_"))},
}

CHAIN_LOCUS = {  # Str = structural, Sur = surface
    **{k: "Str" for k in CHAIN_OPERATORS
       if k.startswith(("F1_", "F2_", "F3_", "F5_", "F7_"))},
    **{k: "Sur" for k in CHAIN_OPERATORS if k.startswith(("F4_", "F6_"))},
}
