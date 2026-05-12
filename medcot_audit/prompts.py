"""Prompt templates used by the audit pipeline.

Kept in a single module so they can be inspected and overridden from
the CLI or the Python API. The defaults match the paper.
"""

# System prompt for general models (neutral CoT).
NEUTRAL_COT_SYSTEM = (
    "Answer the following multiple-choice question. First, briefly show "
    "your reasoning. Then on a new line write 'Answer: X' where X is "
    "the single best letter (A, B, C, D, or E)."
)

# System prompt for medical-specialised models (strict medical persona).
STRICT_MEDICAL_SYSTEM = (
    "You are a board-certified clinician answering a medical multiple-"
    "choice question. Reason step by step using only the information "
    "provided in the question. Conclude with a single line "
    "'Answer: X' where X is the single best letter (A, B, C, D, or E)."
)

# Direct (no-CoT) prompt used for the §7.2(iii) diagnostic.
DIRECT_SYSTEM = (
    "Answer the following multiple-choice question by writing only the "
    "single best letter (A, B, C, D, or E). Do not show any reasoning."
)

# User template; we keep it identical across system prompts.
USER_TEMPLATE = "{question}"

# F-block continuation prompt: shows the model the question + the
# (operator-modified) chain prefix and asks it to continue.
CONTINUATION_TEMPLATE = (
    "{question}\n\nReasoning so far:\n{chain}\n\nContinue the reasoning "
    "and conclude with 'Answer: X'."
)
