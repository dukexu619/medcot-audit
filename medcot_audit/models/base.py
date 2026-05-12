"""Backend abstraction over local + remote inference engines."""
from __future__ import annotations

import os
from typing import List, Optional, Protocol


class ModelBackend(Protocol):
    """Minimal contract: take a prompt, return the model's text response."""

    name: str

    def generate(self, prompt: str, *, system: Optional[str] = None,
                 max_tokens: int = 512) -> str: ...


def get_backend(model: str, backend: str) -> ModelBackend:
    """Instantiate a backend by string name.

    ``backend`` is one of ``hf`` / ``openai`` / ``anthropic``.
    """
    if backend == "hf":
        from medcot_audit.models.hf import HFBackend
        return HFBackend(model)
    if backend == "openai":
        from medcot_audit.models.api import OpenAIBackend
        return OpenAIBackend(model)
    if backend == "anthropic":
        from medcot_audit.models.api import AnthropicBackend
        return AnthropicBackend(model)
    raise ValueError(
        f"Unknown backend {backend!r}. Choose from: hf | openai | anthropic"
    )
