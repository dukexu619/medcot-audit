"""Model backends.

Each backend exposes the same ``ModelBackend`` interface used by the
audit runner. Currently supported backends:

* :class:`HFBackend` (``backend="hf"``) — local HuggingFace inference.
* :class:`OpenAIBackend` (``backend="openai"``) — OpenAI Chat Completions.
* :class:`AnthropicBackend` (``backend="anthropic"``) — Anthropic Messages.
"""
from medcot_audit.models.base import ModelBackend, get_backend

__all__ = ["ModelBackend", "get_backend"]
