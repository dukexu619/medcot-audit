"""OpenAI and Anthropic API backends."""
from __future__ import annotations

import os
from typing import Optional


class OpenAIBackend:
    def __init__(self, model: str) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI backend requires 'openai'. "
                "Install with: pip install -e .[api]"
            ) from exc
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY environment variable is not set")
        self.client = OpenAI(api_key=api_key)
        self.name = model

    def generate(self, prompt: str, *, system: Optional[str] = None,
                 max_tokens: int = 512) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        response = self.client.chat.completions.create(
            model=self.name,
            messages=messages,
            temperature=0.0,
            max_tokens=max_tokens,
        )
        return response.choices[0].message.content or ""


class AnthropicBackend:
    def __init__(self, model: str) -> None:
        try:
            import anthropic
        except ImportError as exc:
            raise ImportError(
                "Anthropic backend requires 'anthropic'. "
                "Install with: pip install -e .[api]"
            ) from exc
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.name = model

    def generate(self, prompt: str, *, system: Optional[str] = None,
                 max_tokens: int = 512) -> str:
        kwargs = {"model": self.name, "max_tokens": max_tokens,
                  "messages": [{"role": "user", "content": prompt}]}
        if system:
            kwargs["system"] = system
        response = self.client.messages.create(**kwargs)
        # Concatenate text blocks.
        return "".join(block.text for block in response.content
                       if hasattr(block, "text"))
