"""HuggingFace transformers backend.

Wraps a causal-LM checkpoint with greedy decoding by default. The audit
pipeline calls ``generate(prompt, system=...)`` once per query.
"""
from __future__ import annotations

from typing import Optional


class HFBackend:
    """Lazy-loaded HF backend.

    The transformers / torch imports happen inside ``__init__`` so that
    importing :mod:`medcot_audit` without optional HF dependencies does
    not fail.
    """

    def __init__(self, model: str, *, device: Optional[str] = None,
                 dtype: str = "auto") -> None:
        try:
            import torch
            from transformers import (
                AutoModelForCausalLM, AutoTokenizer,
            )
        except ImportError as exc:
            raise ImportError(
                "HF backend requires 'transformers' and 'torch'. "
                "Install with: pip install -e .[hf]"
            ) from exc

        self.name = model
        torch_dtype = (
            torch.bfloat16 if dtype == "bf16"
            else torch.float16 if dtype == "fp16"
            else "auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch_dtype,
            device_map=device or "auto",
        )
        self.model.eval()

    def generate(self, prompt: str, *, system: Optional[str] = None,
                 max_tokens: int = 512) -> str:
        import torch
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        if hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            )
        else:
            # Fall back to a plain concatenation for non-chat tokenizers.
            sys_block = f"{system}\n\n" if system else ""
            text = f"{sys_block}{prompt}"

        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
