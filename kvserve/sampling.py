"""Token sampling. Greedy is the default so runs are deterministic."""

from __future__ import annotations

import torch


def sample_logits(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """logits: [B, vocab] or [vocab]. Returns token ids with the same batch shape."""
    squeeze = False
    if logits.ndim == 1:
        logits = logits.unsqueeze(0)
        squeeze = True
    if temperature is None or temperature <= 0.0:
        tokens = torch.argmax(logits, dim=-1)
    else:
        scaled = logits / temperature
        if top_k and top_k > 0:
            k = min(top_k, scaled.shape[-1])
            values, _ = torch.topk(scaled, k, dim=-1)
            cutoff = values[:, -1].unsqueeze(-1)
            scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
        probs = torch.softmax(scaled, dim=-1)
        tokens = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
    return tokens[0] if squeeze else tokens
