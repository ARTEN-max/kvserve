"""Readable Llama-style forward path used by SmolLM2.

The math matches HuggingFace `LlamaForCausalLM` (RMSNorm, RoPE, GQA, SwiGLU).
Prefill writes K/V for every prompt token into the cache; decode writes one
new token and attends over the gathered cache. Logits are compared against
the HuggingFace reference in `tests/test_model_correctness.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM

from kvserve.cache import PagedKVCache, StaticKVCache
from kvserve.config import EngineConfig
from kvserve.quant import QuantizedLinear, quantize_weight

CacheLike = PagedKVCache | StaticKVCache


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # HuggingFace computes the RMS in FP32 even when activations are BF16.
    dtype = x.dtype
    x_f = x.to(torch.float32)
    variance = x_f.pow(2).mean(dim=-1, keepdim=True)
    x_f = x_f * torch.rsqrt(variance + eps)
    return (weight * x_f).to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # q, k: [B, heads, T, D]; cos/sin: [B, T, D]
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, kv_heads, t, d = x.shape
    x = x[:, :, None, :, :].expand(b, kv_heads, n_rep, t, d)
    return x.reshape(b, kv_heads * n_rep, t, d)


@dataclass
class LayerWeights:
    input_layernorm: torch.Tensor
    post_attention_layernorm: torch.Tensor
    q_proj: QuantizedLinear
    k_proj: QuantizedLinear
    v_proj: QuantizedLinear
    o_proj: QuantizedLinear
    gate_proj: QuantizedLinear
    up_proj: QuantizedLinear
    down_proj: QuantizedLinear


class LlamaEngineModel:
    """Weight container + prefill/decode entry points."""

    def __init__(self, config: EngineConfig) -> None:
        self.engine_config = config
        hf_config = AutoConfig.from_pretrained(
            config.model_id, revision=config.revision
        )
        self.hf_config = hf_config
        self.hidden_size = int(hf_config.hidden_size)
        self.intermediate_size = int(hf_config.intermediate_size)
        self.num_layers = int(hf_config.num_hidden_layers)
        self.num_heads = int(hf_config.num_attention_heads)
        self.num_kv_heads = int(hf_config.num_key_value_heads)
        self.head_dim = int(
            getattr(hf_config, "head_dim", self.hidden_size // self.num_heads)
        )
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.rms_eps = float(hf_config.rms_norm_eps)
        self.rope_theta = float(
            getattr(hf_config, "rope_theta", None)
            or hf_config.rope_parameters["rope_theta"]
        )
        self.vocab_size = int(hf_config.vocab_size)
        self.max_position_embeddings = int(hf_config.max_position_embeddings)
        self.scaling = self.head_dim**-0.5

        if config.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "device=cuda requested but torch.cuda.is_available() is False. "
                "This environment has no GPU; run on CPU or attach a CUDA device."
            )
        self.device = torch.device(config.device)
        self.dtype = torch.float32

        hf_model = AutoModelForCausalLM.from_pretrained(
            config.model_id,
            revision=config.revision,
            dtype=torch.float32,
            attn_implementation="eager",
        )
        hf_model.eval()
        sd = hf_model.state_dict()

        mode = config.quantization
        use_cpp = config.use_cpp_kernels
        group = config.int4_group_size

        def qlinear(name: str) -> QuantizedLinear:
            return quantize_weight(sd[name], mode=mode, group_size=group, use_cpp_kernels=use_cpp)

        self.embed_tokens = sd["model.embed_tokens.weight"].to(self.device)
        self.final_norm = sd["model.norm.weight"].to(self.device)
        # Tied embeddings: lm_head shares storage with embed_tokens.
        self.lm_head = sd["lm_head.weight"].to(self.device)

        self.layers: list[LayerWeights] = []
        for i in range(self.num_layers):
            p = f"model.layers.{i}."
            self.layers.append(
                LayerWeights(
                    input_layernorm=sd[p + "input_layernorm.weight"].to(self.device),
                    post_attention_layernorm=sd[p + "post_attention_layernorm.weight"].to(
                        self.device
                    ),
                    q_proj=qlinear(p + "self_attn.q_proj.weight"),
                    k_proj=qlinear(p + "self_attn.k_proj.weight"),
                    v_proj=qlinear(p + "self_attn.v_proj.weight"),
                    o_proj=qlinear(p + "self_attn.o_proj.weight"),
                    gate_proj=qlinear(p + "mlp.gate_proj.weight"),
                    up_proj=qlinear(p + "mlp.up_proj.weight"),
                    down_proj=qlinear(p + "mlp.down_proj.weight"),
                )
            )

        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                / self.head_dim
            )
        )
        self.inv_freq = inv_freq.to(self.device)
        del hf_model

    def rope_cos_sin(
        self, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # position_ids: [B, T]
        freqs = position_ids[..., None].float() * self.inv_freq  # [B, T, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def _linear(self, layer_w: QuantizedLinear, x: torch.Tensor) -> torch.Tensor:
        return layer_w.forward(x)

    def _attention(
        self,
        layer: LayerWeights,
        hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: CacheLike | None,
        seq_ids: list[int] | None,
        start_pos: list[int] | None,
        layer_idx: int,
        causal: bool,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden.shape
        q = self._linear(layer.q_proj, hidden).view(bsz, q_len, self.num_heads, self.head_dim)
        k = self._linear(layer.k_proj, hidden).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v = self._linear(layer.v_proj, hidden).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if cache is not None:
            assert seq_ids is not None and start_pos is not None
            for b, seq_id in enumerate(seq_ids):
                cache.write(
                    seq_id,
                    layer_idx,
                    k[b],
                    v[b],
                    start_pos[b],
                )
            # Gather possibly different lengths, then pad to max.
            gathered_k = []
            gathered_v = []
            lengths = []
            for seq_id in seq_ids:
                gk, gv = cache.gather(seq_id, layer_idx)
                gathered_k.append(gk)
                gathered_v.append(gv)
                lengths.append(gk.shape[1])
            max_len = max(lengths)
            k_pad = hidden.new_zeros(bsz, self.num_kv_heads, max_len, self.head_dim)
            v_pad = hidden.new_zeros(bsz, self.num_kv_heads, max_len, self.head_dim)
            pad_mask = torch.zeros(bsz, 1, q_len, max_len, dtype=torch.bool, device=hidden.device)
            for b, length in enumerate(lengths):
                k_pad[b, :, :length, :] = gathered_k[b]
                v_pad[b, :, :length, :] = gathered_v[b]
                pad_mask[b, :, :, :length] = True
            k, v = k_pad, v_pad
        else:
            pad_mask = None
            lengths = [q_len] * bsz

        k = repeat_kv(k, self.num_kv_groups)
        v = repeat_kv(v, self.num_kv_groups)

        if self.engine_config.attn_impl == "sdpa" and cache is None and attn_mask is None:
            attn = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=causal
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
            kv_len = k.shape[-2]
            if causal and cache is None:
                causal_mask = torch.triu(
                    torch.ones(q_len, kv_len, dtype=torch.bool, device=hidden.device),
                    diagonal=1,
                )
                scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)
            if pad_mask is not None:
                # Decode: q_len == 1, every cached position is visible except pad.
                # Prefill with cache: causal within the newly written span, which
                # equals the full sequence because start_pos is 0.
                if q_len > 1:
                    # positions: query i may attend to key j <= start+i
                    q_pos = torch.arange(q_len, device=hidden.device)[None, :]
                    k_pos = torch.arange(kv_len, device=hidden.device)[None, :]
                    # start_pos is 0 for prefill
                    allowed = k_pos[:, None, :] <= q_pos[:, :, None]  # unused, keep simple
                    causal_mask = torch.triu(
                        torch.ones(q_len, kv_len, dtype=torch.bool, device=hidden.device),
                        diagonal=1,
                    )
                    scores = scores.masked_fill(causal_mask, torch.finfo(scores.dtype).min)
                    del allowed
                scores = scores.masked_fill(~pad_mask, torch.finfo(scores.dtype).min)
            if attn_mask is not None:
                scores = scores + attn_mask
            probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            attn = torch.matmul(probs, v)

        attn = attn.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self._linear(layer.o_proj, attn)

    def _mlp(self, layer: LayerWeights, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self._linear(layer.gate_proj, x))
        up = self._linear(layer.up_proj, x)
        return self._linear(layer.down_proj, gate * up)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        cache: CacheLike | None = None,
        seq_ids: list[int] | None = None,
        start_pos: list[int] | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """input_ids: [B, T] -> logits [B, T, vocab]."""
        hidden = F.embedding(input_ids, self.embed_tokens)
        bsz, t, _ = hidden.shape
        if position_ids is None:
            if start_pos is None:
                position_ids = torch.arange(t, device=hidden.device).unsqueeze(0).expand(bsz, -1)
            else:
                position_ids = torch.stack(
                    [
                        torch.arange(sp, sp + t, device=hidden.device)
                        for sp in start_pos
                    ],
                    dim=0,
                )
        cos, sin = self.rope_cos_sin(position_ids)
        causal = cache is None or t > 1
        for idx, layer in enumerate(self.layers):
            residual = hidden
            hidden = rms_norm(hidden, layer.input_layernorm, self.rms_eps)
            hidden = self._attention(
                layer,
                hidden,
                cos,
                sin,
                cache,
                seq_ids,
                start_pos,
                idx,
                causal=causal,
                attn_mask=None,
            )
            hidden = residual + hidden
            residual = hidden
            hidden = rms_norm(hidden, layer.post_attention_layernorm, self.rms_eps)
            hidden = self._mlp(layer, hidden)
            hidden = residual + hidden
        hidden = rms_norm(hidden, self.final_norm, self.rms_eps)
        logits = hidden @ self.lm_head.t()
        return logits

    @torch.inference_mode()
    def prefill(
        self,
        seq_id: int,
        input_ids: torch.Tensor,
        cache: CacheLike,
    ) -> torch.Tensor:
        """Run the prompt, fill the cache, return logits for the last token [vocab]."""
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        t = int(input_ids.shape[1])
        if not cache.has(seq_id):
            cache.allocate(seq_id)
        cache.append_tokens(seq_id, t)
        logits = self.forward_hidden(
            input_ids.to(self.device),
            cache=cache,
            seq_ids=[seq_id],
            start_pos=[0],
        )
        return logits[0, -1]

    @torch.inference_mode()
    def decode(
        self,
        seq_ids: list[int],
        token_ids: torch.Tensor,
        cache: CacheLike,
    ) -> torch.Tensor:
        """One decode step for a batch of sequences. token_ids: [B] -> logits [B, vocab]."""
        if token_ids.ndim == 1:
            token_ids = token_ids.unsqueeze(1)
        start_pos = []
        for seq_id in seq_ids:
            start_pos.append(cache.seq_len(seq_id))
            cache.append_tokens(seq_id, 1)
        logits = self.forward_hidden(
            token_ids.to(self.device),
            cache=cache,
            seq_ids=seq_ids,
            start_pos=start_pos,
        )
        return logits[:, -1, :]

    @torch.inference_mode()
    def forward_uncached(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        return self.forward_hidden(input_ids.to(self.device), cache=None)

    def weight_bytes(self) -> dict[str, int]:
        embed = int(self.embed_tokens.numel() * self.embed_tokens.element_size())
        norms = int(self.final_norm.numel() * 4)
        linears = 0
        for layer in self.layers:
            norms += int(layer.input_layernorm.numel() * 4)
            norms += int(layer.post_attention_layernorm.numel() * 4)
            for ql in (
                layer.q_proj,
                layer.k_proj,
                layer.v_proj,
                layer.o_proj,
                layer.gate_proj,
                layer.up_proj,
                layer.down_proj,
            ):
                linears += ql.weight_bytes()
        # Tied lm_head is not double-counted.
        return {
            "embedding_bytes": embed,
            "norm_bytes": norms,
            "linear_bytes": linears,
            "total_bytes": embed + norms + linears,
        }
