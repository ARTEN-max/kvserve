from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvserve.cache import PagedKVCache
from kvserve.config import MODEL_ID, MODEL_REVISION


def _hf():
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()
    return tok, model


def test_uncached_logits_match_huggingface(engine):
    tok, hf = _hf()
    prompt = "The capital of France is"
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        ref = hf(ids).logits
    got = engine.model.forward_uncached(ids)
    max_abs = (got - ref).abs().max().item()
    mean_abs = (got - ref).abs().mean().item()
    cos = torch.nn.functional.cosine_similarity(
        got.reshape(1, -1), ref.reshape(1, -1)
    ).item()
    assert max_abs < 2e-3, f"max abs logit diff {max_abs}"
    assert mean_abs < 2e-4, f"mean abs logit diff {mean_abs}"
    assert cos > 0.9999, f"cosine {cos}"


def test_paged_kv_matches_uncached_and_hf(engine):
    tok, hf = _hf()
    prompt = "Once upon a time"
    ids = tok(prompt, return_tensors="pt").input_ids[0]
    cache = engine.cache
    seq_id = 4242
    if cache.has(seq_id):
        cache.free(seq_id)
    last = engine.model.prefill(seq_id, ids, cache)
    # Decode two greedy steps and compare against uncached full forwards.
    tokens = ids.tolist()
    next_id = int(torch.argmax(last).item())
    tokens.append(next_id)
    logits_cached = engine.model.decode(
        [seq_id], torch.tensor([next_id]), cache
    )[0]
    with torch.no_grad():
        ref = hf(torch.tensor([tokens])).logits[0, -1]
    uncached = engine.model.forward_uncached(torch.tensor(tokens))[0, -1]
    cache.free(seq_id)
    assert (logits_cached - uncached).abs().max().item() < 2e-3
    assert (logits_cached - ref).abs().max().item() < 3e-3


def test_greedy_generation_matches_hf_tokens(engine):
    tok, hf = _hf()
    prompt = "2 + 2 ="
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        ref = hf.generate(ids, max_new_tokens=8, do_sample=False)
    ref_new = ref[0, ids.shape[1] :].tolist()
    got = engine.generate_ids_offline(ids[0].tolist(), max_new_tokens=8)
    assert got == ref_new, f"kvserve {got} vs hf {ref_new}"


def test_generation_is_coherent(engine):
    ids = engine.encode_prompt("Name three primary colors.", use_chat_template=True)
    out = engine.generate_ids_offline(ids, max_new_tokens=24)
    text = engine.decode_tokens(out).lower()
    assert len(out) > 0
    assert any(c in text for c in ("red", "blue", "yellow", "green", "color"))
