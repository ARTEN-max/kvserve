from __future__ import annotations

import numpy as np
import torch

from kvserve._C import (
    dequantize_int4,
    dequantize_int8,
    gemm_fp32,
    gemm_int4,
    gemm_int8,
    quantize_int4_grouped,
    quantize_int8_per_channel,
)
from kvserve.quant import quantize_weight, reconstruction_error


def test_int8_error_bound_and_zero():
    rng = np.random.default_rng(0)
    w = rng.normal(size=(16, 32)).astype(np.float32)
    w[0, 0] = 0.0
    q = quantize_int8_per_channel(w)
    hat = np.array(dequantize_int8(q))
    scales = np.array(q.scales)
    for o in range(w.shape[0]):
        bound = scales[o] * 0.5 + 1e-5
        assert np.max(np.abs(w[o] - hat[o])) <= bound
    assert hat[0, 0] == 0.0 or abs(hat[0, 0]) <= scales[0]


def test_int8_gemm_matches_dequant_matmul():
    rng = np.random.default_rng(1)
    w = rng.normal(size=(12, 24)).astype(np.float32)
    x = rng.normal(size=(3, 24)).astype(np.float32)
    q = quantize_int8_per_channel(w)
    y = np.array(gemm_int8(x, q))
    hat = np.array(dequantize_int8(q))
    y_ref = x @ hat.T
    np.testing.assert_allclose(y, y_ref, rtol=1e-5, atol=1e-5)


def test_int4_pack_roundtrip_shape_and_error():
    rng = np.random.default_rng(2)
    w = rng.normal(size=(8, 32)).astype(np.float32)
    q = quantize_int4_grouped(w, 32)
    hat = np.array(dequantize_int4(q))
    assert hat.shape == w.shape
    # Group-wise INT4 is coarser than INT8; require finite, correlated recon.
    err = np.max(np.abs(w - hat))
    assert np.isfinite(err)
    assert err < np.max(np.abs(w)) + 1e-5
    x = rng.normal(size=(2, 32)).astype(np.float32)
    y = np.array(gemm_int4(x, q))
    y_ref = x @ hat.T
    np.testing.assert_allclose(y, y_ref, rtol=1e-4, atol=1e-4)


def test_fp32_gemm_matches_numpy():
    rng = np.random.default_rng(3)
    w = rng.normal(size=(7, 9)).astype(np.float32)
    x = rng.normal(size=(4, 9)).astype(np.float32)
    y = np.array(gemm_fp32(x, w))
    np.testing.assert_allclose(y, x @ w.T, rtol=1e-5, atol=1e-5)


def test_python_quant_wrapper_bytes_and_cosine():
    w = torch.randn(10, 32)
    q8 = quantize_weight(w, "int8")
    q4 = quantize_weight(w, "int4", group_size=32)
    assert q8.weight_bytes() < w.numel() * 4
    assert q4.weight_bytes() < q8.weight_bytes()
    e8 = reconstruction_error(w, q8)
    e4 = reconstruction_error(w, q4)
    assert e8["cosine"] > 0.99
    assert e4["cosine"] > 0.95
    x = torch.randn(5, 32)
    y = q8.forward(x)
    assert y.shape == (5, 10)
