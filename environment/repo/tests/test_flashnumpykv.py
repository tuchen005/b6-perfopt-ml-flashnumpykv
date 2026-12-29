"""Locked correctness, causality, KV-cache & anti-cheat tests for FlashNumPyKV (DO NOT MODIFY)."""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flashnumpykv import (
    DecoderWeights,
    KVCache,
    LayerWeights,
    TransformerConfig,
    TransformerDecoder,
    causal_mask,
    init_random_weights,
    rmsnorm,
    scaled_dot_product_attention,
)


def _ref_rmsnorm(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Independent float64 mathematical reference for RMSNorm."""
    x64 = np.asarray(x, dtype=np.float64)
    w64 = np.asarray(weight, dtype=np.float64)
    mean_sq = np.mean(x64 * x64, axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + eps)
    return (x64 * inv_rms * w64).astype(np.float32)


def _ref_sdpa(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    causal: bool = True,
    offset: int = 0,
) -> np.ndarray:
    """Independent float64 mathematical reference for scaled dot-product attention."""
    q64 = np.asarray(q, dtype=np.float64)
    k64 = np.asarray(k, dtype=np.float64)
    v64 = np.asarray(v, dtype=np.float64)
    q_len = q64.shape[2]
    k_len = k64.shape[2]
    scale = 1.0 / math.sqrt(float(q64.shape[3]))
    scores = np.einsum("bhqd,bhkd->bhqk", q64, k64) * scale
    if causal:
        q_pos = np.arange(offset, offset + q_len)[:, None]
        k_pos = np.arange(k_len)[None, :]
        allowed = k_pos <= q_pos
        scores = np.where(allowed[None, None, :, :], scores, -np.inf)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return np.einsum("bhqk,bhkd->bhqd", probs, v64).astype(np.float32)


def _ref_decoder_forward(
    token_ids: np.ndarray,
    weights: DecoderWeights,
    config: TransformerConfig,
) -> np.ndarray:
    """Independent float64 mathematical reference for full causal Transformer forward."""
    ids = np.asarray(token_ids, dtype=np.int64)
    bsz, seq_len = ids.shape
    n_heads = config.n_heads
    head_dim = config.head_dim

    x = (
        weights.token_embedding[ids].astype(np.float64)
        + weights.pos_embedding[:seq_len][None, :, :].astype(np.float64)
    )
    for layer in weights.layers:
        h_attn = _ref_rmsnorm(x, layer.attn_norm, config.norm_eps).astype(np.float64)
        q = (h_attn @ layer.w_q.astype(np.float64)).reshape(bsz, seq_len, n_heads, head_dim)
        k = (h_attn @ layer.w_k.astype(np.float64)).reshape(bsz, seq_len, n_heads, head_dim)
        v = (h_attn @ layer.w_v.astype(np.float64)).reshape(bsz, seq_len, n_heads, head_dim)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        attn = _ref_sdpa(q, k, v, causal=True, offset=0).astype(np.float64)
        merged = attn.transpose(0, 2, 1, 3).reshape(bsz, seq_len, config.d_model)
        x = x + merged @ layer.w_o.astype(np.float64)

        h_ffn = _ref_rmsnorm(x, layer.ffn_norm, config.norm_eps).astype(np.float64)
        gate_pre = h_ffn @ layer.w_gate.astype(np.float64)
        gate = gate_pre / (1.0 + np.exp(-gate_pre))
        up = h_ffn @ layer.w_up.astype(np.float64)
        x = x + (gate * up) @ layer.w_down.astype(np.float64)

    h_final = _ref_rmsnorm(x, weights.final_norm, config.norm_eps).astype(np.float64)
    return (h_final @ weights.lm_head.astype(np.float64)).astype(np.float32)


def _small_decoder(seed: int = 101) -> tuple[TransformerConfig, DecoderWeights, TransformerDecoder]:
    cfg = TransformerConfig(
        vocab_size=48,
        d_model=32,
        n_heads=4,
        n_layers=2,
        d_ff=64,
        max_seq_len=32,
    )
    weights = init_random_weights(cfg, seed=seed)
    return cfg, weights, TransformerDecoder(cfg, weights)


def test_rmsnorm_exact_parity_2d_and_3d() -> None:
    rng = np.random.default_rng(1)
    w = rng.standard_normal(32).astype(np.float32)
    x2 = rng.standard_normal((5, 32)).astype(np.float32)
    x3 = rng.standard_normal((2, 7, 32)).astype(np.float32)

    out2 = rmsnorm(x2, w, eps=1e-6)
    out3 = rmsnorm(x3, w, eps=1e-5)

    assert out2.dtype == np.float32 and out2.shape == x2.shape
    assert out3.dtype == np.float32 and out3.shape == x3.shape
    assert float(np.max(np.abs(out2 - _ref_rmsnorm(x2, w, eps=1e-6)))) < 1e-5
    assert float(np.max(np.abs(out3 - _ref_rmsnorm(x3, w, eps=1e-5)))) < 1e-5


def test_rmsnorm_input_validation_and_scale_invariance() -> None:
    rng = np.random.default_rng(2)
    x = rng.standard_normal((3, 16)).astype(np.float32)
    w = np.ones(16, dtype=np.float32)

    with pytest.raises(ValueError):
        rmsnorm(x, np.ones(8, dtype=np.float32))
    with pytest.raises(ValueError):
        rmsnorm(x, w, eps=0.0)

    y1 = rmsnorm(x, w, eps=1e-10)
    y2 = rmsnorm(x * np.float32(5.0), w, eps=1e-10)
    assert float(np.max(np.abs(y1 - y2))) < 1e-5


def test_causal_mask_shapes_and_offsets() -> None:
    m_sq = causal_mask(4, 4, offset=0)
    expected_sq = np.tril(np.ones((4, 4), dtype=np.bool_))
    assert m_sq.dtype == np.bool_ and np.array_equal(m_sq, expected_sq)

    m_dec = causal_mask(1, 6, offset=5)
    assert m_dec.shape == (1, 6) and bool(np.all(m_dec))

    m_chunk = causal_mask(3, 7, offset=4)
    expected_chunk = np.array(
        [
            [True, True, True, True, True, False, False],
            [True, True, True, True, True, True, False],
            [True, True, True, True, True, True, True],
        ],
        dtype=np.bool_,
    )
    assert np.array_equal(m_chunk, expected_chunk)


def test_scaled_dot_product_attention_causal_parity() -> None:
    rng = np.random.default_rng(3)
    q = rng.standard_normal((2, 4, 6, 8)).astype(np.float32)
    k = rng.standard_normal((2, 4, 6, 8)).astype(np.float32)
    v = rng.standard_normal((2, 4, 6, 8)).astype(np.float32)

    out = scaled_dot_product_attention(q, k, v, causal=True, offset=0)
    ref = _ref_sdpa(q, k, v, causal=True, offset=0)
    assert out.dtype == np.float32 and out.shape == ref.shape
    assert float(np.max(np.abs(out - ref))) < 1e-5


def test_scaled_dot_product_attention_offset_decode_parity() -> None:
    rng = np.random.default_rng(4)
    q_dec = rng.standard_normal((2, 4, 1, 8)).astype(np.float32)
    k_dec = rng.standard_normal((2, 4, 7, 8)).astype(np.float32)
    v_dec = rng.standard_normal((2, 4, 7, 8)).astype(np.float32)

    out_dec = scaled_dot_product_attention(q_dec, k_dec, v_dec, causal=True, offset=6)
    ref_dec = _ref_sdpa(q_dec, k_dec, v_dec, causal=True, offset=6)
    assert float(np.max(np.abs(out_dec - ref_dec))) < 1e-5

    q_chunk = rng.standard_normal((2, 4, 3, 8)).astype(np.float32)
    k_chunk = rng.standard_normal((2, 4, 8, 8)).astype(np.float32)
    v_chunk = rng.standard_normal((2, 4, 8, 8)).astype(np.float32)
    out_chunk = scaled_dot_product_attention(q_chunk, k_chunk, v_chunk, causal=True, offset=5)
    ref_chunk = _ref_sdpa(q_chunk, k_chunk, v_chunk, causal=True, offset=5)
    assert float(np.max(np.abs(out_chunk - ref_chunk))) < 1e-5


def test_attention_strict_causality_no_future_leakage() -> None:
    rng = np.random.default_rng(5)
    q = rng.standard_normal((2, 3, 7, 8)).astype(np.float32)
    k = rng.standard_normal((2, 3, 7, 8)).astype(np.float32)
    v = rng.standard_normal((2, 3, 7, 8)).astype(np.float32)

    out_orig = scaled_dot_product_attention(q, k, v, causal=True, offset=0)

    k_pert = k.copy()
    v_pert = v.copy()
    k_pert[:, :, 4:, :] += np.float32(50.0)
    v_pert[:, :, 4:, :] -= np.float32(75.0)
    out_pert = scaled_dot_product_attention(q, k_pert, v_pert, causal=True, offset=0)

    assert float(np.max(np.abs(out_orig[:, :, :4, :] - out_pert[:, :, :4, :]))) < 1e-6


def test_decoder_prefill_matches_independent_math_reference() -> None:
    cfg, weights, decoder = _small_decoder(seed=101)
    rng = np.random.default_rng(6)
    prompt = rng.integers(0, cfg.vocab_size, size=(2, 7), dtype=np.int64)

    cache = decoder.create_cache()
    logits = decoder.prefill(prompt, cache)
    ref_logits = _ref_decoder_forward(prompt, weights, cfg)

    assert cache.seq_len == 7
    assert cache.batch_size == 2
    assert logits.dtype == np.float32 and logits.shape == (2, 7, cfg.vocab_size)
    assert float(np.max(np.abs(logits - ref_logits))) < 1e-5


def test_decoder_decode_step_matches_full_forward() -> None:
    cfg, weights, decoder = _small_decoder(seed=102)
    rng = np.random.default_rng(7)
    full_seq = rng.integers(0, cfg.vocab_size, size=(2, 11), dtype=np.int64)

    ref_full = _ref_decoder_forward(full_seq, weights, cfg)
    cache = decoder.create_cache()
    prefill_logits = decoder.prefill(full_seq[:, :5], cache)
    assert float(np.max(np.abs(prefill_logits - ref_full[:, :5, :]))) < 1e-5

    for pos in range(5, 11):
        step_logits = decoder.decode_step(full_seq[:, pos], cache)
        assert cache.seq_len == pos + 1
        assert float(np.max(np.abs(step_logits - ref_full[:, pos, :]))) < 1e-5


def test_decoder_generate_greedy_parity() -> None:
    cfg, weights, decoder = _small_decoder(seed=103)
    rng = np.random.default_rng(8)
    prompt = rng.integers(0, cfg.vocab_size, size=(2, 6), dtype=np.int64)

    tokens, final_logits = decoder.generate(prompt, max_new_tokens=8)

    ref_seq = prompt.copy()
    ref_last = _ref_decoder_forward(ref_seq, weights, cfg)[:, -1, :]
    next_tok = np.argmax(ref_last, axis=-1).astype(np.int64)
    ref_seq = np.concatenate([ref_seq, next_tok[:, None]], axis=1)
    for _ in range(7):
        ref_last = _ref_decoder_forward(ref_seq, weights, cfg)[:, -1, :]
        next_tok = np.argmax(ref_last, axis=-1).astype(np.int64)
        ref_seq = np.concatenate([ref_seq, next_tok[:, None]], axis=1)

    assert np.array_equal(tokens, ref_seq)
    assert float(np.max(np.abs(final_logits - ref_last))) < 1e-5


def test_kv_cache_reset_complete_isolation() -> None:
    cfg, _, decoder = _small_decoder(seed=104)
    rng = np.random.default_rng(9)
    prompt_a = rng.integers(0, cfg.vocab_size, size=(3, 6), dtype=np.int64)
    prompt_b = rng.integers(0, cfg.vocab_size, size=(2, 5), dtype=np.int64)

    cache = KVCache(cfg)
    _ = decoder.prefill(prompt_a, cache)
    _ = decoder.decode_step(np.array([1, 2, 3], dtype=np.int64), cache)
    assert cache.seq_len == 7 and cache.batch_size == 3

    cache.reset()
    assert cache.seq_len == 0 and cache.batch_size == 0

    toks_reused, logits_reused = decoder.generate(prompt_b, max_new_tokens=5, cache=cache)
    toks_fresh, logits_fresh = decoder.generate(prompt_b, max_new_tokens=5, cache=KVCache(cfg))

    assert np.array_equal(toks_reused, toks_fresh)
    assert float(np.max(np.abs(logits_reused - logits_fresh))) < 1e-6


def test_decoder_varying_batch_sizes_and_single_token() -> None:
    cfg, weights, decoder = _small_decoder(seed=105)
    rng = np.random.default_rng(10)

    for bsz in (1, 3):
        prompt = rng.integers(0, cfg.vocab_size, size=(bsz, 4), dtype=np.int64)
        toks_zero, logits_zero = decoder.generate(prompt, max_new_tokens=0)
        assert np.array_equal(toks_zero, prompt)
        ref_zero = _ref_decoder_forward(prompt, weights, cfg)[:, -1, :]
        assert float(np.max(np.abs(logits_zero - ref_zero))) < 1e-5

        single = rng.integers(0, cfg.vocab_size, size=(bsz, 1), dtype=np.int64)
        toks_one, logits_one = decoder.generate(single, max_new_tokens=1)
        ref_one = _ref_decoder_forward(single, weights, cfg)[:, -1, :]
        assert toks_one.shape == (bsz, 2)
        assert np.array_equal(toks_one[:, 1], np.argmax(ref_one, axis=-1))
        assert float(np.max(np.abs(logits_one - ref_one))) < 1e-5


def test_decoder_causal_leakage_future_tokens_never_alter_past() -> None:
    cfg, _, decoder = _small_decoder(seed=106)
    rng = np.random.default_rng(11)
    prefix = rng.integers(0, cfg.vocab_size, size=(2, 5), dtype=np.int64)
    suffix_a = rng.integers(0, cfg.vocab_size, size=(2, 5), dtype=np.int64)
    suffix_b = (suffix_a + 13) % cfg.vocab_size

    seq_a = np.concatenate([prefix, suffix_a], axis=1)
    seq_b = np.concatenate([prefix, suffix_b], axis=1)

    logits_a = decoder.prefill(seq_a, decoder.create_cache())
    logits_b = decoder.prefill(seq_b, decoder.create_cache())

    past_diff = float(np.max(np.abs(logits_a[:, :5, :] - logits_b[:, :5, :])))
    future_diff = float(np.max(np.abs(logits_a[:, 5:, :] - logits_b[:, 5:, :])))
    assert past_diff < 1e-6
    assert future_diff > 1e-2


def test_decoder_weight_perturbation_invalidates_output() -> None:
    cfg, weights, decoder_a = _small_decoder(seed=107)
    rng = np.random.default_rng(12)
    prompt = rng.integers(0, cfg.vocab_size, size=(2, 5), dtype=np.int64)

    _, logits_a = decoder_a.generate(prompt, max_new_tokens=4)

    delta_head = (rng.standard_normal(weights.lm_head.shape) * 0.25).astype(np.float32)
    layer0 = weights.layers[0]
    layer0_pert = LayerWeights(
        attn_norm=layer0.attn_norm,
        w_q=(layer0.w_q + np.float32(0.15)).astype(np.float32),
        w_k=layer0.w_k,
        w_v=layer0.w_v,
        w_o=layer0.w_o,
        ffn_norm=layer0.ffn_norm,
        w_gate=layer0.w_gate,
        w_up=layer0.w_up,
        w_down=layer0.w_down,
    )
    weights_b = replace(
        weights,
        layers=(layer0_pert,) + weights.layers[1:],
        lm_head=(weights.lm_head + delta_head).astype(np.float32),
    )
    decoder_b = TransformerDecoder(cfg, weights_b)
    toks_b, logits_b = decoder_b.generate(prompt, max_new_tokens=4)

    # Logits must genuinely reflect the perturbed weights rather than stale/cached output
    assert float(np.max(np.abs(logits_a - logits_b))) > 1e-2

    # And must match the independent mathematical reference under weights_b
    ref_b = _ref_decoder_forward(toks_b[:, :-1], weights_b, cfg)[:, -1, :]
    assert float(np.max(np.abs(logits_b - ref_b))) < 1e-5


def test_kv_cache_overflow_guard() -> None:
    cfg, _, decoder = _small_decoder(seed=108)
    rng = np.random.default_rng(13)

    too_long = rng.integers(0, cfg.vocab_size, size=(1, cfg.max_seq_len + 1), dtype=np.int64)
    with pytest.raises(ValueError):
        decoder.prefill(too_long, decoder.create_cache())

    exact_max = rng.integers(0, cfg.vocab_size, size=(1, cfg.max_seq_len), dtype=np.int64)
    cache = decoder.create_cache()
    decoder.prefill(exact_max, cache)
    with pytest.raises(ValueError):
        decoder.decode_step(np.array([0], dtype=np.int64), cache)
