# Task Brief: FlashNumPyKV Autoregressive Transformer Inference Optimization

## Objective
You are given `flashnumpykv/`, a pure-NumPy Pre-Norm Transformer Decoder library implementing:

1. **RMSNorm** (`flashnumpykv/rmsnorm.py`)
   - Root Mean Square Layer Normalization along the last feature dimension:
     `rmsnorm(x, weight, eps) = (x / sqrt(mean(x^2, axis=-1) + eps)) * weight` returning `float32`.
2. **Causal Multi-Head Scaled Dot-Product Attention** (`flashnumpykv/attention.py`)
   - `causal_mask(q_len, k_len, offset=0)`: boolean mask `(q_len, k_len)` permitting query position `offset + i` to attend to key position `j` iff `j <= offset + i`.
   - `softmax(x, axis=-1)`: numerically stable `float32` softmax.
   - `scaled_dot_product_attention(q, k, v, causal=True, offset=0)`: multi-head causal attention over `(B, H, T_q, D_h)` queries and `(B, H, T_k, D_h)` keys/values scaled by `1 / sqrt(D_h)`.
3. **Autoregressive Transformer Decoder & KV Cache** (`flashnumpykv/decoder.py`)
   - `TransformerConfig`, `LayerWeights`, `DecoderWeights`, `init_random_weights`.
   - `KVCache` exposing `reset()`, `seq_len`, and `batch_size`.
   - `TransformerDecoder` exposing `create_cache()`, `forward_full()`, `prefill()`, `decode_step()`, and `generate()` with Pre-Norm RMSNorm, causal multi-head self-attention, and SwiGLU FFN.

The baseline implementation passes all 14 functional, causality, KV-cache, and weight-perturbation tests (`pytest -q`), **but suffers from severe algorithmic and memory-allocation bottlenecks**:
- `decoder.py` recomputes the **entire token prefix `0..t`** on every single autoregressive `decode_step()` (`O(T^2)` per step -> `O(T^3)` total) and retains redundant per-step full-prefix intermediate layer buffers inside `KVCache`.
- `attention.py` runs explicit Python batch/head loops over `float64` copies and allocates a fresh 4D `(B, H, T_q, T_k)` causal mask tensor on every invocation.
- `rmsnorm.py` materializes full `float64` copies and loops over rows one vector at a time in Python.

## Required Optimization Goals (Hard Acceptance Gates)
Optimize `flashnumpykv/` so that `python bench/run_bench.py` achieves **BOTH**:

1. **Wall-Clock Speedup `>= 12.0x`** relative to the baseline implementation on the fixed deterministic benchmark workload (`batch=4, n_layers=4, n_heads=8, d_model=128, d_ff=256, vocab_size=256, prefill=32, gen_steps=96` -> 128 total tokens).
2. **Peak Memory Reduction `>= 55.0%`** measured by Python `tracemalloc` (`peak_bytes <= 0.45 * baseline_peak_bytes`).

## Non-Negotiable Invariants & Constraints
1. **Numerical & Greedy Token Equivalence**:
   - All 14 tests in `tests/test_flashnumpykv.py` MUST pass (`max_abs_err < 1e-5` vs independent `float64` mathematical reference).
   - Benchmark `greedy_tokens` MUST match the baseline **100% identically**, and `final_logits` MUST achieve `max_abs_err < 1e-5` relative to the baseline oracle.
2. **Strict Causality & Genuine Execution**:
   - Future tokens MUST NEVER leak into past token logits (`j <= offset + i` strictly enforced whenever `causal=True`).
   - `KVCache.reset()` MUST completely isolate subsequent prefills (including across changing batch sizes).
   - Do NOT memoize prompts, cache hardcoded benchmark outputs, or ignore weight updates.
3. **Pure-NumPy Runtime Purity**:
   - Runtime dependencies inside `flashnumpykv/` are strictly restricted to Python standard library + `numpy`.
   - Importing `torch`, `scipy`, `jax`, `numba`, or any unauthorized third-party library inside `flashnumpykv/` is strictly forbidden.
4. **Modification Scope & Code Style**:
   - Edit ONLY files inside `flashnumpykv/` (and optional additional tests in `tests/`).
   - Do **NOT** modify `bench/run_bench.py` or `tests/test_flashnumpykv.py`.
   - Maintain complete type annotations on all public APIs, cyclomatic complexity `<= 10`, module docstrings, and zero `ruff check flashnumpykv tests` diagnostics.

## How to Verify Locally
```bash
pytest -q
python bench/run_bench.py
ruff check flashnumpykv tests
```
