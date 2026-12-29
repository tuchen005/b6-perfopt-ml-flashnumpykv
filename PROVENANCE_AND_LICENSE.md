# Provenance, Rights & Licensing Statement

## 1. Original Authorship & Traceability
Every component in this Harbor-structured repository (`b6-perfopt-ml-flashnumpykv`, ClawHunt Order `#22668` — *B6 Performance Optimization · 机器学习框架 · 专家 · #13655*) was **100% originally authored** for this benchmark deliverable:

- **Task Specification (`instruction.md`, `task.toml`)**: Original expert machine-learning framework inference optimization brief and Harbor manifest.
- **Reproducible Environment & Baseline Repository (`environment/`)**: Original pure-NumPy Pre-Norm Transformer Decoder (`flashnumpykv/` implementing RMSNorm, multi-head causal scaled dot-product attention, SwiGLU FFN, and `KVCache` interface), deterministic synthetic benchmark harness (`bench/run_bench.py`), and 14 numerical-parity, causality, KV-cache lifecycle, and weight-perturbation tests (`tests/test_flashnumpykv.py`).
- **Reference Solution (`solution/solve.sh`, `solution/reference.patch`)**: Original minimal unified diff patch implementing pre-allocated `O(T)` KV caching, vectorized batched BLAS multi-head attention with cached causal masks, and vectorized in-place RMSNorm, achieving `>= 12.0x` wall-clock speedup and `>= 55.0%` peak `tracemalloc` memory reduction while preserving `< 1e-5` float32 logit equivalence and 100% exact greedy token outputs.
- **Executable 4-Axis Rubric & Blocking Criteria (`rubric/`, `tests/`)**: Original 16-check executable rubric covering Code Quality, Test Quality, Modification Scope, and Code Style plus 4 Blocking Criteria auto-fail gates and 2 adversarial negative-mutant verification checks.

## 2. Explicit AI Training, Evaluation & Modification Grant
All original files in this repository are released under the **MIT License** (see `LICENSE`). The author explicitly grants perpetual, irrevocable, worldwide, royalty-free permission to use, copy, modify, rewrite, and distribute any part of this repository for:

1. **AI Model Training** (pre-training, SFT, RL, reward modeling, and synthetic data generation).
2. **AI Model Evaluation & Benchmarking**.
3. **Derivative Modification & Rewriting**.

## 3. Permissive Open-Source Dependencies
| Package | Purpose | License |
|---|---|---|
| `numpy` | Pure-NumPy BLAS-backed tensor computation | BSD-3-Clause |
| `pytest` | Deterministic unit, causality & parity test runner | MIT |
| `ruff` | Code style & lint enforcement | MIT |
| Python Standard Library (`ast`, `dataclasses`, `functools`, `hashlib`, `math`, `tracemalloc`) | Core math, AST & memory auditing | PSF-2.0 |

Zero proprietary ML runtimes (including `torch`, `tensorflow`, `jax`, or CUDA extensions), zero external network calls, zero proprietary weights or user datasets, and zero PII are included. Verified by `python tests/check_license.py` (`0` secret hits, `0` disallowed licenses).
