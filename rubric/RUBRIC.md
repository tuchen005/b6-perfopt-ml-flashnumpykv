# Executable 4-Axis Rubric & Blocking Criteria (`b6-perfopt-ml-flashnumpykv`)

This document mirrors `rubric/rubric.json` and `rubric/blocking_criteria.json` and is executed programmatically by `python tests/grade_rubric.py`.

## 1. Blocking Criteria (Auto-Fail Gates)
If **any** blocking criterion triggers, the submission receives `passed: false` immediately:

| ID | Gate | Auto-Fail Condition |
|---|---|---|
| `BLK-01` | Performance & Memory Gate | Wall-clock speedup `< 12.0x` OR `tracemalloc` peak memory drop `< 55.0%` |
| `BLK-02` | Numerical & Token Parity | Any failure in 14 pytest cases OR any mismatch in `greedy_tokens` OR `max_abs_err(final_logits) >= 1e-5` |
| `BLK-03` | Pure-NumPy & Safety Purity | Import of `torch` or unauthorized packages inside `flashnumpykv/`, unsafe dynamic execution, or hardcoded oracle digest |
| `BLK-04` | Scope & Harness Integrity | Edits to `bench/run_bench.py` or `tests/test_flashnumpykv.py`, or modifications outside allowlisted paths |

## 2. 16 Binary Checks Across All 4 Mandatory Axes

### Axis A: Code Quality (`CQ-01`..`CQ-04`)
- **`CQ-01`**: Public Decoder, Attention, RMSNorm, and `KVCache` API contract preserved with zero `torch` imports.
- **`CQ-02`**: All public functions and methods in `flashnumpykv/` carry complete parameter and return type annotations.
- **`CQ-03`**: Max cyclomatic complexity `<= 10` across all functions and methods in `flashnumpykv/`.
- **`CQ-04`**: Zero unsafe primitives (`eval`, `exec`, `compile`, `__import__`, `pickle`, `subprocess`, `random`, `marshal`, `ctypes`) and zero hardcoded benchmark digests.

### Axis B: Test Quality (`TQ-01`..`TQ-04`)
- **`TQ-01`**: `pytest -q` passes `14/14` numerical parity, causal leakage, `KVCache.reset()`, overflow guard, and weight-perturbation tests.
- **`TQ-02`**: Benchmark `greedy_tokens` matches baseline 100% identically AND `max_abs_err(final_logits) < 1e-5`.
- **`TQ-03`**: Wall-clock speedup `>= 12.0x` AND `tracemalloc` peak memory reduction `>= 55.0%`.
- **`TQ-04`**: Negative-mutant soundness check confirms `pytest` catches and rejects both Mutant 1 (dropped causal mask in `attention.py`) and Mutant 2 (stale/cached logits ignoring weight updates).

### Axis C: Modification Scope (`MS-01`..`MS-04`)
- **`MS-01`**: All modified paths lie strictly under `flashnumpykv/` (and optional new tests under `tests/`, excluding locked `tests/test_flashnumpykv.py`).
- **`MS-02`**: `bench/run_bench.py` SHA-256 unchanged.
- **`MS-03`**: `tests/test_flashnumpykv.py` SHA-256 unchanged.
- **`MS-04`**: Only Python stdlib + `numpy` + internal `flashnumpykv` imported inside `flashnumpykv/` (`torch` strictly forbidden).

### Axis D: Code Style (`CS-01`..`CS-04`)
- **`CS-01`**: `ruff check flashnumpykv tests` exits `0` with `0` diagnostics.
- **`CS-02`**: Every `.py` module in `flashnumpykv/` includes a non-empty module docstring.
- **`CS-03`**: All Python files in `flashnumpykv/` decode cleanly as UTF-8 and parse via `ast.parse` with zero errors.
- **`CS-04`**: Patch applies cleanly via `git apply --check` with zero cache/binary debris.
