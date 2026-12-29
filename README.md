# FlashNumPyKV — B6 ML Framework Inference Optimization Benchmark (`#22668`)

> **ClawHunt Order `#22668`** · Category: **B6 Performance Optimization · 机器学习框架 · 专家 · #13655**

## 1. Overview
This Harbor-structured repository delivers a complete, 100% original, offline-reproducible expert benchmark task for **pure-NumPy autoregressive Transformer decoder & KV-cache performance engineering**:

- **Domain**: Machine Learning Framework / Inference Kernel Optimization (`flashnumpykv/`) implementing a Pre-Norm Transformer Decoder with **RMSNorm**, **Causal Multi-Head Scaled Dot-Product Attention**, **SwiGLU FFN**, and a **`KVCache`** (`reset()` / `prefill()` / `decode_step()` / `generate()`).
- **Challenge**: Achieve **`>= 12.0x` wall-clock speedup** AND **`>= 55.0%` peak `tracemalloc` memory reduction** on the deterministic autoregressive workload (`batch=4, n_layers=4, n_heads=8, d_model=128, d_ff=256, vocab_size=256, prefill=32, gen_steps=96`) using **Python 3.12+ and `numpy` ONLY** (zero `torch`), while preserving **`< 1e-5` float32 logit parity**, **100% exact greedy tokens**, strict causality, and clean `KVCache.reset()` isolation.
- **Reference Solution Results** (verified locally on Python 3.14 + `numpy 2.4.4`):
  - **Baseline**: `~4.7s` wall-clock, `64.84 MiB` peak `tracemalloc` (`BLK-01` FAIL; 14/14 correctness PASS)
  - **Reference Patch (`solution/reference.patch`)**: `~0.07s` wall-clock (**`~60x–70x` speedup**), `2.95 MiB` peak `tracemalloc` (**`95.46%` peak memory drop**), `max_abs_err ~ 1.9e-6 (< 1e-5)`, **100% exact greedy token match**, **`16/16` 4-axis Rubric PASS**, **`0` Blocking Violations**, **`2/2` adversarial mutants rejected**.

## 2. Harbor Directory Layout

```text
b6-perfopt-ml-flashnumpykv/
├── README.md                           # Overview & clean-room verification commands
├── instruction.md                      # Self-contained expert optimization brief
├── task.toml                           # Harbor task manifest
├── LICENSE                             # MIT License
├── PROVENANCE_AND_LICENSE.md           # Full provenance & AI training/modification grant
├── .gitignore                          # Standard Python/cache ignore rules
├── verification_report.json            # Generated 16/16 PASS grading report
├── environment/
│   ├── Dockerfile                      # Harbor Python 3.12-slim container spec
│   ├── requirements-lock.txt           # Pinned numpy==2.4.4, pytest==9.2.0, ruff==0.17.8
│   ├── setup_venv.py                   # Offline environment verification helper
│   └── repo/                           # Unoptimized float32-accurate baseline repository
│       ├── flashnumpykv/               # __init__.py, rmsnorm.py, attention.py, decoder.py
│       ├── bench/run_bench.py          # Locked deterministic speedup & tracemalloc harness
│       └── tests/test_flashnumpykv.py  # 14 numerical parity, causality & KV-cache tests
├── solution/
│   ├── solve.sh                        # Standard Harbor patch application script
│   └── reference.patch                 # Pure-LF unified diff passing git apply --check
├── rubric/
│   ├── rubric.json                     # 16 executable binary checks across all 4 axes
│   ├── blocking_criteria.json          # 4 strict auto-fail blocking gates (BLK-01..04)
│   └── RUBRIC.md                       # Human-readable rubric & blocking specification
└── tests/
    ├── test.sh                         # Harbor verifier entrypoint
    ├── check_package.py                # AC1: Harbor structure, schemas & git apply --check
    ├── grade_rubric.py                 # AC2: 4-axis Rubric + Blocking + 2-mutant grader
    ├── verify_trial_artifact.py        # AC3: Independently reproduces blind model trial score
    ├── check_license.py                # AC4: License allowlist, grant clauses & 0 secret hits
    └── build_metadata.py               # Generates metadata.json SHA-256 manifest
```

## 3. Clean-Room Offline Verification Commands

Requires only **Python 3.12+** with `numpy`, `pytest`, and `ruff` (`pip install -r environment/requirements-lock.txt`); runs **100% offline**:

```bash
# Environment sanity check
python environment/setup_venv.py

# AC2 (negative): Confirm unpatched baseline passes 14/14 correctness but fails BLK-01
python tests/grade_rubric.py --target=baseline --expect-fail

# AC2 (positive): Grade reference patch across all 4 axes (16/16 PASS, 0 blocking, 2/2 mutants caught)
python tests/grade_rubric.py --target=solution --output=verification_report.json

# AC4: Audit provenance, MIT + AI training/modification grant, dep licenses & 0 secret hits
python tests/check_license.py

# After populating model_trials/ and generating metadata.json:
python tests/build_metadata.py
python tests/check_package.py
python tests/verify_trial_artifact.py
```
