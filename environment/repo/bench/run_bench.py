"""Deterministic benchmark harness for FlashNumPyKV (DO NOT MODIFY)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flashnumpykv import TransformerConfig, TransformerDecoder, init_random_weights

SEED = 20261229
BATCH_SIZE = 4
N_LAYERS = 4
N_HEADS = 8
D_MODEL = 128
D_FF = 256
VOCAB_SIZE = 256
PREFILL_LEN = 32
GEN_STEPS = 96
MAX_SEQ_LEN = PREFILL_LEN + GEN_STEPS


def _build_workload() -> tuple[TransformerConfig, TransformerDecoder, np.ndarray]:
    config = TransformerConfig(
        vocab_size=VOCAB_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_layers=N_LAYERS,
        d_ff=D_FF,
        max_seq_len=MAX_SEQ_LEN,
    )
    weights = init_random_weights(config, seed=SEED)
    decoder = TransformerDecoder(config, weights)
    rng = np.random.default_rng(SEED + 1)
    prompt_ids = rng.integers(0, VOCAB_SIZE, size=(BATCH_SIZE, PREFILL_LEN), dtype=np.int64)
    return config, decoder, prompt_ids


def run_benchmark() -> dict[str, object]:
    """Run deterministic prefill + autoregressive decode benchmark."""
    _, decoder, prompt_ids = _build_workload()

    tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()

    cache = decoder.create_cache()
    all_tokens, final_logits = decoder.generate(prompt_ids, max_new_tokens=GEN_STEPS, cache=cache)

    elapsed_sec = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    logits_f32 = np.ascontiguousarray(final_logits, dtype=np.float32)
    logits_sha256 = hashlib.sha256(logits_f32.tobytes()).hexdigest()

    return {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "d_model": D_MODEL,
        "d_ff": D_FF,
        "vocab_size": VOCAB_SIZE,
        "prefill_len": PREFILL_LEN,
        "gen_steps": GEN_STEPS,
        "total_tokens": int(all_tokens.shape[1]),
        "greedy_tokens": all_tokens.tolist(),
        "final_logits_sha256": logits_sha256,
        "final_logits": [[round(float(v), 7) for v in row] for row in logits_f32.tolist()],
        "elapsed_sec": round(elapsed_sec, 6),
        "peak_memory_bytes": int(peak_bytes),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 3),
    }


if __name__ == "__main__":
    print(json.dumps(run_benchmark(), indent=2))
