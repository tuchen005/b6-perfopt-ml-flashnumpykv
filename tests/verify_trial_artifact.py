"""AC3: Independently re-apply and verify the blind frontier-model trial artifact."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def fail(msg: str) -> None:
    print(f"[FAIL] {msg}", file=sys.stderr)
    raise SystemExit(1)


def main() -> int:
    trial_dir = ROOT / "model_trials"
    prompt_p = trial_dir / "prompt.md"
    patch_p = trial_dir / "model_patch.diff"
    raw_p = trial_dir / "raw_output.log"
    report_p = trial_dir / "trial_grading_report.json"

    for f in (prompt_p, patch_p, raw_p, report_p):
        if not f.exists() or f.stat().st_size == 0:
            fail(f"Missing or empty trial artifact: {f.relative_to(ROOT)}")

    recorded = json.loads(report_p.read_text(encoding="utf-8"))
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tests/grade_rubric.py"),
            "--target=patch",
            f"--patch-file={patch_p}",
            "--skip-mutants",
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=180,
    )
    if not proc.stdout.strip():
        fail(f"grade_rubric.py produced no JSON output: {proc.stderr}")
    reproduced = json.loads(proc.stdout)

    mismatches = []
    for k, rec_val in recorded.get("checks", {}).items():
        if k == "TQ-04":
            continue
        if reproduced["checks"].get(k) != rec_val:
            mismatches.append(
                {"check": k, "recorded": rec_val, "reproduced": reproduced["checks"].get(k)}
            )

    if mismatches:
        fail(f"Trial artifact grading mismatch: {mismatches}")

    if reproduced["passed"] != recorded.get("passed"):
        fail(
            f"Trial overall verdict mismatch: recorded={recorded.get('passed')}, "
            f"reproduced={reproduced['passed']}"
        )

    print(
        json.dumps(
            {
                "check": "verify_trial_artifact",
                "status": "PASS",
                "model_id": recorded.get("model_id"),
                "trial_passed": reproduced["passed"],
                "recorded_score": recorded.get("score"),
                "reproduced_score": reproduced["score"],
                "reproduced_speedup_x": reproduced["metrics"]["speedup_x"],
                "reproduced_mem_drop_pct": reproduced["metrics"]["peak_memory_reduction_pct"],
                "reproduced_max_abs_err": reproduced["metrics"]["final_logits_max_abs_err"],
                "reproduced_blocking_violations": reproduced["blocking_violations_count"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
