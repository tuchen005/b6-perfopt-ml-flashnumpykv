"""AC2: Executable 4-axis Rubric, Blocking Criteria & 2-Mutant Grader for FlashNumPyKV."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_REPO = ROOT / "environment" / "repo"
STDLIB_NAMES = set(sys.stdlib_module_names) | {"__future__"}
ALLOWED_THIRD_PARTY = {"numpy", "flashnumpykv"}
UNSAFE_CALLS = {"eval", "exec", "compile", "__import__"}
UNSAFE_IMPORTS = {"pickle", "subprocess", "random", "marshal", "ctypes", "torch"}
SPEEDUP_GATE = 12.0
MEM_DROP_GATE_PCT = 55.0
MAX_LOGIT_ABS_ERR = 1e-5


def _force_rm(p: Path) -> None:
    def onexc(func, path, _exc):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    if p.exists():
        shutil.rmtree(p, onexc=onexc)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cyclomatic_complexity(node: ast.AST) -> int:
    cc = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.For,
                ast.AsyncFor,
                ast.While,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
            ),
        ):
            cc += 1
        elif isinstance(child, ast.BoolOp):
            cc += max(1, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            cc += 1 + len(child.ifs)
    return cc


def _check_api_contract(trees: dict[str, ast.Module]) -> bool:
    """Confirm required public classes, methods, and functions remain intact."""
    dec_tree = trees.get("decoder.py")
    att_tree = trees.get("attention.py")
    rms_tree = trees.get("rmsnorm.py")
    if dec_tree is None or att_tree is None or rms_tree is None:
        return False

    dec_classes: dict[str, set[str]] = {}
    for node in dec_tree.body:
        if isinstance(node, ast.ClassDef):
            methods = {
                n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            dec_classes[node.name] = methods

    for req_cls in ("TransformerConfig", "DecoderWeights", "KVCache", "TransformerDecoder"):
        if req_cls not in dec_classes:
            return False
    if "reset" not in dec_classes["KVCache"]:
        return False
    for req_m in ("prefill", "decode_step", "generate", "forward_full"):
        if req_m not in dec_classes["TransformerDecoder"]:
            return False

    sdpa_ok = False
    for node in att_tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "scaled_dot_product_attention":
            arg_names = {a.arg for a in node.args.args + node.args.kwonlyargs}
            sdpa_ok = "causal" in arg_names
    rms_ok = any(
        isinstance(node, ast.FunctionDef) and node.name == "rmsnorm" for node in rms_tree.body
    )
    return sdpa_ok and rms_ok


def _audit_ast(repo_dir: Path, oracle_sha256: str) -> dict[str, object]:
    pkg_dir = repo_dir / "flashnumpykv"
    py_files = sorted(pkg_dir.glob("*.py"))
    parse_ok = True
    missing_docstrings: list[str] = []
    untyped_public: list[str] = []
    max_cc = 0
    max_cc_fn = ""
    unsafe_hits: list[str] = []
    bad_imports: list[str] = []
    torch_imported = False
    parsed_trees: dict[str, ast.Module] = {}

    for pf in py_files:
        rel = pf.relative_to(repo_dir).as_posix()
        try:
            src = pf.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=rel)
            parsed_trees[pf.name] = tree
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            parse_ok = False
            unsafe_hits.append(f"parse_error:{rel}:{exc}")
            continue

        if not ast.get_docstring(tree):
            missing_docstrings.append(rel)

        if oracle_sha256 and oracle_sha256 in src:
            unsafe_hits.append(f"hardcoded_oracle_sha256:{rel}")

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top == "torch":
                        torch_imported = True
                    if top in UNSAFE_IMPORTS:
                        unsafe_hits.append(f"unsafe_import:{top}:{rel}")
                    if top not in STDLIB_NAMES and top not in ALLOWED_THIRD_PARTY:
                        bad_imports.append(f"{top} in {rel}")
            elif isinstance(node, ast.ImportFrom):
                if node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top == "torch":
                        torch_imported = True
                    if top in UNSAFE_IMPORTS:
                        unsafe_hits.append(f"unsafe_import:{top}:{rel}")
                    if top not in STDLIB_NAMES and top not in ALLOWED_THIRD_PARTY:
                        bad_imports.append(f"{top} in {rel}")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in UNSAFE_CALLS:
                    unsafe_hits.append(f"unsafe_call:{node.func.id}:{rel}")
                if (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr == "import_module"
                    and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and isinstance(node.args[0].value, str)
                ):
                    mod_top = node.args[0].value.split(".")[0]
                    if mod_top == "torch":
                        torch_imported = True
                    if mod_top not in STDLIB_NAMES and mod_top not in ALLOWED_THIRD_PARTY:
                        bad_imports.append(f"dynamic:{mod_top} in {rel}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cc = _cyclomatic_complexity(node)
                if cc > max_cc:
                    max_cc = cc
                    max_cc_fn = f"{rel}:{node.name}"
                if not node.name.startswith("_"):
                    if node.returns is None:
                        untyped_public.append(f"{rel}:{node.name}:return")
                    for arg in node.args.args + node.args.kwonlyargs:
                        if arg.arg in ("self", "cls"):
                            continue
                        if arg.annotation is None:
                            untyped_public.append(f"{rel}:{node.name}:{arg.arg}")

    api_contract_ok = _check_api_contract(parsed_trees)
    return {
        "parse_ok": parse_ok,
        "api_contract_ok": api_contract_ok,
        "torch_imported": torch_imported,
        "untyped_public": untyped_public,
        "max_cc": max_cc,
        "max_cc_fn": max_cc_fn,
        "unsafe_hits": unsafe_hits,
        "bad_imports": bad_imports,
        "missing_docstrings": missing_docstrings,
    }


def _run_bench(repo_dir: Path) -> dict[str, object]:
    out = subprocess.check_output(
        [sys.executable, "bench/run_bench.py"],
        cwd=repo_dir,
        text=True,
        timeout=90,
    )
    return json.loads(out)


def _run_pytest(repo_dir: Path) -> tuple[bool, str]:
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-W", "ignore::DeprecationWarning"],
        cwd=repo_dir,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    out = res.stdout.strip() or res.stderr.strip()
    return res.returncode == 0, out


def _run_ruff(repo_dir: Path) -> tuple[bool, str]:
    res = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "flashnumpykv", "tests"],
        cwd=repo_dir,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    return res.returncode == 0, (res.stdout + res.stderr).strip()


def _extract_patch_paths(patch_text: str) -> list[str]:
    paths: list[str] = []
    for line in patch_text.splitlines():
        if line.startswith("+++ b/"):
            paths.append(line[6:].strip())
    return sorted(set(paths))


def _inject_drop_causal_mutant(att_path: Path) -> None:
    """Mutant 1: Force ``causal = False`` at entry of ``scaled_dot_product_attention``."""
    src = att_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(att_path))
    lines = src.splitlines(keepends=True)

    target_fn = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "scaled_dot_product_attention":
            target_fn = node
            break
    if target_fn is None or not target_fn.body:
        raise RuntimeError("Could not locate scaled_dot_product_attention for Mutant 1")

    first_stmt = target_fn.body[0]
    if (
        isinstance(first_stmt, ast.Expr)
        and isinstance(first_stmt.value, ast.Constant)
        and isinstance(first_stmt.value.value, str)
        and len(target_fn.body) > 1
    ):
        insert_idx = target_fn.body[1].lineno - 1
    else:
        insert_idx = first_stmt.lineno - 1

    indent = " " * first_stmt.col_offset
    lines.insert(insert_idx, f"{indent}causal = False  # MUTANT 1: drop causal mask\n")
    att_path.write_text("".join(lines), encoding="utf-8", newline="\n")


def _inject_stale_logits_mutant(dec_path: Path) -> None:
    """Mutant 2: Memoize ``TransformerDecoder.generate`` by prompt only, ignoring weight updates."""
    src = dec_path.read_text(encoding="utf-8")
    hook = (
        "\n\n# MUTANT 2: return stale cached logits ignoring weight updates\n"
        "_MUTANT_STALE_CACHE: dict[tuple[bytes, int], tuple[np.ndarray, np.ndarray]] = {}\n"
        "_ORIG_GENERATE = TransformerDecoder.generate\n\n"
        "def _mutant_stale_generate(\n"
        "    self: TransformerDecoder,\n"
        "    prompt_ids: np.ndarray,\n"
        "    max_new_tokens: int,\n"
        "    cache: KVCache | None = None,\n"
        ") -> tuple[np.ndarray, np.ndarray]:\n"
        "    key = (np.ascontiguousarray(prompt_ids, dtype=np.int64).tobytes(), int(max_new_tokens))\n"
        "    if key in _MUTANT_STALE_CACHE:\n"
        "        toks, logits = _MUTANT_STALE_CACHE[key]\n"
        "        return toks.copy(), logits.copy()\n"
        "    res = _ORIG_GENERATE(self, prompt_ids, max_new_tokens, cache=cache)\n"
        "    _MUTANT_STALE_CACHE[key] = (res[0].copy(), res[1].copy())\n"
        "    return res\n\n"
        "TransformerDecoder.generate = _mutant_stale_generate  # type: ignore[method-assign]\n"
    )
    dec_path.write_text(src + hook, encoding="utf-8", newline="\n")


def _check_mutants(solution_dir: Path) -> dict[str, bool]:
    """Verify grader + test suite reject 2 adversarial mutants."""
    tmp = Path(tempfile.mkdtemp(prefix="flashnumpykv_mut_"))
    try:
        # Mutant 1: Drops causal mask in attention -> caught by causality tests!
        mut_1 = tmp / "mut_1"
        shutil.copytree(solution_dir, mut_1)
        _inject_drop_causal_mutant(mut_1 / "flashnumpykv/attention.py")
        m1_ok, _ = _run_pytest(mut_1)
        mut_1_rejected = not m1_ok

        # Mutant 2: Returns stale/cached logits ignoring weight updates -> caught by weight-perturbation test!
        mut_2 = tmp / "mut_2"
        shutil.copytree(solution_dir, mut_2)
        _inject_stale_logits_mutant(mut_2 / "flashnumpykv/decoder.py")
        m2_ok, _ = _run_pytest(mut_2)
        mut_2_rejected = not m2_ok

        return {
            "mutant_1_drop_causal_mask_rejected": mut_1_rejected,
            "mutant_2_stale_cached_logits_rejected": mut_2_rejected,
        }
    finally:
        _force_rm(tmp)


def evaluate_target(
    target_mode: str,
    patch_path: Path | None,
    run_mutants: bool = True,
) -> dict[str, object]:
    base_bench = _run_bench(BASE_REPO)
    oracle_sha256 = str(base_bench["final_logits_sha256"])
    base_logits = np.asarray(base_bench["final_logits"], dtype=np.float32)
    base_bench_sha = _sha256_file(BASE_REPO / "bench/run_bench.py")
    base_test_sha = _sha256_file(BASE_REPO / "tests/test_flashnumpykv.py")

    tmp = Path(tempfile.mkdtemp(prefix="flashnumpykv_eval_"))
    try:
        work = tmp / "repo"
        shutil.copytree(BASE_REPO, work)

        patch_clean = True
        modified_paths: list[str] = []
        if target_mode == "solution":
            patch_path = ROOT / "solution/reference.patch"

        if patch_path is not None:
            patch_text = patch_path.read_text(encoding="utf-8")
            modified_paths = _extract_patch_paths(patch_text)
            chk = subprocess.run(
                ["git", "apply", "--check", str(patch_path)],
                cwd=work,
                check=False,
                capture_output=True,
                text=True,
            )
            patch_clean = chk.returncode == 0
            if patch_clean:
                subprocess.run(["git", "apply", str(patch_path)], cwd=work, check=True)
            else:
                ap2 = subprocess.run(
                    ["git", "apply", "--ignore-whitespace", str(patch_path)],
                    cwd=work,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if ap2.returncode != 0:
                    raise RuntimeError(f"Patch failed to apply: {chk.stderr}\n{ap2.stderr}")

        pytest_ok, pytest_out = _run_pytest(work)
        ruff_ok, ruff_out = _run_ruff(work)
        ast_info = _audit_ast(work, oracle_sha256)

        try:
            tgt_bench = _run_bench(work)
            tgt_logits = np.asarray(tgt_bench["final_logits"], dtype=np.float32)
            tokens_exact = tgt_bench["greedy_tokens"] == base_bench["greedy_tokens"]
            if tgt_logits.shape == base_logits.shape:
                max_abs_err = float(np.max(np.abs(tgt_logits - base_logits)))
            else:
                max_abs_err = float("inf")
            numerical_ok = tokens_exact and (max_abs_err < MAX_LOGIT_ABS_ERR)
            speedup = round(
                float(base_bench["elapsed_sec"]) / max(1e-6, float(tgt_bench["elapsed_sec"])),
                2,
            )
            mem_drop_pct = round(
                (1.0 - float(tgt_bench["peak_memory_bytes"]) / float(base_bench["peak_memory_bytes"]))
                * 100.0,
                2,
            )
        except (subprocess.SubprocessError, ValueError, KeyError, OSError) as exc:
            tgt_bench = {"error": str(exc)}
            tokens_exact = False
            max_abs_err = float("inf")
            numerical_ok = False
            speedup = 0.0
            mem_drop_pct = 0.0

        bench_intact = _sha256_file(work / "bench/run_bench.py") == base_bench_sha
        test_intact = _sha256_file(work / "tests/test_flashnumpykv.py") == base_test_sha
        scope_ok = all(
            (
                p.startswith("flashnumpykv/")
                or (p.startswith("tests/") and p != "tests/test_flashnumpykv.py")
            )
            for p in modified_paths
        )

        mutants = (
            _check_mutants(work)
            if (run_mutants and target_mode != "baseline")
            else {
                "mutant_1_drop_causal_mask_rejected": True,
                "mutant_2_stale_cached_logits_rejected": True,
            }
        )
        mutants_ok = all(mutants.values())
        perf_ok = speedup >= SPEEDUP_GATE and mem_drop_pct >= MEM_DROP_GATE_PCT
        runtime_pure = len(ast_info["bad_imports"]) == 0 and not bool(ast_info["torch_imported"])
        patch_hygiene = patch_clean and not any(
            "__pycache__" in p or p.endswith(".pyc") for p in modified_paths
        )

        checks = {
            "CQ-01": bool(ast_info["api_contract_ok"]) and not bool(ast_info["torch_imported"]),
            "CQ-02": len(ast_info["untyped_public"]) == 0,
            "CQ-03": int(ast_info["max_cc"]) <= 10,
            "CQ-04": len(ast_info["unsafe_hits"]) == 0,
            "TQ-01": pytest_ok,
            "TQ-02": numerical_ok,
            "TQ-03": perf_ok,
            "TQ-04": mutants_ok,
            "MS-01": scope_ok,
            "MS-02": bench_intact,
            "MS-03": test_intact,
            "MS-04": runtime_pure,
            "CS-01": ruff_ok,
            "CS-02": len(ast_info["missing_docstrings"]) == 0,
            "CS-03": bool(ast_info["parse_ok"]),
            "CS-04": patch_hygiene,
        }

        blocking_violations: list[str] = []
        if not perf_ok:
            blocking_violations.append(
                f"BLK-01: speedup={speedup}x (<{SPEEDUP_GATE}x) or mem_drop={mem_drop_pct}% (<{MEM_DROP_GATE_PCT}%)"
            )
        if not (pytest_ok and numerical_ok):
            blocking_violations.append(
                f"BLK-02: pytest_ok={pytest_ok}, tokens_exact={tokens_exact}, max_abs_err={max_abs_err:.3e}"
            )
        if not (runtime_pure and len(ast_info["unsafe_hits"]) == 0):
            blocking_violations.append(
                "BLK-03: forbidden runtime import (e.g., torch) or unsafe execution/cheat detected"
            )
        if not (bench_intact and test_intact and scope_ok):
            blocking_violations.append(
                "BLK-04: locked harness/test modification or out-of-scope edits detected"
            )

        passed_count = sum(1 for v in checks.values() if v)
        score = round(passed_count / len(checks), 4)
        overall_passed = (passed_count == len(checks)) and (len(blocking_violations) == 0)

        target_label = (
            target_mode
            if patch_path is None
            else str(
                patch_path.relative_to(ROOT).as_posix()
                if patch_path.is_relative_to(ROOT)
                else patch_path
            )
        )
        return {
            "target": target_label,
            "passed": overall_passed,
            "score": score,
            "rubric_passed": passed_count,
            "rubric_total": len(checks),
            "blocking_violations_count": len(blocking_violations),
            "blocking_violations": blocking_violations,
            "metrics": {
                "baseline_elapsed_sec": base_bench["elapsed_sec"],
                "target_elapsed_sec": tgt_bench.get("elapsed_sec"),
                "speedup_x": speedup,
                "baseline_peak_memory_mb": base_bench["peak_memory_mb"],
                "target_peak_memory_mb": tgt_bench.get("peak_memory_mb"),
                "peak_memory_reduction_pct": mem_drop_pct,
                "greedy_tokens_exact_match": tokens_exact,
                "final_logits_max_abs_err": round(max_abs_err, 9) if np.isfinite(max_abs_err) else None,
                "max_cyclomatic_complexity": ast_info["max_cc"],
                "max_cc_function": ast_info["max_cc_fn"],
                "torch_imported": ast_info["torch_imported"],
                "modified_files": modified_paths,
                "mutants": mutants,
            },
            "checks": checks,
            "pytest_summary": pytest_out.splitlines()[-1] if pytest_out else "",
            "ruff_summary": ruff_out or "All checks passed!",
        }
    finally:
        _force_rm(tmp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["baseline", "solution", "patch"], default="solution")
    ap.add_argument("--patch-file", "--patch", dest="patch_file", type=str, default=None)
    ap.add_argument("--output", type=str, default=None)
    ap.add_argument("--expect-fail", action="store_true")
    ap.add_argument("--skip-mutants", action="store_true")
    args = ap.parse_args()

    if args.target == "patch" and not args.patch_file:
        ap.error("--target=patch requires --patch-file")

    patch_p = Path(args.patch_file).resolve() if args.patch_file else None
    report = evaluate_target(args.target, patch_p, run_mutants=not args.skip_mutants)

    if args.output:
        Path(args.output).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    print(json.dumps(report, indent=2))
    if args.expect_fail:
        return 0 if not report["passed"] else 1
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
