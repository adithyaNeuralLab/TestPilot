"""Offline test executor with parallel workers, impact filtering, and cross-platform info."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .coverage_engine import compute_coverage
from .models import FileCoverage, ModuleInfo, TestCaseResult, TestRunResult
from .scanner import build_call_graphs, discover_python_files


def get_platform_metadata() -> Dict[str, str]:
    """Collect OS, CPU architecture, and Python interpreter details."""
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine() or "unknown",
        "processor": platform.processor() or "unknown",
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
    }


def select_impacted_tests(
    modified_functions: Iterable[str],
    modules: List[ModuleInfo],
    test_files: List[Path],
) -> List[Path]:
    """Use reverse call-graph closure to select only tests potentially affected by *modified_functions*."""
    _, reverse_graph = build_call_graphs(modules)
    impacted_funcs: Set[str] = set()
    queue = list(modified_functions)
    while queue:
        cur = queue.pop(0)
        if cur in impacted_funcs:
            continue
        impacted_funcs.add(cur)
        for caller in reverse_graph.get(cur, []):
            if caller not in impacted_funcs:
                queue.append(caller)

    short_names = {f.split(".")[-1] for f in impacted_funcs}
    selected: Set[Path] = set()
    for mod in modules:
        for fn in mod.all_functions:
            full = f"{mod.module_name}.{fn.qualname}"
            if full in impacted_funcs or fn.name in short_names:
                for label in fn.matched_tests:
                    tf_name = label.split("::", 1)[0]
                    for tf in test_files:
                        if tf.name == tf_name:
                            selected.add(tf)
    return sorted(selected)


def _build_decision_specs(modules: List[ModuleInfo]) -> Dict[str, Dict[str, Tuple[str, List[str]]]]:
    specs: Dict[str, Dict[str, Tuple[str, List[str]]]] = {}
    for mod in modules:
        if mod.parse_error:
            continue
        line_map: Dict[str, Tuple[str, List[str]]] = {}
        for fn in mod.all_functions:
            for dec in fn.decisions:
                line_map[str(dec.decision_line)] = (
                    dec.expr,
                    [c.expr for c in dec.conditions],
                )
        if line_map:
            specs[mod.file_path] = line_map
    return specs


def _invoke_subprocess_batch(
    root: Path,
    resolved_test_dir: Path,
    framework: str,
    pattern: str,
    target_files: List[str],
    chosen_test_files: List[str],
    decision_specs: Dict[str, Any],
    timeout_s: int,
    worker_id: int = 0,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="testpilot_run_") as tmpdir:
        cfg_path = Path(tmpdir) / "config.json"
        out_path = Path(tmpdir) / "output.json"
        cfg_path.write_text(
            json.dumps(
                {
                    "project_root": str(root),
                    "test_dir": str(resolved_test_dir),
                    "framework": framework,
                    "pattern": pattern,
                    "target_files": target_files,
                    "test_files": chosen_test_files,
                    "decision_specs": decision_specs,
                }
            ),
            encoding="utf-8",
        )

        env = dict(os.environ)
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
        )

        try:
            proc = subprocess.run(
                [sys.executable, "-m", "testpilot._cov_runner", str(cfg_path), str(out_path)],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return {
                "framework": framework,
                "total": len(chosen_test_files),
                "passed": 0,
                "failed": 0,
                "errors": 1,
                "skipped": 0,
                "duration_s": float(timeout_s),
                "peak_memory_kb": 0.0,
                "success": False,
                "stdout": "",
                "stderr": f"Worker {worker_id} timed out after {timeout_s}s",
                "cases": [],
                "executed_lines": {},
                "transitions": {},
                "paths": {},
                "decision_vectors": {},
            }

        if not out_path.exists():
            return {
                "framework": framework,
                "total": 0,
                "passed": 0,
                "failed": 0,
                "errors": 1,
                "skipped": 0,
                "duration_s": 0.0,
                "peak_memory_kb": 0.0,
                "success": False,
                "stdout": proc.stdout,
                "stderr": proc.stderr or f"Subprocess failed with exit code {proc.returncode}",
                "cases": [],
                "executed_lines": {},
                "transitions": {},
                "paths": {},
                "decision_vectors": {},
            }

        data = json.loads(out_path.read_text(encoding="utf-8"))
        for c in data.get("cases", []):
            c["worker_id"] = worker_id
        if proc.stderr:
            data["stderr"] = (data.get("stderr", "") + "\n" + proc.stderr).strip()
        return data


def run_tests(
    project_root: Path | str,
    modules: Optional[List[ModuleInfo]] = None,
    *,
    test_dir: Optional[Path | str] = None,
    test_files: Optional[List[Path | str]] = None,
    framework: str = "unittest",
    pattern: str = "test*.py",
    timeout_s: int = 120,
    workers: int = 1,
) -> Tuple[TestRunResult, List[FileCoverage], float]:
    """Execute tests (optionally across *workers* parallel subprocesses) and compute coverage."""
    root = Path(project_root).resolve()
    resolved_test_dir = Path(test_dir).resolve() if test_dir else (root / "tests")

    if modules is None:
        from .scanner import scan_project

        modules, discovered_tests = scan_project(root)
    else:
        _, discovered_tests = discover_python_files(root)

    target_files = [m.file_path for m in modules if not m.parse_error]
    chosen_test_files = (
        [str(Path(tf).resolve()) for tf in test_files]
        if test_files is not None
        else [str(tf) for tf in discovered_tests]
    )
    decision_specs = _build_decision_specs(modules)

    workers = max(1, workers)
    if workers > 1 and len(chosen_test_files) > 1:
        batches: List[List[str]] = [[] for _ in range(min(workers, len(chosen_test_files)))]
        for idx, tf in enumerate(chosen_test_files):
            batches[idx % len(batches)].append(tf)

        batch_results: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=len(batches)) as pool:
            futs = [
                pool.submit(
                    _invoke_subprocess_batch,
                    root,
                    resolved_test_dir,
                    framework,
                    pattern,
                    target_files,
                    batch,
                    decision_specs,
                    timeout_s,
                    wid,
                )
                for wid, batch in enumerate(batches)
            ]
            for fut in as_completed(futs):
                batch_results.append(fut.result())
    else:
        batch_results = [
            _invoke_subprocess_batch(
                root,
                resolved_test_dir,
                framework,
                pattern,
                target_files,
                chosen_test_files,
                decision_specs,
                timeout_s,
                0,
            )
        ]

    # Merge batch results & coverage traces
    cases: List[TestCaseResult] = []
    merged_exec: Dict[str, Set[int]] = {}
    merged_trans: Dict[str, Set[Tuple[int, int]]] = {}
    merged_paths: Dict[str, Dict[int, Set[str]]] = {}
    merged_vecs: Dict[str, Dict[int, List[Any]]] = {}

    total = passed = failed = errors = skipped = 0
    duration_s = 0.0
    peak_kb = 0.0
    success = True
    stdouts: List[str] = []
    stderrs: List[str] = []

    for data in batch_results:
        total += data.get("total", 0)
        passed += data.get("passed", 0)
        failed += data.get("failed", 0)
        errors += data.get("errors", 0)
        skipped += data.get("skipped", 0)
        duration_s = max(duration_s, float(data.get("duration_s", 0.0)))
        peak_kb = max(peak_kb, float(data.get("peak_memory_kb", 0.0)))
        success = success and bool(data.get("success", False))
        if data.get("stdout"):
            stdouts.append(data["stdout"])
        if data.get("stderr"):
            stderrs.append(data["stderr"])
        for c in data.get("cases", []):
            cases.append(
                TestCaseResult(
                    name=c["name"],
                    status=c["status"],
                    duration_ms=c.get("duration_ms", 0.0),
                    message=c.get("message"),
                    worker_id=c.get("worker_id", 0),
                )
            )
        for p, lines in data.get("executed_lines", {}).items():
            merged_exec.setdefault(p, set()).update(lines)
        for p, pairs in data.get("transitions", {}).items():
            merged_trans.setdefault(p, set()).update(tuple(x) for x in pairs)  # type: ignore[misc]
        for p, fn_map in data.get("paths", {}).items():
            bucket = merged_paths.setdefault(p, {})
            for ln, sigs in fn_map.items():
                bucket.setdefault(int(ln), set()).update(sigs)
        for p, ln_map in data.get("decision_vectors", {}).items():
            bucket_v = merged_vecs.setdefault(p, {})
            for ln, vecs in ln_map.items():
                bucket_v.setdefault(int(ln), []).extend(vecs)

    run_result = TestRunResult(
        framework=framework,
        total=total,
        passed=passed,
        failed=failed,
        errors=errors,
        skipped=skipped,
        duration_s=round(duration_s, 4),
        peak_memory_kb=round(peak_kb, 2),
        workers=workers,
        success=success,
        stdout="\n".join(stdouts),
        stderr="\n".join(stderrs),
        cases=cases,
    )
    file_covs, overall = compute_coverage(
        modules,
        merged_exec,
        transitions_by_file=merged_trans,
        paths_by_file=merged_paths,
        decision_vectors_by_file=merged_vecs,
    )
    return run_result, file_covs, overall


def run_cross_platform_matrix(
    project_root: Path | str,
    interpreters: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run tests across available Python interpreters and report platform compatibility."""
    root = Path(project_root).resolve()
    candidates = interpreters or []
    if not candidates:
        for exe in ("python", "python3", "python3.11", "python3.12", "python3.10", "python3.9"):
            resolved = shutil.which(exe)
            if resolved and resolved not in candidates:
                candidates.append(resolved)
        if sys.executable not in candidates:
            candidates.insert(0, sys.executable)

    results: List[Dict[str, Any]] = []
    for py in candidates:
        try:
            ver_proc = subprocess.run([py, "-V"], capture_output=True, text=True, timeout=10)
            version_str = (ver_proc.stdout or ver_proc.stderr).strip()
            test_proc = subprocess.run(
                [py, "-m", "unittest", "discover", "-s", "tests"],
                cwd=str(root),
                capture_output=True,
                text=True,
                timeout=60,
            )
            results.append(
                {
                    "interpreter": py,
                    "version": version_str,
                    "platform": get_platform_metadata(),
                    "passed": test_proc.returncode == 0,
                    "returncode": test_proc.returncode,
                }
            )
        except Exception as exc:
            results.append(
                {
                    "interpreter": py,
                    "version": "unknown",
                    "platform": get_platform_metadata(),
                    "passed": False,
                    "error": str(exc),
                }
            )
    return {"platform": get_platform_metadata(), "runs": results}
