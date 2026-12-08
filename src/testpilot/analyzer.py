"""Test quality analyzer, minimization, flaky detection, perf/concurrency, and failure AI-free intelligence."""

from __future__ import annotations

import ast
import hashlib
import os
import random
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .edge_cases import default_value_for_param
from .fuzz_and_property import _resolve_callable
from .models import (
    ConcurrencyIssue,
    FailureCluster,
    FlakyTestFinding,
    FunctionInfo,
    ModuleInfo,
    PerformanceResult,
    QualityIssue,
    RecommendationItem,
    TestRunResult,
)
from .runner import run_tests
from .scanner import build_call_graphs


def analyze_test_quality(test_files: List[Path]) -> List[QualityIssue]:
    """Inspect existing test files for weak assertions, duplicates, excessive mocks, and shared state."""
    issues: List[QualityIssue] = []
    seen_bodies: Dict[str, str] = {}

    for tf in test_files:
        try:
            tree = ast.parse(tf.read_text(encoding="utf-8"), filename=str(tf))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                assert_count = 0
                weak_count = 0
                mock_count = 0
                global_writes = 0

                for inner in ast.walk(node):
                    if isinstance(inner, ast.Assert):
                        assert_count += 1
                        src = ast.unparse(inner.test)
                        if src in {"True", "1 == 1"} or "is not None or" in src:
                            weak_count += 1
                    elif isinstance(inner, ast.Call):
                        name = ast.unparse(inner.func)
                        if any(a in name for a in ("assertEqual", "assertTrue", "assertFalse", "assertIn", "assertRaises", "assertIsInstance", "assertIsNone", "assertIsNotNone", "assertAlmostEqual", "assertGreater", "assertLess", "pytest.raises")):
                            assert_count += 1
                            if "assertTrue(True)" in ast.unparse(inner) or "is not None or" in ast.unparse(inner):
                                weak_count += 1
                        if any(m in name for m in ("patch", "MagicMock", "Mock")):
                            mock_count += 1
                    elif isinstance(inner, ast.Global):
                        global_writes += 1

                if assert_count == 0:
                    issues.append(
                        QualityIssue(
                            severity="warning",
                            code="TQ001",
                            message=f"Test '{node.name}' contains no assertions",
                            file_path=str(tf),
                            line_number=node.lineno,
                            symbol=node.name,
                            suggestion="Add specific assertions verifying return values or exceptions.",
                        )
                    )
                if weak_count > 0:
                    issues.append(
                        QualityIssue(
                            severity="info",
                            code="TQ002",
                            message=f"Test '{node.name}' uses {weak_count} weak/tautological assertion(s)",
                            file_path=str(tf),
                            line_number=node.lineno,
                            symbol=node.name,
                            suggestion="Replace tautological checks with concrete value/state assertions.",
                        )
                    )
                if mock_count >= 4:
                    issues.append(
                        QualityIssue(
                            severity="warning",
                            code="TQ004",
                            message=f"Test '{node.name}' has excessive mocking ({mock_count} mocks)",
                            file_path=str(tf),
                            line_number=node.lineno,
                            symbol=node.name,
                            suggestion="Consider refactoring dependencies or testing with lightweight fakes.",
                        )
                    )
                if global_writes > 0:
                    issues.append(
                        QualityIssue(
                            severity="warning",
                            code="TQ005",
                            message=f"Test '{node.name}' mutates global state (order-dependency risk)",
                            file_path=str(tf),
                            line_number=node.lineno,
                            symbol=node.name,
                        )
                    )

                # Duplicate body detection (ignoring docstring)
                body_stmts = [
                    ast.dump(s, include_attributes=False)
                    for s in node.body
                    if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
                ]
                digest = hashlib.sha256("\n".join(body_stmts).encode("utf-8")).hexdigest()
                label = f"{tf.name}::{node.name}"
                if digest in seen_bodies:
                    issues.append(
                        QualityIssue(
                            severity="info",
                            code="TQ003",
                            message=f"Test '{node.name}' duplicates '{seen_bodies[digest]}'",
                            file_path=str(tf),
                            line_number=node.lineno,
                            symbol=node.name,
                            suggestion="Deduplicate or parameterize redundant test cases.",
                        )
                    )
                else:
                    seen_bodies[digest] = label

    return issues


def minimize_test_suite(
    project_root: Path | str,
    modules: List[ModuleInfo],
    test_files: List[Path],
) -> Dict[str, Any]:
    """Greedy set-cover minimization identifying test files with unique vs redundant coverage."""
    root = Path(project_root).resolve()
    cov_by_test: Dict[str, Set[Tuple[str, int]]] = {}
    for tf in test_files:
        _, file_covs, _ = run_tests(root, modules=modules, test_files=[tf])
        covered_pairs: Set[Tuple[str, int]] = set()
        for fc in file_covs:
            for ln in fc.covered_lines:
                covered_pairs.add((fc.file_path, ln))
        cov_by_test[str(tf)] = covered_pairs

    uncovered_universe: Set[Tuple[str, int]] = set()
    for s in cov_by_test.values():
        uncovered_universe |= s

    selected: List[str] = []
    remaining = dict(cov_by_test)
    covered_so_far: Set[Tuple[str, int]] = set()

    while remaining and covered_so_far != uncovered_universe:
        best_tf = max(remaining.keys(), key=lambda k: len(remaining[k] - covered_so_far))
        gain = len(remaining[best_tf] - covered_so_far)
        if gain == 0:
            break
        selected.append(best_tf)
        covered_so_far |= remaining.pop(best_tf)

    redundant = sorted(k for k in cov_by_test if k not in selected)
    return {
        "total_test_files": len(test_files),
        "minimal_test_files": selected,
        "redundant_test_files": redundant,
        "preserved_covered_lines": len(covered_so_far),
    }


def detect_flaky_tests(
    project_root: Path | str,
    test_files: List[Path],
    *,
    runs: int = 4,
    seed: int = 99,
) -> List[FlakyTestFinding]:
    """Execute test files repeatedly across shuffled orders & hash seeds to catch flakiness."""
    root = Path(project_root).resolve()
    rng = random.Random(seed)
    outcomes_by_test: Dict[str, List[Tuple[str, int]]] = {}

    for r_idx in range(max(2, runs)):
        shuffled = list(test_files)
        rng.shuffle(shuffled)
        run_seed = rng.randint(1, 100_000)
        old_seed = os.environ.get("TESTPILOT_SEED")
        os.environ["TESTPILOT_SEED"] = str(run_seed)
        try:
            res, _, _ = run_tests(root, test_files=shuffled)
            for case in res.cases:
                outcomes_by_test.setdefault(case.name, []).append((case.status, run_seed))
        finally:
            if old_seed is None:
                os.environ.pop("TESTPILOT_SEED", None)
            else:
                os.environ["TESTPILOT_SEED"] = old_seed

    findings: List[FlakyTestFinding] = []
    for test_name, history in outcomes_by_test.items():
        statuses = {st for st, _ in history}
        if len(statuses) > 1:
            passes = sum(1 for st, _ in history if st == "passed")
            fails = len(history) - passes
            failed_seeds = [sd for st, sd in history if st != "passed"]
            findings.append(
                FlakyTestFinding(
                    test_name=test_name,
                    runs=len(history),
                    passes=passes,
                    failures=fails,
                    seeds_failed=failed_seeds,
                    reason="Non-deterministic outcome across shuffled orders / random seeds",
                )
            )
    return findings


def benchmark_functions(
    project_root: Path | str,
    modules: List[ModuleInfo],
    *,
    iterations: int = 20,
    slow_threshold_ms: float = 50.0,
    memory_threshold_kb: float = 512.0,
) -> List[PerformanceResult]:
    """Measure execution latency and peak traced memory for top-level sync functions."""
    root = Path(project_root).resolve()
    results: List[PerformanceResult] = []
    for mod in modules:
        for fn in mod.functions:
            if fn.is_async or fn.is_private:
                continue
            target = _resolve_callable(fn, root)
            if target is None:
                continue
            kwargs = {
                p.name: eval(default_value_for_param(p), {"__builtins__": __builtins__}, {"Path": Path})
                for p in fn.parameters
                if p.kind not in {"vararg", "kwarg"}
            }
            timings: List[float] = []
            tracemalloc.start()
            for _ in range(iterations):
                t0 = time.perf_counter()
                try:
                    target(**kwargs)
                except Exception:
                    pass
                timings.append((time.perf_counter() - t0) * 1000.0)
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            avg_ms = round(sum(timings) / len(timings), 4) if timings else 0.0
            max_ms = round(max(timings), 4) if timings else 0.0
            peak_kb = round(peak / 1024.0, 2)
            results.append(
                PerformanceResult(
                    function_name=f"{mod.module_name}.{fn.qualname}",
                    avg_ms=avg_ms,
                    max_ms=max_ms,
                    peak_memory_kb=peak_kb,
                    slow_warning=avg_ms > slow_threshold_ms,
                    memory_warning=peak_kb > memory_threshold_kb,
                )
            )
    return results


def test_concurrency(
    project_root: Path | str,
    modules: List[ModuleInfo],
    *,
    threads: int = 4,
    calls_per_thread: int = 5,
    timeout_s: float = 10.0,
) -> List[ConcurrencyIssue]:
    """Stress-test functions concurrently across worker threads to detect races/errors."""
    root = Path(project_root).resolve()
    issues: List[ConcurrencyIssue] = []

    for mod in modules:
        for fn in mod.functions:
            if fn.is_async or fn.is_private:
                continue
            target = _resolve_callable(fn, root)
            if target is None:
                continue
            kwargs = {
                p.name: eval(default_value_for_param(p), {"__builtins__": __builtins__}, {"Path": Path})
                for p in fn.parameters
                if p.kind not in {"vararg", "kwarg"}
            }

            outputs: List[Any] = []
            errors: List[str] = []

            def _worker() -> None:
                for _ in range(calls_per_thread):
                    try:
                        outputs.append(repr(target(**kwargs)))
                    except Exception as exc:
                        errors.append(f"{type(exc).__name__}: {exc}")

            with ThreadPoolExecutor(max_workers=threads) as pool:
                futs = [pool.submit(_worker) for _ in range(threads)]
                for fut in futs:
                    try:
                        fut.result(timeout=timeout_s)
                    except TimeoutError:
                        issues.append(
                            ConcurrencyIssue(
                                function_name=f"{mod.module_name}.{fn.qualname}",
                                mode="thread",
                                issue_type="deadlock_timeout",
                                details=f"Thread timed out after {timeout_s}s",
                            )
                        )

            if errors:
                issues.append(
                    ConcurrencyIssue(
                        function_name=f"{mod.module_name}.{fn.qualname}",
                        mode="thread",
                        issue_type="exception",
                        details=f"Concurrent exception(s): {errors[0]}",
                    )
                )
            elif len(set(outputs)) > 1:
                issues.append(
                    ConcurrencyIssue(
                        function_name=f"{mod.module_name}.{fn.qualname}",
                        mode="thread",
                        issue_type="race_condition",
                        details=f"Non-deterministic outputs across threads: {sorted(set(outputs))[:3]}",
                    )
                )
    return issues


def analyze_failures(test_run: Optional[TestRunResult]) -> List[FailureCluster]:
    """Group failures by exception type & root cause frame and suggest targeted fixes."""
    if test_run is None:
        return []

    buckets: Dict[Tuple[str, str], List[str]] = {}
    for case in test_run.cases:
        if case.status not in {"failed", "error"}:
            continue
        msg = case.message or ""
        exc_type = "AssertionError" if case.status == "failed" else "RuntimeError"
        root_loc = "unknown"
        for line in reversed(msg.splitlines()):
            stripped = line.strip()
            if stripped and ":" in stripped and not stripped.startswith("File "):
                exc_type = stripped.split(":", 1)[0].strip()
                break
        for line in msg.splitlines():
            if 'File "' in line:
                root_loc = line.strip()
        buckets.setdefault((exc_type, root_loc), []).append(case.name)

    clusters: List[FailureCluster] = []
    for idx, ((exc_type, root_loc), names) in enumerate(buckets.items(), start=1):
        if "Assertion" in exc_type:
            cat = "assertion"
            fix = "Check expected output values or update assertion after intentional behavior change."
        elif exc_type in {"ImportError", "ModuleNotFoundError", "FixtureError"}:
            cat = "setup_error"
            fix = "Verify PYTHONPATH / package imports and test fixture setup."
        else:
            cat = "runtime_error"
            fix = f"Guard against {exc_type} at {root_loc} (check None, bounds, or input types)."
        clusters.append(
            FailureCluster(
                cluster_id=f"FC{idx}",
                exception_type=exc_type,
                root_location=root_loc,
                category=cat,
                count=len(names),
                test_names=names,
                suggested_fix=fix,
            )
        )
    return clusters


def recommend_tests(
    modules: List[ModuleInfo],
    *,
    churn_by_file: Optional[Dict[str, int]] = None,
) -> List[RecommendationItem]:
    """Rank functions by complexity, branches, dependency centrality, churn, and coverage gap."""
    forward, reverse = build_call_graphs(modules)
    churn_map = churn_by_file or {}
    recs: List[RecommendationItem] = []

    for mod in modules:
        churn = churn_map.get(mod.file_path, churn_map.get(Path(mod.file_path).name, 0))
        for fn in mod.all_functions:
            cov = fn.coverage_percent if fn.coverage_percent is not None else (100.0 if fn.has_static_test else 0.0)
            if cov >= 100.0 and fn.branches and all(b.covered for b in fn.branches):
                continue
            full = f"{mod.module_name}.{fn.qualname}"
            centrality = len(forward.get(full, [])) + len(reverse.get(full, []))
            branch_cnt = len(fn.branches)
            gap = (100.0 - cov) / 100.0
            score = round(
                gap * (fn.complexity * 3.0 + branch_cnt * 1.5 + centrality * 2.0 + churn * 1.5 + len(fn.raises) * 2.0),
                2,
            )
            reasons: List[str] = []
            if cov < 100.0:
                reasons.append(f"coverage gap ({cov:.1f}%)")
            if fn.complexity >= 4:
                reasons.append(f"high complexity ({fn.complexity})")
            if centrality >= 2:
                reasons.append(f"high call centrality ({centrality})")
            if churn > 0:
                reasons.append(f"recent git churn ({churn} commits)")
            if fn.raises:
                reasons.append(f"raises {', '.join(fn.raises)}")
            recs.append(
                RecommendationItem(
                    qualname=fn.qualname,
                    module_name=mod.module_name,
                    file_path=mod.file_path,
                    line_number=fn.start_line,
                    priority_score=score,
                    complexity=fn.complexity,
                    branch_count=branch_cnt,
                    centrality=centrality,
                    churn_count=churn,
                    coverage_percent=cov,
                    reasons=reasons or ["untested function"],
                )
            )

    recs.sort(key=lambda r: -r.priority_score)
    return recs
