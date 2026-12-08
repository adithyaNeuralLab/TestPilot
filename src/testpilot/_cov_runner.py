"""Subprocess entry point for running tests with multi-metric coverage & memory tracking."""

from __future__ import annotations

import io
import json
import sys
import time
import tracemalloc
import unittest
from pathlib import Path
from typing import Any, Dict, List

from .coverage_engine import CoverageTracker


class _StructuredTestResult(unittest.TextTestResult):
    """Captures per-test outcomes, timings, and peak memory."""

    def __init__(self, stream: Any, descriptions: bool, verbosity: int) -> None:
        super().__init__(stream, descriptions, verbosity)
        self.case_records: List[Dict[str, Any]] = []
        self._start_times: Dict[str, float] = {}

    def startTest(self, test: unittest.TestCase) -> None:
        self._start_times[test.id()] = time.perf_counter()
        super().startTest(test)

    def _elapsed_ms(self, test: unittest.TestCase) -> float:
        started = self._start_times.pop(test.id(), None)
        if started is None:
            return 0.0
        return round((time.perf_counter() - started) * 1000.0, 2)

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self.case_records.append(
            {"name": test.id(), "status": "passed", "duration_ms": self._elapsed_ms(test), "message": None}
        )

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        self.case_records.append(
            {
                "name": test.id(),
                "status": "failed",
                "duration_ms": self._elapsed_ms(test),
                "message": self.failures[-1][1],
            }
        )

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        self.case_records.append(
            {
                "name": test.id(),
                "status": "error",
                "duration_ms": self._elapsed_ms(test),
                "message": self.errors[-1][1],
            }
        )

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self.case_records.append(
            {
                "name": test.id(),
                "status": "skipped",
                "duration_ms": self._elapsed_ms(test),
                "message": reason,
            }
        )


def _pick_top_level(start_dir: Path, project_root: Path) -> str:
    if (start_dir / "__init__.py").exists():
        try:
            start_dir.resolve().relative_to(project_root.resolve())
            return str(project_root)
        except ValueError:
            pass
    return str(start_dir)


def _run_unittest(
    project_root: Path,
    test_dir: Path,
    pattern: str,
    target_files: List[str],
    test_files: List[str],
    decision_specs: Dict[str, Any],
) -> Dict[str, Any]:
    stream = io.StringIO()
    loader = unittest.TestLoader()
    start = time.perf_counter()

    if not test_files and not test_dir.exists():
        return {
            "framework": "unittest",
            "total": 0,
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "duration_s": 0.0,
            "peak_memory_kb": 0.0,
            "success": True,
            "stdout": "No test files found.",
            "stderr": "",
            "cases": [],
            "executed_lines": {},
            "transitions": {},
            "paths": {},
            "decision_vectors": {},
        }

    tracemalloc.start()
    with CoverageTracker(target_files, decision_specs=decision_specs) as tracker:
        if test_files:
            suite = unittest.TestSuite()
            for tf in test_files:
                tf_path = Path(tf).resolve()
                parent = str(tf_path.parent)
                if parent not in sys.path:
                    sys.path.insert(0, parent)
                top_dir = _pick_top_level(tf_path.parent, project_root)
                loaded = loader.discover(
                    start_dir=str(tf_path.parent),
                    pattern=tf_path.name,
                    top_level_dir=top_dir,
                )
                suite.addTests(loaded)
        else:
            start_dir = test_dir if test_dir.exists() else project_root
            top_dir = _pick_top_level(start_dir, project_root)
            suite = loader.discover(
                start_dir=str(start_dir),
                pattern=pattern,
                top_level_dir=top_dir,
            )

        runner = unittest.TextTestRunner(
            stream=stream,
            verbosity=2,
            resultclass=_StructuredTestResult,
        )
        result: _StructuredTestResult = runner.run(suite)  # type: ignore[assignment]

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    duration = round(time.perf_counter() - start, 4)
    total = result.testsRun
    failed = len(result.failures)
    errors = len(result.errors)
    skipped = len(result.skipped)
    passed = max(0, total - failed - errors - skipped)

    return {
        "framework": "unittest",
        "total": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "skipped": skipped,
        "duration_s": duration,
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        "success": result.wasSuccessful(),
        "stdout": stream.getvalue(),
        "stderr": "",
        "cases": result.case_records,
        "executed_lines": {k: sorted(v) for k, v in tracker.executed_lines.items()},
        "transitions": tracker.transitions,
        "paths": tracker.paths,
        "decision_vectors": tracker.decision_vectors,
    }


def _run_pytest(
    project_root: Path,
    test_dir: Path,
    target_files: List[str],
    test_files: List[str],
    decision_specs: Dict[str, Any],
) -> Dict[str, Any]:
    try:
        import pytest  # type: ignore[import-not-found]
    except ImportError as exc:
        return {
            "framework": "pytest",
            "total": 0,
            "passed": 0,
            "failed": 0,
            "errors": 1,
            "skipped": 0,
            "duration_s": 0.0,
            "peak_memory_kb": 0.0,
            "success": False,
            "stdout": "",
            "stderr": f"pytest is not installed ({exc}). Use framework='unittest' for zero-dependency offline execution.",
            "cases": [],
            "executed_lines": {},
            "transitions": {},
            "paths": {},
            "decision_vectors": {},
        }

    args = [str(f) for f in test_files] if test_files else [str(test_dir if test_dir.exists() else project_root)]
    args.append("-q")

    buf_out = io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    start = time.perf_counter()
    exit_code = 1
    tracemalloc.start()
    with CoverageTracker(target_files, decision_specs=decision_specs) as tracker:
        try:
            sys.stdout = buf_out
            sys.stderr = buf_out
            exit_code = int(pytest.main(args))
        finally:
            sys.stdout = old_out
            sys.stderr = old_err

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    duration = round(time.perf_counter() - start, 4)
    return {
        "framework": "pytest",
        "total": 0,
        "passed": 0,
        "failed": 0 if exit_code in (0, 5) else 1,
        "errors": 0,
        "skipped": 0,
        "duration_s": duration,
        "peak_memory_kb": round(peak_bytes / 1024.0, 2),
        "success": exit_code in (0, 5),
        "stdout": buf_out.getvalue(),
        "stderr": "",
        "cases": [],
        "executed_lines": {k: sorted(v) for k, v in tracker.executed_lines.items()},
        "transitions": tracker.transitions,
        "paths": tracker.paths,
        "decision_vectors": tracker.decision_vectors,
    }


def main(argv: List[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 2:
        print("Usage: python -m testpilot._cov_runner <config.json> <output.json>", file=sys.stderr)
        return 2

    cfg = json.loads(Path(args[0]).read_text(encoding="utf-8"))
    out_path = Path(args[1])

    project_root = Path(cfg["project_root"]).resolve()
    test_dir = Path(cfg["test_dir"]).resolve()
    framework = cfg.get("framework", "unittest")
    pattern = cfg.get("pattern", "test*.py")
    target_files = cfg.get("target_files", [])
    test_files = cfg.get("test_files", [])
    decision_specs = cfg.get("decision_specs", {})

    src_dir = project_root / "src"
    for candidate in (str(project_root), str(src_dir)):
        if Path(candidate).exists() and candidate not in sys.path:
            sys.path.insert(0, candidate)

    if framework == "pytest":
        payload = _run_pytest(project_root, test_dir, target_files, test_files, decision_specs)
    else:
        payload = _run_unittest(project_root, test_dir, pattern, target_files, test_files, decision_specs)

    out_path.write_text(json.dumps(payload), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
