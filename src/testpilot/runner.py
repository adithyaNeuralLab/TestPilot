"""Offline test executor with subprocess isolation and coverage collection."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .coverage_engine import compute_coverage
from .models import FileCoverage, ModuleInfo, TestCaseResult, TestRunResult
from .scanner import discover_python_files


def run_tests(
    project_root: Path | str,
    modules: Optional[List[ModuleInfo]] = None,
    *,
    test_dir: Optional[Path | str] = None,
    test_files: Optional[List[Path | str]] = None,
    framework: str = "unittest",
    pattern: str = "test*.py",
    timeout_s: int = 120,
) -> Tuple[TestRunResult, List[FileCoverage], float]:
    """Execute tests in an isolated subprocess and compute line/function coverage.

    Returns ``(TestRunResult, file_coverages, overall_coverage_percent)``.
    """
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
                }
            ),
            encoding="utf-8",
        )

        # Ensure TestPilot itself is importable in the subprocess even before pip install
        env = dict(os.environ)
        pkg_parent = str(Path(__file__).resolve().parent.parent)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = (
            f"{pkg_parent}{os.pathsep}{existing_pp}" if existing_pp else pkg_parent
        )

        proc = subprocess.run(
            [sys.executable, "-m", "testpilot._cov_runner", str(cfg_path), str(out_path)],
            cwd=str(root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )

        if not out_path.exists():
            run_result = TestRunResult(
                framework=framework,
                errors=1,
                success=False,
                stdout=proc.stdout,
                stderr=proc.stderr or f"Subprocess failed with exit code {proc.returncode}",
            )
            file_covs, overall = compute_coverage(modules, {})
            return run_result, file_covs, overall

        data = json.loads(out_path.read_text(encoding="utf-8"))

    cases = [
        TestCaseResult(
            name=c["name"],
            status=c["status"],
            duration_ms=c.get("duration_ms", 0.0),
            message=c.get("message"),
        )
        for c in data.get("cases", [])
    ]
    run_result = TestRunResult(
        framework=data.get("framework", framework),
        total=data.get("total", 0),
        passed=data.get("passed", 0),
        failed=data.get("failed", 0),
        errors=data.get("errors", 0),
        skipped=data.get("skipped", 0),
        duration_s=data.get("duration_s", 0.0),
        success=data.get("success", False),
        stdout=data.get("stdout", ""),
        stderr=data.get("stderr", "") + (f"\n{proc.stderr}" if proc.stderr else ""),
        cases=cases,
    )

    executed_lines: Dict[str, Set[int]] = {
        path: set(lines)
        for path, lines in data.get("executed_lines", {}).items()
    }
    file_covs, overall = compute_coverage(modules, executed_lines)
    return run_result, file_covs, overall
