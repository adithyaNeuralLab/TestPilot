"""Offline Git integration, regression diffing, history tracking, baseline gate, and CI templates."""

from __future__ import annotations

import ast
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .models import CoverageSnapshot, ModuleInfo, ProjectReport


def _run_git(root: Path, args: List[str]) -> Optional[str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout
    except Exception:
        return None
    return None


def is_git_repo(root: Path | str) -> bool:
    return _run_git(Path(root).resolve(), ["rev-parse", "--is-inside-work-tree"]) is not None


def get_head_commit(root: Path | str) -> Optional[str]:
    out = _run_git(Path(root).resolve(), ["rev-parse", "--short", "HEAD"])
    return out.strip() if out else None


def get_changed_python_files(root: Path | str, *, base_ref: Optional[str] = None) -> List[Path]:
    """Detect modified or untracked Python files via Git."""
    base = Path(root).resolve()
    changed: List[Path] = []
    if base_ref:
        out = _run_git(base, ["diff", "--name-only", base_ref])
    else:
        out = _run_git(base, ["status", "--porcelain"])
    if not out:
        return changed
    for line in out.splitlines():
        raw = line[3:].strip() if not base_ref and len(line) > 3 else line.strip()
        if " -> " in raw:
            raw = raw.split(" -> ", 1)[1]
        if raw.endswith(".py"):
            p = (base / raw).resolve()
            if p.exists() and p not in changed:
                changed.append(p)
    return changed


def get_file_churn(root: Path | str, max_commits: int = 50) -> Dict[str, int]:
    """Count recent commit touches per file from git log."""
    base = Path(root).resolve()
    out = _run_git(base, ["log", f"-n{max_commits}", "--name-only", "--pretty=format:"])
    counts: Dict[str, int] = {}
    if not out:
        return counts
    for line in out.splitlines():
        rel = line.strip()
        if rel.endswith(".py"):
            full = str((base / rel).resolve())
            counts[full] = counts.get(full, 0) + 1
            counts[Path(rel).name] = counts.get(Path(rel).name, 0) + 1
    return counts


def _extract_fn_asts(source: str) -> Dict[str, Tuple[str, int]]:
    """Map function qualname -> ``(ast_dump, branch_count)``."""
    out: Dict[str, Tuple[str, int]] = {}
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return out
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bc = sum(1 for n in ast.walk(stmt) if isinstance(n, (ast.If, ast.While, ast.For)))
            out[stmt.name] = (ast.dump(stmt, include_attributes=False), bc)
        elif isinstance(stmt, ast.ClassDef):
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    bc = sum(1 for n in ast.walk(item) if isinstance(n, (ast.If, ast.While, ast.For)))
                    out[f"{stmt.name}.{item.name}"] = (ast.dump(item, include_attributes=False), bc)
    return out


def detect_code_regressions(
    root: Path | str,
    modules: List[ModuleInfo],
    *,
    base_ref: str = "HEAD",
) -> Dict[str, Any]:
    """Compare current source ASTs against *base_ref* (or previous version) for modified/added functions."""
    base = Path(root).resolve()
    modified_functions: List[str] = []
    added_functions: List[str] = []
    new_branches: int = 0
    deleted_tests: List[str] = []

    diff_deleted = _run_git(base, ["diff", "--name-status", base_ref]) or ""
    for line in diff_deleted.splitlines():
        parts = line.split("\t")
        if len(parts) >= 2 and parts[0].startswith("D") and "test" in parts[1].lower():
            deleted_tests.append(parts[1])

    for mod in modules:
        if mod.parse_error:
            continue
        p = Path(mod.file_path).resolve()
        try:
            rel = p.relative_to(base).as_posix()
        except ValueError:
            continue
        prev_src = _run_git(base, ["show", f"{base_ref}:{rel}"])
        cur_src = p.read_text(encoding="utf-8", errors="ignore")
        cur_map = _extract_fn_asts(cur_src)
        if prev_src is None:
            for qname, (_, bc) in cur_map.items():
                added_functions.append(f"{mod.module_name}.{qname}")
                new_branches += bc
            continue
        prev_map = _extract_fn_asts(prev_src)
        for qname, (cur_dump, cur_bc) in cur_map.items():
            full = f"{mod.module_name}.{qname}"
            if qname not in prev_map:
                added_functions.append(full)
                new_branches += cur_bc
            elif prev_map[qname][0] != cur_dump:
                modified_functions.append(full)
                new_branches += max(0, cur_bc - prev_map[qname][1])

    return {
        "base_ref": base_ref,
        "modified_functions": modified_functions,
        "added_functions": added_functions,
        "new_branches": new_branches,
        "deleted_tests": deleted_tests,
    }


def append_coverage_history(
    root: Path | str,
    report: ProjectReport,
    *,
    max_entries: int = 100,
) -> List[CoverageSnapshot]:
    """Persist coverage snapshot to ``.testpilot/history.json`` and return full history."""
    base = Path(root).resolve()
    hist_path = base / ".testpilot" / "history.json"
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    existing: List[Dict[str, Any]] = []
    if hist_path.exists():
        try:
            existing = json.loads(hist_path.read_text(encoding="utf-8"))
        except Exception:
            existing = []

    snap = CoverageSnapshot(
        timestamp=report.timestamp or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        commit_sha=get_head_commit(base),
        overall_line_coverage=report.overall_coverage_percent or 0.0,
        overall_branch_coverage=report.overall_branch_coverage if report.overall_branch_coverage is not None else 100.0,
        total_functions=report.total_functions,
        tested_functions=report.tested_functions,
        mutation_score=report.mutation_report.mutation_score if report.mutation_report else None,
    )
    existing.append(
        {
            "timestamp": snap.timestamp,
            "commit_sha": snap.commit_sha,
            "overall_line_coverage": snap.overall_line_coverage,
            "overall_branch_coverage": snap.overall_branch_coverage,
            "total_functions": snap.total_functions,
            "tested_functions": snap.tested_functions,
            "mutation_score": snap.mutation_score,
        }
    )
    existing = existing[-max_entries:]
    hist_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    return [CoverageSnapshot(**item) for item in existing]


def load_coverage_history(root: Path | str) -> List[CoverageSnapshot]:
    hist_path = Path(root).resolve() / ".testpilot" / "history.json"
    if not hist_path.exists():
        return []
    try:
        raw = json.loads(hist_path.read_text(encoding="utf-8"))
        return [CoverageSnapshot(**item) for item in raw]
    except Exception:
        return []


def save_baseline(root: Path | str, report: ProjectReport) -> Path:
    """Save current coverage & tested-function baseline to ``.testpilot/baseline.json``."""
    base = Path(root).resolve()
    bpath = base / ".testpilot" / "baseline.json"
    bpath.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "timestamp": report.timestamp,
        "commit_sha": get_head_commit(base),
        "overall_line_coverage": report.overall_coverage_percent or 0.0,
        "overall_branch_coverage": report.overall_branch_coverage if report.overall_branch_coverage is not None else 100.0,
        "modules": {
            fc.module_name: fc.coverage_percent
            for fc in report.file_coverages
        },
        "known_functions": sorted(
            f"{m.module_name}.{fn.qualname}"
            for m in report.modules
            for fn in m.all_functions
        ),
    }
    bpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return bpath


def compare_with_baseline(root: Path | str, report: ProjectReport) -> Dict[str, Any]:
    """Compare *report* against ``.testpilot/baseline.json`` to detect regressions and new untested functions."""
    bpath = Path(root).resolve() / ".testpilot" / "baseline.json"
    if not bpath.exists():
        return {"has_baseline": False, "regressions": [], "new_untested_functions": []}

    baseline = json.loads(bpath.read_text(encoding="utf-8"))
    regressions: List[str] = []
    cur_cov = report.overall_coverage_percent or 0.0
    base_cov = float(baseline.get("overall_line_coverage", 0.0))
    if cur_cov + 1e-6 < base_cov:
        regressions.append(f"Overall line coverage dropped from {base_cov:.2f}% to {cur_cov:.2f}%")

    base_mods = baseline.get("modules", {})
    for fc in report.file_coverages:
        if fc.module_name in base_mods and fc.coverage_percent + 1e-6 < float(base_mods[fc.module_name]):
            regressions.append(
                f"Module '{fc.module_name}' dropped from {base_mods[fc.module_name]:.2f}% to {fc.coverage_percent:.2f}%"
            )

    known = set(baseline.get("known_functions", []))
    new_untested = [
        f"{fn.module_name}.{fn.qualname}"
        for fn in report.untested_functions
        if f"{fn.module_name}.{fn.qualname}" not in known
    ]

    return {
        "has_baseline": True,
        "baseline_coverage": base_cov,
        "current_coverage": cur_cov,
        "delta": round(cur_cov - base_cov, 2),
        "regressions": regressions,
        "new_untested_functions": new_untested,
    }


def generate_ci_configs(root: Path | str, *, overwrite: bool = False) -> List[Path]:
    """Generate offline CI/CD templates for pre-commit, GitHub Actions, and GitLab CI."""
    base = Path(root).resolve()
    created: List[Path] = []

    precommit = base / ".pre-commit-config.yaml"
    if overwrite or not precommit.exists():
        precommit.write_text(
            """repos:
  - repo: local
    hooks:
      - id: testpilot-scan
        name: TestPilot Offline Test & Coverage Gate
        entry: python -m testpilot run . --formats json markdown
        language: system
        pass_filenames: false
""",
            encoding="utf-8",
        )
        created.append(precommit)

    gh_wf = base / ".github" / "workflows" / "testpilot.yml"
    if overwrite or not gh_wf.exists():
        gh_wf.parent.mkdir(parents=True, exist_ok=True)
        gh_wf.write_text(
            """name: TestPilot CI
on: [push, pull_request]
jobs:
  testpilot:
    runs-on: ${{ matrix.os }}
    strategy:
      matrix:
        os: [ubuntu-latest, windows-latest, macos-latest]
        python-version: ["3.9", "3.11", "3.12"]
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}
      - run: pip install --no-build-isolation --no-deps -e .
      - run: testpilot run . --formats json markdown html junit cobertura lcov sarif
""",
            encoding="utf-8",
        )
        created.append(gh_wf)

    gitlab = base / ".gitlab-ci.yml"
    if overwrite or not gitlab.exists():
        gitlab.write_text(
            """testpilot:
  image: python:3.11
  script:
    - pip install --no-build-isolation --no-deps -e .
    - testpilot run . --formats json junit cobertura
  artifacts:
    reports:
      junit: .testpilot/junit.xml
      coverage_report:
        coverage_format: cobertura
        path: .testpilot/cobertura.xml
""",
            encoding="utf-8",
        )
        created.append(gitlab)

    return created
