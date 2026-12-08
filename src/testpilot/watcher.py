"""Offline file-system watcher that continuously updates tests and coverage reports."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from .edge_cases import detect_edge_cases
from .generator import generate_tests
from .models import ProjectReport
from .reporter import build_project_report, save_reports
from .runner import run_tests
from .scanner import discover_python_files, scan_project


def _snapshot_python_files(root: Path) -> Dict[str, Tuple[int, int]]:
    """Return ``{file_path: (mtime_ns, size)}`` for all source and test files under *root*."""
    sources, tests = discover_python_files(root)
    snap: Dict[str, Tuple[int, int]] = {}
    for p in sources + tests:
        try:
            st = p.stat()
            snap[str(p)] = (st.st_mtime_ns, st.st_size)
        except OSError:
            continue
    return snap


def _diff_snapshots(
    old: Dict[str, Tuple[int, int]],
    new: Dict[str, Tuple[int, int]],
) -> List[str]:
    changed: List[str] = []
    for path, meta in new.items():
        if old.get(path) != meta:
            changed.append(path)
    for path in old:
        if path not in new:
            changed.append(path)
    return sorted(changed)


def run_cycle(
    project_root: Path,
    *,
    report_dir: Path,
    framework: str = "unittest",
    auto_generate: bool = False,
    test_output_dir: Optional[Path] = None,
    formats: Iterable[str] = ("json", "markdown", "html"),
    include_private: bool = False,
) -> ProjectReport:
    """Execute one full scan -> edge-case -> (optional generate) -> test -> report cycle."""
    modules, test_files = scan_project(project_root, include_private=include_private)
    detect_edge_cases(modules)

    if auto_generate:
        generate_tests(
            modules,
            project_root,
            output_dir=test_output_dir or (project_root / "tests"),
            framework=framework,
            only_untested=True,
        )
        # Re-scan to include newly created/updated test files
        modules, test_files = scan_project(project_root, include_private=include_private)
        detect_edge_cases(modules)

    test_run, file_covs, overall = run_tests(
        project_root,
        modules=modules,
        framework=framework,
    )
    report = build_project_report(
        project_root,
        modules,
        test_files,
        file_coverages=file_covs,
        overall_coverage=overall,
        test_run=test_run,
    )
    save_reports(report, report_dir, formats=formats)
    return report


def watch_project(
    project_root: Path | str,
    *,
    report_dir: Optional[Path | str] = None,
    test_output_dir: Optional[Path | str] = None,
    framework: str = "unittest",
    auto_generate: bool = False,
    interval_s: float = 1.0,
    formats: Iterable[str] = ("json", "markdown", "html"),
    include_private: bool = False,
    run_on_start: bool = True,
    max_cycles: Optional[int] = None,
    stop_event: Optional[threading.Event] = None,
    on_update: Optional[Callable[[ProjectReport, List[str]], None]] = None,
) -> List[ProjectReport]:
    """Continuously watch *project_root* and update coverage reports when code changes.

    Runs completely offline using standard-library polling.
    """
    root = Path(project_root).resolve()
    resolved_report_dir = Path(report_dir).resolve() if report_dir else (root / ".testpilot")
    resolved_test_dir = Path(test_output_dir).resolve() if test_output_dir else (root / "tests")

    reports: List[ProjectReport] = []
    snapshot = _snapshot_python_files(root)

    if run_on_start:
        pre_snapshot = _snapshot_python_files(root)
        report = run_cycle(
            root,
            report_dir=resolved_report_dir,
            framework=framework,
            auto_generate=auto_generate,
            test_output_dir=resolved_test_dir,
            formats=formats,
            include_private=include_private,
        )
        reports.append(report)
        if on_update:
            on_update(report, [])
        if auto_generate:
            # Include only newly generated test files in baseline; preserve any concurrent source edits
            post_snapshot = _snapshot_python_files(root)
            for path, meta in post_snapshot.items():
                if path not in pre_snapshot:
                    pre_snapshot[path] = meta
        snapshot = pre_snapshot

    cycles = 0
    try:
        while True:
            if stop_event is not None and stop_event.is_set():
                break
            if max_cycles is not None and cycles >= max_cycles:
                break

            time.sleep(interval_s)
            if stop_event is not None and stop_event.is_set():
                break

            new_snapshot = _snapshot_python_files(root)
            changed = _diff_snapshots(snapshot, new_snapshot)
            if changed:
                # Brief debounce to let multi-file saves settle
                time.sleep(min(0.2, interval_s * 0.25))
                new_snapshot = _snapshot_python_files(root)
                changed = _diff_snapshots(snapshot, new_snapshot)

                report = run_cycle(
                    root,
                    report_dir=resolved_report_dir,
                    framework=framework,
                    auto_generate=auto_generate,
                    test_output_dir=resolved_test_dir,
                    formats=formats,
                    include_private=include_private,
                )
                reports.append(report)
                snapshot = _snapshot_python_files(root)
                cycles += 1
                if on_update:
                    on_update(report, changed)
            elif max_cycles is not None:
                cycles += 1
    except KeyboardInterrupt:
        pass

    return reports
