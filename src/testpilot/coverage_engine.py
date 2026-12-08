"""Pure-Python offline coverage engine using sys.settrace and AST line analysis."""

from __future__ import annotations

import os
import sys
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .models import FileCoverage, ModuleInfo


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


class CoverageTracker:
    """Context manager that traces executed line numbers for target source files."""

    def __init__(self, target_files: Iterable[str | Path]) -> None:
        self._targets: Dict[str, str] = {}
        for f in target_files:
            p = str(Path(f).resolve())
            self._targets[_norm_path(p)] = p
        self._executed: Dict[str, Set[int]] = {orig: set() for orig in self._targets.values()}
        self._prev_trace = None
        self._prev_thread_trace = None
        self._lock = threading.Lock()

    def _trace_dispatch(self, frame, event: str, arg):  # type: ignore[no-untyped-def]
        if event == "call":
            norm = _norm_path(frame.f_code.co_filename)
            orig = self._targets.get(norm)
            if orig is None:
                return None

            def _local_trace(local_frame, local_event: str, local_arg):  # type: ignore[no-untyped-def]
                if local_event == "line":
                    with self._lock:
                        self._executed[orig].add(local_frame.f_lineno)
                return _local_trace

            return _local_trace
        return None

    def start(self) -> None:
        self._prev_trace = sys.gettrace()
        self._prev_thread_trace = threading.gettrace() if hasattr(threading, "gettrace") else None
        sys.settrace(self._trace_dispatch)
        threading.settrace(self._trace_dispatch)

    def stop(self) -> None:
        sys.settrace(self._prev_trace)
        threading.settrace(self._prev_thread_trace)

    def __enter__(self) -> "CoverageTracker":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    @property
    def executed_lines(self) -> Dict[str, Set[int]]:
        """Return mapping of ``resolved_file_path -> set_of_executed_lines``."""
        return {k: set(v) for k, v in self._executed.items()}


def compute_coverage(
    modules: List[ModuleInfo],
    executed_lines_by_file: Dict[str, Iterable[int]],
) -> Tuple[List[FileCoverage], float]:
    """Compute per-file and per-function coverage and update *modules* in-place."""
    norm_exec: Dict[str, Set[int]] = {
        _norm_path(path): set(lines)
        for path, lines in executed_lines_by_file.items()
    }

    file_coverages: List[FileCoverage] = []
    total_exec = 0
    total_covered = 0

    for mod in modules:
        if mod.parse_error:
            continue
        mod_norm = _norm_path(mod.file_path)
        ran = norm_exec.get(mod_norm, set())
        exec_set = set(mod.executable_lines)
        covered = sorted(exec_set & ran)
        missed = sorted(exec_set - ran)
        pct = round((len(covered) / len(exec_set)) * 100.0, 2) if exec_set else 100.0

        total_exec += len(exec_set)
        total_covered += len(covered)

        fn_covs: Dict[str, float] = {}
        for fn in mod.all_functions:
            fn_lines = set(fn.executable_lines)
            if not fn_lines:
                fn.covered_lines = []
                fn.missed_lines = []
                fn.coverage_percent = 100.0
            else:
                # Exclude the `def` header line when checking whether function body executed,
                # while counting executable statements inside the body.
                body_lines = {ln for ln in fn_lines if ln != fn.start_line}
                target_lines = body_lines if body_lines else fn_lines
                fn_cov = sorted(target_lines & ran)
                fn_miss = sorted(target_lines - ran)
                fn.covered_lines = fn_cov
                fn.missed_lines = fn_miss
                fn.coverage_percent = round((len(fn_cov) / len(target_lines)) * 100.0, 2)
            fn_covs[fn.qualname] = fn.coverage_percent

        file_coverages.append(
            FileCoverage(
                file_path=mod.file_path,
                module_name=mod.module_name,
                total_lines=len(exec_set),
                covered_lines=covered,
                missed_lines=missed,
                coverage_percent=pct,
                function_coverages=fn_covs,
            )
        )

    overall = round((total_covered / total_exec) * 100.0, 2) if total_exec > 0 else 100.0
    return file_coverages, overall
