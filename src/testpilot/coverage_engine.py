"""Pure-Python offline coverage engine: line, branch, condition, path, MC/DC, and exception."""

from __future__ import annotations

import ast
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .models import FileCoverage, ModuleInfo


def _norm_path(path: str) -> str:
    return os.path.normcase(os.path.abspath(path))


def _compile_decision_probes(modules: List[ModuleInfo]) -> Dict[str, Dict[int, Tuple[Any, List[Any]]]]:
    """Pre-compile decision and atomic condition AST expressions per source file."""
    probes: Dict[str, Dict[int, Tuple[Any, List[Any]]]] = {}
    for mod in modules:
        if mod.parse_error:
            continue
        norm = _norm_path(mod.file_path)
        file_probes: Dict[int, Tuple[Any, List[Any]]] = {}
        for fn in mod.all_functions:
            for dec in fn.decisions:
                try:
                    dec_code = compile(ast.parse(dec.expr, mode="eval"), "<dec>", "eval")
                    cond_codes = [
                        compile(ast.parse(c.expr, mode="eval"), "<cond>", "eval")
                        for c in dec.conditions
                    ]
                    file_probes[dec.decision_line] = (dec_code, cond_codes)
                except Exception:
                    continue
        if file_probes:
            probes[norm] = file_probes
    return probes


class CoverageTracker:
    """Traces lines, control-flow transitions, execution paths, and MC/DC condition vectors."""

    def __init__(
        self,
        target_files: Iterable[str | Path],
        *,
        modules: Optional[List[ModuleInfo]] = None,
        decision_specs: Optional[Dict[str, Dict[int, Tuple[str, List[str]]]]] = None,
    ) -> None:
        self._targets: Dict[str, str] = {}
        for f in target_files:
            p = str(Path(f).resolve())
            self._targets[_norm_path(p)] = p

        self._executed: Dict[str, Set[int]] = {orig: set() for orig in self._targets.values()}
        self._transitions: Dict[str, Set[Tuple[int, int]]] = {orig: set() for orig in self._targets.values()}
        self._paths: Dict[str, Dict[int, Set[str]]] = {orig: {} for orig in self._targets.values()}
        self._decision_vectors: Dict[str, Dict[int, Set[Tuple[bool, Tuple[bool, ...]]]]] = {
            orig: {} for orig in self._targets.values()
        }

        self._probes: Dict[str, Dict[int, Tuple[Any, List[Any]]]] = {}
        if modules:
            self._probes = _compile_decision_probes(modules)
        elif decision_specs:
            for path, line_map in decision_specs.items():
                norm = _norm_path(path)
                compiled_map: Dict[int, Tuple[Any, List[Any]]] = {}
                for ln, (dec_expr, cond_exprs) in line_map.items():
                    try:
                        dc = compile(ast.parse(dec_expr, mode="eval"), "<dec>", "eval")
                        cc = [compile(ast.parse(ce, mode="eval"), "<cond>", "eval") for ce in cond_exprs]
                        compiled_map[int(ln)] = (dc, cc)
                    except Exception:
                        continue
                if compiled_map:
                    self._probes[norm] = compiled_map

        self._prev_trace = None
        self._prev_thread_trace = None
        self._lock = threading.Lock()

    def _trace_dispatch(self, frame, event: str, arg):  # type: ignore[no-untyped-def]
        if event != "call":
            return None

        norm = _norm_path(frame.f_code.co_filename)
        orig = self._targets.get(norm)
        if orig is None:
            return None

        call_lines: List[int] = []
        first_line = frame.f_code.co_firstlineno
        file_probes = self._probes.get(norm)

        def _local_trace(local_frame, local_event: str, local_arg):  # type: ignore[no-untyped-def]
            if local_event == "line":
                ln = local_frame.f_lineno
                vec_sample = None
                if file_probes and ln in file_probes:
                    dec_code, cond_codes = file_probes[ln]
                    try:
                        d_val = bool(eval(dec_code, local_frame.f_globals, local_frame.f_locals))
                        c_vals = tuple(
                            bool(eval(cc, local_frame.f_globals, local_frame.f_locals))
                            for cc in cond_codes
                        )
                        vec_sample = (d_val, c_vals)
                    except Exception:
                        vec_sample = None

                with self._lock:
                    self._executed[orig].add(ln)
                    if call_lines:
                        self._transitions[orig].add((call_lines[-1], ln))
                    call_lines.append(ln)
                    if vec_sample is not None:
                        self._decision_vectors[orig].setdefault(ln, set()).add(vec_sample)
            elif local_event in ("return", "exception") and call_lines:
                sig = "->".join(str(x) for x in call_lines[:40])
                with self._lock:
                    self._paths[orig].setdefault(first_line, set()).add(sig)
            return _local_trace

        return _local_trace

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
        return {k: set(v) for k, v in self._executed.items()}

    @property
    def transitions(self) -> Dict[str, List[Tuple[int, int]]]:
        return {k: sorted(v) for k, v in self._transitions.items()}

    @property
    def paths(self) -> Dict[str, Dict[int, List[str]]]:
        return {k: {ln: sorted(ps) for ln, ps in fn_map.items()} for k, fn_map in self._paths.items()}

    @property
    def decision_vectors(self) -> Dict[str, Dict[int, List[Tuple[bool, List[bool]]]]]:
        return {
            k: {
                ln: [(d, list(cs)) for d, cs in sorted(vecs)]
                for ln, vecs in ln_map.items()
            }
            for k, ln_map in self._decision_vectors.items()
        }


def _collect_branch_body_lines(file_path: str) -> Dict[int, Tuple[Set[int], Set[int]]]:
    """Map control-flow line -> ``(body_lines, orelse_lines)`` from AST."""
    try:
        tree = ast.parse(Path(file_path).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return {}
    mapping: Dict[int, Tuple[Set[int], Set[int]]] = {}

    def _stmt_lines(stmts: List[ast.stmt]) -> Set[int]:
        out: Set[int] = set()
        for s in stmts:
            for sub in ast.walk(s):
                if hasattr(sub, "lineno"):
                    out.add(sub.lineno)
        return out

    for node in ast.walk(tree):
        if isinstance(node, (ast.If, ast.While, ast.For, ast.AsyncFor)):
            mapping[node.lineno] = (_stmt_lines(node.body), _stmt_lines(node.orelse))
    return mapping


def _check_mcdc_independence(
    vectors: List[Tuple[bool, Tuple[bool, ...]]],
    cond_idx: int,
) -> bool:
    for i, (out_a, vec_a) in enumerate(vectors):
        if cond_idx >= len(vec_a):
            continue
        for out_b, vec_b in vectors[i + 1 :]:
            if cond_idx >= len(vec_b):
                continue
            if out_a == out_b or vec_a[cond_idx] == vec_b[cond_idx]:
                continue
            if all(vec_a[j] == vec_b[j] for j in range(len(vec_a)) if j != cond_idx):
                return True
    return False


def compute_coverage(
    modules: List[ModuleInfo],
    executed_lines_by_file: Dict[str, Iterable[int]],
    *,
    transitions_by_file: Optional[Dict[str, Iterable[Tuple[int, int]]]] = None,
    paths_by_file: Optional[Dict[str, Dict[int, Iterable[str]]]] = None,
    decision_vectors_by_file: Optional[Dict[str, Dict[int, List[Any]]]] = None,
) -> Tuple[List[FileCoverage], float]:
    """Compute line, branch, condition, MC/DC, path, and exception coverage."""
    norm_exec: Dict[str, Set[int]] = {
        _norm_path(path): set(lines)
        for path, lines in executed_lines_by_file.items()
    }
    norm_trans: Dict[str, Set[Tuple[int, int]]] = {
        _norm_path(path): {tuple(t) for t in pairs}  # type: ignore[misc]
        for path, pairs in (transitions_by_file or {}).items()
    }
    norm_paths: Dict[str, Dict[int, Set[str]]] = {
        _norm_path(path): {int(k): set(v) for k, v in fn_map.items()}
        for path, fn_map in (paths_by_file or {}).items()
    }
    norm_vecs: Dict[str, Dict[int, List[Tuple[bool, Tuple[bool, ...]]]]] = {}
    for path, ln_map in (decision_vectors_by_file or {}).items():
        norm_vecs[_norm_path(path)] = {
            int(ln): [(bool(item[0]), tuple(bool(b) for b in item[1])) for item in vecs]
            for ln, vecs in ln_map.items()
        }

    file_coverages: List[FileCoverage] = []
    total_exec = 0
    total_covered = 0

    for mod in modules:
        if mod.parse_error:
            continue
        mod_norm = _norm_path(mod.file_path)
        ran = norm_exec.get(mod_norm, set())
        trans = norm_trans.get(mod_norm, set())
        mod_paths = norm_paths.get(mod_norm, {})
        mod_vecs = norm_vecs.get(mod_norm, {})
        body_map = _collect_branch_body_lines(mod.file_path)

        exec_set = set(mod.executable_lines)
        covered = sorted(exec_set & ran)
        missed = sorted(exec_set - ran)
        pct = round((len(covered) / len(exec_set)) * 100.0, 2) if exec_set else 100.0

        total_exec += len(exec_set)
        total_covered += len(covered)

        fn_covs: Dict[str, float] = {}
        mod_branches_total = 0
        mod_branches_cov = 0
        mod_cond_total = 0
        mod_cond_cov = 0
        mod_mcdc_cov = 0
        mod_path_pcts: List[float] = []
        mod_exc_total = 0
        mod_exc_cov = 0

        for fn in mod.all_functions:
            fn_lines = set(fn.executable_lines)
            if not fn_lines:
                fn.covered_lines = []
                fn.missed_lines = []
                fn.coverage_percent = 100.0
            else:
                body_lines = {ln for ln in fn_lines if ln != fn.start_line}
                target_lines = body_lines if body_lines else fn_lines
                fn_cov = sorted(target_lines & ran)
                fn_miss = sorted(target_lines - ran)
                fn.covered_lines = fn_cov
                fn.missed_lines = fn_miss
                fn.coverage_percent = round((len(fn_cov) / len(target_lines)) * 100.0, 2)
            fn_covs[fn.qualname] = fn.coverage_percent

            # Branch coverage
            for br in fn.branches:
                if br.kind in {"if_true", "loop_enter"}:
                    b_lines, _ = body_map.get(br.line_number, (set(), set()))
                    br.covered = any(
                        src == br.line_number and dst in b_lines for src, dst in trans
                    ) or any(ln in ran for ln in b_lines)
                elif br.kind in {"if_false", "loop_exit"}:
                    b_lines, o_lines = body_map.get(br.line_number, (set(), set()))
                    br.covered = (
                        any(src == br.line_number and dst not in b_lines for src, dst in trans)
                        or any(ln in ran for ln in o_lines)
                    )
                    # Fallback if loop entered and exited at end of function without explicit transition
                    if not br.covered and br.kind == "loop_exit" and br.line_number in ran:
                        br.covered = any(ln in ran and ln > max(b_lines or {br.line_number}) for ln in fn.executable_lines)
                elif br.kind in {"except", "finally"}:
                    br.covered = br.line_number in ran

            if fn.branches:
                cov_b = sum(1 for b in fn.branches if b.covered)
                fn.branch_coverage_percent = round((cov_b / len(fn.branches)) * 100.0, 2)
                mod_branches_total += len(fn.branches)
                mod_branches_cov += cov_b
            else:
                fn.branch_coverage_percent = 100.0

            # Condition & MC/DC coverage
            fn_cond_total = 0
            fn_cond_outcomes = 0
            fn_mcdc_ok = 0
            for dec in fn.decisions:
                vecs = mod_vecs.get(dec.decision_line, [])
                dec.observed_vectors = vecs
                for idx, cond in enumerate(dec.conditions):
                    cond.seen_true = any(idx < len(v[1]) and v[1][idx] is True for v in vecs)
                    cond.seen_false = any(idx < len(v[1]) and v[1][idx] is False for v in vecs)
                    cond.mcdc_independent = _check_mcdc_independence(vecs, idx)
                    fn_cond_total += 1
                    if cond.seen_true and cond.seen_false:
                        fn_cond_outcomes += 1
                    if cond.mcdc_independent:
                        fn_mcdc_ok += 1

            if fn_cond_total > 0:
                fn.condition_coverage_percent = round((fn_cond_outcomes / fn_cond_total) * 100.0, 2)
                fn.mcdc_coverage_percent = round((fn_mcdc_ok / fn_cond_total) * 100.0, 2)
                mod_cond_total += fn_cond_total
                mod_cond_cov += fn_cond_outcomes
                mod_mcdc_cov += fn_mcdc_ok
            else:
                fn.condition_coverage_percent = 100.0
                fn.mcdc_coverage_percent = 100.0

            # Path coverage
            obs_paths = sorted(mod_paths.get(fn.start_line, set()))
            fn.observed_paths = obs_paths
            if fn.estimated_paths > 0:
                fn.path_coverage_percent = round(
                    min(100.0, (len(obs_paths) / fn.estimated_paths) * 100.0), 2
                )
            else:
                fn.path_coverage_percent = 100.0
            mod_path_pcts.append(fn.path_coverage_percent)

            # Exception & error-handling coverage
            exc_targets = set(fn.except_lines) | set(fn.finally_lines)
            if exc_targets:
                exc_hit = len(exc_targets & ran)
                fn.exception_coverage_percent = round((exc_hit / len(exc_targets)) * 100.0, 2)
                mod_exc_total += len(exc_targets)
                mod_exc_cov += exc_hit
            else:
                fn.exception_coverage_percent = 100.0

        file_coverages.append(
            FileCoverage(
                file_path=mod.file_path,
                module_name=mod.module_name,
                total_lines=len(exec_set),
                covered_lines=covered,
                missed_lines=missed,
                coverage_percent=pct,
                total_branches=mod_branches_total,
                covered_branches=mod_branches_cov,
                branch_coverage_percent=(
                    round((mod_branches_cov / mod_branches_total) * 100.0, 2)
                    if mod_branches_total
                    else 100.0
                ),
                total_conditions=mod_cond_total,
                covered_conditions=mod_cond_cov,
                condition_coverage_percent=(
                    round((mod_cond_cov / mod_cond_total) * 100.0, 2)
                    if mod_cond_total
                    else 100.0
                ),
                mcdc_covered=mod_mcdc_cov,
                mcdc_coverage_percent=(
                    round((mod_mcdc_cov / mod_cond_total) * 100.0, 2)
                    if mod_cond_total
                    else 100.0
                ),
                path_coverage_percent=(
                    round(sum(mod_path_pcts) / len(mod_path_pcts), 2)
                    if mod_path_pcts
                    else 100.0
                ),
                exception_coverage_percent=(
                    round((mod_exc_cov / mod_exc_total) * 100.0, 2)
                    if mod_exc_total
                    else 100.0
                ),
                function_coverages=fn_covs,
            )
        )

    overall = round((total_covered / total_exec) * 100.0, 2) if total_exec > 0 else 100.0
    return file_coverages, overall
