"""Pure-Python AST mutation testing engine (100% offline)."""

from __future__ import annotations

import ast
import copy
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from .models import ModuleInfo, MutantResult, MutationReport
from .scanner import DEFAULT_IGNORE_DIRS


@dataclass
class _MutantSpec:
    mutant_id: str
    file_path: str
    function_name: str
    line_number: int
    operator: str
    description: str
    mutated_source: str


_CMP_SWAPS = {
    ast.Gt: ast.GtE,
    ast.GtE: ast.Gt,
    ast.Lt: ast.LtE,
    ast.LtE: ast.Lt,
    ast.Eq: ast.NotEq,
    ast.NotEq: ast.Eq,
    ast.Is: ast.IsNot,
    ast.IsNot: ast.Is,
}

_BINOP_SWAPS = {
    ast.Add: ast.Sub,
    ast.Sub: ast.Add,
    ast.Mult: ast.FloorDiv,
    ast.Div: ast.Mult,
    ast.FloorDiv: ast.Mult,
}


def _enclosing_func_name(tree: ast.Module, lineno: int) -> str:
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            if node.lineno <= lineno <= end:
                return node.name
    return "<module>"


def generate_mutants_for_file(file_path: Path, max_mutants: int = 25) -> List[_MutantSpec]:
    """Generate controlled AST mutants for *file_path*."""
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return []

    specs: List[_MutantSpec] = []

    # Collect mutation sites by walking original AST with paths
    sites: List[Tuple[str, int, str, Callable[[ast.Module], None]]] = []

    for idx, node in enumerate(ast.walk(tree)):
        if len(sites) >= max_mutants:
            break
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            op_type = type(node.ops[0])
            if op_type in _CMP_SWAPS:
                new_op = _CMP_SWAPS[op_type]
                ln = node.lineno

                def _apply_cmp(t: ast.Module, target_ln: int = ln, target_idx: int = idx, cls=new_op) -> None:
                    for j, n in enumerate(ast.walk(t)):
                        if j == target_idx and isinstance(n, ast.Compare) and n.lineno == target_ln:
                            n.ops[0] = cls()
                            break

                sites.append(("comparison", ln, f"Replace {op_type.__name__} with {new_op.__name__}", _apply_cmp))

        elif isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type in _BINOP_SWAPS:
                new_op = _BINOP_SWAPS[op_type]
                ln = node.lineno

                def _apply_bin(t: ast.Module, target_ln: int = ln, target_idx: int = idx, cls=new_op) -> None:
                    for j, n in enumerate(ast.walk(t)):
                        if j == target_idx and isinstance(n, ast.BinOp) and n.lineno == target_ln:
                            n.op = cls()
                            break

                sites.append(("arithmetic", ln, f"Replace {op_type.__name__} with {new_op.__name__}", _apply_bin))

        elif isinstance(node, ast.If):
            ln = node.lineno

            def _apply_neg_if(t: ast.Module, target_ln: int = ln, target_idx: int = idx) -> None:
                for j, n in enumerate(ast.walk(t)):
                    if j == target_idx and isinstance(n, ast.If) and n.lineno == target_ln:
                        n.test = ast.UnaryOp(op=ast.Not(), operand=n.test)
                        break

            sites.append(("negate_condition", ln, "Negate if-condition", _apply_neg_if))

        elif isinstance(node, ast.Return) and node.value is not None:
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                ln = node.lineno

                def _apply_ret(t: ast.Module, target_ln: int = ln, target_idx: int = idx) -> None:
                    for j, n in enumerate(ast.walk(t)):
                        if j == target_idx and isinstance(n, ast.Return) and n.lineno == target_ln:
                            n.value = ast.Constant(value=None)
                            break

                sites.append(("return_value", ln, "Mutate return value to None", _apply_ret))

    for m_idx, (op_name, ln, desc, mutator) in enumerate(sites[:max_mutants], start=1):
        cloned = copy.deepcopy(tree)
        mutator(cloned)
        ast.fix_missing_locations(cloned)
        try:
            mutated_src = ast.unparse(cloned)
        except Exception:
            continue
        specs.append(
            _MutantSpec(
                mutant_id=f"{file_path.stem}_M{m_idx}",
                file_path=str(file_path),
                function_name=_enclosing_func_name(tree, ln),
                line_number=ln,
                operator=op_name,
                description=desc,
                mutated_source=mutated_src,
            )
        )
    return specs


def run_mutation_testing(
    project_root: Path | str,
    modules: List[ModuleInfo],
    *,
    max_mutants: int = 30,
    timeout_s: int = 15,
    test_dir: str = "tests",
) -> MutationReport:
    """Execute mutation testing across *modules* in an isolated temp workspace."""
    root = Path(project_root).resolve()
    all_specs: List[_MutantSpec] = []
    per_file_cap = max(3, max_mutants // max(1, len(modules)))
    for mod in modules:
        if mod.parse_error:
            continue
        all_specs.extend(generate_mutants_for_file(Path(mod.file_path), max_mutants=per_file_cap))
        if len(all_specs) >= max_mutants:
            all_specs = all_specs[:max_mutants]
            break

    if not all_specs:
        return MutationReport()

    results: List[MutantResult] = []
    killed = survived = timeouts = errors = 0

    with tempfile.TemporaryDirectory(prefix="testpilot_mut_") as tmpdir:
        sandbox = Path(tmpdir) / "proj"

        def _ignore(directory: str, names: List[str]) -> List[str]:
            return [n for n in names if n in DEFAULT_IGNORE_DIRS or n.endswith(".egg-info")]

        shutil.copytree(root, sandbox, ignore=_ignore)
        env_pythonpath = str(sandbox / "src") if (sandbox / "src").is_dir() else str(sandbox)
        import os

        env = dict(os.environ)
        env["PYTHONPATH"] = env_pythonpath

        from .scanner import discover_python_files

        _, sandbox_tests = discover_python_files(sandbox)
        if sandbox_tests:
            test_args = [sys.executable, "-m", "unittest", *[str(tf) for tf in sandbox_tests]]
        else:
            explicit_test_dir = sandbox / test_dir
            test_args = [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                str(explicit_test_dir if explicit_test_dir.is_dir() else sandbox),
            ]

        for spec in all_specs:
            rel = Path(spec.file_path).resolve().relative_to(root)
            target_file = sandbox / rel
            original_text = target_file.read_text(encoding="utf-8")
            try:
                target_file.write_text(spec.mutated_source, encoding="utf-8")
                proc = subprocess.run(
                    test_args,
                    cwd=str(sandbox),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_s,
                )
                combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
                if "Ran 0 tests" in combined:
                    status = "error"
                    errors += 1
                elif proc.returncode == 0:
                    status = "survived"
                    survived += 1
                else:
                    status = "killed"
                    killed += 1
            except subprocess.TimeoutExpired:
                status = "timeout"
                timeouts += 1
                killed += 1  # timeouts count as killed (infinite loop caught)
            except Exception:
                status = "error"
                errors += 1
            finally:
                target_file.write_text(original_text, encoding="utf-8")

            results.append(
                MutantResult(
                    mutant_id=spec.mutant_id,
                    file_path=spec.file_path,
                    function_name=spec.function_name,
                    line_number=spec.line_number,
                    operator=spec.operator,
                    description=spec.description,
                    status=status,
                )
            )

    effective_total = len(results) - errors
    score = round((killed / effective_total) * 100.0, 2) if effective_total > 0 else 0.0
    return MutationReport(
        total_mutants=len(results),
        killed=killed,
        survived=survived,
        timeouts=timeouts,
        errors=errors,
        mutation_score=score,
        mutants=results,
    )
