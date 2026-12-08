"""Offline AST source code scanner, call-graph builder, and static analyzer."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .models import (
    BranchInfo,
    ClassInfo,
    ConditionInfo,
    DecisionRecord,
    FunctionInfo,
    ModuleInfo,
    ParameterInfo,
    QualityIssue,
    SecurityFinding,
)

DEFAULT_IGNORE_DIRS: Set[str] = {
    ".git",
    ".hg",
    ".svn",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".venv",
    "venv",
    "env",
    "ENV",
    "build",
    "dist",
    "node_modules",
    ".testpilot",
    "htmlcov",
}


def is_test_file(path: Path) -> bool:
    """Return True if *path* looks like a Python test file."""
    name = path.name
    if name.startswith("test_") and name.endswith(".py"):
        return True
    if name.endswith("_test.py"):
        return True
    parts = {p.lower() for p in path.parts}
    if "tests" in parts or "test" in parts:
        return name != "__init__.py" and name.endswith(".py")
    return False


def _should_skip_dir(dir_name: str, extra_ignores: Optional[Set[str]] = None) -> bool:
    if dir_name in DEFAULT_IGNORE_DIRS or dir_name.endswith(".egg-info"):
        return True
    if extra_ignores and dir_name in extra_ignores:
        return True
    return False


def discover_python_files(
    root: Path,
    *,
    include_tests: bool = False,
    ignore_dirs: Optional[Set[str]] = None,
) -> Tuple[List[Path], List[Path]]:
    """Discover Python source files and test files under *root*."""
    root = root.resolve()
    if root.is_file():
        if root.suffix == ".py":
            if is_test_file(root):
                return ([root] if include_tests else [], [root])
            return ([root], [])
        return ([], [])

    source_files: List[Path] = []
    test_files: List[Path] = []

    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if not _should_skip_dir(d, ignore_dirs)
        )
        current = Path(dirpath)
        for fname in sorted(filenames):
            if not fname.endswith(".py"):
                continue
            fpath = current / fname
            if is_test_file(fpath):
                test_files.append(fpath)
                if include_tests:
                    source_files.append(fpath)
            else:
                if fname == "setup.py" and current == root:
                    continue
                source_files.append(fpath)

    return source_files, test_files


def resolve_module_name(file_path: Path, project_root: Path) -> str:
    """Compute a dotted Python module name relative to *project_root* or ``src/``."""
    file_path = file_path.resolve()
    project_root = project_root.resolve()
    if project_root.is_file():
        project_root = project_root.parent

    try:
        rel = file_path.relative_to(project_root)
    except ValueError:
        return file_path.stem

    parts = list(rel.parts)
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]

    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    else:
        parts[-1] = parts[-1][:-3]

    return ".".join(parts) if parts else file_path.stem


def _safe_unparse(node: Optional[ast.AST]) -> Optional[str]:
    if node is None:
        return None
    try:
        return ast.unparse(node)
    except Exception:
        return None


def _is_docstring_expr(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def extract_executable_lines(node: ast.AST) -> List[int]:
    """Extract sorted executable statement line numbers inside an AST node."""
    lines: Set[int] = set()
    body = getattr(node, "body", None)
    skip_first = False
    if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        if body and _is_docstring_expr(body[0]):
            skip_first = True

    def _visit_stmts(stmts: Iterable[ast.stmt], skip_doc: bool = False) -> None:
        for idx, stmt in enumerate(stmts):
            if skip_doc and idx == 0 and _is_docstring_expr(stmt):
                continue
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                lines.add(stmt.lineno)
                _visit_stmts(stmt.body, skip_doc=True)
                continue

            if hasattr(stmt, "lineno"):
                lines.add(stmt.lineno)

            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list):
                    _visit_stmts(sub, skip_doc=False)
            handlers = getattr(stmt, "handlers", None)
            if isinstance(handlers, list):
                for handler in handlers:
                    if hasattr(handler, "lineno"):
                        lines.add(handler.lineno)
                    _visit_stmts(handler.body, skip_doc=False)
            cases = getattr(stmt, "cases", None)
            if isinstance(cases, list):
                for case in cases:
                    _visit_stmts(case.body, skip_doc=False)

    if isinstance(body, list):
        _visit_stmts(body, skip_doc=skip_first)
    return sorted(lines)


def compute_complexity(node: ast.AST) -> int:
    """Compute McCabe cyclomatic complexity for a function AST node."""
    complexity = 1
    for child in ast.walk(node):
        if isinstance(
            child,
            (
                ast.If,
                ast.While,
                ast.For,
                ast.AsyncFor,
                ast.ExceptHandler,
                ast.With,
                ast.AsyncWith,
                ast.IfExp,
                ast.Assert,
            ),
        ):
            complexity += 1
        elif isinstance(child, ast.BoolOp):
            complexity += max(0, len(child.values) - 1)
        elif isinstance(child, ast.comprehension):
            complexity += 1 + len(child.ifs)
        elif hasattr(ast, "Match") and isinstance(child, ast.Match):
            complexity += max(0, len(child.cases) - 1)
    return complexity


def _split_atomic_conditions(test_node: ast.AST) -> List[ast.AST]:
    """Flatten ``and`` / ``or`` / ``not`` into atomic boolean conditions."""
    if isinstance(test_node, ast.BoolOp):
        items: List[ast.AST] = []
        for v in test_node.values:
            items.extend(_split_atomic_conditions(v))
        return items
    if isinstance(test_node, ast.UnaryOp) and isinstance(test_node.op, ast.Not):
        return _split_atomic_conditions(test_node.operand)
    return [test_node]


def _extract_branches_and_decisions(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
) -> Tuple[List[BranchInfo], List[DecisionRecord], List[int], List[int], int]:
    """Extract branches, MC/DC decisions, except/finally lines, and path estimate."""
    branches: List[BranchInfo] = []
    decisions: List[DecisionRecord] = []
    except_lines: List[int] = []
    finally_lines: List[int] = []
    est_paths = 1

    for node in ast.walk(func_node):
        if isinstance(node, ast.If):
            cond_src = _safe_unparse(node.test) or ""
            branches.append(BranchInfo(f"L{node.lineno}_T", node.lineno, "if_true", cond_src))
            branches.append(BranchInfo(f"L{node.lineno}_F", node.lineno, "if_false", cond_src))
            atoms = _split_atomic_conditions(node.test)
            conds = [
                ConditionInfo(f"D{node.lineno}_C{idx}", node.lineno, _safe_unparse(a) or "")
                for idx, a in enumerate(atoms)
            ]
            decisions.append(DecisionRecord(decision_line=node.lineno, expr=cond_src, conditions=conds))
            est_paths = min(1024, est_paths * 2)
        elif isinstance(node, ast.IfExp):
            cond_src = _safe_unparse(node.test) or ""
            branches.append(BranchInfo(f"L{node.lineno}_T", node.lineno, "if_true", cond_src))
            branches.append(BranchInfo(f"L{node.lineno}_F", node.lineno, "if_false", cond_src))
            est_paths = min(1024, est_paths * 2)
        elif isinstance(node, (ast.While, ast.For, ast.AsyncFor)):
            cond_src = _safe_unparse(getattr(node, "test", None)) or "loop"
            branches.append(BranchInfo(f"L{node.lineno}_ENTER", node.lineno, "loop_enter", cond_src))
            branches.append(BranchInfo(f"L{node.lineno}_EXIT", node.lineno, "loop_exit", cond_src))
            if isinstance(node, ast.While):
                atoms = _split_atomic_conditions(node.test)
                conds = [
                    ConditionInfo(f"D{node.lineno}_C{idx}", node.lineno, _safe_unparse(a) or "")
                    for idx, a in enumerate(atoms)
                ]
                decisions.append(DecisionRecord(decision_line=node.lineno, expr=cond_src, conditions=conds))
            est_paths = min(1024, est_paths * 2)
        elif isinstance(node, ast.Try):
            for handler in node.handlers:
                except_lines.append(handler.lineno)
                exc_name = _safe_unparse(handler.type) or "Exception"
                branches.append(BranchInfo(f"L{handler.lineno}_EXC", handler.lineno, "except", exc_name))
                est_paths = min(1024, est_paths + 1)
            if node.finalbody:
                fl = node.finalbody[0].lineno
                finally_lines.append(fl)
                branches.append(BranchInfo(f"L{fl}_FIN", fl, "finally", "finally"))

    return branches, decisions, sorted(set(except_lines)), sorted(set(finally_lines)), est_paths


def _infer_param_types_from_body(param_name: str, func_node: ast.AST) -> List[str]:
    """Heuristically infer expected parameter types from AST operations on *param_name*."""
    inferred: List[str] = []

    def add(type_name: str) -> None:
        if type_name not in inferred:
            inferred.append(type_name)

    for node in ast.walk(func_node):
        if isinstance(node, ast.BinOp):
            names = {n.id for n in (node.left, node.right) if isinstance(n, ast.Name)}
            if param_name in names:
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Sub)):
                    add("int")
                elif isinstance(node.op, ast.Add):
                    other = (
                        node.right
                        if isinstance(node.left, ast.Name) and node.left.id == param_name
                        else node.left
                    )
                    if isinstance(other, ast.Constant) and isinstance(other.value, str):
                        add("str")
                    elif isinstance(other, ast.Constant) and isinstance(other.value, (int, float)):
                        add(type(other.value).__name__)
                    else:
                        add("int")
        elif isinstance(node, ast.Compare):
            if any(isinstance(c, ast.Name) and c.id == param_name for c in [node.left, *node.comparators]):
                for comp in [node.left, *node.comparators]:
                    if isinstance(comp, ast.Constant):
                        if comp.value is None:
                            add("Optional")
                        elif isinstance(comp.value, bool):
                            add("bool")
                        elif isinstance(comp.value, int):
                            add("int")
                        elif isinstance(comp.value, float):
                            add("float")
                        elif isinstance(comp.value, str):
                            add("str")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                if node.func.value.id == param_name:
                    m = node.func.attr
                    if m in {"strip", "lstrip", "rstrip", "split", "splitlines", "lower", "upper", "replace", "startswith", "endswith", "join", "encode"}:
                        add("str")
                    elif m in {"append", "extend", "pop", "sort", "reverse", "insert"}:
                        add("list")
                    elif m in {"get", "keys", "values", "items", "update", "setdefault"}:
                        add("dict")
                    elif m in {"add", "union", "intersection", "difference"}:
                        add("set")
                    elif m in {"exists", "read_text", "write_text", "mkdir", "resolve"}:
                        add("Path")
            elif isinstance(node.func, ast.Name):
                if node.func.id in {"len", "sorted", "sum", "min", "max", "enumerate"}:
                    if node.args and isinstance(node.args[0], ast.Name) and node.args[0].id == param_name:
                        add("list[int]" if node.func.id == "sum" else "list")
        elif isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id == param_name:
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    add("dict")
                else:
                    add("list")
        elif isinstance(node, ast.For):
            if isinstance(node.iter, ast.Name) and node.iter.id == param_name:
                add("list")
        elif isinstance(node, ast.If):
            if isinstance(node.test, ast.Name) and node.test.id == param_name:
                add("bool")

    return inferred


def _extract_parameters(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    is_method: bool = False,
    decorators: Optional[List[str]] = None,
) -> List[ParameterInfo]:
    args = func_node.args
    params: List[ParameterInfo] = []
    decs = decorators or []
    skip_first_name: Optional[str] = None
    if is_method and "staticmethod" not in decs:
        skip_first_name = "cls" if "classmethod" in decs else "self"

    posonly_and_pos = list(args.posonlyargs) + list(args.args)
    num_pos = len(posonly_and_pos)
    num_defaults = len(args.defaults)
    default_offset = num_pos - num_defaults

    for idx, arg in enumerate(posonly_and_pos):
        if idx == 0 and skip_first_name and arg.arg in {skip_first_name, "self", "cls"}:
            continue
        has_default = idx >= default_offset
        default_expr = _safe_unparse(args.defaults[idx - default_offset]) if has_default else None
        kind = "posonly" if idx < len(args.posonlyargs) else "positional"
        params.append(
            ParameterInfo(
                name=arg.arg,
                annotation=_safe_unparse(arg.annotation),
                default=default_expr,
                has_default=has_default,
                kind=kind,
                inferred_types=_infer_param_types_from_body(arg.arg, func_node),
            )
        )

    if args.vararg:
        params.append(
            ParameterInfo(
                name=args.vararg.arg,
                annotation=_safe_unparse(args.vararg.annotation),
                kind="vararg",
            )
        )

    for idx, arg in enumerate(args.kwonlyargs):
        default_node = args.kw_defaults[idx]
        has_default = default_node is not None
        params.append(
            ParameterInfo(
                name=arg.arg,
                annotation=_safe_unparse(arg.annotation),
                default=_safe_unparse(default_node) if has_default else None,
                has_default=has_default,
                kind="kwonly",
                inferred_types=_infer_param_types_from_body(arg.arg, func_node),
            )
        )

    if args.kwarg:
        params.append(
            ParameterInfo(
                name=args.kwarg.arg,
                annotation=_safe_unparse(args.kwarg.annotation),
                kind="kwarg",
            )
        )

    return params


def _extract_raises(func_node: ast.AST) -> List[str]:
    raises: List[str] = []
    for child in ast.walk(func_node):
        if isinstance(child, ast.Raise) and child.exc is not None:
            exc_name = (
                _safe_unparse(child.exc.func)
                if isinstance(child.exc, ast.Call)
                else _safe_unparse(child.exc)
            )
            if exc_name and exc_name not in raises:
                raises.append(exc_name)
    return raises


def _extract_calls_and_deps(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    module_imports: List[str],
) -> Tuple[List[str], List[str]]:
    calls: List[str] = []
    deps: Set[str] = set()
    import_text = " ".join(module_imports).lower()

    if "sqlite3" in import_text or "sqlalchemy" in import_text or "psycopg" in import_text:
        deps.add("database")
    if any(k in import_text for k in ("requests", "httpx", "urllib", "aiohttp")):
        deps.add("http")
    if "subprocess" in import_text:
        deps.add("subprocess")

    for child in ast.walk(func_node):
        if isinstance(child, ast.Call):
            target = _safe_unparse(child.func) or ""
            if target and target not in calls:
                calls.append(target)
            low = target.lower()
            if low in {"open", "path"} or any(k in low for k in (".read_text", ".write_text", ".mkdir", ".unlink", "os.remove", "shutil.")):
                deps.add("filesystem")
            if any(k in low for k in ("requests.", "httpx.", "urllib.", "urlopen", ".get(", ".post(")) and "dict" not in low:
                if any(k in low for k in ("requests.", "httpx.", "urllib.", "urlopen")):
                    deps.add("http")
            if any(k in low for k in ("sqlite3.", ".execute(", ".commit(", "cursor")):
                deps.add("database")
            if any(k in low for k in ("os.getenv", "environ.get", "os.environ")):
                deps.add("env")
            if any(k in low for k in ("subprocess.", "popen", "os.system")):
                deps.add("subprocess")
            if any(k in low for k in ("time.time", "datetime.now", "time.sleep", "random.")):
                deps.add("time_or_random")
        elif isinstance(child, ast.Attribute) and isinstance(child.value, ast.Name):
            if child.value.id == "os" and child.attr == "environ":
                deps.add("env")
        elif isinstance(child, ast.Subscript) and isinstance(child.value, ast.Attribute):
            if _safe_unparse(child.value) == "os.environ":
                deps.add("env")

    return calls, sorted(deps)


def _build_function_info(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    module_name: str,
    file_path: str,
    module_imports: List[str],
    class_name: Optional[str] = None,
) -> FunctionInfo:
    decorators = [_safe_unparse(d) or "" for d in node.decorator_list]
    is_method = class_name is not None
    qualname = f"{class_name}.{node.name}" if class_name else node.name
    is_private = node.name.startswith("_")
    is_generator = any(isinstance(c, (ast.Yield, ast.YieldFrom)) for c in ast.walk(node))
    is_property = "property" in decorators
    is_abstract = any("abstractmethod" in d for d in decorators)

    calls, ext_deps = _extract_calls_and_deps(node, module_imports)
    is_recursive = any(
        c == node.name or c.endswith(f".{node.name}")
        for c in calls
    )
    branches, decisions, except_lines, finally_lines, est_paths = _extract_branches_and_decisions(node)

    return FunctionInfo(
        name=node.name,
        qualname=qualname,
        module_name=module_name,
        file_path=file_path,
        start_line=node.lineno,
        end_line=getattr(node, "end_lineno", node.lineno),
        parameters=_extract_parameters(node, is_method=is_method, decorators=decorators),
        return_annotation=_safe_unparse(node.returns),
        docstring=ast.get_docstring(node),
        is_async=isinstance(node, ast.AsyncFunctionDef),
        is_generator=is_generator,
        is_method=is_method,
        is_property=is_property,
        is_abstract=is_abstract,
        is_recursive=is_recursive,
        class_name=class_name,
        decorators=decorators,
        raises=_extract_raises(node),
        except_lines=except_lines,
        finally_lines=finally_lines,
        calls=calls,
        external_deps=ext_deps,
        complexity=compute_complexity(node),
        executable_lines=extract_executable_lines(node),
        branches=branches,
        decisions=decisions,
        estimated_paths=est_paths,
        is_private=is_private,
    )


def _analyze_quality_and_security(
    tree: ast.Module,
    file_path: str,
    module_name: str,
) -> Tuple[List[QualityIssue], List[SecurityFinding]]:
    """Run offline static code-quality and security checks on *tree*."""
    issues: List[QualityIssue] = []
    security: List[SecurityFinding] = []

    def _scan_stmt_list(stmts: List[ast.stmt], fn_name: str) -> None:
        terminated = False
        for stmt in stmts:
            if terminated:
                issues.append(
                    QualityIssue(
                        severity="warning",
                        code="QP001",
                        message=f"Unreachable code detected after return/raise/break/continue in '{fn_name}'",
                        file_path=file_path,
                        line_number=stmt.lineno,
                        symbol=fn_name,
                        suggestion="Remove dead code or adjust control flow.",
                    )
                )
                break
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                terminated = True
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if isinstance(sub, list):
                    _scan_stmt_list(sub, fn_name)
            for handler in getattr(stmt, "handlers", []) or []:
                _scan_stmt_list(handler.body, fn_name)

    for top in tree.body:
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _scan_stmt_list(top.body, top.name)
            _check_fn_quality_security(top, top.name, file_path, issues, security)
        elif isinstance(top, ast.ClassDef):
            for item in top.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qname = f"{top.name}.{item.name}"
                    _scan_stmt_list(item.body, qname)
                    _check_fn_quality_security(item, qname, file_path, issues, security)

    return issues, security


def _check_fn_quality_security(
    func_node: ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
    file_path: str,
    issues: List[QualityIssue],
    security: List[SecurityFinding],
) -> None:
    optional_params = {
        a.arg
        for a in list(func_node.args.posonlyargs) + list(func_node.args.args) + list(func_node.args.kwonlyargs)
        if a.annotation and ("Optional" in (_safe_unparse(a.annotation) or "") or "None" in (_safe_unparse(a.annotation) or ""))
    }
    guarded_none_vars: Set[str] = set()

    for node in ast.walk(func_node):
        if isinstance(node, ast.If):
            test_src = _safe_unparse(node.test) or ""
            if isinstance(node.test, ast.Constant) and isinstance(node.test.value, bool):
                issues.append(
                    QualityIssue(
                        severity="warning",
                        code="QP002",
                        message=f"Constant condition `if {node.test.value}:` in '{qualname}'",
                        file_path=file_path,
                        line_number=node.lineno,
                        symbol=qualname,
                        suggestion="Replace constant condition or remove dead branch.",
                    )
                )
            elif isinstance(node.test, ast.Compare) and len(node.test.comparators) == 1:
                if _safe_unparse(node.test.left) == _safe_unparse(node.test.comparators[0]):
                    issues.append(
                        QualityIssue(
                            severity="warning",
                            code="QP003",
                            message=f"Self-comparison `{test_src}` is suspicious in '{qualname}'",
                            file_path=file_path,
                            line_number=node.lineno,
                            symbol=qualname,
                        )
                    )
            for p in optional_params:
                if f"{p} is None" in test_src or f"{p} is not None" in test_src or f"not {p}" in test_src:
                    guarded_none_vars.add(p)

        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(
                QualityIssue(
                    severity="warning",
                    code="QP004",
                    message=f"Bare `except:` catches BaseException/KeyboardInterrupt in '{qualname}'",
                    file_path=file_path,
                    line_number=node.lineno,
                    symbol=qualname,
                    suggestion="Catch specific exception classes (e.g. `except Exception:`).",
                )
            )

        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id in optional_params and node.value.id not in guarded_none_vars:
                issues.append(
                    QualityIssue(
                        severity="warning",
                        code="QP005",
                        message=f"Potential None dereference `{node.value.id}.{node.attr}` without None guard in '{qualname}'",
                        file_path=file_path,
                        line_number=node.lineno,
                        symbol=qualname,
                        suggestion=f"Check `if {node.value.id} is None:` before accessing attributes.",
                    )
                )

        elif isinstance(node, ast.Call):
            target = _safe_unparse(node.func) or ""
            low = target.lower()
            if low in {"eval", "exec"}:
                issues.append(
                    QualityIssue(
                        severity="error",
                        code="QP006",
                        message=f"Unsafe dynamic code execution `{low}()` in '{qualname}'",
                        file_path=file_path,
                        line_number=node.lineno,
                        symbol=qualname,
                    )
                )
                security.append(
                    SecurityFinding(
                        category="injection",
                        severity="high",
                        description=f"Dynamic `{low}()` call can execute arbitrary code",
                        file_path=file_path,
                        line_number=node.lineno,
                        function_name=qualname,
                        sample_payload={"__raw__": "'__import__(\"os\").system(\"echo pwned\")'"},
                    )
                )
            elif any(k in low for k in ("pickle.loads", "pickle.load", "marshal.loads", "yaml.load")):
                security.append(
                    SecurityFinding(
                        category="unsafe_deserialization",
                        severity="high",
                        description=f"Potentially unsafe deserialization via `{target}`",
                        file_path=file_path,
                        line_number=node.lineno,
                        function_name=qualname,
                    )
                )
            elif "subprocess." in low and any(
                kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                for kw in node.keywords
            ):
                security.append(
                    SecurityFinding(
                        category="injection",
                        severity="high",
                        description=f"Subprocess invocation with `shell=True` in `{qualname}`",
                        file_path=file_path,
                        line_number=node.lineno,
                        function_name=qualname,
                    )
                )
            elif low in {"open", "path"} or ".read_text" in low or ".write_text" in low:
                security.append(
                    SecurityFinding(
                        category="path_traversal",
                        severity="medium",
                        description=f"File path operation `{target}` in `{qualname}` — test path traversal inputs",
                        file_path=file_path,
                        line_number=node.lineno,
                        function_name=qualname,
                    )
                )
            elif ".execute" in low and node.args:
                arg0 = _safe_unparse(node.args[0]) or ""
                if isinstance(node.args[0], (ast.JoinedStr, ast.BinOp)) or ".format(" in arg0:
                    security.append(
                        SecurityFinding(
                            category="injection",
                            severity="high",
                            description=f"Potential SQL injection via formatted query in `{qualname}`",
                            file_path=file_path,
                            line_number=node.lineno,
                            function_name=qualname,
                        )
                    )


def scan_module(
    file_path: Path,
    project_root: Path,
    *,
    include_private: bool = False,
) -> ModuleInfo:
    """Parse a single Python source file into a :class:`ModuleInfo`."""
    file_path = file_path.resolve()
    module_name = resolve_module_name(file_path, project_root)
    try:
        source = file_path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(file_path))
    except (OSError, SyntaxError, UnicodeDecodeError) as exc:
        return ModuleInfo(
            file_path=str(file_path),
            module_name=module_name,
            parse_error=str(exc),
        )

    imports: List[str] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            imports.extend(alias.name for alias in stmt.names)
        elif isinstance(stmt, ast.ImportFrom) and stmt.module:
            imports.append(stmt.module)

    functions: List[FunctionInfo] = []
    classes: List[ClassInfo] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = _build_function_info(
                stmt,
                module_name=module_name,
                file_path=str(file_path),
                module_imports=imports,
            )
            if include_private or not fn.is_private:
                functions.append(fn)
        elif isinstance(stmt, ast.ClassDef):
            if not include_private and stmt.name.startswith("_"):
                continue
            bases = [_safe_unparse(b) or "" for b in stmt.bases]
            cls_decs = [_safe_unparse(d) or "" for d in stmt.decorator_list]
            methods: List[FunctionInfo] = []
            init_params: List[ParameterInfo] = []
            method_names: Set[str] = set()
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_names.add(item.name)
                    if item.name == "__init__":
                        init_params = _extract_parameters(item, is_method=True)
                    fn = _build_function_info(
                        item,
                        module_name=module_name,
                        file_path=str(file_path),
                        module_imports=imports,
                        class_name=stmt.name,
                    )
                    if include_private or not fn.is_private:
                        methods.append(fn)

            is_abstract = "ABC" in bases or "ABCMeta" in bases or any(m.is_abstract for m in methods)
            is_protocol = any("Protocol" in b for b in bases)
            is_dataclass = any("dataclass" in d for d in cls_decs)
            is_pydantic = any("BaseModel" in b for b in bases)
            is_ctx = "__enter__" in method_names and "__exit__" in method_names
            is_iter = "__iter__" in method_names and "__next__" in method_names
            is_exc = any("Exception" in b or "Error" in b for b in bases)

            classes.append(
                ClassInfo(
                    name=stmt.name,
                    file_path=str(file_path),
                    start_line=stmt.lineno,
                    end_line=getattr(stmt, "end_lineno", stmt.lineno),
                    bases=bases,
                    docstring=ast.get_docstring(stmt),
                    is_abstract=is_abstract,
                    is_protocol=is_protocol,
                    is_dataclass=is_dataclass,
                    is_pydantic_like=is_pydantic,
                    is_context_manager=is_ctx,
                    is_iterator=is_iter,
                    is_exception=is_exc,
                    init_params=init_params,
                    methods=methods,
                )
            )

    quality_issues, security_findings = _analyze_quality_and_security(
        tree, str(file_path), module_name
    )

    return ModuleInfo(
        file_path=str(file_path),
        module_name=module_name,
        docstring=ast.get_docstring(tree),
        imports=sorted(set(imports)),
        functions=functions,
        classes=classes,
        executable_lines=extract_executable_lines(tree),
        quality_issues=quality_issues,
        security_findings=security_findings,
    )


def _collect_test_references(test_files: List[Path]) -> Dict[str, List[str]]:
    """Map referenced symbol names and test-name targets to the test names referencing them."""
    refs: Dict[str, List[str]] = {}

    def record(symbol: str, test_label: str) -> None:
        bucket = refs.setdefault(symbol, [])
        if test_label not in bucket:
            bucket.append(test_label)

    for tf in test_files:
        try:
            source = tf.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(tf))
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue

        imported_aliases: Dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    local = alias.asname or alias.name
                    imported_aliases[local] = alias.name
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    local = alias.asname or alias.name.split(".")[0]
                    imported_aliases[local] = alias.name

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                test_label = f"{tf.name}::{node.name}"
                stripped = node.name[5:]
                if stripped:
                    record(stripped, test_label)
                    parts = stripped.split("_")
                    for end in range(1, len(parts) + 1):
                        record("_".join(parts[:end]), test_label)
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Call):
                        if isinstance(inner.func, ast.Name):
                            target = imported_aliases.get(inner.func.id, inner.func.id)
                            record(target, test_label)
                            record(inner.func.id, test_label)
                        elif isinstance(inner.func, ast.Attribute):
                            record(inner.func.attr, test_label)
                            if isinstance(inner.func.value, ast.Name):
                                base = imported_aliases.get(inner.func.value.id, inner.func.value.id)
                                record(f"{base}.{inner.func.attr}", test_label)
                    elif isinstance(inner, ast.Name) and inner.id in imported_aliases:
                        record(imported_aliases[inner.id], test_label)

    return refs


def build_call_graphs(modules: List[ModuleInfo]) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Build forward and reverse call graphs across *modules*.

    Returns ``(forward_graph, reverse_graph)`` keyed by ``module.qualname``.
    """
    short_to_full: Dict[str, List[str]] = {}
    for mod in modules:
        for fn in mod.all_functions:
            full = f"{mod.module_name}.{fn.qualname}"
            short_to_full.setdefault(fn.name, []).append(full)
            short_to_full.setdefault(fn.qualname, []).append(full)

    forward: Dict[str, List[str]] = {}
    reverse: Dict[str, List[str]] = {}

    for mod in modules:
        for fn in mod.all_functions:
            caller = f"{mod.module_name}.{fn.qualname}"
            callees: List[str] = []
            for call_expr in fn.calls:
                short = call_expr.split(".")[-1]
                for target in short_to_full.get(call_expr, short_to_full.get(short, [])):
                    if target != caller and target not in callees:
                        callees.append(target)
                        rev_list = reverse.setdefault(target, [])
                        if caller not in rev_list:
                            rev_list.append(caller)
            forward[caller] = callees
            reverse.setdefault(caller, [])

    return forward, reverse


def scan_project(
    project_root: Path | str,
    *,
    include_private: bool = False,
    ignore_dirs: Optional[Set[str]] = None,
) -> Tuple[List[ModuleInfo], List[Path]]:
    """Scan all source modules and test files in *project_root* and map static test references."""
    root = Path(project_root).resolve()
    source_files, test_files = discover_python_files(root, ignore_dirs=ignore_dirs)
    modules = [
        scan_module(sf, root, include_private=include_private)
        for sf in source_files
    ]
    refs = _collect_test_references(test_files)

    # Detect unused top-level functions across project
    all_called_names: Set[str] = set()
    for mod in modules:
        for fn in mod.all_functions:
            for c in fn.calls:
                all_called_names.add(c.split(".")[-1])
    for mod in modules:
        for fn in mod.functions:
            if not fn.is_private and fn.name not in all_called_names and not refs.get(fn.name):
                if mod.module_name != "__main__" and not fn.decorators:
                    mod.quality_issues.append(
                        QualityIssue(
                            severity="info",
                            code="QP007",
                            message=f"Function '{fn.name}' has no internal callers or tests",
                            file_path=mod.file_path,
                            line_number=fn.start_line,
                            symbol=fn.qualname,
                            suggestion="Add unit tests or verify whether this API is unused.",
                        )
                    )

    for mod in modules:
        for fn in mod.all_functions:
            matched: List[str] = []
            candidates = [fn.name, fn.qualname, f"{mod.module_name}.{fn.qualname}"]
            for key in candidates:
                for label in refs.get(key, []):
                    if label not in matched:
                        matched.append(label)
            fn.matched_tests = matched
            fn.has_static_test = len(matched) > 0

    return modules, test_files


def identify_untested_functions(
    modules: List[ModuleInfo],
    *,
    coverage_threshold: float = 0.0,
) -> List[FunctionInfo]:
    """Return functions considered untested or below *coverage_threshold*."""
    untested: List[FunctionInfo] = []
    for mod in modules:
        for fn in mod.all_functions:
            if fn.coverage_percent is not None:
                if fn.coverage_percent <= coverage_threshold:
                    untested.append(fn)
            elif not fn.has_static_test:
                untested.append(fn)
    untested.sort(key=lambda f: (-f.complexity, f.file_path, f.start_line))
    return untested
