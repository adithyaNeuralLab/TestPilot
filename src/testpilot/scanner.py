"""Offline AST source code scanner and static test-mapping engine."""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

from .models import ClassInfo, FunctionInfo, ModuleInfo, ParameterInfo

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
    """Discover Python source files and test files under *root*.

    Returns ``(source_files, test_files)`` sorted deterministically.
    """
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
                # Definition header line executes when defined
                lines.add(stmt.lineno)
                if isinstance(node, ast.Module):
                    # At module level, also descend so module coverage includes inner lines
                    _visit_stmts(stmt.body, skip_doc=True)
                else:
                    # Inside a function, inner defs execute their body only when called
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


def _infer_param_types_from_body(param_name: str, func_node: ast.AST) -> List[str]:
    """Heuristically infer expected parameter types from AST operations on *param_name*."""
    inferred: List[str] = []

    def add(type_name: str) -> None:
        if type_name not in inferred:
            inferred.append(type_name)

    for node in ast.walk(func_node):
        if isinstance(node, ast.BinOp):
            names = {
                n.id
                for n in (node.left, node.right)
                if isinstance(n, ast.Name)
            }
            if param_name in names:
                if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Sub)):
                    add("int")
                elif isinstance(node.op, ast.Add):
                    other = node.right if isinstance(node.left, ast.Name) and node.left.id == param_name else node.left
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
                        if node.func.id == "sum":
                            add("list[int]")
                        else:
                            add("list")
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
            if isinstance(child.exc, ast.Call):
                exc_name = _safe_unparse(child.exc.func)
            else:
                exc_name = _safe_unparse(child.exc)
            if exc_name and exc_name not in raises:
                raises.append(exc_name)
    return raises


def _build_function_info(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    module_name: str,
    file_path: str,
    class_name: Optional[str] = None,
) -> FunctionInfo:
    decorators = [_safe_unparse(d) or "" for d in node.decorator_list]
    is_method = class_name is not None
    qualname = f"{class_name}.{node.name}" if class_name else node.name
    is_private = node.name.startswith("_")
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
        is_method=is_method,
        class_name=class_name,
        decorators=decorators,
        raises=_extract_raises(node),
        complexity=compute_complexity(node),
        executable_lines=extract_executable_lines(node),
        is_private=is_private,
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

    functions: List[FunctionInfo] = []
    classes: List[ClassInfo] = []

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn = _build_function_info(
                stmt,
                module_name=module_name,
                file_path=str(file_path),
            )
            if include_private or not fn.is_private:
                functions.append(fn)
        elif isinstance(stmt, ast.ClassDef):
            if not include_private and stmt.name.startswith("_"):
                continue
            methods: List[FunctionInfo] = []
            init_params: List[ParameterInfo] = []
            for item in stmt.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name == "__init__":
                        init_params = _extract_parameters(item, is_method=True)
                    fn = _build_function_info(
                        item,
                        module_name=module_name,
                        file_path=str(file_path),
                        class_name=stmt.name,
                    )
                    if include_private or (not fn.is_private):
                        methods.append(fn)
            classes.append(
                ClassInfo(
                    name=stmt.name,
                    file_path=str(file_path),
                    start_line=stmt.lineno,
                    end_line=getattr(stmt, "end_lineno", stmt.lineno),
                    bases=[_safe_unparse(b) or "" for b in stmt.bases],
                    docstring=ast.get_docstring(stmt),
                    init_params=init_params,
                    methods=methods,
                )
            )

    return ModuleInfo(
        file_path=str(file_path),
        module_name=module_name,
        docstring=ast.get_docstring(tree),
        functions=functions,
        classes=classes,
        executable_lines=extract_executable_lines(tree),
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
                # Heuristic: test_foo_bar -> foo_bar / foo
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

    for mod in modules:
        for fn in mod.all_functions:
            matched: List[str] = []
            candidates = [fn.name, fn.qualname, f"{mod.module_name}.{fn.qualname}"]
            for key in candidates:
                for label in refs.get(key, []):
                    if label not in matched:
                        matched.append(label)
            if fn.class_name:
                for label in refs.get(fn.class_name, []):
                    # Only treat class instantiation as matching if method name also appears
                    pass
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

