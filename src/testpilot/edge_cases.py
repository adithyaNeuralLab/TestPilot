"""Offline AST, symbolic, security, recursion, and plugin edge-case detector."""

from __future__ import annotations

import ast
import importlib
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from .models import EdgeCase, FunctionInfo, ModuleInfo, ParameterInfo
from .plugins import DEFAULT_REGISTRY
from .symbolic import generate_symbolic_cases, partition_input_domains


def _clean_ann(ann: Optional[str]) -> str:
    if not ann:
        return ""
    return re.sub(r"\b(?:typing_extensions|typing|te|t)\.", "", ann).strip()


def default_value_for_param(param: ParameterInfo) -> str:
    """Synthesize a sensible default Python literal expression for *param*."""
    if param.has_default and param.default is not None:
        return param.default

    ann = _clean_ann(param.annotation)
    ann_lower = ann.lower()
    inferred = [t.lower() for t in param.inferred_types]
    name_lower = param.name.lower()

    if ann_lower in {"int", "int | none", "supportsindex"}:
        return "1"
    if ann_lower in {"float", "float | none"}:
        return "1.0"
    if ann_lower in {"bool", "bool | none"}:
        return "True"
    if ann_lower in {"str", "str | none"}:
        if "email" in name_lower:
            return "'user@example.com'"
        if "url" in name_lower:
            return "'https://example.com'"
        if "path" in name_lower or "file" in name_lower:
            return "'sample.txt'"
        return "'sample'"
    if ann_lower.startswith(("list", "sequence", "iterable", "collection")):
        if "str" in ann_lower:
            return "['a', 'b']"
        return "['a', 'b']" if "iterable" in ann_lower else "[1, 2]"
    if ann_lower.startswith(("dict", "mapping")):
        return "{'key': 'value'}"
    if ann_lower.startswith("set"):
        return "{1, 2}"
    if ann_lower.startswith("tuple"):
        return "(1, 2)"
    if ann_lower in {"path", "pathlib.path"}:
        return "Path('.')"
    if ann_lower.startswith("optional["):
        inner = ann[len("Optional[") : -1]
        inner_param = ParameterInfo(name=param.name, annotation=inner, inferred_types=param.inferred_types)
        return default_value_for_param(inner_param)
    if "|" in ann and "None" in ann:
        first = [p.strip() for p in ann.split("|") if p.strip() != "None"][0]
        return default_value_for_param(ParameterInfo(name=param.name, annotation=first))

    if "bool" in inferred:
        return "True"
    if "float" in inferred:
        return "1.0"
    if "int" in inferred:
        return "1"
    if "str" in inferred:
        return "'sample'"
    if "list[int]" in inferred or "list" in inferred:
        return "[1, 2]"
    if "dict" in inferred:
        return "{'key': 'value'}"
    if "set" in inferred:
        return "{1, 2}"
    if "path" in inferred:
        return "Path('.')"

    if any(tok in name_lower for tok in ("count", "num", "size", "limit", "index", "idx", "age", "year", "port", "width", "height", "depth", "length", "step", "offset", "start", "stop")) or name_lower in {"n", "k", "i", "j", "x", "y", "a", "b"}:
        return "1"
    if any(tok in name_lower for tok in ("rate", "ratio", "price", "score", "weight", "amount", "discount")):
        return "1.0"
    if any(tok in name_lower for tok in ("is_", "has_", "allow", "enable", "flag", "strict")):
        return "True"
    if any(tok in name_lower for tok in ("items", "values", "nums", "elements", "records", "rows", "lines", "list", "iterable", "seq")):
        return "['a', 'b']" if "iterable" in name_lower else "[1, 2]"
    if any(tok in name_lower for tok in ("mapping", "config", "params", "headers", "data", "payload", "dict")):
        return "{'key': 'value'}"
    if any(tok in name_lower for tok in ("text", "name", "msg", "message", "query", "pattern", "prefix", "suffix", "word", "s", "value", "val")):
        return "'sample'"

    return "None"


def _build_base_args(params: List[ParameterInfo]) -> Dict[str, str]:
    base: Dict[str, str] = {}
    for p in params:
        if p.kind in {"vararg", "kwarg"}:
            continue
        base[p.name] = default_value_for_param(p)
    return base


def _find_function_ast(
    file_path: str,
    qualname: str,
    ast_cache: Dict[str, ast.Module],
) -> Optional[ast.FunctionDef | ast.AsyncFunctionDef]:
    if file_path not in ast_cache:
        try:
            src = Path(file_path).read_text(encoding="utf-8")
            ast_cache[file_path] = ast.parse(src, filename=file_path)
        except (OSError, SyntaxError, UnicodeDecodeError):
            return None

    tree = ast_cache[file_path]
    parts = qualname.split(".")
    if len(parts) == 1:
        for stmt in tree.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == parts[0]:
                return stmt
    elif len(parts) == 2:
        cls_name, method_name = parts
        for stmt in tree.body:
            if isinstance(stmt, ast.ClassDef) and stmt.name == cls_name:
                for item in stmt.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and item.name == method_name:
                        return item
    return None


def _is_numeric_param(param: ParameterInfo) -> bool:
    ann = (param.annotation or "").lower()
    if any(t in ann for t in ("int", "float")):
        return True
    if any(t in param.inferred_types for t in ("int", "float")):
        return True
    if param.default is not None and param.default.lstrip("-").replace(".", "", 1).isdigit():
        return True
    return False


def _is_str_param(param: ParameterInfo) -> bool:
    ann = (param.annotation or "").lower()
    if "str" in ann or "str" in param.inferred_types:
        return True
    if param.default is not None and param.default.startswith(("'", '"')):
        return True
    return False


def _is_collection_param(param: ParameterInfo) -> Optional[str]:
    ann = (param.annotation or "").lower()
    for kind in ("list", "dict", "set", "tuple"):
        if ann.startswith(kind):
            return kind
    if ann.startswith(("sequence", "iterable", "collection")):
        return "list"
    if ann.startswith("mapping"):
        return "dict"
    for t in param.inferred_types:
        if t.startswith("list"):
            return "list"
        if t in {"dict", "set", "tuple"}:
            return t
    return None


def _is_optional_param(param: ParameterInfo) -> bool:
    ann = param.annotation or ""
    return "Optional[" in ann or "| None" in ann or "None |" in ann or param.default == "None" or "Optional" in param.inferred_types


def _match_guard_to_edge_value(
    test_node: ast.AST,
    param_names: Set[str],
) -> Optional[Tuple[str, str, str]]:
    if isinstance(test_node, ast.Compare) and len(test_node.ops) == 1 and len(test_node.comparators) == 1:
        left, op, right = test_node.left, test_node.ops[0], test_node.comparators[0]
        if isinstance(left, ast.Name) and left.id in param_names:
            pname = left.id
            if isinstance(op, ast.Is) and isinstance(right, ast.Constant) and right.value is None:
                return pname, "None", f"Triggers `{pname} is None` guard"
            if isinstance(op, ast.Eq) and isinstance(right, ast.Constant):
                return pname, repr(right.value), f"Triggers `{pname} == {right.value!r}` guard"
            if isinstance(op, ast.Lt) and isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                val = right.value - 1 if isinstance(right.value, int) else round(right.value - 1.0, 4)
                return pname, repr(val), f"Triggers `{pname} < {right.value!r}` guard"
            if isinstance(op, ast.LtE) and isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                return pname, repr(right.value), f"Triggers `{pname} <= {right.value!r}` guard"
            if isinstance(op, ast.Gt) and isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                val = right.value + 1 if isinstance(right.value, int) else round(right.value + 1.0, 4)
                return pname, repr(val), f"Triggers `{pname} > {right.value!r}` guard"
            if isinstance(op, ast.GtE) and isinstance(right, ast.Constant) and isinstance(right.value, (int, float)):
                return pname, repr(right.value), f"Triggers `{pname} >= {right.value!r}` guard"
    elif isinstance(test_node, ast.UnaryOp) and isinstance(test_node.op, ast.Not):
        if isinstance(test_node.operand, ast.Name) and test_node.operand.id in param_names:
            return test_node.operand.id, "None", f"Triggers `not {test_node.operand.id}` guard"
        if (
            isinstance(test_node.operand, ast.Call)
            and isinstance(test_node.operand.func, ast.Name)
            and test_node.operand.func.id == "len"
            and test_node.operand.args
            and isinstance(test_node.operand.args[0], ast.Name)
            and test_node.operand.args[0].id in param_names
        ):
            pname = test_node.operand.args[0].id
            return pname, "[]", f"Triggers `not len({pname})` guard"
    return None


def detect_edge_cases_for_function(
    fn: FunctionInfo,
    *,
    ast_cache: Optional[Dict[str, ast.Module]] = None,
    include_symbolic: bool = True,
    include_security: bool = True,
) -> List[EdgeCase]:
    """Detect heuristic, symbolic, security, recursion, and plugin edge cases for *fn*."""
    cache = ast_cache if ast_cache is not None else {}
    func_node = _find_function_ast(fn.file_path, fn.qualname, cache)
    params_by_name: Dict[str, ParameterInfo] = {
        p.name: p for p in fn.parameters if p.kind not in {"vararg", "kwarg"}
    }
    param_names = set(params_by_name.keys())
    base_args = _build_base_args(fn.parameters)

    detected: List[EdgeCase] = []
    seen: Set[Tuple[str, Optional[str], Tuple[Tuple[str, str], ...]]] = set()

    def push_case(ec: EdgeCase) -> None:
        sig = (ec.category, ec.param_name, tuple(sorted(ec.sample_args.items())))
        if sig not in seen:
            seen.add(sig)
            detected.append(ec)

    def add_case(
        category: str,
        description: str,
        param_name: Optional[str],
        override_val: Optional[str],
        *,
        expected_exception: Optional[str] = None,
        rationale: str = "",
        line_number: Optional[int] = None,
        source: str = "heuristic",
    ) -> None:
        args = dict(base_args)
        if param_name is not None and override_val is not None and param_name in args:
            args[param_name] = override_val
        push_case(
            EdgeCase(
                category=category,
                description=description,
                param_name=param_name,
                sample_args=args,
                expected_exception=expected_exception,
                rationale=rationale,
                line_number=line_number,
                source=source,
            )
        )

    # 1. Symbolic execution & constraint solving
    if include_symbolic and func_node is not None:
        for sc in generate_symbolic_cases(fn, func_node, base_args):
            push_case(sc)

    # 2. Parameter signature edge cases
    for p in fn.parameters:
        if p.kind in {"vararg", "kwarg"}:
            continue
        if _is_optional_param(p):
            add_case(
                "none_input",
                f"Pass None for optional parameter '{p.name}'",
                p.name,
                "None",
                rationale="Parameter accepts None or has default None",
                line_number=fn.start_line,
            )
        if _is_numeric_param(p):
            add_case(
                "numeric_zero",
                f"Zero value for '{p.name}'",
                p.name,
                "0.0" if (p.annotation or "").lower() == "float" else "0",
                rationale="Zero often triggers boundary or division bugs",
                line_number=fn.start_line,
            )
            add_case(
                "negative_number",
                f"Negative value for '{p.name}'",
                p.name,
                "-1.0" if (p.annotation or "").lower() == "float" else "-1",
                rationale="Negative numbers test sign handling and validation",
                line_number=fn.start_line,
            )
        if _is_str_param(p):
            add_case(
                "empty_string",
                f"Empty string for '{p.name}'",
                p.name,
                "''",
                rationale="Empty string tests length/strip/index assumptions",
                line_number=fn.start_line,
            )
            add_case(
                "whitespace_string",
                f"Whitespace-only string for '{p.name}'",
                p.name,
                "'   '",
                rationale="Whitespace tests trimming and blank-input validation",
                line_number=fn.start_line,
            )
            add_case(
                "unicode_string",
                f"Unicode characters for '{p.name}'",
                p.name,
                "'café_🚀'",
                rationale="Non-ASCII input verifies encoding and string handling",
                line_number=fn.start_line,
            )
            if include_security:
                pname_low = p.name.lower()
                if any(k in pname_low for k in ("path", "file", "dir", "name", "url")):
                    add_case(
                        "security_path_traversal",
                        f"Path traversal payload for '{p.name}'",
                        p.name,
                        "'../../etc/passwd'",
                        rationale="Security test for directory traversal sanitization",
                        line_number=fn.start_line,
                        source="security",
                    )
                if any(k in pname_low for k in ("query", "sql", "cmd", "command", "expr", "input")):
                    add_case(
                        "security_injection",
                        f"Injection payload for '{p.name}'",
                        p.name,
                        "\"'; DROP TABLE users; --\"",
                        rationale="Security test for injection resistance",
                        line_number=fn.start_line,
                        source="security",
                    )
        coll = _is_collection_param(p)
        if coll:
            empty_lit = {"list": "[]", "dict": "{}", "set": "set()", "tuple": "()"}[coll]
            single_lit = {"list": "[1]", "dict": "{'k': 1}", "set": "{1}", "tuple": "(1,)"}[coll]
            add_case(
                "empty_collection",
                f"Empty {coll} for '{p.name}'",
                p.name,
                empty_lit,
                rationale=f"Empty {coll} exercises zero-iteration and indexing guards",
                line_number=fn.start_line,
            )
            add_case(
                "single_element",
                f"Single-element {coll} for '{p.name}'",
                p.name,
                single_lit,
                rationale=f"Single-element {coll} tests loop/pairwise boundary logic",
                line_number=fn.start_line,
            )
            if coll == "dict":
                add_case(
                    "nested_structure",
                    f"Deeply nested dict for '{p.name}'",
                    p.name,
                    "{'a': {'b': {'c': [1, 2, 3]}}}",
                    rationale="Tests nested structure traversal",
                    line_number=fn.start_line,
                    source="recursion",
                )
        if (p.annotation or "").lower() == "bool" or "bool" in p.inferred_types:
            add_case(
                "boolean_false",
                f"Boolean False branch for '{p.name}'",
                p.name,
                "False",
                rationale="Exercises False branch",
                line_number=fn.start_line,
            )

    # 3. Recursion / deep nesting edge cases
    if fn.is_recursive:
        for p in fn.parameters:
            if _is_numeric_param(p):
                add_case(
                    "recursion_base_case",
                    f"Recursive base case (0) for '{p.name}'",
                    p.name,
                    "0",
                    rationale="Recursive function base termination check",
                    line_number=fn.start_line,
                    source="recursion",
                )
                add_case(
                    "recursion_deep",
                    f"Moderate recursion depth (15) for '{p.name}'",
                    p.name,
                    "15",
                    rationale="Verifies recursive depth without stack overflow",
                    line_number=fn.start_line,
                    source="recursion",
                )
                break

    if func_node is not None:
        parent_map: Dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(func_node):
            for child in ast.iter_child_nodes(parent):
                parent_map[child] = parent

        for node in ast.walk(func_node):
            if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
                denom_names = [
                    n.id for n in ast.walk(node.right) if isinstance(n, ast.Name) and n.id in param_names
                ]
                for pname in denom_names:
                    add_case(
                        "zero_division",
                        f"Zero divisor for '{pname}' in division/modulo",
                        pname,
                        "0",
                        rationale=f"Line {node.lineno} divides by '{pname}'",
                        line_number=node.lineno,
                    )
            elif isinstance(node, ast.Compare) and len(node.ops) == 1 and len(node.comparators) == 1:
                left, op, right = node.left, node.ops[0], node.comparators[0]
                if isinstance(left, ast.Name) and left.id in param_names:
                    pname = left.id
                    if isinstance(right, ast.Constant):
                        val = right.value
                        if isinstance(val, bool):
                            add_case(
                                "boolean_branch",
                                f"Boolean {not val!r} for '{pname}'",
                                pname,
                                repr(not val),
                                rationale=f"Tests opposite of `{pname} == {val!r}` on line {node.lineno}",
                                line_number=node.lineno,
                            )
                        elif isinstance(val, (int, float)):
                            step = 1 if isinstance(val, int) else 0.5
                            for label, bval in (("below", val - step), ("exact", val), ("above", val + step)):
                                add_case(
                                    "boundary",
                                    f"Boundary ({label} {val!r}) for '{pname}'",
                                    pname,
                                    repr(bval),
                                    rationale=f"Comparison `{ast.unparse(node)}` at line {node.lineno}",
                                    line_number=node.lineno,
                                )
                        elif isinstance(val, str):
                            add_case(
                                "string_match",
                                f"Exact match {val!r} for '{pname}'",
                                pname,
                                repr(val),
                                rationale=f"Matches branch `{ast.unparse(node)}` at line {node.lineno}",
                                line_number=node.lineno,
                            )
                    elif isinstance(op, (ast.Is, ast.IsNot)) and isinstance(right, ast.Constant) and right.value is None:
                        add_case(
                            "none_input",
                            f"None check for '{pname}'",
                            pname,
                            "None",
                            rationale=f"Explicit None check at line {node.lineno}",
                            line_number=node.lineno,
                        )
            elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in param_names:
                pname = node.value.id
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                    add_case(
                        "empty_collection",
                        f"Empty sequence for indexed parameter '{pname}'",
                        pname,
                        "[]",
                        rationale=f"Line {node.lineno} indexes `{pname}[{node.slice.value}]`",
                        line_number=node.lineno,
                    )
            elif isinstance(node, ast.Raise) and node.exc is not None:
                exc_name = (
                    ast.unparse(node.exc.func)
                    if isinstance(node.exc, ast.Call)
                    else ast.unparse(node.exc)
                )
                cur: Optional[ast.AST] = node
                matched_guard: Optional[Tuple[str, str, str]] = None
                while cur in parent_map:
                    parent = parent_map[cur]
                    if isinstance(parent, ast.If):
                        matched_guard = _match_guard_to_edge_value(parent.test, param_names)
                        if matched_guard:
                            break
                    cur = parent
                if matched_guard:
                    pname, val_expr, why = matched_guard
                    if val_expr == "[]" and pname in params_by_name and _is_str_param(params_by_name[pname]):
                        val_expr = "''"
                    add_case(
                        "exception_path",
                        f"Expect {exc_name} when {pname}={val_expr}",
                        pname,
                        val_expr,
                        expected_exception=exc_name,
                        rationale=why,
                        line_number=node.lineno,
                    )

    # 4. Domain partitions (fill in if few cases detected)
    if len(detected) < 3:
        for dc in partition_input_domains(fn):
            push_case(dc)

    # 5. Registered edge-case plugins
    for pec in DEFAULT_REGISTRY.run_edge_case_plugins(fn):
        push_case(pec)

    return detected


def detect_edge_cases(modules: List[ModuleInfo]) -> Dict[str, List[EdgeCase]]:
    """Detect edge cases for every function across *modules*."""
    ast_cache: Dict[str, ast.Module] = {}
    results: Dict[str, List[EdgeCase]] = {}
    for mod in modules:
        for fn in mod.all_functions:
            cases = detect_edge_cases_for_function(fn, ast_cache=ast_cache)
            fn.edge_cases = cases
            results[f"{mod.module_name}.{fn.qualname}"] = cases
    return results


def probe_function_edge_cases(
    fn: FunctionInfo,
    project_root: Path | str,
) -> List[EdgeCase]:
    """Safely invoke *fn* in-process with detected edge-case arguments (offline)."""
    if fn.is_async or fn.is_method or not fn.edge_cases:
        return fn.edge_cases

    root = Path(project_root).resolve()
    search_dirs = [str(root)]
    src_dir = root / "src"
    if src_dir.is_dir():
        search_dirs.insert(0, str(src_dir))

    added: List[str] = []
    for d in search_dirs:
        if d not in sys.path:
            sys.path.insert(0, d)
            added.append(d)

    try:
        mod = importlib.import_module(fn.module_name)
        target = getattr(mod, fn.name, None)
        if not callable(target):
            return fn.edge_cases

        eval_ns: Dict[str, Any] = {"Path": Path}
        for case in fn.edge_cases:
            try:
                kwargs = {
                    k: eval(v, {"__builtins__": __builtins__}, eval_ns)
                    for k, v in case.sample_args.items()
                }
            except Exception:
                continue
            try:
                result = target(**kwargs)
                if case.expected_exception:
                    case.rationale += f" (probed: returned {result!r} instead of raising)"
                else:
                    if case.expected_return_expr is None and isinstance(
                        result, (int, float, str, bool, type(None), list, dict, tuple, set)
                    ):
                        case.expected_return_expr = repr(result)
                    case.rationale += f" (probed: returned {result!r})"
            except Exception as exc:
                exc_type = type(exc).__name__
                if not case.expected_exception:
                    case.expected_exception = exc_type
                    case.rationale += f" (probed: raised {exc_type}: {exc})"
                else:
                    case.rationale += f" (probed: confirmed {exc_type})"
    except Exception:
        pass
    finally:
        for d in added:
            if d in sys.path:
                sys.path.remove(d)

    return fn.edge_cases
