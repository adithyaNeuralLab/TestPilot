"""Offline intelligent unit-test template and edge-case test generator."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from .edge_cases import default_value_for_param, detect_edge_cases_for_function
from .models import ClassInfo, EdgeCase, FunctionInfo, GeneratedTestFile, ModuleInfo, ParameterInfo


def _sanitize_identifier(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"case_{cleaned}"
    return cleaned.lower()


def _format_call_args(params: List[ParameterInfo], overrides: Optional[Dict[str, str]] = None) -> str:
    """Format positional/keyword arguments for calling a function or constructor."""
    overrides = overrides or {}
    parts: List[str] = []
    for p in params:
        if p.kind in {"vararg", "kwarg"}:
            continue
        val = overrides.get(p.name, default_value_for_param(p))
        if p.kind == "posonly":
            parts.append(val)
        elif p.kind == "kwonly":
            parts.append(f"{p.name}={val}")
        else:
            parts.append(f"{p.name}={val}")
    return ", ".join(parts)


def _return_assertion_lines(fn: FunctionInfo, result_var: str, framework: str, indent: str) -> List[str]:
    ret = (fn.return_annotation or "").replace("typing.", "").strip()
    ret_lower = ret.lower()
    lines: List[str] = []

    type_map = {
        "int": "int",
        "float": "float",
        "str": "str",
        "bool": "bool",
        "list": "list",
        "dict": "dict",
        "set": "set",
        "tuple": "tuple",
    }
    base_type = ret_lower.split("[")[0].strip()
    if ret == "None":
        if framework == "unittest":
            lines.append(f"{indent}self.assertIsNone({result_var})")
        else:
            lines.append(f"{indent}assert {result_var} is None")
    elif base_type in type_map:
        py_type = type_map[base_type]
        if framework == "unittest":
            lines.append(f"{indent}self.assertIsInstance({result_var}, {py_type})")
        else:
            lines.append(f"{indent}assert isinstance({result_var}, {py_type})")
    else:
        if framework == "unittest":
            lines.append(f"{indent}# TODO: replace with domain-specific assertion for {fn.qualname}")
            lines.append(f"{indent}self.assertTrue({result_var} is not None or {result_var} is None)")
        else:
            lines.append(f"{indent}# TODO: replace with domain-specific assertion for {fn.qualname}")
            lines.append(f"{indent}assert {result_var} is not None or {result_var} is None")
    return lines


def _is_standard_exception(name: Optional[str]) -> bool:
    if not name:
        return False
    base = name.split(".")[-1]
    builtins_obj = __builtins__ if isinstance(__builtins__, dict) else vars(__builtins__)
    obj = builtins_obj.get(base)
    return isinstance(obj, type) and issubclass(obj, BaseException)


def _build_call_expr(
    fn: FunctionInfo,
    cls_info: Optional[ClassInfo],
    overrides: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], str]:
    """Return ``(setup_lines, call_expression)`` for invoking *fn*."""
    setup: List[str] = []
    arg_str = _format_call_args(fn.parameters, overrides)
    if fn.is_method and cls_info is not None:
        if "staticmethod" in fn.decorators or "classmethod" in fn.decorators:
            target = f"{cls_info.name}.{fn.name}"
        else:
            init_args = _format_call_args(cls_info.init_params)
            setup.append(f"instance = {cls_info.name}({init_args})")
            target = f"instance.{fn.name}"
    else:
        target = fn.name

    call_expr = f"{target}({arg_str})"
    if fn.is_async:
        call_expr = f"asyncio.run({call_expr})"
    return setup, call_expr


def _render_function_tests(
    fn: FunctionInfo,
    cls_info: Optional[ClassInfo],
    *,
    framework: str,
    max_edge_cases: int,
    indent: str,
) -> Tuple[List[Tuple[str, List[str]]], int]:
    """Build ``[(method_name, code_lines), ...]`` for *fn* and its edge cases."""
    methods: List[Tuple[str, List[str]]] = []
    prefix = f"{_sanitize_identifier(cls_info.name)}_" if cls_info else ""
    fn_slug = _sanitize_identifier(fn.name)
    self_arg = "self" if framework == "unittest" else ""

    # 1. Baseline happy-path test
    base_name = f"test_{prefix}{fn_slug}_basic"
    setup_lines, call_expr = _build_call_expr(fn, cls_info)
    body_indent = indent + "    "
    lines = [
        f"{indent}def {base_name}({self_arg}):",
        f'{body_indent}"""Auto-generated baseline test for {fn.qualname}."""',
    ]
    for s in setup_lines:
        lines.append(f"{body_indent}{s}")
    lines.append(f"{body_indent}result = {call_expr}")
    lines.extend(_return_assertion_lines(fn, "result", framework, body_indent))
    methods.append((base_name, lines))

    # 2. Edge-case tests
    edge_count = 0
    for idx, case in enumerate(fn.edge_cases[:max_edge_cases], start=1):
        edge_count += 1
        cat_slug = _sanitize_identifier(case.category)
        param_slug = f"_{_sanitize_identifier(case.param_name)}" if case.param_name else ""
        test_name = f"test_{prefix}{fn_slug}_edge_{idx}_{cat_slug}{param_slug}"
        c_setup, c_call = _build_call_expr(fn, cls_info, overrides=case.sample_args)
        c_lines = [
            f"{indent}def {test_name}({self_arg}):",
            f'{body_indent}"""Edge case ({case.category}): {case.description}."""',
        ]
        for s in c_setup:
            c_lines.append(f"{body_indent}{s}")

        if case.expected_exception and _is_standard_exception(case.expected_exception):
            exc = case.expected_exception.split(".")[-1]
            if framework == "unittest":
                c_lines.append(f"{body_indent}with self.assertRaises({exc}):")
            else:
                c_lines.append(f"{body_indent}with pytest.raises({exc}):")
            c_lines.append(f"{body_indent}    {c_call}")
        else:
            c_lines.append(f"{body_indent}try:")
            c_lines.append(f"{body_indent}    result = {c_call}")
            c_lines.extend(_return_assertion_lines(fn, "result", framework, body_indent + "    "))
            c_lines.append(f"{body_indent}except (ValueError, TypeError, ZeroDivisionError, IndexError, KeyError) as exc:")
            c_lines.append(f"{body_indent}    # Edge case triggered expected/guard exception: {{exc}}")
            if framework == "unittest":
                c_lines.append(f"{body_indent}    self.assertIsInstance(exc, Exception)")
            else:
                c_lines.append(f"{body_indent}    assert isinstance(exc, Exception)")
        methods.append((test_name, c_lines))

    return methods, edge_count


def _existing_test_names(test_path: Path) -> Set[str]:
    try:
        tree = ast.parse(test_path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return set()
    names: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            names.add(node.name)
    return names


def _target_test_file(module: ModuleInfo, output_dir: Path) -> Path:
    flat_name = module.module_name.replace(".", "_")
    return output_dir / f"test_{flat_name}.py"


def generate_tests_for_module(
    module: ModuleInfo,
    *,
    output_dir: Path,
    framework: str = "unittest",
    only_untested: bool = True,
    max_edge_cases: int = 6,
    overwrite: bool = False,
    dry_run: bool = False,
) -> Optional[GeneratedTestFile]:
    """Generate or update a unit-test file for *module*."""
    if module.parse_error:
        return None

    cls_lookup: Dict[str, ClassInfo] = {c.name: c for c in module.classes}
    targets: List[FunctionInfo] = []
    for fn in module.all_functions:
        if fn.name == "__init__":
            continue
        if only_untested and fn.is_tested:
            continue
        targets.append(fn)

    if not targets:
        return None

    ast_cache: Dict[str, ast.Module] = {}
    for fn in targets:
        if not fn.edge_cases:
            fn.edge_cases = detect_edge_cases_for_function(fn, ast_cache=ast_cache)

    output_dir.mkdir(parents=True, exist_ok=True)
    test_path = _target_test_file(module, output_dir)

    imports_needed: List[str] = []
    seen_imports: Set[str] = set()
    needs_asyncio = any(fn.is_async for fn in targets)
    uses_path = any(
        "Path(" in val
        for fn in targets
        for val in (
            [default_value_for_param(p) for p in fn.parameters]
            + [v for ec in fn.edge_cases[:max_edge_cases] for v in ec.sample_args.values()]
        )
    )

    for fn in targets:
        sym = fn.class_name if fn.class_name else fn.name
        if sym not in seen_imports:
            seen_imports.add(sym)
            imports_needed.append(sym)

    indent = "    " if framework == "unittest" else ""
    all_methods: List[Tuple[str, List[str]]] = []
    total_edges = 0
    for fn in targets:
        cls_info = cls_lookup.get(fn.class_name) if fn.class_name else None
        rendered, edge_cnt = _render_function_tests(
            fn,
            cls_info,
            framework=framework,
            max_edge_cases=max_edge_cases,
            indent=indent,
        )
        all_methods.extend(rendered)
        total_edges += edge_cnt

    if test_path.exists() and not overwrite:
        existing = _existing_test_names(test_path)
        new_methods = [(name, lines) for name, lines in all_methods if name not in existing]
        if not new_methods:
            return None
        existing_text = test_path.read_text(encoding="utf-8")
        appended_blocks = "\n\n".join("\n".join(lines) for _, lines in new_methods)
        if framework == "unittest" and "if __name__ == '__main__':" in existing_text:
            marker = "if __name__ == '__main__':"
            head, tail = existing_text.split(marker, 1)
            new_content = head.rstrip() + "\n\n" + appended_blocks + "\n\n\n" + marker + tail
        elif framework == "unittest" and 'if __name__ == "__main__":' in existing_text:
            marker = 'if __name__ == "__main__":'
            head, tail = existing_text.split(marker, 1)
            new_content = head.rstrip() + "\n\n" + appended_blocks + "\n\n\n" + marker + tail
        else:
            new_content = existing_text.rstrip() + "\n\n" + appended_blocks + "\n"

        if not dry_run:
            test_path.write_text(new_content, encoding="utf-8")
        return GeneratedTestFile(
            source_file=module.file_path,
            test_file=str(test_path),
            functions_targeted=[fn.qualname for fn in targets],
            edge_cases_included=total_edges,
            created=False,
            updated=True,
            content=new_content,
        )

    # Fresh file generation
    header: List[str] = [
        f'"""Automated unit tests for `{module.module_name}` generated by TestPilot."""',
        "",
        "from __future__ import annotations",
        "",
    ]
    if needs_asyncio:
        header.append("import asyncio")
    if uses_path:
        header.append("from pathlib import Path")
    if framework == "unittest":
        header.append("import unittest")
    else:
        header.append("import pytest")

    header.append(f"from {module.module_name} import {', '.join(imports_needed)}")
    header.append("")
    header.append("")

    if framework == "unittest":
        cls_title = "".join(part.capitalize() for part in module.module_name.split("."))
        header.append(f"class Test{cls_title}Pilot(unittest.TestCase):")
        header.append(f'    """Generated tests for {module.module_name}."""')
        header.append("")
        body_blocks = "\n\n".join("\n".join(lines) for _, lines in all_methods)
        footer = [
            "",
            "",
            'if __name__ == "__main__":',
            "    unittest.main()",
            "",
        ]
        content = "\n".join(header) + body_blocks + "\n" + "\n".join(footer)
    else:
        body_blocks = "\n\n\n".join("\n".join(lines) for _, lines in all_methods)
        content = "\n".join(header) + body_blocks + "\n"

    if not dry_run:
        test_path.write_text(content, encoding="utf-8")

    return GeneratedTestFile(
        source_file=module.file_path,
        test_file=str(test_path),
        functions_targeted=[fn.qualname for fn in targets],
        edge_cases_included=total_edges,
        created=True,
        updated=False,
        content=content,
    )


def generate_tests(
    modules: List[ModuleInfo],
    project_root: Path | str,
    *,
    output_dir: Optional[Path | str] = None,
    framework: str = "unittest",
    only_untested: bool = True,
    max_edge_cases: int = 6,
    overwrite: bool = False,
    dry_run: bool = False,
) -> List[GeneratedTestFile]:
    """Generate unit-test templates for all qualifying modules."""
    root = Path(project_root).resolve()
    target_dir = Path(output_dir).resolve() if output_dir else (root / "tests")
    generated: List[GeneratedTestFile] = []
    for mod in modules:
        res = generate_tests_for_module(
            mod,
            output_dir=target_dir,
            framework=framework,
            only_untested=only_untested,
            max_edge_cases=max_edge_cases,
            overwrite=overwrite,
            dry_run=dry_run,
        )
        if res is not None:
            generated.append(res)
    return generated
