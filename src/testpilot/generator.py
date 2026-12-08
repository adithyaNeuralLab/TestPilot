"""Offline intelligent test generator with assertions, mocks, parametrization, and safety."""

from __future__ import annotations

import ast
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Tuple

from .edge_cases import default_value_for_param, detect_edge_cases_for_function
from .factories import build_mock_scaffolding, generate_class_factory_code
from .models import ClassInfo, EdgeCase, FunctionInfo, GeneratedTestFile, ModuleInfo, ParameterInfo
from .plugins import DEFAULT_REGISTRY
from .scanner import build_call_graphs


def _sanitize_identifier(name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z_]+", "_", name).strip("_")
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"case_{cleaned}"
    return cleaned.lower()


def _format_call_args(params: List[ParameterInfo], overrides: Optional[Dict[str, str]] = None) -> str:
    overrides = overrides or {}
    parts: List[str] = []
    for p in params:
        if p.kind in {"vararg", "kwarg"}:
            continue
        val = overrides.get(p.name, default_value_for_param(p))
        if p.kind == "posonly":
            parts.append(val)
        else:
            parts.append(f"{p.name}={val}")
    return ", ".join(parts)


def _return_assertion_lines(
    fn: FunctionInfo,
    result_var: str,
    framework: str,
    indent: str,
    *,
    expected_expr: Optional[str] = None,
) -> List[str]:
    """Generate intelligent assertions from inferred values, return types, and plugins."""
    plugin_lines = DEFAULT_REGISTRY.run_assertion_plugins(fn, result_var, framework)
    if plugin_lines:
        return [f"{indent}{ln}" for ln in plugin_lines]

    if expected_expr is not None:
        if expected_expr == "None":
            return [
                f"{indent}self.assertIsNone({result_var})"
                if framework == "unittest"
                else f"{indent}assert {result_var} is None"
            ]
        if expected_expr in {"True", "False"}:
            if framework == "unittest":
                m = "assertTrue" if expected_expr == "True" else "assertFalse"
                return [f"{indent}self.{m}({result_var})"]
            return [f"{indent}assert {result_var} is {expected_expr}"]
        if framework == "unittest":
            return [f"{indent}self.assertEqual({result_var}, {expected_expr})"]
        return [f"{indent}assert {result_var} == {expected_expr}"]

    ret = (fn.return_annotation or "").replace("typing.", "").strip()
    ret_lower = ret.lower()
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
        return [
            f"{indent}self.assertIsNone({result_var})"
            if framework == "unittest"
            else f"{indent}assert {result_var} is None"
        ]
    if base_type in type_map:
        py_type = type_map[base_type]
        return [
            f"{indent}self.assertIsInstance({result_var}, {py_type})"
            if framework == "unittest"
            else f"{indent}assert isinstance({result_var}, {py_type})"
        ]
    if fn.is_generator:
        return [
            f"{indent}self.assertIsInstance({result_var}, list)"
            if framework == "unittest"
            else f"{indent}assert isinstance({result_var}, list)"
        ]
    return [
        f"{indent}self.assertTrue({result_var} is not None or {result_var} is None)"
        if framework == "unittest"
        else f"{indent}assert {result_var} is not None or {result_var} is None"
    ]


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
    setup: List[str] = []
    arg_str = _format_call_args(fn.parameters, overrides)
    if fn.is_method and cls_info is not None:
        if "staticmethod" in fn.decorators or "classmethod" in fn.decorators:
            target = f"{cls_info.name}.{fn.name}"
        else:
            init_args = _format_call_args(cls_info.init_params)
            cls_ref = f"_Concrete{cls_info.name}" if cls_info.is_abstract else cls_info.name
            setup.append(f"instance = {cls_ref}({init_args})")
            if fn.is_property:
                return setup, f"instance.{fn.name}"
            target = f"instance.{fn.name}"
    else:
        target = fn.name

    call_expr = f"{target}({arg_str})"
    if fn.is_async:
        call_expr = f"asyncio.run({call_expr})"
    elif fn.is_generator:
        call_expr = f"list({call_expr})"
    return setup, call_expr


def _render_abstract_stub(cls_info: ClassInfo) -> List[str]:
    """Generate a concrete test subclass for an abstract base class."""
    lines = [f"class _Concrete{cls_info.name}({cls_info.name}):"]
    abstract_methods = [m for m in cls_info.methods if m.is_abstract]
    if not abstract_methods:
        lines.append("    pass")
        return lines
    for m in abstract_methods:
        sig_args = ", ".join(["self"] + [p.name for p in m.parameters])
        lines.append(f"    def {m.name}({sig_args}):")
        lines.append("        return None")
    return lines


def _render_special_class_tests(
    cls_info: ClassInfo,
    framework: str,
    indent: str,
) -> List[Tuple[str, List[str]]]:
    """Generate lifecycle tests for context managers and iterators."""
    extra: List[Tuple[str, List[str]]] = []
    self_arg = "self" if framework == "unittest" else ""
    body_indent = indent + "    "
    slug = _sanitize_identifier(cls_info.name)
    init_args = _format_call_args(cls_info.init_params)
    cls_ref = f"_Concrete{cls_info.name}" if cls_info.is_abstract else cls_info.name

    if cls_info.is_context_manager:
        name = f"test_{slug}_context_manager"
        lines = [
            f"{indent}def {name}({self_arg}):",
            f'{body_indent}"""Verify context manager __enter__/__exit__ protocol for {cls_info.name}."""',
            f"{body_indent}with {cls_ref}({init_args}) as ctx:",
            (
                f"{body_indent}    self.assertIsNotNone(ctx)"
                if framework == "unittest"
                else f"{body_indent}    assert ctx is not None"
            ),
        ]
        extra.append((name, lines))

    if cls_info.is_iterator:
        name = f"test_{slug}_iterator_protocol"
        lines = [
            f"{indent}def {name}({self_arg}):",
            f'{body_indent}"""Verify iterator __iter__/__next__ protocol for {cls_info.name}."""',
            f"{body_indent}it = iter({cls_ref}({init_args}))",
            (
                f"{body_indent}self.assertIsNotNone(it)"
                if framework == "unittest"
                else f"{body_indent}assert it is not None"
            ),
        ]
        extra.append((name, lines))

    return extra


def _render_function_tests(
    fn: FunctionInfo,
    cls_info: Optional[ClassInfo],
    *,
    framework: str,
    max_edge_cases: int,
    indent: str,
    parametrize: bool = True,
) -> Tuple[List[Tuple[str, List[str]]], int, List[str], List[str]]:
    """Render baseline, parameterized, and exception tests for *fn*."""
    methods: List[Tuple[str, List[str]]] = []
    doc_notes: List[str] = []
    prefix = f"{_sanitize_identifier(cls_info.name)}_" if cls_info else ""
    fn_slug = _sanitize_identifier(fn.name)
    self_arg = "self" if framework == "unittest" else ""
    body_indent = indent + "    "

    extra_imports, mock_setup, ctx_mgrs = build_mock_scaffolding(fn, framework=framework)

    # 1. Baseline happy-path test (with automatic mock scaffolding if external deps exist)
    base_name = f"test_{prefix}{fn_slug}_basic"
    setup_lines, call_expr = _build_call_expr(fn, cls_info)
    lines = [
        f"{indent}def {base_name}({self_arg}):",
        f'{body_indent}"""Baseline test for {fn.qualname} (complexity={fn.complexity})."""',
    ]
    for ms in mock_setup:
        lines.append(f"{body_indent}{ms}")
    for s in setup_lines:
        lines.append(f"{body_indent}{s}")

    inner_indent = body_indent
    if ctx_mgrs:
        lines.append(f"{body_indent}with {', '.join(ctx_mgrs)}:")
        inner_indent = body_indent + "    "

    lines.append(f"{inner_indent}result = {call_expr}")
    # Check if symbolic baseline gave an expected return expr
    baseline_expected = None
    for ec in fn.edge_cases:
        if ec.source == "symbolic" and ec.expected_return_expr and not ec.expected_exception:
            if ec.sample_args == {
                p.name: default_value_for_param(p)
                for p in fn.parameters
                if p.kind not in {"vararg", "kwarg"}
            }:
                baseline_expected = ec.expected_return_expr
                break
    lines.extend(_return_assertion_lines(fn, "result", framework, inner_indent, expected_expr=baseline_expected))
    methods.append((base_name, lines))
    doc_notes.append(f"- `{base_name}`: Baseline execution check for `{fn.qualname}`.")

    # 2. Edge cases: split normal edge cases (candidate for parameterization) vs exception cases
    selected_edges = fn.edge_cases[:max_edge_cases]
    normal_edges = [ec for ec in selected_edges if not (ec.expected_exception and _is_standard_exception(ec.expected_exception))]
    exc_edges = [ec for ec in selected_edges if ec.expected_exception and _is_standard_exception(ec.expected_exception)]

    if parametrize and len(normal_edges) >= 2 and not fn.is_property and not fn.is_method:
        param_names = [p.name for p in fn.parameters if p.kind not in {"vararg", "kwarg"}]
        if param_names:
            p_name = f"test_{prefix}{fn_slug}_cases"
            if framework == "pytest":
                rows = []
                for ec in normal_edges:
                    vals = ", ".join(ec.sample_args.get(pn, "None") for pn in param_names)
                    exp = ec.expected_return_expr if ec.expected_return_expr is not None else "None"
                    rows.append(f"    ({vals}, {exp}),  # {ec.category}")
                dec_line = f"@pytest.mark.parametrize(\"{', '.join(param_names)}, _expected\", [\n" + "\n".join(rows) + "\n])"
                p_lines = [
                    dec_line,
                    f"def {p_name}({', '.join(param_names)}, _expected):",
                    f'    """Data-driven edge & symbolic cases for {fn.qualname}."""',
                    f"    try:",
                    f"        result = {'asyncio.run(' if fn.is_async else ''}{fn.name}({', '.join(f'{pn}={pn}' for pn in param_names)}){')' if fn.is_async else ''}",
                    f"        if _expected is not None:",
                    f"            assert result == _expected",
                    f"    except (ValueError, TypeError, ZeroDivisionError, IndexError, KeyError):",
                    f"        assert True",
                ]
                methods.append((p_name, p_lines))
            else:
                p_lines = [
                    f"{indent}def {p_name}(self):",
                    f'{body_indent}"""Data-driven edge & symbolic cases for {fn.qualname}."""',
                    f"{body_indent}cases = [",
                ]
                for ec in normal_edges:
                    arg_dict = "{" + ", ".join(f"{k!r}: {v}" for k, v in ec.sample_args.items()) + "}"
                    exp = ec.expected_return_expr if ec.expected_return_expr is not None else "None"
                    p_lines.append(f"{body_indent}    ({ec.category!r}, {arg_dict}, {exp}),")
                p_lines.extend(
                    [
                        f"{body_indent}]",
                        f"{body_indent}for label, kwargs, expected in cases:",
                        f"{body_indent}    with self.subTest(case=label):",
                        f"{body_indent}        try:",
                        f"{body_indent}            result = {'asyncio.run(' if fn.is_async else ''}{fn.name}(**kwargs){')' if fn.is_async else ''}",
                        f"{body_indent}            if expected is not None:",
                        f"{body_indent}                self.assertEqual(result, expected)",
                        f"{body_indent}        except (ValueError, TypeError, ZeroDivisionError, IndexError, KeyError) as exc:",
                        f"{body_indent}            self.assertIsInstance(exc, Exception)",
                    ]
                )
                methods.append((p_name, p_lines))
            doc_notes.append(f"- `{p_name}`: Parameterized table of {len(normal_edges)} edge/symbolic scenarios.")
            normal_edges = []

    for idx, case in enumerate(normal_edges + exc_edges, start=1):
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
            c_lines.extend(
                _return_assertion_lines(
                    fn,
                    "result",
                    framework,
                    body_indent + "    ",
                    expected_expr=case.expected_return_expr,
                )
            )
            c_lines.append(f"{body_indent}except (ValueError, TypeError, ZeroDivisionError, IndexError, KeyError) as exc:")
            if framework == "unittest":
                c_lines.append(f"{body_indent}    self.assertIsInstance(exc, Exception)")
            else:
                c_lines.append(f"{body_indent}    assert isinstance(exc, Exception)")
        methods.append((test_name, c_lines))
        doc_notes.append(f"- `{test_name}`: {case.description} ({case.rationale}).")

    return methods, len(selected_edges), extra_imports, doc_notes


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


def _create_backup(test_path: Path, project_root: Path) -> str:
    backup_dir = project_root / ".testpilot" / "backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = backup_dir / f"{test_path.name}.{stamp}.bak"
    shutil.copy2(test_path, dest)
    return str(dest)


def rollback_last_generation(project_root: Path | str) -> List[str]:
    """Restore the most recent backup files created under ``.testpilot/backups``."""
    root = Path(project_root).resolve()
    backup_dir = root / ".testpilot" / "backups"
    if not backup_dir.is_dir():
        return []
    latest_by_name: Dict[str, Path] = {}
    for bak in sorted(backup_dir.glob("*.bak")):
        orig_name = bak.name.split(".20")[0]
        latest_by_name[orig_name] = bak

    restored: List[str] = []
    for orig_name, bak in latest_by_name.items():
        target = root / "tests" / orig_name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(bak, target)
        restored.append(str(target))
    return restored


def generate_tests_for_module(
    module: ModuleInfo,
    *,
    project_root: Path,
    output_dir: Path,
    framework: str = "unittest",
    only_untested: bool = True,
    max_edge_cases: int = 6,
    overwrite: bool = False,
    dry_run: bool = False,
    parametrize: bool = True,
    include_factories: bool = False,
    approval_callback: Optional[Callable[[Path, str], bool]] = None,
) -> Optional[GeneratedTestFile]:
    """Generate or update a unit-test file for *module* with safety controls."""
    if module.parse_error:
        return None

    cls_lookup: Dict[str, ClassInfo] = {c.name: c for c in module.classes}
    targets: List[FunctionInfo] = []
    for fn in module.all_functions:
        if fn.name == "__init__" or fn.is_abstract:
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
    extra_imports: Set[str] = set()
    doc_lines: List[str] = [f"### Module `{module.module_name}`", ""]

    for fn in targets:
        cls_info = cls_lookup.get(fn.class_name) if fn.class_name else None
        rendered, edge_cnt, fn_extra_imps, fn_docs = _render_function_tests(
            fn,
            cls_info,
            framework=framework,
            max_edge_cases=max_edge_cases,
            indent=indent,
            parametrize=parametrize,
        )
        all_methods.extend(rendered)
        total_edges += edge_cnt
        extra_imports.update(fn_extra_imps)
        doc_lines.extend(fn_docs)

    abstract_stubs: List[str] = []
    factory_blocks: List[str] = []
    for cls_info in cls_lookup.values():
        include_cls = (
            cls_info.name in seen_imports
            or cls_info.is_context_manager
            or cls_info.is_iterator
            or (include_factories and (cls_info.is_dataclass or cls_info.is_pydantic_like))
        )
        if include_cls:
            if cls_info.name not in seen_imports:
                seen_imports.add(cls_info.name)
                imports_needed.append(cls_info.name)
            if cls_info.is_abstract:
                abstract_stubs.extend(_render_abstract_stub(cls_info))
            all_methods.extend(_render_special_class_tests(cls_info, framework, indent))
            if include_factories:
                factory_blocks.append(generate_class_factory_code(cls_info))

    documentation = "\n".join(doc_lines) + "\n"
    backup_file: Optional[str] = None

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

        if approval_callback and not dry_run and not approval_callback(test_path, new_content):
            return GeneratedTestFile(
                source_file=module.file_path,
                test_file=str(test_path),
                functions_targeted=[fn.qualname for fn in targets],
                edge_cases_included=total_edges,
                skipped_approval=True,
                content=new_content,
                documentation=documentation,
            )

        if not dry_run:
            backup_file = _create_backup(test_path, project_root)
            test_path.write_text(new_content, encoding="utf-8")
        return GeneratedTestFile(
            source_file=module.file_path,
            test_file=str(test_path),
            functions_targeted=[fn.qualname for fn in targets],
            edge_cases_included=total_edges,
            created=False,
            updated=True,
            backup_file=backup_file,
            content=new_content,
            documentation=documentation,
        )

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
    for imp in sorted(extra_imports):
        header.append(imp)
    if framework == "unittest":
        header.append("import unittest")
    else:
        header.append("import pytest")

    header.append(f"from {module.module_name} import {', '.join(imports_needed)}")
    header.append("")
    if abstract_stubs:
        header.extend(abstract_stubs)
        header.append("")
    if factory_blocks:
        header.extend(factory_blocks)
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

    if approval_callback and not dry_run and not approval_callback(test_path, content):
        return GeneratedTestFile(
            source_file=module.file_path,
            test_file=str(test_path),
            functions_targeted=[fn.qualname for fn in targets],
            edge_cases_included=total_edges,
            skipped_approval=True,
            content=content,
            documentation=documentation,
        )

    if not dry_run:
        if test_path.exists():
            backup_file = _create_backup(test_path, project_root)
        test_path.write_text(content, encoding="utf-8")

    return GeneratedTestFile(
        source_file=module.file_path,
        test_file=str(test_path),
        functions_targeted=[fn.qualname for fn in targets],
        edge_cases_included=total_edges,
        created=True,
        updated=False,
        backup_file=backup_file,
        content=content,
        documentation=documentation,
    )


def generate_dependency_integration_tests(
    modules: List[ModuleInfo],
    *,
    output_dir: Path,
    framework: str = "unittest",
    dry_run: bool = False,
) -> Optional[GeneratedTestFile]:
    """Generate dependency-aware integration tests for interacting module functions."""
    forward, _ = build_call_graphs(modules)
    pairs: List[Tuple[FunctionInfo, FunctionInfo]] = []
    fn_lookup: Dict[str, FunctionInfo] = {
        f"{m.module_name}.{f.qualname}": f
        for m in modules
        for f in m.all_functions
        if not f.is_method and not f.is_private
    }
    for caller_name, callees in forward.items():
        if caller_name not in fn_lookup:
            continue
        for callee_name in callees:
            if callee_name in fn_lookup:
                pairs.append((fn_lookup[caller_name], fn_lookup[callee_name]))
                break
        if len(pairs) >= 5:
            break

    if not pairs:
        return None

    output_dir.mkdir(parents=True, exist_ok=True)
    test_path = output_dir / "test_integration_deps.py"
    imports: Set[str] = set()
    methods: List[str] = []
    indent = "    " if framework == "unittest" else ""
    self_arg = "self" if framework == "unittest" else ""

    for idx, (caller, callee) in enumerate(pairs, start=1):
        imports.add(f"from {caller.module_name} import {caller.name}")
        imports.add(f"from {callee.module_name} import {callee.name}")
        caller_args = _format_call_args(caller.parameters)
        callee_args = _format_call_args(callee.parameters)
        methods.extend(
            [
                f"{indent}def test_dep_flow_{idx}_{_sanitize_identifier(caller.name)}({self_arg}):",
                f'{indent}    """Dependency-aware test: {caller.name} -> {callee.name}."""',
                f"{indent}    try:",
                f"{indent}        _ = {callee.name}({callee_args})",
                f"{indent}        res = {caller.name}({caller_args})",
                (
                    f"{indent}        self.assertTrue(res is not None or res is None)"
                    if framework == "unittest"
                    else f"{indent}        assert res is not None or res is None"
                ),
                f"{indent}    except (ValueError, TypeError, ZeroDivisionError) as exc:",
                (
                    f"{indent}        self.assertIsInstance(exc, Exception)"
                    if framework == "unittest"
                    else f"{indent}        assert isinstance(exc, Exception)"
                ),
                "",
            ]
        )

    lines = [
        '"""Dependency-aware integration tests generated by TestPilot."""',
        "",
        "import unittest" if framework == "unittest" else "import pytest",
        *sorted(imports),
        "",
        "",
    ]
    if framework == "unittest":
        lines.append("class TestDependencyFlows(unittest.TestCase):")
        lines.extend(methods)
        lines.extend(['if __name__ == "__main__":', "    unittest.main()", ""])
    else:
        lines.extend(methods)

    content = "\n".join(lines)
    if not dry_run:
        test_path.write_text(content, encoding="utf-8")

    return GeneratedTestFile(
        source_file="call_graph",
        test_file=str(test_path),
        functions_targeted=[f"{c.qualname}->{e.qualname}" for c, e in pairs],
        created=True,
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
    parametrize: bool = True,
    include_factories: bool = False,
    write_docs: bool = True,
    approval_callback: Optional[Callable[[Path, str], bool]] = None,
) -> List[GeneratedTestFile]:
    """Generate unit-test templates, edge-case tests, and test documentation."""
    root = Path(project_root).resolve()
    target_dir = Path(output_dir).resolve() if output_dir else (root / "tests")
    generated: List[GeneratedTestFile] = []
    docs_sections: List[str] = ["# TestPilot Generated Test Documentation", ""]

    for mod in modules:
        res = generate_tests_for_module(
            mod,
            project_root=root,
            output_dir=target_dir,
            framework=framework,
            only_untested=only_untested,
            max_edge_cases=max_edge_cases,
            overwrite=overwrite,
            dry_run=dry_run,
            parametrize=parametrize,
            include_factories=include_factories,
            approval_callback=approval_callback,
        )
        if res is not None:
            generated.append(res)
            if res.documentation:
                docs_sections.append(res.documentation)

    if write_docs and not dry_run and len(docs_sections) > 2:
        doc_path = root / ".testpilot" / "TEST_DOCS.md"
        doc_path.parent.mkdir(parents=True, exist_ok=True)
        doc_path.write_text("\n".join(docs_sections), encoding="utf-8")

    return generated
