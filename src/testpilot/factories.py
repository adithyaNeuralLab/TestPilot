"""Test Data Factory & Automatic Mock/Fixture Generator (100% Offline)."""

from __future__ import annotations

from typing import Dict, List, Tuple

from .models import ClassInfo, FunctionInfo, ParameterInfo


def _sample_by_annotation(param: ParameterInfo, variant: str = "valid") -> str:
    ann = (param.annotation or "").replace("typing.", "").strip()
    low = ann.lower()
    if variant == "invalid":
        if low in {"int", "float"}:
            return "'invalid_number'"
        if low == "str":
            return "None"
        if low.startswith(("list", "dict", "set")):
            return "None"
        return "object()"
    if variant == "boundary":
        if low == "int":
            return "0"
        if low == "float":
            return "0.0"
        if low == "str":
            return "''"
        if low.startswith("list"):
            return "[]"
        if low.startswith("dict"):
            return "{}"
        if low == "bool":
            return "False"
    if variant == "nested":
        if low.startswith("dict"):
            return "{'outer': {'inner': [1, 2, 3]}}"
        if low.startswith("list"):
            return "[[1, 2], [3, 4]]"
    # realistic / valid
    if low == "int":
        return "42"
    if low == "float":
        return "3.14"
    if low == "bool":
        return "True"
    if low == "str":
        name = param.name.lower()
        if "email" in name:
            return "'alice@example.org'"
        if "name" in name:
            return "'Alice'"
        if "id" in name:
            return "'usr_001'"
        return "'realistic_value'"
    if low.startswith("list"):
        return "['a', 'b']" if "str" in low else "[1, 2, 3]"
    if low.startswith("dict"):
        return "{'id': 1, 'status': 'active'}"
    if low.startswith("set"):
        return "{1, 2, 3}"
    if low.startswith("tuple"):
        return "(1, 2)"
    if param.has_default and param.default is not None:
        return param.default
    return "'sample'"


def generate_class_factory_code(cls_info: ClassInfo) -> str:
    """Generate a reusable Test Data Factory class for *cls_info*."""
    variants = ("valid", "boundary", "nested", "invalid")
    ctor_name = f"_Concrete{cls_info.name}" if cls_info.is_abstract else cls_info.name
    lines: List[str] = [
        f"class {cls_info.name}Factory:",
        f'    """Offline test data factory for {cls_info.name}."""',
        "",
    ]
    for variant in variants:
        kwargs_items = []
        for p in cls_info.init_params:
            if p.kind in {"vararg", "kwarg"}:
                continue
            kwargs_items.append(f"            {p.name}={_sample_by_annotation(p, variant)},")
        lines.append("    @staticmethod")
        lines.append(f"    def build_{variant}(**overrides):")
        if kwargs_items:
            lines.append("        defaults = {")
            lines.extend(kwargs_items)
            lines.append("        }")
            lines.append("        defaults.update(overrides)")
            lines.append(f"        return {ctor_name}(**defaults)")
        else:
            lines.append(f"        return {ctor_name}(**overrides)")
        lines.append("")
    return "\n".join(lines)


def generate_dataset_variants(params: List[ParameterInfo]) -> Dict[str, Dict[str, str]]:
    """Build ``valid``, ``boundary``, ``nested``, and ``invalid`` argument datasets."""
    datasets: Dict[str, Dict[str, str]] = {}
    for variant in ("valid", "boundary", "nested", "invalid"):
        datasets[variant] = {
            p.name: _sample_by_annotation(p, variant)
            for p in params
            if p.kind not in {"vararg", "kwarg"}
        }
    return datasets


def build_mock_scaffolding(
    fn: FunctionInfo,
    framework: str = "unittest",
) -> Tuple[List[str], List[str], List[str]]:
    """Generate automatic mock/fixture imports, setup lines, and context wrappers.

    Returns ``(extra_imports, pre_call_setup, context_managers)``.
    """
    extra_imports: List[str] = []
    setup_lines: List[str] = []
    ctx_managers: List[str] = []

    if not fn.external_deps:
        return extra_imports, setup_lines, ctx_managers

    extra_imports.append("from unittest.mock import MagicMock, patch")

    for dep in fn.external_deps:
        if dep == "filesystem":
            extra_imports.append("import tempfile")
            ctx_managers.append("tempfile.TemporaryDirectory() as _tp_tmpdir")
        elif dep == "env":
            if framework == "unittest":
                extra_imports.append("import os")
                ctx_managers.append("patch.dict(os.environ, {'TESTPILOT_ENV': 'test'}, clear=False)")
            else:
                setup_lines.append("# monkeypatch.setenv('TESTPILOT_ENV', 'test')")
        elif dep == "http":
            setup_lines.append("_mock_response = MagicMock(status_code=200, text='{\"ok\": true}')")
            setup_lines.append("_mock_response.json.return_value = {'ok': True}")
        elif dep == "database":
            extra_imports.append("import sqlite3")
            setup_lines.append("_mock_db = MagicMock()  # Replace or use sqlite3.connect(':memory:')")
        elif dep == "subprocess":
            ctx_managers.append("patch('subprocess.run', return_value=MagicMock(returncode=0, stdout='', stderr=''))")
        elif dep == "time_or_random":
            setup_lines.append("# Deterministic mock tip: patch('random.random', return_value=0.5)")

    return sorted(set(extra_imports)), setup_lines, ctx_managers
