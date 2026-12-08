"""Tests for TestPilot AST source scanner and untested function identification."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from testpilot.scanner import (
    discover_python_files,
    identify_untested_functions,
    resolve_module_name,
    scan_project,
)


SAMPLE_SOURCE = '''"""Sample math utilities."""

def add(a: int, b: int = 0) -> int:
    """Add two integers."""
    return a + b

async def fetch_value(key: str) -> str:
    if not key:
        raise ValueError("empty key")
    return key.strip()

def _helper(x):
    return x * 2

class Calculator:
    def __init__(self, factor: int = 1) -> None:
        self.factor = factor

    def scale(self, value: int) -> int:
        if value > 10:
            return value * self.factor
        return value

    @staticmethod
    def identity(x: int) -> int:
        return x
'''

SAMPLE_TEST = '''import unittest
from mypkg.math_utils import add

class TestMath(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)
'''


class TestScanner(unittest.TestCase):
    def test_scan_src_layout_and_static_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "src" / "mypkg"
            tests = root / "tests"
            pkg.mkdir(parents=True)
            tests.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "math_utils.py").write_text(SAMPLE_SOURCE, encoding="utf-8")
            (tests / "test_math_utils.py").write_text(SAMPLE_TEST, encoding="utf-8")

            sources, test_files = discover_python_files(root)
            self.assertEqual(len(sources), 2)
            self.assertEqual(len(test_files), 1)
            self.assertEqual(resolve_module_name(pkg / "math_utils.py", root), "mypkg.math_utils")

            modules, _ = scan_project(root)
            mod_map = {m.module_name: m for m in modules}
            self.assertIn("mypkg.math_utils", mod_map)
            mod = mod_map["mypkg.math_utils"]

            fn_names = [f.qualname for f in mod.all_functions]
            self.assertIn("add", fn_names)
            self.assertIn("fetch_value", fn_names)
            self.assertIn("Calculator.scale", fn_names)
            self.assertIn("Calculator.identity", fn_names)
            self.assertNotIn("_helper", fn_names)

            by_name = {f.qualname: f for f in mod.all_functions}
            self.assertTrue(by_name["add"].has_static_test)
            self.assertFalse(by_name["fetch_value"].has_static_test)
            self.assertFalse(by_name["Calculator.scale"].has_static_test)
            self.assertTrue(by_name["fetch_value"].is_async)
            self.assertIn("ValueError", by_name["fetch_value"].raises)
            self.assertGreaterEqual(by_name["Calculator.scale"].complexity, 2)

            untested = identify_untested_functions(modules)
            untested_names = {f.qualname for f in untested}
            self.assertNotIn("add", untested_names)
            self.assertIn("fetch_value", untested_names)
            self.assertIn("Calculator.scale", untested_names)

    def test_include_private_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mod.py").write_text(SAMPLE_SOURCE, encoding="utf-8")
            modules, _ = scan_project(root, include_private=True)
            names = {f.qualname for f in modules[0].all_functions}
            self.assertIn("_helper", names)


if __name__ == "__main__":
    unittest.main()
