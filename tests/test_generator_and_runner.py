"""Integration tests for offline test generation, execution, and coverage tracking."""

from __future__ import annotations

import ast
import tempfile
import unittest
from pathlib import Path

from testpilot.edge_cases import detect_edge_cases
from testpilot.generator import generate_tests
from testpilot.runner import run_tests
from testpilot.scanner import scan_project


TARGET_APP = '''"""Sample business logic module."""

def calculate_discount(price: float, percent: int) -> float:
    if price < 0:
        raise ValueError("price must be >= 0")
    if percent < 0 or percent > 100:
        raise ValueError("percent must be 0..100")
    return round(price * (1.0 - percent / 100.0), 2)

class Counter:
    def __init__(self, start: int = 0) -> None:
        self.value = start

    def increment(self, step: int = 1) -> int:
        self.value += step
        return self.value
'''

ASYNC_APP = '''"""Sample async module."""

async def async_echo(message: str) -> str:
    if not message:
        return "empty"
    return message.strip().upper()
'''


class TestGeneratorAndRunner(unittest.TestCase):
    def test_generate_and_execute_unittest_with_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "src" / "shop"
            pkg.mkdir(parents=True)
            (pkg / "__init__.py").write_text("", encoding="utf-8")
            (pkg / "billing.py").write_text(TARGET_APP, encoding="utf-8")

            modules, _ = scan_project(root)
            detect_edge_cases(modules)
            generated = generate_tests(modules, root, framework="unittest")

            self.assertEqual(len(generated), 1)
            gen_file = Path(generated[0].test_file)
            self.assertTrue(gen_file.exists())
            # Ensure generated test file parses cleanly
            ast.parse(gen_file.read_text(encoding="utf-8"))

            # Run the generated tests offline under coverage tracking
            modules2, _ = scan_project(root)
            run_res, file_covs, overall = run_tests(root, modules=modules2, framework="unittest")

            self.assertTrue(run_res.success, msg=run_res.stdout + "\n" + run_res.stderr)
            self.assertGreater(run_res.total, 0)
            self.assertEqual(run_res.failed, 0)
            self.assertEqual(run_res.errors, 0)
            self.assertGreater(overall, 70.0)
            self.assertTrue(any(fc.module_name == "shop.billing" for fc in file_covs))

    def test_incremental_merge_preserves_existing_tests(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "calc.py").write_text(
                "def alpha(x: int) -> int:\n    return x + 1\n",
                encoding="utf-8",
            )
            tests_dir = root / "tests"
            tests_dir.mkdir()
            existing = tests_dir / "test_calc.py"
            existing.write_text(
                "import unittest\nfrom calc import alpha\n\n"
                "class TestCalc(unittest.TestCase):\n"
                "    def test_custom_user_case(self):\n"
                "        self.assertEqual(alpha(4), 5)\n\n"
                'if __name__ == "__main__":\n    unittest.main()\n',
                encoding="utf-8",
            )

            # Now add a second untested function beta
            (root / "calc.py").write_text(
                "def alpha(x: int) -> int:\n    return x + 1\n\n"
                "def beta(y: int) -> int:\n    return y * 2\n",
                encoding="utf-8",
            )
            modules, _ = scan_project(root)
            detect_edge_cases(modules)
            generated = generate_tests(modules, root, framework="unittest", only_untested=True)
            self.assertEqual(len(generated), 1)
            self.assertTrue(generated[0].updated)
            updated_src = existing.read_text(encoding="utf-8")
            self.assertIn("test_custom_user_case", updated_src)
            self.assertIn("test_beta_basic", updated_src)
            ast.parse(updated_src)

    def test_generate_pytest_template_syntax(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "greeter.py").write_text(
                "def greet(name: str) -> str:\n    return f'Hello, {name}'\n",
                encoding="utf-8",
            )
            modules, _ = scan_project(root)
            detect_edge_cases(modules)
            generated = generate_tests(modules, root, framework="pytest")
            self.assertEqual(len(generated), 1)
            src = Path(generated[0].test_file).read_text(encoding="utf-8")
            self.assertIn("import pytest", src)
            self.assertIn("def test_greet_basic():", src)
            ast.parse(src)

    def test_generate_async_function_template(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "async_mod.py").write_text(ASYNC_APP, encoding="utf-8")
            modules, _ = scan_project(root)
            detect_edge_cases(modules)
            generated = generate_tests(modules, root, framework="unittest")
            self.assertEqual(len(generated), 1)
            src = Path(generated[0].test_file).read_text(encoding="utf-8")
            self.assertIn("import asyncio", src)
            self.assertIn("asyncio.run(async_echo(", src)
            ast.parse(src)


if __name__ == "__main__":
    unittest.main()
