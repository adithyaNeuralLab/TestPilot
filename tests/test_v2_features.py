"""Comprehensive tests for TestPilot v0.2 capabilities."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET

from testpilot import (
    PluginRegistry,
    TestPilot,
    analyze_failures,
    analyze_test_quality,
    benchmark_functions,
    check_thresholds,
    compare_with_baseline,
    detect_flaky_tests,
    discover_monorepo_packages,
    fuzz_project,
    generate_ci_configs,
    generate_class_factory_code,
    generate_dependency_integration_tests,
    generate_tests,
    load_config,
    minimize_test_suite,
    recommend_tests,
    rollback_last_generation,
    run_mutation_testing,
    run_property_tests,
    run_tests,
    save_baseline,
    save_reports,
    scan_project,
    test_concurrency,
)
from testpilot.models import TestCaseResult, TestRunResult
from testpilot.reporter import build_project_report
from testpilot.symbolic import solve_constraints


SYMBOLIC_SAMPLE = '''from abc import ABC, abstractmethod
from dataclasses import dataclass

def classify_grade(score: int, bonus: bool = False) -> str:
    if score < 0 or score > 100:
        raise ValueError("out of range")
    if score >= 90 and bonus:
        return "A+"
    if score >= 70:
        return "PASS"
    return "FAIL"

def safe_ratio(a: int, b: int) -> float:
    try:
        return a / b
    except ZeroDivisionError:
        return 0.0
    finally:
        _ = 1

def normalize_name(name: str) -> str:
    return name.strip().lower()

def add_nums(a: int, b: int) -> int:
    return a + b

def gen_range(n: int):
    for i in range(max(0, n)):
        yield i

class ManagedSession:
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc, tb):
        return False

class AbstractWorker(ABC):
    @abstractmethod
    def work(self, x: int) -> int:
        pass

    def ping(self) -> str:
        return "pong"

@dataclass
class Order:
    order_id: int
    customer: str
'''


class TestV2Capabilities(unittest.TestCase):
    def test_symbolic_solver_and_unsat(self) -> None:
        tree = ast.parse("if x > 10 and x < 5:\n    pass\n")
        if_node = tree.body[0]
        assert isinstance(if_node, ast.If)
        from testpilot.models import ParameterInfo
        from testpilot.symbolic import _flatten_conjunctions

        params = [ParameterInfo(name="x", annotation="int")]
        unsat = solve_constraints(_flatten_conjunctions(if_node.test, True), params, {"x": "1"})
        self.assertIsNone(unsat)

        tree2 = ast.parse("if x >= 10 and x <= 12:\n    pass\n")
        sat = solve_constraints(_flatten_conjunctions(tree2.body[0].test, True), params, {"x": "1"})  # type: ignore[attr-defined]
        self.assertIsNotNone(sat)
        assert sat is not None
        self.assertGreaterEqual(int(sat["x"]), 10)
        self.assertLessEqual(int(sat["x"]), 12)

    def test_mcdc_branch_condition_path_exception_and_exports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "app.py").write_text(SYMBOLIC_SAMPLE, encoding="utf-8")

            pilot = TestPilot(root)
            generated = pilot.generate(max_edge_cases=8, include_factories=True)
            self.assertEqual(len(generated), 1)
            gen_text = Path(generated[0].test_file).read_text(encoding="utf-8")
            self.assertIn("OrderFactory", gen_text)
            self.assertIn("_ConcreteAbstractWorker", gen_text)
            self.assertIn("test_managedsession_context_manager", gen_text)
            ast.parse(gen_text)

            report, written = pilot.run_and_report(
                formats=("json", "markdown", "html", "junit", "cobertura", "lcov", "sarif")
            )
            self.assertTrue(report.test_run is not None and report.test_run.success)
            self.assertGreater(report.overall_coverage_percent or 0.0, 60.0)
            self.assertIsNotNone(report.overall_branch_coverage)
            self.assertIsNotNone(report.overall_condition_coverage)
            self.assertIsNotNone(report.overall_mcdc_coverage)
            self.assertIsNotNone(report.overall_path_coverage)
            self.assertIsNotNone(report.overall_exception_coverage)

            # Validate XML / LCOV / SARIF / HTML exports
            ET.parse(written["junit"])
            ET.parse(written["cobertura"])
            self.assertIn("end_of_record", written["lcov"].read_text(encoding="utf-8"))
            sarif = json.loads(written["sarif"].read_text(encoding="utf-8"))
            self.assertEqual(sarif["version"], "2.1.0")
            html_out = written["html"].read_text(encoding="utf-8")
            self.assertIn("Module Coverage Heatmap", html_out)
            self.assertIn("Function Dependency Graph", html_out)
            self.assertNotIn("https://", html_out)

    def test_mutation_testing_and_fuzz_and_property(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logic.py").write_text(
                "def clamp_pos(x: int) -> int:\n"
                "    if x < 0:\n"
                "        return 0\n"
                "    return x\n\n"
                "def brittle_div(a: int, b: int) -> float:\n"
                "    return a / b\n\n"
                "def add_vals(a: int, b: int) -> int:\n"
                "    return a + b\n",
                encoding="utf-8",
            )
            (root / "tests").mkdir()
            (root / "tests" / "test_logic.py").write_text(
                "import unittest\nfrom logic import clamp_pos, add_vals\n\n"
                "class T(unittest.TestCase):\n"
                "    def test_clamp(self):\n"
                "        self.assertEqual(clamp_pos(-5), 0)\n"
                "        self.assertEqual(clamp_pos(7), 7)\n"
                "    def test_add(self):\n"
                "        self.assertEqual(add_vals(2, 3), 5)\n"
                "if __name__ == '__main__':\n    unittest.main()\n",
                encoding="utf-8",
            )
            modules, _ = scan_project(root)
            mut_rep = run_mutation_testing(root, modules, max_mutants=10)
            self.assertGreater(mut_rep.total_mutants, 0)
            self.assertGreater(mut_rep.killed, 0)

            fuzz_rep = fuzz_project(root, modules, trials_per_function=40, seed=7)
            self.assertTrue(any(f.exception_type == "ZeroDivisionError" for f in fuzz_rep.failures))

            prop_res = run_property_tests(root, modules, trials=10, seed=7)
            self.assertTrue(any(p.property_name == "commutativity" and p.passed for p in prop_res))

    def test_quality_security_perf_concurrency_failures_recommendations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bad.py").write_text(
                "from typing import Optional\n\n"
                "def risky(path: Optional[str]) -> str:\n"
                "    if True:\n"
                "        return path.strip()\n"
                "    return 'ok'\n"
                "    dead = 123\n\n"
                "def pure_fast(x: int) -> int:\n"
                "    return x * 2\n",
                encoding="utf-8",
            )
            (root / "tests").mkdir()
            (root / "tests" / "test_bad.py").write_text(
                "import unittest\n"
                "class TB(unittest.TestCase):\n"
                "    def test_empty(self):\n"
                "        x = 1 + 1\n"
                "    def test_dup1(self):\n"
                "        self.assertTrue(True)\n"
                "    def test_dup2(self):\n"
                "        self.assertTrue(True)\n",
                encoding="utf-8",
            )
            modules, test_files = scan_project(root)
            code_codes = {q.code for m in modules for q in m.quality_issues}
            self.assertIn("QP001", code_codes)
            self.assertIn("QP002", code_codes)
            self.assertIn("QP005", code_codes)

            test_issues = analyze_test_quality(test_files)
            t_codes = {q.code for q in test_issues}
            self.assertIn("TQ001", t_codes)
            self.assertIn("TQ002", t_codes)
            self.assertIn("TQ003", t_codes)

            recs = recommend_tests(modules)
            self.assertGreater(len(recs), 0)

            perf = benchmark_functions(root, modules, iterations=5)
            self.assertTrue(any(p.function_name == "bad.pure_fast" for p in perf))

            conc = test_concurrency(root, modules, threads=2, calls_per_thread=3)
            self.assertIsInstance(conc, list)

            clusters = analyze_failures(
                TestRunResult(
                    framework="unittest",
                    total=2,
                    failed=2,
                    cases=[
                        TestCaseResult("t1", "failed", message='File "bad.py", line 4\nAssertionError: 1 != 2'),
                        TestCaseResult("t2", "failed", message='File "bad.py", line 4\nAssertionError: 3 != 4'),
                    ],
                )
            )
            self.assertEqual(len(clusters), 1)
            self.assertEqual(clusters[0].count, 2)

    def test_baseline_rollback_monorepo_profiles_plugins_minimization_flaky(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pyproject.toml").write_text(
                '[project]\nname="demo"\ndependencies=["fastapi"]\n[tool.testpilot.thresholds]\nproject=90.0\n',
                encoding="utf-8",
            )
            cfg = load_config(root)
            self.assertEqual(cfg.profile, "fastapi")
            self.assertEqual(cfg.thresholds.project, 90.0)

            pkg_a = root / "packages" / "alpha"
            pkg_a.mkdir(parents=True)
            (pkg_a / "pyproject.toml").write_text('[project]\nname="alpha"\n', encoding="utf-8")
            (pkg_a / "core.py").write_text("def f(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
            self.assertEqual(len(discover_monorepo_packages(root)), 1)

            (root / "mod.py").write_text("def g(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
            pilot = TestPilot(root)
            pilot.generate()
            # Test backup + rollback on update
            (root / "mod.py").write_text(
                "def g(x: int) -> int:\n    return x + 1\n\ndef h(x: int) -> int:\n    return x + 2\n",
                encoding="utf-8",
            )
            pilot.scan()
            pilot.generate()
            restored = rollback_last_generation(root)
            self.assertEqual(len(restored), 1)
            self.assertNotIn("test_h_basic", Path(restored[0]).read_text(encoding="utf-8"))

            # Baseline & thresholds
            rep, _ = pilot.run_and_report()
            save_baseline(root, rep)
            cmp_ok = compare_with_baseline(root, rep)
            self.assertTrue(cmp_ok["has_baseline"])
            self.assertEqual(cmp_ok["regressions"], [])

            violations = check_thresholds(rep, cfg.thresholds)
            self.assertIsInstance(violations, list)

            # CI config generation & minimization & flaky check
            ci_files = generate_ci_configs(root)
            self.assertEqual(len(ci_files), 3)

            mods, tfs = scan_project(root)
            min_res = minimize_test_suite(root, mods, tfs)
            self.assertGreaterEqual(min_res["total_test_files"], 1)

            flaky = detect_flaky_tests(root, tfs, runs=2)
            self.assertEqual(flaky, [])

            # Plugin registry & factory code
            reg = PluginRegistry()
            reg.register_edge_case_plugin("custom", lambda fn: [])
            self.assertIn("custom", reg.edge_case_plugins)

            dep_res = generate_dependency_integration_tests(mods, output_dir=root / "tests", dry_run=True)
            self.assertTrue(dep_res is None or dep_res.created)


if __name__ == "__main__":
    unittest.main()
