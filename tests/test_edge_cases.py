"""Tests for TestPilot offline AST edge-case detection and runtime probing."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from testpilot.edge_cases import detect_edge_cases, probe_function_edge_cases
from testpilot.scanner import scan_project


SAMPLE_EDGE_CODE = '''from typing import Optional

def divide_and_clamp(numerator: float, divisor: float, limit: int = 10) -> float:
    if divisor == 0:
        raise ValueError("divisor cannot be zero")
    if limit < 0:
        raise ValueError("limit must be non-negative")
    val = numerator / divisor
    if val > limit:
        return float(limit)
    return val

def normalize_text(text: Optional[str], items: list[int]) -> str:
    if text is None:
        return ""
    first = items[0] if items else 0
    return f"{text.strip()}:{first}"
'''


class TestEdgeCases(unittest.TestCase):
    def test_detect_edge_cases_categories(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ops.py").write_text(SAMPLE_EDGE_CODE, encoding="utf-8")
            modules, _ = scan_project(root)
            edges_map = detect_edge_cases(modules)

            div_edges = edges_map["ops.divide_and_clamp"]
            categories = {e.category for e in div_edges}
            self.assertIn("zero_division", categories)
            self.assertIn("boundary", categories)
            self.assertIn("exception_path", categories)
            self.assertTrue(
                any(e.expected_exception == "ValueError" for e in div_edges)
            )

            norm_edges = edges_map["ops.normalize_text"]
            norm_cats = {e.category for e in norm_edges}
            self.assertIn("none_input", norm_cats)
            self.assertIn("empty_string", norm_cats)
            self.assertIn("whitespace_string", norm_cats)
            self.assertIn("unicode_string", norm_cats)
            self.assertIn("empty_collection", norm_cats)

    def test_offline_probe_function_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "ops.py").write_text(SAMPLE_EDGE_CODE, encoding="utf-8")
            modules, _ = scan_project(root)
            detect_edge_cases(modules)
            fn = [f for f in modules[0].all_functions if f.name == "divide_and_clamp"][0]
            probed = probe_function_edge_cases(fn, root)
            self.assertTrue(any("probed:" in ec.rationale for ec in probed))


if __name__ == "__main__":
    unittest.main()
