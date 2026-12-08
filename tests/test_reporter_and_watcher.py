"""Tests for offline reporting, continuous watch mode, and CLI commands."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from testpilot import TestPilot
from testpilot.cli import main as cli_main
from testpilot.watcher import watch_project


class TestReporterWatcherAndCLI(unittest.TestCase):
    def test_reports_and_offline_html(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "mathx.py").write_text(
                "def square(n: int) -> int:\n    return n * n\n",
                encoding="utf-8",
            )
            pilot = TestPilot(root)
            pilot.generate()
            report, written = pilot.run_and_report()

            self.assertIn("json", written)
            self.assertIn("markdown", written)
            self.assertIn("html", written)

            json_data = json.loads(written["json"].read_text(encoding="utf-8"))
            self.assertEqual(json_data["total_functions"], 1)
            self.assertGreater(json_data["overall_coverage_percent"], 0.0)

            md_text = written["markdown"].read_text(encoding="utf-8")
            self.assertIn("# TestPilot Coverage & Test Report", md_text)

            html_text = written["html"].read_text(encoding="utf-8")
            self.assertIn("TestPilot Interactive Offline Dashboard", html_text)
            # Verify offline self-contained HTML (no external CDNs)
            self.assertNotIn("https://", html_text)
            self.assertNotIn("http://", html_text)
            self.assertGreater(report.tested_functions, 0)

    def test_watch_mode_updates_reports_on_code_change(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_file = root / "mod.py"
            src_file.write_text(
                "def inc(x: int) -> int:\n    return x + 1\n",
                encoding="utf-8",
            )
            report_dir = root / ".testpilot"
            first_ready = threading.Event()
            stop_event = threading.Event()
            seen_updates = []

            def on_update(report, changed):
                seen_updates.append((report.total_functions, len(changed)))
                if len(seen_updates) == 1:
                    first_ready.set()
                if len(seen_updates) >= 2:
                    stop_event.set()

            def mutate_later():
                first_ready.wait(timeout=5.0)
                time.sleep(0.05)
                src_file.write_text(
                    "def inc(x: int) -> int:\n    return x + 1\n\n"
                    "def dec(x: int) -> int:\n    return x - 1\n",
                    encoding="utf-8",
                )

            mutator = threading.Thread(target=mutate_later, daemon=True)
            mutator.start()

            reports = watch_project(
                root,
                report_dir=report_dir,
                auto_generate=True,
                interval_s=0.15,
                max_cycles=20,
                stop_event=stop_event,
                on_update=on_update,
            )
            mutator.join(timeout=2.0)

            self.assertGreaterEqual(len(reports), 2)
            self.assertEqual(reports[0].total_functions, 1)
            self.assertEqual(reports[-1].total_functions, 2)
            self.assertTrue((report_dir / "coverage_report.json").exists())
            self.assertTrue((report_dir / "coverage_report.md").exists())
            self.assertTrue((report_dir / "coverage_report.html").exists())

    def test_cli_pilot_and_scan_commands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "strings.py").write_text(
                "def shout(s: str) -> str:\n    if not s:\n        raise ValueError('empty')\n    return s.upper()\n",
                encoding="utf-8",
            )
            rc_scan = cli_main(["scan", str(root), "--fail-on-untested"])
            self.assertEqual(rc_scan, 1)

            rc_edges = cli_main(["edges", str(root), "--json"])
            self.assertEqual(rc_edges, 0)

            rc_pilot = cli_main(["pilot", str(root)])
            self.assertEqual(rc_pilot, 0)
            self.assertTrue((root / ".testpilot" / "coverage_report.html").exists())

    def test_facade_helpers_and_cli_generate_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "helpers.py").write_text(
                "def mul(a: int, b: int = 2) -> int:\n    return a * b\n",
                encoding="utf-8",
            )
            pilot = TestPilot(root)
            untested = pilot.find_untested()
            self.assertEqual(len(untested), 1)
            self.assertIn("def mul(a: int, b: int = 2) -> int", untested[0].signature_text)
            edges = pilot.detect_edge_cases()
            self.assertIn("helpers.mul", edges)

            self.assertEqual(cli_main(["generate", str(root), "--dry-run"]), 0)
            self.assertEqual(cli_main(["generate", str(root)]), 0)
            self.assertEqual(cli_main(["run", str(root), "--fail-under", "50"]), 0)


if __name__ == "__main__":
    unittest.main()
