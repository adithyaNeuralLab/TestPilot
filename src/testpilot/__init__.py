"""TestPilot — Intelligent Automated Test Generator (100% Offline)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from .coverage_engine import CoverageTracker, compute_coverage
from .edge_cases import detect_edge_cases, probe_function_edge_cases
from .generator import generate_tests
from .models import (
    ClassInfo,
    EdgeCase,
    FileCoverage,
    FunctionInfo,
    GeneratedTestFile,
    ModuleInfo,
    ParameterInfo,
    ProjectReport,
    TestCaseResult,
    TestRunResult,
)
from .reporter import (
    build_project_report,
    format_terminal_summary,
    save_reports,
    write_html_report,
    write_json_report,
    write_markdown_report,
)
from .runner import run_tests
from .scanner import identify_untested_functions, scan_project
from .watcher import run_cycle, watch_project

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "TestPilot",
    "ClassInfo",
    "CoverageTracker",
    "EdgeCase",
    "FileCoverage",
    "FunctionInfo",
    "GeneratedTestFile",
    "ModuleInfo",
    "ParameterInfo",
    "ProjectReport",
    "TestCaseResult",
    "TestRunResult",
    "build_project_report",
    "compute_coverage",
    "detect_edge_cases",
    "format_terminal_summary",
    "generate_tests",
    "identify_untested_functions",
    "probe_function_edge_cases",
    "run_cycle",
    "run_tests",
    "save_reports",
    "scan_project",
    "watch_project",
    "write_html_report",
    "write_json_report",
    "write_markdown_report",
]


class TestPilot:
    """High-level offline orchestrator for scanning, generating, running, and watching tests."""

    def __init__(
        self,
        project_root: Path | str = ".",
        *,
        include_private: bool = False,
        framework: str = "unittest",
        report_dir: Optional[Path | str] = None,
        test_output_dir: Optional[Path | str] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.include_private = include_private
        self.framework = framework
        self.report_dir = (
            Path(report_dir).resolve()
            if report_dir
            else (self.project_root / ".testpilot")
        )
        self.test_output_dir = (
            Path(test_output_dir).resolve()
            if test_output_dir
            else (self.project_root / "tests")
        )
        self.modules: List[ModuleInfo] = []
        self.test_files: List[Path] = []

    def scan(self) -> List[ModuleInfo]:
        """Scan source modules and map existing tests."""
        self.modules, self.test_files = scan_project(
            self.project_root,
            include_private=self.include_private,
        )
        return self.modules

    def detect_edge_cases(self, *, probe: bool = False) -> Dict[str, List[EdgeCase]]:
        """Detect edge cases across scanned modules (scanning first if needed)."""
        if not self.modules:
            self.scan()
        edges = detect_edge_cases(self.modules)
        if probe:
            for mod in self.modules:
                for fn in mod.all_functions:
                    probe_function_edge_cases(fn, self.project_root)
        return edges

    def find_untested(self, *, coverage_threshold: float = 0.0) -> List[FunctionInfo]:
        """Return untested or under-covered functions."""
        if not self.modules:
            self.scan()
        return identify_untested_functions(
            self.modules,
            coverage_threshold=coverage_threshold,
        )

    def generate(
        self,
        *,
        only_untested: bool = True,
        max_edge_cases: int = 6,
        overwrite: bool = False,
        dry_run: bool = False,
    ) -> List[GeneratedTestFile]:
        """Generate unit-test templates and edge-case tests offline."""
        if not self.modules:
            self.scan()
        detect_edge_cases(self.modules)
        return generate_tests(
            self.modules,
            self.project_root,
            output_dir=self.test_output_dir,
            framework=self.framework,
            only_untested=only_untested,
            max_edge_cases=max_edge_cases,
            overwrite=overwrite,
            dry_run=dry_run,
        )

    def run_and_report(
        self,
        *,
        formats: Iterable[str] = ("json", "markdown", "html"),
        save: bool = True,
    ) -> Tuple[ProjectReport, Dict[str, Path]]:
        """Execute tests with coverage tracking and produce coverage reports."""
        self.scan()
        detect_edge_cases(self.modules)
        test_run, file_covs, overall = run_tests(
            self.project_root,
            modules=self.modules,
            framework=self.framework,
        )
        report = build_project_report(
            self.project_root,
            self.modules,
            self.test_files,
            file_coverages=file_covs,
            overall_coverage=overall,
            test_run=test_run,
        )
        written = save_reports(report, self.report_dir, formats=formats) if save else {}
        return report, written

    def watch(
        self,
        *,
        auto_generate: bool = False,
        interval_s: float = 1.0,
        formats: Iterable[str] = ("json", "markdown", "html"),
    ) -> List[ProjectReport]:
        """Continuously watch source/test changes and update coverage reports."""
        return watch_project(
            self.project_root,
            report_dir=self.report_dir,
            test_output_dir=self.test_output_dir,
            framework=self.framework,
            auto_generate=auto_generate,
            interval_s=interval_s,
            formats=formats,
            include_private=self.include_private,
        )
