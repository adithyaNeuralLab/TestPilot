"""TestPilot — Intelligent Automated Test Generator (v0.2.0, 100% Offline)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .analyzer import (
    analyze_failures,
    analyze_test_quality,
    benchmark_functions,
    detect_flaky_tests,
    minimize_test_suite,
    recommend_tests,
    test_concurrency,
)
from .config import (
    BUILTIN_PROFILES,
    ProjectConfig,
    ThresholdConfig,
    check_thresholds,
    detect_profile,
    discover_monorepo_packages,
    load_config,
)
from .coverage_engine import CoverageTracker, compute_coverage
from .edge_cases import detect_edge_cases, probe_function_edge_cases
from .factories import build_mock_scaffolding, generate_class_factory_code, generate_dataset_variants
from .fuzz_and_property import fuzz_project, run_property_tests
from .generator import (
    generate_dependency_integration_tests,
    generate_tests,
    rollback_last_generation,
)
from .git_integration import (
    append_coverage_history,
    compare_with_baseline,
    detect_code_regressions,
    generate_ci_configs,
    get_changed_python_files,
    get_file_churn,
    load_coverage_history,
    save_baseline,
)
from .models import (
    BranchInfo,
    ClassInfo,
    ConcurrencyIssue,
    ConditionInfo,
    CoverageSnapshot,
    DecisionRecord,
    EdgeCase,
    FailureCluster,
    FileCoverage,
    FlakyTestFinding,
    FunctionInfo,
    FuzzFailure,
    FuzzReport,
    GeneratedTestFile,
    ModuleInfo,
    MutantResult,
    MutationReport,
    ParameterInfo,
    PerformanceResult,
    ProjectReport,
    PropertyTestOutcome,
    QualityIssue,
    RecommendationItem,
    SecurityFinding,
    TestCaseResult,
    TestRunResult,
)
from .mutation import run_mutation_testing
from .plugins import DEFAULT_REGISTRY, PluginRegistry
from .reporter import (
    build_project_report,
    format_terminal_summary,
    save_reports,
    write_cobertura_xml,
    write_html_report,
    write_json_report,
    write_junit_xml,
    write_lcov_report,
    write_markdown_report,
    write_sarif_report,
)
from .runner import get_platform_metadata, run_cross_platform_matrix, run_tests, select_impacted_tests
from .scanner import build_call_graphs, identify_untested_functions, scan_project
from .symbolic import generate_symbolic_cases, infer_return_assertion, partition_input_domains, solve_constraints
from .watcher import run_cycle, watch_project
from .web_ui import create_ui_server, serve_ui

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BUILTIN_PROFILES",
    "DEFAULT_REGISTRY",
    "PluginRegistry",
    "ProjectConfig",
    "ThresholdConfig",
    "TestPilot",
    "BranchInfo",
    "ClassInfo",
    "ConcurrencyIssue",
    "ConditionInfo",
    "CoverageSnapshot",
    "CoverageTracker",
    "DecisionRecord",
    "EdgeCase",
    "FailureCluster",
    "FileCoverage",
    "FlakyTestFinding",
    "FunctionInfo",
    "FuzzFailure",
    "FuzzReport",
    "GeneratedTestFile",
    "ModuleInfo",
    "MutantResult",
    "MutationReport",
    "ParameterInfo",
    "PerformanceResult",
    "ProjectReport",
    "PropertyTestOutcome",
    "QualityIssue",
    "RecommendationItem",
    "SecurityFinding",
    "TestCaseResult",
    "TestRunResult",
    "analyze_failures",
    "analyze_test_quality",
    "append_coverage_history",
    "benchmark_functions",
    "build_call_graphs",
    "build_mock_scaffolding",
    "build_project_report",
    "check_thresholds",
    "compare_with_baseline",
    "compute_coverage",
    "create_ui_server",
    "detect_code_regressions",
    "detect_edge_cases",
    "detect_flaky_tests",
    "detect_profile",
    "discover_monorepo_packages",
    "format_terminal_summary",
    "fuzz_project",
    "generate_ci_configs",
    "generate_class_factory_code",
    "generate_dataset_variants",
    "generate_dependency_integration_tests",
    "generate_symbolic_cases",
    "generate_tests",
    "get_changed_python_files",
    "get_file_churn",
    "get_platform_metadata",
    "identify_untested_functions",
    "infer_return_assertion",
    "load_config",
    "load_coverage_history",
    "minimize_test_suite",
    "partition_input_domains",
    "probe_function_edge_cases",
    "recommend_tests",
    "rollback_last_generation",
    "run_cross_platform_matrix",
    "run_cycle",
    "run_mutation_testing",
    "run_property_tests",
    "run_tests",
    "save_baseline",
    "save_reports",
    "scan_project",
    "select_impacted_tests",
    "serve_ui",
    "solve_constraints",
    "test_concurrency",
    "watch_project",
    "write_cobertura_xml",
    "write_html_report",
    "write_json_report",
    "write_junit_xml",
    "write_lcov_report",
    "write_markdown_report",
    "write_sarif_report",
]


class TestPilot:
    """High-level offline orchestrator for intelligent test generation, verification, and coverage."""

    def __init__(
        self,
        project_root: Path | str = ".",
        *,
        include_private: Optional[bool] = None,
        framework: Optional[str] = None,
        profile: Optional[str] = None,
        report_dir: Optional[Path | str] = None,
        test_output_dir: Optional[Path | str] = None,
        workers: Optional[int] = None,
    ) -> None:
        self.project_root = Path(project_root).resolve()
        self.config = load_config(self.project_root, profile_override=profile)
        self.include_private = (
            self.config.include_private if include_private is None else include_private
        )
        self.framework = framework or self.config.framework
        self.workers = workers if workers is not None else self.config.workers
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
        DEFAULT_REGISTRY.load_local_plugins(self.project_root)
        self.modules: List[ModuleInfo] = []
        self.test_files: List[Path] = []

    def scan(self) -> List[ModuleInfo]:
        self.modules, self.test_files = scan_project(
            self.project_root,
            include_private=self.include_private,
            ignore_dirs=self.config.ignore_dirs,
        )
        return self.modules

    def detect_edge_cases(self, *, probe: bool = False) -> Dict[str, List[EdgeCase]]:
        if not self.modules:
            self.scan()
        edges = detect_edge_cases(self.modules)
        if probe:
            for mod in self.modules:
                for fn in mod.all_functions:
                    probe_function_edge_cases(fn, self.project_root)
        return edges

    def find_untested(self, *, coverage_threshold: float = 0.0) -> List[FunctionInfo]:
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
        parametrize: bool = True,
        include_factories: bool = False,
    ) -> List[GeneratedTestFile]:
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
            parametrize=parametrize,
            include_factories=include_factories,
        )

    def run_and_report(
        self,
        *,
        formats: Optional[Iterable[str]] = None,
        save: bool = True,
        with_mutation: bool = False,
    ) -> Tuple[ProjectReport, Dict[str, Path]]:
        self.scan()
        detect_edge_cases(self.modules)
        test_run, file_covs, overall = run_tests(
            self.project_root,
            modules=self.modules,
            framework=self.framework,
            workers=self.workers,
        )
        mut_rep = (
            run_mutation_testing(self.project_root, self.modules)
            if with_mutation
            else None
        )
        churn = get_file_churn(self.project_root)
        report = build_project_report(
            self.project_root,
            self.modules,
            self.test_files,
            file_coverages=file_covs,
            overall_coverage=overall,
            test_run=test_run,
            mutation_report=mut_rep,
            profile=self.config.profile,
            churn_by_file=churn,
        )
        if save:
            report.history = append_coverage_history(self.project_root, report)
            written = save_reports(
                report,
                self.report_dir,
                formats=formats or self.config.report_formats,
            )
        else:
            written = {}
        return report, written

    def mutate(self, *, max_mutants: int = 30) -> MutationReport:
        if not self.modules:
            self.scan()
        return run_mutation_testing(self.project_root, self.modules, max_mutants=max_mutants)

    def fuzz(self, *, trials: int = 25, seed: int = 42, aggressive: bool = False) -> FuzzReport:
        if not self.modules:
            self.scan()
        return fuzz_project(
            self.project_root,
            self.modules,
            trials_per_function=trials,
            seed=seed,
            aggressive=aggressive,
        )

    def property_test(self, *, trials: int = 20, seed: int = 123) -> List[PropertyTestOutcome]:
        if not self.modules:
            self.scan()
        return run_property_tests(self.project_root, self.modules, trials=trials, seed=seed)

    def recommend(self) -> List[RecommendationItem]:
        if not self.modules:
            self.scan()
        return recommend_tests(self.modules, churn_by_file=get_file_churn(self.project_root))

    def watch(
        self,
        *,
        auto_generate: bool = False,
        interval_s: float = 1.0,
        formats: Optional[Iterable[str]] = None,
    ) -> List[ProjectReport]:
        return watch_project(
            self.project_root,
            report_dir=self.report_dir,
            test_output_dir=self.test_output_dir,
            framework=self.framework,
            auto_generate=auto_generate,
            interval_s=interval_s,
            formats=formats or self.config.report_formats,
            include_private=self.include_private,
            workers=self.workers,
        )
