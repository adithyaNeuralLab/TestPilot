"""Data models for TestPilot v0.2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ParameterInfo:
    """Metadata describing a function or method parameter."""

    name: str
    annotation: Optional[str] = None
    default: Optional[str] = None
    has_default: bool = False
    kind: str = "positional"
    inferred_types: List[str] = field(default_factory=list)


@dataclass
class EdgeCase:
    """Represents a statically detected, solved, or probed edge case."""

    category: str
    description: str
    param_name: Optional[str] = None
    sample_args: Dict[str, str] = field(default_factory=dict)
    expected_exception: Optional[str] = None
    expected_return_expr: Optional[str] = None
    rationale: str = ""
    line_number: Optional[int] = None
    source: str = "heuristic"  # heuristic | symbolic | security | recursion | plugin


@dataclass
class BranchInfo:
    """Represents a control-flow branch outcome inside a function."""

    branch_id: str
    line_number: int
    kind: str  # if_true | if_false | loop_enter | loop_exit | except | finally
    condition_expr: str = ""
    covered: bool = False


@dataclass
class ConditionInfo:
    """Represents an atomic boolean condition and its observed Truth/False/MC-DC status."""

    condition_id: str
    decision_line: int
    expr: str
    seen_true: bool = False
    seen_false: bool = False
    mcdc_independent: bool = False


@dataclass
class DecisionRecord:
    """Decision node containing atomic conditions for MC/DC tracking."""

    decision_line: int
    expr: str
    conditions: List[ConditionInfo] = field(default_factory=list)
    observed_vectors: List[Tuple[bool, Tuple[bool, ...]]] = field(default_factory=list)


@dataclass
class QualityIssue:
    """Static code-quality or test-quality finding."""

    severity: str  # info | warning | error
    code: str
    message: str
    file_path: str
    line_number: int
    symbol: Optional[str] = None
    suggestion: str = ""


@dataclass
class SecurityFinding:
    """Security-oriented finding and suggested exploit-input test."""

    category: str  # path_traversal | injection | unsafe_deserialization | sensitive_data | permissions
    severity: str
    description: str
    file_path: str
    line_number: int
    function_name: str
    sample_payload: Dict[str, str] = field(default_factory=dict)


@dataclass
class FunctionInfo:
    """Metadata and multi-metric coverage status for a Python function or method."""

    name: str
    qualname: str
    module_name: str
    file_path: str
    start_line: int
    end_line: int
    parameters: List[ParameterInfo] = field(default_factory=list)
    return_annotation: Optional[str] = None
    docstring: Optional[str] = None
    is_async: bool = False
    is_generator: bool = False
    is_method: bool = False
    is_property: bool = False
    is_abstract: bool = False
    is_recursive: bool = False
    class_name: Optional[str] = None
    decorators: List[str] = field(default_factory=list)
    raises: List[str] = field(default_factory=list)
    except_lines: List[int] = field(default_factory=list)
    finally_lines: List[int] = field(default_factory=list)
    calls: List[str] = field(default_factory=list)
    external_deps: List[str] = field(default_factory=list)
    complexity: int = 1
    executable_lines: List[int] = field(default_factory=list)
    branches: List[BranchInfo] = field(default_factory=list)
    decisions: List[DecisionRecord] = field(default_factory=list)
    is_private: bool = False
    has_static_test: bool = False
    matched_tests: List[str] = field(default_factory=list)
    coverage_percent: Optional[float] = None
    branch_coverage_percent: Optional[float] = None
    condition_coverage_percent: Optional[float] = None
    path_coverage_percent: Optional[float] = None
    mcdc_coverage_percent: Optional[float] = None
    exception_coverage_percent: Optional[float] = None
    observed_paths: List[str] = field(default_factory=list)
    estimated_paths: int = 1
    covered_lines: List[int] = field(default_factory=list)
    missed_lines: List[int] = field(default_factory=list)
    edge_cases: List[EdgeCase] = field(default_factory=list)

    @property
    def is_tested(self) -> bool:
        """Return True if the function has a matched test or observed coverage."""
        if self.coverage_percent is not None:
            return self.coverage_percent > 0.0 and (
                self.has_static_test or len(self.covered_lines) > 0
            )
        return self.has_static_test

    @property
    def signature_text(self) -> str:
        """Format a readable function signature."""
        parts: List[str] = []
        for param in self.parameters:
            piece = param.name
            if param.kind == "vararg":
                piece = f"*{piece}"
            elif param.kind == "kwarg":
                piece = f"**{piece}"
            if param.annotation:
                piece = f"{piece}: {param.annotation}"
            if param.has_default and param.default is not None:
                piece = f"{piece} = {param.default}"
            parts.append(piece)
        ret = f" -> {self.return_annotation}" if self.return_annotation else ""
        prefix = "async def" if self.is_async else "def"
        return f"{prefix} {self.name}({', '.join(parts)}){ret}"


@dataclass
class ClassInfo:
    """Metadata for a Python class."""

    name: str
    file_path: str
    start_line: int
    end_line: int
    bases: List[str] = field(default_factory=list)
    docstring: Optional[str] = None
    is_abstract: bool = False
    is_protocol: bool = False
    is_dataclass: bool = False
    is_pydantic_like: bool = False
    is_context_manager: bool = False
    is_iterator: bool = False
    is_exception: bool = False
    init_params: List[ParameterInfo] = field(default_factory=list)
    methods: List[FunctionInfo] = field(default_factory=list)


@dataclass
class ModuleInfo:
    """Metadata for a scanned Python module."""

    file_path: str
    module_name: str
    docstring: Optional[str] = None
    imports: List[str] = field(default_factory=list)
    functions: List[FunctionInfo] = field(default_factory=list)
    classes: List[ClassInfo] = field(default_factory=list)
    executable_lines: List[int] = field(default_factory=list)
    quality_issues: List[QualityIssue] = field(default_factory=list)
    security_findings: List[SecurityFinding] = field(default_factory=list)
    parse_error: Optional[str] = None

    @property
    def all_functions(self) -> List[FunctionInfo]:
        """Return all top-level functions and class methods in the module."""
        items = list(self.functions)
        for cls in self.classes:
            items.extend(cls.methods)
        return items


@dataclass
class FileCoverage:
    """Line, branch, condition, MC/DC, path, and exception coverage metrics."""

    file_path: str
    module_name: str
    total_lines: int
    covered_lines: List[int] = field(default_factory=list)
    missed_lines: List[int] = field(default_factory=list)
    coverage_percent: float = 0.0
    total_branches: int = 0
    covered_branches: int = 0
    branch_coverage_percent: float = 100.0
    total_conditions: int = 0
    covered_conditions: int = 0
    condition_coverage_percent: float = 100.0
    mcdc_covered: int = 0
    mcdc_coverage_percent: float = 100.0
    path_coverage_percent: float = 100.0
    exception_coverage_percent: float = 100.0
    function_coverages: Dict[str, float] = field(default_factory=dict)


@dataclass
class TestCaseResult:
    """Outcome for an individual test case."""

    name: str
    status: str  # passed | failed | error | skipped
    duration_ms: float = 0.0
    message: Optional[str] = None
    worker_id: int = 0
    peak_memory_kb: float = 0.0


@dataclass
class TestRunResult:
    """Aggregated outcome from executing a test suite."""

    framework: str
    total: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0
    duration_s: float = 0.0
    peak_memory_kb: float = 0.0
    workers: int = 1
    success: bool = False
    stdout: str = ""
    stderr: str = ""
    cases: List[TestCaseResult] = field(default_factory=list)


@dataclass
class GeneratedTestFile:
    """Result of generating or updating a unit-test file."""

    source_file: str
    test_file: str
    functions_targeted: List[str] = field(default_factory=list)
    edge_cases_included: int = 0
    created: bool = False
    updated: bool = False
    skipped_approval: bool = False
    backup_file: Optional[str] = None
    content: str = ""
    documentation: str = ""


@dataclass
class MutantResult:
    """Result for a single code mutant."""

    mutant_id: str
    file_path: str
    function_name: str
    line_number: int
    operator: str
    description: str
    status: str  # killed | survived | timeout | error


@dataclass
class MutationReport:
    """Aggregated mutation testing results."""

    total_mutants: int = 0
    killed: int = 0
    survived: int = 0
    timeouts: int = 0
    errors: int = 0
    mutation_score: float = 0.0
    mutants: List[MutantResult] = field(default_factory=list)


@dataclass
class FuzzFailure:
    """Discovered failure during fuzzing with seed for deterministic replay."""

    function_name: str
    seed: int
    trial: int
    kwargs_repr: Dict[str, str]
    exception_type: str
    message: str


@dataclass
class FuzzReport:
    """Summary of a fuzzing campaign."""

    functions_fuzzed: int = 0
    total_trials: int = 0
    failures: List[FuzzFailure] = field(default_factory=list)
    seed: int = 0


@dataclass
class PropertyTestOutcome:
    """Outcome for an inferred property-based test."""

    function_name: str
    property_name: str
    description: str
    trials: int = 0
    passed: bool = True
    counterexample: Optional[str] = None


@dataclass
class FlakyTestFinding:
    """Represents a test showing non-deterministic behavior across runs."""

    test_name: str
    runs: int
    passes: int
    failures: int
    seeds_failed: List[int] = field(default_factory=list)
    reason: str = ""


@dataclass
class FailureCluster:
    """Grouped test failures sharing a root cause."""

    cluster_id: str
    exception_type: str
    root_location: str
    category: str  # assertion | runtime_error | setup_error
    count: int
    test_names: List[str] = field(default_factory=list)
    suggested_fix: str = ""


@dataclass
class RecommendationItem:
    """Prioritized testing recommendation for a function."""

    qualname: str
    module_name: str
    file_path: str
    line_number: int
    priority_score: float
    complexity: int
    branch_count: int
    centrality: int
    churn_count: int
    coverage_percent: float
    reasons: List[str] = field(default_factory=list)


@dataclass
class PerformanceResult:
    """Execution timing and memory allocation summary for a function."""

    function_name: str
    avg_ms: float
    max_ms: float
    peak_memory_kb: float
    slow_warning: bool = False
    memory_warning: bool = False


@dataclass
class ConcurrencyIssue:
    """Detected concurrency issue during multithreaded or async stress testing."""

    function_name: str
    mode: str  # thread | async
    issue_type: str  # race_condition | exception | deadlock_timeout
    details: str


@dataclass
class CoverageSnapshot:
    """Historical coverage snapshot for trend & regression comparison."""

    timestamp: str
    commit_sha: Optional[str] = None
    overall_line_coverage: float = 0.0
    overall_branch_coverage: float = 100.0
    total_functions: int = 0
    tested_functions: int = 0
    mutation_score: Optional[float] = None


@dataclass
class ProjectReport:
    """Full project analysis, test, quality, mutation, and coverage snapshot."""

    project_root: str
    timestamp: str
    profile: str = "library"
    platform_info: Dict[str, str] = field(default_factory=dict)
    modules: List[ModuleInfo] = field(default_factory=list)
    test_files: List[str] = field(default_factory=list)
    total_functions: int = 0
    tested_functions: int = 0
    untested_functions: List[FunctionInfo] = field(default_factory=list)
    total_edge_cases: int = 0
    overall_coverage_percent: Optional[float] = None
    overall_branch_coverage: Optional[float] = None
    overall_condition_coverage: Optional[float] = None
    overall_mcdc_coverage: Optional[float] = None
    overall_path_coverage: Optional[float] = None
    overall_exception_coverage: Optional[float] = None
    file_coverages: List[FileCoverage] = field(default_factory=list)
    test_run: Optional[TestRunResult] = None
    mutation_report: Optional[MutationReport] = None
    quality_issues: List[QualityIssue] = field(default_factory=list)
    security_findings: List[SecurityFinding] = field(default_factory=list)
    failure_clusters: List[FailureCluster] = field(default_factory=list)
    recommendations: List[RecommendationItem] = field(default_factory=list)
    call_graph: Dict[str, List[str]] = field(default_factory=dict)
    history: List[CoverageSnapshot] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the report to a JSON-safe dictionary."""
        return asdict(self)
