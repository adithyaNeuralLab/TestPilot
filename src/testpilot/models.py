"""Data models for TestPilot."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional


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
    """Represents a statically detected or probed edge case for a function."""

    category: str
    description: str
    param_name: Optional[str] = None
    sample_args: Dict[str, str] = field(default_factory=dict)
    expected_exception: Optional[str] = None
    rationale: str = ""
    line_number: Optional[int] = None


@dataclass
class FunctionInfo:
    """Metadata and test/coverage status for a Python function or method."""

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
    is_method: bool = False
    class_name: Optional[str] = None
    decorators: List[str] = field(default_factory=list)
    raises: List[str] = field(default_factory=list)
    complexity: int = 1
    executable_lines: List[int] = field(default_factory=list)
    is_private: bool = False
    has_static_test: bool = False
    matched_tests: List[str] = field(default_factory=list)
    coverage_percent: Optional[float] = None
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
    init_params: List[ParameterInfo] = field(default_factory=list)
    methods: List[FunctionInfo] = field(default_factory=list)


@dataclass
class ModuleInfo:
    """Metadata for a scanned Python module."""

    file_path: str
    module_name: str
    docstring: Optional[str] = None
    functions: List[FunctionInfo] = field(default_factory=list)
    classes: List[ClassInfo] = field(default_factory=list)
    executable_lines: List[int] = field(default_factory=list)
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
    """Line and function coverage metrics for a single source file."""

    file_path: str
    module_name: str
    total_lines: int
    covered_lines: List[int] = field(default_factory=list)
    missed_lines: List[int] = field(default_factory=list)
    coverage_percent: float = 0.0
    function_coverages: Dict[str, float] = field(default_factory=dict)


@dataclass
class TestCaseResult:
    """Outcome for an individual test case."""

    name: str
    status: str  # passed | failed | error | skipped
    duration_ms: float = 0.0
    message: Optional[str] = None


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
    content: str = ""


@dataclass
class ProjectReport:
    """Full project analysis, test, and coverage snapshot."""

    project_root: str
    timestamp: str
    modules: List[ModuleInfo] = field(default_factory=list)
    test_files: List[str] = field(default_factory=list)
    total_functions: int = 0
    tested_functions: int = 0
    untested_functions: List[FunctionInfo] = field(default_factory=list)
    total_edge_cases: int = 0
    overall_coverage_percent: Optional[float] = None
    file_coverages: List[FileCoverage] = field(default_factory=list)
    test_run: Optional[TestRunResult] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the report to a JSON-safe dictionary."""
        return asdict(self)
