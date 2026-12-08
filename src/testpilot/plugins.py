"""Extensible plugin architecture for TestPilot."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

from .models import EdgeCase, FunctionInfo, ProjectReport


@runtime_checkable
class EdgeCasePlugin(Protocol):
    """Plugin hook that inspects a FunctionInfo and yields extra EdgeCases."""

    name: str

    def detect(self, fn: FunctionInfo) -> List[EdgeCase]: ...


@runtime_checkable
class AssertionPlugin(Protocol):
    """Plugin hook that generates custom assertion lines for a FunctionInfo."""

    name: str

    def suggest_assertions(self, fn: FunctionInfo, result_var: str, framework: str) -> List[str]: ...


@runtime_checkable
class PolicyPlugin(Protocol):
    """Plugin hook that evaluates a ProjectReport and returns policy violations."""

    name: str

    def evaluate(self, report: ProjectReport) -> List[str]: ...


class PluginRegistry:
    """Central registry for TestPilot extension plugins."""

    def __init__(self) -> None:
        self.edge_case_plugins: Dict[str, Any] = {}
        self.assertion_plugins: Dict[str, Any] = {}
        self.framework_renderers: Dict[str, Callable[..., str]] = {}
        self.coverage_backends: Dict[str, Any] = {}
        self.execution_strategies: Dict[str, Callable[..., Any]] = {}
        self.policy_plugins: Dict[str, Any] = {}

    def register_edge_case_plugin(self, name: str, plugin: Any) -> None:
        self.edge_case_plugins[name] = plugin

    def register_assertion_plugin(self, name: str, plugin: Any) -> None:
        self.assertion_plugins[name] = plugin

    def register_framework(self, name: str, renderer: Callable[..., str]) -> None:
        self.framework_renderers[name] = renderer

    def register_coverage_backend(self, name: str, backend: Any) -> None:
        self.coverage_backends[name] = backend

    def register_execution_strategy(self, name: str, strategy: Callable[..., Any]) -> None:
        self.execution_strategies[name] = strategy

    def register_policy_plugin(self, name: str, plugin: Any) -> None:
        self.policy_plugins[name] = plugin

    def run_edge_case_plugins(self, fn: FunctionInfo) -> List[EdgeCase]:
        collected: List[EdgeCase] = []
        for plugin in self.edge_case_plugins.values():
            fn_call = getattr(plugin, "detect", plugin)
            if callable(fn_call):
                for ec in fn_call(fn) or []:
                    ec.source = "plugin"
                    collected.append(ec)
        return collected

    def run_assertion_plugins(
        self,
        fn: FunctionInfo,
        result_var: str,
        framework: str,
    ) -> List[str]:
        lines: List[str] = []
        for plugin in self.assertion_plugins.values():
            fn_call = getattr(plugin, "suggest_assertions", plugin)
            if callable(fn_call):
                lines.extend(fn_call(fn, result_var, framework) or [])
        return lines

    def run_policy_plugins(self, report: ProjectReport) -> List[str]:
        violations: List[str] = []
        for plugin in self.policy_plugins.values():
            fn_call = getattr(plugin, "evaluate", plugin)
            if callable(fn_call):
                violations.extend(fn_call(report) or [])
        return violations

    def load_local_plugins(self, project_root: Path | str) -> List[str]:
        """Load Python plugin modules from ``<project_root>/.testpilot/plugins/*.py``."""
        plugins_dir = Path(project_root).resolve() / ".testpilot" / "plugins"
        loaded: List[str] = []
        if not plugins_dir.is_dir():
            return loaded
        for py_file in sorted(plugins_dir.glob("*.py")):
            spec = importlib.util.spec_from_file_location(f"testpilot_plugin_{py_file.stem}", py_file)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                register_fn = getattr(mod, "register", None)
                if callable(register_fn):
                    register_fn(self)
                    loaded.append(py_file.name)
        return loaded


DEFAULT_REGISTRY = PluginRegistry()
