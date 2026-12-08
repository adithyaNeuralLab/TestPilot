"""Project profiles, hierarchical coverage thresholds, and monorepo configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover
    tomllib = None  # type: ignore[assignment]


@dataclass
class ThresholdConfig:
    """Configurable coverage thresholds across project hierarchy levels."""

    project: float = 0.0
    package: float = 0.0
    module: float = 0.0
    cls: float = 0.0
    function: float = 0.0
    branch: float = 0.0
    fail_on_regression: bool = False


@dataclass
class ProfilePreset:
    """Preset configuration for common Python project stacks."""

    name: str
    description: str
    framework: str = "unittest"
    extra_ignore_dirs: Set[str] = field(default_factory=set)
    mock_hints: List[str] = field(default_factory=list)
    default_thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)


BUILTIN_PROFILES: Dict[str, ProfilePreset] = {
    "library": ProfilePreset(
        name="library",
        description="Standard Python library / package profile",
        framework="unittest",
        default_thresholds=ThresholdConfig(project=75.0, module=60.0),
    ),
    "django": ProfilePreset(
        name="django",
        description="Django web application profile",
        framework="unittest",
        extra_ignore_dirs={"migrations", "staticfiles", "media"},
        mock_hints=["django.db", "django.http", "django.conf.settings"],
        default_thresholds=ThresholdConfig(project=70.0),
    ),
    "flask": ProfilePreset(
        name="flask",
        description="Flask web API / service profile",
        framework="pytest",
        extra_ignore_dirs={"instance", "migrations"},
        mock_hints=["flask.request", "flask.g", "sqlite3"],
        default_thresholds=ThresholdConfig(project=70.0),
    ),
    "fastapi": ProfilePreset(
        name="fastapi",
        description="FastAPI async service profile",
        framework="pytest",
        mock_hints=["httpx", "fastapi.Depends", "pydantic"],
        default_thresholds=ThresholdConfig(project=75.0),
    ),
    "cli": ProfilePreset(
        name="cli",
        description="Command-line tool profile",
        framework="unittest",
        mock_hints=["sys.argv", "subprocess", "os.environ"],
        default_thresholds=ThresholdConfig(project=75.0),
    ),
    "data-science": ProfilePreset(
        name="data-science",
        description="Data science / analytics pipeline profile",
        framework="pytest",
        extra_ignore_dirs={"notebooks", "data", ".ipynb_checkpoints"},
        mock_hints=["pandas", "numpy", "filesystem"],
        default_thresholds=ThresholdConfig(project=65.0),
    ),
    "ml": ProfilePreset(
        name="ml",
        description="Machine learning training & inference pipeline profile",
        framework="pytest",
        extra_ignore_dirs={"checkpoints", "weights", "runs", "wandb"},
        mock_hints=["torch", "tensorflow", "random", "filesystem"],
        default_thresholds=ThresholdConfig(project=65.0),
    ),
}


@dataclass
class ProjectConfig:
    """Resolved TestPilot configuration for a repository or monorepo package."""

    project_root: str
    profile: str = "library"
    framework: str = "unittest"
    include_private: bool = False
    ignore_dirs: Set[str] = field(default_factory=set)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    report_formats: List[str] = field(default_factory=lambda: ["json", "markdown", "html"])
    workers: int = 1
    package_roots: List[str] = field(default_factory=list)


def _simple_toml_load(text: str) -> Dict[str, Any]:
    """Minimal fallback TOML loader for Python < 3.11."""
    if tomllib is not None:
        return tomllib.loads(text)
    data: Dict[str, Any] = {}
    section = data
    for raw_line in text.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            sec_name = line[1:-1].strip()
            cur = data
            for part in sec_name.split("."):
                cur = cur.setdefault(part, {})
            section = cur
        elif "=" in line:
            k, v = [p.strip() for p in line.split("=", 1)]
            if v.lower() in {"true", "false"}:
                section[k] = v.lower() == "true"
            elif v.startswith(('"', "'")) and v.endswith(('"', "'")):
                section[k] = v[1:-1]
            else:
                try:
                    section[k] = float(v) if "." in v else int(v)
                except ValueError:
                    section[k] = v
    return data


def detect_profile(root: Path) -> str:
    """Auto-detect an appropriate project profile from repository contents."""
    pyproject = root / "pyproject.toml"
    reqs = ""
    for candidate in (pyproject, root / "requirements.txt", root / "setup.cfg"):
        if candidate.exists():
            try:
                reqs += candidate.read_text(encoding="utf-8", errors="ignore").lower()
            except OSError:
                pass
    if (root / "manage.py").exists() or "django" in reqs:
        return "django"
    if "fastapi" in reqs:
        return "fastapi"
    if "flask" in reqs:
        return "flask"
    if any(k in reqs for k in ("torch", "tensorflow", "scikit-learn", "keras")):
        return "ml"
    if any(k in reqs for k in ("pandas", "numpy", "scipy", "matplotlib")):
        return "data-science"
    if "[project.scripts]" in reqs or "console_scripts" in reqs:
        return "cli"
    return "library"


def load_config(project_root: Path | str, *, profile_override: Optional[str] = None) -> ProjectConfig:
    """Load TestPilot configuration from ``testpilot.toml`` or ``pyproject.toml``."""
    root = Path(project_root).resolve()
    raw_tp: Dict[str, Any] = {}

    tp_toml = root / "testpilot.toml"
    pyproject = root / "pyproject.toml"
    if tp_toml.exists():
        raw_tp = _simple_toml_load(tp_toml.read_text(encoding="utf-8"))
    elif pyproject.exists():
        parsed = _simple_toml_load(pyproject.read_text(encoding="utf-8"))
        raw_tp = parsed.get("tool", {}).get("testpilot", {})

    profile_name = profile_override or raw_tp.get("profile") or detect_profile(root)
    if profile_name not in BUILTIN_PROFILES:
        profile_name = "library"
    preset = BUILTIN_PROFILES[profile_name]

    th_raw = raw_tp.get("thresholds", {})
    thresholds = ThresholdConfig(
        project=float(th_raw.get("project", preset.default_thresholds.project)),
        package=float(th_raw.get("package", preset.default_thresholds.package)),
        module=float(th_raw.get("module", preset.default_thresholds.module)),
        cls=float(th_raw.get("class", preset.default_thresholds.cls)),
        function=float(th_raw.get("function", preset.default_thresholds.function)),
        branch=float(th_raw.get("branch", preset.default_thresholds.branch)),
        fail_on_regression=bool(th_raw.get("fail_on_regression", False)),
    )

    return ProjectConfig(
        project_root=str(root),
        profile=profile_name,
        framework=str(raw_tp.get("framework", "unittest")),
        include_private=bool(raw_tp.get("include_private", False)),
        ignore_dirs=set(preset.extra_ignore_dirs) | set(raw_tp.get("ignore_dirs", [])),
        thresholds=thresholds,
        report_formats=list(raw_tp.get("report_formats", ["json", "markdown", "html"])),
        workers=int(raw_tp.get("workers", 1)),
        package_roots=list(raw_tp.get("packages", [])),
    )


def discover_monorepo_packages(root: Path | str) -> List[Path]:
    """Discover sub-packages inside a monorepo workspace."""
    base = Path(root).resolve()
    found: List[Path] = []
    for container_name in ("packages", "services", "apps", "libs", "modules"):
        container = base / container_name
        if not container.is_dir():
            continue
        for entry in sorted(container.iterdir()):
            if not entry.is_dir() or entry.name.startswith("."):
                continue
            if (
                (entry / "pyproject.toml").exists()
                or (entry / "setup.py").exists()
                or (entry / "src").is_dir()
                or any(entry.glob("*.py"))
            ):
                found.append(entry)
    if not found:
        for entry in sorted(base.iterdir()):
            if entry.is_dir() and entry.name not in {"tests", "test", "src", "docs", ".git", ".testpilot"}:
                if (entry / "pyproject.toml").exists() or (entry / "testpilot.toml").exists():
                    found.append(entry)
    return found


def check_thresholds(
    report: Any,
    thresholds: ThresholdConfig,
) -> List[str]:
    """Evaluate coverage thresholds at project, module, class, and function levels.

    Returns a list of human-readable violation messages (empty if all pass).
    """
    violations: List[str] = []
    if thresholds.project > 0 and report.overall_coverage_percent is not None:
        if report.overall_coverage_percent < thresholds.project:
            violations.append(
                f"Project line coverage {report.overall_coverage_percent:.2f}% < {thresholds.project:.2f}%"
            )
    if thresholds.branch > 0 and report.overall_branch_coverage is not None:
        if report.overall_branch_coverage < thresholds.branch:
            violations.append(
                f"Project branch coverage {report.overall_branch_coverage:.2f}% < {thresholds.branch:.2f}%"
            )
    if thresholds.module > 0:
        for fc in report.file_coverages:
            if fc.coverage_percent < thresholds.module:
                violations.append(
                    f"Module '{fc.module_name}' coverage {fc.coverage_percent:.2f}% < {thresholds.module:.2f}%"
                )
    if thresholds.cls > 0:
        for mod in report.modules:
            for cls in mod.classes:
                covs = [m.coverage_percent for m in cls.methods if m.coverage_percent is not None]
                if covs:
                    avg = sum(covs) / len(covs)
                    if avg < thresholds.cls:
                        violations.append(
                            f"Class '{mod.module_name}.{cls.name}' coverage {avg:.2f}% < {thresholds.cls:.2f}%"
                        )
    if thresholds.function > 0:
        for mod in report.modules:
            for fn in mod.all_functions:
                if fn.coverage_percent is not None and fn.coverage_percent < thresholds.function:
                    violations.append(
                        f"Function '{mod.module_name}.{fn.qualname}' coverage {fn.coverage_percent:.2f}% < {thresholds.function:.2f}%"
                    )
    return violations
