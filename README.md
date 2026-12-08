# TestPilot — Intelligent Automated Test Generator

**TestPilot** is a zero-dependency, **100% offline** Python package that scans source code, identifies untested functions, detects edge cases via static AST analysis, generates runnable unit-test templates, executes test suites with built-in line & function coverage tracking, and continuously updates coverage reports whenever code changes.

---

## Key Features

- **100% Offline & Zero Required Dependencies**: Built entirely on the Python standard library (`ast`, `unittest`, `sys.settrace`, `argparse`). No internet connection, external API keys, or third-party packages required.
- **AST Source Scanner**: Discovers Python modules (including `src/` layouts), extracts functions, `async` functions, classes, methods (`@staticmethod`, `@classmethod`), type annotations, defaults, raised exceptions, and McCabe cyclomatic complexity.
- **Untested Function Detection**: Combines static AST test-reference mapping with dynamic line-coverage execution to pinpoint untested and low-coverage functions, prioritized by complexity.
- **Intelligent Edge-Case Detector**: Statically detects boundary comparisons (`c - 1`, `c`, `c + 1`), division/modulo by zero, `None` / `Optional` paths, empty & single-element collections, empty/whitespace/unicode strings, boolean branches, and `raise` guard conditions — plus optional offline runtime probing (`--probe`).
- **Automated Unit-Test Generator**: Generates clean, runnable `unittest` (default) or `pytest` test templates including edge-case and `assertRaises` tests. Safely merges new tests into existing test files without overwriting custom user tests.
- **Built-In Test Runner & Coverage Engine**: Executes tests in an isolated subprocess instrumented with `sys.settrace` to compute per-file, per-function, and overall line coverage.
- **Continuous Watch Mode**: Monitors source and test files offline, automatically re-scanning, optionally generating tests for new functions, re-running tests, and updating JSON, Markdown, and standalone HTML coverage dashboards whenever code changes.

---

## Installation (Offline-Friendly)

Install locally from source using standard Python tooling:

```bash
pip install --no-build-isolation --no-deps -e .
```

Or standard editable/wheel installation:

```bash
pip install .
```

Optional integrations (`pytest`, `rich`) can be installed if desired, though **TestPilot works completely without them**:

```bash
pip install "testpilot[pytest]"
```

---

## CLI Quick Start

### 1. Full Autopilot (`pilot`)
Scan source code, detect edge cases, generate tests for untested functions, execute tests, and save JSON / Markdown / HTML coverage reports:

```bash
testpilot pilot .
```

### 2. Scan for Untested Functions (`scan`)

```bash
testpilot scan .
testpilot scan . --json
testpilot scan . --fail-on-untested
```

### 3. Detect Edge Cases (`edges`)

```bash
testpilot edges .
testpilot edges . --probe
testpilot edges . --json
```

### 4. Generate Unit-Test Templates (`generate`)

```bash
testpilot generate . --framework unittest
testpilot generate . --framework pytest --dry-run
testpilot generate . --all --max-edges 8
```

### 5. Run Tests & Coverage Reports (`run`)

```bash
testpilot run . --formats json markdown html
testpilot run . --fail-under 80
```

### 6. Continuous Watch Mode (`watch`)
Continuously monitor source code changes and update coverage reports in `.testpilot/`:

```bash
testpilot watch .
testpilot watch . --auto-generate --interval 1.0
```

You can also invoke TestPilot via module execution:

```bash
python -m testpilot --help
```

---

## Python API Usage

```python
from testpilot import TestPilot

pilot = TestPilot(project_root=".", framework="unittest")

# 1. Scan source code and map existing tests
modules = pilot.scan()

# 2. Identify untested functions
untested = pilot.find_untested()
for fn in untested:
    print(f"Untested: {fn.module_name}.{fn.qualname} (complexity={fn.complexity})")

# 3. Detect edge cases offline
edges = pilot.detect_edge_cases()

# 4. Generate unit-test templates for untested functions
generated = pilot.generate(max_edge_cases=6)

# 5. Execute tests and write JSON, Markdown, and standalone HTML coverage reports
report, files = pilot.run_and_report()
print(f"Overall Coverage: {report.overall_coverage_percent:.2f}%")

# 6. Continuously watch for code changes
# pilot.watch(auto_generate=True)
```

---

## Package Architecture

```text
TestPilot/
├── pyproject.toml
├── README.md
├── LICENSE
├── src/
│   └── testpilot/
│       ├── __init__.py         # Public API & TestPilot facade
│       ├── __main__.py         # python -m testpilot entry point
│       ├── cli.py              # CLI commands (scan, edges, generate, run, watch, pilot)
│       ├── models.py           # Typed dataclasses for modules, functions, edge cases & reports
│       ├── scanner.py          # AST scanner, complexity analyzer & static test mapper
│       ├── edge_cases.py       # Offline AST edge-case detector & safe runtime prober
│       ├── generator.py        # unittest / pytest test template & edge-case generator
│       ├── coverage_engine.py  # Pure-Python sys.settrace coverage tracker
│       ├── runner.py           # Subprocess test runner orchestrator
│       ├── _cov_runner.py      # Isolated subprocess runner entrypoint
│       ├── reporter.py         # Terminal, JSON, Markdown & offline HTML dashboard generators
│       └── watcher.py          # Offline polling file watcher for continuous coverage updates
└── tests/
    ├── test_scanner.py
    ├── test_edge_cases.py
    ├── test_generator_and_runner.py
    └── test_reporter_and_watcher.py
```

---

## Running TestPilot's Own Test Suite

```bash
python -m unittest discover -s tests -v
```

---

## License

MIT License — see [LICENSE](LICENSE).
