# TestPilot — Intelligent Automated Test Generator (`v0.2.1`)

**TestPilot** is a **100% offline, zero-required-dependency** Python testing toolkit that combines AI-free symbolic execution, constraint solving, multi-metric coverage analysis, mutation testing, property-based & fuzz testing, failure intelligence, and continuous watch mode in a single pure-Python package.

---

## Core Capabilities

### 1. AI-Free Intelligent Test Generation Engine
- **Symbolic Execution & Decision-Tree Analysis**: Traverses `if`/`elif`/`else` AST branches to extract root-to-leaf path conditions.
- **Pure-Python Constraint Solver**: Solves numeric interval constraints, string equality/prefix/suffix/length, `None` checks, boolean flags, and collection bounds, automatically pruning unsatisfiable (UNSAT) paths.
- **Input-Domain Partitioning & Intelligent Assertions**: Partitions parameter domains into equivalence classes and infers concrete `assertEqual`, `assertTrue`, `assertIsNone`, and `assertRaises` assertions directly from AST return expressions and symbolic evaluations.
- **Parameterized & Dependency-Aware Generation**: Emits data-driven `unittest.subTest` / `@pytest.mark.parametrize` tables, automatic `unittest.mock.patch` / `tempfile` / `sqlite3` scaffolding, Test Data Factories (`valid`, `boundary`, `nested`, `invalid`), and cross-function integration tests.
- **Broad Python Language Support**: Synchronous & `async` functions, generators (`yield`), iterators (`__iter__`/`__next__`), context managers (`__enter__`/`__exit__`), `@property`, decorators, abstract base classes (`ABC` concrete stub synthesis), inheritance, and `Protocol`s.
- **Safe Generation Controls**: `--dry-run` previews, automatic timestamped backups (`.testpilot/backups/`), overwrite protection, interactive approval prompts (`--approve-prompt`), and `testpilot rollback`.

### 2. Multi-Metric Coverage Engine
Measured completely offline via `sys.settrace` + AST CFG analysis:
- **Line Coverage** & **Function Coverage**
- **Branch Coverage** (`if_true`, `if_false`, `loop_enter`, `loop_exit`, `except`, `finally`)
- **Condition Coverage** (atomic boolean sub-condition truth/false coverage)
- **MC/DC Coverage** (Modified Condition/Decision Coverage independence pairs)
- **Path Coverage** (distinct runtime execution path signatures)
- **Exception & Error-Handling Coverage** (`try`/`except`/`finally` block tracking)

### 3. Mutation, Property-Based, Fuzz & Concurrency Testing
- **Mutation Testing (`mutate`)**: Applies controlled AST mutations (comparison operators, arithmetic operators, negated conditions, mutated return values) in an isolated temp workspace to compute mutation scores.
- **Property-Based Testing (`property`)**: Derives and tests invariants such as return-type preservation, idempotence, and commutativity.
- **Seeded Fuzz Testing (`fuzz`)**: Random, boundary, Unicode, malformed, security, and circular-reference fuzzing with deterministic seed replay.
- **Concurrency & Performance (`concurrency`, `perf`)**: Multi-threaded stress testing for race conditions/deadlocks alongside `time.perf_counter` + `tracemalloc` latency and memory profiling.

### 4. Test Quality, Impact Analysis, Git & CI/CD Integration
- **Test Quality & Code Quality (`quality`)**: Detects zero-assertion tests, weak/tautological assertions, duplicate test bodies, excessive mocking, global-state mutation, unreachable code, constant conditions, bare `except:`, potential `None` dereferences, and security patterns (path traversal, SQL/command injection, unsafe deserialization).
- **Test Minimization (`minimize`)** & **Flaky Test Detection (`flaky`)**: Greedy coverage-preserving set cover and shuffled multi-seed flakiness detection.
- **Git & Test Impact Analysis (`impact`, `baseline`, `history`, `ci-init`)**: Reverse call-graph test selection, regression diffing against Git refs, historical trend persistence, baseline regression gates, pre-commit hooks, GitHub Actions, and GitLab CI templates.
- **Profiles, Monorepos & Plugins**: Built-in profiles (`library`, `django`, `flask`, `fastapi`, `cli`, `data-science`, `ml`), hierarchical thresholds (`project`, `package`, `module`, `class`, `function`, `branch`), monorepo discovery (`monorepo`), and local plugins (`.testpilot/plugins/`).

### 5. Multi-Format Reports, Offline Dashboard & Local Web Studio
- Export formats: **JSON**, **Markdown**, **Interactive Standalone HTML Dashboard** (coverage heatmap, SVG dependency graph, historical trend chart, execution timeline — zero external CDN links), **JUnit XML**, **Cobertura XML**, **LCOV (`lcov.info`)**, and **SARIF v2.1.0**.
- **Local Web Studio (`testpilot ui`)**: Zero-dependency offline `http.server` UI for browsing functions, previewing/approving generated tests, running tests, and viewing mutation & coverage results.

---

## Installation

### From PyPI

```bash
pip install testpilot-offline
```

### 100% Offline From Source

```bash
pip install --no-build-isolation --no-deps -e .
```

Optional extras (`pytest`, `rich`) are supported if installed (`pip install "testpilot-offline[pytest]"`), but **all core features require zero third-party packages** (`import testpilot` / `testpilot` CLI).

---

## CLI Quick Reference

```bash
# Scan source code, detect edge cases, and identify untested functions
testpilot scan .
testpilot edges . --probe

# Generate tests with factories, dependency flows, and safety previews
testpilot generate . --dry-run
testpilot generate . --factories --deps

# Execute tests with multi-metric coverage and export all CI report formats
testpilot run . --workers 2 --formats json markdown html junit cobertura lcov sarif

# Continuous offline watch mode (auto-updates coverage reports on file changes)
testpilot watch . --auto-generate --interval 1.0

# Advanced verification suites
testpilot mutate . --max-mutants 30
testpilot fuzz . --trials 25 --seed 42
testpilot property . --trials 20
testpilot quality .
testpilot flaky . --runs 4
testpilot perf .
testpilot concurrency . --threads 4
testpilot recommend .
testpilot impact . --run
testpilot baseline . --save
testpilot history .
testpilot ci-init .
testpilot monorepo .
testpilot ui . --port 8765
```

---

## Open-Source Benchmark Validation

Evaluated offline against real open-source Python packages:

| Package | Mode | Tests Passed | Line Coverage | Branch Coverage | Mutation Score |
|---|---|---:|---:|---:|---:|
| **colorama** | Existing OSS test suite | 42/52 (10 OS-skipped) | 57.45% | 41.91% | 35.0% (7/20 killed) |
| **colorama** (source-only) | TestPilot zero-test auto-gen | 128/147 (4/4 syntax valid) | **81.14%** | **49.24%** | **100.0%** (15/15 killed) |
| **markupsafe** (pure-Python `src/`) | TestPilot zero-test auto-gen | 134/135 (99.3%, 0 failed) | **72.93%** | 30.77% | — |

---

## Running TestPilot's Own Test Suite

```bash
python -m unittest discover -s tests -v
```

---

## Architecture

```text
src/testpilot/
├── __init__.py          # Public API & TestPilot facade
├── __main__.py          # python -m testpilot entry point
├── cli.py               # 20+ CLI subcommands
├── config.py            # Project profiles, hierarchical thresholds, monorepo support
├── plugins.py           # Extensible plugin registry & local plugin loader
├── models.py            # Dataclasses for multi-metric coverage, quality, mutations, fuzzing
├── scanner.py           # AST scanner, CFG branches/decisions, call graph, quality & security checks
├── symbolic.py          # Symbolic execution, constraint solver, domain partitioning & assertion inference
├── edge_cases.py        # Heuristic, symbolic, security, recursion & plugin edge-case detector
├── factories.py         # Test data factories & automatic mock/fixture scaffolding
├── generator.py         # Intelligent test generator with parametrization, docs & safe rollback controls
├── coverage_engine.py   # sys.settrace line, branch, condition, path, MC/DC & exception coverage
├── runner.py            # Parallel subprocess test runner, impact selection & cross-platform matrix
├── _cov_runner.py       # Isolated subprocess runner with tracemalloc & decision probes
├── mutation.py          # AST mutation testing engine
├── fuzz_and_property.py # Seeded fuzzing & property-based testing engine
├── analyzer.py          # Test quality, minimization, flaky detection, perf, concurrency & failure clustering
├── git_integration.py   # Git diffing, churn, history, baseline gates & CI/CD template generators
├── reporter.py          # JSON, Markdown, HTML Dashboard, JUnit, Cobertura, LCOV & SARIF exporters
├── watcher.py           # Offline continuous file watcher
└── web_ui.py            # Offline local web studio (http.server)
```

---

## License

MIT License — see [LICENSE](LICENSE).
