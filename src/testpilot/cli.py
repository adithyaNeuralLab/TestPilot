"""Command-line interface for TestPilot v0.2."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .analyzer import (
    analyze_test_quality,
    benchmark_functions,
    detect_flaky_tests,
    minimize_test_suite,
    recommend_tests,
    test_concurrency,
)
from .config import check_thresholds, discover_monorepo_packages, load_config
from .edge_cases import detect_edge_cases, probe_function_edge_cases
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
    get_file_churn,
    load_coverage_history,
    save_baseline,
)
from .mutation import run_mutation_testing
from .plugins import DEFAULT_REGISTRY
from .reporter import build_project_report, format_terminal_summary, save_reports
from .runner import run_cross_platform_matrix, run_tests, select_impacted_tests
from .scanner import identify_untested_functions, scan_project
from .watcher import watch_project
from .web_ui import serve_ui


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Path to Python project directory or file (default: current directory)",
    )
    parser.add_argument("--include-private", action="store_true", help="Include '_' private symbols")
    parser.add_argument("--profile", default=None, help="Project profile (library, django, flask, fastapi, cli, data-science, ml)")


def _cmd_scan(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    cfg = load_config(root, profile_override=args.profile)
    DEFAULT_REGISTRY.load_local_plugins(root)
    modules, test_files = scan_project(root, include_private=args.include_private or cfg.include_private, ignore_dirs=cfg.ignore_dirs)
    detect_edge_cases(modules)
    report = build_project_report(root, modules, test_files, profile=cfg.profile)

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
        return 0
    print(format_terminal_summary(report))
    if args.fail_on_untested and report.untested_functions:
        return 1
    return 0


def _cmd_edges(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    detect_edge_cases(modules)
    if args.probe:
        for mod in modules:
            for fn in mod.all_functions:
                probe_function_edge_cases(fn, root)

    if args.json:
        payload = {
            f"{m.module_name}.{fn.qualname}": [
                {
                    "category": ec.category,
                    "source": ec.source,
                    "description": ec.description,
                    "sample_args": ec.sample_args,
                    "expected_exception": ec.expected_exception,
                    "expected_return_expr": ec.expected_return_expr,
                    "rationale": ec.rationale,
                    "line_number": ec.line_number,
                }
                for ec in fn.edge_cases
            ]
            for m in modules
            for fn in m.all_functions
            if fn.edge_cases
        }
        print(json.dumps(payload, indent=2))
        return 0

    total = 0
    for mod in modules:
        for fn in mod.all_functions:
            if not fn.edge_cases:
                continue
            print(f"{mod.module_name}.{fn.qualname} (L{fn.start_line}):")
            for ec in fn.edge_cases:
                total += 1
                exc = f" -> expects {ec.expected_exception}" if ec.expected_exception else ""
                print(f"  - [{ec.source}:{ec.category}] {ec.description}{exc}")
    print(f"\nTotal edge cases detected: {total}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    cfg = load_config(root, profile_override=args.profile)
    DEFAULT_REGISTRY.load_local_plugins(root)
    modules, _ = scan_project(root, include_private=args.include_private, ignore_dirs=cfg.ignore_dirs)
    detect_edge_cases(modules)
    out_dir = Path(args.output).resolve() if args.output else (root / "tests")

    approval_cb = None
    if args.approve_prompt:
        def _prompt(path: Path, content: str) -> bool:
            ans = input(f"Write {path} ({len(content.splitlines())} lines)? [y/N]: ").strip().lower()
            return ans in {"y", "yes"}
        approval_cb = _prompt

    generated = generate_tests(
        modules,
        root,
        output_dir=out_dir,
        framework=args.framework or cfg.framework,
        only_untested=not args.all,
        max_edge_cases=args.max_edges,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        parametrize=not args.no_parametrize,
        include_factories=args.factories,
        approval_callback=approval_cb,
    )
    if args.deps:
        dep_res = generate_dependency_integration_tests(
            modules,
            output_dir=out_dir,
            framework=args.framework or cfg.framework,
            dry_run=args.dry_run,
        )
        if dep_res:
            generated.append(dep_res)

    if not generated:
        print("No new tests needed.")
        return 0

    for item in generated:
        action = "DRY-RUN" if args.dry_run else ("SKIPPED" if item.skipped_approval else ("CREATED" if item.created else "UPDATED"))
        print(f"[{action}] {item.test_file} (functions={len(item.functions_targeted)}, edge_cases={item.edge_cases_included})")
        if args.dry_run:
            print("-" * 60)
            print(item.content)
            print("-" * 60)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    cfg = load_config(root, profile_override=args.profile)
    DEFAULT_REGISTRY.load_local_plugins(root)
    modules, test_files = scan_project(root, include_private=args.include_private, ignore_dirs=cfg.ignore_dirs)
    detect_edge_cases(modules)
    fw = args.framework or cfg.framework
    workers = args.workers or cfg.workers

    test_run, file_covs, overall = run_tests(root, modules=modules, framework=fw, workers=workers)
    mut_rep = run_mutation_testing(root, modules) if args.mutate else None
    report = build_project_report(
        root,
        modules,
        test_files,
        file_coverages=file_covs,
        overall_coverage=overall,
        test_run=test_run,
        mutation_report=mut_rep,
        profile=cfg.profile,
        churn_by_file=get_file_churn(root),
    )
    report.history = append_coverage_history(root, report)
    report_dir = Path(args.report_dir).resolve() if args.report_dir else (root / ".testpilot")
    written = save_reports(report, report_dir, formats=args.formats)

    print(format_terminal_summary(report))
    if test_run.stdout and args.verbose:
        print("\nTest Runner Output:\n" + test_run.stdout)
    if test_run.stderr:
        print("\nErrors:\n" + test_run.stderr, file=sys.stderr)
    for fmt, p in written.items():
        print(f"Saved ({fmt}): {p}")

    if not test_run.success:
        return 1
    if args.fail_under is not None and overall < args.fail_under:
        print(f"Coverage {overall:.2f}% < threshold {args.fail_under:.2f}%", file=sys.stderr)
        return 2
    violations = check_thresholds(report, cfg.thresholds) + DEFAULT_REGISTRY.run_policy_plugins(report)
    if args.enforce_thresholds and violations:
        for v in violations:
            print(f"Threshold violation: {v}", file=sys.stderr)
        return 2
    if args.check_baseline:
        cmp_res = compare_with_baseline(root, report)
        if cmp_res.get("regressions") or cmp_res.get("new_untested_functions"):
            print(f"Baseline regression detected: {json.dumps(cmp_res, indent=2)}", file=sys.stderr)
            return 3
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    report_dir = Path(args.report_dir).resolve() if args.report_dir else (root / ".testpilot")
    test_dir = Path(args.output).resolve() if args.output else (root / "tests")
    print(f"TestPilot Watch Mode monitoring: {root}\nReports: {report_dir}\nPress Ctrl+C to stop.")

    def on_update(report, changed_files):  # type: ignore[no-untyped-def]
        if changed_files:
            print(f"\n[Change detected] {', '.join(Path(p).name for p in changed_files[:5])}")
        print(format_terminal_summary(report))

    watch_project(
        root,
        report_dir=report_dir,
        test_output_dir=test_dir,
        framework=args.framework,
        auto_generate=args.auto_generate,
        interval_s=args.interval,
        formats=args.formats,
        include_private=args.include_private,
        workers=args.workers,
        on_update=on_update,
    )
    return 0


def _cmd_pilot(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    test_dir = Path(args.output).resolve() if args.output else (root / "tests")
    report_dir = Path(args.report_dir).resolve() if args.report_dir else (root / ".testpilot")

    modules, _ = scan_project(root, include_private=args.include_private)
    detect_edge_cases(modules)
    untested = identify_untested_functions(modules)
    print(f"Scanned {len(modules)} module(s); found {len(untested)} untested function(s).")

    generated = generate_tests(
        modules,
        root,
        output_dir=test_dir,
        framework=args.framework,
        only_untested=True,
        max_edge_cases=args.max_edges,
    )
    for g in generated:
        print(f"  {'Created' if g.created else 'Updated'}: {g.test_file}")

    modules, test_files = scan_project(root, include_private=args.include_private)
    detect_edge_cases(modules)
    test_run, file_covs, overall = run_tests(root, modules=modules, framework=args.framework)
    report = build_project_report(
        root,
        modules,
        test_files,
        file_coverages=file_covs,
        overall_coverage=overall,
        test_run=test_run,
    )
    report.history = append_coverage_history(root, report)
    save_reports(report, report_dir, formats=args.formats)
    print(format_terminal_summary(report))
    return 0 if test_run.success else 1


def _cmd_mutate(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    mr = run_mutation_testing(root, modules, max_mutants=args.max_mutants, timeout_s=args.timeout)
    print(f"Mutation Testing: {mr.killed}/{mr.total_mutants} killed (score={mr.mutation_score:.2f}%, survived={mr.survived})")
    for m in mr.mutants:
        if m.status == "survived":
            print(f"  [SURVIVED] {m.mutant_id} {m.function_name}:L{m.line_number} - {m.description}")
    return 0


def _cmd_fuzz(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    rep = fuzz_project(root, modules, trials_per_function=args.trials, seed=args.seed, aggressive=args.aggressive)
    print(f"Fuzzing complete (seed={rep.seed}): fuzzed {rep.functions_fuzzed} functions, {rep.total_trials} trials, {len(rep.failures)} unexpected failures.")
    for f in rep.failures:
        print(f"  [FAIL] {f.function_name} (seed={f.seed}) {f.exception_type}: {f.message} | args={f.kwargs_repr}")
    return 1 if rep.failures else 0


def _cmd_property(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    outcomes = run_property_tests(root, modules, trials=args.trials, seed=args.seed)
    fails = [o for o in outcomes if not o.passed]
    print(f"Property-based tests: {len(outcomes) - len(fails)}/{len(outcomes)} passed.")
    for o in fails:
        print(f"  [COUNTEREXAMPLE] {o.function_name} ({o.property_name}): {o.counterexample}")
    return 1 if fails else 0


def _cmd_quality(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, test_files = scan_project(root, include_private=args.include_private)
    code_issues = [q for m in modules for q in m.quality_issues]
    test_issues = analyze_test_quality(test_files)
    sec_issues = [s for m in modules for s in m.security_findings]
    print(f"Code quality issues: {len(code_issues)} | Test quality issues: {len(test_issues)} | Security findings: {len(sec_issues)}")
    for q in (code_issues + test_issues)[:20]:
        print(f"  [{q.code}:{q.severity}] {Path(q.file_path).name}:{q.line_number} - {q.message}")
    for s in sec_issues[:10]:
        print(f"  [SEC:{s.category}] {Path(s.file_path).name}:{s.line_number} - {s.description}")
    return 0


def _cmd_flaky(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    _, test_files = scan_project(root)
    findings = detect_flaky_tests(root, test_files, runs=args.runs)
    print(f"Flaky test scan ({args.runs} runs): {len(findings)} flaky test(s) detected.")
    for f in findings:
        print(f"  [FLAKY] {f.test_name}: passed {f.passes}/{f.runs}, failed seeds={f.seeds_failed}")
    return 1 if findings else 0


def _cmd_perf(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    res = benchmark_functions(root, modules, iterations=args.iterations)
    for r in res:
        flags = (" [SLOW]" if r.slow_warning else "") + (" [HIGH MEM]" if r.memory_warning else "")
        print(f"  {r.function_name:<36} avg={r.avg_ms:.3f}ms  max={r.max_ms:.3f}ms  peak={r.peak_memory_kb:.1f}KB{flags}")
    return 0


def _cmd_concurrency(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    issues = test_concurrency(root, modules, threads=args.threads)
    print(f"Concurrency check ({args.threads} threads): {len(issues)} issue(s) found.")
    for iss in issues:
        print(f"  [{iss.issue_type}] {iss.function_name}: {iss.details}")
    return 1 if issues else 0


def _cmd_recommend(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    recs = recommend_tests(modules, churn_by_file=get_file_churn(root))
    for r in recs[:15]:
        print(f"  [{r.priority_score:5.1f}] {r.module_name}.{r.qualname} (L{r.line_number}) - {', '.join(r.reasons)}")
    return 0


def _cmd_impact(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, test_files = scan_project(root, include_private=args.include_private)
    reg = detect_code_regressions(root, modules, base_ref=args.base_ref)
    targets = reg["modified_functions"] + reg["added_functions"]
    impacted = select_impacted_tests(targets, modules, test_files) if targets else test_files
    print(f"Modified/added functions: {len(targets)} | Impacted test files: {len(impacted)}/{len(test_files)}")
    if args.run and impacted:
        tr, _, ov = run_tests(root, modules=modules, test_files=impacted)
        print(f"Impacted test run: {'PASS' if tr.success else 'FAIL'} ({tr.passed}/{tr.total}, coverage={ov:.2f}%)")
        return 0 if tr.success else 1
    return 0


def _cmd_minimize(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, test_files = scan_project(root, include_private=args.include_private)
    res = minimize_test_suite(root, modules, test_files)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_baseline(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, test_files = scan_project(root, include_private=args.include_private)
    tr, fcs, ov = run_tests(root, modules=modules)
    rep = build_project_report(root, modules, test_files, file_coverages=fcs, overall_coverage=ov, test_run=tr)
    if args.save:
        p = save_baseline(root, rep)
        print(f"Saved coverage baseline: {p}")
        return 0
    cmp_res = compare_with_baseline(root, rep)
    print(json.dumps(cmp_res, indent=2))
    return 1 if (cmp_res.get("regressions") or cmp_res.get("new_untested_functions")) else 0


def _cmd_history(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    hist = load_coverage_history(root)
    if not hist:
        print("No coverage history recorded yet.")
        return 0
    for h in hist[-15:]:
        print(f"  {h.timestamp} [{h.commit_sha or 'working'}] line={h.overall_line_coverage:.2f}% branch={h.overall_branch_coverage:.2f}% funcs={h.tested_functions}/{h.total_functions}")
    return 0


def _cmd_ci_init(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    created = generate_ci_configs(root, overwrite=args.overwrite)
    for p in created:
        print(f"Created CI/hook config: {p}")
    return 0


def _cmd_rollback(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    restored = rollback_last_generation(root)
    print(f"Restored {len(restored)} test file(s) from backup.")
    return 0


def _cmd_monorepo(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    pkgs = discover_monorepo_packages(root)
    if not pkgs:
        print("No monorepo sub-packages discovered.")
        return 0
    overall_ok = True
    for pkg in pkgs:
        mods, tfs = scan_project(pkg)
        detect_edge_cases(mods)
        tr, fcs, ov = run_tests(pkg, modules=mods)
        overall_ok = overall_ok and tr.success
        print(f"[Package] {pkg.name}: modules={len(mods)}, tests={tr.passed}/{tr.total}, coverage={ov:.2f}%")
    return 0 if overall_ok else 1


def _cmd_matrix(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    res = run_cross_platform_matrix(root)
    print(json.dumps(res, indent=2))
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    serve_ui(Path(args.path).resolve(), host=args.host, port=args.port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for TestPilot."""
    parser = argparse.ArgumentParser(
        prog="testpilot",
        description="TestPilot v0.2 — Intelligent Offline Automated Test Generator",
    )
    parser.add_argument("--version", action="version", version=f"testpilot {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan source code and identify untested functions")
    _add_common_flags(p_scan)
    p_scan.add_argument("--json", action="store_true")
    p_scan.add_argument("--fail-on-untested", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_edges = sub.add_parser("edges", help="Detect heuristic, symbolic, and security edge cases")
    _add_common_flags(p_edges)
    p_edges.add_argument("--probe", action="store_true")
    p_edges.add_argument("--json", action="store_true")
    p_edges.set_defaults(func=_cmd_edges)

    p_gen = sub.add_parser("generate", help="Generate unit tests, mocks, factories, and docs")
    _add_common_flags(p_gen)
    p_gen.add_argument("-o", "--output", default=None)
    p_gen.add_argument("--framework", choices=("unittest", "pytest"), default=None)
    p_gen.add_argument("--all", action="store_true")
    p_gen.add_argument("--max-edges", type=int, default=6)
    p_gen.add_argument("--overwrite", action="store_true")
    p_gen.add_argument("--dry-run", action="store_true")
    p_gen.add_argument("--no-parametrize", action="store_true")
    p_gen.add_argument("--factories", action="store_true")
    p_gen.add_argument("--deps", action="store_true")
    p_gen.add_argument("--approve-prompt", action="store_true")
    p_gen.set_defaults(func=_cmd_generate)

    p_run = sub.add_parser("run", help="Run tests with line, branch, condition, path, and MC/DC coverage")
    _add_common_flags(p_run)
    p_run.add_argument("--framework", choices=("unittest", "pytest"), default=None)
    p_run.add_argument("--workers", type=int, default=None)
    p_run.add_argument("--report-dir", default=None)
    p_run.add_argument("--formats", nargs="+", default=["json", "markdown", "html"])
    p_run.add_argument("--fail-under", type=float, default=None)
    p_run.add_argument("--enforce-thresholds", action="store_true")
    p_run.add_argument("--check-baseline", action="store_true")
    p_run.add_argument("--mutate", action="store_true")
    p_run.add_argument("-v", "--verbose", action="store_true")
    p_run.set_defaults(func=_cmd_run)

    p_watch = sub.add_parser("watch", help="Watch code changes and continuously update coverage reports")
    _add_common_flags(p_watch)
    p_watch.add_argument("--framework", choices=("unittest", "pytest"), default="unittest")
    p_watch.add_argument("-o", "--output", default=None)
    p_watch.add_argument("--report-dir", default=None)
    p_watch.add_argument("--auto-generate", action="store_true")
    p_watch.add_argument("--interval", type=float, default=1.0)
    p_watch.add_argument("--workers", type=int, default=1)
    p_watch.add_argument("--formats", nargs="+", default=["json", "markdown", "html"])
    p_watch.set_defaults(func=_cmd_watch)

    p_pilot = sub.add_parser("pilot", help="Full autopilot: scan, generate, run, and report")
    _add_common_flags(p_pilot)
    p_pilot.add_argument("-o", "--output", default=None)
    p_pilot.add_argument("--report-dir", default=None)
    p_pilot.add_argument("--framework", choices=("unittest", "pytest"), default="unittest")
    p_pilot.add_argument("--max-edges", type=int, default=6)
    p_pilot.add_argument("--formats", nargs="+", default=["json", "markdown", "html"])
    p_pilot.set_defaults(func=_cmd_pilot)

    p_mut = sub.add_parser("mutate", help="Run offline AST mutation testing")
    _add_common_flags(p_mut)
    p_mut.add_argument("--max-mutants", type=int, default=30)
    p_mut.add_argument("--timeout", type=int, default=15)
    p_mut.set_defaults(func=_cmd_mutate)

    p_fuzz = sub.add_parser("fuzz", help="Run seeded offline fuzz testing")
    _add_common_flags(p_fuzz)
    p_fuzz.add_argument("--trials", type=int, default=25)
    p_fuzz.add_argument("--seed", type=int, default=42)
    p_fuzz.add_argument("--aggressive", action="store_true")
    p_fuzz.set_defaults(func=_cmd_fuzz)

    p_prop = sub.add_parser("property", help="Run inferred property-based tests")
    _add_common_flags(p_prop)
    p_prop.add_argument("--trials", type=int, default=20)
    p_prop.add_argument("--seed", type=int, default=123)
    p_prop.set_defaults(func=_cmd_property)

    p_qual = sub.add_parser("quality", help="Analyze code quality, test quality, and security risks")
    _add_common_flags(p_qual)
    p_qual.set_defaults(func=_cmd_quality)

    p_flaky = sub.add_parser("flaky", help="Detect flaky tests across repeated shuffled runs")
    _add_common_flags(p_flaky)
    p_flaky.add_argument("--runs", type=int, default=4)
    p_flaky.set_defaults(func=_cmd_flaky)

    p_perf = sub.add_parser("perf", help="Benchmark function execution time and memory usage")
    _add_common_flags(p_perf)
    p_perf.add_argument("--iterations", type=int, default=20)
    p_perf.set_defaults(func=_cmd_perf)

    p_conc = sub.add_parser("concurrency", help="Stress-test functions for thread safety and race conditions")
    _add_common_flags(p_conc)
    p_conc.add_argument("--threads", type=int, default=4)
    p_conc.set_defaults(func=_cmd_concurrency)

    p_rec = sub.add_parser("recommend", help="Rank functions to test next using complexity, churn, and centrality")
    _add_common_flags(p_rec)
    p_rec.set_defaults(func=_cmd_recommend)

    p_imp = sub.add_parser("impact", help="Test impact analysis via Git diff & reverse call graph")
    _add_common_flags(p_imp)
    p_imp.add_argument("--base-ref", default="HEAD")
    p_imp.add_argument("--run", action="store_true")
    p_imp.set_defaults(func=_cmd_impact)

    p_min = sub.add_parser("minimize", help="Identify redundant test files via coverage set-cover")
    _add_common_flags(p_min)
    p_min.set_defaults(func=_cmd_minimize)

    p_base = sub.add_parser("baseline", help="Save or compare against coverage baseline")
    _add_common_flags(p_base)
    p_base.add_argument("--save", action="store_true")
    p_base.set_defaults(func=_cmd_baseline)

    p_hist = sub.add_parser("history", help="Show historical coverage trend")
    _add_common_flags(p_hist)
    p_hist.set_defaults(func=_cmd_history)

    p_ci = sub.add_parser("ci-init", help="Generate pre-commit, GitHub Actions, and GitLab CI configs")
    _add_common_flags(p_ci)
    p_ci.add_argument("--overwrite", action="store_true")
    p_ci.set_defaults(func=_cmd_ci_init)

    p_rb = sub.add_parser("rollback", help="Restore test files from the latest TestPilot backup")
    _add_common_flags(p_rb)
    p_rb.set_defaults(func=_cmd_rollback)

    p_mono = sub.add_parser("monorepo", help="Discover and test all sub-packages in a monorepo")
    _add_common_flags(p_mono)
    p_mono.set_defaults(func=_cmd_monorepo)

    p_mat = sub.add_parser("matrix", help="Run cross-platform/multi-interpreter compatibility check")
    _add_common_flags(p_mat)
    p_mat.set_defaults(func=_cmd_matrix)

    p_ui = sub.add_parser("ui", help="Launch offline TestPilot Local Studio web interface")
    _add_common_flags(p_ui)
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)
    p_ui.set_defaults(func=_cmd_ui)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
