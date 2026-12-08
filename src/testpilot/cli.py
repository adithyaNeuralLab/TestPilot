"""Command-line interface for TestPilot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

from . import __version__
from .edge_cases import detect_edge_cases, probe_function_edge_cases
from .generator import generate_tests
from .reporter import build_project_report, format_terminal_summary, save_reports
from .runner import run_tests
from .scanner import identify_untested_functions, scan_project
from .watcher import watch_project


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "path",
        nargs="?",
        default=".",
        help="Path to Python project directory or file (default: current directory)",
    )
    parser.add_argument(
        "--include-private",
        action="store_true",
        help="Include private functions/methods starting with '_'",
    )


def _cmd_scan(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, test_files = scan_project(root, include_private=args.include_private)
    detect_edge_cases(modules)
    report = build_project_report(root, modules, test_files)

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
                    "description": ec.description,
                    "sample_args": ec.sample_args,
                    "expected_exception": ec.expected_exception,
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
                print(f"  - [{ec.category}] {ec.description}{exc}")
                if ec.sample_args:
                    args_txt = ", ".join(f"{k}={v}" for k, v in ec.sample_args.items())
                    print(f"      args: ({args_txt}) | {ec.rationale}")
    print(f"\nTotal edge cases detected: {total}")
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, _ = scan_project(root, include_private=args.include_private)
    detect_edge_cases(modules)
    out_dir = Path(args.output).resolve() if args.output else (root / "tests")

    generated = generate_tests(
        modules,
        root,
        output_dir=out_dir,
        framework=args.framework,
        only_untested=not args.all,
        max_edge_cases=args.max_edges,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )

    if not generated:
        print("No new tests needed (all target functions already have tests).")
        return 0

    for item in generated:
        action = "DRY-RUN" if args.dry_run else ("CREATED" if item.created else "UPDATED")
        print(
            f"[{action}] {item.test_file} "
            f"(functions={len(item.functions_targeted)}, edge_cases={item.edge_cases_included})"
        )
        if args.dry_run:
            print("-" * 60)
            print(item.content)
            print("-" * 60)
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    modules, test_files = scan_project(root, include_private=args.include_private)
    detect_edge_cases(modules)
    test_run, file_covs, overall = run_tests(
        root,
        modules=modules,
        framework=args.framework,
    )
    report = build_project_report(
        root,
        modules,
        test_files,
        file_coverages=file_covs,
        overall_coverage=overall,
        test_run=test_run,
    )

    report_dir = Path(args.report_dir).resolve() if args.report_dir else (root / ".testpilot")
    written = save_reports(report, report_dir, formats=args.formats)

    print(format_terminal_summary(report))
    if test_run.stdout and args.verbose:
        print("\nTest Runner Output:\n" + test_run.stdout)
    if test_run.stderr:
        print("\nErrors:\n" + test_run.stderr, file=sys.stderr)

    print("Saved reports:")
    for fmt, p in written.items():
        print(f"  - {fmt}: {p}")

    if not test_run.success:
        return 1
    if args.fail_under is not None and overall < args.fail_under:
        print(
            f"Coverage {overall:.2f}% is below threshold {args.fail_under:.2f}%.",
            file=sys.stderr,
        )
        return 2
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    root = Path(args.path).resolve()
    report_dir = Path(args.report_dir).resolve() if args.report_dir else (root / ".testpilot")
    test_dir = Path(args.output).resolve() if args.output else (root / "tests")

    print(f"TestPilot Watch Mode (offline) monitoring: {root}")
    print(f"Reports updating in: {report_dir}")
    print("Press Ctrl+C to stop.\n")

    def on_update(report, changed_files):  # type: ignore[no-untyped-def]
        if changed_files:
            names = ", ".join(Path(p).name for p in changed_files[:5])
            print(f"\n[Change detected] {names}")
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
        status = "Created" if g.created else "Updated"
        print(f"  {status}: {g.test_file} ({len(g.functions_targeted)} functions, {g.edge_cases_included} edge cases)")

    # Re-scan and execute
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
    written = save_reports(report, report_dir, formats=args.formats)
    print(format_terminal_summary(report))
    for fmt, p in written.items():
        print(f"Report ({fmt}): {p}")
    return 0 if test_run.success else 1


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for TestPilot."""
    parser = argparse.ArgumentParser(
        prog="testpilot",
        description="TestPilot — Intelligent Automated Test Generator (100% Offline)",
    )
    parser.add_argument("--version", action="version", version=f"testpilot {__version__}")

    sub = parser.add_subparsers(dest="command", required=True)

    # scan
    p_scan = sub.add_parser("scan", help="Scan source code and identify untested functions")
    _add_common_flags(p_scan)
    p_scan.add_argument("--json", action="store_true", help="Output full scan report as JSON")
    p_scan.add_argument("--fail-on-untested", action="store_true", help="Exit 1 if untested functions exist")
    p_scan.set_defaults(func=_cmd_scan)

    # edges
    p_edges = sub.add_parser("edges", help="Detect edge cases for functions in source code")
    _add_common_flags(p_edges)
    p_edges.add_argument("--probe", action="store_true", help="Safely probe top-level functions offline")
    p_edges.add_argument("--json", action="store_true", help="Output edge cases as JSON")
    p_edges.set_defaults(func=_cmd_edges)

    # generate
    p_gen = sub.add_parser("generate", help="Generate unit-test templates and edge-case tests")
    _add_common_flags(p_gen)
    p_gen.add_argument("-o", "--output", default=None, help="Output directory for tests (default: <path>/tests)")
    p_gen.add_argument("--framework", choices=("unittest", "pytest"), default="unittest", help="Test framework template")
    p_gen.add_argument("--all", action="store_true", help="Generate tests for all functions, not only untested ones")
    p_gen.add_argument("--max-edges", type=int, default=6, help="Max edge-case tests per function (default: 6)")
    p_gen.add_argument("--overwrite", action="store_true", help="Overwrite existing generated test files")
    p_gen.add_argument("--dry-run", action="store_true", help="Preview generated tests without writing files")
    p_gen.set_defaults(func=_cmd_generate)

    # run
    p_run = sub.add_parser("run", help="Run tests with offline coverage tracking and generate reports")
    _add_common_flags(p_run)
    p_run.add_argument("--framework", choices=("unittest", "pytest"), default="unittest")
    p_run.add_argument("--report-dir", default=None, help="Directory for coverage reports (default: <path>/.testpilot)")
    p_run.add_argument("--formats", nargs="+", default=["json", "markdown", "html"], help="Report formats: json markdown html")
    p_run.add_argument("--fail-under", type=float, default=None, help="Fail if overall coverage %% is below threshold")
    p_run.add_argument("-v", "--verbose", action="store_true", help="Print full test runner output")
    p_run.set_defaults(func=_cmd_run)

    # watch
    p_watch = sub.add_parser("watch", help="Watch for code changes and continuously update coverage reports")
    _add_common_flags(p_watch)
    p_watch.add_argument("--framework", choices=("unittest", "pytest"), default="unittest")
    p_watch.add_argument("-o", "--output", default=None, help="Output directory for auto-generated tests")
    p_watch.add_argument("--report-dir", default=None, help="Directory for coverage reports")
    p_watch.add_argument("--auto-generate", action="store_true", help="Automatically generate tests for newly added untested functions")
    p_watch.add_argument("--interval", type=float, default=1.0, help="Polling interval in seconds (default: 1.0)")
    p_watch.add_argument("--formats", nargs="+", default=["json", "markdown", "html"], help="Report formats")
    p_watch.set_defaults(func=_cmd_watch)

    # pilot
    p_pilot = sub.add_parser("pilot", help="Full autopilot: scan, generate missing tests, run, and report")
    _add_common_flags(p_pilot)
    p_pilot.add_argument("-o", "--output", default=None, help="Output directory for generated tests")
    p_pilot.add_argument("--report-dir", default=None, help="Directory for coverage reports")
    p_pilot.add_argument("--framework", choices=("unittest", "pytest"), default="unittest")
    p_pilot.add_argument("--max-edges", type=int, default=6)
    p_pilot.add_argument("--formats", nargs="+", default=["json", "markdown", "html"])
    p_pilot.set_defaults(func=_cmd_pilot)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
