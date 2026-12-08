"""Offline report generators (Terminal, JSON, Markdown, and standalone HTML)."""

from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .models import FileCoverage, ModuleInfo, ProjectReport, TestRunResult
from .scanner import identify_untested_functions


def build_project_report(
    project_root: Path | str,
    modules: List[ModuleInfo],
    test_files: List[Path],
    *,
    file_coverages: Optional[List[FileCoverage]] = None,
    overall_coverage: Optional[float] = None,
    test_run: Optional[TestRunResult] = None,
    coverage_threshold: float = 0.0,
) -> ProjectReport:
    """Assemble a :class:`ProjectReport` from scan, edge-case, and coverage data."""
    all_fns = [fn for mod in modules for fn in mod.all_functions]
    untested = identify_untested_functions(modules, coverage_threshold=coverage_threshold)
    untested_ids = {(f.file_path, f.qualname, f.start_line) for f in untested}
    tested_count = sum(
        1 for f in all_fns if (f.file_path, f.qualname, f.start_line) not in untested_ids
    )
    total_edges = sum(len(f.edge_cases) for f in all_fns)

    return ProjectReport(
        project_root=str(Path(project_root).resolve()),
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        modules=modules,
        test_files=[str(tf) for tf in test_files],
        total_functions=len(all_fns),
        tested_functions=tested_count,
        untested_functions=untested,
        total_edge_cases=total_edges,
        overall_coverage_percent=overall_coverage,
        file_coverages=file_coverages or [],
        test_run=test_run,
    )


def _format_line_ranges(lines: List[int]) -> str:
    if not lines:
        return "-"
    sorted_lines = sorted(set(lines))
    ranges: List[str] = []
    start = prev = sorted_lines[0]
    for ln in sorted_lines[1:]:
        if ln == prev + 1:
            prev = ln
        else:
            ranges.append(str(start) if start == prev else f"{start}-{prev}")
            start = prev = ln
    ranges.append(str(start) if start == prev else f"{start}-{prev}")
    return ", ".join(ranges[:8]) + (" ..." if len(ranges) > 8 else "")


def format_terminal_summary(report: ProjectReport) -> str:
    """Render a crisp, offline-friendly terminal summary of *report*."""
    lines: List[str] = [
        "=" * 72,
        f"TestPilot Report  |  {report.project_root}",
        f"Timestamp: {report.timestamp}  |  Modules: {len(report.modules)}  |  Test files: {len(report.test_files)}",
        "=" * 72,
        f"Functions: {report.tested_functions}/{report.total_functions} tested"
        f" ({len(report.untested_functions)} untested)  |  Edge cases detected: {report.total_edge_cases}",
    ]

    if report.overall_coverage_percent is not None:
        lines.append(f"Overall Line Coverage: {report.overall_coverage_percent:.2f}%")

    if report.test_run is not None:
        tr = report.test_run
        status = "PASS" if tr.success else "FAIL"
        lines.append(
            f"Test Run ({tr.framework}): {status} | "
            f"total={tr.total}, passed={tr.passed}, failed={tr.failed}, "
            f"errors={tr.errors}, skipped={tr.skipped} ({tr.duration_s:.2f}s)"
        )

    if report.file_coverages:
        lines.append("")
        lines.append("Coverage by Module:")
        lines.append(f"  {'Module':<34} {'Stmts':>6} {'Miss':>6} {'Cover':>8}  Missed Lines")
        lines.append("  " + "-" * 68)
        for fc in report.file_coverages:
            missed_str = _format_line_ranges(fc.missed_lines)
            lines.append(
                f"  {fc.module_name:<34} {fc.total_lines:>6} {len(fc.missed_lines):>6} "
                f"{fc.coverage_percent:>7.1f}%  {missed_str}"
            )

    if report.untested_functions:
        lines.append("")
        lines.append("Top Untested / Low-Coverage Functions:")
        for fn in report.untested_functions[:15]:
            cov_txt = f"{fn.coverage_percent:.1f}%" if fn.coverage_percent is not None else "untested"
            lines.append(
                f"  - {fn.module_name}.{fn.qualname} (L{fn.start_line}, complexity={fn.complexity}, "
                f"edges={len(fn.edge_cases)}, status={cov_txt})"
            )
        if len(report.untested_functions) > 15:
            lines.append(f"  ... and {len(report.untested_functions) - 15} more")

    lines.append("=" * 72)
    return "\n".join(lines)


def write_json_report(report: ProjectReport, output_path: Path | str) -> Path:
    """Write *report* as formatted JSON to *output_path*."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return dest


def write_markdown_report(report: ProjectReport, output_path: Path | str) -> Path:
    """Write *report* as a Markdown coverage & quality summary."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    cov_str = (
        f"{report.overall_coverage_percent:.2f}%"
        if report.overall_coverage_percent is not None
        else "N/A"
    )
    md: List[str] = [
        "# TestPilot Coverage & Test Report",
        "",
        f"- **Project**: `{report.project_root}`",
        f"- **Generated**: `{report.timestamp}`",
        f"- **Modules Scanned**: {len(report.modules)}",
        f"- **Test Files**: {len(report.test_files)}",
        f"- **Functions Tested**: {report.tested_functions}/{report.total_functions}",
        f"- **Untested Functions**: {len(report.untested_functions)}",
        f"- **Detected Edge Cases**: {report.total_edge_cases}",
        f"- **Overall Coverage**: **{cov_str}**",
        "",
    ]

    if report.test_run is not None:
        tr = report.test_run
        md.extend(
            [
                "## Test Execution Summary",
                "",
                f"- **Framework**: `{tr.framework}`",
                f"- **Status**: {'PASSED' if tr.success else 'FAILED'}",
                f"- **Total**: {tr.total} | **Passed**: {tr.passed} | **Failed**: {tr.failed} | **Errors**: {tr.errors} | **Skipped**: {tr.skipped}",
                f"- **Duration**: {tr.duration_s:.2f}s",
                "",
            ]
        )

    if report.file_coverages:
        md.extend(
            [
                "## Module Coverage",
                "",
                "| Module | Statements | Covered | Missed | Coverage | Missed Lines |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for fc in report.file_coverages:
            md.append(
                f"| `{fc.module_name}` | {fc.total_lines} | {len(fc.covered_lines)} | "
                f"{len(fc.missed_lines)} | {fc.coverage_percent:.2f}% | `{_format_line_ranges(fc.missed_lines)}` |"
            )
        md.append("")

    if report.untested_functions:
        md.extend(
            [
                "## Untested / Low-Coverage Functions",
                "",
                "| Function | File | Line | Complexity | Edge Cases | Coverage |",
                "|---|---|---:|---:|---:|---:|",
            ]
        )
        for fn in report.untested_functions:
            cov_cell = f"{fn.coverage_percent:.1f}%" if fn.coverage_percent is not None else "0.0%"
            md.append(
                f"| `{fn.module_name}.{fn.qualname}` | `{Path(fn.file_path).name}` | "
                f"{fn.start_line} | {fn.complexity} | {len(fn.edge_cases)} | {cov_cell} |"
            )
        md.append("")

    dest.write_text("\n".join(md), encoding="utf-8")
    return dest


def write_html_report(report: ProjectReport, output_path: Path | str) -> Path:
    """Write a self-contained offline HTML coverage dashboard (no external assets)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    cov_pct = report.overall_coverage_percent if report.overall_coverage_percent is not None else 0.0
    cov_label = (
        f"{report.overall_coverage_percent:.2f}%"
        if report.overall_coverage_percent is not None
        else "N/A"
    )

    def badge_color(pct: float) -> str:
        if pct >= 80.0:
            return "#16a34a"
        if pct >= 50.0:
            return "#d97706"
        return "#dc2626"

    file_rows = []
    for fc in report.file_coverages:
        color = badge_color(fc.coverage_percent)
        file_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(fc.module_name)}</code></td>"
            f"<td>{fc.total_lines}</td>"
            f"<td>{len(fc.covered_lines)}</td>"
            f"<td>{len(fc.missed_lines)}</td>"
            f"<td><div class='bar-wrap'><div class='bar-fill' style='width:{min(100.0, fc.coverage_percent):.1f}%;background:{color}'></div></div> "
            f"<strong>{fc.coverage_percent:.1f}%</strong></td>"
            f"<td><code>{html.escape(_format_line_ranges(fc.missed_lines))}</code></td>"
            f"</tr>"
        )

    untested_rows = []
    for fn in report.untested_functions:
        cov_txt = f"{fn.coverage_percent:.1f}%" if fn.coverage_percent is not None else "0.0%"
        untested_rows.append(
            f"<tr>"
            f"<td><code>{html.escape(fn.module_name)}.{html.escape(fn.qualname)}</code></td>"
            f"<td>{html.escape(Path(fn.file_path).name)}:{fn.start_line}</td>"
            f"<td>{fn.complexity}</td>"
            f"<td>{len(fn.edge_cases)}</td>"
            f"<td>{cov_txt}</td>"
            f"</tr>"
        )

    tr_html = ""
    if report.test_run is not None:
        tr = report.test_run
        tr_color = "#16a34a" if tr.success else "#dc2626"
        tr_label = "PASSED" if tr.success else "FAILED"
        tr_html = (
            f"<div class='card'>"
            f"<div class='label'>Test Suite ({html.escape(tr.framework)})</div>"
            f"<div class='value' style='color:{tr_color}'>{tr_label}</div>"
            f"<div class='sub'>{tr.passed}/{tr.total} passed, {tr.failed} failed, {tr.errors} errors ({tr.duration_s:.2f}s)</div>"
            f"</div>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TestPilot Coverage Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #0f172a; color: #e2e8f0; }}
  .container {{ max-width: 1100px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; color: #f8fafc; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 22px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; }}
  .label {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .value {{ font-size: 28px; font-weight: 700; margin-top: 6px; }}
  .sub {{ color: #cbd5e1; font-size: 12px; margin-top: 4px; }}
  h2 {{ font-size: 18px; margin: 24px 0 10px; color: #f1f5f9; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 10px; overflow: hidden; border: 1px solid #334155; }}
  th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #334155; font-size: 13px; }}
  th {{ background: #0f172a; color: #94a3b8; font-weight: 600; }}
  code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; font-size: 12px; color: #38bdf8; }}
  .bar-wrap {{ display: inline-block; width: 90px; height: 8px; background: #334155; border-radius: 4px; vertical-align: middle; margin-right: 8px; overflow: hidden; }}
  .bar-fill {{ height: 100%; border-radius: 4px; }}
</style>
</head>
<body>
<div class="container">
  <h1>TestPilot Coverage &amp; Quality Dashboard</h1>
  <div class="meta">Project: <code>{html.escape(report.project_root)}</code> &middot; Generated: {html.escape(report.timestamp)} &middot; Offline Mode</div>
  <div class="grid">
    <div class="card">
      <div class="label">Overall Line Coverage</div>
      <div class="value" style="color:{badge_color(cov_pct)}">{cov_label}</div>
      <div class="sub">{len(report.modules)} modules scanned</div>
    </div>
    <div class="card">
      <div class="label">Functions Tested</div>
      <div class="value">{report.tested_functions} / {report.total_functions}</div>
      <div class="sub">{len(report.untested_functions)} untested</div>
    </div>
    <div class="card">
      <div class="label">Edge Cases Detected</div>
      <div class="value">{report.total_edge_cases}</div>
      <div class="sub">{len(report.test_files)} test files</div>
    </div>
    {tr_html}
  </div>

  <h2>Module Coverage</h2>
  <table>
    <thead><tr><th>Module</th><th>Stmts</th><th>Covered</th><th>Missed</th><th>Coverage</th><th>Missed Lines</th></tr></thead>
    <tbody>{''.join(file_rows) or '<tr><td colspan="6">No coverage data available yet.</td></tr>'}</tbody>
  </table>

  <h2>Untested / Low-Coverage Functions</h2>
  <table>
    <thead><tr><th>Function</th><th>Location</th><th>Complexity</th><th>Edge Cases</th><th>Coverage</th></tr></thead>
    <tbody>{''.join(untested_rows) or '<tr><td colspan="5">All scanned functions have coverage!</td></tr>'}</tbody>
  </table>
</div>
</body>
</html>
"""
    dest.write_text(page, encoding="utf-8")
    return dest


def save_reports(
    report: ProjectReport,
    output_dir: Path | str,
    *,
    formats: Iterable[str] = ("json", "markdown", "html"),
) -> Dict[str, Path]:
    """Write *report* in all requested formats inside *output_dir*."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    fmt_set = {f.lower() for f in formats}
    if "json" in fmt_set:
        written["json"] = write_json_report(report, out / "coverage_report.json")
    if "markdown" in fmt_set or "md" in fmt_set:
        written["markdown"] = write_markdown_report(report, out / "coverage_report.md")
    if "html" in fmt_set:
        written["html"] = write_html_report(report, out / "coverage_report.html")
    return written
