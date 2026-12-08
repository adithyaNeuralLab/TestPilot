"""Multi-format offline reporters: Terminal, JSON, Markdown, HTML Dashboard, JUnit, Cobertura, LCOV, SARIF."""

from __future__ import annotations

import html
import json
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .analyzer import analyze_failures, recommend_tests
from .models import (
    CoverageSnapshot,
    FileCoverage,
    ModuleInfo,
    MutationReport,
    ProjectReport,
    TestRunResult,
)
from .runner import get_platform_metadata
from .scanner import build_call_graphs, identify_untested_functions


def build_project_report(
    project_root: Path | str,
    modules: List[ModuleInfo],
    test_files: List[Path],
    *,
    file_coverages: Optional[List[FileCoverage]] = None,
    overall_coverage: Optional[float] = None,
    test_run: Optional[TestRunResult] = None,
    mutation_report: Optional[MutationReport] = None,
    coverage_threshold: float = 0.0,
    profile: str = "library",
    churn_by_file: Optional[Dict[str, int]] = None,
    history: Optional[List[CoverageSnapshot]] = None,
) -> ProjectReport:
    """Assemble a full :class:`ProjectReport` across all metrics and analyses."""
    all_fns = [fn for mod in modules for fn in mod.all_functions]
    untested = identify_untested_functions(modules, coverage_threshold=coverage_threshold)
    untested_ids = {(f.file_path, f.qualname, f.start_line) for f in untested}
    tested_count = sum(
        1 for f in all_fns if (f.file_path, f.qualname, f.start_line) not in untested_ids
    )
    total_edges = sum(len(f.edge_cases) for f in all_fns)

    fcs = file_coverages or []
    branch_cov: Optional[float] = None
    cond_cov: Optional[float] = None
    mcdc_cov: Optional[float] = None
    path_cov: Optional[float] = None
    exc_cov: Optional[float] = None

    if fcs:
        tb = sum(fc.total_branches for fc in fcs)
        cb = sum(fc.covered_branches for fc in fcs)
        branch_cov = round((cb / tb) * 100.0, 2) if tb else 100.0

        tc = sum(fc.total_conditions for fc in fcs)
        cc = sum(fc.covered_conditions for fc in fcs)
        mc = sum(fc.mcdc_covered for fc in fcs)
        cond_cov = round((cc / tc) * 100.0, 2) if tc else 100.0
        mcdc_cov = round((mc / tc) * 100.0, 2) if tc else 100.0

        path_cov = round(sum(fc.path_coverage_percent for fc in fcs) / len(fcs), 2)
        exc_cov = round(sum(fc.exception_coverage_percent for fc in fcs) / len(fcs), 2)

    quality_issues = [qi for m in modules for qi in m.quality_issues]
    security_findings = [sf for m in modules for sf in m.security_findings]
    failure_clusters = analyze_failures(test_run)
    recommendations = recommend_tests(modules, churn_by_file=churn_by_file)
    forward_graph, _ = build_call_graphs(modules)

    return ProjectReport(
        project_root=str(Path(project_root).resolve()),
        timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        profile=profile,
        platform_info=get_platform_metadata(),
        modules=modules,
        test_files=[str(tf) for tf in test_files],
        total_functions=len(all_fns),
        tested_functions=tested_count,
        untested_functions=untested,
        total_edge_cases=total_edges,
        overall_coverage_percent=overall_coverage,
        overall_branch_coverage=branch_cov,
        overall_condition_coverage=cond_cov,
        overall_mcdc_coverage=mcdc_cov,
        overall_path_coverage=path_cov,
        overall_exception_coverage=exc_cov,
        file_coverages=fcs,
        test_run=test_run,
        mutation_report=mutation_report,
        quality_issues=quality_issues,
        security_findings=security_findings,
        failure_clusters=failure_clusters,
        recommendations=recommendations,
        call_graph=forward_graph,
        history=history or [],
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
        "=" * 78,
        f"TestPilot Report  |  {report.project_root} (profile={report.profile})",
        f"Timestamp: {report.timestamp}  |  Modules: {len(report.modules)}  |  Test files: {len(report.test_files)}",
        "=" * 78,
        f"Functions: {report.tested_functions}/{report.total_functions} tested"
        f" ({len(report.untested_functions)} untested)  |  Edge cases: {report.total_edge_cases}"
        f"  |  Quality issues: {len(report.quality_issues)}  |  Security: {len(report.security_findings)}",
    ]

    if report.overall_coverage_percent is not None:
        lines.append(
            f"Coverage: Line={report.overall_coverage_percent:.2f}% | "
            f"Branch={report.overall_branch_coverage:.2f}% | "
            f"Condition={report.overall_condition_coverage:.2f}% | "
            f"MC/DC={report.overall_mcdc_coverage:.2f}% | "
            f"Path={report.overall_path_coverage:.2f}% | "
            f"Exception={report.overall_exception_coverage:.2f}%"
        )

    if report.mutation_report is not None:
        mr = report.mutation_report
        lines.append(
            f"Mutation Score: {mr.mutation_score:.2f}% "
            f"(killed={mr.killed}, survived={mr.survived}, total={mr.total_mutants})"
        )

    if report.test_run is not None:
        tr = report.test_run
        status = "PASS" if tr.success else "FAIL"
        lines.append(
            f"Test Run ({tr.framework}, workers={tr.workers}): {status} | "
            f"total={tr.total}, passed={tr.passed}, failed={tr.failed}, "
            f"errors={tr.errors}, skipped={tr.skipped} ({tr.duration_s:.2f}s, peak={tr.peak_memory_kb:.1f}KB)"
        )

    if report.file_coverages:
        lines.append("")
        lines.append("Coverage by Module:")
        lines.append(f"  {'Module':<30} {'Line':>7} {'Branch':>7} {'Cond':>7} {'MC/DC':>7}  Missed Lines")
        lines.append("  " + "-" * 74)
        for fc in report.file_coverages:
            missed_str = _format_line_ranges(fc.missed_lines)
            lines.append(
                f"  {fc.module_name:<30} {fc.coverage_percent:>6.1f}% {fc.branch_coverage_percent:>6.1f}% "
                f"{fc.condition_coverage_percent:>6.1f}% {fc.mcdc_coverage_percent:>6.1f}%  {missed_str}"
            )

    if report.untested_functions:
        lines.append("")
        lines.append("Top Untested / Low-Coverage Functions:")
        for fn in report.untested_functions[:12]:
            cov_txt = f"{fn.coverage_percent:.1f}%" if fn.coverage_percent is not None else "untested"
            lines.append(
                f"  - {fn.module_name}.{fn.qualname} (L{fn.start_line}, complexity={fn.complexity}, "
                f"edges={len(fn.edge_cases)}, status={cov_txt})"
            )

    lines.append("=" * 78)
    return "\n".join(lines)


def write_json_report(report: ProjectReport, output_path: Path | str) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
    return dest


def write_markdown_report(report: ProjectReport, output_path: Path | str) -> Path:
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    cov_str = f"{report.overall_coverage_percent:.2f}%" if report.overall_coverage_percent is not None else "N/A"
    br_str = f"{report.overall_branch_coverage:.2f}%" if report.overall_branch_coverage is not None else "N/A"
    mcdc_str = f"{report.overall_mcdc_coverage:.2f}%" if report.overall_mcdc_coverage is not None else "N/A"
    md: List[str] = [
        "# TestPilot Coverage & Test Report",
        "",
        f"- **Project**: `{report.project_root}` (Profile: `{report.profile}`)",
        f"- **Generated**: `{report.timestamp}`",
        f"- **Modules**: {len(report.modules)} | **Test Files**: {len(report.test_files)}",
        f"- **Functions Tested**: {report.tested_functions}/{report.total_functions}",
        f"- **Line Coverage**: **{cov_str}** | **Branch**: **{br_str}** | **MC/DC**: **{mcdc_str}**",
        "",
    ]

    if report.test_run is not None:
        tr = report.test_run
        md.extend(
            [
                "## Test Execution Summary",
                "",
                f"- **Framework**: `{tr.framework}` | **Workers**: {tr.workers} | **Status**: {'PASSED' if tr.success else 'FAILED'}",
                f"- **Total**: {tr.total} | **Passed**: {tr.passed} | **Failed**: {tr.failed} | **Errors**: {tr.errors} | **Skipped**: {tr.skipped}",
                f"- **Duration**: {tr.duration_s:.2f}s | **Peak Memory**: {tr.peak_memory_kb:.1f} KB",
                "",
            ]
        )

    if report.file_coverages:
        md.extend(
            [
                "## Module Coverage",
                "",
                "| Module | Line % | Branch % | Cond % | MC/DC % | Path % | Missed Lines |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for fc in report.file_coverages:
            md.append(
                f"| `{fc.module_name}` | {fc.coverage_percent:.1f}% | {fc.branch_coverage_percent:.1f}% | "
                f"{fc.condition_coverage_percent:.1f}% | {fc.mcdc_coverage_percent:.1f}% | "
                f"{fc.path_coverage_percent:.1f}% | `{_format_line_ranges(fc.missed_lines)}` |"
            )
        md.append("")

    if report.recommendations:
        md.extend(
            [
                "## Priority Test Recommendations",
                "",
                "| Function | Priority Score | Complexity | Coverage | Reasons |",
                "|---|---:|---:|---:|---|",
            ]
        )
        for rec in report.recommendations[:15]:
            md.append(
                f"| `{rec.module_name}.{rec.qualname}` | {rec.priority_score:.1f} | "
                f"{rec.complexity} | {rec.coverage_percent:.1f}% | {', '.join(rec.reasons)} |"
            )
        md.append("")

    dest.write_text("\n".join(md), encoding="utf-8")
    return dest


def write_junit_xml(report: ProjectReport, output_path: Path | str) -> Path:
    """Export test execution results in JUnit XML format."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tr = report.test_run or TestRunResult(framework="unittest")
    suite = ET.Element(
        "testsuite",
        attrib={
            "name": "TestPilot",
            "tests": str(tr.total),
            "failures": str(tr.failed),
            "errors": str(tr.errors),
            "skipped": str(tr.skipped),
            "time": f"{tr.duration_s:.4f}",
        },
    )
    for c in tr.cases:
        tc = ET.SubElement(
            suite,
            "testcase",
            attrib={
                "name": c.name,
                "classname": c.name.rsplit(".", 1)[0] if "." in c.name else "TestPilot",
                "time": f"{c.duration_ms / 1000.0:.4f}",
            },
        )
        if c.status == "failed":
            fail = ET.SubElement(tc, "failure", attrib={"message": "Assertion failed"})
            fail.text = c.message or ""
        elif c.status == "error":
            err = ET.SubElement(tc, "error", attrib={"message": "Execution error"})
            err.text = c.message or ""
        elif c.status == "skipped":
            ET.SubElement(tc, "skipped", attrib={"message": c.message or "Skipped"})
    tree = ET.ElementTree(suite)
    tree.write(dest, encoding="utf-8", xml_declaration=True)
    return dest


def write_cobertura_xml(report: ProjectReport, output_path: Path | str) -> Path:
    """Export line and branch coverage in Cobertura XML format."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    line_rate = (report.overall_coverage_percent or 0.0) / 100.0
    branch_rate = (report.overall_branch_coverage if report.overall_branch_coverage is not None else 100.0) / 100.0

    cov_el = ET.Element(
        "coverage",
        attrib={
            "line-rate": f"{line_rate:.4f}",
            "branch-rate": f"{branch_rate:.4f}",
            "version": "0.2.0",
        },
    )
    packages_el = ET.SubElement(cov_el, "packages")
    pkg_el = ET.SubElement(packages_el, "package", attrib={"name": "project", "line-rate": f"{line_rate:.4f}"})
    classes_el = ET.SubElement(pkg_el, "classes")
    for fc in report.file_coverages:
        cls_el = ET.SubElement(
            classes_el,
            "class",
            attrib={
                "name": fc.module_name,
                "filename": fc.file_path,
                "line-rate": f"{fc.coverage_percent / 100.0:.4f}",
                "branch-rate": f"{fc.branch_coverage_percent / 100.0:.4f}",
            },
        )
        lines_el = ET.SubElement(cls_el, "lines")
        covered_set = set(fc.covered_lines)
        for ln in sorted(set(fc.covered_lines) | set(fc.missed_lines)):
            ET.SubElement(lines_el, "line", attrib={"number": str(ln), "hits": "1" if ln in covered_set else "0"})

    ET.ElementTree(cov_el).write(dest, encoding="utf-8", xml_declaration=True)
    return dest


def write_lcov_report(report: ProjectReport, output_path: Path | str) -> Path:
    """Export coverage in LCOV tracefile format."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    out: List[str] = []
    for fc in report.file_coverages:
        out.append("TN:TestPilot")
        out.append(f"SF:{fc.file_path}")
        covered_set = set(fc.covered_lines)
        all_lns = sorted(covered_set | set(fc.missed_lines))
        for ln in all_lns:
            out.append(f"DA:{ln},{1 if ln in covered_set else 0}")
        out.append(f"LF:{len(all_lns)}")
        out.append(f"LH:{len(covered_set)}")
        out.append(f"BRF:{fc.total_branches}")
        out.append(f"BRH:{fc.covered_branches}")
        out.append("end_of_record")
    dest.write_text("\n".join(out) + "\n", encoding="utf-8")
    return dest


def write_sarif_report(report: ProjectReport, output_path: Path | str) -> Path:
    """Export quality issues, security findings, and coverage gaps in SARIF v2.1.0."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    results: List[Dict[str, object]] = []
    for qi in report.quality_issues:
        results.append(
            {
                "ruleId": qi.code,
                "level": "error" if qi.severity == "error" else ("warning" if qi.severity == "warning" else "note"),
                "message": {"text": qi.message},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": qi.file_path},
                            "region": {"startLine": max(1, qi.line_number)},
                        }
                    }
                ],
            }
        )
    for sf in report.security_findings:
        results.append(
            {
                "ruleId": f"SEC-{sf.category.upper()}",
                "level": "error" if sf.severity == "high" else "warning",
                "message": {"text": sf.description},
                "locations": [
                    {
                        "physicalLocation": {
                            "artifactLocation": {"uri": sf.file_path},
                            "region": {"startLine": max(1, sf.line_number)},
                        }
                    }
                ],
            }
        )
    sarif = {
        "$schema": "https://json.schemastore.org/sarif-2.1.0.json",
        "version": "2.1.0",
        "runs": [
            {
                "tool": {"driver": {"name": "TestPilot", "version": "0.2.0"}},
                "results": results,
            }
        ],
    }
    dest.write_text(json.dumps(sarif, indent=2), encoding="utf-8")
    return dest


def _render_history_svg(history: List[CoverageSnapshot]) -> str:
    if not history:
        return "<div class='sub'>Run tests multiple times to populate historical coverage trends.</div>"
    w, h = 480, 140
    pad = 24
    pts_line: List[str] = []
    n = len(history)
    for idx, snap in enumerate(history):
        x = pad + (idx / max(1, n - 1)) * (w - 2 * pad)
        y = h - pad - (snap.overall_line_coverage / 100.0) * (h - 2 * pad)
        pts_line.append(f"{x:.1f},{y:.1f}")
    poly = " ".join(pts_line)
    return (
        f"<svg viewBox='0 0 {w} {h}' width='100%' height='140'>"
        f"<line x1='{pad}' y1='{h - pad}' x2='{w - pad}' y2='{h - pad}' stroke='#475569'/>"
        f"<polyline fill='none' stroke='#38bdf8' stroke-width='2.5' points='{poly}'/>"
        f"</svg>"
    )


def _render_dep_graph_svg(call_graph: Dict[str, List[str]]) -> str:
    nodes = list(call_graph.keys())[:12]
    if not nodes:
        return "<div class='sub'>No cross-function dependencies detected.</div>"
    w, h = 520, 180
    pos = {}
    for idx, name in enumerate(nodes):
        x = 50 + (idx % 4) * 125
        y = 35 + (idx // 4) * 55
        pos[name] = (x, y)
    edges_svg = []
    for src in nodes:
        x1, y1 = pos[src]
        for dst in call_graph.get(src, []):
            if dst in pos:
                x2, y2 = pos[dst]
                edges_svg.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='#64748b' stroke-width='1.5'/>")
    nodes_svg = []
    for name, (x, y) in pos.items():
        short = html.escape(name.split(".")[-1][:14])
        nodes_svg.append(
            f"<rect x='{x - 46}' y='{y - 14}' width='92' height='28' rx='6' fill='#1e293b' stroke='#38bdf8'/>"
            f"<text x='{x}' y='{y + 4}' text-anchor='middle' fill='#e2e8f0' font-size='11'>{short}</text>"
        )
    return f"<svg viewBox='0 0 {w} {h}' width='100%' height='180'>{''.join(edges_svg)}{''.join(nodes_svg)}</svg>"


def write_html_report(report: ProjectReport, output_path: Path | str) -> Path:
    """Write an interactive standalone offline HTML coverage & quality dashboard."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    cov_pct = report.overall_coverage_percent if report.overall_coverage_percent is not None else 0.0
    cov_label = f"{cov_pct:.1f}%" if report.overall_coverage_percent is not None else "N/A"
    br_label = f"{report.overall_branch_coverage:.1f}%" if report.overall_branch_coverage is not None else "N/A"
    mcdc_label = f"{report.overall_mcdc_coverage:.1f}%" if report.overall_mcdc_coverage is not None else "N/A"
    path_label = f"{report.overall_path_coverage:.1f}%" if report.overall_path_coverage is not None else "N/A"

    def badge_color(pct: float) -> str:
        if pct >= 80.0:
            return "#16a34a"
        if pct >= 50.0:
            return "#d97706"
        return "#dc2626"

    heatmap_tiles = []
    file_rows = []
    for fc in report.file_coverages:
        color = badge_color(fc.coverage_percent)
        heatmap_tiles.append(
            f"<div class='tile' style='border-left:4px solid {color}'>"
            f"<div><code>{html.escape(fc.module_name)}</code></div>"
            f"<div style='font-size:18px;font-weight:700;color:{color}'>{fc.coverage_percent:.1f}%</div>"
            f"<div class='sub'>Branch {fc.branch_coverage_percent:.0f}% | MC/DC {fc.mcdc_coverage_percent:.0f}%</div>"
            f"</div>"
        )
        file_rows.append(
            f"<tr class='filter-row'>"
            f"<td><code>{html.escape(fc.module_name)}</code></td>"
            f"<td>{fc.coverage_percent:.1f}%</td>"
            f"<td>{fc.branch_coverage_percent:.1f}%</td>"
            f"<td>{fc.condition_coverage_percent:.1f}%</td>"
            f"<td>{fc.mcdc_coverage_percent:.1f}%</td>"
            f"<td>{fc.path_coverage_percent:.1f}%</td>"
            f"<td><code>{html.escape(_format_line_ranges(fc.missed_lines))}</code></td>"
            f"</tr>"
        )

    timeline_bars = []
    if report.test_run and report.test_run.cases:
        max_ms = max((c.duration_ms for c in report.test_run.cases), default=1.0) or 1.0
        for c in report.test_run.cases[:20]:
            w_pct = max(3.0, min(100.0, (c.duration_ms / max_ms) * 100.0))
            col = "#16a34a" if c.status == "passed" else ("#d97706" if c.status == "skipped" else "#dc2626")
            timeline_bars.append(
                f"<div class='tl-row'><span class='tl-name'>{html.escape(c.name.split('.')[-1])}</span>"
                f"<div class='tl-track'><div class='tl-bar' style='width:{w_pct:.1f}%;background:{col}'></div></div>"
                f"<span class='tl-ms'>{c.duration_ms:.1f}ms</span></div>"
            )

    mut_html = ""
    if report.mutation_report is not None:
        mr = report.mutation_report
        mut_html = (
            f"<div class='card'><div class='label'>Mutation Score</div>"
            f"<div class='value' style='color:{badge_color(mr.mutation_score)}'>{mr.mutation_score:.1f}%</div>"
            f"<div class='sub'>{mr.killed}/{mr.total_mutants} killed</div></div>"
        )

    untested_rows = []
    for fn in report.untested_functions[:30]:
        cov_txt = f"{fn.coverage_percent:.1f}%" if fn.coverage_percent is not None else "0.0%"
        untested_rows.append(
            f"<tr class='filter-row'><td><code>{html.escape(fn.module_name)}.{html.escape(fn.qualname)}</code></td>"
            f"<td>L{fn.start_line}</td><td>{fn.complexity}</td><td>{len(fn.edge_cases)}</td><td>{cov_txt}</td></tr>"
        )

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TestPilot Offline Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 24px; background: #0f172a; color: #e2e8f0; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px; font-size: 26px; }}
  .meta {{ color: #94a3b8; font-size: 13px; margin-bottom: 18px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(185px, 1fr)); gap: 12px; margin-bottom: 20px; }}
  .two-col {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-bottom: 20px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 14px; }}
  .heatmap {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 10px; margin-bottom: 20px; }}
  .tile {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px; }}
  .label {{ color: #94a3b8; font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .value {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
  .sub {{ color: #94a3b8; font-size: 12px; margin-top: 4px; }}
  h2 {{ font-size: 17px; margin: 20px 0 8px; }}
  input.search {{ width: 100%; max-width: 340px; padding: 8px 12px; border-radius: 6px; border: 1px solid #334155; background: #1e293b; color: #f8fafc; margin-bottom: 12px; }}
  table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; border: 1px solid #334155; margin-bottom: 18px; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid #334155; font-size: 12px; }}
  th {{ background: #0f172a; color: #94a3b8; }}
  code {{ background: #0f172a; padding: 2px 5px; border-radius: 4px; color: #38bdf8; font-size: 11px; }}
  .tl-row {{ display: flex; align-items: center; gap: 8px; margin: 4px 0; font-size: 11px; }}
  .tl-name {{ width: 160px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
  .tl-track {{ flex: 1; background: #334155; height: 8px; border-radius: 4px; overflow: hidden; }}
  .tl-bar {{ height: 100%; }}
  .tl-ms {{ width: 52px; text-align: right; color: #94a3b8; }}
</style>
</head>
<body>
<div class="container">
  <h1>TestPilot Interactive Offline Dashboard</h1>
  <div class="meta">Project: <code>{html.escape(report.project_root)}</code> &middot; Profile: <code>{html.escape(report.profile)}</code> &middot; Generated: {html.escape(report.timestamp)}</div>
  <div class="grid">
    <div class="card"><div class='label'>Line Coverage</div><div class='value' style='color:{badge_color(cov_pct)}'>{cov_label}</div><div class='sub'>{len(report.modules)} modules</div></div>
    <div class="card"><div class='label'>Branch Coverage</div><div class='value'>{br_label}</div><div class='sub'>Condition {report.overall_condition_coverage or 0:.1f}%</div></div>
    <div class="card"><div class='label'>MC/DC Coverage</div><div class='value'>{mcdc_label}</div><div class='sub'>Path {path_label}</div></div>
    <div class="card"><div class='label'>Functions Tested</div><div class='value'>{report.tested_functions}/{report.total_functions}</div><div class='sub'>{report.total_edge_cases} edge cases</div></div>
    <div class="card"><div class='label'>Quality &amp; Security</div><div class='value'>{len(report.quality_issues)} / {len(report.security_findings)}</div><div class='sub'>quality / security</div></div>
    {mut_html}
  </div>

  <h2>Module Coverage Heatmap</h2>
  <div class="heatmap">{''.join(heatmap_tiles) or '<div class="sub">No module data yet.</div>'}</div>

  <div class="two-col">
    <div class="card"><h2>Historical Coverage Trend</h2>{_render_history_svg(report.history)}</div>
    <div class="card"><h2>Function Dependency Graph</h2>{_render_dep_graph_svg(report.call_graph)}</div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <h2>Test Execution Timeline</h2>
    {''.join(timeline_bars) or '<div class="sub">No test run timing records.</div>'}
  </div>

  <input class="search" type="text" placeholder="Filter modules or functions..." oninput="filterRows(this.value)">

  <h2>Multi-Metric Module Coverage</h2>
  <table>
    <thead><tr><th>Module</th><th>Line</th><th>Branch</th><th>Condition</th><th>MC/DC</th><th>Path</th><th>Missed Lines</th></tr></thead>
    <tbody>{''.join(file_rows) or '<tr><td colspan="7">No coverage data.</td></tr>'}</tbody>
  </table>

  <h2>Untested / Low-Coverage Functions</h2>
  <table>
    <thead><tr><th>Function</th><th>Line</th><th>Complexity</th><th>Edge Cases</th><th>Coverage</th></tr></thead>
    <tbody>{''.join(untested_rows) or '<tr><td colspan="5">All functions covered!</td></tr>'}</tbody>
  </table>
</div>
<script>
function filterRows(q) {{
  q = (q || '').toLowerCase();
  document.querySelectorAll('.filter-row').forEach(function(row) {{
    row.style.display = row.textContent.toLowerCase().indexOf(q) >= 0 ? '' : 'none';
  }});
}}
</script>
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
    if "junit" in fmt_set:
        written["junit"] = write_junit_xml(report, out / "junit.xml")
    if "cobertura" in fmt_set:
        written["cobertura"] = write_cobertura_xml(report, out / "cobertura.xml")
    if "lcov" in fmt_set:
        written["lcov"] = write_lcov_report(report, out / "lcov.info")
    if "sarif" in fmt_set:
        written["sarif"] = write_sarif_report(report, out / "testpilot.sarif.json")
    return written
