"""Lightweight offline local web UI for browsing, previewing, running, and reviewing tests."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple
from urllib.parse import urlparse

from .edge_cases import detect_edge_cases
from .generator import generate_tests
from .mutation import run_mutation_testing
from .reporter import build_project_report, save_reports
from .runner import run_tests
from .scanner import scan_project

_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>TestPilot Local Studio (Offline)</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; margin: 0; background: #0f172a; color: #e2e8f0; }
  header { background: #1e293b; border-bottom: 1px solid #334155; padding: 14px 24px; display: flex; justify-content: space-between; align-items: center; }
  h1 { margin: 0; font-size: 20px; }
  .actions button { background: #0284c7; color: #fff; border: none; border-radius: 6px; padding: 8px 14px; margin-left: 8px; cursor: pointer; font-weight: 600; }
  .actions button.secondary { background: #334155; }
  main { display: grid; grid-template-columns: 320px 1fr; min-height: calc(100vh - 58px); }
  aside { border-right: 1px solid #334155; padding: 16px; overflow-y: auto; background: #111827; }
  section { padding: 20px; overflow-y: auto; }
  .fn-item { padding: 8px 10px; border-radius: 6px; margin-bottom: 6px; cursor: pointer; background: #1e293b; border: 1px solid #334155; font-size: 13px; }
  .fn-item:hover { border-color: #38bdf8; }
  pre { background: #020617; padding: 14px; border-radius: 8px; border: 1px solid #334155; overflow-x: auto; font-size: 12px; color: #cbd5e1; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; background: #1e293b; border: 1px solid #475569; margin-right: 6px; }
</style>
</head>
<body>
<header>
  <h1>TestPilot Local Studio (100% Offline)</h1>
  <div class="actions">
    <button onclick="doScan()">Scan</button>
    <button class="secondary" onclick="doPreview()">Preview Tests</button>
    <button onclick="doGenerate()">Approve &amp; Write Tests</button>
    <button onclick="doRun()">Run &amp; Measure Coverage</button>
    <button class="secondary" onclick="doMutate()">Run Mutation Test</button>
  </div>
</header>
<main>
  <aside>
    <h3 style="margin-top:0">Functions</h3>
    <div id="fn-list">Click Scan to load project functions...</div>
  </aside>
  <section>
    <div id="summary" style="margin-bottom:14px;">Ready.</div>
    <h3>Details / Preview / Output</h3>
    <pre id="output">{}</pre>
  </section>
</main>
<script>
let scanData = null;
async function api(path, method='GET') {
  const res = await fetch(path, {method});
  return res.json();
}
function showFn(idx) {
  const fn = scanData.functions[idx];
  document.getElementById('output').textContent = JSON.stringify(fn, null, 2);
}
async function doScan() {
  scanData = await api('/api/scan');
  document.getElementById('summary').innerHTML =
    `<span class="pill">Modules: ${scanData.modules}</span>` +
    `<span class="pill">Functions: ${scanData.functions.length}</span>` +
    `<span class="pill">Untested: ${scanData.untested}</span>`;
  const list = document.getElementById('fn-list');
  list.innerHTML = scanData.functions.map((f, i) =>
    `<div class="fn-item" onclick="showFn(${i})"><strong>${f.module}.${f.qualname}</strong><br>` +
    `L${f.start_line} &middot; C=${f.complexity} &middot; edges=${f.edge_count} &middot; ${f.tested ? 'tested' : 'untested'}</div>`
  ).join('');
}
async function doPreview() {
  const res = await api('/api/preview', 'POST');
  document.getElementById('output').textContent = res.files.map(f => `// ${f.test_file}\n${f.content}`).join('\n\n') || 'No untested functions.';
}
async function doGenerate() {
  const res = await api('/api/generate', 'POST');
  document.getElementById('output').textContent = JSON.stringify(res, null, 2);
  await doScan();
}
async function doRun() {
  const res = await api('/api/run', 'POST');
  document.getElementById('summary').innerHTML =
    `<span class="pill">Line: ${res.line_coverage}%</span>` +
    `<span class="pill">Branch: ${res.branch_coverage}%</span>` +
    `<span class="pill">MC/DC: ${res.mcdc_coverage}%</span>` +
    `<span class="pill">Tests: ${res.passed}/${res.total}</span>`;
  document.getElementById('output').textContent = JSON.stringify(res, null, 2);
}
async function doMutate() {
  const res = await api('/api/mutate', 'POST');
  document.getElementById('output').textContent = JSON.stringify(res, null, 2);
}
doScan();
</script>
</body>
</html>
"""


def create_ui_server(
    project_root: Path | str,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create the offline local web studio HTTP server."""
    root = Path(project_root).resolve()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, payload: Dict[str, Any], code: int = 200) -> None:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = _UI_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/scan":
                modules, _ = scan_project(root)
                detect_edge_cases(modules)
                fns = [
                    {
                        "module": m.module_name,
                        "qualname": fn.qualname,
                        "start_line": fn.start_line,
                        "complexity": fn.complexity,
                        "edge_count": len(fn.edge_cases),
                        "tested": fn.is_tested,
                        "edge_cases": [ec.description for ec in fn.edge_cases],
                    }
                    for m in modules
                    for fn in m.all_functions
                ]
                self._send_json(
                    {
                        "modules": len(modules),
                        "untested": sum(1 for f in fns if not f["tested"]),
                        "functions": fns,
                    }
                )
                return
            self._send_json({"error": "Not found"}, code=404)

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path in ("/api/preview", "/api/generate"):
                modules, _ = scan_project(root)
                detect_edge_cases(modules)
                dry = path == "/api/preview"
                generated = generate_tests(modules, root, dry_run=dry)
                self._send_json(
                    {
                        "dry_run": dry,
                        "files": [
                            {
                                "test_file": g.test_file,
                                "functions": g.functions_targeted,
                                "edge_cases": g.edge_cases_included,
                                "content": g.content,
                            }
                            for g in generated
                        ],
                    }
                )
                return
            if path == "/api/run":
                modules, test_files = scan_project(root)
                detect_edge_cases(modules)
                tr, fcs, overall = run_tests(root, modules=modules)
                report = build_project_report(
                    root,
                    modules,
                    test_files,
                    file_coverages=fcs,
                    overall_coverage=overall,
                    test_run=tr,
                )
                save_reports(report, root / ".testpilot")
                self._send_json(
                    {
                        "success": tr.success,
                        "total": tr.total,
                        "passed": tr.passed,
                        "failed": tr.failed,
                        "line_coverage": report.overall_coverage_percent,
                        "branch_coverage": report.overall_branch_coverage,
                        "mcdc_coverage": report.overall_mcdc_coverage,
                    }
                )
                return
            if path == "/api/mutate":
                modules, _ = scan_project(root)
                mr = run_mutation_testing(root, modules, max_mutants=15)
                self._send_json(
                    {
                        "total_mutants": mr.total_mutants,
                        "killed": mr.killed,
                        "survived": mr.survived,
                        "mutation_score": mr.mutation_score,
                    }
                )
                return
            self._send_json({"error": "Not found"}, code=404)

    return ThreadingHTTPServer((host, port), _Handler)


def serve_ui(project_root: Path | str, *, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the offline TestPilot Local Studio server until interrupted."""
    server = create_ui_server(project_root, host=host, port=port)
    actual_port = server.server_address[1]
    print(f"TestPilot Local Studio running offline at http://{host}:{actual_port}/ (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
