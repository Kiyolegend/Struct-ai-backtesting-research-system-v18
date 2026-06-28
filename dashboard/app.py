"""
STRUCT.ai Backtest Dashboard  —  local web server (Flask)
=========================================================
Launch via:  start_dashboard.bat
             http://localhost:5050
"""
import csv
import io
import os
import re
import sys
import json
import uuid
import queue
import threading
import subprocess
import webbrowser
from pathlib import Path
from datetime import datetime

from flask import Flask, render_template, request, jsonify, Response, make_response

ROOT = Path(__file__).parent.parent
VENV_PY = ROOT / ".venv" / "Scripts" / "python.exe"
if not VENV_PY.exists():
    VENV_PY = Path(sys.executable)

app = Flask(__name__)

# ── Register research blueprint ───────────────────────────────────────────────
# Dual import: works both when app.py is run directly (python dashboard\app.py,
# script dir = dashboard/ added to sys.path) and when imported as a package
# module by the test suite (from dashboard.app import app).
try:
    from dashboard.research_api import research_bp      # package import (tests)
except ImportError:
    from research_api import research_bp                # script import (bat launcher)
app.register_blueprint(research_bp)

# ── Register chart blueprint ──────────────────────────────────────────────────
try:
    from dashboard.chart_api import chart_bp
except ImportError:
    from chart_api import chart_bp
app.register_blueprint(chart_bp)

# ── In-memory job registry ────────────────────────────────────────────────────
_jobs: dict = {}   # job_id → {queue, done, error, result_path, result_html}

STRATEGY_CODES = ["SC1", "SC2", "SC3", "SC4", "SC5", "SC6",
                  "SW1", "SW2", "SW3", "SW4",
                  "CUSTOM1"]   # add new custom codes here too
SYMBOLS        = ["USD/JPY", "EUR/USD", "GBP/USD", "AUD/USD", "USD/CHF"]
# FIX B-API-VALIDATION: valid sources for /api/collect
VALID_SOURCES  = {"auto", "mt5", "yfinance"}

# ── Chart-line regex ──────────────────────────────────────────────────────────
# Matches lines like:
#   [FULL]  30.0%  2025-10-09  cumPnL=$+72.34  trades=26
#   [IS]    50.0%  2025-08-01  cumPnL=$-21.46  trades=14
_CHART_RE = re.compile(
    r'\[(\w+)\]\s+([\d.]+)%\s+(\d{4}-\d{2}-\d{2})'
    r'.*?cumPnL=\$([+\-]?[\d.]+).*?trades=(\d+)'
)


# ── Subprocess runner (streams stdout into job queue) ─────────────────────────

def _stream_proc(cmd: list, job_id: str, on_done=None) -> None:
    job = _jobs[job_id]
    try:
        proc = subprocess.Popen(
            [str(c) for c in cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            # Fix: force UTF-8 in the subprocess so Unicode chars (→, ─, etc.)
            # don't crash on Windows where the default pipe encoding is charmap.
            # FIX B1: PYTHONUNBUFFERED=1 forces line-buffered output when stdout is piped.
            # Without this, Python block-buffers all print() calls (8 KB blocks) and
            # progress lines don't appear in the dashboard for 7-10 minutes.
            env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"},
            cwd=str(ROOT),
        )
        job["proc"] = proc
        for raw in iter(proc.stdout.readline, ""):
            line = raw.rstrip("\r\n")
            job["q"].put(("line", line))

            # Parse equity-curve data point from progress lines
            m = _CHART_RE.search(line)
            if m:
                chart_point = {
                    "segment": m.group(1),          # FULL | IS | OOS
                    "pct":     float(m.group(2)),
                    "date":    m.group(3),
                    "pnl":     float(m.group(4)),
                    "trades":  int(m.group(5)),
                }
                job["q"].put(("chart", chart_point))

        proc.wait()
        if proc.returncode != 0:
            job["q"].put(("error", f"Process exited with code {proc.returncode}"))
            job["error"] = True
        else:
            job["done"] = True
            if on_done:
                on_done(job_id)
    except Exception as exc:
        job["q"].put(("error", str(exc)))
        job["error"] = True
    finally:
        job["q"].put(("eof", ""))


def _make_job() -> tuple[str, dict]:
    jid = str(uuid.uuid4())[:8]
    job: dict = {"q": queue.Queue(), "done": False, "error": False,
                 "result_path": None, "result_html": None}
    _jobs[jid] = job
    return jid, job


def _find_latest_result() -> tuple[str | None, str | None]:
    results_dir = ROOT / "results"
    if not results_dir.exists():
        return None, None
    files = sorted(results_dir.glob("*.json"),
                   key=lambda p: p.stat().st_mtime, reverse=True)
    if not files:
        return None, None
    j = str(files[0])
    h = str(files[0].with_suffix(".html"))
    return j, (h if Path(h).exists() else None)


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html",
                           strategies=STRATEGY_CODES,
                           symbols=SYMBOLS)


@app.route("/chart")
def chart():
    return render_template("chart.html")


@app.route("/api/status")
def api_status():
    db_path = ROOT / "data" / "market_data.db"
    results_dir = ROOT / "results"
    recent = []
    if results_dir.exists():
        for f in sorted(results_dir.glob("*.html"),
                        key=lambda p: p.stat().st_mtime, reverse=True)[:8]:
            recent.append({
                "name": f.stem,
                "html": str(f),
                "mtime": f.stat().st_mtime,
            })
    return jsonify({
        "has_data":   db_path.exists(),
        "db_size_mb": round(db_path.stat().st_size / 1024 / 1024, 1)
                      if db_path.exists() else 0,
        "recent":     recent,
    })


@app.route("/api/run", methods=["POST"])
def api_run():
    d = request.get_json() or {}
    # Fix: treat empty list [] the same as omitted — default to all strategies.
    # An empty list is falsy in Python so `or` handles both None and [] correctly.
    strategies = d.get("strategies") or STRATEGY_CODES
    # Validate: reject any code not in the known set
    invalid = [s for s in strategies if s not in STRATEGY_CODES]
    if invalid:
        return jsonify({"error": f"Unknown strategy codes: {invalid}"}), 400
    symbol     = d.get("symbol", "USD/JPY")
    portfolio  = bool(d.get("portfolio", False))
    lot        = d.get("lot")
    wf         = bool(d.get("walk_forward", True))
    mc         = bool(d.get("monte_carlo", True))

    # FIX B-API-VALIDATION: range-check mc_iter and wf_split before they reach
    # the subprocess.  Without this, a caller can pass mc_iter=0 (division-by-
    # zero in Monte Carlo) or wf_split=1.0 (empty out-of-sample set).
    try:
        mc_iter = int(d.get("mc_iter", 1000))
    except (ValueError, TypeError):
        return jsonify({"error": "mc_iter must be an integer"}), 400
    if not (1 <= mc_iter <= 10_000):
        return jsonify({"error": "mc_iter must be between 1 and 10 000"}), 400

    try:
        wf_split = float(d.get("wf_split", 0.70))
    except (ValueError, TypeError):
        return jsonify({"error": "wf_split must be a number"}), 400
    if not (0.1 <= wf_split <= 0.9):
        return jsonify({"error": "wf_split must be between 0.1 and 0.9"}), 400

    cmd = [VENV_PY, ROOT / "run_backtest.py"]
    if portfolio:
        cmd.append("--portfolio")
    else:
        cmd += ["--symbol", symbol]
    if strategies:
        cmd += ["--strategies"] + strategies
    if lot:
        cmd += ["--lot", str(lot)]
    if not wf:
        cmd.append("--no-wf")
    if not mc:
        cmd.append("--no-mc")
    cmd += ["--mc-iter", str(mc_iter), "--wf-split", str(wf_split)]
    cmd.append("--no-viewer")   # dashboard opens viewer itself

    jid, _ = _make_job()

    def on_done(job_id):
        j, h = _find_latest_result()
        _jobs[job_id]["result_path"] = j
        _jobs[job_id]["result_html"] = h

    threading.Thread(target=_stream_proc, args=(cmd, jid, on_done),
                     daemon=True).start()
    return jsonify({"job_id": jid})


@app.route("/api/research/run", methods=["POST"])
def api_research_run():
    """Launch run_research.py as a subprocess and stream its output."""
    d          = request.get_json() or {}
    symbol     = d.get("symbol")
    strategies = d.get("strategies") or []
    lot        = d.get("lot")
    no_wf      = bool(d.get("no_wf", False))
    no_mc      = bool(d.get("no_mc", True))   # MC off by default in research mode
    report     = bool(d.get("report", False))

    # Validate symbol against known set (mirrors api/run strategy validation).
    # Returns 400 immediately so the caller gets a clean error instead of a
    # subprocess that launches and then fails silently.
    if symbol and symbol not in SYMBOLS:
        return jsonify({"error": f"Unknown symbol: {symbol!r}. Valid: {SYMBOLS}"}), 400

    # Validate strategy codes if provided
    if strategies:
        invalid = [s for s in strategies if s not in STRATEGY_CODES]
        if invalid:
            return jsonify({"error": f"Unknown strategy codes: {invalid}"}), 400

    cmd = [VENV_PY, ROOT / "run_research.py"]
    if symbol:
        cmd += ["--symbol", symbol]
    if strategies:
        cmd += ["--strategies"] + strategies
    if lot:
        cmd += ["--lot", str(lot)]
    if no_wf:
        cmd.append("--no-wf")
    if no_mc:
        cmd.append("--no-mc")
    if report:
        cmd.append("--report")

    jid, _ = _make_job()
    threading.Thread(target=_stream_proc, args=(cmd, jid),
                     daemon=True).start()
    return jsonify({"job_id": jid})


@app.route("/api/collect", methods=["POST"])
def api_collect():
    d       = request.get_json() or {}
    source  = d.get("source", "mt5")
    # FIX B-API-VALIDATION: reject unknown source values before they reach the
    # subprocess command line — an unvalidated string here would be passed
    # directly to collect.py's --source flag.
    if source not in VALID_SOURCES:
        return jsonify({
            "error": f"Invalid source: {source!r}. Valid values: {sorted(VALID_SOURCES)}"
        }), 400
    refresh = bool(d.get("refresh", False))

    cmd = [VENV_PY, ROOT / "collector" / "collect.py", "--source", source]
    if refresh:
        cmd.append("--refresh")

    jid, _ = _make_job()
    threading.Thread(target=_stream_proc, args=(cmd, jid),
                     daemon=True).start()
    return jsonify({"job_id": jid})


@app.route("/api/stream/<job_id>")
def api_stream(job_id: str):
    if job_id not in _jobs:
        return jsonify({"error": "unknown job"}), 404

    def generate():
        job = _jobs[job_id]
        try:
            while True:
                try:
                    kind, content = job["q"].get(timeout=25)
                except queue.Empty:
                    yield "data: {\"type\":\"ping\"}\n\n"
                    continue

                yield f"data: {json.dumps({'type': kind, 'content': content})}\n\n"

                if kind == "eof":
                    fin = {
                        "type":        "finished",
                        "result_html": job.get("result_html"),
                        "result_path": job.get("result_path"),
                        "error":       job.get("error", False),
                    }
                    yield f"data: {json.dumps(fin)}\n\n"
                    # FIX B-JOB-LEAK: remove the completed job from _jobs so the
                    # in-memory job registry does not grow without bound during long
                    # dashboard sessions.  We pop here (after the finished event is
                    # sent) rather than inside _stream_proc so that on_done() can
                    # still write result_path/result_html into the job dict before
                    # the generator reads them.  Using pop(job_id, None) is safe if
                    # the job was already removed by a concurrent request.
                    _jobs.pop(job_id, None)
                    break
        except Exception as exc:  # noqa: BLE001
            # BUG FIX (B-SSE-NEVER-CLOSES): if any unexpected exception occurs
            # inside the generator (e.g. JSON encoding failure, queue error),
            # emit an error + finished event so the browser can release
            # isRunning instead of hanging forever with no clean-up.
            _jobs.pop(job_id, None)
            err_msg = f"Stream error: {exc!r}"
            yield f"data: {json.dumps({'type': 'error', 'content': err_msg})}\n\n"
            _fin = json.dumps({'type': 'finished', 'error': True, 'result_html': None, 'result_path': None})
            yield f"data: {_fin}\n\n"

    return Response(generate(),
                    mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


@app.route("/api/research/history")
def api_research_history():
    """
    Audit 7 — Return a list of versioned research output files.
    Files live in ROOT/research_history/ and are named
    research_output_YYYYMMDD_HHMMSS.json.
    """
    hist_dir = ROOT / "research_history"
    if not hist_dir.exists():
        return jsonify({"files": []})

    files = []
    for f in sorted(hist_dir.glob("research_output_*.json"),
                    key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
        try:
            mtime = datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            size_kb = round(f.stat().st_size / 1024, 1)
        except Exception:
            mtime = "—"
            size_kb = 0
        files.append({
            "name":    f.name,
            "path":    str(f),
            "mtime":   mtime,
            "size_kb": size_kb,
        })
    return jsonify({"files": files})


@app.route("/api/export/trades_csv")
def api_export_trades_csv():
    """
    Audit 9 — Export research trades as CSV, respecting the same
    filter query params used by /api/research/data.
    Falls back to research_output.json (current run).
    Supports ?history_file=<filename> to load from research_history/.
    """
    # Lazy-import to keep the import at top of file pattern consistent
    try:
        from dashboard.research_api import _load_research, _extract_all_trades, _apply_filters
    except ImportError:
        from research_api import _load_research, _extract_all_trades, _apply_filters

    history_file = request.args.get("history_file")
    if history_file:
        safe_name = Path(history_file).name  # strip any path traversal
        fpath = ROOT / "research_history" / safe_name
    else:
        fpath = ROOT / "research_output.json"

    data = _load_research(fpath)
    if not data:
        return jsonify({"error": "No research data found"}), 404

    trades = _extract_all_trades(data)

    # Apply the same filters as /api/research/data
    params = {k: v for k, v in request.args.items()
              if k not in ("history_file",) and v}
    if params:
        trades = _apply_filters(trades, params)

    # Build CSV in-memory
    out    = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=[
        "symbol", "strategy", "type", "entry", "sl", "tp",
        "entry_ts", "exit_ts", "exit_price", "result", "pnl",
        "rr", "lot", "confidence", "reason",
    ], extrasaction="ignore")
    writer.writeheader()
    for t in trades:
        writer.writerow(t)

    resp = make_response(out.getvalue())
    resp.headers["Content-Type"]        = "text/csv; charset=utf-8"
    resp.headers["Content-Disposition"] = 'attachment; filename="struct_trades.csv"'
    return resp


@app.route("/api/open_viewer", methods=["POST"])
def api_open_viewer():
    path = (request.get_json() or {}).get("path", "")
    if not path:
        return jsonify({"ok": False, "error": "no path supplied"})

    # Security: resolve the path and verify it lives inside ROOT/results/.
    # This prevents any caller from using this endpoint to probe whether
    # arbitrary files exist on the host filesystem (path-disclosure).
    try:
        resolved   = Path(path).resolve()
        results_dir = (ROOT / "results").resolve()
        if results_dir not in resolved.parents and resolved != results_dir:
            return jsonify({"ok": False, "error": "path outside results directory"}), 403
    except Exception:
        return jsonify({"ok": False, "error": "invalid path"}), 400

    if resolved.exists():
        try:
            webbrowser.open("file:///" + str(resolved).replace(os.sep, "/"))
            return jsonify({"ok": True})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)})
    return jsonify({"ok": False, "error": "file not found"})


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    PORT = 5050
    print(f"\n{'='*58}")
    print(f"  STRUCT.ai Backtest Dashboard")
    print(f"  http://localhost:{PORT}")
    print(f"  Press Ctrl+C to stop")
    print(f"{'='*58}\n")
    app.run(host="0.0.0.0", port=PORT, debug=False, use_reloader=False)
