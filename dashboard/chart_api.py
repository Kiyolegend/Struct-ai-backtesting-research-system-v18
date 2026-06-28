"""
dashboard/chart_api.py — Chart Viewer API
==========================================
Blueprint: /api/chart/*

Serves candle data, engine overlays, and trade markers for the
interactive chart page at /chart.  All engine overlay calls are
cached in memory (5-minute TTL) so navigating the chart is fast.
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from flask import Blueprint, jsonify, request

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
_engines = str(ROOT / "engines")
if _engines not in sys.path:
    sys.path.insert(0, _engines)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zigzag_engine import detect_swings, swings_to_zigzag_lines  # noqa: E402
from structure_engine import classify_structure                    # noqa: E402
from bos_engine import detect_bos                                 # noqa: E402
from choch_engine import detect_choch                             # noqa: E402
from zones_engine import detect_zones                             # noqa: E402

chart_bp = Blueprint("chart", __name__)

DB_PATH     = ROOT / "data" / "market_data.db"
RESULTS_DIR = ROOT / "results"

# ── In-memory overlay cache ───────────────────────────────────────────────────
_overlay_cache: dict = {}
CACHE_TTL = 300  # seconds

VALID_TIMEFRAMES = {"5M", "15M", "1H", "4H", "D1"}

# fractal_n per timeframe — mirrors backtest_engine settings
TF_FRACTAL_N = {"5M": 5, "15M": 5, "1H": 3, "4H": 3, "D1": 3}

# Session windows (UTC hour start, UTC hour end — exclusive).
# FIX B-SESSION-ASIAN-HOUR23: Asian session starts at 23:00 UTC, not 00:00.
# start > end signals a midnight-wrapping session — handled in _build_sessions below.
# Values are dicts with "start", "end", "label", "colour" for uniform access.
# "NY" is the canonical short key; "New York" is kept as an alias for any
# template code that still references the long name.
SESSIONS: dict[str, dict] = {
    "Asia":     {"start": 23, "end":  9, "label": "Asia",   "colour": "rgba(88,166,255,0.08)"},
    "London":   {"start":  7, "end": 16, "label": "London", "colour": "rgba(63,185,80,0.08)"},
    "NY":       {"start": 12, "end": 21, "label": "NY",     "colour": "rgba(210,153,34,0.08)"},
}
# Backward-compat alias so legacy template references to "New York" still resolve.
SESSIONS["New York"] = SESSIONS["NY"]


# ─────────────────────────────────────────────────────────────────────────────
# DB helpers
# ─────────────────────────────────────────────────────────────────────────────

def _get_candles_df(symbol: str, timeframe: str,
                    from_ts: int | None = None,
                    to_ts:   int | None = None) -> pd.DataFrame:
    import sqlite3
    if not DB_PATH.exists():
        return pd.DataFrame()
    try:
        conn = sqlite3.connect(str(DB_PATH))
        q    = ("SELECT ts, open, high, low, close, volume "
                "FROM ohlcv WHERE symbol=? AND timeframe=?")
        p: list = [symbol, timeframe]
        if from_ts:
            q += " AND ts >= ?"
            p.append(from_ts)
        if to_ts:
            q += " AND ts <= ?"
            p.append(to_ts)
        q += " ORDER BY ts"
        df = pd.read_sql_query(q, conn, params=p)
        if df.empty:
            sym2 = symbol.replace("/", "")
            p[0] = sym2
            df = pd.read_sql_query(q, conn, params=p)
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


# ─────────────────────────────────────────────────────────────────────────────
# Engine runner (cached)
# ─────────────────────────────────────────────────────────────────────────────

def _run_engines(df: pd.DataFrame, timeframe: str) -> dict:
    if df.empty or len(df) < 20:
        return {"swings": [], "zigzag": [], "structure": [],
                "bos": [], "choch": [], "zones": []}
    df = df.copy()
    df["ts_unix"] = df["ts"].astype("int64")
    df["time"]    = pd.to_datetime(df["ts_unix"], unit="s", utc=True)

    fn = TF_FRACTAL_N.get(timeframe, 5)
    cp = float(df["close"].iloc[-1])

    swings    = detect_swings(df, fractal_n=fn)
    zigzag    = swings_to_zigzag_lines(swings)
    structure = classify_structure(swings)
    # BUG FIX (B-CHART-LOOKBACK-ZERO): lookback_hours=0 sets cutoff = last_ts,
    # which filters ALL historical BOS/CHoCH events because FRACTAL_GUARD
    # ensures no event fires exactly at the last bar timestamp.  The chart
    # overlay must display the full history visible in the loaded candle set,
    # so pass a very large lookback (effectively "show everything").
    bos       = detect_bos(df, swings, structure,
                            trend="neutral", lookback_hours=999999, fractal_n=fn)
    choch     = detect_choch(df, swings, structure,
                              trend="neutral", lookback_hours=999999, fractal_n=fn)
    zones     = detect_zones(swings, timeframe=timeframe.lower(), current_price=cp)
    return {"swings": swings, "zigzag": zigzag, "structure": structure,
            "bos": bos, "choch": choch, "zones": zones}


def _get_overlays(symbol: str, timeframe: str) -> dict:
    key    = (symbol, timeframe)
    cached = _overlay_cache.get(key)
    if cached and (time.time() - cached["ts"]) < CACHE_TTL:
        return cached["data"]
    df     = _get_candles_df(symbol, timeframe)
    result = _run_engines(df, timeframe)
    _overlay_cache[key] = {"data": result, "ts": time.time()}
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Session builder
# ─────────────────────────────────────────────────────────────────────────────

def _hour_in_session(h: int, sh_or_session, eh: int | None = None) -> bool:
    """Return True if UTC hour h falls within the session window.

    Accepts two calling conventions:
      _hour_in_session(h, session_dict)      — dict with "start"/"end" keys
      _hour_in_session(h, start_int, end_int) — legacy 3-arg form

    When start > end the session wraps midnight (e.g. Asian: 23–09).
    """
    if isinstance(sh_or_session, dict):
        sh = sh_or_session["start"]
        eh = sh_or_session["end"]
    else:
        sh = sh_or_session
        # eh already provided as third arg

    if sh < eh:
        return sh <= h < eh
    # midnight-wrapping session: in-session when h >= sh OR h < eh
    return h >= sh or h < eh


def _build_sessions(candles: list) -> list:
    boxes: list = []
    if not candles:
        return boxes
    for name, sess in SESSIONS.items():
        if name == "New York":   # skip the backward-compat alias to avoid duplicates
            continue
        sh     = sess["start"]
        eh     = sess["end"]
        colour = sess["colour"]
        by_date: dict = defaultdict(list)
        for c in candles:
            h = (c["time"] % 86400) // 3600
            if _hour_in_session(h, sh, eh):
                # Group by calendar date of the *session open* so that candles
                # at 23:xx (the Asian session start) share the same group key as
                # the subsequent 00:xx–08:xx candles of the same overnight session.
                # For midnight-wrapping sessions we anchor the group to the day of
                # the session-open hour (23:xx belongs to the date of that bar,
                # while 00:xx–08:xx bars belong to the next calendar day — group
                # them under the previous day so they appear as one session box).
                if sh > eh and h < eh:
                    # post-midnight portion: anchor to previous calendar day
                    day_start = c["time"] - (c["time"] % 86400) - 86400
                else:
                    day_start = c["time"] - (c["time"] % 86400)
                by_date[day_start].append(c)
        for day_candles in by_date.values():
            if len(day_candles) < 2:
                continue
            boxes.append({
                "session":   name,
                "from_time": day_candles[0]["time"],
                "to_time":   day_candles[-1]["time"],
                "high":      max(c["high"] for c in day_candles),
                "low":       min(c["low"]  for c in day_candles),
                "colour":    colour,
            })
    return boxes


# ─────────────────────────────────────────────────────────────────────────────
# Results loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_trades(symbol: str = "", strategy: str = "",
                 result_filter: str = "",
                 min_rr: float | None = None,
                 min_conf: float | None = None) -> list:
    if not RESULTS_DIR.exists():
        return []
    trades: list = []
    for f in sorted(RESULTS_DIR.glob("*.json"),
                    key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            for t in (data.get("trades") or []):
                t.setdefault("_file", f.stem)
                trades.append(t)
        except Exception:
            continue

    if symbol:
        trades = [t for t in trades if t.get("symbol") == symbol]
    if strategy and strategy.upper() != "ALL":
        trades = [t for t in trades
                  if t.get("strategy", "").upper() == strategy.upper()]
    if result_filter:
        trades = [t for t in trades if t.get("result") == result_filter]
    if min_rr is not None:
        trades = [t for t in trades if (t.get("rr") or 0) >= min_rr]
    if min_conf is not None:
        trades = [t for t in trades if (t.get("confidence") or 0) >= min_conf]

    trades.sort(key=lambda t: t.get("entry_ts", 0))
    return trades


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@chart_bp.route("/api/chart/candles")
def api_chart_candles():
    symbol    = request.args.get("pair", "USD/JPY")
    timeframe = request.args.get("tf",   "15M").upper()
    from_ts   = request.args.get("from_ts", type=int)
    to_ts     = request.args.get("to_ts",   type=int)
    limit     = request.args.get("limit",   type=int, default=2000)

    if timeframe not in VALID_TIMEFRAMES:
        return jsonify({"error": "invalid timeframe"}), 400

    df = _get_candles_df(symbol, timeframe, from_ts, to_ts)
    if df.empty:
        return jsonify({"candles": [], "count": 0,
                        "error": f"No data for {symbol} {timeframe}"})

    if limit and len(df) > limit:
        df = df.iloc[-limit:]

    candles = [
        {"time": int(r.ts), "open": float(r.open), "high": float(r.high),
         "low": float(r.low), "close": float(r.close)}
        for r in df.itertuples()
    ]
    return jsonify({"candles": candles, "count": len(candles)})


@chart_bp.route("/api/chart/overlays")
def api_chart_overlays():
    symbol    = request.args.get("pair", "USD/JPY")
    timeframe = request.args.get("tf",   "15M").upper()

    if timeframe not in VALID_TIMEFRAMES:
        return jsonify({"error": "invalid timeframe"}), 400

    ov = _get_overlays(symbol, timeframe)

    return jsonify({
        "zigzag":    ov["zigzag"],
        "structure": ov["structure"],
        "bos":       ov["bos"],
        "choch":     ov["choch"],
        "zones":     ov["zones"],
    })


@chart_bp.route("/api/chart/sessions")
def api_chart_sessions():
    symbol    = request.args.get("pair", "USD/JPY")
    timeframe = request.args.get("tf",   "15M").upper()
    from_ts   = request.args.get("from_ts", type=int)
    to_ts     = request.args.get("to_ts",   type=int)

    df = _get_candles_df(symbol, timeframe, from_ts, to_ts)
    if df.empty:
        return jsonify({"sessions": []})

    candles = [{"time": int(r.ts), "high": float(r.high), "low": float(r.low)}
               for r in df.itertuples()]
    return jsonify({"sessions": _build_sessions(candles)})


@chart_bp.route("/api/chart/trades")
def api_chart_trades():
    symbol   = request.args.get("pair",     "")
    strategy = request.args.get("strategy", "")
    result   = request.args.get("result",   "")
    min_rr   = request.args.get("min_rr",   type=float)
    min_conf = request.args.get("min_conf", type=float)

    trades = _load_trades(symbol, strategy, result, min_rr, min_conf)

    out = []
    for i, t in enumerate(trades):
        out.append({
            "id":         i,
            "strategy":   t.get("strategy", ""),
            "symbol":     t.get("symbol", ""),
            "type":       t.get("type", ""),
            "entry":      t.get("entry"),
            "sl":         t.get("sl"),
            "tp":         t.get("tp"),
            "rr":         t.get("rr"),
            "pnl":        t.get("pnl"),
            "result":     t.get("result"),
            "confidence": t.get("confidence"),
            "reason":     t.get("reason", ""),
            "entry_ts":   t.get("entry_ts"),
            "exit_ts":    t.get("exit_ts"),
            "exit_price": t.get("exit_price"),
            "lot":        t.get("lot"),
        })
    return jsonify({"trades": out, "count": len(out)})


@chart_bp.route("/api/chart/results")
def api_chart_results():
    if not RESULTS_DIR.exists():
        return jsonify({"results": []})
    files: list = []
    for f in sorted(RESULTS_DIR.glob("*.json"),
                    key=lambda p: p.stat().st_mtime, reverse=True)[:30]:
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            tr   = data.get("trades") or []
            files.append({
                "name":        f.stem,
                "mtime":       f.stat().st_mtime,
                "trade_count": len(tr),
                "symbol":      data.get("symbol", ""),
                "strategies":  data.get("strategies", []),
            })
        except Exception:
            files.append({"name": f.stem,
                          "mtime": f.stat().st_mtime,
                          "trade_count": 0})
    return jsonify({"results": files})
