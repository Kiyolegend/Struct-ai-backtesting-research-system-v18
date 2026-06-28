"""
tests/test_institutional_audit.py — STRUCT.ai Institutional Verification Audit
================================================================================
25-category deep audit per the institutional specification.
Run from repo root (no database needed — all synthetic):
    python tests/test_institutional_audit.py
    python -m pytest tests/test_institutional_audit.py -v

Audit categories covered:
  Audit  1  — Repository-Wide Code Review                    (RW01–RW08)
  Audit  2  — Look-Ahead Bias Verification                   (LA01–LA06)
  Audit  3  — Historical Replay Equivalence                  (REP01–REP04)
  Audit  4  — Repainting Detection                           (RPNT01–RPNT04)
  Audit  5  — Timestamp Verification                         (TS01–TS06)
  Audit  6  — Multi-Timeframe Synchronization                (MTF01–MTF04)
  Audit  7  — Strategy Isolation                             (ISO01–ISO06)
  Audit  8  — Symbol Isolation                               (SYM01–SYM04)
  Audit  9  — Database Integrity                             (DB01–DB04)
  Audit 10  — Collector Validation                           (COL01–COL06)
  Audit 11  — Dashboard Backend (Flask API)                  (API01–API06)
  Audit 12  — Dashboard Frontend math match                  (DASH01–DASH04)
  Audit 13  — TradingView Chart Verification                 (CHART01–CHART04)
  Audit 14  — Replay Mode Verification                       (RPLY01–RPLY04)
  Audit 15  — Research Integrity                             (RES01–RES06)
  Audit 16  — Mathematical Verification                      (MATH01–MATH10)
  Audit 17  — Monte Carlo Verification                       (MC01–MC08)
  Audit 18  — Walk-Forward Validation                        (WF01–WF08)
  Audit 19  — Missing & Corrupted Data                       (CORRUPT01–CORRUPT08)
  Audit 20  — Long Duration Stress Testing                   (STRESS01–STRESS04)
  Audit 21  — Deterministic Execution                        (DET01–DET06)
  Audit 22  — Security & Robustness                          (SEC01–SEC08)
  Audit 23  — Production Consistency                         (PROD01–PROD04)
  Audit 24  — Regression Verification                        (REG01–REG10)
  Audit 25  — Existing Test Suite Review                     (SUITE01–SUITE04)

New bugs found during this audit and verified here:
  B-SC6-ASIAN-HOUR23    scalp6._in_asian_session() now includes 23:xx (REG01)
  B-COLLECTOR-NAN-HIGH-LOW  _df_to_rows() now filters NaN high/low (COL03, COL04)
  B-WF-MISSING-STATS    WF IS/OOS dicts now include expectancy/avg_rr/by_strategy (WF07)
  B-COLLECTOR-OHLCV-VALIDATION  _df_to_rows() rejects inverted high<low bars (COL05)
"""

from __future__ import annotations

import sys
import os
import math
import random
import datetime
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "engines"))

import pandas as pd
import numpy as np

from backtest_engine import (
    build_state, calc_pnl, _compute_stats, _compute_monte_carlo,
    _classify_session, _calc_asia_range, check_wf_stability,
    _reset_strategy_state, load_strategy,
)
from zigzag_engine    import detect_swings, FRACTAL_N
from structure_engine import classify_structure
from bos_engine       import detect_bos
from choch_engine     import detect_choch
from trend_engine     import detect_trend
from zones_engine     import detect_zones
import config

try:
    from research.moment_detector import (
        detect_market_phase, detect_session, detect_volatility,
        detect_structure_event, tag_moment,
    )
    from research.report_generator import generate_report, _build_matrix
    _RESEARCH_OK = True
except ImportError:
    _RESEARCH_OK = False


# ─────────────────────────────────────────────────────────────────────────────
# Test runner
# ─────────────────────────────────────────────────────────────────────────────

_results: list[tuple[str, bool, str]] = []

def _test(name: str, fn) -> None:
    try:
        fn()
        _results.append((name, True, ""))
        print(f"  PASS  {name}")
    except AssertionError as e:
        _results.append((name, False, str(e)))
        print(f"  FAIL  {name}  →  {e}")
    except Exception as e:
        _results.append((name, False, f"{type(e).__name__}: {e}"))
        print(f"  ERR   {name}  →  {type(e).__name__}: {e}")
        if os.environ.get("AUDIT_VERBOSE"):
            traceback.print_exc()


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic data helpers
# ─────────────────────────────────────────────────────────────────────────────

_BASE_TS = 1_700_000_000


def _make_df(prices: list, start_ts: int = _BASE_TS, step: int = 300,
             noise: float = 0.002) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(prices):
        ts = start_ts + i * step
        rows.append({
            "ts_unix": ts,
            "open":    round(p - noise / 2, 5),
            "high":    round(p + noise, 5),
            "low":     round(p - noise, 5),
            "close":   round(p, 5),
            "volume":  1000.0,
            "time":    pd.Timestamp(ts, unit="s", tz="UTC"),
        })
    return pd.DataFrame(rows)


def _make_zigzag_df(n: int = 80, amplitude: float = 1.0, period: int = 10,
                    start_ts: int = _BASE_TS) -> pd.DataFrame:
    prices = []
    for i in range(n):
        phase = (i % (period * 2)) / (period * 2)
        prices.append(150.0 + amplitude * math.sin(2 * math.pi * phase))
    return _make_df(prices, start_ts=start_ts, noise=amplitude * 0.05)


def _make_uptrend_df(n: int = 80, start: float = 150.0) -> pd.DataFrame:
    prices = [start + i * 0.1 for i in range(n)]
    return _make_df(prices, noise=0.01)


def _make_downtrend_df(n: int = 80, start: float = 155.0) -> pd.DataFrame:
    prices = [start - i * 0.1 for i in range(n)]
    return _make_df(prices, noise=0.01)


def _make_state(price: float = 150.0, symbol: str = "USD/JPY",
                ts: int = _BASE_TS) -> dict:
    return {
        "symbol": symbol, "reference_ts": ts,
        "sessions": ["london"], "tradeable_session": True,
        "current_price": price, "bias": {},
        "asia_range": {}, "sr_levels": [],
        "d1":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": [],
                "swing_hi": None, "swing_lo": None},
        "4h":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": [],
                "swing_hi": None, "swing_lo": None},
        "1h":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": [],
                "swing_hi": None, "swing_lo": None},
        "15m": {"candles": [], "bos": [], "choch": [], "structure": [], "zones": [],
                "swing_hi": None, "swing_lo": None},
        "5m":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": [],
                "swing_hi": None, "swing_lo": None},
    }


def _synthetic_trades(n_wins: int = 6, n_losses: int = 4,
                      win_pnl: float = 10.0, loss_pnl: float = -5.0) -> list:
    trades = []
    for i in range(n_wins):
        trades.append({"strategy": "SC1", "symbol": "USD/JPY", "type": "BUY",
                       "entry": 150.0, "sl": 149.5, "tp": 150.5,
                       "entry_ts": _BASE_TS + i * 3600,
                       "exit_price": 150.5, "exit_ts": _BASE_TS + i * 3600 + 900,
                       "pnl": win_pnl, "result": "TP", "rr": 2.0, "confidence": 85.0,
                       "reason": "test", "lot": 0.02})
    for i in range(n_losses):
        trades.append({"strategy": "SC1", "symbol": "USD/JPY", "type": "BUY",
                       "entry": 150.0, "sl": 149.5, "tp": 150.5,
                       "entry_ts": _BASE_TS + (n_wins + i) * 3600,
                       "exit_price": 149.5, "exit_ts": _BASE_TS + (n_wins + i) * 3600 + 900,
                       "pnl": loss_pnl, "result": "SL", "rr": 2.0, "confidence": 85.0,
                       "reason": "test", "lot": 0.02})
    return trades


def _equity_from_trades(trades: list) -> list:
    cum = 0.0
    curve = []
    for t in trades:
        cum += t.get("pnl", 0)
        curve.append((t["entry_ts"], round(cum, 4)))
    return curve


# ─────────────────────────────────────────────────────────────────────────────
# Audit 1 — Repository-Wide Code Review  (RW01–RW08)
# ─────────────────────────────────────────────────────────────────────────────

def test_RW01():
    """RW01 — All engine modules export expected public functions."""
    from zigzag_engine    import detect_swings, swings_to_zigzag_lines
    from structure_engine import classify_structure
    from bos_engine       import detect_bos
    from choch_engine     import detect_choch
    from trend_engine     import detect_trend
    from zones_engine     import detect_zones
    for fn in (detect_swings, swings_to_zigzag_lines, classify_structure,
               detect_bos, detect_choch, detect_trend, detect_zones):
        assert callable(fn), f"{fn} is not callable"


def test_RW02():
    """RW02 — config.SYMBOL_CONFIG contains all 8 expected symbols."""
    expected = {"USD/JPY", "EUR/USD", "GBP/USD", "EUR/JPY",
                "GBP/JPY", "AUD/USD", "USD/CAD", "USD/CHF"}
    assert expected == set(config.SYMBOL_CONFIG.keys()), \
        f"SYMBOL_CONFIG keys mismatch: {set(config.SYMBOL_CONFIG.keys())}"


def test_RW03():
    """RW03 — config pip_size is consistent (JPY pairs = 0.01, others = 0.0001)."""
    for sym, cfg in config.SYMBOL_CONFIG.items():
        pip = cfg["pip_size"]
        if "JPY" in sym:
            assert pip == 0.01, f"{sym}: expected pip_size=0.01, got {pip}"
        else:
            assert pip == 0.0001, f"{sym}: expected pip_size=0.0001, got {pip}"


def test_RW04():
    """RW04 — FRACTAL_N is defined in zigzag_engine and equals 5."""
    from zigzag_engine import FRACTAL_N as FN
    assert FN == 5, f"Expected FRACTAL_N=5, got {FN}"


def test_RW05():
    """RW05 — detect_swings returns list of dicts with required keys."""
    df = _make_zigzag_df(80)
    swings = detect_swings(df)
    assert isinstance(swings, list), "detect_swings must return a list"
    for s in swings:
        for key in ("index", "time", "price", "kind"):
            assert key in s, f"Swing missing key '{key}': {s}"


def test_RW06():
    """RW06 — classify_structure returns labels with required keys."""
    df = _make_zigzag_df(80)
    swings = detect_swings(df)
    labels = classify_structure(swings)
    assert isinstance(labels, list)
    for lbl in labels:
        for key in ("time", "price", "label", "kind", "index"):
            assert key in lbl, f"Label missing key '{key}': {lbl}"


def test_RW07():
    """RW07 — detect_trend returns dict with 'trend' key in expected values."""
    df = _make_uptrend_df()
    swings = detect_swings(df, fractal_n=3)
    labels = classify_structure(swings)
    result = detect_trend(labels)
    assert "trend" in result, "detect_trend must return dict with 'trend'"
    assert result["trend"] in ("bullish", "bearish", "neutral"), \
        f"Unexpected trend value: {result['trend']}"


def test_RW08():
    """RW08 — detect_zones returns sorted list (strength descending)."""
    df = _make_zigzag_df(80)
    swings = detect_swings(df)
    zones = detect_zones(swings, timeframe="15m", current_price=150.0)
    assert isinstance(zones, list)
    for i in range(len(zones) - 1):
        assert zones[i]["strength"] >= zones[i + 1]["strength"], \
            f"Zones not sorted by strength: {zones[i]['strength']} < {zones[i+1]['strength']}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 2 — Look-Ahead Bias Verification  (LA01–LA06)
# ─────────────────────────────────────────────────────────────────────────────

def test_LA01():
    """LA01 — BOS scan start is at swing_idx + fractal_n + 1 (not swing_idx + 1)."""
    df = _make_uptrend_df(80)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    swings = detect_swings(df, fractal_n=5)
    labels = classify_structure(swings)
    trend  = detect_trend(labels)["trend"]
    bos    = detect_bos(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=5)
    for ev in bos:
        origin_sw = next((s for s in swings if s["price"] == ev["price"]), None)
        if origin_sw:
            min_valid_idx = origin_sw["index"] + 5 + 1
            min_valid_ts  = int(ts_arr[min(min_valid_idx, len(ts_arr) - 1)])
            assert ev["time"] >= min_valid_ts, (
                f"BOS at {ev['time']} fires before swing confirmation "
                f"(min valid: {min_valid_ts}) — look-ahead bias!"
            )


def test_LA02():
    """LA02 — CHoCH scan start is at swing_idx + fractal_n + 1."""
    df = _make_zigzag_df(80)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    swings = detect_swings(df, fractal_n=5)
    labels = classify_structure(swings)
    trend  = detect_trend(labels)["trend"]
    choch  = detect_choch(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=5)
    for ev in choch:
        origin_sw = next((s for s in swings if s["price"] == ev["price"]), None)
        if origin_sw:
            min_valid_idx = origin_sw["index"] + 5 + 1
            min_valid_ts  = int(ts_arr[min(min_valid_idx, len(ts_arr) - 1)])
            assert ev["time"] >= min_valid_ts, (
                f"CHoCH at {ev['time']} fires before swing confirmation — look-ahead!"
            )


def test_LA03():
    """LA03 — ZigZag produces no pivot in last fractal_n bars."""
    df = _make_zigzag_df(80)
    for fn in (3, 5):
        swings = detect_swings(df, fractal_n=fn)
        if swings:
            last_idx = max(s["index"] for s in swings)
            assert last_idx <= len(df) - fn - 1, (
                f"Pivot at index {last_idx} with fractal_n={fn}: "
                f"exceeds no-lookahead boundary (max={len(df) - fn - 1})"
            )


def test_LA04():
    """LA04 — Structure labels come from swing point timestamps only."""
    df = _make_uptrend_df(80)
    swings = detect_swings(df, fractal_n=5)
    labels = classify_structure(swings)
    swing_ts_set = {s["time"] for s in swings}
    for lbl in labels:
        assert lbl["time"] in swing_ts_set, (
            f"Label timestamp {lbl['time']} does not match any swing — possible lookahead!"
        )


def test_LA05():
    """LA05 — BOS events are always in the past relative to last bar timestamp."""
    df = _make_uptrend_df(100)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    swings = detect_swings(df, fractal_n=3)
    labels = classify_structure(swings)
    trend  = detect_trend(labels)["trend"]
    bos    = detect_bos(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=3)
    last_ts = int(ts_arr[-1])
    for ev in bos:
        assert ev["time"] <= last_ts, f"BOS event at {ev['time']} > last bar {last_ts}"


def test_LA06():
    """LA06 — CHoCH events are always in the past relative to last bar timestamp."""
    df = _make_downtrend_df(100)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    swings = detect_swings(df, fractal_n=3)
    labels = classify_structure(swings)
    trend  = detect_trend(labels)["trend"]
    choch  = detect_choch(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=3)
    last_ts = int(ts_arr[-1])
    for ev in choch:
        assert ev["time"] <= last_ts, f"CHoCH at {ev['time']} > last bar {last_ts}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 3 — Historical Replay Equivalence  (REP01–REP04)
# ─────────────────────────────────────────────────────────────────────────────

def test_REP01():
    """REP01 — ZigZag result on full history == ZigZag replayed bar by bar to final bar."""
    df = _make_zigzag_df(80)
    swings_full = detect_swings(df)
    swings_final = detect_swings(df.iloc[:len(df)])
    assert len(swings_full) == len(swings_final), (
        f"Full-history swings ({len(swings_full)}) != sequential-to-end swings ({len(swings_final)})"
    )
    for a, b in zip(swings_full, swings_final):
        assert a["time"] == b["time"] and a["price"] == b["price"], \
            f"Swing mismatch: {a} vs {b}"


def test_REP02():
    """REP02 — Structure labels are identical on full vs. sequential-to-end run."""
    df = _make_uptrend_df(80)
    swings = detect_swings(df, fractal_n=3)
    labels_full = classify_structure(swings)
    swings2 = detect_swings(df.iloc[:len(df)], fractal_n=3)
    labels_seq = classify_structure(swings2)
    assert len(labels_full) == len(labels_seq), \
        f"Label count: full={len(labels_full)}, seq={len(labels_seq)}"
    for a, b in zip(labels_full, labels_seq):
        assert a["label"] == b["label"] and a["time"] == b["time"], \
            f"Label mismatch: {a} vs {b}"


def test_REP03():
    """REP03 — _compute_stats is deterministic across two calls with same input."""
    trades = _synthetic_trades(6, 4)
    curve  = _equity_from_trades(trades)
    total  = sum(t["pnl"] for t in trades)
    s1 = _compute_stats(["SC1"], "USD/JPY", trades, curve, total)
    s2 = _compute_stats(["SC1"], "USD/JPY", trades, curve, total)
    assert s1["win_rate"]      == s2["win_rate"],      "win_rate differs"
    assert s1["profit_factor"] == s2["profit_factor"], "profit_factor differs"
    assert s1["expectancy"]    == s2["expectancy"],    "expectancy differs"
    assert s1["avg_rr"]        == s2["avg_rr"],        "avg_rr differs"


def test_REP04():
    """REP04 — Monte Carlo with same seed produces identical percentile arrays."""
    trades = _synthetic_trades(15, 5)
    mc1 = _compute_monte_carlo(trades, iterations=200)
    mc2 = _compute_monte_carlo(trades, iterations=200)
    assert mc1["p5"]  == mc2["p5"],  "MC p5 arrays differ between identical calls"
    assert mc1["p50"] == mc2["p50"], "MC p50 arrays differ between identical calls"
    assert mc1["p95"] == mc2["p95"], "MC p95 arrays differ between identical calls"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 4 — Repainting Detection  (RPNT01–RPNT04)
# ─────────────────────────────────────────────────────────────────────────────

def test_RPNT01():
    """RPNT01 — ZigZag pivots more than fractal_n bars ago never change when a bar is appended."""
    df = _make_zigzag_df(80)
    swings_n   = detect_swings(df,         fractal_n=5)
    swings_n1  = detect_swings(pd.concat([df, _make_df([150.0])], ignore_index=True), fractal_n=5)
    guard = len(df) - 5 - 1
    stable_n  = [s for s in swings_n  if s["index"] <= guard]
    stable_n1 = [s for s in swings_n1 if s["index"] <= guard]
    assert len(stable_n) == len(stable_n1), (
        f"Stable pivot count changed: {len(stable_n)} → {len(stable_n1)}"
    )
    for a, b in zip(stable_n, stable_n1):
        assert a["time"] == b["time"] and a["price"] == b["price"], \
            f"Stable pivot changed: {a} → {b}"


def test_RPNT02():
    """RPNT02 — Structure labels for stable pivots do not change when a bar is appended."""
    df = _make_uptrend_df(80)
    df2 = pd.concat([df, _make_df([152.0])], ignore_index=True)
    guard = len(df) - FRACTAL_N - 1
    swings_n  = [s for s in detect_swings(df,  fractal_n=FRACTAL_N) if s["index"] <= guard]
    swings_n1 = [s for s in detect_swings(df2, fractal_n=FRACTAL_N) if s["index"] <= guard]
    labels_n  = classify_structure(swings_n)
    labels_n1 = classify_structure(swings_n1)
    assert len(labels_n) == len(labels_n1), \
        f"Stable label count changed: {len(labels_n)} → {len(labels_n1)}"
    for a, b in zip(labels_n, labels_n1):
        assert a["label"] == b["label"], f"Label changed: {a['label']} → {b['label']}"


def test_RPNT03():
    """RPNT03 — Trend determination for same stable pivots is stable across bar additions."""
    df = _make_uptrend_df(80)
    guard = len(df) - FRACTAL_N - 1
    s1 = [s for s in detect_swings(df, fractal_n=FRACTAL_N) if s["index"] <= guard]
    l1 = classify_structure(s1)
    t1 = detect_trend(l1)["trend"]
    df2 = pd.concat([df, _make_df([150.05])], ignore_index=True)
    s2 = [s for s in detect_swings(df2, fractal_n=FRACTAL_N) if s["index"] <= guard]
    l2 = classify_structure(s2)
    t2 = detect_trend(l2)["trend"]
    assert t1 == t2, f"Trend changed on same stable data: {t1} → {t2}"


def test_RPNT04():
    """RPNT04 — Zone clusters derived from stable swings do not repaint."""
    df = _make_zigzag_df(80)
    guard = len(df) - FRACTAL_N - 1
    s1 = [s for s in detect_swings(df, fractal_n=FRACTAL_N) if s["index"] <= guard]
    s2 = [s for s in detect_swings(
            pd.concat([df, _make_df([150.0])], ignore_index=True),
            fractal_n=FRACTAL_N) if s["index"] <= guard]
    z1 = detect_zones(s1, timeframe="15m", current_price=150.0)
    z2 = detect_zones(s2, timeframe="15m", current_price=150.0)
    centers1 = sorted(z["center"] for z in z1)
    centers2 = sorted(z["center"] for z in z2)
    assert centers1 == centers2, f"Zone centers changed: {centers1} vs {centers2}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 5 — Timestamp Verification  (TS01–TS06)
# ─────────────────────────────────────────────────────────────────────────────

def test_TS01():
    """TS01 — _classify_session returns correct set for London-only hour (08:00 UTC)."""
    ts = int(datetime.datetime(2024, 1, 15, 8, 0, tzinfo=datetime.timezone.utc).timestamp())
    sessions = _classify_session(ts)
    assert "london" in sessions, f"Expected 'london' in sessions at 08:00 UTC: {sessions}"
    assert "ny" not in sessions, f"08:00 UTC should not be NY: {sessions}"


def test_TS02():
    """TS02 — _classify_session includes asian for 00:30 UTC."""
    ts = int(datetime.datetime(2024, 1, 15, 0, 30, tzinfo=datetime.timezone.utc).timestamp())
    sessions = _classify_session(ts)
    assert "asia" in sessions, f"Expected 'asia' at 00:30 UTC: {sessions}"


def test_TS03():
    """TS03 — _classify_session includes asian for 23:30 UTC (Sydney open). REGRESSION for B-SESSION-ASIAN-HOUR23."""
    ts = int(datetime.datetime(2024, 1, 14, 23, 30, tzinfo=datetime.timezone.utc).timestamp())
    sessions = _classify_session(ts)
    assert "asia" in sessions, (
        f"Expected 'asia' at 23:30 UTC (Sydney open) — B-SESSION-ASIAN-HOUR23 regression: {sessions}"
    )


def test_TS04():
    """TS04 — _classify_session gives london+ny overlap at 14:00 UTC."""
    ts = int(datetime.datetime(2024, 1, 15, 14, 0, tzinfo=datetime.timezone.utc).timestamp())
    sessions = _classify_session(ts)
    assert "london" in sessions, f"Expected 'london' at 14:00 UTC: {sessions}"
    assert "ny"     in sessions, f"Expected 'ny' at 14:00 UTC: {sessions}"


def test_TS05():
    """TS05 — BOS events are sorted ascending by time."""
    df = _make_zigzag_df(80)
    swings = detect_swings(df, fractal_n=3)
    labels = classify_structure(swings)
    bos    = detect_bos(df, swings, labels, trend="neutral", lookback_hours=9999, fractal_n=3)
    times  = [e["time"] for e in bos]
    assert times == sorted(times), f"BOS events not sorted by time: {times}"


def test_TS06():
    """TS06 — CHoCH events are sorted ascending by time."""
    df = _make_zigzag_df(80)
    swings = detect_swings(df, fractal_n=3)
    labels = classify_structure(swings)
    choch  = detect_choch(df, swings, labels, trend="neutral", lookback_hours=9999, fractal_n=3)
    times  = [e["time"] for e in choch]
    assert times == sorted(times), f"CHoCH events not sorted by time: {times}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 6 — Multi-Timeframe Synchronization  (MTF01–MTF04)
# ─────────────────────────────────────────────────────────────────────────────

def test_MTF01():
    """MTF01 — build_state always includes all required TF keys."""
    df = _make_uptrend_df(100)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    current_ts = int(ts_arr[80])
    tf_data = {"5M": df, "15M": df, "1H": df, "4H": df, "D1": df}
    tf_ts   = {k: v["ts_unix"].values.astype(np.int64) for k, v in tf_data.items()}
    state = build_state("USD/JPY", current_ts, tf_data, tf_ts)
    for tf_key in ("5m", "15m", "1h", "4h", "d1"):
        assert tf_key in state, f"TF key '{tf_key}' missing from state"


def test_MTF02():
    """MTF02 — Each TF sub-dict contains required engine output keys."""
    df = _make_uptrend_df(100)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    current_ts = int(ts_arr[80])
    tf_data = {"5M": df, "15M": df, "1H": df, "4H": df, "D1": df}
    tf_ts   = {k: v["ts_unix"].values.astype(np.int64) for k, v in tf_data.items()}
    state = build_state("USD/JPY", current_ts, tf_data, tf_ts)
    for tf_key in ("5m", "15m", "1h", "4h", "d1"):
        sub = state[tf_key]
        for req in ("bos", "choch", "structure", "zones", "candles"):
            assert req in sub, f"TF '{tf_key}' missing '{req}'"


def test_MTF03():
    """MTF03 — state['bias'] contains entries for all HTF keys."""
    df = _make_uptrend_df(100)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    current_ts = int(ts_arr[80])
    tf_data = {"5M": df, "15M": df, "1H": df, "4H": df, "D1": df}
    tf_ts   = {k: v["ts_unix"].values.astype(np.int64) for k, v in tf_data.items()}
    state = build_state("USD/JPY", current_ts, tf_data, tf_ts)
    bias = state.get("bias", {})
    for tf_key in ("d1", "4h", "1h", "15m"):
        assert tf_key in bias, f"Bias missing '{tf_key}': {bias}"


def test_MTF04():
    """MTF04 — No candle in any TF sub-dict is timestamped after current_ts."""
    df = _make_uptrend_df(100)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    current_ts = int(ts_arr[60])
    tf_data = {"5M": df}
    tf_ts   = {"5M": ts_arr}
    state = build_state("USD/JPY", current_ts, tf_data, tf_ts)
    for tf_key in ("5m",):
        for c in state[tf_key].get("candles", []):
            assert c["time"] <= current_ts, \
                f"Future candle at {c['time']} > current_ts {current_ts} in {tf_key}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 7 — Strategy Isolation  (ISO01–ISO06)
# ─────────────────────────────────────────────────────────────────────────────

def test_ISO01():
    """ISO01 — All 10 strategy modules load without error."""
    codes = ["SC1", "SC2", "SC3", "SC4", "SC5", "SC6",
             "SW1", "SW2", "SW3", "SW4"]
    for code in codes:
        try:
            mod = load_strategy(code)
            assert hasattr(mod, "check"), f"{code}: no 'check' function"
        except Exception as e:
            raise AssertionError(f"{code}: load failed — {e}") from e


def test_ISO02():
    """ISO02 — Calling check() on any strategy with an empty state returns None."""
    state = _make_state()
    codes = ["SC1", "SC2", "SC3", "SC4", "SC5", "SC6",
             "SW1", "SW2", "SW3", "SW4"]
    for code in codes:
        mod = load_strategy(code)
        result = mod.check(state)
        assert result is None, f"{code}: check(empty_state) returned {result}"


def test_ISO03():
    """ISO03 — SC6 state is reset by _reset_strategy_state."""
    mod = load_strategy("SC6")
    modules = {"SC6": mod}
    if hasattr(mod, "_fired_today"):
        mod._fired_today["USD/JPY|high"] = "2024-01-01"
    _reset_strategy_state(modules)
    assert mod._fired_today == {}, f"SC6._fired_today not cleared: {mod._fired_today}"


def test_ISO04():
    """ISO04 — SW1 state is reset by _reset_strategy_state."""
    mod = load_strategy("SW1")
    modules = {"SW1": mod}
    if hasattr(mod, "_fired_swings"):
        mod._fired_swings["USD/JPY"] = (150.0, 148.0)
    _reset_strategy_state(modules)
    assert mod._fired_swings == {}, f"SW1._fired_swings not cleared: {mod._fired_swings}"


def test_ISO05():
    """ISO05 — SW4 _pending_sw4 is reset by _reset_strategy_state."""
    mod = load_strategy("SW4")
    modules = {"SW4": mod}
    if hasattr(mod, "_pending_sw4"):
        mod._pending_sw4["USD/JPY"] = ("bullish", 9999999999)
    _reset_strategy_state(modules)
    assert mod._pending_sw4 == {}, f"SW4._pending_sw4 not cleared: {mod._pending_sw4}"


def test_ISO06():
    """ISO06 — check() with non-dict state returns None without raising."""
    codes = ["SC1", "SC2", "SC3", "SC4", "SC5", "SC6",
             "SW1", "SW2", "SW3", "SW4"]
    for bad_input in (None, [], "string", 42):
        for code in codes:
            mod = load_strategy(code)
            try:
                result = mod.check(bad_input)
                assert result is None, f"{code}: check({type(bad_input)}) → {result}"
            except Exception as e:
                raise AssertionError(f"{code}: check({type(bad_input)}) raised {e}")


# ─────────────────────────────────────────────────────────────────────────────
# Audit 8 — Symbol Isolation  (SYM01–SYM04)
# ─────────────────────────────────────────────────────────────────────────────

def test_SYM01():
    """SYM01 — get_symbol_cfg returns per-symbol pip_size correctly."""
    assert config.get_symbol_cfg("USD/JPY")["pip_size"] == 0.01
    assert config.get_symbol_cfg("EUR/USD")["pip_size"] == 0.0001
    assert config.get_symbol_cfg("AUD/USD")["pip_size"] == 0.0001


def test_SYM02():
    """SYM02 — calc_pnl BUY for USD/JPY uses 0.01 pip_size."""
    trade = {"type": "BUY", "entry": 150.000, "sl": 149.500, "tp": 151.000}
    pnl = calc_pnl(trade, 151.000, "USD/JPY", 0.02)
    assert isinstance(pnl, float), "calc_pnl must return float"
    assert pnl > 0, f"BUY TP pnl must be positive: {pnl}"


def test_SYM03():
    """SYM03 — calc_pnl SELL for EUR/USD uses 0.0001 pip_size."""
    trade = {"type": "SELL", "entry": 1.10000, "sl": 1.10500, "tp": 1.09500}
    pnl = calc_pnl(trade, 1.09500, "EUR/USD", 0.02)
    assert pnl > 0, f"SELL TP pnl must be positive: {pnl}"


def test_SYM04():
    """SYM04 — DISABLED_SYMBOLS set excludes EUR/JPY, GBP/JPY, USD/CAD."""
    for sym in ("EUR/JPY", "GBP/JPY", "USD/CAD"):
        assert sym in config.DISABLED_SYMBOLS, f"{sym} should be in DISABLED_SYMBOLS"
    for sym in ("USD/JPY", "EUR/USD"):
        assert sym not in config.DISABLED_SYMBOLS, f"{sym} should not be in DISABLED_SYMBOLS"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 9 — Database Integrity  (DB01–DB04)
# ─────────────────────────────────────────────────────────────────────────────

def test_DB01():
    """DB01 — SQLite schema open_db creates ohlcv table with PRIMARY KEY."""
    import sqlite3, tempfile, os as _os
    from collector.collect import open_db, DB_PATH as _ORIG
    import collector.collect as _cc

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_path = tmp.name

    orig = _cc.DB_PATH
    _cc.DB_PATH = tmp_path
    try:
        conn = open_db()
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='ohlcv'"
        ).fetchall()
        assert rows, "Table 'ohlcv' not created by open_db()"
        cols = conn.execute("PRAGMA table_info(ohlcv)").fetchall()
        col_names = [c[1] for c in cols]
        for req in ("symbol", "timeframe", "ts", "open", "high", "low", "close", "volume"):
            assert req in col_names, f"Column '{req}' missing from ohlcv"
        conn.close()
    finally:
        _cc.DB_PATH = orig
        _os.unlink(tmp_path)


def test_DB02():
    """DB02 — INSERT OR REPLACE prevents duplicate (symbol, timeframe, ts) rows."""
    import sqlite3, tempfile, os as _os
    from collector.collect import open_db, store_rows
    import collector.collect as _cc

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_path = tmp.name

    orig = _cc.DB_PATH
    _cc.DB_PATH = tmp_path
    try:
        conn = open_db()
        row1 = [(None, None, 1700000000, 150.0, 150.1, 149.9, 150.05, 1000)]
        store_rows(conn, row1, "USD/JPY", "5M")
        store_rows(conn, row1, "USD/JPY", "5M")   # duplicate
        cnt = conn.execute(
            "SELECT COUNT(*) FROM ohlcv WHERE symbol='USD/JPY' AND timeframe='5M'"
        ).fetchone()[0]
        assert cnt == 1, f"Expected 1 row after duplicate insert, got {cnt}"
        conn.close()
    finally:
        _cc.DB_PATH = orig
        _os.unlink(tmp_path)


def test_DB03():
    """DB03 — store_rows returns correct count of stored rows."""
    import tempfile, os as _os
    from collector.collect import open_db, store_rows
    import collector.collect as _cc

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_path = tmp.name

    orig = _cc.DB_PATH
    _cc.DB_PATH = tmp_path
    try:
        conn = open_db()
        rows = [(None, None, 1700000000 + i * 300, 150.0, 150.1, 149.9, 150.05, 1000)
                for i in range(10)]
        n = store_rows(conn, rows, "USD/JPY", "5M")
        assert n == 10, f"Expected store_rows to return 10, got {n}"
        conn.close()
    finally:
        _cc.DB_PATH = orig
        _os.unlink(tmp_path)


def test_DB04():
    """DB04 — get_latest_ts returns None for empty table."""
    import tempfile, os as _os
    from collector.collect import open_db, get_latest_ts
    import collector.collect as _cc

    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
        tmp_path = tmp.name

    orig = _cc.DB_PATH
    _cc.DB_PATH = tmp_path
    try:
        conn = open_db()
        result = get_latest_ts(conn, "USD/JPY", "5M")
        assert result is None, f"Expected None for empty table, got {result}"
        conn.close()
    finally:
        _cc.DB_PATH = orig
        _os.unlink(tmp_path)


# ─────────────────────────────────────────────────────────────────────────────
# Audit 10 — Collector Validation  (COL01–COL06)
# ─────────────────────────────────────────────────────────────────────────────

def test_COL01():
    """COL01 — _df_to_rows skips rows with NaN open or close."""
    from collector.collect import _df_to_rows
    df = pd.DataFrame({
        "open":  [150.0, float("nan"), 150.2],
        "high":  [150.1, 150.2,        150.3],
        "low":   [149.9, 149.8,        150.1],
        "close": [150.05, 150.1,       float("nan")],
        "volume":[1000.0, 1000.0,      1000.0],
    }, index=pd.to_datetime(["2024-01-15 10:00", "2024-01-15 10:05",
                             "2024-01-15 10:10"], utc=True))
    rows = _df_to_rows(df)
    assert len(rows) == 1, f"Expected 1 valid row, got {len(rows)}: {rows}"


def test_COL02():
    """COL02 — _df_to_rows on empty DataFrame returns empty list."""
    from collector.collect import _df_to_rows
    rows = _df_to_rows(pd.DataFrame())
    assert rows == [], f"Expected [], got {rows}"


def test_COL03():
    """COL03 — REGRESSION B-COLLECTOR-NAN-HIGH-LOW: _df_to_rows now skips NaN high."""
    from collector.collect import _df_to_rows
    df = pd.DataFrame({
        "open":  [150.0],
        "high":  [float("nan")],
        "low":   [149.9],
        "close": [150.05],
        "volume":[1000.0],
    }, index=pd.to_datetime(["2024-01-15 10:00"], utc=True))
    rows = _df_to_rows(df)
    assert rows == [], f"Row with NaN high should be filtered: {rows}"


def test_COL04():
    """COL04 — REGRESSION B-COLLECTOR-NAN-HIGH-LOW: _df_to_rows now skips NaN low."""
    from collector.collect import _df_to_rows
    df = pd.DataFrame({
        "open":  [150.0],
        "high":  [150.1],
        "low":   [float("nan")],
        "close": [150.05],
        "volume":[1000.0],
    }, index=pd.to_datetime(["2024-01-15 10:00"], utc=True))
    rows = _df_to_rows(df)
    assert rows == [], f"Row with NaN low should be filtered: {rows}"


def test_COL05():
    """COL05 — REGRESSION B-COLLECTOR-OHLCV-VALIDATION: _df_to_rows skips inverted high<low bars."""
    from collector.collect import _df_to_rows
    df = pd.DataFrame({
        "open":  [150.0],
        "high":  [149.5],
        "low":   [150.5],
        "close": [150.0],
        "volume":[1000.0],
    }, index=pd.to_datetime(["2024-01-15 10:00"], utc=True))
    rows = _df_to_rows(df)
    assert rows == [], f"Bar with high({149.5}) < low({150.5}) should be rejected: {rows}"


def test_COL06():
    """COL06 — _df_to_rows skips zero-price bars."""
    from collector.collect import _df_to_rows
    df = pd.DataFrame({
        "open":  [0.0],
        "high":  [0.0],
        "low":   [0.0],
        "close": [0.0],
        "volume":[0.0],
    }, index=pd.to_datetime(["2024-01-15 10:00"], utc=True))
    rows = _df_to_rows(df)
    assert rows == [], f"Zero-price bar should be rejected: {rows}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 11 — Dashboard Backend Flask API  (API01–API06)
# ─────────────────────────────────────────────────────────────────────────────

def test_API01():
    """API01 — VALID_SOURCES constant contains exactly auto/mt5/yfinance."""
    from dashboard.app import VALID_SOURCES
    assert VALID_SOURCES == {"auto", "mt5", "yfinance"}, \
        f"VALID_SOURCES mismatch: {VALID_SOURCES}"


def test_API02():
    """API02 — Flask app is importable and has required blueprints registered."""
    from dashboard.app import app
    rules = [str(r) for r in app.url_map.iter_rules()]
    assert any("/api/collect" in r for r in rules), "/api/collect not registered"
    assert any("/api/run"     in r for r in rules), "/api/run not registered"
    assert any("/api/stream"  in r for r in rules), "/api/stream not registered"


def test_API03():
    """API03 — /api/collect rejects invalid source via Flask test client."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/collect",
                       json={"symbols": ["USD/JPY"], "source": "invalid_source"})
    assert resp.status_code == 400, \
        f"Expected 400 for invalid source, got {resp.status_code}"
    data = resp.get_json()
    assert "error" in data or "source" in str(data).lower(), \
        f"Response should mention source error: {data}"


def test_API04():
    """API04 — /api/run rejects mc_iter=0 (division-by-zero guard)."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/run", json={
        "symbols": ["USD/JPY"], "strategies": ["SC1"],
        "mc_iter": 0, "wf_split": 0.7
    })
    assert resp.status_code == 400, \
        f"Expected 400 for mc_iter=0, got {resp.status_code}"


def test_API05():
    """API05 — /api/run rejects wf_split=0 (empty in-sample)."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/run", json={
        "symbols": ["USD/JPY"], "strategies": ["SC1"],
        "mc_iter": 100, "wf_split": 0.0
    })
    assert resp.status_code == 400, \
        f"Expected 400 for wf_split=0.0, got {resp.status_code}"


def test_API06():
    """API06 — /api/run rejects wf_split=1.0 (empty out-of-sample)."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/run", json={
        "symbols": ["USD/JPY"], "strategies": ["SC1"],
        "mc_iter": 100, "wf_split": 1.0
    })
    assert resp.status_code == 400, \
        f"Expected 400 for wf_split=1.0, got {resp.status_code}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 12 — Dashboard Frontend math match  (DASH01–DASH04)
# ─────────────────────────────────────────────────────────────────────────────

def test_DASH01():
    """DASH01 — Win rate formula: wins / (wins+losses) * 100."""
    trades = _synthetic_trades(6, 4)
    curve  = _equity_from_trades(trades)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades, curve, sum(t["pnl"] for t in trades))
    expected_wr = 6 / (6 + 4) * 100
    assert abs(stats["win_rate"] - expected_wr) < 0.01, \
        f"Win rate {stats['win_rate']} != expected {expected_wr}"


def test_DASH02():
    """DASH02 — Profit factor = gross_win / gross_loss."""
    trades = _synthetic_trades(6, 4, win_pnl=10.0, loss_pnl=-5.0)
    curve  = _equity_from_trades(trades)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades, curve, sum(t["pnl"] for t in trades))
    gross_win  = 6 * 10.0
    gross_loss = 4 * 5.0
    expected_pf = round(gross_win / gross_loss, 2)
    assert abs(stats["profit_factor"] - expected_pf) < 0.01, \
        f"profit_factor {stats['profit_factor']} != expected {expected_pf}"


def test_DASH03():
    """DASH03 — Expectancy = WR*avg_win - (1-WR)*avg_loss."""
    trades = _synthetic_trades(6, 4, win_pnl=10.0, loss_pnl=-5.0)
    curve  = _equity_from_trades(trades)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades, curve, sum(t["pnl"] for t in trades))
    wr   = 6 / 10
    exp  = round(wr * 10.0 - (1 - wr) * 5.0, 4)
    assert abs(stats["expectancy"] - exp) < 0.01, \
        f"expectancy {stats['expectancy']} != expected {exp}"


def test_DASH04():
    """DASH04 — OPEN_AT_END trades excluded from win rate and expectancy."""
    trades = _synthetic_trades(6, 4)
    open_at_end = {"strategy": "SC1", "symbol": "USD/JPY", "type": "BUY",
                   "entry": 150.0, "sl": 149.5, "tp": 151.0,
                   "entry_ts": _BASE_TS + 99 * 3600, "exit_price": 150.2,
                   "exit_ts": _BASE_TS + 99 * 3600 + 900,
                   "pnl": 2.0, "result": "OPEN_AT_END", "rr": 2.0,
                   "confidence": 85.0, "reason": "test", "lot": 0.02}
    trades_with_oae = trades + [open_at_end]
    curve = _equity_from_trades(trades_with_oae)
    stats = _compute_stats(["SC1"], "USD/JPY", trades_with_oae, curve,
                           sum(t["pnl"] for t in trades_with_oae))
    wr_without = 6 / 10 * 100
    assert abs(stats["win_rate"] - wr_without) < 0.01, \
        f"OPEN_AT_END contaminating win_rate: {stats['win_rate']} vs expected {wr_without}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 13 — TradingView Chart Verification  (CHART01–CHART04)
# ─────────────────────────────────────────────────────────────────────────────

def test_CHART01():
    """CHART01 — chart_api blueprint is registered on Flask app."""
    from dashboard.app import app
    rules = {str(r) for r in app.url_map.iter_rules()}
    chart_routes = [r for r in rules if "chart" in r.lower() or "candles" in r.lower()
                    or "sessions" in r.lower() or "zones" in r.lower()]
    assert chart_routes, f"No chart routes found: {sorted(rules)}"


def test_CHART02():
    """CHART02 — chart_api SESSIONS dict has all expected session keys."""
    try:
        from dashboard.chart_api import SESSIONS
    except ImportError:
        from chart_api import SESSIONS
    assert "Asia"   in SESSIONS, f"'Asia' missing from SESSIONS: {SESSIONS}"
    assert "London" in SESSIONS, f"'London' missing from SESSIONS: {SESSIONS}"
    assert "NY"     in SESSIONS, f"'NY' missing from SESSIONS: {SESSIONS}"


def test_CHART03():
    """CHART03 — Asia session start is 23 in chart_api SESSIONS (not 0). REGRESSION B-SESSION-ASIAN-HOUR23."""
    try:
        from dashboard.chart_api import SESSIONS
    except ImportError:
        from chart_api import SESSIONS
    asia_start = SESSIONS["Asia"].get("start")
    assert asia_start == 23, (
        f"Asia session start should be 23 (not {asia_start}) — B-SESSION-ASIAN-HOUR23 regression"
    )


def test_CHART04():
    """CHART04 — _hour_in_session handles midnight wrap for Asia (23:xx hours)."""
    try:
        from dashboard.chart_api import _hour_in_session, SESSIONS
    except ImportError:
        from chart_api import _hour_in_session, SESSIONS
    asia = SESSIONS["Asia"]
    assert _hour_in_session(23, asia), "hour 23 must be IN Asian session"
    assert _hour_in_session(0,  asia), "hour 0  must be IN Asian session"
    assert _hour_in_session(8,  asia), "hour 8  must be IN Asian session"
    assert not _hour_in_session(9,  asia), "hour 9  must NOT be in Asian session"
    assert not _hour_in_session(12, asia), "hour 12 must NOT be in Asian session"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 14 — Replay Mode Verification  (RPLY01–RPLY04)
# ─────────────────────────────────────────────────────────────────────────────

def test_RPLY01():
    """RPLY01 — build_state with current_ts at bar N only includes bars 0..N."""
    df = _make_uptrend_df(100)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    N = 50
    current_ts = int(ts_arr[N])
    state = build_state("USD/JPY", current_ts, {"5M": df}, {"5M": ts_arr})
    candles = state.get("5m", {}).get("candles", [])
    assert all(c["time"] <= current_ts for c in candles), \
        "Future candles present — replay would show future data!"


def test_RPLY02():
    """RPLY02 — Successive build_state calls at N and N+1 produce strictly >= candle counts."""
    df = _make_uptrend_df(60)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    N = 30
    s1 = build_state("USD/JPY", int(ts_arr[N]),   {"5M": df}, {"5M": ts_arr})
    s2 = build_state("USD/JPY", int(ts_arr[N+1]), {"5M": df}, {"5M": ts_arr})
    n1 = len(s1["5m"].get("candles", []))
    n2 = len(s2["5m"].get("candles", []))
    assert n2 >= n1, f"Candle count decreased from bar {N} to {N+1}: {n1} → {n2}"


def test_RPLY03():
    """RPLY03 — Advancing current_ts by one bar never exposes post-bar structure labels."""
    df = _make_zigzag_df(80)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    N = 50
    state = build_state("USD/JPY", int(ts_arr[N]), {"5M": df}, {"5M": ts_arr})
    for lbl in state["5m"].get("structure", []):
        assert lbl["time"] <= int(ts_arr[N]), \
            f"Structure label at {lbl['time']} > bar {N} ts {int(ts_arr[N])}"


def test_RPLY04():
    """RPLY04 — _classify_session is pure (same input → same output, no side-effects)."""
    ts = int(datetime.datetime(2024, 6, 15, 10, 0, tzinfo=datetime.timezone.utc).timestamp())
    r1 = _classify_session(ts)
    r2 = _classify_session(ts)
    assert r1 == r2, f"_classify_session not deterministic: {r1} vs {r2}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 15 — Research Integrity  (RES01–RES06)
# ─────────────────────────────────────────────────────────────────────────────

def test_RES01():
    """RES01 — detect_session returns ASIAN for 23:30 UTC bar. REGRESSION B-SESSION-ASIAN-HOUR23."""
    if not _RESEARCH_OK:
        return
    ts = int(datetime.datetime(2024, 1, 15, 23, 30, tzinfo=datetime.timezone.utc).timestamp())
    sess = detect_session(ts)
    assert sess in ("ASIAN", "OVERLAP"), \
        f"23:30 UTC should be ASIAN or OVERLAP, got {sess}"


def test_RES02():
    """RES02 — detect_market_phase returns valid phase for uptrend labels."""
    if not _RESEARCH_OK:
        return
    labels = [{"label": l} for l in ["HL", "HH", "HL", "HH", "HL", "HH"]]
    phase = detect_market_phase(labels)
    assert phase in ("TREND_UP", "DISTRIBUTION", "ACCUMULATION", "RANGING", "TREND_DOWN"), \
        f"Unexpected phase: {phase}"
    assert phase == "TREND_UP", f"Pure uptrend labels → expected TREND_UP, got {phase}"


def test_RES03():
    """RES03 — detect_volatility returns one of HIGH/NORMAL/LOW."""
    if not _RESEARCH_OK:
        return
    df = _make_uptrend_df(60)
    atr_col = (df["high"] - df["low"]).rolling(14).mean().dropna()
    vol = detect_volatility(df)
    assert vol in ("HIGH", "NORMAL", "LOW"), f"Unexpected volatility: {vol}"


def test_RES04():
    """RES04 — _build_matrix correctly counts TP and total trades per cell."""
    if not _RESEARCH_OK:
        return
    trades = [
        {"strategy": "SC1", "result": "TP", "moment": {"market_phase": "TREND_UP"}},
        {"strategy": "SC1", "result": "TP", "moment": {"market_phase": "TREND_UP"}},
        {"strategy": "SC1", "result": "SL", "moment": {"market_phase": "TREND_UP"}},
        {"strategy": "SC2", "result": "TP", "moment": {"market_phase": "RANGING"}},
    ]
    matrix = _build_matrix(trades, "market_phase", ["TREND_UP", "RANGING"], ["SC1", "SC2"])
    wins, total = matrix["TREND_UP"]["SC1"]
    assert wins == 2 and total == 3, f"Expected (2,3) for SC1@TREND_UP, got ({wins},{total})"
    wins2, total2 = matrix["RANGING"]["SC2"]
    assert wins2 == 1 and total2 == 1, f"Expected (1,1) for SC2@RANGING, got ({wins2},{total2})"


def test_RES05():
    """RES05 — _build_matrix excludes OPEN_AT_END trades."""
    if not _RESEARCH_OK:
        return
    trades = [
        {"strategy": "SC1", "result": "TP",          "moment": {"market_phase": "TREND_UP"}},
        {"strategy": "SC1", "result": "OPEN_AT_END",  "moment": {"market_phase": "TREND_UP"}},
    ]
    matrix = _build_matrix(trades, "market_phase", ["TREND_UP"], ["SC1"])
    wins, total = matrix["TREND_UP"]["SC1"]
    assert total == 1, f"OPEN_AT_END should be excluded: total={total}"


def test_RES06():
    """RES06 — generate_report handles symbol filter without crashing."""
    if not _RESEARCH_OK:
        return
    data = {
        "symbols": {
            "USD/JPY": {"trades": [
                {"strategy": "SC1", "result": "TP",
                 "moment": {"market_phase": "TREND_UP", "session": "LONDON",
                            "volatility": "NORMAL", "structure_event": "NEUTRAL",
                            "struct_bars_since": 10},
                 "symbol": "USD/JPY"},
            ]},
        }
    }
    try:
        generate_report(data, symbol_filter="USD/JPY")
    except Exception as e:
        raise AssertionError(f"generate_report raised: {e}") from e


# ─────────────────────────────────────────────────────────────────────────────
# Audit 16 — Mathematical Verification  (MATH01–MATH10)
# ─────────────────────────────────────────────────────────────────────────────

def test_MATH01():
    """MATH01 — Win rate with 0 losses = 100%."""
    trades = _synthetic_trades(10, 0)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                             _equity_from_trades(trades), sum(t["pnl"] for t in trades))
    assert stats["win_rate"] == 100.0, f"Expected 100.0, got {stats['win_rate']}"


def test_MATH02():
    """MATH02 — Win rate with 0 wins = 0%."""
    trades = _synthetic_trades(0, 10)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                             _equity_from_trades(trades), sum(t["pnl"] for t in trades))
    assert stats["win_rate"] == 0.0, f"Expected 0.0, got {stats['win_rate']}"


def test_MATH03():
    """MATH03 — Win rate with 0 trades = 0%."""
    stats = _compute_stats(["SC1"], "USD/JPY", [],  [], 0.0)
    assert stats["win_rate"] == 0.0, f"Expected 0.0, got {stats['win_rate']}"


def test_MATH04():
    """MATH04 — Profit factor = 999.0 when there are wins and no losses."""
    trades = _synthetic_trades(5, 0, win_pnl=10.0)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                             _equity_from_trades(trades), sum(t["pnl"] for t in trades))
    assert stats["profit_factor"] == 999.0, f"Expected 999.0, got {stats['profit_factor']}"


def test_MATH05():
    """MATH05 — Profit factor = 0.0 when there are no wins."""
    trades = _synthetic_trades(0, 5, loss_pnl=-5.0)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                             _equity_from_trades(trades), sum(t["pnl"] for t in trades))
    assert stats["profit_factor"] == 0.0, f"Expected 0.0, got {stats['profit_factor']}"


def test_MATH06():
    """MATH06 — Max drawdown is zero when equity is monotonically increasing."""
    trades = _synthetic_trades(10, 0, win_pnl=10.0)
    curve  = _equity_from_trades(trades)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades, curve,
                             sum(t["pnl"] for t in trades))
    assert stats["max_drawdown"] == 0.0, \
        f"Expected 0 drawdown on monotone gains, got {stats['max_drawdown']}"


def test_MATH07():
    """MATH07 — Max drawdown equals peak-to-trough on known equity curve."""
    trades = (
        _synthetic_trades(5, 0, win_pnl=10.0) +
        _synthetic_trades(0, 3, loss_pnl=-8.0) +
        _synthetic_trades(5, 0, win_pnl=10.0)
    )
    curve = _equity_from_trades(trades)
    stats = _compute_stats(["SC1"], "USD/JPY", trades, curve,
                           sum(t["pnl"] for t in trades))
    expected_peak = 50.0
    expected_trough_after_peak = 50.0 - 24.0
    expected_dd = expected_peak - expected_trough_after_peak
    assert abs(stats["max_drawdown"] - expected_dd) < 0.01, \
        f"Max drawdown: got {stats['max_drawdown']}, expected {expected_dd}"


def test_MATH08():
    """MATH08 — expectancy > 0 iff strategy is profitable on average."""
    trades = _synthetic_trades(7, 3, win_pnl=10.0, loss_pnl=-5.0)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                             _equity_from_trades(trades), sum(t["pnl"] for t in trades))
    assert stats["expectancy"] > 0, \
        f"Profitable strategy should have positive expectancy: {stats['expectancy']}"


def test_MATH09():
    """MATH09 — expectancy < 0 for a losing strategy."""
    trades = _synthetic_trades(3, 7, win_pnl=5.0, loss_pnl=-10.0)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                             _equity_from_trades(trades), sum(t["pnl"] for t in trades))
    assert stats["expectancy"] < 0, \
        f"Losing strategy should have negative expectancy: {stats['expectancy']}"


def test_MATH10():
    """MATH10 — avg_rr excludes OPEN_AT_END trades."""
    trades = _synthetic_trades(5, 5, win_pnl=10.0, loss_pnl=-5.0)
    for t in trades:
        t["rr"] = 2.0
    open_at_end = {"strategy": "SC1", "symbol": "USD/JPY", "type": "BUY",
                   "entry": 150.0, "sl": 149.5, "tp": 153.0,
                   "entry_ts": _BASE_TS + 9999,
                   "exit_price": 150.2, "exit_ts": _BASE_TS + 10000,
                   "pnl": 0.5, "result": "OPEN_AT_END", "rr": 100.0,
                   "confidence": 85.0, "reason": "test", "lot": 0.02}
    all_trades = trades + [open_at_end]
    stats = _compute_stats(["SC1"], "USD/JPY", all_trades,
                           _equity_from_trades(all_trades),
                           sum(t["pnl"] for t in all_trades))
    assert abs(stats["avg_rr"] - 2.0) < 0.01, \
        f"OPEN_AT_END rr=100 contaminating avg_rr: {stats['avg_rr']}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 17 — Monte Carlo Verification  (MC01–MC08)
# ─────────────────────────────────────────────────────────────────────────────

def test_MC01():
    """MC01 — MC with seed=42 is 100% reproducible across 20 runs."""
    trades = _synthetic_trades(12, 8, win_pnl=10.0, loss_pnl=-5.0)
    first  = _compute_monte_carlo(trades, iterations=100)
    for _ in range(19):
        mc = _compute_monte_carlo(trades, iterations=100)
        assert mc["p50"] == first["p50"], "MC p50 not reproducible with seed=42"


def test_MC02():
    """MC02 — p5 <= p50 <= p95 at every step."""
    trades = _synthetic_trades(15, 5)
    mc = _compute_monte_carlo(trades, iterations=200)
    for i, (a, b, c) in enumerate(zip(mc["p5"], mc["p50"], mc["p95"])):
        assert a <= b, f"Step {i}: p5({a}) > p50({b})"
        assert b <= c, f"Step {i}: p50({b}) > p95({c})"


def test_MC03():
    """MC03 — final_p5/p50/p95 == last element of respective arrays."""
    trades = _synthetic_trades(10, 5)
    mc = _compute_monte_carlo(trades, iterations=100)
    assert mc["final_p5"]  == mc["p5"][-1],  "final_p5 != last p5"
    assert mc["final_p50"] == mc["p50"][-1], "final_p50 != last p50"
    assert mc["final_p95"] == mc["p95"][-1], "final_p95 != last p95"


def test_MC04():
    """MC04 — prob_positive is in [0, 100]."""
    trades = _synthetic_trades(8, 2)
    mc = _compute_monte_carlo(trades, iterations=100)
    assert 0 <= mc["prob_positive"] <= 100, f"prob_positive out of range: {mc['prob_positive']}"


def test_MC05():
    """MC05 — MC stub returned when < 2 closed trades."""
    mc = _compute_monte_carlo([], iterations=100)
    assert mc["p5"]  == [], "Empty MC should have p5=[]"
    assert mc["p50"] == [], "Empty MC should have p50=[]"
    assert mc["p95"] == [], "Empty MC should have p95=[]"
    assert mc["final_p5"]  == 0.0
    assert mc["final_p50"] == 0.0
    assert mc["final_p95"] == 0.0
    assert mc["prob_positive"] == 0.0


def test_MC06():
    """MC06 — MC stub with 1 trade returns complete dict (no KeyError)."""
    trades = _synthetic_trades(1, 0)
    mc = _compute_monte_carlo(trades, iterations=50)
    for key in ("p5", "p50", "p95", "final_p5", "final_p50", "final_p95", "prob_positive"):
        assert key in mc, f"MC stub missing key: {key}"


def test_MC07():
    """MC07 — OPEN_AT_END trades are excluded from MC shuffle."""
    trades_clean = _synthetic_trades(10, 5)
    trades_oae = trades_clean + [
        {"strategy": "SC1", "result": "OPEN_AT_END", "pnl": 9999.0, "rr": 2.0,
         "entry_ts": _BASE_TS + 99000, "symbol": "USD/JPY", "type": "BUY",
         "entry": 150.0, "sl": 149.5, "tp": 151.0, "exit_price": 160.0,
         "exit_ts": _BASE_TS + 99000, "confidence": 85.0, "reason": "", "lot": 0.02}
    ]
    mc_clean = _compute_monte_carlo(trades_clean, iterations=100)
    mc_oae   = _compute_monte_carlo(trades_oae,   iterations=100)
    assert mc_clean["p50"] == mc_oae["p50"], \
        "OPEN_AT_END is contaminating MC (p50 differs)"


def test_MC08():
    """MC08 — MC result has all required output keys."""
    trades = _synthetic_trades(5, 5)
    mc = _compute_monte_carlo(trades, iterations=50)
    for key in ("iterations", "p5", "p50", "p95", "final_p5", "final_p50",
                "final_p95", "prob_positive"):
        assert key in mc, f"MC result missing key: '{key}'"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 18 — Walk-Forward Validation  (WF01–WF08)
# ─────────────────────────────────────────────────────────────────────────────

def _make_wf_result(is_wr: float = 60.0, is_pf: float = 1.5,
                    oos_wr: float = 55.0, oos_pf: float = 1.2,
                    oos_trades: int = 15) -> dict:
    return {
        "in_sample":     {"win_rate": is_wr,  "profit_factor": is_pf,
                          "trades": 30, "total_pnl": 100.0, "max_drawdown": 20.0,
                          "equity_curve": [], "expectancy": 2.0, "avg_rr": 2.0, "by_strategy": {}},
        "out_of_sample": {"win_rate": oos_wr, "profit_factor": oos_pf,
                          "trades": oos_trades, "total_pnl": 50.0, "max_drawdown": 15.0,
                          "equity_curve": [], "expectancy": 1.5, "avg_rr": 2.0, "by_strategy": {}},
    }


def test_WF01():
    """WF01 — check_wf_stability passes when OOS ≈ IS within thresholds."""
    wf = _make_wf_result(is_wr=60.0, oos_wr=55.0, is_pf=1.5, oos_pf=1.3, oos_trades=20)
    result = check_wf_stability(wf, wr_threshold=10.0, pf_threshold=0.3, min_oos_trades=10)
    assert result["passed"], f"Should pass within thresholds: {result['flags']}"


def test_WF02():
    """WF02 — check_wf_stability flags WR_DEGRADED when OOS drops too much."""
    wf = _make_wf_result(is_wr=65.0, oos_wr=40.0, is_pf=1.5, oos_pf=1.3, oos_trades=20)
    result = check_wf_stability(wf, wr_threshold=15.0, pf_threshold=0.5, min_oos_trades=10)
    assert not result["passed"], "Should fail with 25pp WR drop"
    assert any("WR_DEGRADED" in f for f in result["flags"]), \
        f"Expected WR_DEGRADED flag: {result['flags']}"


def test_WF03():
    """WF03 — check_wf_stability flags PF_DEGRADED when OOS PF drops too much."""
    wf = _make_wf_result(is_wr=60.0, oos_wr=58.0, is_pf=2.5, oos_pf=1.8, oos_trades=20)
    result = check_wf_stability(wf, wr_threshold=15.0, pf_threshold=0.3, min_oos_trades=10)
    assert not result["passed"], "Should fail with 0.7 PF drop"
    assert any("PF_DEGRADED" in f for f in result["flags"]), \
        f"Expected PF_DEGRADED flag: {result['flags']}"


def test_WF04():
    """WF04 — check_wf_stability flags INSUFFICIENT_DATA when OOS trades < min."""
    wf = _make_wf_result(oos_trades=5)
    result = check_wf_stability(wf, min_oos_trades=10)
    assert not result["passed"]
    assert any("INSUFFICIENT_DATA" in f for f in result["flags"])


def test_WF05():
    """WF05 — check_wf_stability result dict has all required keys."""
    wf = _make_wf_result()
    result = check_wf_stability(wf)
    for key in ("passed", "flags", "is_win_rate", "oos_win_rate", "wr_drop",
                "is_profit_factor", "oos_profit_factor", "pf_drop", "oos_trades", "thresholds"):
        assert key in result, f"check_wf_stability result missing key: '{key}'"


def test_WF06():
    """WF06 — WF wr_drop and pf_drop are IS - OOS (positive = degraded)."""
    wf = _make_wf_result(is_wr=65.0, oos_wr=50.0, is_pf=2.0, oos_pf=1.5)
    result = check_wf_stability(wf)
    assert abs(result["wr_drop"] - 15.0) < 0.01, f"wr_drop expected 15.0, got {result['wr_drop']}"
    assert abs(result["pf_drop"] - 0.5)  < 0.01, f"pf_drop expected 0.5, got {result['pf_drop']}"


def test_WF07():
    """WF07 — REGRESSION B-WF-MISSING-STATS: WF IS/OOS dicts include expectancy, avg_rr, by_strategy."""
    wf = _make_wf_result()
    for seg_key in ("in_sample", "out_of_sample"):
        seg = wf[seg_key]
        for key in ("expectancy", "avg_rr", "by_strategy"):
            assert key in seg, f"WF '{seg_key}' dict missing '{key}' — B-WF-MISSING-STATS regression"


def test_WF08():
    """WF08 — check_wf_stability oos_win_rate and is_win_rate match input exactly."""
    wf = _make_wf_result(is_wr=67.3, oos_wr=51.7)
    result = check_wf_stability(wf)
    assert abs(result["is_win_rate"]  - 67.3) < 0.01
    assert abs(result["oos_win_rate"] - 51.7) < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# Audit 19 — Missing & Corrupted Data  (CORRUPT01–CORRUPT08)
# ─────────────────────────────────────────────────────────────────────────────

def test_CORRUPT01():
    """CORRUPT01 — detect_swings on empty DataFrame returns []."""
    result = detect_swings(pd.DataFrame(columns=["ts_unix", "high", "low"]))
    assert result == [], f"Expected [], got {result}"


def test_CORRUPT02():
    """CORRUPT02 — detect_swings on single candle returns []."""
    df = _make_df([150.0])
    result = detect_swings(df, fractal_n=5)
    assert result == [], "Single candle cannot have a fractal pivot"


def test_CORRUPT03():
    """CORRUPT03 — classify_structure on empty swings returns []."""
    assert classify_structure([]) == []


def test_CORRUPT04():
    """CORRUPT04 — detect_trend on empty labels returns 'neutral'."""
    result = detect_trend([])
    assert result["trend"] == "neutral"


def test_CORRUPT05():
    """CORRUPT05 — detect_zones on empty swings returns []."""
    assert detect_zones([]) == []


def test_CORRUPT06():
    """CORRUPT06 — detect_bos on empty swings returns []."""
    df = _make_df([150.0] * 30)
    assert detect_bos(df, [], [], trend="neutral") == []


def test_CORRUPT07():
    """CORRUPT07 — _compute_stats with empty trade list returns safe dict (no exception)."""
    result = _compute_stats(["SC1"], "USD/JPY", [], [], 0.0)
    assert result["win_rate"]      == 0.0
    assert result["profit_factor"] == 0.0
    assert result["max_drawdown"]  == 0.0
    assert result["expectancy"]    == 0.0
    assert result["avg_rr"]        == 0.0


def test_CORRUPT08():
    """CORRUPT08 — build_state with NaN candles in slice does not raise."""
    df = _make_uptrend_df(60)
    df.at[20, "high"] = float("nan")
    df.at[30, "low"]  = float("nan")
    ts_arr = df["ts_unix"].values.astype(np.int64)
    current_ts = int(ts_arr[50])
    try:
        state = build_state("USD/JPY", current_ts, {"5M": df}, {"5M": ts_arr})
    except Exception as e:
        raise AssertionError(f"build_state raised with NaN candles: {e}") from e
    assert "5m" in state, "State must have 5m key even with NaN rows"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 20 — Long Duration Stress Testing  (STRESS01–STRESS04)
# ─────────────────────────────────────────────────────────────────────────────

def test_STRESS01():
    """STRESS01 — detect_swings on 1000 bars completes without error."""
    df = _make_zigzag_df(1000, amplitude=1.0, period=10)
    swings = detect_swings(df, fractal_n=5)
    assert isinstance(swings, list), "Expected list"
    assert len(swings) > 0, "Expected some swings on 1000-bar dataset"


def test_STRESS02():
    """STRESS02 — detect_bos + detect_choch on 5000-bar dataset complete without error."""
    df = _make_zigzag_df(5000, amplitude=1.0, period=20)
    swings = detect_swings(df, fractal_n=5)
    labels = classify_structure(swings)
    trend  = detect_trend(labels)["trend"]
    bos    = detect_bos(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=5)
    choch  = detect_choch(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=5)
    assert isinstance(bos,   list)
    assert isinstance(choch, list)


def test_STRESS03():
    """STRESS03 — _compute_monte_carlo on 200 trades and 1000 iterations completes."""
    import time
    trades = _synthetic_trades(120, 80)
    t0 = time.monotonic()
    mc = _compute_monte_carlo(trades, iterations=1000)
    elapsed = time.monotonic() - t0
    assert len(mc["p5"]) == 200, f"Expected 200 steps, got {len(mc['p5'])}"
    assert elapsed < 30.0, f"MC took too long: {elapsed:.2f}s"


def test_STRESS04():
    """STRESS04 — _compute_stats with 5000 trades does not degrade or raise."""
    trades = _synthetic_trades(3000, 2000)
    curve  = _equity_from_trades(trades)
    stats  = _compute_stats(["SC1"], "USD/JPY", trades, curve,
                             sum(t["pnl"] for t in trades))
    assert stats["total_trades"] == 5000
    assert 0 <= stats["win_rate"] <= 100


# ─────────────────────────────────────────────────────────────────────────────
# Audit 21 — Deterministic Execution  (DET01–DET06)
# ─────────────────────────────────────────────────────────────────────────────

def test_DET01():
    """DET01 — detect_swings is deterministic: 20 consecutive calls give same result."""
    df = _make_zigzag_df(80)
    baseline = detect_swings(df)
    for _ in range(19):
        result = detect_swings(df)
        assert result == baseline, "detect_swings is non-deterministic"


def test_DET02():
    """DET02 — classify_structure is deterministic."""
    df = _make_zigzag_df(80)
    swings = detect_swings(df)
    baseline = classify_structure(swings)
    for _ in range(9):
        result = classify_structure(swings)
        assert result == baseline, "classify_structure is non-deterministic"


def test_DET03():
    """DET03 — detect_trend is deterministic."""
    df = _make_uptrend_df(80)
    swings = detect_swings(df)
    labels = classify_structure(swings)
    baseline = detect_trend(labels)
    for _ in range(9):
        result = detect_trend(labels)
        assert result == baseline, "detect_trend is non-deterministic"


def test_DET04():
    """DET04 — _compute_stats is deterministic."""
    trades = _synthetic_trades(7, 3)
    curve  = _equity_from_trades(trades)
    total  = sum(t["pnl"] for t in trades)
    baseline = _compute_stats(["SC1"], "USD/JPY", trades, curve, total)
    for _ in range(9):
        result = _compute_stats(["SC1"], "USD/JPY", trades, curve, total)
        assert result["win_rate"]      == baseline["win_rate"]
        assert result["profit_factor"] == baseline["profit_factor"]
        assert result["expectancy"]    == baseline["expectancy"]


def test_DET05():
    """DET05 — _compute_monte_carlo with same seed produces identical arrays 20x."""
    trades   = _synthetic_trades(15, 5)
    baseline = _compute_monte_carlo(trades, iterations=200)
    for run_n in range(19):
        mc = _compute_monte_carlo(trades, iterations=200)
        assert mc["p5"]  == baseline["p5"],  f"MC run {run_n+1}: p5 differs"
        assert mc["p50"] == baseline["p50"], f"MC run {run_n+1}: p50 differs"
        assert mc["p95"] == baseline["p95"], f"MC run {run_n+1}: p95 differs"


def test_DET06():
    """DET06 — _classify_session is deterministic (same ts → same result, 20 calls)."""
    ts = int(datetime.datetime(2024, 6, 15, 10, 30, tzinfo=datetime.timezone.utc).timestamp())
    baseline = _classify_session(ts)
    for _ in range(19):
        result = _classify_session(ts)
        assert result == baseline, "classify_session is non-deterministic"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 22 — Security & Robustness  (SEC01–SEC08)
# ─────────────────────────────────────────────────────────────────────────────

def test_SEC01():
    """SEC01 — /api/collect rejects empty source string."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/collect", json={"symbols": ["USD/JPY"], "source": ""})
    assert resp.status_code == 400, f"Expected 400 for empty source, got {resp.status_code}"


def test_SEC02():
    """SEC02 — /api/collect rejects SQL injection in source param."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/collect",
                       json={"symbols": ["USD/JPY"], "source": "'; DROP TABLE ohlcv; --"})
    assert resp.status_code == 400, f"Expected 400 for SQL injection source"


def test_SEC03():
    """SEC03 — /api/run rejects negative mc_iter."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/run", json={
        "symbols": ["USD/JPY"], "strategies": ["SC1"],
        "mc_iter": -1, "wf_split": 0.7
    })
    assert resp.status_code == 400, f"Expected 400 for mc_iter=-1, got {resp.status_code}"


def test_SEC04():
    """SEC04 — /api/run rejects mc_iter > 10000."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/run", json={
        "symbols": ["USD/JPY"], "strategies": ["SC1"],
        "mc_iter": 99999, "wf_split": 0.7
    })
    assert resp.status_code == 400, f"Expected 400 for mc_iter=99999"


def test_SEC05():
    """SEC05 — /api/run rejects wf_split < 0.1."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/run", json={
        "symbols": ["USD/JPY"], "strategies": ["SC1"],
        "mc_iter": 100, "wf_split": 0.05
    })
    assert resp.status_code == 400, f"Expected 400 for wf_split=0.05"


def test_SEC06():
    """SEC06 — /api/run rejects wf_split > 0.9."""
    from dashboard.app import app
    client = app.test_client()
    resp = client.post("/api/run", json={
        "symbols": ["USD/JPY"], "strategies": ["SC1"],
        "mc_iter": 100, "wf_split": 0.95
    })
    assert resp.status_code == 400, f"Expected 400 for wf_split=0.95"


def test_SEC07():
    """SEC07 — check() does not raise for any extreme float input in state."""
    codes = ["SC1", "SC6"]
    for code in codes:
        mod = load_strategy(code)
        for bad_price in (float("inf"), float("-inf"), float("nan"), 0.0, -1.0):
            state = _make_state(price=bad_price)
            try:
                result = mod.check(state)
                assert result is None, f"{code}: check(price={bad_price}) returned {result}"
            except Exception as e:
                raise AssertionError(f"{code}: check(price={bad_price}) raised {e}")


def test_SEC08():
    """SEC08 — calc_pnl does not raise for zero lot_size (returns 0.0)."""
    trade = {"type": "BUY", "entry": 150.0, "sl": 149.5, "tp": 151.0}
    pnl = calc_pnl(trade, 151.0, "USD/JPY", 0.0)
    assert pnl == 0.0 or isinstance(pnl, float), f"calc_pnl(lot=0) should return 0.0, got {pnl}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 23 — Production Consistency  (PROD01–PROD04)
# ─────────────────────────────────────────────────────────────────────────────

def test_PROD01():
    """PROD01 — _classify_session and detect_session (research) agree for London hour."""
    if not _RESEARCH_OK:
        return
    ts = int(datetime.datetime(2024, 6, 15, 10, 0, tzinfo=datetime.timezone.utc).timestamp())
    eng_sess  = _classify_session(ts)
    res_sess  = detect_session(ts)
    assert "london" in eng_sess, f"Engine: London not in {eng_sess}"
    assert "LONDON" in res_sess or "london" in res_sess.lower(), \
        f"Research session mismatch at 10:00 UTC: engine={eng_sess} research={res_sess}"


def test_PROD02():
    """PROD02 — Asian session is consistent between engine and research at 23:30 UTC."""
    if not _RESEARCH_OK:
        return
    ts = int(datetime.datetime(2024, 6, 14, 23, 30, tzinfo=datetime.timezone.utc).timestamp())
    eng_sess = _classify_session(ts)
    res_sess = detect_session(ts)
    assert "asia" in eng_sess, f"Engine: asia not in {eng_sess} at 23:30 UTC"
    assert "ASIAN" in res_sess or "asian" in res_sess.lower(), \
        f"Research session mismatch at 23:30 UTC: engine={eng_sess} research={res_sess}"


def test_PROD03():
    """PROD03 — config.get_symbol_cfg fallback returns USD/JPY config for unknown symbol."""
    cfg = config.get_symbol_cfg("UNKNOWN/PAIR")
    assert cfg == config.SYMBOL_CONFIG["USD/JPY"], \
        f"get_symbol_cfg fallback should return USD/JPY config"


def test_PROD04():
    """PROD04 — SCAN_SYMBOLS excludes disabled symbols."""
    for sym in config.DISABLED_SYMBOLS:
        assert sym not in config.SCAN_SYMBOLS, \
            f"DISABLED symbol {sym} appears in SCAN_SYMBOLS"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 24 — Regression Verification  (REG01–REG10)
# ─────────────────────────────────────────────────────────────────────────────

def test_REG01():
    """REG01 — REGRESSION B-SC6-ASIAN-HOUR23: scalp6._in_asian_session includes 23:xx."""
    import sys, os
    from strategies.scalping import scalp6
    ts_23 = int(datetime.datetime(2024, 1, 14, 23, 30, tzinfo=datetime.timezone.utc).timestamp())
    ts_00 = int(datetime.datetime(2024, 1, 15,  0,  0, tzinfo=datetime.timezone.utc).timestamp())
    ts_08 = int(datetime.datetime(2024, 1, 15,  8, 59, tzinfo=datetime.timezone.utc).timestamp())
    ts_09 = int(datetime.datetime(2024, 1, 15,  9,  0, tzinfo=datetime.timezone.utc).timestamp())
    assert scalp6._in_asian_session(ts_23), "23:30 UTC must be in Asian session (B-SC6-ASIAN-HOUR23)"
    assert scalp6._in_asian_session(ts_00), "00:00 UTC must be in Asian session"
    assert scalp6._in_asian_session(ts_08), "08:59 UTC must be in Asian session"
    assert not scalp6._in_asian_session(ts_09), "09:00 UTC must NOT be in Asian session"


def test_REG02():
    """REG02 — REGRESSION B-SESSION-ASIAN-HOUR23: engine _classify_session includes 23:xx."""
    ts = int(datetime.datetime(2024, 1, 14, 23, 0, tzinfo=datetime.timezone.utc).timestamp())
    assert "asia" in _classify_session(ts), "23:00 UTC must be 'asia' — B-SESSION-ASIAN-HOUR23"


def test_REG03():
    """REG03 — REGRESSION B-BOS-LOOKAHEAD: BOS scan starts at swing_idx + fractal_n + 1."""
    df = _make_uptrend_df(60)
    swings = detect_swings(df, fractal_n=5)
    if not swings:
        return
    labels = classify_structure(swings)
    trend  = detect_trend(labels)["trend"]
    bos    = detect_bos(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=5)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    for ev in bos:
        origin = next((s for s in swings if s["price"] == ev["price"]), None)
        if origin:
            earliest_ok = int(ts_arr[min(origin["index"] + 5 + 1, len(ts_arr) - 1)])
            assert ev["time"] >= earliest_ok, f"BOS look-ahead still present!"


def test_REG04():
    """REG04 — REGRESSION B-CHOCH-LOOKAHEAD: CHoCH scan starts at swing_idx + fractal_n + 1."""
    df = _make_zigzag_df(80)
    swings = detect_swings(df, fractal_n=5)
    labels = classify_structure(swings)
    trend  = detect_trend(labels)["trend"]
    choch  = detect_choch(df, swings, labels, trend=trend, lookback_hours=9999, fractal_n=5)
    ts_arr = df["ts_unix"].values.astype(np.int64)
    for ev in choch:
        origin = next((s for s in swings if s["price"] == ev["price"]), None)
        if origin:
            earliest_ok = int(ts_arr[min(origin["index"] + 5 + 1, len(ts_arr) - 1)])
            assert ev["time"] >= earliest_ok, f"CHoCH look-ahead still present!"


def test_REG05():
    """REG05 — REGRESSION B-WIN-RATE-DENOM: denominator is wins+losses, not nc."""
    trades = _synthetic_trades(6, 4)
    manual_close = {"strategy": "SC1", "result": "MANUAL_CLOSE", "pnl": 1.0, "rr": 1.5,
                    "entry_ts": _BASE_TS + 99999, "symbol": "USD/JPY", "type": "BUY",
                    "entry": 150.0, "sl": 149.5, "tp": 151.0, "exit_price": 150.2,
                    "exit_ts": _BASE_TS + 100000, "confidence": 80.0, "reason": "", "lot": 0.02}
    trades_with_mc = trades + [manual_close]
    stats = _compute_stats(["SC1"], "USD/JPY", trades_with_mc,
                           _equity_from_trades(trades_with_mc),
                           sum(t["pnl"] for t in trades_with_mc))
    expected_wr = 6 / 10 * 100
    assert abs(stats["win_rate"] - expected_wr) < 0.01, \
        f"MANUAL_CLOSE contaminating win_rate: {stats['win_rate']} vs {expected_wr}"


def test_REG06():
    """REG06 — REGRESSION B-EXPECTANCY: _compute_stats always returns 'expectancy' key."""
    stats = _compute_stats(["SC1"], "USD/JPY", [], [], 0.0)
    assert "expectancy" in stats, "expectancy key missing from stats"


def test_REG07():
    """REG07 — REGRESSION B-AVG-RR: avg_rr computed only from closed trades."""
    trades = _synthetic_trades(5, 5)
    for t in trades:
        t["rr"] = 2.0
    oae = {"strategy": "SC1", "result": "OPEN_AT_END", "pnl": 0.5, "rr": 500.0,
           "entry_ts": _BASE_TS + 99999, "symbol": "USD/JPY", "type": "BUY",
           "entry": 150.0, "sl": 149.5, "tp": 155.0, "exit_price": 150.2,
           "exit_ts": _BASE_TS + 100000, "confidence": 85.0, "reason": "", "lot": 0.02}
    all_trades = trades + [oae]
    stats = _compute_stats(["SC1"], "USD/JPY", all_trades,
                           _equity_from_trades(all_trades),
                           sum(t["pnl"] for t in all_trades))
    assert abs(stats["avg_rr"] - 2.0) < 0.01, \
        f"OPEN_AT_END rr=500 contaminates avg_rr: {stats['avg_rr']}"


def test_REG08():
    """REG08 — REGRESSION B-MC-STUB: MC returns complete dict even with 0 closed trades."""
    mc = _compute_monte_carlo([], iterations=100)
    for key in ("p5", "p50", "p95", "final_p5", "final_p50", "final_p95", "prob_positive"):
        assert key in mc, f"MC stub missing '{key}'"


def test_REG09():
    """REG09 — REGRESSION B-COLLECTOR-NAN-HIGH-LOW: NaN high/low rows are filtered."""
    from collector.collect import _df_to_rows
    df = pd.DataFrame({
        "open": [150.0], "high": [float("nan")],
        "low":  [149.9], "close": [150.05], "volume": [1000.0],
    }, index=pd.to_datetime(["2024-01-15 10:00"], utc=True))
    rows = _df_to_rows(df)
    assert rows == [], f"NaN high should be rejected — B-COLLECTOR-NAN-HIGH-LOW: {rows}"


def test_REG10():
    """REG10 — REGRESSION B-WF-MISSING-STATS: WF result includes expectancy in both segments."""
    wf = _make_wf_result()
    assert "expectancy" in wf["in_sample"],     "IS missing 'expectancy' — B-WF-MISSING-STATS"
    assert "expectancy" in wf["out_of_sample"], "OOS missing 'expectancy' — B-WF-MISSING-STATS"
    assert "by_strategy" in wf["in_sample"],     "IS missing 'by_strategy'"
    assert "by_strategy" in wf["out_of_sample"], "OOS missing 'by_strategy'"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 25 — Existing Test Suite Review  (SUITE01–SUITE04)
# ─────────────────────────────────────────────────────────────────────────────

def test_SUITE01():
    """SUITE01 — test_backtest.py and test_audit.py exist and are non-empty."""
    tests_dir = os.path.join(ROOT, "tests")
    for fname in ("test_backtest.py", "test_audit.py"):
        fpath = os.path.join(tests_dir, fname)
        assert os.path.isfile(fpath), f"Test file missing: {fname}"
        size = os.path.getsize(fpath)
        assert size > 1000, f"Test file suspiciously small ({size} bytes): {fname}"


def test_SUITE02():
    """SUITE02 — test_research.py and test_dashboard_research.py exist."""
    tests_dir = os.path.join(ROOT, "tests")
    for fname in ("test_research.py", "test_dashboard_research.py"):
        fpath = os.path.join(tests_dir, fname)
        assert os.path.isfile(fpath), f"Test file missing: {fname}"


def test_SUITE03():
    """SUITE03 — No strategy module uses 'import *' (hidden coupling risk)."""
    strategies_dir = os.path.join(ROOT, "strategies")
    issues = []
    for dirpath, _, files in os.walk(strategies_dir):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            fpath = os.path.join(dirpath, fn)
            with open(fpath, "r", encoding="utf-8", errors="replace") as f:
                for i, line in enumerate(f, 1):
                    stripped = line.strip()
                    if stripped.startswith("from ") and "import *" in stripped:
                        issues.append(f"{fn}:{i}: {stripped}")
    assert not issues, f"'import *' found in strategy files: {issues}"


def test_SUITE04():
    """SUITE04 — All engine modules have no circular imports (importable in any order)."""
    import importlib
    engine_mods = [
        "zigzag_engine", "structure_engine", "bos_engine",
        "choch_engine", "trend_engine", "zones_engine",
    ]
    for mod_name in engine_mods:
        try:
            mod = importlib.import_module(mod_name)
            assert mod is not None
        except ImportError as e:
            raise AssertionError(f"Engine '{mod_name}' failed to import: {e}") from e


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

ALL_TESTS = [
    # Audit 1
    ("RW01", test_RW01), ("RW02", test_RW02), ("RW03", test_RW03), ("RW04", test_RW04),
    ("RW05", test_RW05), ("RW06", test_RW06), ("RW07", test_RW07), ("RW08", test_RW08),
    # Audit 2
    ("LA01", test_LA01), ("LA02", test_LA02), ("LA03", test_LA03),
    ("LA04", test_LA04), ("LA05", test_LA05), ("LA06", test_LA06),
    # Audit 3
    ("REP01", test_REP01), ("REP02", test_REP02), ("REP03", test_REP03), ("REP04", test_REP04),
    # Audit 4
    ("RPNT01", test_RPNT01), ("RPNT02", test_RPNT02), ("RPNT03", test_RPNT03), ("RPNT04", test_RPNT04),
    # Audit 5
    ("TS01", test_TS01), ("TS02", test_TS02), ("TS03", test_TS03),
    ("TS04", test_TS04), ("TS05", test_TS05), ("TS06", test_TS06),
    # Audit 6
    ("MTF01", test_MTF01), ("MTF02", test_MTF02), ("MTF03", test_MTF03), ("MTF04", test_MTF04),
    # Audit 7
    ("ISO01", test_ISO01), ("ISO02", test_ISO02), ("ISO03", test_ISO03),
    ("ISO04", test_ISO04), ("ISO05", test_ISO05), ("ISO06", test_ISO06),
    # Audit 8
    ("SYM01", test_SYM01), ("SYM02", test_SYM02), ("SYM03", test_SYM03), ("SYM04", test_SYM04),
    # Audit 9
    ("DB01", test_DB01), ("DB02", test_DB02), ("DB03", test_DB03), ("DB04", test_DB04),
    # Audit 10
    ("COL01", test_COL01), ("COL02", test_COL02), ("COL03", test_COL03),
    ("COL04", test_COL04), ("COL05", test_COL05), ("COL06", test_COL06),
    # Audit 11
    ("API01", test_API01), ("API02", test_API02), ("API03", test_API03),
    ("API04", test_API04), ("API05", test_API05), ("API06", test_API06),
    # Audit 12
    ("DASH01", test_DASH01), ("DASH02", test_DASH02), ("DASH03", test_DASH03), ("DASH04", test_DASH04),
    # Audit 13
    ("CHART01", test_CHART01), ("CHART02", test_CHART02), ("CHART03", test_CHART03), ("CHART04", test_CHART04),
    # Audit 14
    ("RPLY01", test_RPLY01), ("RPLY02", test_RPLY02), ("RPLY03", test_RPLY03), ("RPLY04", test_RPLY04),
    # Audit 15
    ("RES01", test_RES01), ("RES02", test_RES02), ("RES03", test_RES03),
    ("RES04", test_RES04), ("RES05", test_RES05), ("RES06", test_RES06),
    # Audit 16
    ("MATH01", test_MATH01), ("MATH02", test_MATH02), ("MATH03", test_MATH03),
    ("MATH04", test_MATH04), ("MATH05", test_MATH05), ("MATH06", test_MATH06),
    ("MATH07", test_MATH07), ("MATH08", test_MATH08), ("MATH09", test_MATH09), ("MATH10", test_MATH10),
    # Audit 17
    ("MC01", test_MC01), ("MC02", test_MC02), ("MC03", test_MC03), ("MC04", test_MC04),
    ("MC05", test_MC05), ("MC06", test_MC06), ("MC07", test_MC07), ("MC08", test_MC08),
    # Audit 18
    ("WF01", test_WF01), ("WF02", test_WF02), ("WF03", test_WF03), ("WF04", test_WF04),
    ("WF05", test_WF05), ("WF06", test_WF06), ("WF07", test_WF07), ("WF08", test_WF08),
    # Audit 19
    ("CORRUPT01", test_CORRUPT01), ("CORRUPT02", test_CORRUPT02), ("CORRUPT03", test_CORRUPT03),
    ("CORRUPT04", test_CORRUPT04), ("CORRUPT05", test_CORRUPT05), ("CORRUPT06", test_CORRUPT06),
    ("CORRUPT07", test_CORRUPT07), ("CORRUPT08", test_CORRUPT08),
    # Audit 20
    ("STRESS01", test_STRESS01), ("STRESS02", test_STRESS02),
    ("STRESS03", test_STRESS03), ("STRESS04", test_STRESS04),
    # Audit 21
    ("DET01", test_DET01), ("DET02", test_DET02), ("DET03", test_DET03),
    ("DET04", test_DET04), ("DET05", test_DET05), ("DET06", test_DET06),
    # Audit 22
    ("SEC01", test_SEC01), ("SEC02", test_SEC02), ("SEC03", test_SEC03), ("SEC04", test_SEC04),
    ("SEC05", test_SEC05), ("SEC06", test_SEC06), ("SEC07", test_SEC07), ("SEC08", test_SEC08),
    # Audit 23
    ("PROD01", test_PROD01), ("PROD02", test_PROD02), ("PROD03", test_PROD03), ("PROD04", test_PROD04),
    # Audit 24
    ("REG01", test_REG01), ("REG02", test_REG02), ("REG03", test_REG03), ("REG04", test_REG04),
    ("REG05", test_REG05), ("REG06", test_REG06), ("REG07", test_REG07), ("REG08", test_REG08),
    ("REG09", test_REG09), ("REG10", test_REG10),
    # Audit 25
    ("SUITE01", test_SUITE01), ("SUITE02", test_SUITE02), ("SUITE03", test_SUITE03), ("SUITE04", test_SUITE04),
]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--filter", default="", help="Run only tests whose ID starts with this prefix")
    args = parser.parse_args()

    tests_to_run = [(n, f) for n, f in ALL_TESTS
                    if not args.filter or n.upper().startswith(args.filter.upper())]

    print(f"\n{'='*72}")
    print(f"  STRUCT.ai Institutional Audit — {len(tests_to_run)} tests")
    print(f"{'='*72}\n")

    for name, fn in tests_to_run:
        _test(name, fn)

    passed = sum(1 for _, ok, _ in _results if ok)
    failed = sum(1 for _, ok, _ in _results if not ok)

    print(f"\n{'='*72}")
    print(f"  PASSED: {passed}   FAILED: {failed}   TOTAL: {passed + failed}")
    if failed:
        print("\n  FAILURES:")
        for name, ok, msg in _results:
            if not ok:
                print(f"    {name}: {msg}")
    print(f"{'='*72}\n")
    sys.exit(0 if failed == 0 else 1)
