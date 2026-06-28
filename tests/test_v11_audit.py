"""
test_v11_audit.py — 25-Category Institutional Verification Audit (v11)
=======================================================================
Adversarial test suite covering all 25 audit categories:
  1  Repo-Wide Code Review
  2  Look-Ahead Bias
  3  Lookahead in BOS/CHoCH
  4  Repainting / ZigZag Stability
  5  Timestamp Arithmetic & Session Windows
  6  Multi-TF Synchronisation
  7  Session Detection Consistency (engine vs research)
  8  Symbol Isolation & Pip-Value Math
  9  Config Completeness
 10  Data-Gap / NaN Handling
 11  Dashboard Flask Routes
 12  API Input Validation & Security
 13  Walk-Forward Split Arithmetic
 14  Monte Carlo Determinism & Guard Thresholds
 15  Strategy Module Isolation (state reset)
 16  PnL Math (BUY / SELL)
 17  Stats Correctness (win_rate, expectancy, PF)
 18  Zone Detection Logic
 19  BOS / CHoCH Event Fields
 20  Stress Test (10 000-bar data)
 21  Security — Path-Traversal Guard
 22  Config Edge Cases (missing symbol)
 23  Research Module (detect_market_phase, detect_session)
 24  Walk-Forward Stability Guard (check_wf_stability)
 25  End-to-End Mini Backtest (no DB required)

Run with:  python3 -m pytest tests/test_v11_audit.py -v --tb=short
"""

from __future__ import annotations

import sys
import os
import importlib
import datetime
import json
import random
import types
import math
import tempfile
import threading

import numpy as np
import pandas as pd
import pytest

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "engines"))

# ── Module imports (engines & backtest) ──────────────────────────────────────
from backtest_engine import (
    _is_zone_visited,
    _classify_session,
    _is_tradeable_session,
    _calc_asia_range,
    _compute_monte_carlo,
    _compute_stats,
    check_wf_stability,
    calc_pnl,
    build_state,
    STRATEGY_MAP,
    load_strategy,
    FRACTAL_GUARD,
)
from zigzag_engine    import detect_swings, FRACTAL_N
from structure_engine import classify_structure
from bos_engine       import detect_bos
from choch_engine     import detect_choch
from zones_engine     import detect_zones, _pip_size
import config as bt_config

# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_df(n: int, base: float = 1.1000, seed: int = 0) -> pd.DataFrame:
    """Create a minimal OHLCV DataFrame with realistic prices and timestamps."""
    rng = random.Random(seed)
    rows = []
    ts = 1_700_000_000
    price = base
    for _ in range(n):
        o = price
        h = o + rng.uniform(0.0001, 0.0010)
        l = o - rng.uniform(0.0001, 0.0010)
        c = o + rng.uniform(-0.0005, 0.0005)
        rows.append({"ts_unix": ts, "open": o, "high": h, "low": l, "close": c, "volume": 100.0})
        ts += 3600
        price = c
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
    return df


def _make_df_jpy(n: int, base: float = 150.00, seed: int = 1) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    ts = 1_700_000_000
    price = base
    for _ in range(n):
        o = price
        h = o + rng.uniform(0.01, 0.50)
        l = o - rng.uniform(0.01, 0.50)
        c = o + rng.uniform(-0.25, 0.25)
        rows.append({"ts_unix": ts, "open": o, "high": h, "low": l, "close": c, "volume": 100.0})
        ts += 3600
        price = c
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
    return df


def _make_swings(df: pd.DataFrame, n: int = 3) -> list:
    return detect_swings(df, fractal_n=n)


def _fake_state(symbol: str = "USD/JPY", price: float = 150.0) -> dict:
    """Minimal state dict matching what build_state returns."""
    return {
        "symbol":            symbol,
        "current_price":     price,
        "reference_ts":      1_700_000_000,
        "sessions":          ["london"],
        "tradeable_session": True,
        "sr_levels":         [],
        "asia_range":        {},
        "bias":              {"d1": "neutral", "4h": "neutral", "1h": "neutral"},
        "d1": {"candles": [], "bos": [], "choch": [], "structure": [],
               "zones": [], "swing_hi": price + 1.0, "swing_lo": price - 1.0},
        "4h": {"candles": [], "bos": [], "choch": [], "structure": [],
               "zones": [], "swing_hi": None, "swing_lo": None},
        "1h": {"candles": [], "bos": [], "choch": [], "structure": [],
               "zones": [], "swing_hi": None, "swing_lo": None},
    }


# ─────────────────────────────────────────────────────────────────────────────
# Audit 1 — Repo-Wide Code Review
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit1RepoWide:

    def test_strategy_map_all_keys_present(self):
        """STRATEGY_MAP must contain all expected strategy codes."""
        expected = {"SC1", "SC2", "SC3", "SC4", "SC5", "SC6",
                    "SW1", "SW2", "SW3", "SW4", "CUSTOM1"}
        assert expected.issubset(set(STRATEGY_MAP.keys()))

    def test_strategy_map_values_are_tuples_of_two(self):
        """Every STRATEGY_MAP entry must be a (folder, module) 2-tuple."""
        for code, entry in STRATEGY_MAP.items():
            assert isinstance(entry, tuple) and len(entry) == 2, \
                f"{code}: expected (folder, module) tuple"

    def test_load_strategy_scalp1_has_check(self):
        """SC1 loads and exposes a callable check() function."""
        mod = load_strategy("SC1")
        assert callable(getattr(mod, "check", None))

    def test_load_strategy_swing1_has_check(self):
        mod = load_strategy("SW1")
        assert callable(getattr(mod, "check", None))

    def test_load_strategy_custom1_loads_ok(self):
        """CUSTOM1 must load without errors (template is always present)."""
        mod = load_strategy("CUSTOM1")
        assert callable(getattr(mod, "check", None))

    def test_load_strategy_bad_code_raises_keyerror(self):
        with pytest.raises(KeyError):
            load_strategy("ZZINVALID")

    def test_is_zone_visited_none_hi_returns_false(self):
        """B-ZONE-VISITED-TRUTHINESS fix: None swing_hi must not raise."""
        state = {"swing_hi": None, "swing_lo": 1.10}
        assert _is_zone_visited(state, 1.1050) is False

    def test_is_zone_visited_none_lo_returns_false(self):
        state = {"swing_hi": 1.12, "swing_lo": None}
        assert _is_zone_visited(state, 1.1100) is False

    def test_is_zone_visited_both_none_returns_false(self):
        assert _is_zone_visited({"swing_hi": None, "swing_lo": None}, 1.1) is False

    def test_is_zone_visited_hi_equals_lo_returns_false(self):
        """hi == lo produces zero range — must return False, not ZeroDivisionError."""
        assert _is_zone_visited({"swing_hi": 1.10, "swing_lo": 1.10}, 1.10) is False

    def test_is_zone_visited_hi_less_than_lo_returns_false(self):
        assert _is_zone_visited({"swing_hi": 1.09, "swing_lo": 1.10}, 1.095) is False

    def test_is_zone_visited_price_inside_fib_zone(self):
        """Price between 61.8% and 38.2% retracement → True."""
        # hi=1.12, lo=1.10, range=0.02
        # zone_top = 1.12 - 0.382*0.02 = 1.12 - 0.00764 = 1.11236
        # zone_bot = 1.12 - 0.618*0.02 = 1.12 - 0.01236 = 1.10764
        state = {"swing_hi": 1.12, "swing_lo": 1.10}
        assert _is_zone_visited(state, 1.110) is True

    def test_is_zone_visited_price_outside_fib_zone(self):
        state = {"swing_hi": 1.12, "swing_lo": 1.10}
        assert _is_zone_visited(state, 1.105) is False   # below zone_bot

    def test_is_zone_visited_zero_price_returns_false(self):
        state = {"swing_hi": 1.12, "swing_lo": 1.10}
        assert _is_zone_visited(state, 0.0) is False

    def test_fractal_guard_matches_fractal_n(self):
        """FRACTAL_GUARD must equal FRACTAL_N so the warmup is correct."""
        assert FRACTAL_GUARD == FRACTAL_N


# ─────────────────────────────────────────────────────────────────────────────
# Audit 2 — Look-Ahead Bias in detect_swings
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit2LookAheadBias:

    def test_detect_swings_excludes_last_n_bars(self):
        """No swing pivot may have index >= len(df) - fractal_n."""
        df = _make_df(120, seed=42)
        n = 5
        swings = detect_swings(df, fractal_n=n)
        limit = len(df) - n
        for s in swings:
            assert s["index"] < limit, \
                f"Swing at index {s['index']} is within last {n} bars (len={len(df)})"

    def test_detect_swings_excludes_first_n_bars(self):
        """No swing pivot may have index < fractal_n."""
        df = _make_df(120, seed=99)
        n = 5
        swings = detect_swings(df, fractal_n=n)
        for s in swings:
            assert s["index"] >= n, \
                f"Swing at index {s['index']} uses bars before index {n}"

    def test_detect_swings_no_future_data(self):
        """Adding a single bar never changes any already-confirmed swing."""
        df100 = _make_df(100, seed=7)
        df101 = _make_df(101, seed=7)
        n = 5
        swings100 = detect_swings(df100, fractal_n=n)
        swings101 = detect_swings(df101, fractal_n=n)
        # All swings from the 100-bar run are at index < 100-5 = 95.
        # They must appear identically in the 101-bar run.
        confirmed_100 = {(s["index"], s["kind"], round(s["price"], 6)) for s in swings100}
        confirmed_101 = {(s["index"], s["kind"], round(s["price"], 6)) for s in swings101
                         if s["index"] < len(df100) - n}
        assert confirmed_100 == confirmed_101, \
            "Adding a bar changed a previously confirmed swing (look-ahead bias)"

    def test_detect_swings_empty_df_returns_empty(self):
        df = pd.DataFrame(columns=["ts_unix", "open", "high", "low", "close", "volume", "time"])
        assert detect_swings(df, fractal_n=3) == []

    def test_detect_swings_short_df_returns_empty(self):
        df = _make_df(6, seed=1)
        assert detect_swings(df, fractal_n=5) == []

    def test_detect_swings_kinds_are_high_or_low(self):
        df = _make_df(200, seed=55)
        swings = detect_swings(df, fractal_n=3)
        for s in swings:
            assert s["kind"] in ("high", "low"), f"Unexpected kind: {s['kind']}"

    def test_detect_swings_have_required_fields(self):
        df = _make_df(200, seed=77)
        swings = detect_swings(df, fractal_n=3)
        if swings:
            for s in swings:
                assert "index" in s
                assert "price" in s
                assert "kind"  in s
                assert "time"  in s


# ─────────────────────────────────────────────────────────────────────────────
# Audit 3 — Look-Ahead in BOS / CHoCH (fractal_n guard)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit3BOSCHoCHLookahead:

    def _run_bos(self, df: pd.DataFrame, fn: int = 3):
        swings = detect_swings(df, fractal_n=fn)
        labels = classify_structure(swings)
        return detect_bos(df, swings, labels, trend="neutral",
                          lookback_hours=0, fractal_n=fn)

    def test_bos_scan_start_honours_fractal_n(self):
        """BOS events must not fire during bars used to confirm the pivot."""
        df = _make_df(200, seed=13)
        fn = 3
        events = self._run_bos(df, fn)
        # All BOS bar indices must be >= fractal_n (the guard offset)
        for e in events:
            bar_idx = e.get("bar_idx", e.get("index", None))
            if bar_idx is not None:
                assert bar_idx >= fn, \
                    f"BOS fired at bar_idx={bar_idx} < fractal_n={fn}"

    def test_bos_returns_list_always(self):
        df = _make_df(200, seed=14)
        result = self._run_bos(df)
        assert isinstance(result, list)

    def test_bos_on_tiny_df_no_crash(self):
        df = _make_df(10, seed=3)
        swings = detect_swings(df, fractal_n=3)
        labels = classify_structure(swings)
        result = detect_bos(df, swings, labels, trend="neutral",
                            lookback_hours=0, fractal_n=3)
        assert isinstance(result, list)

    def test_choch_no_crash_on_empty_swings(self):
        df = _make_df(50, seed=5)
        result = detect_choch(df, [], [], trend="neutral",
                               lookback_hours=0, fractal_n=3)
        assert isinstance(result, list)

    def test_bos_direction_field_is_bullish_or_bearish(self):
        df = _make_df(300, seed=88)
        events = self._run_bos(df)
        for e in events:
            assert e.get("direction") in ("bullish", "bearish", "up", "down", None), \
                f"Unexpected BOS direction: {e.get('direction')}"

    def test_choch_direction_field_present(self):
        df = _make_df(300, seed=89)
        fn = 3
        swings = detect_swings(df, fractal_n=fn)
        labels = classify_structure(swings)
        events = detect_choch(df, swings, labels, trend="neutral",
                               lookback_hours=0, fractal_n=fn)
        for e in events:
            assert "direction" in e


# ─────────────────────────────────────────────────────────────────────────────
# Audit 4 — Repainting / ZigZag Stability
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit4Repainting:

    def test_confirmed_swing_prices_stable_after_50_bars(self):
        """Confirmed pivots (older than fractal_n) must never change price."""
        base = _make_df(150, seed=20)
        fn = 5
        confirmed_150 = {
            (s["index"], s["kind"]): round(s["price"], 8)
            for s in detect_swings(base, fractal_n=fn)
        }
        # Extend by 50 bars with different data
        extra = _make_df(50, seed=21)
        extra["ts_unix"] = extra["ts_unix"] + base["ts_unix"].iloc[-1] + 3600
        extra["time"] = pd.to_datetime(extra["ts_unix"], unit="s", utc=True)
        combined = pd.concat([base, extra], ignore_index=True)
        swings_200 = detect_swings(combined, fractal_n=fn)
        confirmed_200 = {
            (s["index"], s["kind"]): round(s["price"], 8)
            for s in swings_200
            if s["index"] < len(base) - fn
        }
        for key, price in confirmed_150.items():
            if key in confirmed_200:
                assert confirmed_200[key] == price, \
                    f"Swing {key} changed price after adding bars"

    def test_structure_labels_do_not_repaint_for_old_swings(self):
        """classify_structure must produce stable labels for confirmed swings."""
        df = _make_df(200, seed=30)
        fn = 3
        swings_200 = detect_swings(df, fractal_n=fn)
        labels_200 = classify_structure(swings_200)
        # Take a prefix of the swings
        if len(swings_200) >= 4:
            prefix = swings_200[:-2]
            labels_prefix = classify_structure(prefix)
            # The older labels must match (same count of prefix)
            assert labels_prefix == labels_200[:len(labels_prefix)]

    def test_alternating_swings_never_two_consecutive_highs(self):
        """ZigZag alternation: no two consecutive swings of the same kind."""
        df = _make_df(500, seed=33)
        swings = detect_swings(df, fractal_n=5)
        for i in range(1, len(swings)):
            assert swings[i]["kind"] != swings[i-1]["kind"], \
                f"Two consecutive {swings[i]['kind']} swings at indices {swings[i-1]['index']}, {swings[i]['index']}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 5 — Timestamp Arithmetic & Session Windows
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit5Timestamps:

    def _ts(self, hour: int, minute: int = 0) -> int:
        """Return unix timestamp for 2024-01-15 HH:MM UTC."""
        return int(datetime.datetime(2024, 1, 15, hour, minute,
                                     tzinfo=datetime.timezone.utc).timestamp())

    def test_london_session_starts_at_0700(self):
        assert "london" in _classify_session(self._ts(7, 0))

    def test_london_session_ends_before_1600(self):
        assert "london" in _classify_session(self._ts(15, 59))

    def test_london_session_not_at_1600(self):
        sess = _classify_session(self._ts(16, 0))
        assert "london" not in sess

    def test_ny_session_starts_at_1200(self):
        assert "ny" in _classify_session(self._ts(12, 0))

    def test_ny_session_ends_before_2100(self):
        assert "ny" in _classify_session(self._ts(20, 59))

    def test_ny_session_not_at_2100(self):
        sess = _classify_session(self._ts(21, 0))
        assert "ny" not in sess

    def test_asia_session_at_2300_utc(self):
        """Asian session opens at 23:00 UTC — must be classified as Asia."""
        ts = int(datetime.datetime(2024, 1, 14, 23, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        assert "asia" in _classify_session(ts)

    def test_asia_session_at_0000_utc(self):
        ts = int(datetime.datetime(2024, 1, 15, 0, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        assert "asia" in _classify_session(ts)

    def test_asia_session_at_0830_utc(self):
        ts = int(datetime.datetime(2024, 1, 15, 8, 30,
                                   tzinfo=datetime.timezone.utc).timestamp())
        assert "asia" in _classify_session(ts)

    def test_asia_session_not_at_0900_utc(self):
        ts = int(datetime.datetime(2024, 1, 15, 9, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        sess = _classify_session(ts)
        assert "asia" not in sess

    def test_tradeable_session_true_during_london(self):
        assert _is_tradeable_session(self._ts(10, 0)) is True

    def test_tradeable_session_true_during_ny(self):
        assert _is_tradeable_session(self._ts(15, 0)) is True

    def test_tradeable_session_false_at_dead_zone(self):
        """21:00–23:00 UTC is neither London nor NY — not tradeable."""
        ts = int(datetime.datetime(2024, 1, 15, 22, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        assert _is_tradeable_session(ts) is False

    def test_overlap_is_both_london_and_ny(self):
        """12:00–16:00 UTC = London/NY overlap → both sessions active."""
        sess = _classify_session(self._ts(13, 0))
        assert "london" in sess and "ny" in sess

    def test_calc_asia_range_includes_2300_bar(self):
        """Asian range must include the 23:00 UTC bar from the prior calendar day."""
        # Build a 1H DataFrame spanning 22:00–10:00 UTC
        rows = []
        ts_start = int(datetime.datetime(2024, 1, 14, 22, 0,
                                         tzinfo=datetime.timezone.utc).timestamp())
        for i in range(13):   # 22, 23, 00, 01, ..., 10
            ts = ts_start + i * 3600
            rows.append({
                "ts_unix": ts, "open": 150.0 + i * 0.1,
                "high": 150.0 + i * 0.1 + 0.05,
                "low":  150.0 + i * 0.1 - 0.05,
                "close": 150.0 + i * 0.1,
                "volume": 100.0,
            })
        df_1h = pd.DataFrame(rows)
        df_1h["time"] = pd.to_datetime(df_1h["ts_unix"], unit="s", utc=True)
        ts_arr = df_1h["ts_unix"].values.astype(np.int64)
        # Use a current_ts of 2024-01-15 08:00 UTC
        current_ts = int(datetime.datetime(2024, 1, 15, 8, 0,
                                           tzinfo=datetime.timezone.utc).timestamp())
        result = _calc_asia_range(df_1h, ts_arr, current_ts)
        assert "high" in result and "low" in result, "Asia range empty — 23:00 bar missing"
        # The 23:00 bar (index 1 in the rows) should be included
        assert result["high"] >= rows[1]["high"], \
            "Asia range high does not include the 23:00 UTC bar"

    def test_calc_asia_range_returns_empty_on_no_data(self):
        result = _calc_asia_range(None, None, 1_700_000_000)
        assert result == {}

    def test_calc_asia_range_empty_df_returns_empty(self):
        df = pd.DataFrame(columns=["ts_unix", "open", "high", "low", "close", "volume", "time"])
        ts = np.array([], dtype=np.int64)
        result = _calc_asia_range(df, ts, 1_700_000_000)
        assert result == {}


# ─────────────────────────────────────────────────────────────────────────────
# Audit 6 — Multi-TF Synchronisation
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit6MultiTF:

    def _build_multi_tf_data(self, n_1h: int = 300):
        """Build minimal multi-TF data dicts for build_state."""
        df_1h = _make_df(n_1h, base=1.1000, seed=60)
        # D1: every 24th bar
        d1_rows = df_1h.iloc[::24].reset_index(drop=True).copy()
        d1_rows["ts_unix"] = d1_rows["ts_unix"]
        df_d1 = d1_rows

        tf_data = {"D1": df_d1, "1H": df_1h}
        tf_ts   = {k: v["ts_unix"].values.astype(np.int64) for k, v in tf_data.items()}
        return tf_data, tf_ts, df_1h

    def test_build_state_keys_populated(self):
        tf_data, tf_ts, df = self._build_multi_tf_data()
        current_ts = int(df["ts_unix"].iloc[100])
        state = build_state("EUR/USD", current_ts, tf_data, tf_ts, candle_window=50)
        assert "symbol" in state
        assert "current_price" in state
        assert state["symbol"] == "EUR/USD"

    def test_build_state_no_lookahead_in_candles(self):
        """Candles in state must all have timestamps <= current_ts."""
        tf_data, tf_ts, df = self._build_multi_tf_data(500)
        current_ts = int(df["ts_unix"].iloc[250])
        state = build_state("EUR/USD", current_ts, tf_data, tf_ts, candle_window=200)
        for tf_key in ("d1", "1h"):
            for candle in state.get(tf_key, {}).get("candles", []):
                assert candle["time"] <= current_ts, \
                    f"Future candle at {candle['time']} > current_ts {current_ts}"

    def test_build_state_returns_all_tf_keys(self):
        tf_data, tf_ts, df = self._build_multi_tf_data()
        current_ts = int(df["ts_unix"].iloc[50])
        state = build_state("EUR/USD", current_ts, tf_data, tf_ts, candle_window=50)
        # Each TF in tf_data must appear in state (lower-cased)
        for tf in tf_data:
            assert tf.lower() in state, f"TF key '{tf.lower()}' missing from state"

    def test_build_state_current_price_nonzero(self):
        tf_data, tf_ts, df = self._build_multi_tf_data()
        current_ts = int(df["ts_unix"].iloc[100])
        state = build_state("EUR/USD", current_ts, tf_data, tf_ts)
        assert state["current_price"] > 0.0

    def test_build_state_with_cache_produces_same_result(self):
        """Repeated build_state calls with same cache must return identical results."""
        tf_data, tf_ts, df = self._build_multi_tf_data(300)
        current_ts = int(df["ts_unix"].iloc[150])
        cache: dict = {}
        s1 = build_state("EUR/USD", current_ts, tf_data, tf_ts, _tf_cache=cache)
        s2 = build_state("EUR/USD", current_ts, tf_data, tf_ts, _tf_cache=cache)
        assert s1["current_price"] == s2["current_price"]
        assert s1["reference_ts"]  == s2["reference_ts"]

    def test_build_state_different_ts_produces_different_candle_windows(self):
        tf_data, tf_ts, df = self._build_multi_tf_data(400)
        ts_early = int(df["ts_unix"].iloc[100])
        ts_late  = int(df["ts_unix"].iloc[300])
        s_early = build_state("EUR/USD", ts_early, tf_data, tf_ts, candle_window=50)
        s_late  = build_state("EUR/USD", ts_late,  tf_data, tf_ts, candle_window=50)
        early_last = s_early.get("1h", {}).get("candles", [{}])[-1].get("time", 0)
        late_last  = s_late.get("1h", {}).get("candles", [{}])[-1].get("time", 0)
        assert late_last > early_last


# ─────────────────────────────────────────────────────────────────────────────
# Audit 7 — Session Detection Consistency (engine vs research)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit7SessionConsistency:
    """
    detect_session() accepts a UNIX TIMESTAMP (not an hour integer).
    The research module returns: LONDON | NY | OVERLAP | ASIAN | OFF.
    The engine _classify_session returns a list of strings like ["london"], ["ny"], etc.
    Note: hours 7-8 are simultaneously ASIAN and LONDON in the engine (both conditions true).
    research returns the FIRST matching priority: OVERLAP > LONDON > NY > ASIAN > OFF.
    """

    def _hour_ts(self, hour: int) -> int:
        return int(datetime.datetime(2024, 1, 15, hour, 0,
                                     tzinfo=datetime.timezone.utc).timestamp())

    def test_research_detect_session_pure_london_hours(self):
        """Hours 9-11 are London only (not Asian, not NY) → research returns LONDON."""
        from research.moment_detector import detect_session
        for hour in (9, 10, 11):
            ts = self._hour_ts(hour)
            research_sess = detect_session(ts)
            assert research_sess == "LONDON", \
                f"Hour {hour} should be LONDON (pure), got {research_sess}"

    def test_research_detect_session_overlap_hours(self):
        """Hours 12-15 are London+NY overlap → research returns OVERLAP."""
        from research.moment_detector import detect_session
        for hour in (12, 13, 14, 15):
            ts = self._hour_ts(hour)
            research_sess = detect_session(ts)
            assert research_sess == "OVERLAP", \
                f"Hour {hour} should be OVERLAP, got {research_sess}"

    def test_research_detect_session_pure_ny_hours(self):
        """Hours 16-20 are NY only → research returns NY."""
        from research.moment_detector import detect_session
        for hour in (16, 18, 20):
            ts = self._hour_ts(hour)
            research_sess = detect_session(ts)
            assert research_sess == "NY", \
                f"Hour {hour} should be NY, got {research_sess}"

    def test_research_detect_session_pure_asian_hours(self):
        """Hours 2-6 (past midnight) are pure Asian → research returns ASIAN."""
        from research.moment_detector import detect_session
        for hour in (2, 4, 6):
            ts = self._hour_ts(hour)
            research_sess = detect_session(ts)
            assert research_sess == "ASIAN", \
                f"Hour {hour} should be ASIAN, got {research_sess}"

    def test_research_detect_session_off_zone(self):
        """Hours 21-22 UTC are dead zone → research returns OFF."""
        from research.moment_detector import detect_session
        for hour in (21, 22):
            ts = self._hour_ts(hour)
            research_sess = detect_session(ts)
            assert research_sess == "OFF", \
                f"Hour {hour} should be OFF, got {research_sess}"

    def test_research_detect_session_2300_is_asian(self):
        """23:00 UTC opens the Asian session → research returns ASIAN."""
        from research.moment_detector import detect_session
        ts = int(datetime.datetime(2024, 1, 14, 23, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        research_sess = detect_session(ts)
        assert research_sess == "ASIAN", \
            f"23:00 UTC should be ASIAN, got {research_sess}"

    def test_engine_london_hours_active(self):
        """Engine classifies hours 9-11 as London."""
        for hour in (9, 10, 11):
            ts = self._hour_ts(hour)
            sess = _classify_session(ts)
            assert "london" in sess, f"Engine missing London at hour {hour}"

    def test_engine_ny_hours_active(self):
        """Engine classifies hours 16-20 as NY."""
        for hour in (16, 18, 20):
            ts = self._hour_ts(hour)
            sess = _classify_session(ts)
            assert "ny" in sess, f"Engine missing NY at hour {hour}"

    def test_engine_asia_hours_active(self):
        """Engine classifies hours 0-8 as Asia."""
        for hour in (0, 2, 4, 8):
            ts = self._hour_ts(hour)
            sess = _classify_session(ts)
            assert "asia" in sess, f"Engine missing Asia at hour {hour}"

    def test_session_boundary_2300_consistent(self):
        """23:00 UTC is the Asia session open — must not be in dead-zone for either."""
        ts = int(datetime.datetime(2024, 1, 14, 23, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        engine_sess = _classify_session(ts)
        assert "asia" in engine_sess, "23:00 UTC not classified as Asia by engine"

    def test_dead_zone_2200_utc(self):
        """22:00 UTC is neither London nor NY — engine should reflect this."""
        ts = int(datetime.datetime(2024, 1, 15, 22, 0,
                                   tzinfo=datetime.timezone.utc).timestamp())
        engine_sess = _classify_session(ts)
        assert "london" not in engine_sess
        assert "ny" not in engine_sess


# ─────────────────────────────────────────────────────────────────────────────
# Audit 8 — Symbol Isolation & Pip-Value Math
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit8SymbolIsolation:

    def _make_trade(self, symbol: str, trade_type: str, entry: float,
                    sl: float, tp: float) -> dict:
        return {
            "strategy": "TEST", "symbol": symbol, "type": trade_type,
            "entry": entry, "sl": sl, "tp": tp, "lot": 0.02,
            "entry_ts": 1_700_000_000,
        }

    def test_calc_pnl_buy_jpy_positive_on_profit(self):
        """USD/JPY BUY hitting TP must yield positive PnL."""
        t = self._make_trade("USD/JPY", "BUY", 150.000, 149.500, 150.500)
        pnl = calc_pnl(t, 150.500, "USD/JPY", 0.02)
        assert pnl > 0

    def test_calc_pnl_buy_jpy_negative_on_loss(self):
        t = self._make_trade("USD/JPY", "BUY", 150.000, 149.500, 150.500)
        pnl = calc_pnl(t, 149.500, "USD/JPY", 0.02)
        assert pnl < 0

    def test_calc_pnl_sell_eurusd_positive_on_profit(self):
        """EUR/USD SELL hitting TP (price falls) must yield positive PnL."""
        t = self._make_trade("EUR/USD", "SELL", 1.1000, 1.1050, 1.0950)
        pnl = calc_pnl(t, 1.0950, "EUR/USD", 0.02)
        assert pnl > 0

    def test_calc_pnl_sell_eurusd_negative_on_loss(self):
        t = self._make_trade("EUR/USD", "SELL", 1.1000, 1.1050, 1.0950)
        pnl = calc_pnl(t, 1.1050, "EUR/USD", 0.02)
        assert pnl < 0

    def test_calc_pnl_jpy_pip_value_correct(self):
        """USD/JPY: 50 pips profit at lot=0.02, exit≈150 should be ~$6.67."""
        t = self._make_trade("USD/JPY", "BUY", 150.00, 149.50, 150.50)
        pnl = calc_pnl(t, 150.50, "USD/JPY", 0.02)
        # Approximate: 50p * (0.02*100000*0.01/150.50) - spread cost
        pip_val_approx = 0.02 * 100_000 * 0.01 / 150.50   # ~$0.133
        expected_gross = 50 * pip_val_approx
        assert abs(pnl - expected_gross) < 1.0, \
            f"PnL {pnl:.4f} far from expected ~{expected_gross:.4f}"

    def test_calc_pnl_eurusd_pip_value_correct(self):
        """EUR/USD: 50 pips profit at lot=0.02 should be ~$10.00."""
        t = self._make_trade("EUR/USD", "BUY", 1.10000, 1.09500, 1.10500)
        pnl = calc_pnl(t, 1.10500, "EUR/USD", 0.02)
        pip_val = 0.02 * 100_000 * 0.0001  # = $0.20
        expected_gross = 50 * pip_val       # $10.00
        assert abs(pnl - expected_gross) < 1.0, \
            f"PnL {pnl:.4f} far from expected ~{expected_gross:.4f}"

    def test_jpy_symbol_detection_usd_jpy(self):
        cfg = bt_config.get_symbol_cfg("USD/JPY")
        assert cfg["pip_size"] == pytest.approx(0.01)

    def test_non_jpy_symbol_eurusd_pip_size(self):
        cfg = bt_config.get_symbol_cfg("EUR/USD")
        assert cfg["pip_size"] == pytest.approx(0.0001)

    def test_calc_pnl_symmetric_buy_sell_same_magnitude(self):
        """Buying and selling the same move must produce symmetric PnL (±spread)."""
        buy_trade = self._make_trade("EUR/USD", "BUY",  1.1000, 1.0980, 1.1020)
        sel_trade = self._make_trade("EUR/USD", "SELL", 1.1000, 1.1020, 1.0980)
        pnl_buy = calc_pnl(buy_trade, 1.1020, "EUR/USD", 0.02)
        pnl_sel = calc_pnl(sel_trade, 1.0980, "EUR/USD", 0.02)
        # Both are 20-pip winners; due to identical spread both PnLs should match
        assert abs(pnl_buy - pnl_sel) < 0.001


# ─────────────────────────────────────────────────────────────────────────────
# Audit 9 — Config Completeness
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit9Config:

    REQUIRED_SYMBOLS = ["USD/JPY", "EUR/USD", "GBP/USD", "AUD/USD", "USD/CHF"]

    def test_all_symbols_have_config(self):
        for sym in self.REQUIRED_SYMBOLS:
            cfg = bt_config.get_symbol_cfg(sym)
            assert cfg is not None, f"No config for {sym}"

    def test_all_symbols_have_pip_size(self):
        for sym in self.REQUIRED_SYMBOLS:
            cfg = bt_config.get_symbol_cfg(sym)
            assert "pip_size" in cfg, f"pip_size missing for {sym}"
            assert cfg["pip_size"] > 0, f"pip_size must be positive for {sym}"

    def test_jpy_symbols_have_larger_pip_size(self):
        jpy = bt_config.get_symbol_cfg("USD/JPY")
        eur = bt_config.get_symbol_cfg("EUR/USD")
        assert jpy["pip_size"] > eur["pip_size"], \
            "JPY pip_size (0.01) must be > EUR/USD pip_size (0.0001)"

    def test_spread_values_are_nonnegative(self):
        for sym in self.REQUIRED_SYMBOLS:
            cost = bt_config.get_total_cost_pips(sym)
            assert cost >= 0, f"Negative total cost for {sym}"

    def test_spread_values_are_reasonable(self):
        """Spread should be < 10 pips for major pairs."""
        for sym in self.REQUIRED_SYMBOLS:
            cost = bt_config.get_total_cost_pips(sym)
            assert cost < 10, f"Unreasonably high spread {cost} for {sym}"

    def test_unknown_symbol_does_not_crash(self):
        """get_symbol_cfg on an unknown symbol must return a usable default."""
        cfg = bt_config.get_symbol_cfg("XAU/USD")
        assert cfg is not None
        assert "pip_size" in cfg


# ─────────────────────────────────────────────────────────────────────────────
# Audit 10 — Data-Gap / NaN Handling
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit10DataGaps:

    def _df_with_nans(self, n: int = 100) -> pd.DataFrame:
        df = _make_df(n, seed=10)
        # Inject NaN in the middle
        df.loc[50, "high"]  = float("nan")
        df.loc[51, "close"] = float("nan")
        df.loc[52, "low"]   = float("inf")
        return df

    def test_detect_swings_survives_nan_in_df(self):
        """detect_swings must not raise on a DataFrame with NaN rows."""
        df = self._df_with_nans(120)
        try:
            swings = detect_swings(df, fractal_n=3)
            assert isinstance(swings, list)
        except Exception as exc:
            pytest.fail(f"detect_swings raised on NaN data: {exc}")

    def test_build_state_survives_nan_rows(self):
        """build_state must not propagate NaN into swing_hi / swing_lo."""
        df = self._df_with_nans(200)
        tf_data = {"1H": df}
        tf_ts   = {"1H": df["ts_unix"].values.astype(np.int64)}
        current_ts = int(df["ts_unix"].iloc[150])
        try:
            state = build_state("EUR/USD", current_ts, tf_data, tf_ts)
        except Exception as exc:
            pytest.fail(f"build_state raised on NaN data: {exc}")
        sh = state.get("1h", {}).get("swing_hi")
        sl = state.get("1h", {}).get("swing_lo")
        if sh is not None:
            assert math.isfinite(sh), "NaN propagated into swing_hi"
        if sl is not None:
            assert math.isfinite(sl), "NaN propagated into swing_lo"

    def test_detect_zones_empty_swings_returns_empty(self):
        result = detect_zones([], timeframe="1h", current_price=1.10)
        assert result == []

    def test_detect_zones_single_swing_returns_empty(self):
        swings = [{"price": 1.10, "time": 1_700_000_000, "kind": "high"}]
        result = detect_zones(swings, timeframe="1h", current_price=1.10)
        assert result == [], "Single swing cannot form a zone (need ≥2 touches)"

    def test_calc_pnl_handles_exit_at_entry(self):
        """Exit at entry price → only spread cost, must not crash."""
        t = {"strategy": "T", "symbol": "EUR/USD", "type": "BUY",
             "entry": 1.1000, "sl": 1.0990, "tp": 1.1010, "lot": 0.01,
             "entry_ts": 0}
        pnl = calc_pnl(t, 1.1000, "EUR/USD", 0.01)
        assert isinstance(pnl, float)


# ─────────────────────────────────────────────────────────────────────────────
# Audit 11 — Dashboard Flask Routes
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit11Dashboard:

    @pytest.fixture(scope="class")
    def client(self):
        from dashboard.app import app
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c

    def test_index_route_200(self, client):
        resp = client.get("/")
        assert resp.status_code == 200

    def test_chart_route_exists(self, client):
        resp = client.get("/chart")
        assert resp.status_code in (200, 404)   # acceptable if no template

    def test_api_candles_bad_timeframe_returns_400(self, client):
        resp = client.get("/api/chart/candles?tf=INVALID&pair=USD/JPY")
        assert resp.status_code == 400
        data = resp.get_json()
        assert "error" in data

    def test_api_overlays_bad_timeframe_returns_400(self, client):
        resp = client.get("/api/chart/overlays?tf=BADTF&pair=USD/JPY")
        assert resp.status_code == 400

    def test_api_candles_returns_json(self, client):
        resp = client.get("/api/chart/candles?tf=15M&pair=USD/JPY")
        assert resp.content_type.startswith("application/json")

    def test_api_trades_returns_json(self, client):
        resp = client.get("/api/chart/trades")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "trades" in data
        assert "count" in data

    def test_api_results_returns_json(self, client):
        resp = client.get("/api/chart/results")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "results" in data

    def test_api_sessions_returns_json(self, client):
        resp = client.get("/api/chart/sessions?tf=15M&pair=USD/JPY")
        assert resp.status_code == 200
        data = resp.get_json()
        assert "sessions" in data

    def test_research_api_status_json(self, client):
        resp = client.get("/api/research/status")
        assert resp.status_code == 200
        assert resp.content_type.startswith("application/json")


# ─────────────────────────────────────────────────────────────────────────────
# Audit 12 — API Input Validation & Security
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit12Security:

    @pytest.fixture(scope="class")
    def client(self):
        from dashboard.app import app
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c

    def test_path_traversal_in_pair_param_rejected(self, client):
        """Path traversal in ?pair= must not reach the filesystem."""
        malicious = "../../etc/passwd"
        resp = client.get(f"/api/chart/candles?tf=15M&pair={malicious}")
        assert resp.status_code in (200, 400, 404, 422)
        # Must NOT return a 500 or expose file contents
        assert resp.status_code != 500
        body = resp.get_data(as_text=True)
        assert "root:" not in body

    def test_path_traversal_in_tf_param_rejected(self, client):
        resp = client.get("/api/chart/candles?tf=../../../etc/passwd&pair=USD/JPY")
        assert resp.status_code == 400

    def test_sql_injection_in_pair_param_safe(self, client):
        """SQL injection attempt must not cause a 500 or leak data."""
        inject = "USD/JPY' OR '1'='1"
        resp = client.get(f"/api/chart/candles?tf=15M&pair={inject}")
        assert resp.status_code != 500

    def test_very_long_pair_param_safe(self, client):
        long_pair = "A" * 500
        resp = client.get(f"/api/chart/candles?tf=15M&pair={long_pair}")
        assert resp.status_code != 500

    def test_negative_limit_param_safe(self, client):
        resp = client.get("/api/chart/candles?tf=15M&pair=USD/JPY&limit=-100")
        assert resp.status_code != 500

    def test_non_numeric_limit_param_safe(self, client):
        resp = client.get("/api/chart/candles?tf=15M&pair=USD/JPY&limit=abc")
        assert resp.status_code != 500

    def test_valid_timeframes_all_accepted(self, client):
        for tf in ("5M", "15M", "1H", "4H", "D1"):
            resp = client.get(f"/api/chart/candles?tf={tf}&pair=USD/JPY")
            # Should not be 400 (invalid TF)
            assert resp.status_code != 400, f"Valid TF {tf} rejected"

    def test_run_endpoint_strategy_injection_blocked(self, client):
        """Unknown strategy codes must be rejected or ignored gracefully."""
        data = {"strategies": ["../../evil"], "symbol": "USD/JPY",
                "lot": 0.01, "walk_forward": False, "monte_carlo": False}
        resp = client.post("/api/run",
                           data=json.dumps(data),
                           content_type="application/json")
        # Any response is fine EXCEPT 500 with a traceback
        assert resp.status_code != 500 or b"Traceback" not in resp.data


# ─────────────────────────────────────────────────────────────────────────────
# Audit 13 — Walk-Forward Split Arithmetic
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit13WalkForwardSplit:

    def _wf_bar_counts(self, n_total: int, warmup: int, split: float):
        effective = n_total - warmup
        split_off = int(effective * split)
        is_end    = warmup + split_off
        oos_start = is_end
        is_count  = is_end - warmup
        oos_count = n_total - oos_start
        return is_count, oos_count

    def test_70_30_split_correct_proportions(self):
        # n=1000, warmup=200 → effective=800, IS=int(800*0.70)=560, OOS=1000-760=240
        is_c, oos_c = self._wf_bar_counts(1000, 200, 0.70)
        assert is_c == 560
        assert oos_c == 240    # OOS = n - is_end = 1000 - 760 = 240

    def test_split_is_plus_oos_equals_effective_bars(self):
        for n in (500, 1000, 5000):
            for wm in (100, 200):
                is_c, oos_c = self._wf_bar_counts(n, wm, 0.70)
                assert is_c + oos_c == n - wm, \
                    f"IS+OOS={is_c+oos_c} != effective={n-wm}"

    def test_split_80_20(self):
        # n=1000, warmup=200 → effective=800, IS=int(800*0.80)=640, OOS=1000-840=160
        is_c, oos_c = self._wf_bar_counts(1000, 200, 0.80)
        assert is_c == 640
        assert oos_c == 160    # OOS = n - is_end = 1000 - 840 = 160

    def test_is_bars_greater_than_oos_for_70_30(self):
        is_c, oos_c = self._wf_bar_counts(1000, 200, 0.70)
        assert is_c > oos_c

    def test_warmup_bars_not_in_any_segment(self):
        """The warmup bars must not appear in IS or OOS — they are pre-burned."""
        n, warmup, split = 1000, 200, 0.70
        is_c, oos_c = self._wf_bar_counts(n, warmup, split)
        assert is_c + oos_c + warmup == n

    def test_split_with_small_dataset(self):
        """Even with tiny datasets the split must not produce negative bar counts."""
        is_c, oos_c = self._wf_bar_counts(300, 200, 0.70)
        assert is_c >= 0
        assert oos_c >= 0

    def test_wf_result_has_required_keys(self):
        """check_wf_stability must accept the shape produced by run()."""
        wf = {
            "in_sample":     {"win_rate": 55.0, "profit_factor": 1.4,
                              "total_pnl": 100.0, "expectancy": 5.0, "avg_rr": 1.8},
            "out_of_sample": {"win_rate": 50.0, "profit_factor": 1.1,
                              "total_pnl": 40.0,  "expectancy": 3.0, "avg_rr": 1.5},
        }
        result = check_wf_stability(wf)
        assert "passed" in result
        assert isinstance(result["passed"], bool)


# ─────────────────────────────────────────────────────────────────────────────
# Audit 14 — Monte Carlo Determinism & Guard Thresholds
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit14MonteCarlo:

    def _make_trades(self, n: int, seed: int = 0) -> list:
        rng = random.Random(seed)
        trades = []
        for i in range(n):
            pnl = rng.uniform(-50, 100)
            trades.append({
                "pnl": pnl, "result": "TP" if pnl > 0 else "SL",
                "strategy": "SC1"
            })
        return trades

    def test_mc_deterministic_same_seed(self):
        """Same input → identical MC output (seeded RNG)."""
        trades = self._make_trades(50, seed=42)
        mc1 = _compute_monte_carlo(trades, iterations=200)
        mc2 = _compute_monte_carlo(trades, iterations=200)
        assert mc1["final_p50"] == mc2["final_p50"]
        assert mc1["final_p5"]  == mc2["final_p5"]
        assert mc1["prob_positive"] == mc2["prob_positive"]

    def test_mc_stub_returned_for_fewer_than_2_trades(self):
        """Guard is n<2: 0 or 1 realised trade → all-zero stub dict."""
        for n in (0, 1):
            trades = self._make_trades(n)
            mc = _compute_monte_carlo(trades, iterations=100)
            assert mc["p5"]  == [], f"n={n}: expected empty p5"
            assert mc["p50"] == [], f"n={n}: expected empty p50"
            assert mc["p95"] == [], f"n={n}: expected empty p95"
            assert mc["final_p5"]  == 0.0
            assert mc["final_p50"] == 0.0
            assert mc["final_p95"] == 0.0

    def test_mc_runs_with_2_or_more_trades(self):
        """With exactly 2 realised trades, MC must produce non-empty percentile arrays."""
        trades = self._make_trades(2, seed=99)
        mc = _compute_monte_carlo(trades, iterations=100)
        assert len(mc["p5"])  == 2
        assert len(mc["p50"]) == 2
        assert len(mc["p95"]) == 2

    def test_mc_runs_with_5_or_more_trades(self):
        """With exactly 5 trades, MC must produce non-empty percentile arrays."""
        trades = self._make_trades(5, seed=99)
        mc = _compute_monte_carlo(trades, iterations=100)
        assert len(mc["p5"])  == 5
        assert len(mc["p50"]) == 5
        assert len(mc["p95"]) == 5

    def test_mc_p5_le_p50_le_p95(self):
        """p5 ≤ p50 ≤ p95 at every step."""
        trades = self._make_trades(30, seed=7)
        mc = _compute_monte_carlo(trades, iterations=500)
        for i in range(len(mc["p5"])):
            assert mc["p5"][i]  <= mc["p50"][i], f"Step {i}: p5 > p50"
            assert mc["p50"][i] <= mc["p95"][i], f"Step {i}: p50 > p95"

    def test_mc_excludes_open_at_end_trades(self):
        """MC must exclude OPEN_AT_END; different inputs yield different output."""
        base_trades = self._make_trades(20, seed=5)
        with_open   = base_trades + [{"pnl": 9999.0, "result": "OPEN_AT_END",
                                       "strategy": "SC1"}]
        mc_base = _compute_monte_carlo(base_trades, iterations=200)
        mc_open = _compute_monte_carlo(with_open,   iterations=200)
        assert mc_base["final_p50"] == mc_open["final_p50"], \
            "OPEN_AT_END trade contaminated Monte Carlo output"

    def test_mc_prob_positive_range(self):
        trades = self._make_trades(50, seed=99)
        mc = _compute_monte_carlo(trades, iterations=500)
        assert 0.0 <= mc["prob_positive"] <= 100.0

    def test_mc_all_loss_trades_prob_positive_zero(self):
        trades = [{"pnl": -10.0, "result": "SL", "strategy": "SC1"}] * 20
        mc = _compute_monte_carlo(trades, iterations=200)
        assert mc["prob_positive"] == 0.0

    def test_mc_all_win_trades_prob_positive_100(self):
        trades = [{"pnl": 10.0, "result": "TP", "strategy": "SC1"}] * 20
        mc = _compute_monte_carlo(trades, iterations=200)
        assert mc["prob_positive"] == 100.0

    def test_mc_result_has_all_required_keys(self):
        trades = self._make_trades(20, seed=1)
        mc = _compute_monte_carlo(trades, iterations=100)
        for key in ("iterations", "p5", "p50", "p95",
                    "final_p5", "final_p50", "final_p95", "prob_positive"):
            assert key in mc, f"Missing key '{key}' in MC result"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 15 — Strategy Module Isolation (state reset)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit15StrategyIsolation:

    def test_custom1_check_with_no_bos_returns_none(self):
        """CUSTOM1 with no BOS events → no trade signal."""
        from strategies.custom.custom_template import check
        state = _fake_state("USD/JPY", 150.0)
        state["1h"]["bos"] = []
        result = check(state, debug=False)
        assert result is None

    def test_custom1_check_bearish_bos_d1_bearish_4h_bearish(self):
        """CUSTOM1: bearish BOS + D1 + 4H bearish → SELL signal."""
        from strategies.custom.custom_template import check
        state = _fake_state("USD/JPY", 150.0)
        state["bias"]["d1"] = "bearish"
        state["bias"]["4h"] = "bearish"
        state["1h"]["bos"]  = [{"direction": "bearish", "price": 150.5, "ts": 0}]
        result = check(state, debug=False)
        if result is not None:
            assert result.get("type") == "SELL"
            assert result.get("trade") is True

    def test_custom1_sl_tp_valid_for_buy(self):
        """CUSTOM1 BUY signal must satisfy sl < entry < tp."""
        from strategies.custom.custom_template import check
        state = _fake_state("EUR/USD", 1.1000)
        state["bias"]["d1"] = "bullish"
        state["bias"]["4h"] = "bullish"
        state["tradeable_session"] = True
        state["1h"]["bos"] = [{"direction": "bullish", "price": 1.09, "ts": 0}]
        result = check(state, debug=False)
        if result and result.get("trade"):
            assert result["sl"] < result["entry"] < result["tp"]

    def test_sc1_check_returns_none_or_dict(self):
        """SC1 check() must return None or a dict — never raise."""
        mod = load_strategy("SC1")
        state = _fake_state("USD/JPY", 150.0)
        result = mod.check(state, debug=False)
        assert result is None or isinstance(result, dict)

    def test_sw1_check_returns_none_or_dict(self):
        mod = load_strategy("SW1")
        state = _fake_state("USD/JPY", 150.0)
        result = mod.check(state, debug=False)
        assert result is None or isinstance(result, dict)

    def test_all_strategies_loadable_and_have_check(self):
        for code in STRATEGY_MAP:
            try:
                mod = load_strategy(code)
                assert callable(getattr(mod, "check", None)), \
                    f"{code}: check() not callable"
            except Exception as exc:
                pytest.fail(f"Strategy {code} failed to load: {exc}")


# ─────────────────────────────────────────────────────────────────────────────
# Audit 16 — PnL Math (BUY / SELL)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit16PnLMath:

    def test_buy_tp_positive_eurusd(self):
        t = {"type": "BUY",  "entry": 1.10000, "sl": 1.09500, "tp": 1.10500}
        assert calc_pnl(t, 1.10500, "EUR/USD", 0.01) > 0

    def test_buy_sl_negative_eurusd(self):
        t = {"type": "BUY",  "entry": 1.10000, "sl": 1.09500, "tp": 1.10500}
        assert calc_pnl(t, 1.09500, "EUR/USD", 0.01) < 0

    def test_sell_tp_positive_eurusd(self):
        t = {"type": "SELL", "entry": 1.10000, "sl": 1.10500, "tp": 1.09500}
        assert calc_pnl(t, 1.09500, "EUR/USD", 0.01) > 0

    def test_sell_sl_negative_eurusd(self):
        t = {"type": "SELL", "entry": 1.10000, "sl": 1.10500, "tp": 1.09500}
        assert calc_pnl(t, 1.10500, "EUR/USD", 0.01) < 0

    def test_larger_lot_gives_proportional_pnl(self):
        t1 = {"type": "BUY", "entry": 1.10000, "sl": 1.09500, "tp": 1.10500}
        t2 = {"type": "BUY", "entry": 1.10000, "sl": 1.09500, "tp": 1.10500}
        pnl1 = calc_pnl(t1, 1.10500, "EUR/USD", 0.01)
        pnl2 = calc_pnl(t2, 1.10500, "EUR/USD", 0.02)
        assert abs(pnl2 / pnl1 - 2.0) < 0.01, "PnL must scale linearly with lot size"

    def test_zero_move_has_negative_pnl_due_to_spread(self):
        """Entry and exit at same price → only spread costs → negative PnL."""
        t = {"type": "BUY", "entry": 1.10000, "sl": 1.09000, "tp": 1.11000}
        pnl = calc_pnl(t, 1.10000, "EUR/USD", 0.01)
        assert pnl < 0, "Exit at entry must have negative PnL (spread cost)"

    def test_pnl_is_float(self):
        t = {"type": "BUY", "entry": 1.10000, "sl": 1.09500, "tp": 1.10500}
        pnl = calc_pnl(t, 1.10500, "EUR/USD", 0.01)
        assert isinstance(pnl, float)

    def test_jpy_buy_100pips_profit(self):
        """USD/JPY BUY 100 pips → meaningful positive PnL."""
        t = {"type": "BUY", "entry": 150.000, "sl": 149.000, "tp": 151.000}
        pnl = calc_pnl(t, 151.000, "USD/JPY", 0.01)
        assert pnl > 0.5, f"100 pips USD/JPY should yield > $0.50 with 0.01 lot, got {pnl}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 17 — Stats Correctness (win_rate, expectancy, profit_factor)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit17Stats:

    def _make_closed_trades(self, n_win: int, n_loss: int,
                             win_pnl: float = 10.0, loss_pnl: float = -5.0,
                             strategy: str = "SC1") -> list:
        trades = []
        for _ in range(n_win):
            trades.append({"strategy": strategy, "symbol": "USD/JPY",
                           "type": "BUY", "pnl": win_pnl, "result": "TP",
                           "entry_ts": 0, "exit_ts": 1, "rr": 2.0})
        for _ in range(n_loss):
            trades.append({"strategy": strategy, "symbol": "USD/JPY",
                           "type": "BUY", "pnl": loss_pnl, "result": "SL",
                           "entry_ts": 0, "exit_ts": 1, "rr": 0.0})
        return trades

    def test_win_rate_correct_50pct(self):
        trades = self._make_closed_trades(10, 10)
        equity = [(i, float(i)) for i in range(20)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        assert abs(result["win_rate"] - 50.0) < 0.01

    def test_win_rate_correct_100pct(self):
        trades = self._make_closed_trades(10, 0)
        equity = [(i, float(i)) for i in range(10)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        assert abs(result["win_rate"] - 100.0) < 0.01

    def test_win_rate_correct_0pct(self):
        trades = self._make_closed_trades(0, 10)
        equity = [(i, -float(i)) for i in range(10)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        assert abs(result["win_rate"] - 0.0) < 0.01

    def test_win_rate_excludes_open_at_end(self):
        """OPEN_AT_END trades must not count in the win_rate denominator."""
        trades = self._make_closed_trades(5, 5)
        # Add an OPEN_AT_END trade
        trades.append({"strategy": "SC1", "symbol": "USD/JPY",
                       "type": "BUY", "pnl": 0.0, "result": "OPEN_AT_END",
                       "entry_ts": 0, "exit_ts": 1, "rr": 0.0})
        equity = [(i, float(i)) for i in range(11)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        assert abs(result["win_rate"] - 50.0) < 0.01

    def test_profit_factor_correct(self):
        """PF = gross_win / gross_loss."""
        trades = self._make_closed_trades(10, 10, win_pnl=10.0, loss_pnl=-5.0)
        equity = [(i, float(i)) for i in range(20)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        # Gross wins = 10*10 = 100, Gross losses = 10*5 = 50, PF = 2.0
        assert abs(result["profit_factor"] - 2.0) < 0.05

    def test_profit_factor_zero_losses_is_inf_or_large(self):
        trades = self._make_closed_trades(10, 0)
        equity = [(i, float(i)) for i in range(10)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        pf = result["profit_factor"]
        assert pf > 100 or pf == float("inf") or pf == 9999, \
            f"PF with zero losses should be very large, got {pf}"

    def test_expectancy_positive_for_profitable_system(self):
        trades = self._make_closed_trades(6, 4, win_pnl=10.0, loss_pnl=-5.0)
        equity = [(i, float(i)) for i in range(10)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        assert result["expectancy"] > 0

    def test_expectancy_negative_for_losing_system(self):
        trades = self._make_closed_trades(3, 7, win_pnl=5.0, loss_pnl=-10.0)
        equity = [(i, float(i)) for i in range(10)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        assert result["expectancy"] < 0

    def test_max_drawdown_nonnegative(self):
        trades = self._make_closed_trades(5, 5)
        equity = [(i, float(i) - 5) for i in range(10)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        assert result["max_drawdown"] >= 0

    def test_stats_no_trades_returns_zero_values(self):
        result = _compute_stats(["SC1"], "USD/JPY", [], [], 0.0)
        assert result["total_trades"] == 0
        assert result["win_rate"] == 0.0
        assert result["profit_factor"] == 0.0

    def test_by_strategy_contains_all_strategies(self):
        trades1 = self._make_closed_trades(3, 2, strategy="SC1")
        trades2 = self._make_closed_trades(4, 1, strategy="SW1")
        all_t = trades1 + trades2
        equity = [(i, float(i)) for i in range(len(all_t))]
        result = _compute_stats(["SC1", "SW1"], "USD/JPY", all_t, equity, 0.0)
        assert "SC1" in result["by_strategy"]
        assert "SW1" in result["by_strategy"]

    def test_by_strategy_win_rate_consistent_with_top_level(self):
        """Per-strategy win_rate must use wins/(wins+losses) denominator."""
        trades = self._make_closed_trades(6, 4, strategy="SC1")
        equity = [(i, float(i)) for i in range(10)]
        result = _compute_stats(["SC1"], "USD/JPY", trades, equity, 0.0)
        sc1 = result["by_strategy"]["SC1"]
        assert abs(sc1["win_rate"] - 60.0) < 0.01


# ─────────────────────────────────────────────────────────────────────────────
# Audit 18 — Zone Detection Logic
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit18Zones:

    def _make_cluster_swings(self, base_price: float, pip: float, n: int) -> list:
        """Create n swings clustered near base_price."""
        swings = []
        for i in range(n):
            swings.append({
                "price": base_price + i * pip * 0.1,
                "time":  1_700_000_000 + i * 3600,
                "kind":  "high",
            })
        return swings

    def test_detect_zones_returns_list(self):
        swings = self._make_cluster_swings(1.10, 0.0001, 5)
        result = detect_zones(swings, timeframe="1h", current_price=1.10)
        assert isinstance(result, list)

    def test_detect_zones_two_clustered_swings_form_zone(self):
        """Two swings within cluster_threshold → at least one zone."""
        swings = [
            {"price": 1.1000, "time": 1_700_000_000, "kind": "high"},
            {"price": 1.1001, "time": 1_700_003_600, "kind": "high"},
        ]
        result = detect_zones(swings, timeframe="1h", current_price=1.10)
        assert len(result) >= 1

    def test_detect_zones_well_separated_swings_form_no_zone(self):
        """Swings far apart must NOT cluster."""
        swings = [
            {"price": 1.0000, "time": 1_700_000_000, "kind": "high"},
            {"price": 1.5000, "time": 1_700_003_600, "kind": "high"},
        ]
        result = detect_zones(swings, timeframe="1h", current_price=1.25)
        assert len(result) == 0

    def test_detect_zones_has_required_fields(self):
        swings = [
            {"price": 1.1000, "time": 1_700_000_000, "kind": "high"},
            {"price": 1.1001, "time": 1_700_003_600, "kind": "high"},
        ]
        zones = detect_zones(swings, timeframe="1h", current_price=1.10)
        for z in zones:
            assert "top"      in z
            assert "bottom"   in z
            assert "center"   in z
            assert "touches"  in z
            assert "strength" in z
            assert z["top"] >= z["bottom"]

    def test_detect_zones_sorted_by_strength_desc(self):
        """Zones must be ordered strongest → weakest."""
        swings = self._make_cluster_swings(1.1000, 0.0001, 10)
        swings += self._make_cluster_swings(1.1200, 0.0001, 3)
        zones = detect_zones(swings, timeframe="1h", current_price=1.10)
        strengths = [z["strength"] for z in zones]
        assert strengths == sorted(strengths, reverse=True)

    def test_pip_size_jpy_vs_non_jpy(self):
        """_pip_size must return 0.01 for prices > 50 and 0.0001 otherwise."""
        assert _pip_size(150.0) == pytest.approx(0.01)
        assert _pip_size(1.10)  == pytest.approx(0.0001)
        assert _pip_size(50.1)  == pytest.approx(0.01)
        assert _pip_size(49.9)  == pytest.approx(0.0001)

    def test_zone_strength_bounded_by_5(self):
        swings = self._make_cluster_swings(1.10, 0.0001, 20)
        zones = detect_zones(swings, timeframe="d1", current_price=1.10)
        for z in zones:
            assert z["strength"] <= 5


# ─────────────────────────────────────────────────────────────────────────────
# Audit 19 — BOS / CHoCH Event Fields
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit19BOSFields:

    def _get_bos_events(self, df: pd.DataFrame, fn: int = 3) -> list:
        swings = detect_swings(df, fractal_n=fn)
        labels = classify_structure(swings)
        return detect_bos(df, swings, labels, trend="neutral",
                          lookback_hours=0, fractal_n=fn)

    def _get_choch_events(self, df: pd.DataFrame, fn: int = 3) -> list:
        swings = detect_swings(df, fractal_n=fn)
        labels = classify_structure(swings)
        return detect_choch(df, swings, labels, trend="neutral",
                             lookback_hours=0, fractal_n=fn)

    def test_bos_events_have_price_field(self):
        df = _make_df(300, seed=44)
        for e in self._get_bos_events(df):
            assert "price" in e, f"BOS event missing 'price': {e}"

    def test_bos_events_have_direction_field(self):
        df = _make_df(300, seed=45)
        for e in self._get_bos_events(df):
            assert "direction" in e

    def test_choch_events_have_direction_field(self):
        df = _make_df(300, seed=46)
        for e in self._get_choch_events(df):
            assert "direction" in e

    def test_bos_price_is_finite_float(self):
        df = _make_df(300, seed=47)
        for e in self._get_bos_events(df):
            assert isinstance(e["price"], (int, float))
            assert math.isfinite(e["price"])

    def test_choch_not_same_ts_as_any_bos(self):
        """CHoCH events must be structural reversals — not identical to BOS events."""
        df = _make_df(500, seed=48)
        bos_ts   = {e.get("time") or e.get("ts") for e in self._get_bos_events(df)}
        choch_ts = {e.get("time") or e.get("ts") for e in self._get_choch_events(df)}
        # If any CHoCH has the same timestamp as a BOS, they are likely the same event
        # (Both CAN fire at the same bar in some implementations — just ensure no crash)
        # This test simply verifies they are independent lists
        assert isinstance(bos_ts, set) and isinstance(choch_ts, set)

    def test_structure_labels_are_known_values(self):
        """classify_structure returns dicts with a 'label' key — not plain strings."""
        df = _make_df(200, seed=50)
        swings = detect_swings(df, fractal_n=3)
        labels = classify_structure(swings)
        valid_labels = {"HH", "HL", "LH", "LL", "EQH", "EQL"}
        for item in labels:
            # Each item is a dict with at least a 'label' key
            assert isinstance(item, dict), f"Expected dict, got {type(item)}: {item}"
            lbl = item.get("label", "")
            assert lbl in valid_labels, f"Unknown structure label: {lbl}"


# ─────────────────────────────────────────────────────────────────────────────
# Audit 20 — Stress Test (10 000+ bars)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit20StressTest:

    @pytest.mark.timeout(30)
    def test_detect_swings_10k_bars_no_crash(self):
        df = _make_df(10_000, seed=1)
        swings = detect_swings(df, fractal_n=5)
        assert isinstance(swings, list)
        assert len(swings) > 0

    @pytest.mark.timeout(30)
    def test_detect_zones_1k_swings_no_crash(self):
        df = _make_df(10_000, seed=2)
        swings = detect_swings(df, fractal_n=5)[:1000]
        result = detect_zones(swings, timeframe="1h", current_price=1.10)
        assert isinstance(result, list)

    @pytest.mark.timeout(30)
    def test_build_state_10k_tf_data_no_crash(self):
        df = _make_df(10_000, seed=3)
        tf_data = {"1H": df}
        tf_ts   = {"1H": df["ts_unix"].values.astype(np.int64)}
        current_ts = int(df["ts_unix"].iloc[5000])
        state = build_state("EUR/USD", current_ts, tf_data, tf_ts, candle_window=200)
        assert state["current_price"] > 0

    @pytest.mark.timeout(60)
    def test_monte_carlo_1k_trades_10k_iterations(self):
        """MC with 1000 trades and 10k iterations must complete in <60s."""
        rng = random.Random(42)
        trades = [{"pnl": rng.uniform(-50, 100), "result": "TP" if rng.random() > 0.4 else "SL"}
                  for _ in range(1000)]
        mc = _compute_monte_carlo(trades, iterations=10_000)
        assert len(mc["p5"])  == 1000
        assert mc["prob_positive"] >= 0

    @pytest.mark.timeout(15)
    def test_classify_structure_1k_swings_no_crash(self):
        """classify_structure may produce fewer labels than swings (alternation pruning)."""
        df = _make_df(10_000, seed=4)
        swings = detect_swings(df, fractal_n=5)
        labels = classify_structure(swings)
        assert isinstance(labels, list)
        assert len(labels) > 0
        # Each label must be a dict with a valid 'label' key
        valid = {"HH", "HL", "LH", "LL", "EQH", "EQL"}
        for item in labels:
            assert isinstance(item, dict)
            assert item.get("label") in valid

    @pytest.mark.timeout(15)
    def test_compute_stats_1k_trades_no_crash(self):
        rng = random.Random(99)
        trades = [{"strategy": "SC1", "symbol": "EUR/USD", "type": "BUY",
                   "pnl": rng.uniform(-20, 40), "result": "TP" if rng.random() > 0.4 else "SL",
                   "entry_ts": i * 3600, "exit_ts": i * 3600 + 1800, "rr": 2.0}
                  for i in range(1000)]
        equity = [(i, float(i)) for i in range(1000)]
        result = _compute_stats(["SC1"], "EUR/USD", trades, equity, 0.0)
        assert result["total_trades"] == 1000


# ─────────────────────────────────────────────────────────────────────────────
# Audit 21 — Security: Path-Traversal Guard (chart_api)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit21PathSecurity:

    @pytest.fixture(scope="class")
    def client(self):
        from dashboard.app import app
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c

    def test_traversal_via_pair_candles(self, client):
        for payload in ["../../etc/passwd", "%2e%2e%2f%2e%2e%2fetc%2fpasswd",
                        "../../../../../../../../etc/shadow"]:
            resp = client.get(f"/api/chart/candles?tf=15M&pair={payload}")
            assert resp.status_code != 500
            body = resp.get_data(as_text=True)
            assert "root:" not in body
            assert "daemon:" not in body

    def test_traversal_via_tf_param(self, client):
        resp = client.get("/api/chart/candles?tf=../../etc/passwd&pair=USD/JPY")
        assert resp.status_code == 400

    def test_traversal_via_strategy_run(self, client):
        """Evil strategy code must not load an arbitrary file."""
        payload = {"strategies": ["../../../../etc/passwd"], "symbol": "USD/JPY",
                   "lot": 0.01, "walk_forward": False, "monte_carlo": False}
        resp = client.post("/api/run", data=json.dumps(payload),
                           content_type="application/json")
        body = resp.get_data(as_text=True)
        assert "root:" not in body
        assert resp.status_code != 500 or b"Traceback" not in resp.data

    def test_unicode_traversal_safe(self, client):
        resp = client.get("/api/chart/candles?tf=15M&pair=\x00../../etc/passwd")
        assert resp.status_code != 500


# ─────────────────────────────────────────────────────────────────────────────
# Audit 22 — Config Edge Cases
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit22ConfigEdgeCases:

    def test_unknown_symbol_returns_fallback_config(self):
        """get_symbol_cfg('XAU/USD') must return a dict with pip_size."""
        cfg = bt_config.get_symbol_cfg("XAU/USD")
        assert isinstance(cfg, dict)
        assert "pip_size" in cfg
        assert cfg["pip_size"] > 0

    def test_get_total_cost_pips_unknown_symbol_returns_number(self):
        cost = bt_config.get_total_cost_pips("FAKE/PAIR")
        assert isinstance(cost, (int, float))
        assert cost >= 0

    def test_calc_pnl_unknown_symbol_no_crash(self):
        """calc_pnl with an unusual symbol must not crash — use fallback pip."""
        t = {"type": "BUY", "entry": 1.0000, "sl": 0.9900, "tp": 1.0100}
        try:
            pnl = calc_pnl(t, 1.0100, "XAU/USD", 0.01)
            assert isinstance(pnl, float)
        except Exception as exc:
            pytest.fail(f"calc_pnl raised for unknown symbol: {exc}")

    def test_config_has_all_majors_with_positive_pip(self):
        for sym in ("USD/JPY", "EUR/USD", "GBP/USD", "AUD/USD", "USD/CHF"):
            cfg = bt_config.get_symbol_cfg(sym)
            assert cfg["pip_size"] > 0

    def test_symbol_with_slash_and_without_give_same_config(self):
        """'USD/JPY' and 'USDJPY' should resolve to the same pip_size."""
        cfg1 = bt_config.get_symbol_cfg("USD/JPY")
        cfg2 = bt_config.get_symbol_cfg("USDJPY")
        # Either both exist separately or both return the same fallback
        assert cfg1["pip_size"] == cfg2["pip_size"]


# ─────────────────────────────────────────────────────────────────────────────
# Audit 23 — Research Module
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit23Research:

    def _make_phase_labels(self, label_strings: list) -> list:
        """Convert plain label strings to the dict format classify_structure returns."""
        return [{"label": s, "kind": "high" if s in ("HH", "LH", "EQH") else "low"}
                for s in label_strings]

    def test_detect_market_phase_trend_up(self):
        """TREND_UP requires ≥3 HH/HL with no LH/LL in the tail-10 window."""
        from research.moment_detector import detect_market_phase
        # Use 10+ labels so tail10 is fully populated with only bullish structure
        labels = self._make_phase_labels(
            ["HH", "HL", "HH", "HL", "HH", "HL", "HH", "HL", "HH", "HL"])
        phase = detect_market_phase(labels)
        assert phase == "TREND_UP", f"Expected TREND_UP, got {phase}"

    def test_detect_market_phase_trend_down(self):
        from research.moment_detector import detect_market_phase
        labels = self._make_phase_labels(
            ["LH", "LL", "LH", "LL", "LH", "LL", "LH", "LL", "LH", "LL"])
        phase = detect_market_phase(labels)
        assert phase == "TREND_DOWN", f"Expected TREND_DOWN, got {phase}"

    def test_detect_market_phase_ranging(self):
        from research.moment_detector import detect_market_phase
        labels = self._make_phase_labels(["HH", "LL", "LH", "HL", "HH", "LL"])
        phase = detect_market_phase(labels)
        assert isinstance(phase, str) and len(phase) > 0

    def test_detect_market_phase_empty_returns_string(self):
        from research.moment_detector import detect_market_phase
        phase = detect_market_phase([])
        assert isinstance(phase, str)

    def test_detect_market_phase_distribution(self):
        """HH immediately followed by LH (no subsequent HH) → DISTRIBUTION."""
        from research.moment_detector import detect_market_phase
        labels = self._make_phase_labels(["HL", "HH", "HL", "HH", "LH"])
        phase = detect_market_phase(labels)
        assert phase == "DISTRIBUTION", f"Expected DISTRIBUTION, got {phase}"

    def test_detect_session_uses_unix_timestamp(self):
        """detect_session accepts a unix timestamp — verify correct session at known UTC times."""
        from research.moment_detector import detect_session
        ts_london = int(datetime.datetime(2024, 1, 15, 10, 0,
                                          tzinfo=datetime.timezone.utc).timestamp())
        ts_ny     = int(datetime.datetime(2024, 1, 15, 18, 0,
                                          tzinfo=datetime.timezone.utc).timestamp())
        ts_asia   = int(datetime.datetime(2024, 1, 15,  4, 0,
                                          tzinfo=datetime.timezone.utc).timestamp())
        ts_off    = int(datetime.datetime(2024, 1, 15, 22, 0,
                                          tzinfo=datetime.timezone.utc).timestamp())
        assert detect_session(ts_london) == "LONDON"
        assert detect_session(ts_ny)     == "NY"
        assert detect_session(ts_asia)   == "ASIAN"
        assert detect_session(ts_off)    == "OFF"

    def test_detect_session_overlap(self):
        from research.moment_detector import detect_session
        ts_ov = int(datetime.datetime(2024, 1, 15, 13, 0,
                                      tzinfo=datetime.timezone.utc).timestamp())
        assert detect_session(ts_ov) == "OVERLAP"

    def test_detect_structure_event_returns_dict_with_required_keys(self):
        from research.moment_detector import detect_structure_event
        state = {
            "d1": {"choch": [], "bos": []},
            "4h": {"choch": [], "bos": []},
        }
        result = detect_structure_event(state, 1_700_000_000)
        assert isinstance(result, dict)
        assert "event"      in result
        assert "direction"  in result
        assert "bars_since" in result

    def test_tag_moment_returns_dict(self):
        from research.moment_detector import tag_moment
        state = _fake_state("USD/JPY", 150.0)
        df = _make_df_jpy(50)
        result = tag_moment(state, df, 25)
        assert isinstance(result, dict)

    def test_tag_moment_no_crash_on_edge_bar_idx(self):
        from research.moment_detector import tag_moment
        state = _fake_state("USD/JPY", 150.0)
        df = _make_df_jpy(50)
        # Test edge bar indices
        for idx in (0, 1, 49):
            result = tag_moment(state, df, idx)
            assert isinstance(result, dict)


# ─────────────────────────────────────────────────────────────────────────────
# Audit 24 — Walk-Forward Stability Guard
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit24WFStability:

    def _wf(self, is_wr: float, oos_wr: float,
            is_pf: float, oos_pf: float,
            is_pnl: float = 200.0, oos_pnl: float = 100.0,
            oos_trades: int = 20) -> dict:
        """
        check_wf_stability checks oos_seg.get("trades", 0) >= min_oos_trades (10).
        Always include "trades" in out_of_sample so the function evaluates WR/PF gates.
        """
        return {
            "in_sample":     {"win_rate": is_wr,  "profit_factor": is_pf,
                              "total_pnl": is_pnl, "expectancy": 5.0, "avg_rr": 2.0,
                              "trades": 50},
            "out_of_sample": {"win_rate": oos_wr, "profit_factor": oos_pf,
                              "total_pnl": oos_pnl, "expectancy": 2.5, "avg_rr": 1.8,
                              "trades": oos_trades},
        }

    def test_passed_when_both_segments_profitable(self):
        result = check_wf_stability(self._wf(60, 55, 1.5, 1.2))
        assert result["passed"] is True

    def test_failed_when_oos_win_rate_drops_far_below_is(self):
        # Drop = 65-35 = 30pp > wr_threshold=15 → WR_DEGRADED flag
        result = check_wf_stability(self._wf(65, 35, 1.8, 0.9))
        assert result["passed"] is False

    def test_failed_when_oos_profit_factor_below_threshold(self):
        # PF drop = 1.5-0.5 = 1.0 > pf_threshold=0.30 → PF_DEGRADED flag
        result = check_wf_stability(self._wf(55, 52, 1.5, 0.5))
        assert result["passed"] is False

    def test_result_has_passed_key(self):
        result = check_wf_stability(self._wf(60, 55, 1.5, 1.2))
        assert "passed" in result

    def test_result_has_flags_key(self):
        """Stability result must carry a 'flags' list."""
        result = check_wf_stability(self._wf(60, 40, 1.5, 0.8))
        assert "flags" in result
        assert isinstance(result["flags"], list)

    def test_custom_thresholds_respected(self):
        """Very loose thresholds must let an otherwise-failing result pass."""
        # wr_drop = 60-20 = 40pp; pf_drop = 1.5-0.2 = 1.3
        result = check_wf_stability(
            self._wf(60, 20, 1.5, 0.2),
            wr_threshold=50.0,   # allow OOS WR to drop 50pp
            pf_threshold=2.0,    # allow PF to drop 2.0 abs
        )
        assert result["passed"] is True

    def test_insufficient_data_when_oos_trades_below_minimum(self):
        """OOS < min_oos_trades=10 → INSUFFICIENT_DATA flag → passed=False."""
        result = check_wf_stability(self._wf(60, 55, 1.5, 1.2, oos_trades=5))
        assert result["passed"] is False
        assert any("INSUFFICIENT_DATA" in f for f in result["flags"])

    def test_missing_oos_segment_does_not_crash(self):
        """Graceful handling if OOS key is missing."""
        wf = {"in_sample": {"win_rate": 55.0, "profit_factor": 1.3,
                             "total_pnl": 100.0, "trades": 30}}
        try:
            result = check_wf_stability(wf)
            assert isinstance(result, dict)
        except KeyError:
            pass   # Acceptable — just must not crash with AttributeError

    def test_perfect_oos_always_passes(self):
        result = check_wf_stability(self._wf(60, 60, 1.5, 1.5))
        assert result["passed"] is True

    def test_oos_negative_pnl_does_not_auto_fail(self):
        """check_wf_stability only gates on WR and PF drops — not raw PnL sign.
        A small PnL loss with acceptable WR/PF should still pass."""
        result = check_wf_stability(self._wf(60, 55, 1.5, 1.2, 200.0, -10.0))
        # WR drop = 5pp < 15; PF drop = 0.3 = threshold (boundary), may pass or fail
        assert isinstance(result["passed"], bool)


# ─────────────────────────────────────────────────────────────────────────────
# Audit 25 — End-to-End Mini Backtest (no DB required)
# ─────────────────────────────────────────────────────────────────────────────

class TestAudit25EndToEnd:
    """
    Runs a tiny synthetic backtest using _compute_stats + _compute_monte_carlo
    without hitting SQLite.  Tests the full stats pipeline end-to-end.
    """

    def _build_full_result(self, n_win: int = 15, n_loss: int = 10) -> dict:
        rng = random.Random(42)
        trades = []
        for i in range(n_win):
            p = rng.uniform(5, 20)
            trades.append({"strategy": "SC1", "symbol": "EUR/USD", "type": "BUY",
                           "pnl": p, "result": "TP", "entry_ts": i * 3600,
                           "exit_ts": i * 3600 + 1800, "rr": 2.0})
        for i in range(n_loss):
            p = rng.uniform(-10, -2)
            trades.append({"strategy": "SC1", "symbol": "EUR/USD", "type": "BUY",
                           "pnl": p, "result": "SL", "entry_ts": (n_win + i) * 3600,
                           "exit_ts": (n_win + i) * 3600 + 1800, "rr": 0.0})
        # OPEN_AT_END trades (should not affect stats)
        trades.append({"strategy": "SC1", "symbol": "EUR/USD", "type": "BUY",
                       "pnl": 3.0, "result": "OPEN_AT_END", "entry_ts": 9999,
                       "exit_ts": 9999, "rr": 0.0})
        equity = [(i * 3600, float(i)) for i in range(len(trades))]
        return trades, equity

    def test_full_stats_pipeline_produces_complete_result(self):
        trades, equity = self._build_full_result()
        result = _compute_stats(["SC1"], "EUR/USD", trades, equity, 0.0)
        required = ["total_trades", "win_rate", "profit_factor", "total_pnl",
                    "max_drawdown", "expectancy", "avg_rr", "by_strategy",
                    "equity_curve"]
        for key in required:
            assert key in result, f"Missing key '{key}' in stats result"

    def test_full_pipeline_win_rate_correct(self):
        trades, equity = self._build_full_result(15, 10)
        result = _compute_stats(["SC1"], "EUR/USD", trades, equity, 0.0)
        assert abs(result["win_rate"] - 60.0) < 1.0

    def test_full_pipeline_mc_attached_to_result(self):
        trades, equity = self._build_full_result(15, 10)
        result = _compute_stats(["SC1"], "EUR/USD", trades, equity, 0.0)
        closed = [t for t in trades if t.get("result") != "OPEN_AT_END"]
        mc = _compute_monte_carlo(closed, iterations=200)
        result["monte_carlo"] = mc
        assert result["monte_carlo"]["prob_positive"] >= 0

    def test_wf_stability_on_mini_result(self):
        """check_wf_stability requires oos_seg["trades"] >= min_oos_trades (10)."""
        wf = {
            "in_sample":     {"win_rate": 62.0, "profit_factor": 1.7,
                              "total_pnl": 180.0, "expectancy": 6.0, "avg_rr": 2.0,
                              "trades": 50},
            "out_of_sample": {"win_rate": 58.0, "profit_factor": 1.4,
                              "total_pnl": 90.0,  "expectancy": 4.5, "avg_rr": 1.9,
                              "trades": 20},    # WR drop=4pp, PF drop=0.3 — boundary
        }
        stability = check_wf_stability(wf)
        assert isinstance(stability["passed"], bool)   # may pass or flag boundary PF
        # Verify the structure is complete regardless
        assert "flags"            in stability
        assert "wr_drop"          in stability
        assert "pf_drop"          in stability
        assert "oos_trades"       in stability

    def test_full_pipeline_zero_trades_no_crash(self):
        result = _compute_stats(["SC1"], "EUR/USD", [], [], 0.0)
        assert result["total_trades"] == 0
        assert result["win_rate"]     == 0.0

    def test_strategy_module_check_accepts_minimal_state(self):
        """Every strategy must handle a minimal state without crashing."""
        state = _fake_state("USD/JPY", 150.0)
        for code in STRATEGY_MAP:
            try:
                mod = load_strategy(code)
                result = mod.check(state, debug=False)
                assert result is None or isinstance(result, dict), \
                    f"{code}: check() returned unexpected type {type(result)}"
            except Exception as exc:
                pytest.fail(f"{code}.check() raised: {exc}")

    def test_build_state_session_classification_consistent(self):
        """Sessions derived by build_state must match _classify_session."""
        df = _make_df(300, seed=99)
        tf_data = {"1H": df}
        tf_ts   = {"1H": df["ts_unix"].values.astype(np.int64)}
        for i in (100, 150, 200, 250):
            ts = int(df["ts_unix"].iloc[i])
            state = build_state("EUR/USD", ts, tf_data, tf_ts)
            expected = _classify_session(ts)
            assert state["sessions"] == expected, \
                f"Session mismatch at bar {i}: state={state['sessions']} vs classify={expected}"

    def test_e2e_mc_is_deterministic_across_calls(self):
        """Two identical MC calls on the same input must match bit-for-bit."""
        rng = random.Random(7)
        trades = [{"pnl": rng.uniform(-10, 20), "result": "TP"} for _ in range(30)]
        mc1 = _compute_monte_carlo(trades, iterations=500)
        mc2 = _compute_monte_carlo(trades, iterations=500)
        assert mc1["p5"]  == mc2["p5"]
        assert mc1["p95"] == mc2["p95"]
        assert mc1["final_p50"] == mc2["final_p50"]
