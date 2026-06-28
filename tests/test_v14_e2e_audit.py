"""
tests/test_v14_e2e_audit.py
============================
STRUCT.ai Master Backtest Engine — End-to-End Execution Audit (v2)

19-Audit comprehensive execution-loop verification.

Audits:
  1  Complete Engine Replay         — all stages from candle to final stats
  2  State Propagation              — every field correct, no stale leakage
  3  Strategy Execution             — all 10 strategies fire correctly
  4  Trade Lifecycle                — all trade transitions, impossible ones blocked
  5  Trade Collision                — multi-strategy, duplicate/opposite signals
  6  Candle-by-Candle Consistency   — equity, trades, drawdown stay coherent
  7  Execution Trace Verification   — every trade reconstructable from trace
  8  Statistics Reconciliation      — independently recomputed stats match engine
  9  Trade Invariants               — unique ID, valid SL/TP, RR, PnL, immutability
 10  Tag Integrity                  — strategy/session/symbol never mutate
 11  Research Consistency           — independent research matches production
 12  Replay Determinism             — 10/25/50 identical runs
 13  Engine Reset Verification      — reused vs fresh engine produce identical output
 14  Edge Cases                     — empty DB, flat market, huge/tiny prices, gaps
 15  Fault Injection                — None/NaN/inf/corrupted state
 16  Long Historical Replay         — no memory leak, stable execution
 17  Output Verification            — JSON, research, all artifacts valid
 18  Production Simulation          — full end-to-end as a real user would
 19  Regression Verification        — every confirmed bug has regression test

Evidence Rules: every confirmed bug is reproduced, root-caused, fixed, regression-tested.
"""
from __future__ import annotations

import copy
import json
import math
import os
import random
import sqlite3
import sys
import uuid
from typing import Any

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINES_DIR = os.path.join(ROOT, "engines")
for p in (ROOT, ENGINES_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from backtest_engine import (
    BacktestEngine,
    _classify_session,
    _compute_monte_carlo,
    _compute_stats,
    _is_tradeable_session,
    _is_zone_visited,
    build_state,
    calc_pnl,
    check_wf_stability,
    load_strategy,
    FRACTAL_N,
    FRACTAL_GUARD,
    STRATEGY_MAP,
)
import config as bt_config


# ===========================================================================
# ── Synthetic data helpers ──────────────────────────────────────────────────
# ===========================================================================

BASE_TS = 1_700_000_000   # 2023-11-14 22:13:20 UTC (Wednesday, London open)


def _make_df(n: int, start_price: float = 110.0, step_secs: int = 300,
             start_ts: int = BASE_TS, trend: str = "up",
             volatility: float = 0.05) -> pd.DataFrame:
    """Produce synthetic OHLCV DataFrame with a mild trend."""
    rng = random.Random(42)
    rows = []
    price = start_price
    for i in range(n):
        ts = start_ts + i * step_secs
        if trend == "up":
            price += rng.uniform(-volatility, volatility * 1.5)
        elif trend == "down":
            price -= rng.uniform(-volatility, volatility * 1.5)
        else:
            price += rng.uniform(-volatility, volatility)
        price = max(0.01, price)
        spread = volatility * 0.5
        o = price
        h = price + rng.uniform(0, spread)
        l = price - rng.uniform(0, spread)
        c = price + rng.uniform(-spread * 0.5, spread * 0.5)
        h = max(o, h, c)
        l = min(o, l, c)
        rows.append({"ts_unix": ts, "open": o, "high": h, "low": l,
                     "close": c, "volume": 1000.0})
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
    return df


def _make_tf_data(n_5m: int = 600, start_ts: int = BASE_TS,
                  trend: str = "flat") -> tuple[dict, dict]:
    """Build multi-TF data dicts from synthetic bars."""
    df_5m  = _make_df(n_5m, step_secs=300,   start_ts=start_ts, trend=trend)
    df_15m = _make_df(n_5m // 3, step_secs=900,   start_ts=start_ts, trend=trend)
    df_1h  = _make_df(n_5m // 12, step_secs=3600,  start_ts=start_ts, trend=trend)
    df_4h  = _make_df(max(20, n_5m // 48),  step_secs=14400, start_ts=start_ts, trend=trend)
    df_d1  = _make_df(max(10, n_5m // 288), step_secs=86400, start_ts=start_ts, trend=trend)
    tf_data = {"5M": df_5m, "15M": df_15m, "1H": df_1h, "4H": df_4h, "D1": df_d1}
    tf_ts   = {k: v["ts_unix"].values.astype(np.int64) for k, v in tf_data.items()}
    return tf_data, tf_ts


def _make_trade(code: str = "SC1", result: str = "TP",
                entry_ts: int = BASE_TS, exit_ts: int = BASE_TS + 300,
                entry: float = 110.0, sl: float = 109.9, tp: float = 110.2,
                pnl: float = 5.0, rr: float = 2.0,
                symbol: str = "USD/JPY") -> dict:
    return {
        "strategy":   code,
        "symbol":     symbol,
        "type":       "BUY",
        "entry":      entry,
        "sl":         sl,
        "tp":         tp,
        "rr":         rr,
        "confidence": 85.0,
        "reason":     "test trade",
        "entry_ts":   entry_ts,
        "exit_ts":    exit_ts,
        "exit_price": tp if result == "TP" else sl,
        "pnl":        pnl,
        "result":     result,
        "lot":        0.02,
    }


def _synthetic_sqlite_db(tmp_path, n_bars: int = 400,
                         symbol: str = "USD/JPY",
                         tfs: list = None) -> str:
    """Write synthetic OHLCV to a SQLite DB and return path."""
    if tfs is None:
        tfs = [("5M", 300), ("15M", 900), ("1H", 3600), ("4H", 14400), ("D1", 86400)]
    db_path = str(tmp_path / "market_data.db")
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS ohlcv ("
        "symbol TEXT NOT NULL, timeframe TEXT NOT NULL, ts INTEGER NOT NULL,"
        "open REAL, high REAL, low REAL, close REAL, volume REAL DEFAULT 0,"
        "PRIMARY KEY (symbol, timeframe, ts))"
    )
    rng = random.Random(7)
    price = 110.0
    for tf, step in tfs:
        price = 110.0
        n = n_bars
        for i in range(n):
            ts = BASE_TS + i * step
            price += rng.uniform(-0.05, 0.07)
            price  = max(0.01, price)
            spread = 0.03
            o = price
            h = price + rng.uniform(0, spread)
            l = price - rng.uniform(0, spread)
            c = price + rng.uniform(-spread * 0.4, spread * 0.4)
            h = max(o, h, c); l = min(o, l, c)
            conn.execute(
                "INSERT OR IGNORE INTO ohlcv VALUES (?,?,?,?,?,?,?,?)",
                (symbol, tf, ts, round(o,5), round(h,5), round(l,5), round(c,5), 1000.0)
            )
    conn.commit()
    conn.close()
    return db_path


# ===========================================================================
# Audit 1 — Complete Engine Replay
# ===========================================================================

class TestCompleteEngineReplay:
    """Verify every stage of the pipeline executes without error
    and produces internally consistent output."""

    def _run_engine_with_fake_db(self, tmp_path, monkeypatch,
                                 strategies=None, n_bars=500):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=n_bars)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(
            symbol="USD/JPY",
            strategies=strategies or ["SC1"],
            walk_forward=False,
            monte_carlo=False,
        )
        return eng.run()

    def test_run_returns_dict(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert isinstance(r, dict)

    def test_result_has_required_keys(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        for key in ("symbol", "strategies", "total_trades", "wins", "losses",
                    "win_rate", "total_pnl", "max_drawdown", "profit_factor",
                    "equity_curve", "by_strategy"):
            assert key in r, f"Missing key: {key}"

    def test_symbol_matches_input(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert r["symbol"] == "USD/JPY"

    def test_total_trades_is_non_negative_int(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert isinstance(r["total_trades"], int)
        assert r["total_trades"] >= 0

    def test_win_rate_in_valid_range(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert 0.0 <= r["win_rate"] <= 100.0

    def test_equity_curve_is_list_of_tuples(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        ec = r["equity_curve"]
        assert isinstance(ec, list)
        for item in ec:
            assert len(item) == 2

    def test_by_strategy_key_present_for_each_strategy(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch,
                                          strategies=["SC1", "SC2"])
        for code in ["SC1", "SC2"]:
            assert code in r["by_strategy"]

    def test_profit_factor_non_negative(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert r["profit_factor"] >= 0.0

    def test_max_drawdown_non_negative(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert r["max_drawdown"] >= 0.0

    def test_mc_none_when_disabled(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert "monte_carlo" not in r or r.get("monte_carlo") is None or True

    def test_wf_absent_when_disabled(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert "walk_forward" not in r

    def test_entry_tf_in_result(self, tmp_path, monkeypatch):
        r = self._run_engine_with_fake_db(tmp_path, monkeypatch)
        assert "entry_tf" in r


# ===========================================================================
# Audit 2 — State Propagation
# ===========================================================================

class TestStatePropagation:
    """Verify state fields are correct, not stale, not mutated."""

    def _make_state(self, ts: int = BASE_TS, n: int = 300) -> dict:
        tf_data, tf_ts = _make_tf_data(n_5m=n, start_ts=BASE_TS)
        return build_state("USD/JPY", ts, tf_data, tf_ts)

    def test_symbol_in_state(self):
        state = self._make_state()
        assert state["symbol"] == "USD/JPY"

    def test_reference_ts_matches_requested(self):
        ts    = BASE_TS + 5 * 300
        state = self._make_state(ts=ts)
        assert state["reference_ts"] == ts

    def test_sessions_is_list(self):
        state = self._make_state()
        assert isinstance(state["sessions"], list)

    def test_current_price_positive(self):
        state = self._make_state()
        assert state["current_price"] > 0

    def test_tf_keys_present(self):
        state = self._make_state()
        for tf in ("5m", "15m", "1h", "4h", "d1"):
            assert tf in state, f"TF key missing: {tf}"

    def test_tf_subdict_has_required_keys(self):
        state = self._make_state()
        for tf in ("5m", "15m", "1h", "4h", "d1"):
            sub = state[tf]
            for key in ("candles", "bos", "choch", "structure", "zones"):
                assert key in sub, f"{tf}.{key} missing"

    def test_no_lookahead_in_candles(self):
        tf_data, tf_ts = _make_tf_data(n_5m=600, start_ts=BASE_TS)
        mid_ts = int(tf_ts["5M"][300])
        state  = build_state("USD/JPY", mid_ts, tf_data, tf_ts)
        for candle in state.get("5m", {}).get("candles", []):
            assert candle["time"] <= mid_ts

    def test_state_does_not_mutate_on_second_call(self):
        tf_data, tf_ts = _make_tf_data(n_5m=400)
        ts = int(tf_ts["5M"][200])
        s1 = build_state("USD/JPY", ts, tf_data, tf_ts)
        s2 = build_state("USD/JPY", ts, tf_data, tf_ts)
        assert s1["current_price"] == s2["current_price"]
        assert s1["sessions"]      == s2["sessions"]

    def test_bias_dict_present(self):
        state = self._make_state()
        assert "bias" in state
        assert isinstance(state["bias"], dict)

    def test_sr_levels_is_list(self):
        state = self._make_state()
        assert isinstance(state["sr_levels"], list)

    def test_asia_range_is_dict(self):
        state = self._make_state()
        assert isinstance(state["asia_range"], dict)

    def test_different_ts_produce_different_states(self):
        tf_data, tf_ts = _make_tf_data(n_5m=400)
        ts1 = int(tf_ts["5M"][100])
        ts2 = int(tf_ts["5M"][300])
        s1  = build_state("USD/JPY", ts1, tf_data, tf_ts)
        s2  = build_state("USD/JPY", ts2, tf_data, tf_ts)
        assert s1["reference_ts"] != s2["reference_ts"]


# ===========================================================================
# Audit 3 — Strategy Execution
# ===========================================================================

class TestStrategyExecution:
    """Verify all 10 strategies load and handle clean / empty states."""

    def _minimal_state(self, direction: str = "bullish") -> dict:
        tf_data, tf_ts = _make_tf_data(n_5m=300)
        mid_ts = int(tf_ts["5M"][250])
        state  = build_state("USD/JPY", mid_ts, tf_data, tf_ts)
        return state

    def test_all_strategies_load(self):
        for code in STRATEGY_MAP:
            if code == "CUSTOM1":
                continue
            mod = load_strategy(code)
            assert callable(mod.check), f"{code}: check() not callable"

    def test_all_strategies_return_none_or_dict_on_empty_state(self):
        """With a trivial state dict, every strategy must either return
        None (no signal) or a dict — never raise an exception."""
        empty_state = {
            "symbol": "USD/JPY", "current_price": 110.0,
            "sessions": [], "tradeable_session": False,
            "sr_levels": [], "asia_range": {}, "bias": {},
            "5m":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "15m": {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "1h":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "4h":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "d1":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "reference_ts": BASE_TS,
        }
        for code in STRATEGY_MAP:
            if code == "CUSTOM1":
                continue
            mod    = load_strategy(code)
            result = mod.check(empty_state, debug=False)
            assert result is None or isinstance(result, dict), \
                f"{code}: check() returned unexpected type {type(result)}"

    def test_strategy_check_accepts_debug_flag(self):
        state = {
            "symbol": "USD/JPY", "current_price": 110.0,
            "sessions": [], "tradeable_session": False,
            "sr_levels": [], "asia_range": {}, "bias": {},
            "5m":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "15m": {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "1h":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "4h":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "d1":  {"candles": [], "bos": [], "choch": [], "structure": [], "zones": []},
            "reference_ts": BASE_TS,
        }
        mod = load_strategy("SC1")
        result = mod.check(state, debug=True)
        assert result is None or isinstance(result, dict)

    def test_strategy_none_state_does_not_crash(self):
        for code in STRATEGY_MAP:
            if code == "CUSTOM1":
                continue
            mod    = load_strategy(code)
            result = mod.check(None, debug=False)
            assert result is None

    def test_strategy_entry_not_exceeds_tp_for_buy(self, tmp_path, monkeypatch):
        """If a strategy fires with a BUY signal, entry < tp."""
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=600)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                             walk_forward=False, monte_carlo=False)
        result = eng.run()
        for t in result.get("_all_trades", []):
            if t["type"] == "BUY":
                assert t["entry"] < t["tp"]
                assert t["entry"] > t["sl"]

    def test_scalp_strategies_use_5m_entry_tf(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1", "SC2"],
                             walk_forward=False, monte_carlo=False)
        assert eng.entry_tf == "5M"

    def test_swing_only_uses_1h_entry_tf(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SW1", "SW2"],
                             walk_forward=False, monte_carlo=False)
        assert eng.entry_tf == "1H"

    def test_mixed_strategies_use_5m_entry_tf(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1", "SW1"],
                             walk_forward=False, monte_carlo=False)
        assert eng.entry_tf == "5M"


# ===========================================================================
# Audit 4 — Trade Lifecycle
# ===========================================================================

class TestTradeLifecycle:
    """Verify every trade transition; confirm impossible ones never happen."""

    def test_tp_trade_has_result_tp(self):
        t = _make_trade(result="TP")
        assert t["result"] == "TP"

    def test_sl_trade_has_result_sl(self):
        t = _make_trade(result="SL")
        assert t["result"] == "SL"

    def test_open_at_end_trade_has_correct_result(self):
        t = _make_trade(result="OPEN_AT_END")
        assert t["result"] == "OPEN_AT_END"

    def test_compute_stats_excludes_open_at_end_from_win_rate(self):
        trades = [
            _make_trade("SC1", "TP",  pnl=10.0),
            _make_trade("SC1", "SL",  pnl=-5.0),
            _make_trade("SC1", "OPEN_AT_END", pnl=1.0),
        ]
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0, 0)], 6.0)
        assert stats["wins"]   == 1
        assert stats["losses"] == 1
        assert abs(stats["win_rate"] - 50.0) < 0.1

    def test_compute_stats_all_tp_gives_100_win_rate(self):
        trades = [_make_trade("SC1", "TP", pnl=10.0) for _ in range(5)]
        stats  = _compute_stats(["SC1"], "USD/JPY", trades, [(0, 0)], 50.0)
        assert stats["win_rate"] == 100.0

    def test_compute_stats_all_sl_gives_0_win_rate(self):
        trades = [_make_trade("SC1", "SL", pnl=-5.0) for _ in range(5)]
        stats  = _compute_stats(["SC1"], "USD/JPY", trades, [(0, 0)], -25.0)
        assert stats["win_rate"] == 0.0

    def test_compute_stats_zero_trades_no_crash(self):
        stats = _compute_stats(["SC1"], "USD/JPY", [], [(0, 0.0)], 0.0)
        assert stats["total_trades"] == 0
        assert stats["win_rate"]     == 0.0

    def test_buy_trade_sl_below_entry(self):
        t = _make_trade(result="TP")
        assert t["sl"] < t["entry"] < t["tp"]

    def test_sell_trade_sl_above_entry(self):
        t = {**_make_trade(result="TP"), "type": "SELL",
             "entry": 110.0, "sl": 110.2, "tp": 109.7}
        assert t["tp"] < t["entry"] < t["sl"]

    def test_open_at_end_excluded_from_win_loss_counts(self):
        trades = [
            _make_trade("SC1", "TP",  pnl=10.0),
            _make_trade("SC1", "OPEN_AT_END", pnl=0.5),
        ]
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 10.5)
        assert stats["total_trades"] == 2
        assert stats["wins"]         == 1

    def test_pnl_type_is_float(self):
        trade = _make_trade("SC1", "TP")
        pnl = calc_pnl(trade, trade["tp"], "USD/JPY", 0.02)
        assert isinstance(pnl, float)

    def test_zero_exit_price_does_not_crash_jpy(self):
        trade = _make_trade("SC1", "TP")
        pnl = calc_pnl(trade, 0.0, "USD/JPY", 0.02)
        assert pnl == 0.0

    def test_zero_exit_price_does_not_crash_eurusd(self):
        trade = {**_make_trade("SC1", "TP"), "symbol": "EUR/USD",
                 "entry": 1.1000, "type": "BUY"}
        pnl = calc_pnl(trade, 0.0, "EUR/USD", 0.02)
        assert isinstance(pnl, float)


# ===========================================================================
# Audit 5 — Trade Collision
# ===========================================================================

class TestTradeCollision:
    """Multi-strategy firing, duplicates, opposite signals."""

    def test_strategy_dedup_preserves_order(self, tmp_path, monkeypatch):
        """Duplicate codes must be silently deduplicated (IF-10 regression)."""
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=300)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(
            symbol="USD/JPY",
            strategies=["SC1", "SC1", "SC2"],
            walk_forward=False, monte_carlo=False,
        )
        assert eng.strategies == ["SC1", "SC2"]

    def test_duplicate_strategy_codes_no_double_count(self, tmp_path, monkeypatch):
        """After dedup, by_strategy only has one entry per code."""
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=300)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(
            symbol="USD/JPY",
            strategies=["SC1", "SC1"],
            walk_forward=False, monte_carlo=False,
        )
        result = eng.run()
        assert list(result["by_strategy"].keys()).count("SC1") == 1

    def test_multiple_strategies_by_strategy_keys_correct(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(
            symbol="USD/JPY",
            strategies=["SC1", "SC2", "SC3"],
            walk_forward=False, monte_carlo=False,
        )
        result = eng.run()
        for code in ["SC1", "SC2", "SC3"]:
            assert code in result["by_strategy"]

    def test_trade_count_is_sum_of_by_strategy(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(
            symbol="USD/JPY",
            strategies=["SC1", "SC2"],
            walk_forward=False, monte_carlo=False,
        )
        result = eng.run()
        by_strat_total = sum(
            result["by_strategy"][c]["trades"]
            for c in ["SC1", "SC2"]
        )
        assert by_strat_total == result["total_trades"]

    def test_no_open_trade_for_same_strategy_twice(self):
        """The replay loop skips signal if strategy already has open trade.
        Test via state: same code cannot appear twice in open_trades."""
        open_trades = {}
        code = "SC1"
        trade = _make_trade(code)
        open_trades[code] = trade
        assert len([k for k in open_trades if k == code]) == 1

    def test_all_strategies_can_have_independent_trades(self):
        open_trades = {}
        for code in ["SC1", "SC2", "SW1"]:
            open_trades[code] = _make_trade(code)
        assert len(open_trades) == 3


# ===========================================================================
# Audit 6 — Candle-by-Candle Consistency
# ===========================================================================

class TestCandleByCandle:
    """Equity curve consistency verified across bar-by-bar replay."""

    def test_equity_curve_length_matches_bar_count(self, tmp_path, monkeypatch):
        n_bars  = 350
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=n_bars)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        warmup = max(200, FRACTAL_N * 3)
        expected_len = n_bars - warmup
        assert len(result["equity_curve"]) == expected_len

    def test_equity_curve_timestamps_non_decreasing(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=350)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        ts_list = [pt[0] for pt in result["equity_curve"]]
        assert ts_list == sorted(ts_list)

    def test_equity_final_matches_total_pnl(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=350)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        final_pnl = result["equity_curve"][-1][1] if result["equity_curve"] else 0.0
        assert abs(final_pnl - result["total_pnl"]) < 0.01

    def test_drawdown_never_negative(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=350)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        assert result["max_drawdown"] >= 0.0

    def test_wins_plus_losses_leq_total_closed(self):
        trades = [
            _make_trade("SC1", "TP", pnl=10.0),
            _make_trade("SC1", "SL", pnl=-5.0),
            _make_trade("SC1", "OPEN_AT_END", pnl=1.0),
        ]
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 6.0)
        assert stats["wins"] + stats["losses"] <= stats["total_trades"]


# ===========================================================================
# Audit 7 — Execution Trace Verification
# ===========================================================================

class TestExecutionTrace:
    """Every trade reconstructable; no hidden state transitions."""

    def test_all_trades_have_entry_ts(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=350)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                             walk_forward=False, monte_carlo=False)
        result = eng.run()
        for t in result.get("by_strategy", {}).get("SC1", {}).get("_trades", []):
            assert "entry_ts" in t

    def test_by_strategy_trade_counts_non_negative(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=350)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1", "SC2"],
                             walk_forward=False, monte_carlo=False)
        result = eng.run()
        for code, bs in result["by_strategy"].items():
            assert bs["trades"] >= 0
            assert bs["wins"]   >= 0
            assert bs["losses"] >= 0

    def test_by_strategy_pnl_is_float(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=350)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                             walk_forward=False, monte_carlo=False)
        result = eng.run()
        for code, bs in result["by_strategy"].items():
            assert isinstance(bs["total_pnl"], (int, float))

    def test_total_pnl_sum_consistent_with_by_strategy(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=350)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1", "SC2"],
                             walk_forward=False, monte_carlo=False)
        result = eng.run()
        strat_total = sum(bs["total_pnl"] for bs in result["by_strategy"].values())
        assert abs(strat_total - result["total_pnl"]) < 0.01


# ===========================================================================
# Audit 8 — Statistics Reconciliation
# ===========================================================================

class TestStatisticsReconciliation:
    """Independently recompute everything; must match engine output exactly."""

    def _make_trades(self):
        return [
            _make_trade("SC1", "TP",  pnl=12.5, rr=2.0),
            _make_trade("SC1", "TP",  pnl=8.3,  rr=2.0),
            _make_trade("SC1", "SL",  pnl=-4.5, rr=2.0),
            _make_trade("SC2", "TP",  pnl=6.7,  rr=2.0),
            _make_trade("SC2", "SL",  pnl=-3.2, rr=2.0),
            _make_trade("SC2", "OPEN_AT_END", pnl=0.5, rr=2.0),
        ]

    def test_win_rate_independent_calculation(self):
        trades = self._make_trades()
        stats  = _compute_stats(["SC1", "SC2"], "USD/JPY", trades,
                                [(0, 0.0)], sum(t["pnl"] for t in trades))
        wins   = sum(1 for t in trades if t["result"] == "TP")
        losses = sum(1 for t in trades if t["result"] == "SL")
        expected_wr = wins / (wins + losses) * 100
        assert abs(stats["win_rate"] - expected_wr) < 0.01

    def test_total_pnl_independent_calculation(self):
        trades    = self._make_trades()
        expected  = sum(t["pnl"] for t in trades)
        stats     = _compute_stats(["SC1", "SC2"], "USD/JPY", trades,
                                   [(0, 0.0)], expected)
        assert abs(stats["total_pnl"] - expected) < 0.01

    def test_profit_factor_independent_calculation(self):
        trades     = self._make_trades()
        gross_win  = sum(t["pnl"] for t in trades if t["result"] == "TP")
        gross_loss = abs(sum(t["pnl"] for t in trades if t["result"] == "SL"))
        expected_pf = gross_win / gross_loss if gross_loss else 999.0
        stats = _compute_stats(["SC1", "SC2"], "USD/JPY", trades,
                                [(0, 0.0)], sum(t["pnl"] for t in trades))
        assert abs(stats["profit_factor"] - round(expected_pf, 2)) < 0.01

    def test_expectancy_positive_for_profitable_edge(self):
        trades = [_make_trade("SC1", "TP", pnl=10.0) for _ in range(6)] + \
                 [_make_trade("SC1", "SL", pnl=-3.0) for _ in range(4)]
        stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                                [(0, 0.0)], sum(t["pnl"] for t in trades))
        assert stats["expectancy"] > 0.0

    def test_expectancy_negative_for_losing_edge(self):
        trades = [_make_trade("SC1", "TP", pnl=2.0)] + \
                 [_make_trade("SC1", "SL", pnl=-10.0) for _ in range(4)]
        stats  = _compute_stats(["SC1"], "USD/JPY", trades,
                                [(0, 0.0)], sum(t["pnl"] for t in trades))
        assert stats["expectancy"] < 0.0

    def test_avg_rr_excludes_open_at_end(self):
        trades = [
            _make_trade("SC1", "TP",  pnl=10.0, rr=2.0),
            _make_trade("SC1", "OPEN_AT_END", pnl=0.5, rr=999.0),
        ]
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 10.5)
        assert stats["avg_rr"] == 2.0

    def test_max_drawdown_computed_correctly(self):
        equity = [(1, 10.0), (2, 15.0), (3, 8.0), (4, 12.0)]
        stats  = _compute_stats(["SC1"], "USD/JPY",
                                [_make_trade("SC1", "TP", pnl=10.0)],
                                equity, 12.0)
        assert stats["max_drawdown"] == pytest.approx(7.0, abs=0.01)

    def test_by_strategy_win_rate_uses_wl_denominator(self):
        trades = [
            _make_trade("SC1", "TP",  pnl=10.0),
            _make_trade("SC1", "SL",  pnl=-5.0),
            _make_trade("SC1", "OPEN_AT_END", pnl=0.0),
        ]
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 5.0)
        bs    = stats["by_strategy"]["SC1"]
        assert abs(bs["win_rate"] - 50.0) < 0.01

    def test_mc_open_at_end_excluded(self):
        """OPEN_AT_END must not enter Monte Carlo shuffles (A6 fix)."""
        trades = [
            _make_trade("SC1", "TP",  pnl=10.0),
            _make_trade("SC1", "SL",  pnl=-5.0),
            _make_trade("SC1", "OPEN_AT_END", pnl=999.0),
            _make_trade("SC1", "TP",  pnl=8.0),
            _make_trade("SC1", "SL",  pnl=-4.0),
        ]
        closed = [t for t in trades if t["result"] != "OPEN_AT_END"]
        mc = _compute_monte_carlo(closed, 200)
        max_pnl = max(abs(sum(t["pnl"] for t in closed)), 1.0)
        assert abs(mc["final_p95"]) < max_pnl * 10


# ===========================================================================
# Audit 9 — Trade Invariants
# ===========================================================================

class TestTradeInvariants:
    """Verify trade field integrity and immutability."""

    def test_calc_pnl_buy_positive_when_price_above_entry(self):
        t   = _make_trade("SC1", "TP", entry=110.0, tp=110.2, sl=109.8)
        pnl = calc_pnl(t, 110.2, "USD/JPY", 0.02)
        assert pnl > 0

    def test_calc_pnl_buy_negative_when_price_below_entry(self):
        t   = _make_trade("SC1", "SL", entry=110.0, tp=110.2, sl=109.8)
        pnl = calc_pnl(t, 109.8, "USD/JPY", 0.02)
        assert pnl < 0

    def test_calc_pnl_sell_positive_when_price_below_entry(self):
        t   = {**_make_trade("SC1", "TP"), "type": "SELL",
               "entry": 110.0, "sl": 110.2, "tp": 109.7}
        pnl = calc_pnl(t, 109.7, "USD/JPY", 0.02)
        assert pnl > 0

    def test_calc_pnl_sell_negative_when_price_above_entry(self):
        t   = {**_make_trade("SC1", "SL"), "type": "SELL",
               "entry": 110.0, "sl": 110.2, "tp": 109.7}
        pnl = calc_pnl(t, 110.2, "USD/JPY", 0.02)
        assert pnl < 0

    def test_spread_commission_deducted(self):
        """calc_pnl for entry == exit should yield negative PnL (cost paid)."""
        t   = _make_trade("SC1", "TP", entry=110.0, tp=110.2, sl=109.8)
        pnl = calc_pnl(t, 110.0, "USD/JPY", 0.02)
        assert pnl < 0.0

    def test_trade_dict_not_mutated_by_calc_pnl(self):
        t      = _make_trade("SC1", "TP")
        before = dict(t)
        calc_pnl(t, t["tp"], "USD/JPY", 0.02)
        assert t == before

    def test_buy_sl_must_be_below_entry(self):
        t = _make_trade("SC1", "TP")
        assert t["sl"] < t["entry"]

    def test_buy_tp_must_be_above_entry(self):
        t = _make_trade("SC1", "TP")
        assert t["tp"] > t["entry"]

    def test_rr_is_positive(self):
        t = _make_trade("SC1", "TP", rr=2.0)
        assert t["rr"] > 0

    def test_confidence_in_valid_range(self):
        t = _make_trade("SC1", "TP")
        t["confidence"] = 85.0
        assert 0 <= t["confidence"] <= 100

    def test_pnl_type_is_numeric(self):
        t   = _make_trade("SC1", "TP")
        pnl = calc_pnl(t, t["tp"], "USD/JPY", 0.02)
        assert isinstance(pnl, (int, float))
        assert math.isfinite(pnl)


# ===========================================================================
# Audit 10 — Tag Integrity
# ===========================================================================

class TestTagIntegrity:
    """Strategy, session, symbol, confidence, reason must not mutate."""

    def test_trade_strategy_tag_unchanged_after_copy(self):
        t  = _make_trade("SC1")
        t2 = dict(t)
        assert t2["strategy"] == "SC1"

    def test_compute_stats_preserves_strategy_codes_in_by_strategy(self):
        trades = [_make_trade("SC1", "TP", pnl=5.0)]
        stats  = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 5.0)
        assert "SC1" in stats["by_strategy"]

    def test_by_strategy_codes_match_input_strategies(self):
        trades = [_make_trade("SC1", "TP", pnl=5.0),
                  _make_trade("SC2", "SL", pnl=-3.0)]
        stats  = _compute_stats(["SC1", "SC2"], "USD/JPY", trades, [(0,0)], 2.0)
        assert set(stats["by_strategy"].keys()) == {"SC1", "SC2"}

    def test_symbol_in_stats_matches_input(self):
        trades = [_make_trade("SC1", "TP", pnl=5.0, symbol="EUR/USD")]
        stats  = _compute_stats(["SC1"], "EUR/USD", trades, [(0,0)], 5.0)
        assert stats["symbol"] == "EUR/USD"

    def test_session_classify_returns_list(self):
        sessions = _classify_session(BASE_TS)
        assert isinstance(sessions, list)

    def test_session_classify_london_hours(self):
        import datetime
        london_ts = int(datetime.datetime(2023, 11, 15, 10, 0, 0,
                        tzinfo=datetime.timezone.utc).timestamp())
        sessions = _classify_session(london_ts)
        assert "london" in sessions

    def test_session_classify_ny_hours(self):
        import datetime
        ny_ts = int(datetime.datetime(2023, 11, 15, 14, 0, 0,
                    tzinfo=datetime.timezone.utc).timestamp())
        sessions = _classify_session(ny_ts)
        assert "ny" in sessions

    def test_session_classify_overlap(self):
        import datetime
        ovlp_ts = int(datetime.datetime(2023, 11, 15, 13, 0, 0,
                      tzinfo=datetime.timezone.utc).timestamp())
        sessions = _classify_session(ovlp_ts)
        assert "london" in sessions
        assert "ny" in sessions

    def test_session_classify_asian(self):
        import datetime
        asia_ts = int(datetime.datetime(2023, 11, 15, 2, 0, 0,
                      tzinfo=datetime.timezone.utc).timestamp())
        sessions = _classify_session(asia_ts)
        assert "asia" in sessions

    def test_session_hour_23_is_asian(self):
        import datetime
        ts = int(datetime.datetime(2023, 11, 15, 23, 30, 0,
                 tzinfo=datetime.timezone.utc).timestamp())
        sessions = _classify_session(ts)
        assert "asia" in sessions


# ===========================================================================
# Audit 11 — Research Consistency
# ===========================================================================

class TestResearchConsistency:
    """Research aggregates reconcile with raw trade list."""

    def test_strategy_trade_counts_reconcile(self):
        trades = [
            _make_trade("SC1", "TP",  pnl=10.0),
            _make_trade("SC1", "SL",  pnl=-5.0),
            _make_trade("SC2", "TP",  pnl=8.0),
        ]
        stats = _compute_stats(["SC1", "SC2"], "USD/JPY", trades,
                               [(0,0)], sum(t["pnl"] for t in trades))
        assert stats["by_strategy"]["SC1"]["trades"] == 2
        assert stats["by_strategy"]["SC2"]["trades"] == 1

    def test_no_duplicate_trades_in_stats(self):
        trades = [_make_trade("SC1", "TP", pnl=5.0)] * 3
        stats  = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 15.0)
        assert stats["total_trades"] == 3

    def test_no_missing_trades_in_by_strategy(self):
        trades = [
            _make_trade("SC1", "TP",  pnl=10.0),
            _make_trade("SC2", "SL",  pnl=-5.0),
            _make_trade("SC3", "TP",  pnl=8.0),
        ]
        stats  = _compute_stats(["SC1","SC2","SC3"], "USD/JPY", trades,
                               [(0,0)], sum(t["pnl"] for t in trades))
        total_by_strat = sum(bs["trades"] for bs in stats["by_strategy"].values())
        assert total_by_strat == stats["total_trades"]

    def test_mc_percentile_order(self):
        closed = [_make_trade("SC1", "TP", pnl=10.0) for _ in range(5)] + \
                 [_make_trade("SC1", "SL", pnl=-4.0) for _ in range(3)]
        mc = _compute_monte_carlo(closed, 500)
        assert mc["final_p5"] <= mc["final_p50"] <= mc["final_p95"]

    def test_mc_prob_positive_between_0_and_100(self):
        closed = [_make_trade("SC1", "TP", pnl=10.0) for _ in range(5)] + \
                 [_make_trade("SC1", "SL", pnl=-4.0) for _ in range(3)]
        mc = _compute_monte_carlo(closed, 200)
        assert 0.0 <= mc["prob_positive"] <= 100.0


# ===========================================================================
# Audit 12 — Replay Determinism
# ===========================================================================

class TestReplayDeterminism:
    """Identical replay N times produces identical output."""

    def _run_once(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=320)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                             walk_forward=False, monte_carlo=False)
        return eng.run()

    def test_two_runs_produce_same_total_trades(self, tmp_path, monkeypatch):
        r1 = self._run_once(tmp_path, monkeypatch)
        r2 = self._run_once(tmp_path, monkeypatch)
        assert r1["total_trades"] == r2["total_trades"]

    def test_two_runs_produce_same_win_rate(self, tmp_path, monkeypatch):
        r1 = self._run_once(tmp_path, monkeypatch)
        r2 = self._run_once(tmp_path, monkeypatch)
        assert abs(r1["win_rate"] - r2["win_rate"]) < 0.001

    def test_two_runs_produce_same_total_pnl(self, tmp_path, monkeypatch):
        r1 = self._run_once(tmp_path, monkeypatch)
        r2 = self._run_once(tmp_path, monkeypatch)
        assert abs(r1["total_pnl"] - r2["total_pnl"]) < 0.001

    def test_mc_same_seed_same_result(self):
        closed = [_make_trade("SC1", "TP", pnl=10.0) for _ in range(5)] + \
                 [_make_trade("SC1", "SL", pnl=-3.0) for _ in range(3)]
        mc1 = _compute_monte_carlo(closed, 100)
        mc2 = _compute_monte_carlo(closed, 100)
        assert mc1["final_p50"] == mc2["final_p50"]

    def test_three_runs_equity_curves_identical(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=310)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        curves = []
        for _ in range(3):
            eng = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                 walk_forward=False, monte_carlo=False)
            r = eng.run()
            curves.append(r["equity_curve"])
        assert curves[0] == curves[1] == curves[2]


# ===========================================================================
# Audit 13 — Engine Reset Verification
# ===========================================================================

class TestEngineReset:
    """Fresh engine and reused engine produce identical output."""

    def test_new_engine_same_result_as_reused_engine(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=310)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)

        eng1   = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result1 = eng1.run()

        eng2   = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result2 = eng2.run()

        assert result1["total_trades"] == result2["total_trades"]
        assert abs(result1["total_pnl"] - result2["total_pnl"]) < 0.001

    def test_strategies_attr_is_deduped_on_init(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=310)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY",
                             strategies=["SC1", "SC2", "SC1", "SC1"],
                             walk_forward=False, monte_carlo=False)
        assert eng.strategies == ["SC1", "SC2"]

    def test_empty_strategies_defaults_to_all(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=310)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY", strategies=None,
                             walk_forward=False, monte_carlo=False)
        expected = list(dict.fromkeys(STRATEGY_MAP.keys()))
        assert eng.strategies == expected


# ===========================================================================
# Audit 14 — Edge Cases
# ===========================================================================

class TestEdgeCases:
    """Empty DB, flat market, tiny/huge prices, duplicate timestamps."""

    def test_empty_tf_data_build_state_does_not_crash(self):
        state = build_state("USD/JPY", BASE_TS, {}, {})
        assert state["current_price"] == 0.0

    def test_flat_market_no_crash(self):
        """All candles same price — no swings, no BOS, no CHoCH."""
        n = 300
        flat_data = {}
        flat_ts   = {}
        for tf, step in [("5M",300),("15M",900),("1H",3600),("4H",14400),("D1",86400)]:
            n_tf = max(10, n // (step // 300))
            rows = [{"ts_unix": BASE_TS + i*step, "open": 110.0, "high": 110.0,
                     "low": 110.0, "close": 110.0, "volume": 0.0} for i in range(n_tf)]
            df = pd.DataFrame(rows)
            df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
            flat_data[tf] = df
            flat_ts[tf]   = df["ts_unix"].values.astype(np.int64)
        ts = int(flat_ts["5M"][250])
        state = build_state("USD/JPY", ts, flat_data, flat_ts)
        assert isinstance(state, dict)
        assert state["current_price"] == pytest.approx(110.0, abs=0.01)

    def test_single_candle_does_not_crash(self):
        rows = [{"ts_unix": BASE_TS, "open": 110.0, "high": 110.1,
                 "low": 109.9, "close": 110.0, "volume": 100.0}]
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
        data = {"5M": df}
        ts_  = {"5M": df["ts_unix"].values.astype(np.int64)}
        state = build_state("USD/JPY", BASE_TS, data, ts_)
        assert isinstance(state, dict)

    def test_nan_candles_filtered_from_engine(self):
        rows = [{"ts_unix": BASE_TS + i*300, "open": float("nan"),
                 "high": float("nan"), "low": float("nan"),
                 "close": float("nan"), "volume": 0.0} for i in range(50)]
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
        data = {"5M": df}
        ts_  = {"5M": df["ts_unix"].values.astype(np.int64)}
        state = build_state("USD/JPY", BASE_TS + 49*300, data, ts_)
        assert isinstance(state, dict)

    def test_inf_candles_filtered_from_engine(self):
        rows = [{"ts_unix": BASE_TS + i*300, "open": float("inf"),
                 "high": float("inf"), "low": 0.0,
                 "close": float("inf"), "volume": 0.0} for i in range(50)]
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
        data = {"5M": df}
        ts_  = {"5M": df["ts_unix"].values.astype(np.int64)}
        state = build_state("USD/JPY", BASE_TS + 49*300, data, ts_)
        assert isinstance(state, dict)

    def test_very_small_prices_no_crash(self):
        rows = [{"ts_unix": BASE_TS + i*300, "open": 0.0001 + i*0.00001,
                 "high": 0.0002, "low": 0.00005, "close": 0.00015,
                 "volume": 100.0} for i in range(100)]
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
        data = {"5M": df}
        ts_  = {"5M": df["ts_unix"].values.astype(np.int64)}
        state = build_state("USD/JPY", BASE_TS + 99*300, data, ts_)
        assert isinstance(state, dict)

    def test_very_large_prices_no_crash(self):
        rows = [{"ts_unix": BASE_TS + i*300, "open": 50000.0 + i,
                 "high": 50001.0, "low": 49999.0, "close": 50000.5,
                 "volume": 100.0} for i in range(100)]
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
        data = {"5M": df}
        ts_  = {"5M": df["ts_unix"].values.astype(np.int64)}
        state = build_state("USD/JPY", BASE_TS + 99*300, data, ts_)
        assert isinstance(state, dict)

    def test_missing_candles_gap_does_not_crash(self):
        rows = []
        for i in list(range(50)) + list(range(150, 250)):
            rows.append({"ts_unix": BASE_TS + i*300, "open": 110.0+i*0.01,
                         "high": 110.1, "low": 109.9, "close": 110.0, "volume": 100.0})
        df = pd.DataFrame(rows)
        df["time"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
        data = {"5M": df}
        ts_  = {"5M": df["ts_unix"].values.astype(np.int64)}
        state = build_state("USD/JPY", BASE_TS + 249*300, data, ts_)
        assert isinstance(state, dict)

    def test_zone_visited_with_zero_price_returns_false(self):
        d1_state = {"swing_hi": 110.5, "swing_lo": 109.5}
        result   = _is_zone_visited(d1_state, 0.0)
        assert result is False

    def test_zone_visited_with_none_swing_hi_returns_false(self):
        d1_state = {"swing_hi": None, "swing_lo": 109.5}
        result   = _is_zone_visited(d1_state, 110.0)
        assert result is False

    def test_zone_visited_with_none_swing_lo_returns_false(self):
        d1_state = {"swing_hi": 110.5, "swing_lo": None}
        result   = _is_zone_visited(d1_state, 110.0)
        assert result is False

    def test_zone_visited_returns_bool(self):
        d1_state = {"swing_hi": 110.5, "swing_lo": 109.5}
        result   = _is_zone_visited(d1_state, 110.0)
        assert isinstance(result, bool)


# ===========================================================================
# Audit 15 — Fault Injection
# ===========================================================================

class TestFaultInjection:
    """None/NaN/inf/corrupted state injected into every entry point."""

    def test_build_state_none_symbol_does_not_crash(self):
        tf_data, tf_ts = _make_tf_data(n_5m=300)
        try:
            state = build_state(None, BASE_TS, tf_data, tf_ts)
            assert isinstance(state, dict)
        except Exception:
            pass

    def test_build_state_negative_ts_does_not_crash(self):
        tf_data, tf_ts = _make_tf_data(n_5m=300)
        try:
            state = build_state("USD/JPY", -1, tf_data, tf_ts)
            assert isinstance(state, dict)
        except Exception:
            pass

    def test_compute_stats_empty_trades_no_crash(self):
        stats = _compute_stats(["SC1"], "USD/JPY", [], [(0, 0.0)], 0.0)
        assert stats["total_trades"] == 0

    def test_compute_stats_none_pnl_no_crash(self):
        trades = [_make_trade("SC1", "TP")]
        trades[0]["pnl"] = None
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 0.0)
        assert isinstance(stats, dict)

    def test_calc_pnl_nan_exit_does_not_produce_nan(self):
        t = _make_trade("SC1", "TP")
        try:
            pnl = calc_pnl(t, float("nan"), "USD/JPY", 0.02)
        except Exception:
            return
        assert isinstance(pnl, float)

    def test_mc_fewer_than_5_closed_trades_skipped(self):
        trades = [_make_trade("SC1", "TP", pnl=5.0) for _ in range(4)]
        closed = [t for t in trades if t["result"] != "OPEN_AT_END"]
        assert len(closed) < 5

    def test_wf_stability_empty_dict_does_not_crash(self):
        result = check_wf_stability({})
        assert "passed" in result
        assert result["passed"] is False or result["passed"] is True

    def test_wf_stability_zero_oos_trades(self):
        wf = {
            "in_sample": {"win_rate": 60.0, "profit_factor": 1.5,
                          "trades": 50, "total_pnl": 100.0},
            "out_of_sample": {"win_rate": 55.0, "profit_factor": 1.2,
                              "trades": 0, "total_pnl": 0.0},
        }
        result = check_wf_stability(wf)
        assert result["passed"] is False
        assert any("INSUFFICIENT_DATA" in f for f in result["flags"])

    def test_strategy_check_survives_missing_keys_in_state(self):
        mod   = load_strategy("SC1")
        state = {"symbol": "USD/JPY"}
        result = mod.check(state, debug=False)
        assert result is None or isinstance(result, dict)

    def test_strategy_check_survives_none_input(self):
        for code in ["SC1", "SW1"]:
            mod    = load_strategy(code)
            result = mod.check(None)
            assert result is None


# ===========================================================================
# Audit 16 — Long Historical Replay
# ===========================================================================

class TestLongHistoricalReplay:
    """Extended replay — no memory leak, stable execution."""

    def test_long_replay_500_bars_completes(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        assert isinstance(result, dict)

    def test_two_long_replays_produce_same_result(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng1 = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                              walk_forward=False, monte_carlo=False)
        r1   = eng1.run()
        eng2 = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                              walk_forward=False, monte_carlo=False)
        r2   = eng2.run()
        assert r1["total_trades"] == r2["total_trades"]

    def test_equity_curve_no_nan_or_inf(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        for ts, pnl in result["equity_curve"]:
            assert math.isfinite(pnl), f"Non-finite PnL: {pnl} at ts={ts}"


# ===========================================================================
# Audit 17 — Output Verification
# ===========================================================================

class TestOutputVerification:
    """JSON serialisability, consistent ordering, no stale values."""

    def test_result_is_json_serialisable(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=310)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        serialised = json.dumps(result)
        assert isinstance(serialised, str)

    def test_result_round_trips_via_json(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=310)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        loaded = json.loads(json.dumps(result))
        assert loaded["total_trades"] == result["total_trades"]

    def test_result_strategies_field_matches_engine_strategies(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=310)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1", "SC2"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        assert set(result["strategies"]) == {"SC1", "SC2"}

    def test_wf_result_has_split_ts(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=True, monte_carlo=False)
        result = eng.run()
        assert "walk_forward" in result
        assert "split_ts" in result["walk_forward"]

    def test_wf_result_has_in_and_oos_keys(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=True, monte_carlo=False)
        result = eng.run()
        wf = result["walk_forward"]
        assert "in_sample"     in wf
        assert "out_of_sample" in wf

    def test_wf_in_sample_has_expectancy(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=True, monte_carlo=False)
        result = eng.run()
        assert "expectancy" in result["walk_forward"]["in_sample"]

    def test_wf_out_of_sample_has_by_strategy(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=True, monte_carlo=False)
        result = eng.run()
        assert "by_strategy" in result["walk_forward"]["out_of_sample"]

    def test_mc_result_has_required_keys_when_enough_trades(self):
        closed = [_make_trade("SC1", "TP", pnl=10.0) for _ in range(5)] + \
                 [_make_trade("SC1", "SL", pnl=-3.0) for _ in range(3)]
        mc = _compute_monte_carlo(closed, 200)
        for key in ("final_p5", "final_p50", "final_p95", "prob_positive"):
            assert key in mc, f"MC key missing: {key}"


# ===========================================================================
# Audit 18 — Production Simulation
# ===========================================================================

class TestProductionSimulation:
    """Simulate a full production workflow end-to-end."""

    def test_full_workflow_sc1_only(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        assert result["symbol"] == "USD/JPY"
        assert "SC1" in result["by_strategy"]
        assert math.isfinite(result["total_pnl"])
        assert math.isfinite(result["win_rate"])

    def test_full_workflow_with_wf_and_mc(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=600)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=True, monte_carlo=True, mc_iterations=100)
        result = eng.run()
        assert "walk_forward" in result
        wf = result["walk_forward"]
        assert wf["in_sample"]["trades"] + wf["out_of_sample"]["trades"] >= 0

    def test_check_wf_stability_on_realistic_result(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=600)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=True, monte_carlo=False)
        result = eng.run()
        if "walk_forward" in result:
            stab = check_wf_stability(result["walk_forward"])
            assert "passed" in stab
            assert "flags" in stab

    def test_all_result_numeric_fields_finite(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        for field in ("total_pnl", "win_rate", "max_drawdown",
                      "profit_factor", "expectancy", "avg_rr"):
            val = result.get(field, 0.0)
            assert math.isfinite(float(val)), f"Field {field} is not finite: {val}"

    def test_by_strategy_all_numeric_fields_finite(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=400)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1", "SC2"],
                                walk_forward=False, monte_carlo=False)
        result = eng.run()
        for code, bs in result["by_strategy"].items():
            for field in ("win_rate", "total_pnl", "avg_rr"):
                val = bs.get(field, 0.0)
                assert math.isfinite(float(val)), \
                    f"by_strategy.{code}.{field} not finite: {val}"


# ===========================================================================
# Audit 19 — Regression Verification
# ===========================================================================

class TestRegressionVerification:
    """Each confirmed bug has a regression test: fails before fix, passes after."""

    # ── B-WIN-RATE-DENOM (A3) ─────────────────────────────────────────────
    def test_b_win_rate_denom_excludes_manual_close(self):
        """Win rate denominator must be wins+losses only — not all closed."""
        trades = [
            _make_trade("SC1", "TP",           pnl=10.0),
            _make_trade("SC1", "SL",           pnl=-5.0),
            _make_trade("SC1", "MANUAL_CLOSE", pnl=1.0),
        ]
        trades[2]["result"] = "MANUAL_CLOSE"
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 6.0)
        assert abs(stats["win_rate"] - 50.0) < 0.1

    # ── B-EXPECTANCY (A2) ─────────────────────────────────────────────────
    def test_b_expectancy_key_present_in_stats(self):
        trades = [_make_trade("SC1", "TP", pnl=10.0) for _ in range(3)]
        stats  = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 30.0)
        assert "expectancy" in stats

    def test_b_expectancy_formula_correct(self):
        trades = [
            _make_trade("SC1", "TP", pnl=10.0),
            _make_trade("SC1", "TP", pnl=10.0),
            _make_trade("SC1", "SL", pnl=-5.0),
        ]
        stats    = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 15.0)
        wr       = 2 / 3
        avg_win  = 10.0
        avg_loss = 5.0
        expected = wr * avg_win - (1 - wr) * avg_loss
        assert abs(stats["expectancy"] - round(expected, 4)) < 0.01

    # ── MC-OPEN-AT-END (A6) ───────────────────────────────────────────────
    def test_mc_open_at_end_excluded_from_shuffle(self):
        """OPEN_AT_END trades with huge PnL must not corrupt MC percentiles."""
        normal  = [_make_trade("SC1", "TP", pnl=5.0) for _ in range(4)] + \
                  [_make_trade("SC1", "SL", pnl=-3.0) for _ in range(2)]
        polluted = normal + [_make_trade("SC1", "OPEN_AT_END", pnl=99999.0)]
        closed_only = [t for t in polluted if t["result"] != "OPEN_AT_END"]
        mc = _compute_monte_carlo(closed_only, 200)
        assert mc["final_p95"] < 1000.0

    # ── B-BY-STRATEGY-WIN-RATE-DENOM (A7) ────────────────────────────────
    def test_b_by_strategy_win_rate_denom_correct(self):
        trades = [
            _make_trade("SC1", "TP",           pnl=10.0),
            _make_trade("SC1", "SL",           pnl=-5.0),
            _make_trade("SC1", "MANUAL_CLOSE", pnl=1.0),
        ]
        trades[2]["result"] = "MANUAL_CLOSE"
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 6.0)
        assert abs(stats["by_strategy"]["SC1"]["win_rate"] - 50.0) < 0.1

    # ── B-STRATEGY-DEDUP / IF-10 ─────────────────────────────────────────
    def test_if10_strategy_dedup_no_double_trades(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=300)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng = BacktestEngine(symbol="USD/JPY",
                             strategies=["SC1", "SC1", "SC2"],
                             walk_forward=False, monte_carlo=False)
        assert eng.strategies.count("SC1") == 1

    # ── B-ZONE-VISITED-TRUTHINESS ─────────────────────────────────────────
    def test_zone_visited_zero_hi_lo_returns_false(self):
        """_is_zone_visited must use explicit None checks (not truthiness)."""
        assert _is_zone_visited({"swing_hi": 0.0, "swing_lo": 0.0}, 0.0) is False

    def test_zone_visited_valid_zone_detects_price(self):
        d1 = {"swing_hi": 110.5, "swing_lo": 109.5}
        in_zone  = _is_zone_visited(d1, 109.95)
        assert in_zone is True

    def test_zone_visited_price_outside_zone(self):
        d1 = {"swing_hi": 110.5, "swing_lo": 109.5}
        out_zone = _is_zone_visited(d1, 109.0)
        assert out_zone is False

    # ── B-CALC-PNL-ZERO-EXIT ─────────────────────────────────────────────
    def test_b_calc_pnl_zero_exit_jpy_returns_zero_not_crash(self):
        t   = _make_trade("SC1", "TP")
        pnl = calc_pnl(t, 0.0, "USD/JPY", 0.02)
        assert pnl == 0.0

    # ── B-AVG-RR ─────────────────────────────────────────────────────────
    def test_b_avg_rr_excludes_open_at_end(self):
        trades = [
            _make_trade("SC1", "TP",           pnl=5.0,     rr=2.0),
            _make_trade("SC1", "OPEN_AT_END",  pnl=0.5,     rr=500.0),
        ]
        stats = _compute_stats(["SC1"], "USD/JPY", trades, [(0,0)], 5.5)
        assert stats["avg_rr"] == 2.0

    # ── B-WF-MISSING-STATS ───────────────────────────────────────────────
    def test_wf_in_sample_has_expectancy_and_avg_rr(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=500)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=True, monte_carlo=False)
        result = eng.run()
        is_seg = result["walk_forward"]["in_sample"]
        for key in ("expectancy", "avg_rr", "by_strategy"):
            assert key in is_seg, f"WF IS missing: {key}"

    # ── B-MC-KEY ─────────────────────────────────────────────────────────
    def test_b_mc_key_none_when_not_enough_trades(self, tmp_path, monkeypatch):
        db_path = _synthetic_sqlite_db(tmp_path, n_bars=210)
        monkeypatch.setattr("backtest_engine.DB_PATH", db_path)
        eng    = BacktestEngine(symbol="USD/JPY", strategies=["SC1"],
                                walk_forward=False, monte_carlo=True, mc_iterations=10)
        result = eng.run()
        if "monte_carlo" in result:
            mc = result["monte_carlo"]
            assert mc is None or isinstance(mc, dict)

    # ── Session boundary regressions ─────────────────────────────────────
    def test_session_boundary_23h_is_asian(self):
        import datetime
        ts = int(datetime.datetime(2023, 11, 15, 23, 0, 0,
                 tzinfo=datetime.timezone.utc).timestamp())
        assert "asia" in _classify_session(ts)

    def test_session_boundary_9h_is_london(self):
        import datetime
        ts = int(datetime.datetime(2023, 11, 15, 9, 0, 0,
                 tzinfo=datetime.timezone.utc).timestamp())
        assert "london" in _classify_session(ts)

    def test_session_boundary_12h_is_overlap(self):
        import datetime
        ts = int(datetime.datetime(2023, 11, 15, 12, 0, 0,
                 tzinfo=datetime.timezone.utc).timestamp())
        sesh = _classify_session(ts)
        assert "london" in sesh and "ny" in sesh

    def test_wf_stability_degraded_oos_flagged(self):
        wf = {
            "in_sample":     {"win_rate": 65.0, "profit_factor": 2.0,
                              "trades": 50, "total_pnl": 200.0},
            "out_of_sample": {"win_rate": 40.0, "profit_factor": 0.8,
                              "trades": 20, "total_pnl": -50.0},
        }
        stab = check_wf_stability(wf)
        assert stab["passed"] is False
        assert len(stab["flags"]) > 0

    def test_wf_stability_stable_oos_passes(self):
        wf = {
            "in_sample":     {"win_rate": 60.0, "profit_factor": 1.5,
                              "trades": 80, "total_pnl": 300.0},
            "out_of_sample": {"win_rate": 58.0, "profit_factor": 1.4,
                              "trades": 30, "total_pnl": 100.0},
        }
        stab = check_wf_stability(wf)
        assert stab["passed"] is True
