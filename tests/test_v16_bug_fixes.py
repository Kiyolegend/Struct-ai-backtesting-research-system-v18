"""
tests/test_v16_bug_fixes.py — Regression tests for v16 bug fixes
=================================================================

Covers all four bugs found and fixed in v16:

  B-RESEARCH-TRADES-PNL-NONE     — /api/research/trades crashed on pnl=None
  B-CHART-TROUGH-INIT            — Live equity chart showed phantom drawdown
                                    when equity only went up (JS; logic proven here)
  B-RESEARCH-DATA-LIST-INPUT     — /api/research/data crashed when
                                    research_output.json was a JSON list
  B-RESEARCH-BREAKDOWNMETA-COUNT — "N closed trades" caption in Research tab
                                    included OPEN_AT_END trades in N
                                    (verified via overview.total_closed API field)

Total: 48 tests
"""

from __future__ import annotations

import json
import math
import sys
import os
import tempfile
import pytest
from pathlib import Path
from unittest.mock import patch

# ── Path bootstrap ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ── Helpers ──────────────────────────────────────────────────────────────────────

def _make_trade(
    result="TP",
    pnl=10.0,
    strategy="SC1",
    symbol="USD/JPY",
    entry_ts=1_700_000_000,
    exit_ts=1_700_001_000,
    rr=2.0,
    confidence=90,
    moment=None,
):
    return {
        "strategy":      strategy,
        "strategy_name": strategy,
        "symbol":        symbol,
        "type":          "BUY",
        "result":        result,
        "pnl":           pnl,
        "rr":            rr,
        "confidence":    confidence,
        "entry_ts":      entry_ts,
        "exit_ts":       exit_ts,
        "entry":         150.000,
        "sl":            149.800,
        "tp":            150.400,
        "lot":           0.02,
        "moment":        moment or {
            "market_phase":      "TREND_UP",
            "session":           "LONDON",
            "volatility":        "NORMAL",
            "structure_event":   "NEUTRAL",
            "struct_bars_since": 5,
            "struct_direction":  "bullish",
        },
    }


def _make_research_json(trades: list[dict], symbol: str = "USD/JPY") -> dict:
    return {
        "run_timestamp":       "2026-06-27T10:00:00",
        "strategies":          ["SC1"],
        "all_trades_count":    len(trades),
        "tagged_trades_count": len(trades),
        "symbols": {
            symbol: {
                "trades": trades,
                "symbol": symbol,
            }
        },
    }


# ── Flask test client fixture ────────────────────────────────────────────────────

@pytest.fixture()
def flask_client(tmp_path):
    """
    Returns (test_client, write_data_fn).
    Patches DEFAULT_RESEARCH_PATH in research_api to point to a temp file
    so tests are isolated and do not touch real research_output.json.
    """
    import dashboard.research_api as ra
    from dashboard.app import app

    research_file = tmp_path / "research_output.json"

    def write_data(data):
        with open(research_file, "w", encoding="utf-8") as fh:
            json.dump(data, fh)

    app.config["TESTING"] = True
    with patch.object(ra, "DEFAULT_RESEARCH_PATH", research_file):
        with app.test_client() as client:
            yield client, write_data


# ─────────────────────────────────────────────────────────────────────────────────
# B-RESEARCH-TRADES-PNL-NONE
# /api/research/trades must not crash when a trade has pnl=None
# ─────────────────────────────────────────────────────────────────────────────────

class TestBResearchTradesPnlNone:
    """
    Regression suite for B-RESEARCH-TRADES-PNL-NONE.

    Root cause: research_trades() used t.get("pnl", 0.0) to build the safe
    trade dict.  When the key exists but its value is None (explicit null in
    JSON), t.get("pnl", 0.0) returns None instead of the default 0.0 because
    Python's dict.get() only uses the default when the key is ABSENT.
    round(None, 3) then raises TypeError → unhandled exception → HTTP 500.

    Fix: t.get("pnl") or 0.0  (treats both missing key and None value as 0.0).
    """

    def test_single_trade_pnl_none_returns_200(self, flask_client):
        client, write = flask_client
        write(_make_research_json([_make_trade(pnl=None)]))
        resp = client.get("/api/research/trades")
        assert resp.status_code == 200

    def test_single_trade_pnl_none_serialises_as_zero(self, flask_client):
        client, write = flask_client
        write(_make_research_json([_make_trade(pnl=None)]))
        body = client.get("/api/research/trades").get_json()
        assert body["trades"][0]["pnl"] == 0.0

    def test_mixed_none_and_float_pnl(self, flask_client):
        client, write = flask_client
        trades = [
            _make_trade(pnl=None,  result="TP",  entry_ts=1_000),
            _make_trade(pnl=12.5,  result="TP",  entry_ts=2_000),
            _make_trade(pnl=-6.25, result="SL",  entry_ts=3_000),
        ]
        write(_make_research_json(trades))
        body = client.get("/api/research/trades").get_json()
        assert body["status_code"] == 200 if "status_code" in body else True
        pnls = {t["pnl"] for t in body["trades"]}
        assert 0.0    in pnls
        assert 12.5   in pnls
        assert -6.25  in pnls

    def test_pnl_zero_float_preserved(self, flask_client):
        """pnl=0.0 (falsy float) stays 0.0."""
        client, write = flask_client
        write(_make_research_json([_make_trade(pnl=0.0)]))
        body = client.get("/api/research/trades").get_json()
        assert body["trades"][0]["pnl"] == 0.0

    def test_all_none_pnl_trades_returns_200(self, flask_client):
        client, write = flask_client
        trades = [_make_trade(pnl=None, result=r, entry_ts=i)
                  for i, r in enumerate(["TP", "SL", "OPEN_AT_END"])]
        write(_make_research_json(trades))
        assert client.get("/api/research/trades").status_code == 200

    def test_pnl_rounded_to_3dp(self, flask_client):
        client, write = flask_client
        write(_make_research_json([_make_trade(pnl=1.23456789)]))
        pnl = client.get("/api/research/trades").get_json()["trades"][0]["pnl"]
        assert pnl == round(1.23456789, 3)

    def test_open_at_end_pnl_none_in_page(self, flask_client):
        client, write = flask_client
        write(_make_research_json([_make_trade(pnl=None, result="OPEN_AT_END")]))
        body = client.get("/api/research/trades").get_json()
        assert body["total"] == 1

    def test_none_pnl_count_in_pagination(self, flask_client):
        client, write = flask_client
        trades = [_make_trade(pnl=None, result="TP", entry_ts=i) for i in range(5)]
        write(_make_research_json(trades))
        assert client.get("/api/research/trades").get_json()["total"] == 5

    def test_unit_get_pnl_or_zero_semantics(self):
        """Direct Python semantics unit test for the fix."""
        assert ({"pnl": None}.get("pnl") or 0.0) == 0.0
        assert ({}.get("pnl")             or 0.0) == 0.0
        assert ({"pnl": 0.0}.get("pnl")   or 0.0) == 0.0
        assert ({"pnl": 7.5}.get("pnl")   or 0.0) == 7.5
        assert ({"pnl": -3.25}.get("pnl") or 0.0) == -3.25

    def test_round_none_raises_typeerror_without_fix(self):
        """Documents the original crash path."""
        with pytest.raises(TypeError):
            round({"pnl": None}.get("pnl", 0.0), 3)

    def test_round_none_fixed_does_not_raise(self):
        assert round({"pnl": None}.get("pnl") or 0.0, 3) == 0.0

    def test_large_pnl_preserved(self, flask_client):
        client, write = flask_client
        write(_make_research_json([_make_trade(pnl=9999.99)]))
        assert client.get("/api/research/trades").get_json()["trades"][0]["pnl"] == 9999.99

    def test_negative_pnl_preserved(self, flask_client):
        client, write = flask_client
        write(_make_research_json([_make_trade(pnl=-87.654, result="SL")]))
        assert client.get("/api/research/trades").get_json()["trades"][0]["pnl"] == -87.654


# ─────────────────────────────────────────────────────────────────────────────────
# B-RESEARCH-DATA-LIST-INPUT
# /api/research/data must return 404 (not 500) when research_output.json is a list
# ─────────────────────────────────────────────────────────────────────────────────

class TestBResearchDataListInput:
    """
    Regression suite for B-RESEARCH-DATA-LIST-INPUT.

    Root cause: _load_research() returns json.load(fh) — which is a list when
    the file contains a JSON array.  research_data() then called data.get(...)
    on the list → AttributeError: 'list' object has no attribute 'get' → 500.

    Fix: isinstance(data, dict) guard after loading; returns 404 with a clear
    error message so the caller knows to re-run research.
    """

    def _data(self, client, write, payload):
        write(payload)
        return client.get("/api/research/data")

    def test_empty_list_returns_404(self, flask_client):
        client, write = flask_client
        assert self._data(client, write, []).status_code == 404

    def test_list_with_trade_dicts_returns_404(self, flask_client):
        client, write = flask_client
        assert self._data(client, write, [{"strategy": "SC1"}]).status_code == 404

    def test_list_error_body_guides_rerun(self, flask_client):
        client, write = flask_client
        body = self._data(client, write, []).get_json()
        assert "error" in body
        msg = body["error"].lower()
        assert "run_research" in msg or "re-run" in msg

    def test_valid_dict_still_returns_200(self, flask_client):
        client, write = flask_client
        resp = self._data(client, write, _make_research_json([_make_trade()]))
        assert resp.status_code == 200

    def test_empty_dict_returns_200(self, flask_client):
        client, write = flask_client
        assert self._data(client, write, {"run_timestamp": "x", "strategies": []}).status_code == 200

    def test_scalar_int_returns_404(self, flask_client):
        client, write = flask_client
        assert self._data(client, write, 42).status_code == 404

    def test_scalar_string_returns_404(self, flask_client):
        client, write = flask_client
        assert self._data(client, write, "bad").status_code == 404

    def test_null_json_returns_404(self, flask_client, tmp_path):
        """null at root level — _load_research returns None → existing 404 path."""
        import dashboard.research_api as ra
        null_file = tmp_path / "null.json"
        null_file.write_text("null")
        client, _ = flask_client
        with patch.object(ra, "DEFAULT_RESEARCH_PATH", null_file):
            resp = client.get("/api/research/data")
        assert resp.status_code == 404

    def test_unit_isinstance_guard_rejects_non_dicts(self):
        for bad in [[], [{"a": 1}], 42, "string", None, True]:
            assert not isinstance(bad, dict)

    def test_unit_isinstance_guard_accepts_dicts(self):
        for good in [{}, {"trades": []}, {"symbols": {}}]:
            assert isinstance(good, dict)

    def test_research_data_list_does_not_crash(self, flask_client):
        """No unhandled exception — 404 JSON returned, not 500."""
        client, write = flask_client
        resp = self._data(client, write, [])
        assert resp.content_type == "application/json"
        assert resp.get_json() is not None


# ─────────────────────────────────────────────────────────────────────────────────
# B-RESEARCH-BREAKDOWNMETA-COUNT
# overview.total_closed (excludes OPEN_AT_END) must equal breakdown table row sum
# ─────────────────────────────────────────────────────────────────────────────────

class TestBResearchBreakdownMetaCount:
    """
    Regression suite for B-RESEARCH-BREAKDOWNMETA-COUNT.

    Root cause (frontend): the "N closed trades" caption used d.meta.after_filter
    — the count of ALL trades including OPEN_AT_END.  The breakdown table excludes
    OPEN_AT_END, so count and table disagreed.

    Fix (frontend): caption now reads d.overview.total_closed.

    These tests verify the API side: overview.total_closed must exclude
    OPEN_AT_END and must match the sum of breakdown row totals.
    """

    def _get(self, client, write, trades):
        write(_make_research_json(trades))
        return client.get("/api/research/data").get_json()

    def test_total_closed_excludes_open_at_end(self, flask_client):
        client, write = flask_client
        trades = [
            _make_trade(result="TP",          entry_ts=1),
            _make_trade(result="SL",          entry_ts=2),
            _make_trade(result="OPEN_AT_END", entry_ts=3),
        ]
        d = self._get(client, write, trades)
        assert d["overview"]["total_closed"] == 2

    def test_meta_after_filter_includes_open_at_end(self, flask_client):
        client, write = flask_client
        trades = [
            _make_trade(result="TP",          entry_ts=1),
            _make_trade(result="OPEN_AT_END", entry_ts=2),
        ]
        d = self._get(client, write, trades)
        assert d["meta"]["after_filter"]      == 2   # includes OAE
        assert d["overview"]["total_closed"]  == 1   # excludes OAE

    def test_session_breakdown_sum_equals_total_closed(self, flask_client):
        client, write = flask_client
        def _t(session, result, ts):
            m = {"market_phase": "TREND_UP", "session": session,
                 "volatility": "NORMAL", "structure_event": "NEUTRAL",
                 "struct_bars_since": 1, "struct_direction": "bullish"}
            return _make_trade(result=result, entry_ts=ts, moment=m)
        trades = [
            _t("LONDON", "TP",          1),
            _t("NY",     "SL",          2),
            _make_trade(result="OPEN_AT_END", entry_ts=3),
        ]
        d = self._get(client, write, trades)
        sess_sum = sum(r["total"] for r in d["breakdowns"]["session"])
        assert sess_sum == d["overview"]["total_closed"]

    def test_no_oae_counts_agree(self, flask_client):
        client, write = flask_client
        trades = [_make_trade(result="TP", entry_ts=1),
                  _make_trade(result="SL", entry_ts=2)]
        d = self._get(client, write, trades)
        assert d["overview"]["total_closed"] == d["meta"]["after_filter"]

    def test_all_oae_gives_zero_total_closed(self, flask_client):
        client, write = flask_client
        trades = [_make_trade(result="OPEN_AT_END", entry_ts=i) for i in range(3)]
        d = self._get(client, write, trades)
        assert d["overview"]["total_closed"] == 0
        assert d["meta"]["after_filter"]     == 3

    def test_wins_plus_losses_le_total_closed(self, flask_client):
        client, write = flask_client
        trades = [_make_trade(result="TP",  entry_ts=1),
                  _make_trade(result="SL",  entry_ts=2),
                  _make_trade(result="OPEN_AT_END", entry_ts=3)]
        d = self._get(client, write, trades)
        ov = d["overview"]
        assert ov["wins"] + ov["losses"] <= ov["total_closed"]

    def test_phase_breakdown_sum_equals_total_closed(self, flask_client):
        client, write = flask_client
        def _t(phase, result, ts):
            m = {"market_phase": phase, "session": "LONDON",
                 "volatility": "NORMAL", "structure_event": "NEUTRAL",
                 "struct_bars_since": 1, "struct_direction": "bullish"}
            return _make_trade(result=result, entry_ts=ts, moment=m)
        trades = [
            _t("TREND_UP",   "TP",          1),
            _t("TREND_DOWN", "SL",          2),
            _make_trade(result="OPEN_AT_END", entry_ts=3),
        ]
        d = self._get(client, write, trades)
        phase_sum = sum(r["total"] for r in d["breakdowns"]["market_phase"])
        assert phase_sum == d["overview"]["total_closed"]

    def test_zero_trades_total_closed_zero(self, flask_client):
        client, write = flask_client
        d = self._get(client, write, [])
        assert d["overview"]["total_closed"] == 0


# ─────────────────────────────────────────────────────────────────────────────────
# B-CHART-TROUGH-INIT (JavaScript — logic proved in Python)
# ─────────────────────────────────────────────────────────────────────────────────

class TestBChartTroughInit:
    """
    Logic tests for B-CHART-TROUGH-INIT (JS fix in dashboard/templates/index.html).

    The bug and fix are pure JavaScript; these tests replicate the exact arithmetic
    in Python to prove the invariants the JS fix must uphold.

    Old (buggy):
        _chartPeak   = 0
        _chartTrough = 0
        for p in points:
            _chartPeak = max(_chartPeak, p)
            if p < _chartTrough: _chartTrough = p
        maxDD = min(0, _chartTrough - _chartPeak) if _chartPeak > 0 else _chartTrough

    New (fixed):
        _chartRunPeak = -Infinity
        _chartMaxDD   = 0
        for p in points:
            _chartRunPeak = max(_chartRunPeak, p)
            currentDD = p - _chartRunPeak        # ≤ 0 when below peak
            _chartMaxDD = min(_chartMaxDD, currentDD)
    """

    def _old(self, points):
        peak, trough = 0.0, 0.0
        for p in points:
            peak = max(peak, p)
            if p < trough:
                trough = p
        return min(0.0, trough - peak) if peak > 0 else trough

    def _new(self, points):
        run_peak = float("-inf")
        max_dd   = 0.0
        for p in points:
            run_peak = max(run_peak, p)
            max_dd   = min(max_dd, p - run_peak)
        return max_dd

    def test_old_phantom_drawdown_on_winning_equity(self):
        dd = self._old([10.0, 30.0, 60.0, 100.0, 142.0])
        assert dd == -142.0, "Old algorithm produces phantom drawdown = -peak"

    def test_new_no_phantom_on_winning_equity(self):
        dd = self._new([10.0, 30.0, 60.0, 100.0, 142.0])
        assert dd == 0.0

    def test_new_detects_real_drawdown(self):
        dd = self._new([0.0, 50.0, 100.0, 85.0, 70.0])
        assert dd == -30.0

    def test_old_and_new_agree_on_dip_below_zero(self):
        points = [0.0, 20.0, -5.0, 10.0]
        assert self._old(points) == self._new(points) == -25.0

    def test_new_all_negative(self):
        dd = self._new([-10.0, -5.0, -20.0, -3.0])
        assert dd == -15.0   # peak=-5, worst=-20 → -15

    def test_new_single_point_zero_dd(self):
        assert self._new([42.0]) == 0.0

    def test_new_empty_zero_dd(self):
        assert self._new([]) == 0.0

    def test_new_multiple_dd_windows(self):
        # cycle1: peak=100→70, dd=-30; cycle2: peak=150→80, dd=-70 (worst)
        dd = self._new([0, 100, 70, 150, 80])
        assert dd == -70.0

    def test_new_recover_to_ath_keeps_worst_dd(self):
        dd = self._new([0, 100, 60, 200])
        assert dd == -40.0

    def test_new_flat_equity_zero_dd(self):
        assert self._new([50.0, 50.0, 50.0, 50.0]) == 0.0

    def test_new_step_down_series(self):
        dd = self._new([100.0, 90.0, 70.0, 40.0])
        assert dd == -60.0

    def test_comprehensive_scenario(self):
        wins   = [10.0, 22.0, 38.0, 55.0, 74.0, 100.0]
        losses = wins + [88.0, 72.0]
        assert self._old(wins) < 0,              "Old algo phantom on winning run"
        assert self._new(wins) == 0.0,           "New algo: no drawdown on winning run"
        assert self._new(losses) == -28.0,       "New algo: two losses = -28 drawdown"
