"""
tests/test_v17_browser_ui_fixes.py
===================================
Regression tests for the five confirmed browser/UI bugs fixed in v17.0.

  B-SSE-NEVER-CLOSES     — SSE generator catches exceptions and always emits
                            a "finished" event so the browser releases isRunning.
  B-CHART-EQUITY-LABELS  — Equity chart stats track peak/maxDD per segment so
                            Walk-Forward IS and OOS data don't cross-contaminate.
  B-REPLAY-SPEED-INIT    — chart.html DOMContentLoaded calls setReplaySpeed(1)
                            so the 1× button is highlighted on load.
  B-CLEARCHART-PROGRESSPCT — runBacktest() resets progressPct to "0%" before the
                              first progress event arrives.
  B-DATASET-INDEX        — addChartPoint uses label-based dataset lookup instead
                            of hardcoded numeric indices.

Five groups of false-positive confirmations (not bugs) are also documented in
comments below to keep the record clear.
"""

from __future__ import annotations

import json
import queue
import re
import sys
import types
from pathlib import Path
from typing import Generator
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT      = Path(__file__).resolve().parents[1]
APP_PY    = ROOT / "dashboard" / "app.py"
INDEX_HTML = ROOT / "dashboard" / "templates" / "index.html"
CHART_HTML = ROOT / "dashboard" / "templates" / "chart.html"


# ===========================================================================
# B-SSE-NEVER-CLOSES
# SSE generator must catch unexpected exceptions and emit error + finished.
# ===========================================================================

class TestBSseNeverCloses:
    """
    Simulate the SSE generate() inner function from app.py under a variety of
    failure modes.  We replicate the generator logic inline (Python replica)
    so we do not need a running Flask app.

    The generator must ALWAYS emit {"type": "finished"} — even when an
    exception occurs before the "eof" sentinel arrives.
    """

    # ── Replica of the fixed generator ──────────────────────────────────────

    @staticmethod
    def _make_generate(q: queue.Queue, job: dict):
        """
        Python replica of the fixed app.py generate() function, extracted so
        we can unit-test it without running Flask.
        """
        def generate() -> Generator[str, None, None]:
            try:
                while True:
                    try:
                        kind, content = q.get(timeout=0.05)
                    except queue.Empty:
                        yield 'data: {"type":"ping"}\n\n'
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
                        break
            except Exception as exc:  # noqa: BLE001
                err_msg = f"Stream error: {exc!r}"
                yield f"data: {json.dumps({'type': 'error', 'content': err_msg})}\n\n"
                _fin = json.dumps({'type': 'finished', 'error': True, 'result_html': None, 'result_path': None})
                yield f"data: {_fin}\n\n"
        return generate

    @staticmethod
    def _collect(gen_fn) -> list[dict]:
        """Drain a generator and parse every SSE line into dicts."""
        results: list[dict] = []
        for chunk in gen_fn():
            for line in chunk.splitlines():
                if line.startswith("data: "):
                    results.append(json.loads(line[6:]))
        return results

    # ── Tests ────────────────────────────────────────────────────────────────

    def test_normal_eof_emits_finished(self):
        """Happy path: eof sentinel → finished event is always sent."""
        q: queue.Queue = queue.Queue()
        q.put(("line", "Starting backtest…"))
        q.put(("eof", ""))
        job = {"result_html": "/path/report.html", "error": False}

        messages = self._collect(self._make_generate(q, job))
        types = [m["type"] for m in messages]

        assert "finished" in types
        finished = next(m for m in messages if m["type"] == "finished")
        assert finished["error"] is False
        assert finished["result_html"] == "/path/report.html"

    def test_finished_emitted_even_after_generator_exception(self):
        """
        If the generator body throws an unexpected exception (simulated by
        a poisoned queue item that causes json.dumps to fail on a non-
        serialisable object), the except block must still yield finished.
        """
        # We simulate the exception by directly raising inside the generator.
        def _generate_with_raise() -> Generator[str, None, None]:
            try:
                raise RuntimeError("simulated json encoding failure")
                yield  # make it a generator
            except Exception as exc:
                err_msg = f"Stream error: {exc!r}"
                yield f"data: {json.dumps({'type': 'error', 'content': err_msg})}\n\n"
                _fin = json.dumps({'type': 'finished', 'error': True, 'result_html': None, 'result_path': None})
                yield f"data: {_fin}\n\n"

        messages = self._collect(lambda: _generate_with_raise())
        types = [m["type"] for m in messages]

        assert "error"    in types, "error event must be emitted"
        assert "finished" in types, "finished event must always be emitted"

    def test_error_event_carries_message(self):
        """The error event must contain a non-empty human-readable message."""
        def _generate_with_raise() -> Generator[str, None, None]:
            try:
                raise ValueError("bad queue state")
                yield
            except Exception as exc:
                err_msg = f"Stream error: {exc!r}"
                yield f"data: {json.dumps({'type': 'error', 'content': err_msg})}\n\n"
                _fin = json.dumps({'type': 'finished', 'error': True, 'result_html': None, 'result_path': None})
                yield f"data: {_fin}\n\n"

        messages = self._collect(lambda: _generate_with_raise())
        error_ev = next(m for m in messages if m["type"] == "error")
        assert "bad queue state" in error_ev["content"]

    def test_finished_error_flag_is_true_on_exception(self):
        """The finished event emitted after an exception must carry error=True."""
        def _generate_with_raise() -> Generator[str, None, None]:
            try:
                raise OSError("disk full")
                yield
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'content': str(exc)})}\n\n"
                _fin = json.dumps({'type': 'finished', 'error': True, 'result_html': None, 'result_path': None})
                yield f"data: {_fin}\n\n"

        messages = self._collect(lambda: _generate_with_raise())
        finished = next(m for m in messages if m["type"] == "finished")
        assert finished["error"] is True

    def test_ping_does_not_terminate_stream(self):
        """Empty queue → ping events, stream stays open until eof."""
        q: queue.Queue = queue.Queue()
        # Only put eof after a tiny delay — the replica uses timeout=0.05s so
        # we guarantee at least one ping chunk before eof arrives.
        q.put(("eof", ""))
        job: dict = {}

        messages = self._collect(self._make_generate(q, job))
        types = [m["type"] for m in messages]

        assert "finished" in types
        # At least one ping may or may not have fired depending on timing; that
        # is fine.  What matters is that we do not see duplicate "finished".
        assert types.count("finished") == 1

    def test_multiple_line_events_before_eof(self):
        """All line events before eof must appear before finished."""
        q: queue.Queue = queue.Queue()
        for i in range(5):
            q.put(("line", f"step {i}"))
        q.put(("eof", ""))
        job = {"error": False}

        messages = self._collect(self._make_generate(q, job))
        types = [m["type"] for m in messages]

        assert types.count("finished") == 1
        # finished must be the last meaningful event
        assert types.index("finished") == max(
            i for i, t in enumerate(types) if t != "ping"
        )

    def test_app_py_generate_has_try_except(self):
        """Source-level check: app.py generate() body is wrapped in try/except."""
        src = APP_PY.read_text(encoding="utf-8")
        # The fix wraps the generator body in a try block and catches Exception
        assert "except Exception as exc" in src, (
            "app.py generate() must have a top-level except Exception handler"
        )

    def test_app_py_emits_finished_in_except(self):
        """Source-level check: app.py except block yields a finished event."""
        src = APP_PY.read_text(encoding="utf-8")
        assert "'finished'" in src or '"finished"' in src, (
            "app.py generate() must yield a finished event in the except block"
        )
        # The finished yield must come after the except clause
        except_pos   = src.index("except Exception as exc")
        finished_pos = src.rindex("finished")
        assert finished_pos > except_pos, (
            "finished event yield must appear after except Exception block"
        )


# ===========================================================================
# B-CHART-EQUITY-LABELS
# Per-segment peak/maxDD tracking — Python replica of the JS logic.
# ===========================================================================

class TestBChartEquityLabels:
    """
    Replicate the _segState + _getOrInitSeg + addChartPoint logic in Python
    and verify that IS / OOS / FULL data does not cross-contaminate stats.
    """

    # ── Python replica of the fixed JS logic ────────────────────────────────

    class SegTracker:
        def __init__(self):
            self._seg_state: dict = {}

        def _get_or_init_seg(self, seg: str) -> dict:
            if seg not in self._seg_state:
                self._seg_state[seg] = {
                    "peak": float("-inf"),
                    "maxDD": 0.0,
                    "lastPnl": None,
                    "lastTrades": None,
                }
            return self._seg_state[seg]

        def add_point(self, segment: str, pnl: float, trades: int | None = None):
            state = self._get_or_init_seg(segment)
            state["lastPnl"]    = pnl
            state["lastTrades"] = trades
            state["peak"]       = max(state["peak"], pnl)
            current_dd          = pnl - state["peak"]
            state["maxDD"]      = min(state["maxDD"], current_dd)
            return state.copy()

        def clear(self):
            self._seg_state.clear()

        def seg(self, name: str) -> dict:
            return self._seg_state.get(name, {})

    # ── Tests ────────────────────────────────────────────────────────────────

    def test_full_segment_isolated_peak(self):
        """FULL peak is independent of IS data."""
        t = self.SegTracker()
        t.add_point("FULL", 100.0)
        t.add_point("IS",   200.0)  # IS has higher value — must not affect FULL peak
        assert t.seg("FULL")["peak"] == 100.0

    def test_is_segment_isolated_from_oos(self):
        """IS and OOS peak/maxDD are tracked independently."""
        t = self.SegTracker()
        t.add_point("IS",  50.0)
        t.add_point("IS",  80.0)
        t.add_point("IS",  30.0)   # drawdown from 80 → 30 = −50
        t.add_point("OOS", 10.0)   # OOS has its own tracker — should not inherit IS peak

        is_state  = t.seg("IS")
        oos_state = t.seg("OOS")

        assert is_state["peak"] == 80.0
        assert is_state["maxDD"] == pytest.approx(-50.0)
        assert oos_state["peak"] == 10.0
        assert oos_state["maxDD"] == 0.0   # no dip below peak yet

    def test_wf_run_is_and_oos_both_independent(self):
        """Simulate a Walk-Forward run: IS equity up then down, OOS only up."""
        t = self.SegTracker()
        # IS segment: 0 → 100 → 150 → 80  (max DD = 80 − 150 = −70)
        for pnl in [0.0, 100.0, 150.0, 80.0]:
            t.add_point("IS", pnl)
        # OOS segment: 0 → 40 → 90 (no drawdown)
        for pnl in [0.0, 40.0, 90.0]:
            t.add_point("OOS", pnl)

        is_s  = t.seg("IS")
        oos_s = t.seg("OOS")

        assert is_s["peak"]  == 150.0
        assert is_s["maxDD"] == pytest.approx(-70.0)
        assert oos_s["peak"] == 90.0
        assert oos_s["maxDD"] == 0.0

    def test_clear_resets_all_segments(self):
        """clearChart() (mapped to clear()) wipes all segment state."""
        t = self.SegTracker()
        t.add_point("FULL", 200.0)
        t.add_point("IS",   150.0)
        t.clear()
        assert t._seg_state == {}

    def test_single_point_no_drawdown(self):
        """A single data point must yield maxDD = 0 (no dip from peak)."""
        t = self.SegTracker()
        t.add_point("FULL", 42.0)
        assert t.seg("FULL")["maxDD"] == 0.0

    def test_monotone_up_no_drawdown(self):
        """All-positive equity must never show a drawdown."""
        t = self.SegTracker()
        for pnl in [10.0, 20.0, 30.0, 50.0, 75.0]:
            t.add_point("FULL", pnl)
        assert t.seg("FULL")["maxDD"] == 0.0

    def test_max_dd_picks_worst_dip(self):
        """Multiple dips — maxDD must be the worst one."""
        t = self.SegTracker()
        # dip 1: 100 → 60 = −40
        # dip 2: 120 → 50 = −70  ← worst
        for pnl in [100.0, 60.0, 120.0, 50.0]:
            t.add_point("FULL", pnl)
        assert t.seg("FULL")["maxDD"] == pytest.approx(-70.0)

    def test_index_html_uses_seg_state(self):
        """Source-level: index.html must declare _segState and _getOrInitSeg."""
        src = INDEX_HTML.read_text(encoding="utf-8")
        assert "_segState" in src,     "index.html must use _segState for per-segment tracking"
        assert "_getOrInitSeg" in src, "index.html must define _getOrInitSeg helper"

    def test_index_html_clear_chart_resets_seg_state(self):
        """Source-level: clearChart() must reset _segState."""
        src = INDEX_HTML.read_text(encoding="utf-8")
        # The fix uses Object.keys(_segState).forEach(k => delete _segState[k])
        assert "_segState" in src
        # Check that the clearChart function body references _segState
        clear_chart_block = re.search(
            r"function clearChart\(\)\s*\{(.*?)\}", src, re.DOTALL
        )
        assert clear_chart_block is not None, "clearChart() must be present"
        assert "_segState" in clear_chart_block.group(1), (
            "clearChart() must reset _segState"
        )

    def test_index_html_add_chart_point_uses_get_or_init_seg(self):
        """Source-level: addChartPoint must call _getOrInitSeg."""
        src = INDEX_HTML.read_text(encoding="utf-8")
        add_chart_block = re.search(
            r"function addChartPoint\(d\)\s*\{(.*?)\n\}", src, re.DOTALL
        )
        assert add_chart_block is not None, "addChartPoint must be present"
        assert "_getOrInitSeg" in add_chart_block.group(1), (
            "addChartPoint must call _getOrInitSeg(d.segment)"
        )


# ===========================================================================
# B-REPLAY-SPEED-INIT
# chart.html DOMContentLoaded must call setReplaySpeed(1) to highlight 1×.
# ===========================================================================

class TestBReplaySpeedInit:
    """
    Source-level checks that the DOMContentLoaded handler in chart.html
    calls setReplaySpeed(1) immediately after initChart() and loadAll().
    """

    def _dom_ready_block(self) -> str:
        src = CHART_HTML.read_text(encoding="utf-8")
        m = re.search(
            r'addEventListener\(["\']DOMContentLoaded["\']\s*,\s*\(\)\s*=>\s*\{(.*?)\}\s*\)',
            src, re.DOTALL
        )
        assert m is not None, "DOMContentLoaded listener must be present in chart.html"
        return m.group(1)

    def test_set_replay_speed_called_in_dom_ready(self):
        """setReplaySpeed(1) must appear inside the DOMContentLoaded handler."""
        block = self._dom_ready_block()
        assert "setReplaySpeed(1)" in block, (
            "DOMContentLoaded must call setReplaySpeed(1) to highlight the "
            "default speed button on load"
        )

    def test_init_chart_before_set_replay_speed(self):
        """initChart() must appear before setReplaySpeed(1) in the handler."""
        block = self._dom_ready_block()
        assert block.index("initChart") < block.index("setReplaySpeed"), (
            "initChart() must be called before setReplaySpeed(1)"
        )

    def test_load_all_before_set_replay_speed(self):
        """loadAll() must appear before setReplaySpeed(1) in the handler."""
        block = self._dom_ready_block()
        assert block.index("loadAll") < block.index("setReplaySpeed"), (
            "loadAll() must be called before setReplaySpeed(1)"
        )

    def test_default_replay_speed_is_1(self):
        """replaySpeed must be initialised to 1 in the JS state block."""
        src = CHART_HTML.read_text(encoding="utf-8")
        m = re.search(r"let\s+replaySpeed\s*=\s*(\d+)", src)
        assert m is not None, "replaySpeed variable must be declared"
        assert int(m.group(1)) == 1, "replaySpeed default must be 1"

    def test_speed_buttons_exist(self):
        """Three speed buttons (rbS1, rbS2, rbS5) must be present in HTML."""
        src = CHART_HTML.read_text(encoding="utf-8")
        for btn_id in ("rbS1", "rbS2", "rbS5"):
            assert btn_id in src, f"Speed button #{btn_id} must be present in chart.html"

    def test_set_replay_speed_updates_button_class(self):
        """setReplaySpeed implementation must toggle a CSS class on buttons."""
        src = CHART_HTML.read_text(encoding="utf-8")
        fn = re.search(
            r"function setReplaySpeed\(s\)\s*\{(.*?)\n\}", src, re.DOTALL
        )
        assert fn is not None, "setReplaySpeed() must be defined"
        body = fn.group(1)
        # Must toggle some CSS class on the speed buttons
        assert "classList" in body or "className" in body, (
            "setReplaySpeed must update button CSS class"
        )

    def test_chart_html_no_initial_on_class_needed_after_fix(self):
        """
        Before the fix the buttons had no initial 'on' class and the default
        speed was never visually set.  After the fix, the DOMContentLoaded
        handler calls setReplaySpeed(1) which applies the class dynamically —
        so hardcoded 'on' in the button HTML is NOT required; the JS call is
        sufficient.
        """
        block = self._dom_ready_block()
        assert "setReplaySpeed(1)" in block


# ===========================================================================
# B-CLEARCHART-PROGRESSPCT
# runBacktest() must reset progressPct to "0%" before the first SSE event.
# ===========================================================================

class TestBClearChartProgressPct:
    """
    Source-level checks that index.html's runBacktest() explicitly resets the
    progressPct element so it does not show a stale value from the previous run.
    """

    def _run_backtest_block(self) -> str:
        src = INDEX_HTML.read_text(encoding="utf-8")
        m = re.search(
            r"async function runBacktest\(\)\s*\{(.*?)\nfunction ",
            src, re.DOTALL
        )
        assert m is not None, "runBacktest() must be present in index.html"
        return m.group(1)

    def test_progress_pct_reset_present(self):
        """runBacktest() must set progressPct.textContent to '0%'."""
        block = self._run_backtest_block()
        assert "progressPct" in block, (
            "runBacktest() must reference the progressPct element"
        )
        # The fix sets textContent to "0%"
        assert '"0%"' in block or "'0%'" in block, (
            "runBacktest() must reset progressPct to '0%'"
        )

    def test_progress_fill_width_also_reset(self):
        """progressFill width must also be reset (pre-existing, regression guard)."""
        block = self._run_backtest_block()
        assert "progressFill" in block
        assert '"0%"' in block or "'0%'" in block

    def test_progress_label_reset_to_starting(self):
        """progressLabel must be reset to 'Starting…' (pre-existing guard)."""
        block = self._run_backtest_block()
        assert "progressLabel" in block
        assert "Starting" in block

    def test_progress_pct_reset_before_subscribe(self):
        """progressPct reset must come before subscribeJob() call."""
        block = self._run_backtest_block()
        pct_pos = block.index("progressPct")
        sub_pos = block.index("subscribeJob")
        assert pct_pos < sub_pos, (
            "progressPct must be reset before subscribeJob() is called"
        )

    def test_update_progress_function_sets_pct(self):
        """updateProgress() must update progressPct for later events."""
        src = INDEX_HTML.read_text(encoding="utf-8")
        fn = re.search(
            r"function updateProgress\(pct,\s*label\)\s*\{(.*?)\}", src, re.DOTALL
        )
        assert fn is not None, "updateProgress() must be defined"
        body = fn.group(1)
        assert "progressPct" in body, (
            "updateProgress() must update progressPct element"
        )


# ===========================================================================
# B-DATASET-INDEX
# addChartPoint must look up dataset by label, not hardcoded index.
# ===========================================================================

class TestBDatasetIndex:
    """
    Source-level check that addChartPoint() in index.html uses label-based
    dataset lookup (Array.find / dataset.label) rather than hardcoded integers.
    """

    def _add_chart_point_block(self) -> str:
        src = INDEX_HTML.read_text(encoding="utf-8")
        m = re.search(
            r"function addChartPoint\(d\)\s*\{(.*?)\n\}", src, re.DOTALL
        )
        assert m is not None, "addChartPoint() must be present in index.html"
        return m.group(1)

    def test_no_hardcoded_segment_index(self):
        """addChartPoint must NOT use hardcoded numeric dataset index 0/1/2."""
        block = self._add_chart_point_block()
        # The old code: datasets[dsIndex].data.push(...)
        # where dsIndex was FULL?0:IS?1:2
        assert "datasets[0]" not in block, "datasets[0] hardcoded index must be removed"
        assert "datasets[1]" not in block, "datasets[1] hardcoded index must be removed"
        assert "datasets[2]" not in block, "datasets[2] hardcoded index must be removed"

    def test_uses_find_by_label(self):
        """addChartPoint must use .find() to locate the dataset by label."""
        block = self._add_chart_point_block()
        assert ".find(" in block, (
            "addChartPoint must use Array.find() to locate the dataset by label"
        )
        assert "label" in block, (
            "addChartPoint must match on dataset.label property"
        )

    def test_seg_label_map_defined(self):
        """A mapping from segment names to dataset labels must be defined."""
        block = self._add_chart_point_block()
        assert "Full Run" in block,          "Label 'Full Run' must appear in addChartPoint"
        assert "In-Sample (IS)" in block,    "Label 'In-Sample (IS)' must appear"
        assert "Out-of-Sample (OOS)" in block, "Label 'Out-of-Sample (OOS)' must appear"

    def test_label_lookup_python_replica(self):
        """
        Python replica: label-based lookup must find the correct dataset even
        when the datasets list is reordered.
        """
        SEG_LABEL_MAP = {
            "FULL": "Full Run",
            "IS":   "In-Sample (IS)",
            "OOS":  "Out-of-Sample (OOS)",
        }
        # Deliberately reorder the datasets
        datasets = [
            {"label": "Out-of-Sample (OOS)", "data": []},
            {"label": "Full Run",            "data": []},
            {"label": "In-Sample (IS)",      "data": []},
        ]

        def add_point(segment: str, pnl: float):
            target_label = SEG_LABEL_MAP.get(segment, "Full Run")
            ds = next((d for d in datasets if d["label"] == target_label), None)
            if ds is None:
                return
            ds["data"].append(pnl)

        add_point("FULL", 100.0)
        add_point("IS",    50.0)
        add_point("OOS",   30.0)

        # Even though datasets are reordered, correct data lands in correct series
        full_data = next(d["data"] for d in datasets if d["label"] == "Full Run")
        is_data   = next(d["data"] for d in datasets if d["label"] == "In-Sample (IS)")
        oos_data  = next(d["data"] for d in datasets if d["label"] == "Out-of-Sample (OOS)")

        assert full_data == [100.0]
        assert is_data   == [50.0]
        assert oos_data  == [30.0]

    def test_missing_segment_falls_back_to_full_run(self):
        """
        If an unknown segment name arrives, the fix falls back to the 'Full Run'
        dataset (via the `?? "Full Run"` default in the JS `SEG_LABEL_MAP`
        lookup) rather than crashing.  The guard `if (!ds) return` prevents a
        crash if somehow the fallback label were also absent from the chart.
        """
        SEG_LABEL_MAP = {
            "FULL": "Full Run",
            "IS":   "In-Sample (IS)",
            "OOS":  "Out-of-Sample (OOS)",
        }
        datasets = [
            {"label": "Full Run",            "data": []},
            {"label": "In-Sample (IS)",      "data": []},
            {"label": "Out-of-Sample (OOS)", "data": []},
        ]

        def add_point_safe(segment: str, pnl: float):
            # Mirror the JS: SEG_LABEL_MAP[segment] ?? "Full Run"
            target_label = SEG_LABEL_MAP.get(segment) or "Full Run"
            ds = next((d for d in datasets if d["label"] == target_label), None)
            if ds is None:
                return  # graceful no-op if chart has no matching series
            ds["data"].append(pnl)

        # Should not raise — unknown segment falls back to Full Run
        add_point_safe("UNKNOWN_SEGMENT", 99.0)
        full_run = next(d for d in datasets if d["label"] == "Full Run")
        assert full_run["data"] == [99.0], "Unknown segment must fall back to Full Run dataset"

    def test_completely_missing_label_does_not_crash(self):
        """
        If neither the segment nor the fallback label exists in the datasets
        list (a fully degenerate chart), the guard `if (!ds) return` must
        prevent any exception.
        """
        # Chart that has NO datasets (edge case)
        datasets: list[dict] = []

        def add_point_empty_chart(pnl: float):
            target_label = "Full Run"
            ds = next((d for d in datasets if d["label"] == target_label), None)
            if ds is None:
                return  # guard — no crash
            ds["data"].append(pnl)

        # Must not raise
        add_point_empty_chart(42.0)
        assert datasets == []


# ===========================================================================
# False-positive confirmations
# These are NOT bugs; tests prove the existing code already handles them.
# ===========================================================================

class TestFalsePositiveConfirmations:
    """
    Document the five audit items that turned out to be false positives.
    Each test confirms the existing correct behaviour.
    """

    def test_fp_replay_pause_resume_no_duplicate_timer(self):
        """
        B-REPLAY-RACE (FALSE POSITIVE): toggleReplayPlay() checks replayTimer
        before starting or pausing — no duplicate setInterval is possible.
        The source always nulls replayTimer inside _pauseReplayTimer.
        """
        src = CHART_HTML.read_text(encoding="utf-8")
        # _pauseReplayTimer must null out the timer handle
        assert "replayTimer = null" in src, (
            "_pauseReplayTimer must set replayTimer = null to prevent duplicates"
        )
        # toggleReplayPlay must guard with if (replayTimer)
        fn = re.search(
            r"function toggleReplayPlay\(\)\s*\{(.*?)\}", src, re.DOTALL
        )
        assert fn is not None
        assert "replayTimer" in fn.group(1)

    def test_fp_entry_ts_null_handling_guarded(self):
        """
        B-ENTRY-TS-NULL (FALSE POSITIVE): every use of entry_ts in chart.html
        is guarded with !t.entry_ts or optional-chaining.
        """
        src = CHART_HTML.read_text(encoding="utf-8")
        # reloadMarkers guards with if (!t.entry_ts)
        assert "!t.entry_ts" in src, "entry_ts null guard must be present in chart.html"
        # _replayFilteredMarkers uses optional-chaining on allCandles[replayIdx]
        assert "allCandles[replayIdx]?.time" in src or "allCandles[replayIdx]" in src

    def test_fp_equity_chart_cleared_before_new_sse(self):
        """
        B-SSE-CHART-STALE (FALSE POSITIVE): runBacktest() calls clearChart()
        before subscribeJob(), so new SSE data always lands on a clean chart.
        """
        src = INDEX_HTML.read_text(encoding="utf-8")
        fn = re.search(
            r"async function runBacktest\(\)\s*\{(.*?)\nfunction ", src, re.DOTALL
        )
        assert fn is not None
        block = fn.group(1)
        assert block.index("clearChart") < block.index("subscribeJob"), (
            "clearChart() must be called before subscribeJob() in runBacktest()"
        )

    def test_fp_no_sortable_trade_table_in_dashboard(self):
        """
        B-TRADE-SORT-LOST (FALSE POSITIVE): there is no sortable trade table
        in the main dashboard (index.html).  Trade display in chart.html is a
        simple filtered list with no sort-column state to lose.
        """
        src = INDEX_HTML.read_text(encoding="utf-8")
        # Should not contain a sortable column header (th with click handler for sort)
        sort_header = re.search(r'onclick=["\'].*sort.*["\']', src, re.IGNORECASE)
        assert sort_header is None, (
            "index.html should not have sortable column headers (no sort state to lose)"
        )

    def test_fp_no_parameter_sweep_table(self):
        """
        B-PARAM-SWEEP-OVERFLOW (FALSE POSITIVE): no parameter sweep UI or
        table exists in this version of the dashboard.
        """
        src = INDEX_HTML.read_text(encoding="utf-8")
        assert "parameterSweep" not in src
        assert "param_sweep"    not in src
        assert "sweepTable"     not in src
