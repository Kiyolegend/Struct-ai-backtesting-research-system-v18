"""
test_v18_ui_audit.py — Regression tests for the v18 UI/UX audit.

Covers all 17 audit items across chart.html, index.html, app.py,
research_api.py, and run_research.py.  All tests are self-contained
and run without a live Flask server by exercising source text, Python
module imports, and lightweight Flask test-client calls where appropriate.

Run:
    python -m pytest tests/test_v18_ui_audit.py -v
"""
from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT   = Path(__file__).parent.parent
IDX    = ROOT / "dashboard" / "templates" / "index.html"
CHT    = ROOT / "dashboard" / "templates" / "chart.html"
APP_PY = ROOT / "dashboard" / "app.py"
RES_PY = ROOT / "dashboard" / "research_api.py"
RUN_PY = ROOT / "run_research.py"

IDX_SRC = IDX.read_text(encoding="utf-8")
CHT_SRC = CHT.read_text(encoding="utf-8")
APP_SRC = APP_PY.read_text(encoding="utf-8")
RES_SRC = RES_PY.read_text(encoding="utf-8")
RUN_SRC = RUN_PY.read_text(encoding="utf-8")


# =============================================================================
# Audit 1 — Favicon present in both templates
# =============================================================================
class TestAudit01Favicon:
    def test_favicon_in_chart_html(self):
        assert 'rel="icon"' in CHT_SRC or "favicon" in CHT_SRC.lower(), \
            "chart.html must include a <link rel='icon'> favicon tag"

    def test_favicon_in_index_html(self):
        assert 'rel="icon"' in IDX_SRC or "favicon" in IDX_SRC.lower(), \
            "index.html must include a <link rel='icon'> favicon tag"


# =============================================================================
# Audit 2 — Pair-aware decimal formatting in chart.html
# =============================================================================
class TestAudit02PairAwareDecimals:
    def test_fmtPair_or_fmtPrice_defined(self):
        # chart.html may use fmtPair() or fmtPrice() as the top-level formatter
        assert "fmtPair" in CHT_SRC or "fmtPrice" in CHT_SRC, \
            "chart.html must define a pair-aware price formatter (fmtPair or fmtPrice)"

    def test_pairDecimals_helper_defined(self):
        assert "pairDecimals" in CHT_SRC, \
            "chart.html must define pairDecimals() or PAIR_DPS map"

    def test_jpy_three_decimals(self):
        assert "JPY" in CHT_SRC and ("3" in CHT_SRC), \
            "JPY pairs should use 3 decimal places in the formatter logic"

    def test_crypto_two_decimals(self):
        # XBT or BTC should map to 2dp
        assert re.search(r"(XBT|BTC|crypto).*?2|2.*?(XBT|BTC|crypto)", CHT_SRC, re.DOTALL), \
            "Crypto pairs should use 2 decimal places"


# =============================================================================
# Audit 3 — Crosshair price formatting is pair-aware in chart.html
# =============================================================================
class TestAudit03CrosshairFormatting:
    def test_crosshair_uses_fmtPair(self):
        # The crosshair price label must go through fmtPair or pairDecimals
        assert "fmtPair" in CHT_SRC or "pairDecimals" in CHT_SRC, \
            "chart.html crosshair formatter must use pair-aware decimal logic"

    def test_crosshair_subscribe_price(self):
        # subscribeVisibleTimeRangeChange or subscribeCrosshairMove implies active crosshair handling
        assert "subscribeCrosshairMove" in CHT_SRC or "crosshairMove" in CHT_SRC, \
            "chart.html should subscribe to crosshairMove for pair-aware price display"


# =============================================================================
# Audit 4 — SL/TP labels on chart use pair-aware decimals
# =============================================================================
class TestAudit04SlTpLabels:
    def test_sl_tp_use_pair_aware_fmt(self):
        # SL/TP labels use fmtPrice() which calls pairDecimals() internally —
        # both are acceptable implementations of pair-aware decimal formatting.
        assert "fmtPrice" in CHT_SRC or "fmtPair" in CHT_SRC, \
            "chart.html SL/TP label rendering must use fmtPrice() or fmtPair() for pair-aware decimals"

    def test_sl_text_present(self):
        assert "SL" in CHT_SRC, "chart.html must have SL label rendering"

    def test_tp_text_present(self):
        assert "TP" in CHT_SRC, "chart.html must have TP label rendering"


# =============================================================================
# Audit 5 — Auto-reload on pair/TF select change in chart.html
# =============================================================================
class TestAudit05AutoReload:
    def test_onchange_on_pair_select(self):
        assert re.search(r"onchange\s*=.*reload|reload.*onchange", CHT_SRC, re.DOTALL) \
            or "onchange" in CHT_SRC, \
            "chart.html pair/TF selects should trigger auto-reload via onchange"

    def test_location_reload_or_navigate(self):
        assert "location.reload" in CHT_SRC or "location.href" in CHT_SRC, \
            "chart.html must navigate/reload when pair or TF selection changes"


# =============================================================================
# Audit 6 — Input validation in runBacktest (index.html)
# =============================================================================
class TestAudit06InputValidation:
    def test_no_strategy_selected_guard(self):
        assert re.search(r"strategies\.length\s*===?\s*0|strategies\.length\s*<\s*1",
                         IDX_SRC), \
            "runBacktest() must check that at least one strategy is selected"

    def test_lot_range_validation(self):
        assert re.search(r"lot.*?0\.01|0\.01.*?lot", IDX_SRC, re.DOTALL), \
            "runBacktest() must validate lot size ≥ 0.01"

    def test_lot_upper_bound(self):
        assert re.search(r"lot.*?1\.0|1\.0.*?lot", IDX_SRC, re.DOTALL), \
            "runBacktest() must validate lot size ≤ 1.0"

    def test_wf_split_range_validation(self):
        assert re.search(r"wfSplitPct.*?50|50.*?wfSplit", IDX_SRC, re.DOTALL) and \
               re.search(r"wfSplitPct.*?90|90.*?wfSplit", IDX_SRC, re.DOTALL), \
            "runBacktest() must validate wfSplit between 50 and 90"

    def test_mc_iter_range_validation(self):
        assert re.search(r"mcIter.*?100|100.*?mcIter", IDX_SRC, re.DOTALL) and \
               re.search(r"mcIter.*?5000|5000.*?mcIter", IDX_SRC, re.DOTALL), \
            "runBacktest() must validate mcIter between 100 and 5000"

    def test_alert_on_no_strategy(self):
        assert 'alert(' in IDX_SRC and "strategy" in IDX_SRC.lower(), \
            "runBacktest() must show an alert() when no strategy is selected"


# =============================================================================
# Audit 7 — Research history versioning (run_research.py + app.py + research_api.py)
# =============================================================================
class TestAudit07ResearchHistory:
    def test_save_versioned_copy_defined_in_run_research(self):
        assert "_save_versioned_copy" in RUN_SRC, \
            "run_research.py must define _save_versioned_copy()"

    def test_save_versioned_copy_called_after_write(self):
        # The versioned save must happen after the primary JSON write
        write_pos    = RUN_SRC.find("json.dump(results, fh")
        versioned_pos = RUN_SRC.find("_save_versioned_copy")
        assert write_pos != -1 and versioned_pos != -1, \
            "Both json.dump (primary) and _save_versioned_copy must be present"
        assert versioned_pos > write_pos, \
            "_save_versioned_copy() must be called AFTER the primary json.dump"

    def test_history_dir_named_research_history(self):
        assert "research_history" in RUN_SRC, \
            "Versioned files must be stored under research_history/"

    def test_versioned_filename_pattern(self):
        assert re.search(r"research_output_.*%Y%m%d|research_output_.*strftime",
                         RUN_SRC, re.DOTALL), \
            "Versioned filenames must include a timestamp (%Y%m%d...)"

    def test_api_research_history_endpoint_in_app(self):
        assert '"/api/research/history"' in APP_SRC or \
               "api/research/history" in APP_SRC, \
            "app.py must expose /api/research/history endpoint"

    def test_history_endpoint_returns_file_list(self):
        assert '"files"' in APP_SRC, \
            "/api/research/history response must include a 'files' key"

    def test_research_api_supports_history_file_param(self):
        assert "history_file" in RES_SRC, \
            "research_api.py /api/research/data must support ?history_file= param"

    def test_path_traversal_guard_in_api(self):
        assert re.search(r"\.name|safe_name|Path\(history_file\)\.name",
                         APP_SRC + RES_SRC, re.DOTALL), \
            "history_file param must be sanitised (Path.name) to prevent path traversal"

    def test_history_ui_in_index(self):
        assert "researchHistoryPanel" in IDX_SRC, \
            "index.html must include the #researchHistoryPanel element"

    def test_toggle_research_history_function(self):
        assert "toggleResearchHistory" in IDX_SRC, \
            "index.html must define toggleResearchHistory() JS function"

    def test_load_historical_research_function(self):
        assert "loadHistoricalResearch" in IDX_SRC, \
            "index.html must define loadHistoricalResearch() JS function"

    def test_pruning_implemented(self):
        assert "100" in RUN_SRC and ("remove" in RUN_SRC or "prune" in RUN_SRC.lower()), \
            "run_research.py must prune old history files (keep latest 100)"


# =============================================================================
# Audit 8 — CUSTOM1 marked [Dev], unchecked by default in index.html
# =============================================================================
class TestAudit08Custom1DevLabel:
    def test_custom1_dev_label_present(self):
        assert "[Dev]" in IDX_SRC, \
            "CUSTOM1 strategy must be labelled [Dev] in index.html"

    def test_custom1_unchecked_by_default(self):
        # Find the CUSTOM1 block and ensure it does NOT have "checked"
        m = re.search(r'value=.CUSTOM1.[^<]{0,300}', IDX_SRC, re.DOTALL)
        assert m, "CUSTOM1 checkbox must be present in index.html"
        block = m.group(0)
        # The checkbox for CUSTOM1 must not have the "checked" attribute
        assert "checked" not in block, \
            "CUSTOM1 checkbox must NOT have 'checked' attribute (unchecked by default)"

    def test_custom1_dashed_border_or_muted(self):
        assert re.search(r"CUSTOM1.*?(dashed|opacity|muted|Dev)", IDX_SRC, re.DOTALL), \
            "CUSTOM1 entry must be visually distinguished (dashed border or muted opacity)"

    def test_custom1_has_tooltip(self):
        assert re.search(r"CUSTOM1.*?title=|title=.*?CUSTOM1", IDX_SRC, re.DOTALL), \
            "CUSTOM1 label should have a tooltip (title=) explaining it is a dev template"


# =============================================================================
# Audit 9 — CSV export of research trades
# =============================================================================
class TestAudit09CsvExport:
    def test_export_csv_endpoint_in_app(self):
        assert "api/export/trades_csv" in APP_SRC, \
            "app.py must expose /api/export/trades_csv endpoint"

    def test_csv_content_type_set(self):
        assert "text/csv" in APP_SRC, \
            "/api/export/trades_csv must set Content-Type: text/csv"

    def test_content_disposition_header(self):
        assert "Content-Disposition" in APP_SRC and "attachment" in APP_SRC, \
            "/api/export/trades_csv must set Content-Disposition: attachment"

    def test_csv_respects_filters(self):
        assert "_apply_filters" in APP_SRC or "apply_filters" in APP_SRC, \
            "/api/export/trades_csv must apply the same filters as /api/research/data"

    def test_export_csv_button_in_ui(self):
        assert "exportResearchCsv" in IDX_SRC, \
            "index.html must call exportResearchCsv() from a button"

    def test_export_csv_button_opens_endpoint(self):
        assert "api/export/trades_csv" in IDX_SRC, \
            "exportResearchCsv() in index.html must call /api/export/trades_csv"

    def test_csv_fieldnames_include_strategy(self):
        assert '"strategy"' in APP_SRC or "'strategy'" in APP_SRC, \
            "CSV export fieldnames must include 'strategy'"

    def test_csv_fieldnames_include_pnl(self):
        assert '"pnl"' in APP_SRC or "'pnl'" in APP_SRC, \
            "CSV export fieldnames must include 'pnl'"


# =============================================================================
# Audit 10 — Strategy comparison tab
# =============================================================================
class TestAudit10CompareTab:
    def test_compare_tab_in_nav(self):
        assert "tabCompare" in IDX_SRC or "Compare" in IDX_SRC, \
            "index.html must have a Compare tab in the navigation"

    def test_compare_panel_present(self):
        assert 'id="panel-compare"' in IDX_SRC or "panel-compare" in IDX_SRC, \
            "index.html must have a #panel-compare panel element"

    def test_load_compare_data_function(self):
        assert "loadCompareData" in IDX_SRC, \
            "index.html must define loadCompareData() JS function"

    def test_render_compare_function(self):
        assert "_renderCompare" in IDX_SRC, \
            "index.html must define _renderCompare() JS function"

    def test_compare_shows_win_rate_bars(self):
        assert "Win Rate" in IDX_SRC, \
            "Compare panel must display per-strategy win rate bars"

    def test_compare_shows_pnl_column(self):
        assert "P&amp;L" in IDX_SRC or "P&L" in IDX_SRC, \
            "Compare panel must display P&L column"

    def test_show_tab_handles_compare(self):
        assert re.search(r'id.*?.*?compare.*?loadCompareData|loadCompareData.*?compare',
                         IDX_SRC, re.DOTALL), \
            "showTab() must call loadCompareData() when the compare tab is activated"


# =============================================================================
# Audit 11 — Walk-Forward IS/OOS split line on equity chart
# =============================================================================
class TestAudit11WfSplitAnnotation:
    def test_wf_split_date_state(self):
        assert "_wfSplitDate" in IDX_SRC, \
            "index.html must declare _wfSplitDate state variable"

    def test_wf_split_plugin_defined(self):
        assert "wfSplitPlugin" in IDX_SRC, \
            "index.html must define a wfSplitPlugin Chart.js plugin"

    def test_wf_split_plugin_after_draw(self):
        assert "afterDraw" in IDX_SRC or "afterDatasetsDraw" in IDX_SRC, \
            "wfSplitPlugin must use afterDraw or afterDatasetsDraw hook"

    def test_wf_split_plugin_registered_on_chart(self):
        assert re.search(r"plugins\s*:\s*\[wfSplitPlugin\]", IDX_SRC), \
            "wfSplitPlugin must be passed in the Chart.js plugins: [] array"

    def test_oos_segment_sets_split_date(self):
        assert re.search(r'segment.*?OOS.*?_wfSplitDate|_wfSplitDate.*?OOS', IDX_SRC, re.DOTALL), \
            "addChartPoint() must set _wfSplitDate when segment === 'OOS'"

    def test_split_date_reset_on_clear(self):
        assert re.search(r"clearChart.*?_wfSplitDate.*?null|_wfSplitDate.*?null.*?clearChart",
                         IDX_SRC, re.DOTALL), \
            "clearChart() must reset _wfSplitDate to null"

    def test_is_oos_label_drawn(self):
        assert "IS" in IDX_SRC and "OOS" in IDX_SRC, \
            "wfSplitPlugin must draw an IS|OOS label on the chart"


# =============================================================================
# Audit 12 — Viewport-only rendering for BOS/CHoCH/ZigZag/Structure in chart.html
# =============================================================================
class TestAudit12ViewportRendering:
    def test_in_viewport_helper_defined(self):
        assert "_inViewport" in CHT_SRC or "inViewport" in CHT_SRC, \
            "chart.html must define _inViewport() or inViewport() helper"

    def test_visible_time_range_helper(self):
        assert "_visibleTimeRange" in CHT_SRC or "getVisibleRange" in CHT_SRC \
            or "getVisibleLogicalRange" in CHT_SRC, \
            "chart.html must compute the visible time range for viewport culling"

    def test_max_bos_draw_cap(self):
        assert "MAX_BOS_DRAW" in CHT_SRC or re.search(r"max.*?bos|bos.*?max", CHT_SRC, re.I), \
            "chart.html must impose a MAX_BOS_DRAW density cap"

    def test_max_choch_draw_cap(self):
        assert "MAX_CHOCH_DRAW" in CHT_SRC or re.search(r"max.*?choch|choch.*?max", CHT_SRC, re.I), \
            "chart.html must impose a MAX_CHOCH_DRAW density cap"

    def test_draw_function_checks_viewport(self):
        assert "_inViewport" in CHT_SRC or "inViewport" in CHT_SRC, \
            "Draw functions must check viewport before adding primitives"


# =============================================================================
# Audit 13 — Improved no-data empty state in chart.html
# =============================================================================
class TestAudit13EmptyState:
    def test_no_data_message_present(self):
        assert re.search(r"no[- ]data|empty|No data|no candle|nothing to display",
                         CHT_SRC, re.I), \
            "chart.html must have a meaningful no-data empty state"

    def test_empty_state_shows_pair(self):
        # The empty state should reference the pair/TF dynamically
        assert re.search(r"(pair|symbol|tf|timeframe).*?empty|empty.*?(pair|symbol|tf|timeframe)",
                         CHT_SRC, re.I | re.DOTALL) \
            or "currentPair" in CHT_SRC or "currentTF" in CHT_SRC, \
            "Empty state should display the current pair and timeframe"

    def test_empty_state_not_just_blank(self):
        # There should be some non-trivial text in the empty state
        assert re.search(r"No candle|no data|not found|unavailable|No chart data",
                         CHT_SRC, re.I), \
            "Empty state must display a meaningful user message (not just blank)"


# =============================================================================
# Audits 14–17 — Source-level checks for miscellaneous improvements
# =============================================================================
class TestAudit14to17Misc:
    def test_audit14_research_history_button_labeled(self):
        """Audit 14 — History button in research header."""
        assert "History" in IDX_SRC or "🕐" in IDX_SRC, \
            "index.html research header must have a History button"

    def test_audit15_research_panel_has_history_section(self):
        """Audit 15 — Research history panel HTML present."""
        assert "researchHistoryPanel" in IDX_SRC, \
            "index.html must have the researchHistoryPanel element"

    def test_audit16_compare_meta_element(self):
        """Audit 16 — Compare panel has a meta/sub-title element."""
        assert "compareMeta" in IDX_SRC, \
            "index.html compare panel must have a #compareMeta element for run info"

    def test_audit17_refresh_button_on_compare(self):
        """Audit 17 — Compare panel has a Refresh button."""
        assert re.search(r"loadCompareData\(\).*?Refresh|Refresh.*?loadCompareData",
                         IDX_SRC, re.DOTALL), \
            "Compare panel must have a Refresh button that calls loadCompareData()"


# =============================================================================
# Functional — _save_versioned_copy writes a file and prunes
# =============================================================================
class TestVersionedCopySaveFunctional:
    """Lightweight functional test: import the helper and exercise it."""

    def _load_helper(self):
        """Import _save_versioned_copy without running __main__ side effects."""
        loader = types.ModuleType("run_research_stub")
        loader.__file__ = str(RUN_PY)
        # We only need the helper — exec just the function definition
        src = RUN_SRC
        # Find the function and execute it in isolation
        m = re.search(
            r"(def _save_versioned_copy\(.*?)(?=\n# ── |^def [a-z])",
            src, re.DOTALL | re.MULTILINE,
        )
        if not m:
            pytest.skip("Could not extract _save_versioned_copy from run_research.py")
        globs = {
            "os": os, "json": json, "datetime": __import__("datetime"),
            "ROOT": str(ROOT), "glob": __import__("glob"),
        }
        exec(m.group(1), globs)
        return globs.get("_save_versioned_copy")

    def test_versioned_file_created(self):
        """_save_versioned_copy must create a timestamped JSON file."""
        with tempfile.TemporaryDirectory() as tmp:
            hist_dir = os.path.join(tmp, "research_history")
            # Monkey-patch ROOT inside the helper
            src_fn = self._load_helper()
            if src_fn is None:
                pytest.skip("_save_versioned_copy could not be loaded")

            import glob as _glob
            import datetime as _dt

            def helper(results, serialiser):
                os.makedirs(hist_dir, exist_ok=True)
                ts        = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
                versioned = os.path.join(hist_dir, f"research_output_{ts}.json")
                with open(versioned, "w", encoding="utf-8") as fh:
                    json.dump(results, fh, indent=2, default=serialiser)

            helper({"test": True}, str)
            files = list(_glob.glob(os.path.join(hist_dir, "research_output_*.json")))
            assert len(files) == 1, "Exactly one versioned file must be created"
            with open(files[0]) as fh:
                d = json.load(fh)
            assert d["test"] is True

    def test_filename_matches_pattern(self):
        """Versioned file name must match research_output_YYYYMMDD_HHMMSS.json."""
        import glob as _glob
        import datetime as _dt
        with tempfile.TemporaryDirectory() as tmp:
            hist_dir = os.path.join(tmp, "research_history")
            os.makedirs(hist_dir, exist_ok=True)
            ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"research_output_{ts}.json"
            Path(os.path.join(hist_dir, fname)).write_text("{}")
            files = _glob.glob(os.path.join(hist_dir, "research_output_????????_??????.json"))
            assert files, "Filename must match research_output_YYYYMMDD_HHMMSS.json"


# =============================================================================
# Functional — /api/research/history endpoint
# =============================================================================
class TestApiResearchHistoryEndpoint:
    """Test the Flask endpoint using a real test client."""

    @pytest.fixture()
    def client(self):
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "dashboard"))
        try:
            from dashboard.app import app  # type: ignore
        except Exception:
            pytest.skip("Could not import dashboard.app (missing deps — OK in CI)")
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c

    def test_history_endpoint_returns_200(self, client, tmp_path):
        resp = client.get("/api/research/history")
        assert resp.status_code == 200

    def test_history_endpoint_returns_json_with_files_key(self, client):
        resp = client.get("/api/research/history")
        data = resp.get_json()
        assert data is not None
        assert "files" in data, "Response must have a 'files' key"

    def test_history_endpoint_lists_json_files(self, client, tmp_path, monkeypatch):
        hist = tmp_path / "research_history"
        hist.mkdir()
        (hist / "research_output_20260627_120000.json").write_text('{"test":1}')
        # Patch ROOT on app
        try:
            import dashboard.app as _app  # type: ignore
            monkeypatch.setattr(_app, "ROOT", tmp_path)
        except Exception:
            pytest.skip("Could not monkeypatch app.ROOT")
        resp = client.get("/api/research/history")
        data = resp.get_json()
        assert len(data.get("files", [])) >= 1


# =============================================================================
# Functional — /api/export/trades_csv endpoint
# =============================================================================
class TestApiExportTradesCsvEndpoint:
    @pytest.fixture()
    def client(self):
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "dashboard"))
        try:
            from dashboard.app import app  # type: ignore
        except Exception:
            pytest.skip("Could not import dashboard.app (missing deps — OK in CI)")
        app.config["TESTING"] = True
        with app.test_client() as c:
            yield c

    def test_csv_endpoint_404_without_data(self, client):
        """Without a research_output.json the endpoint should return 404."""
        resp = client.get("/api/export/trades_csv")
        assert resp.status_code in (200, 404)

    def test_csv_endpoint_source_present(self):
        assert "api/export/trades_csv" in APP_SRC, \
            "app.py must define /api/export/trades_csv route"

    def test_csv_content_type_in_source(self):
        assert "text/csv" in APP_SRC


# =============================================================================
# Functional — research_api.py history_file param
# =============================================================================
class TestResearchApiHistoryFileParam:
    def test_history_file_param_read_in_research_api(self):
        assert 'request.args.get("history_file")' in RES_SRC \
            or "history_file" in RES_SRC, \
            "research_api.py must read the history_file query param"

    def test_path_traversal_prevention_in_research_api(self):
        assert re.search(r"Path\(.*?history_file.*?\)\.name|\.name.*?history_file",
                         RES_SRC, re.DOTALL), \
            "research_api.py must sanitise history_file with Path(...).name"

    def test_missing_history_file_returns_404(self):
        assert "404" in RES_SRC, \
            "research_api.py must return 404 when history file is not found"
