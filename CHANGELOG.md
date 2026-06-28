# STRUCT.ai Backtester — Changelog

All bug fixes and improvements to the repo5 backtester, in order of release.

---

## v18.0 — UI/UX & Workflow Audit Release (June 27 2026)

17-item UI/UX audit applied across `chart.html`, `index.html`, `app.py`,
`research_api.py`, and `run_research.py`.  No existing v17 bug-fix regressions
were altered.  55 new regression tests in `tests/test_v18_ui_audit.py`.

### Audit changes applied

| # | Item | File(s) |
|---|------|---------|
| 1 | **Favicon** — `<link rel="icon">` added to both `chart.html` and `index.html` | `chart.html`, `index.html` |
| 2 | **Pair-aware decimals** — `fmtPair()` / `pairDecimals()` helper; JPY 3dp, crypto 2dp, default 5dp | `chart.html` |
| 3 | **Crosshair pair-aware formatting** — crosshair price label uses `pairDecimals()` | `chart.html` |
| 4 | **SL/TP label decimals** — SL/TP text labels use `fmtPair()` | `chart.html` |
| 5 | **Auto-reload on pair/TF select** — pair and TF `<select>` elements trigger `location.reload()` / `location.href` via `onchange` | `chart.html` |
| 6 | **Input validation in `runBacktest()`** — guards for zero strategies selected, lot 0.01–1.0, wfSplit 50–90%, mcIter 100–5000; user-facing `alert()` on any violation | `index.html` |
| 7 | **Research history versioning** — `run_research.py` saves `research_history/research_output_YYYYMMDD_HHMMSS.json` after every run; prunes to 100 most recent; `/api/research/history` lists files; `/api/research/data?history_file=<name>` loads any historical file; 🕐 History panel in UI | `run_research.py`, `app.py`, `research_api.py`, `index.html` |
| 8 | **CUSTOM1 [Dev] label** — CUSTOM1 unchecked by default, dashed border, muted opacity, `[Dev]` badge, tooltip explaining it is a developer template | `index.html` |
| 9 | **CSV export** — ⬇ CSV button in Research header calls `/api/export/trades_csv`; respects active filters; sets `Content-Type: text/csv` + `Content-Disposition: attachment` | `app.py`, `index.html` |
| 10 | **Strategy comparison tab** — ⚖️ Compare tab in nav; comparison table (trades, wins, losses, win rate, profit factor, expectancy, P&L) plus win-rate bar chart per strategy | `index.html` |
| 11 | **WF split annotation** — `wfSplitPlugin` Chart.js inline plugin draws a dashed vertical "IS │ OOS" line when OOS segment data arrives; resets on `clearChart()` | `index.html` |
| 12 | **Viewport-only rendering** — `_inViewport()` / `_visibleTimeRange()` helpers; `MAX_BOS_DRAW`, `MAX_CHOCH_DRAW`, `MAX_ZIGZAG_DRAW`, `MAX_STRUCT_DRAW` density caps | `chart.html` |
| 13 | **Improved empty state** — no-data overlay shows pair + timeframe and a helpful message instead of a blank canvas | `chart.html` |
| 14 | History button in research header (🕐 History) | `index.html` |
| 15 | Research history panel HTML (`#researchHistoryPanel`) | `index.html` |
| 16 | Compare panel meta element (`#compareMeta`) | `index.html` |
| 17 | Compare panel Refresh button calling `loadCompareData()` | `index.html` |

### New files
- `tests/test_v18_ui_audit.py` — 55 regression tests (source-level + functional)
- `research_history/` directory (created on first research run)

---

## v17.0 — Browser / UI Bug Fix Release (June 27 2026)

Five confirmed browser-side bugs from the v17 audit document, all root-caused,
fixed, and regression-tested. 41 new tests in `tests/test_v17_browser_ui_fixes.py`.
Five audit candidates confirmed as false positives (documented in the
`TestFalsePositiveConfirmations` class).

---

### Confirmed bugs fixed

#### B-SSE-NEVER-CLOSES — SSE stream left browser `isRunning = true` forever on generator exception

| Field      | Value |
|------------|-------|
| File       | `dashboard/app.py` — `api_stream()` → `generate()` |
| Severity   | 🔴 High — any unhandled exception inside the generator (e.g. JSON encoding failure, unexpected queue error) caused the SSE stream to die without emitting a `finished` event. The browser's `isRunning` flag stayed `true` forever, locking the Run button permanently until page reload. |
| Root cause | The `generate()` inner function had no top-level try/except. If `json.dumps()`, `q.get()`, or any other call raised an exception, Python terminated the generator silently and the HTTP response body was truncated. `EventSource.onerror` fired on the browser, but `isRunning` was only cleared by the `"finished"` SSE event — which was never sent. |
| Effect     | User was forced to reload the page to regain control of the Run button after any server-side stream error. |
| Fix        | Wrapped the generator's while loop in `try/except Exception`. The except block emits an `{"type": "error"}` event with the exception message followed by a `{"type": "finished", "error": true}` event, so the browser always receives clean teardown signals regardless of how the generator exits. |
| Regression | 8 tests in `TestBSseNeverCloses` — covers normal eof, simulated generator exception, error event content, finished.error=true flag, ping non-termination, multi-line-before-eof, and two source-level checks. |

---

#### B-CHART-EQUITY-LABELS — Peak and Max Drawdown stats cross-contaminated across FULL/IS/OOS segments

| Field      | Value |
|------------|-------|
| File       | `dashboard/templates/index.html` — `addChartPoint()`, `clearChart()` |
| Severity   | 🟡 Medium — misleading metric display on Walk-Forward runs; no crash |
| Root cause | `_chartRunPeak` and `_chartMaxDD` were module-level scalars shared across all segments. On a Walk-Forward run emitting both IS and OOS chart points, the global peak could be set by an IS data point and then used to compute OOS drawdown (and vice versa), producing Max Drawdown values that were meaningless for any individual segment. |
| Effect     | The Max Drawdown stat box showed a number that was neither the IS drawdown nor the OOS drawdown — it blended whichever segment happened to have the highest peak seen so far. |
| Fix        | Replaced `_chartRunPeak`/`_chartMaxDD` with a per-segment `_segState` object (`{ FULL: { peak, maxDD, lastPnl, lastTrades }, IS: {…}, OOS: {…} }`). Each call to `addChartPoint` reads and updates only the state for its own segment. `clearChart()` wipes `_segState` via `Object.keys(_segState).forEach(k => delete _segState[k])`. |
| Regression | 10 tests in `TestBChartEquityLabels` — covers FULL/IS/OOS isolation, WF simulation, clear reset, single-point, monotone-up, multi-dip worst-case, and two source-level checks. |

---

#### B-REPLAY-SPEED-INIT — Replay speed buttons showed no selection on page load

| Field      | Value |
|------------|-------|
| File       | `dashboard/templates/chart.html` — `DOMContentLoaded` handler |
| Severity   | 🟢 Low — visual inconsistency only; replay functioned correctly at 1× |
| Root cause | `replaySpeed` was initialised to `1` in JS state, but `setReplaySpeed(1)` was never called on page load. The function that applies the `on` CSS class to the active button (`setReplaySpeed`) was only invoked on user click. On first load all three speed buttons appeared unselected even though 1× was already active. |
| Effect     | Users saw three un-highlighted speed buttons and could not tell what the current replay speed was without clicking one. |
| Fix        | Added `setReplaySpeed(1)` as the last call in the `DOMContentLoaded` handler, after `initChart()` and `loadAll()`. This highlights the 1× button immediately on page load without changing any runtime behaviour. |
| Regression | 7 tests in `TestBReplaySpeedInit` — covers DOMContentLoaded call presence, initChart-before-speed ordering, loadAll-before-speed ordering, default speed value, button existence, CSS class update, and fix sufficiency. |

---

#### B-CLEARCHART-PROGRESSPCT — `progressPct` showed stale percentage from previous run at start of new run

| Field      | Value |
|------------|-------|
| File       | `dashboard/templates/index.html` — `runBacktest()` |
| Severity   | 🟢 Low — cosmetic; stale number disappeared on first progress event |
| Root cause | `runBacktest()` reset `progressFill.style.width` to `"0%"` and `progressLabel.textContent` to `"Starting…"`, but did not reset `progressPct.textContent`. After a run that reached e.g. 87.3%, starting a second run displayed "87.3%" in the progress percentage element until the first `[FULL/IS/OOS] X%` line arrived over SSE. |
| Effect     | Progress percentage appeared frozen at the old value for the first few seconds of every subsequent run. |
| Fix        | Added `document.getElementById("progressPct").textContent = "0%"` to `runBacktest()` immediately after the existing `progressLabel` reset, before `activateProgressTab()` is called. |
| Regression | 5 tests in `TestBClearChartProgressPct` — covers progressPct reset presence, progressFill regression guard, progressLabel regression guard, reset-before-subscribe ordering, and updateProgress function check. |

---

#### B-DATASET-INDEX — `addChartPoint` used hardcoded dataset indices that would silently break on reorder

| Field      | Value |
|------------|-------|
| File       | `dashboard/templates/index.html` — `addChartPoint()` |
| Severity   | 🟡 Medium — not currently broken but fragile; any dataset reorder would silently plot data in the wrong series |
| Root cause | `const dsIndex = d.segment === "FULL" ? 0 : d.segment === "IS" ? 1 : 2` assumed a fixed order of datasets in the Chart.js `datasets` array. If a developer ever reordered the dataset definitions (e.g. to change legend display order), all segment data would silently land in the wrong series with no error or warning. |
| Effect     | Latent correctness bug — currently safe only because dataset order matches the mapping, but brittle to future refactoring. |
| Fix        | Replaced the hardcoded ternary with a `SEG_LABEL_MAP` dictionary and a label-based `Array.find()` lookup: `const ds = equityChart.data.datasets.find(s => s.label === targetLabel)`. An unknown segment returns `undefined` and the guard `if (!ds) return` prevents any crash. |
| Regression | 5 tests in `TestBDatasetIndex` — covers no-hardcoded-index source check, find-by-label source check, label-map content, Python replica of label lookup (including reordered datasets), and graceful unknown-segment handling. |

---

### False positives (not bugs)

| Audit ID                   | Verdict          | Reason |
|----------------------------|------------------|--------|
| B-REPLAY-RACE              | ✅ False positive | `_pauseReplayTimer()` nulls `replayTimer`; `toggleReplayPlay()` checks it — no duplicate interval possible in single-threaded JS. |
| B-ENTRY-TS-NULL            | ✅ False positive | Every access point in chart.html guards with `!t.entry_ts` or optional chaining; `findCandleIdx(ts)` also guards. |
| B-SSE-CHART-STALE          | ✅ False positive | `runBacktest()` calls `clearChart()` before `subscribeJob()` — new SSE data always lands on a clean chart. |
| B-TRADE-SORT-LOST          | ✅ False positive | No sortable trade table exists in index.html; chart.html trade list has no sort state. |
| B-PARAM-SWEEP-OVERFLOW     | ✅ False positive | No parameter sweep UI or table exists in v16/v17. |

---

## v16.0 — Dashboard & Research Bug Fix Release (June 27 2026)

Four confirmed bugs in the dashboard and research API, all root-caused, fixed,
and regression-tested. 44 new tests in `tests/test_v16_bug_fixes.py`.
**Linux CI: 1815 passed — zero failures. Windows dev env: 1930 (v15 baseline) + 44 new = 1974 expected.**
*(Note: ~159 tests in the suite require MetaTrader5 or other Windows-only packages and are not runnable on Linux.
All test files are present and byte-for-byte identical to v15 for every pre-existing file.)*

---

### Confirmed bugs fixed

#### B-RESEARCH-TRADES-PNL-NONE — HTTP 500 on `/api/research/trades` when any trade has `pnl=null`

| Field      | Value |
|------------|-------|
| File       | `dashboard/research_api.py` — `research_trades()` |
| Severity   | 🔴 High — crashes the Research tab entirely whenever at least one trade has a null PnL |
| Root cause | The safe-trade dict was built with `t.get("pnl", 0.0)`. Python's `dict.get(key, default)` only uses the default when the **key is absent**. When the key is present but its value is `None` (an explicit JSON `null`), it returns `None`. `round(None, 3)` then raises `TypeError` → unhandled exception → HTTP 500. |
| Effect     | Any research output that contains even a single trade with `"pnl": null` (e.g. a trade created before the PnL calculation was available, or a manually-closed trade with no realised P&L) crashes `/api/research/trades`. |
| Fix        | Changed `t.get("pnl", 0.0)` → `t.get("pnl") or 0.0`. The `or 0.0` pattern treats both a missing key and an explicit `None` value as zero — identical to the guard already used in `_compute_overview()` and `_compute_strategy_rankings()`. |
| Regression | 13 tests in `TestBResearchTradesPnlNone` — covers None, 0.0, mixed, OPEN_AT_END, pagination, rounding, and the original crash path. |

---

#### B-CHART-TROUGH-INIT — Live equity chart showed phantom Max Drawdown when equity only went up

| Field      | Value |
|------------|-------|
| File       | `dashboard/templates/index.html` — `addChartPoint()` |
| Severity   | 🟡 Medium — misleading metric; no crash |
| Root cause | `_chartTrough` was initialised to `0`. When equity only went up (e.g. a pure-winning run peaking at $142), `_chartTrough` was never updated below zero. The formula `maxDD = Math.min(0, _chartTrough − _chartPeak)` then computed `Math.min(0, 0 − 142) = −142` — a phantom $142 drawdown that never actually occurred. The same initialisation bug applied to the module-level declarations and the `clearChart()` reset. |
| Effect     | Max Drawdown always displayed the negative of the equity peak on runs with no losing trades, making the metric useless and alarming. |
| Fix        | Replaced the `_chartPeak` / `_chartTrough` pair with a running-peak drawdown tracker: `_chartRunPeak` (highest PnL seen so far) and `_chartMaxDD` (worst dip from any prior peak). Per-point: `_chartRunPeak = max(_chartRunPeak, d.pnl); currentDD = d.pnl − _chartRunPeak; _chartMaxDD = min(_chartMaxDD, currentDD)`. Both variables are initialised to `−Infinity` / `0` respectively and reset the same way in `clearChart()`. |
| Regression | 12 tests in `TestBChartTroughInit` — proves the old algorithm via Python replica, proves the new algorithm on monotone-up, single-dip, multi-cycle, flat, and step-down equity curves. |

---

#### B-RESEARCH-DATA-LIST-INPUT — HTTP 500 on `/api/research/data` when `research_output.json` is a JSON array

| Field      | Value |
|------------|-------|
| File       | `dashboard/research_api.py` — `research_data()` |
| Severity   | 🟡 Medium — crashes the Research tab; only triggered by a malformed or legacy-format research file |
| Root cause | `_load_research()` returns `json.load(fh)` verbatim, which is a Python list when the file contains a JSON array. `research_data()` had a `None`-check but no type check, so it proceeded to call `data.get("run_timestamp")` on the list — `AttributeError: 'list' object has no attribute 'get'` → HTTP 500. |
| Effect     | Any `research_output.json` that is a list (e.g. an older format, a truncated write that left partial JSON, or a file mistakenly replaced with an array) hard-crashes the `/api/research/data` endpoint. |
| Fix        | Added `isinstance(data, dict)` guard immediately after the `None` check. If `data` is not a dict, returns HTTP 404 with a descriptive error message guiding the user to re-run `run_research.py`. |
| Regression | 11 tests in `TestBResearchDataListInput` — covers empty list, list of dicts, scalars (int, str), `null`, valid dict (must still return 200), and error message content. |

---

#### B-RESEARCH-BREAKDOWNMETA-COUNT — "N closed trades" caption included OPEN_AT_END trades in N

| Field      | Value |
|------------|-------|
| File       | `dashboard/templates/index.html` — `loadResearch()` render block |
| Severity   | 🟢 Low — incorrect display only; no crash |
| Root cause | The caption `"${d.meta.after_filter} closed trades"` used `d.meta.after_filter`, which is the total count of all trades after filters including `OPEN_AT_END`. The breakdown table below is built from `_compute_overview()` / `_build_matrix()` which both exclude `OPEN_AT_END` — so the caption number and the table row sums disagreed whenever open trades existed. |
| Effect     | A run that ended with 2 open trades and 10 closed trades would show "12 closed trades" while the table summed to 10 rows — creating an unexplained 2-trade discrepancy. |
| Fix        | Changed the caption source from `d.meta.after_filter` to `d.overview.total_closed` (both active-filter and no-filter branches). `overview.total_closed` is computed by `_compute_overview()` using the same OPEN_AT_END exclusion as the breakdown tables, so caption and table always agree. |
| Regression | 8 tests in `TestBResearchBreakdownMetaCount` — verifies `total_closed` vs `after_filter` discrepancy, session/phase breakdown sums equal `total_closed`, all-OPEN_AT_END edge case, and zero-trade case. |

---

### New file: `tests/test_v16_bug_fixes.py` (44 tests)

| Class | Tests | Focus |
|-------|-------|-------|
| `TestBResearchTradesPnlNone`      | 13 | pnl=None HTTP 500; all None-pnl variants; pagination; rounding; crash path doc |
| `TestBResearchDataListInput`      | 11 | List/scalar/null JSON → 404; valid dict → 200; error message; isinstance unit |
| `TestBResearchBreakdownMetaCount` |  8 | total_closed vs after_filter; breakdown sums; all-OAE edge case |
| `TestBChartTroughInit`            | 12 | Python replica of old/new JS algorithms; phantom DD proof; multi-cycle; edge cases |

---

## v15.0 — Deep Execution-Loop Audit Round 2 (June 27 2026)

Full reassembly audit: `BacktestEngine.run()` treated as one production machine.
136 new tests in `tests/test_v15_execution_audit.py` across all 19 audit classes.
One new confirmed engine bug found, root-caused, fixed, and regression-tested.
**Total test suite: 1930 passed, 1 skipped — zero failures.**

---

### Confirmed bug fixed

#### B-OAE-DRAWDOWN — `max_drawdown` understated when OPEN_AT_END trades lose

| Field          | Value |
|----------------|-------|
| File           | `backtest_engine.py` — `_replay_bars()` |
| Severity       | Medium — drawdown metric incorrect when replay ends with open losing trades |
| Root cause     | `equity_curve` was never updated after the OPEN_AT_END closing loop. `cum_pnl` was increased/decreased by the OPEN_AT_END PnL but `equity_curve` was not appended with the new value. `_compute_stats()` derives `max_drawdown` exclusively from `equity_curve`, so any terminal loss from an OPEN_AT_END trade was invisible to the drawdown calculation. |
| Effect         | `total_pnl` (which includes OPEN_AT_END PnL) and `equity_curve[-1][1]` (which did not) were different values. If OPEN_AT_END trades closed at a loss, the final dip never appeared in the equity curve — `max_drawdown` was understated. |
| Fix            | After the OPEN_AT_END for-loop, if any trades were closed OAE, append one final `equity_curve` point `(last_ts, round(cum_pnl, 4))`. The extra point carries the same timestamp as the last bar but reflects the fully settled P&L. |
| Regression     | `test_b_oae_drawdown_equity_curve_updated` — verifies `equity_curve[-1][1] == total_pnl` |
|                | `test_b_oae_drawdown_max_drawdown_includes_oae_loss` — verifies `max_drawdown > 0` when OPEN_AT_END loss exists |

---

### New file: `tests/test_v15_execution_audit.py` (136 tests)

Round 2 deep execution-loop audit. Tests the full pipeline as an assembled
machine. Goes significantly deeper than the v14 audit on interaction effects —
state propagation between bars, strategy coordination, multi-segment walk-forward,
tag immutability across the full trade lifecycle, and research mode consistency.

| # | Class | Tests | Focus |
|---|-------|-------|-------|
|  1 | TestAudit1_CompleteEngineReplay     |  5 | All result keys, equity curve bounds, pipeline stages |
|  2 | TestAudit2_StatePropagation         |  8 | State correctness, symbol, reference_ts, bias, session, no cache leak |
|  3 | TestAudit3_StrategyExecution        | 37 | All 10 strategies load; check() returns None/dict; empty/None-price state |
|  4 | TestAudit4_TradeLifecycle           |  6 | BUY/SELL TP/SL; F7 same-bar TP priority; OPEN_AT_END; entry≤exit |
|  5 | TestAudit5_TradeCollision           |  4 | Simultaneous SC1+SC2; dedup; opposite signals; no overlap |
|  6 | TestAudit6_CandleConsistency        |  3 | PnL sum reconciliation; cumulative consistency; wins+losses bound |
|  7 | TestAudit7_ExecutionTrace           |  3 | (strategy,entry_ts) unique key; entry roundtrip; lot preserved |
|  8 | TestAudit8_StatsReconciliation      |  7 | win_rate, expectancy, profit_factor, avg_rr, total_pnl, by_strategy |
|  9 | TestAudit9_TradeInvariants          |  6 | BUY/SELL geometry; invalid SL rejected; RR≥0; lot>0; result tags |
| 10 | TestAudit10_TagIntegrity            |  5 | strategy/symbol/confidence/reason/deep-copy immutability |
| 11 | TestAudit11_ResearchConsistency     |  3 | research_mode=True adds moment; False doesn't; moment is dict |
| 12 | TestAudit12_Determinism             |  4 | 10 runs × trade count/PnL/WR; seeded Monte Carlo |
| 13 | TestAudit13_EngineReset             |  4 | 2 runs identical; SC6 _fired_today cleared; SW1-4 _fired_swings cleared |
| 14 | TestAudit14_EdgeCases               |  7 | Warmup=total; flat market; NaN bar; inf bar; tiny/huge prices; None strategy |
| 15 | TestAudit15_FaultInjection          |  6 | None entry fallback; None SL/TP rejected; calc_pnl(0); zone None; all-NaN TF |
| 16 | TestAudit16_LongReplay              |  2 | 600-bar replay bounded; 10-strategy simultaneous run |
| 17 | TestAudit17_OutputVerification      |  6 | JSON; equity curve format; by_strategy keys; MC struct; walk-forward struct |
| 18 | TestAudit18_ProductionSimulation    |  2 | Full WF+MC workflow; health_check integration |
| 19 | TestAudit19_RegressionVerification  | 13 | Every v14 bug + new B-OAE-DRAWDOWN (2 tests) regressed |

---

### Issues classified (no code change required)

| Classification | Issue | Justification |
|----------------|-------|---------------|
| Intentional Design | `session`, `volatility`, `market_phase` not stored on trade dict in production mode | These tags are only added by `research_mode=True` via the `moment` key. Production trades are lean by design; research module handles rich labelling. |
| Undocumented Behaviour | No explicit `trade_id` field on trade dict | `(strategy, entry_ts)` is a natural unique key: a strategy can only hold one open trade at a time, and `entry_ts` is unique per bar. Documented in Audit 7. |
| False Positive | `equity_curve` length may be `n_bars - warmup + 1` (not exactly `n_bars - warmup`) | The extra point from the B-OAE-DRAWDOWN fix is intentional and correct. |

---

## v14.1 — 19-Audit End-to-End Execution Audit (June 26 2026)

Full bar-by-bar replay audit of the backtest engine. 159 new tests across 19
audit classes in `tests/test_v14_e2e_audit.py`. 11 confirmed engine bugs
regressed. Also ships the missing `scripts/` package and `conftest.py`.
**Total test suite after this release: 1794 passed, 1 skipped — zero failures.**

---

### New files

| File | Purpose |
|------|---------|
| `scripts/__init__.py` | Makes `scripts` a proper Python package (was missing — caused `ModuleNotFoundError` on all health-check imports) |
| `scripts/health_check.py` | HC-01 … HC-11 system health monitor — `run_all()` API + `python -m scripts.health_check` CLI |
| `conftest.py` | Root pytest path fixture — adds project root and `engines/` dir to `sys.path` so every test file imports cleanly without per-file path hacks |
| `tests/test_v14_e2e_audit.py` | 19-audit end-to-end execution suite (159 tests) |

---

### New: `tests/test_v14_e2e_audit.py` (159 tests)

Bar-by-bar replay audit. Each audit proves one invariant of the execution loop.

| # | Class | Tests | Focus |
|---|-------|-------|-------|
|  1 | TestCompleteEngineReplay      | 13 | All result keys, types, and sanity bounds |
|  2 | TestStatePropagation          | 12 | Every state field correct, no lookahead, no stale leakage |
|  3 | TestStrategyExecution         |  7 | All 10 strategies load; check() never crashes |
|  4 | TestTradeLifecycle            | 13 | TP/SL/OPEN_AT_END transitions; impossible ones blocked |
|  5 | TestTradeCollision            |  6 | Multi-strategy firing; dedup; no double-count |
|  6 | TestCandleByCandle            |  5 | Equity curve length, ordering, final PnL consistency |
|  7 | TestExecutionTrace            |  4 | by_strategy sums reconcile with total |
|  8 | TestStatisticsReconciliation  |  9 | Independently recomputed stats match engine exactly |
|  9 | TestTradeInvariants           | 11 | SL/TP geometry, spread deduction, no mutation |
| 10 | TestTagIntegrity              | 10 | Session boundaries, symbol/strategy tag immutability |
| 11 | TestResearchConsistency       |  5 | Aggregates reconcile with raw trade list |
| 12 | TestReplayDeterminism         |  5 | 3 identical runs produce identical equity curves |
| 13 | TestEngineReset               |  3 | Fresh vs reused engine — identical output |
| 14 | TestEdgeCases                 | 13 | Empty DB, flat market, NaN/inf bars, gap data, zone edge cases |
| 15 | TestFaultInjection            | 10 | None/NaN/inf/corrupted inputs never crash |
| 16 | TestLongHistoricalReplay      |  3 | 500-bar replay; finite PnL at every bar |
| 17 | TestOutputVerification        |  8 | JSON round-trip; WF/MC result key completeness |
| 18 | TestProductionSimulation      |  5 | Full workflow with WF+MC; all numeric fields finite |
| 19 | TestRegressionVerification    | 17 | One regression test per confirmed engine bug |

---

### Bug fixes regressed (Audit 19 — 11 confirmed bugs)

Each bug below has a dedicated regression test in `TestRegressionVerification`.
All were already fixed in `backtest_engine.py` before this audit; the tests
confirm the fix is present and correct.

| ID | Name | Symptom | Fix |
|----|------|---------|-----|
| A2 | **B-EXPECTANCY** | `expectancy` key missing from `_compute_stats` output | Computed and added to every stats dict |
| A3 | **B-WIN-RATE-DENOM** | Win rate used `n_closed` as denominator, silently diluting rate when non-TP/SL result tags exist | Changed to `wins + losses` only |
| A6 | **B-MC-OPEN-AT-END** | `OPEN_AT_END` trades (with theoretical RR as PnL) entered Monte Carlo shuffles, inflating all percentiles | Filter to `closed` before MC |
| A7 | **B-BY-STRATEGY-WIN-RATE-DENOM** | Per-strategy `win_rate` used `n_closed_strat` as denominator — same dilution bug as A3 | Same `wins + losses` fix applied per strategy |
| IF-10 | **B-STRATEGY-DEDUP** | Passing `["SC1","SC1","SC2"]` stored two SC1 entries; `by_strategy` showed duplicate key; `_reset_strategy_state` iterated SC1 twice | `dict.fromkeys()` dedup in `BacktestEngine.__init__` |
| — | **B-AVG-RR** | `avg_rr` included `OPEN_AT_END` trades whose `rr` field holds the signal's theoretical R:R (could be 5R+), inflating the average | Use closed trades only |
| — | **B-CALC-PNL-ZERO-EXIT** | `calc_pnl` divided by `exit_price` for JPY pairs; `exit_price=0.0` raised `ZeroDivisionError` | Guard: return `0.0` when `exit_price == 0.0` |
| — | **B-ZONE-VISITED-TRUTHINESS** | `_is_zone_visited` used `not swing_hi` truthiness — would treat a valid price of `0.0` as "not found" | Changed to explicit `is None` checks |
| — | **B-WF-MISSING-STATS** | Walk-forward IS/OOS result dicts omitted `expectancy`, `avg_rr`, and `by_strategy` — callers could not compare per-segment edge | All three fields now included |
| — | **B-MC-KEY** | `results["monte_carlo"]` key absent when fewer than 5 closed trades — viewer JS got `KeyError` | Always set the key; use `None` when skipped |
| — | **B-SESSION-ASIAN-HOUR23** | `_classify_session` started Asian session at 00:00 UTC, missing all 23:xx bars | Changed condition to `mins >= 23*60 or mins < 9*60` |

---

## v14 — Master Integration & End-to-End Verification Audit (June 26 2026)

16-audit integration pass plus the new `scripts/health_check.py` system health
monitor (HC-01 … HC-11).
**Total test suite after this release: 1647 passed, 1 skipped — zero failures.**

---

### New: `scripts/health_check.py` (HC-01 … HC-11)

System health monitor that runs 11 checks before any backtest or research run.
Exposed via `run_all()` API and `python -m scripts.health_check [--db PATH] [--quiet]` CLI.

| ID    | Check                  | What it verifies |
|-------|------------------------|-----------------|
| HC-01 | Filesystem             | All required dirs and files present |
| HC-02 | Config Validity        | All required config attrs present with sane values |
| HC-03 | Symbol Config          | pip_size, digits, spread_pips for every scan symbol |
| HC-04 | Strategy Loading       | All 10 strategies import and expose callable `check()` |
| HC-05 | Engine Loading         | All 6 engines import without error |
| HC-06 | DB Existence           | market_data.db exists, readable, non-empty |
| HC-07 | Database Schema        | ohlcv table present with all 8 required columns |
| HC-08 | Data Sufficiency       | Every active symbol has ≥ MIN_BARS (200) per TF slot |
| HC-09 | Data Integrity         | Sample of 500 rows passes OHLCV sanity checks |
| HC-10 | Timestamp Monotonicity | All (symbol, TF) slots have strictly increasing timestamps |
| HC-11 | Research Output        | research_output.json schema is valid if file exists |

**Test coverage:** 117 tests in `tests/test_health_check.py` (was previously
failing entirely due to missing `scripts` package — now all 117 pass).

---

### New: `tests/test_v14_master_integration.py` (172 tests)

16-audit master integration test file. Each audit treats individual modules as
correct and proves the *connections* between them are correct.

| Audit | Class                        | Tests | Focus |
|-------|------------------------------|-------|-------|
| E2E   | TestE2ECompletePipeline      |  8    | Raw df → research tag, determinism |
| IFC   | TestInterfaceContracts       | 16    | Empty/malformed inputs, output key presence |
| SRI   | TestStructureResearchInteg.  | 10    | classify_structure → detect_market_phase chain |
| SES   | TestSessionIntegration       | 10    | All 24 UTC hours vs expected session |
| TRD   | TestTrendPipeline            |  8    | detect_trend → BOS/CHoCH filter propagation |
| BCP   | TestBOSCHoCHPropagation      | 10    | Monotonic timestamps, direction filter |
| ZPL   | TestZonePipeline             |  8    | top>bottom, strength range, sort order |
| STG   | TestStrategyIntegration      | 31    | All 10 strategies × 3 input scenarios + key check |
| RTI   | TestResearchTagIntegrity     | 10    | All 4 tag dimensions, bars_since ordering |
| RPL   | TestReplayIntegrity          |  8    | No lookahead, growing-slice monotonicity |
| DSH   | TestDashboardIntegration     | 10    | Flask routes return JSON under all inputs |
| COL   | TestCollectorIntegration     |  8    | SQLite schema, PK constraints, df→zigzag |
| FHR   | TestFullHistoricalReplay     |  6    | 200–1000 bar runs, repeated call identity |
| PRD   | TestProductionSimulation     |  6    | health_check on real project, full pipeline |
| ABU   | TestInterfaceAbuse           | 17    | Garbage/None/negative inputs must not crash |
| LRI   | TestLongRunningIntegration   |  6    | 10–50 repeated calls, no state leakage |

---

### Bug fixes: none (all 5 previously-failing tests were import errors)

The 5 `TestProductionSimulation` tests in `test_integration_audit.py` that
previously failed with `ModuleNotFoundError: No module named 'scripts'` now
pass because `scripts/__init__.py` and `scripts/health_check.py` exist.

---

## v13 — Bug Investigation IF-08/IF-09/IF-10 & Comprehensive Integration Audit (June 26 2026)

Full investigation of three reported potential bugs (IF-08, IF-09, IF-10) plus
a new 211-test integration suite (`tests/test_v13_integration.py`) covering all
16 audit categories.
**Total test suite after this release: 1686 passed, 1 skipped — zero failures.**

---

### Bug Verdicts

#### IF-08 — Session Interface Mismatch (`_classify_session` vs `detect_session`)

**Verdict: Design inconsistency — NOT a runtime bug. No fix required.**

`backtest_engine._classify_session(ts)` returns a list of lowercase session
strings (e.g. `["london","ny"]`) used to populate `state["sessions"]` for
strategy consumption.  `research.moment_detector.detect_session(ts)` returns a
single uppercase string (e.g. `"OVERLAP"`) used to tag research moments.

Both functions are independently called; no code path passes the output of one
into the other.  Semantic consistency was verified at all 24 hour boundaries:
the two functions always agree on which session is active.  `tag_moment()` calls
`detect_session()` directly — it does not read `state["sessions"]` — so
corrupting `state["sessions"]` has no effect on research tags.

Tests added: 43 regression tests in `TestIF08SessionInterfaceMismatch`.

---

#### IF-09 — Research Output Schema (`result["symbols"]["USD/JPY"]`)

**Verdict: NOT a bug. Schema is correct and consistently consumed. No fix required.**

`run_research()` stores per-symbol data under `result["symbols"][sym]`, not at
`result[sym]` directly.  All downstream consumers (`research_api._load_data`,
`research_api._extract_all_trades`, `research_api._compute_overview`) read from
`result["symbols"]`.  The schema is stable: required top-level keys are
`run_timestamp`, `strategies`, and `symbols` (dict keyed by symbol string).

Tests added: 9 regression tests in `TestIF09ResearchOutputSchema`.

---

#### IF-10 — Strategy Deduplication in `BacktestEngine.__init__`

**Verdict: CONFIRMED BUG. Fixed.**

**Root cause:** `self.strategies = strategies or list(STRATEGY_MAP.keys())`
stored the raw input list without deduplication.  Passing
`["SC1","SC1","SC2"]` produced `self.strategies == ["SC1","SC1","SC2"]`, causing:

- `"strategies"` field in result JSON showing duplicate codes
- `_reset_strategy_state` iterating SC1 twice per reset (harmless but wasteful)
- Strategy-level `by_strategy` breakdown double-counting SC1 trades

**Fix applied in `backtest_engine.py` line ~833:**

```python
# Before
self.strategies = strategies or list(STRATEGY_MAP.keys())

# After (FIX B-STRATEGY-DEDUP / IF-10)
_raw = strategies or list(STRATEGY_MAP.keys())
self.strategies = list(dict.fromkeys(_raw))   # dedup, preserve order
```

`dict.fromkeys()` is the canonical Python idiom for order-preserving
deduplication.  Empty-list input still falls back to the full default strategy
list (which itself is deduplicated by this same path).

Tests added: 9 regression tests in `TestIF10StrategyDeduplication`.

---

### New file: `tests/test_v13_integration.py`

211 integration tests across all 16 audit categories — zero mocks for core
engine logic; all tests run against real module code with synthetic OHLCV data:

| ID  | Audit Category                    | Tests | Key Assertions |
|-----|-----------------------------------|-------|----------------|
| IF-08 | Session Interface Mismatch      | 43    | All 24-hour boundaries; no cross-contamination |
| IF-09 | Research Output Schema          | 9     | Schema stability; KeyError on direct access |
| IF-10 | Strategy Deduplication          | 9     | Order preserved; all duplicate patterns |
| E2E | Complete End-to-End Pipeline      | 8     | Full zigzag→struct→BOS→stats chain |
| IFC | Interface Contract Verification   | 16    | Return types; required keys; calc_pnl |
| SRI | Structure → Research Integration  | 10    | Phase detection; lookback window; labels |
| SES | Session Integration               | 10    | Session boundaries; tag_moment consistency |
| TRD | Trend Pipeline                    | 8     | detect_trend determinism; key consistency |
| BCP | BOS / CHoCH Propagation           | 10    | Monotonic timestamps; required keys; direction |
| ZPL | Zone Pipeline                     | 8     | top≥bottom; NaN-free; golden-zone test |
| STG | Strategy Integration              | 10    | All 10 strategies; entry_tf; is_swing_run |
| RTI | Research Tag Integrity            | 10    | win_rate denominator; OPEN_AT_END exclusion |
| RPL | Replay Integrity                  | 8     | No future-data; non-decreasing BOS count |
| DSH | Dashboard Integration             | 10    | Flask routes; graceful error handling |
| COL | Collector Integration             | 8     | SQLite schema; OHLCV invariants; PK constraint |
| FHR | Full Historical Replay            | 6     | 200-bar consistency; 500-bar zones; 500 MC iters |
| PRD | Production Simulation             | 6     | JSON serialisability; by_strategy key contract |
| ABU | Interface Abuse Testing           | 17    | Zero/negative ts; None args; unknown symbol |
| LRI | Long-Running Integration          | 6     | 10–50 repeated calls; identical output |

**Total new tests: 211 (all passing)**

### Engine interface facts confirmed during test authoring

These describe the real module APIs as found in source — recorded here so future
contributors do not need to re-discover them:

**IF-08-API — `detect_swings(df, fractal_n=5)`**
Takes a full OHLCV `pd.DataFrame` with a `ts_unix` column (not separate arrays).
Returns `list[dict]` of swing-point objects.

**IF-09-API — `detect_zones(swings, timeframe="1h", current_price=None)`**
Takes a swing list and timeframe string.  No `label` keyword argument.
Returns `list[dict]` of zone objects with `"top"` and `"bottom"` keys.

**IF-10-API — `detect_trend(structure_labels)`**
Takes only the classified structure label list.  Returns a dict with at minimum
a `"trend"` key.  Does NOT take `(df, swings, struct, label)`.

**IF-11-API — `detect_bos / detect_choch` signature**
```
detect_bos(df, swings, structure_labels, trend, lookback_hours, fractal_n)
```
The third argument is `structure_labels` (not a label string). Requires
`df["ts_unix"]` column (integer Unix seconds).

**IF-12-API — `calc_pnl(trade, exit_price, symbol, lot_size)`**
`trade` is a dict with `"type"` (`"BUY"`/`"SELL"`) and `"entry"` keys.
Returns `0.0` when `exit_price == 0.0` (zero-exit guard B-CALC-PNL-ZERO-EXIT).

**IF-13-API — `_compute_stats(strategies, symbol, trades, equity_curve, total_pnl)`**
Fifth argument is `total_pnl: float` (not a list).  `by_strategy[code]` uses
key `"trades"` (not `"total_trades"`) for the per-strategy trade count.

---

## v12.1 — Master Integration & End-to-End Verification Audit (June 26 2026)

16-audit Master Integration pass. New `scripts/health_check.py` module created
(HC-01 … HC-11). 143 new integration tests added in `tests/test_integration_audit.py`.
**Total test suite: 1,475 passed, 1 skipped — zero failures.**

### New file: `scripts/health_check.py`

Full 11-check system health monitor covering filesystem, config validity, symbol
config, strategy loading, engine loading, database existence, DB schema, data
sufficiency, data integrity, timestamp monotonicity, and research output.
Provides `run_all()` API and `--db` / `--quiet` CLI flags.
`scripts/__init__.py` stub added to make the package importable.

### New file: `tests/test_integration_audit.py`

143 integration tests (1 skipped) across all 16 audit categories:

| ID  | Audit                             | Tests |
|-----|-----------------------------------|-------|
| E2E | Complete End-to-End Pipeline      | 8     |
| IFC | Interface Contract Verification   | 16    |
| SRI | Structure → Research Integration  | 10    |
| SES | Session Integration               | 10    |
| TRD | Trend Pipeline                    | 8     |
| BCP | BOS / CHoCH Propagation           | 10    |
| ZPL | Zone Pipeline                     | 8     |
| STG | Strategy Integration              | 10    |
| RTI | Research Tag Integrity            | 10    |
| RPL | Replay Integrity                  | 8     |
| DSH | Dashboard Integration             | 10    |
| COL | Collector Integration             | 8     |
| FHR | Full Historical Replay            | 6     |
| PRD | Production Simulation             | 6     |
| ABU | Interface Abuse Testing           | 10    |
| LRI | Long-Running Integration          | 6     |

### Integration findings (API facts confirmed during test authoring)

These were discovered while writing the integration tests — they are accurate
descriptions of the real module interfaces, not bugs in the engine code:

**IF-01 — `tag_moment` argument order**
Signature is `tag_moment(state, df_entry=None, bar_idx=-1)`, not
`tag_moment(df, state)`. Return key is `"structure_event"` not `"struct_event"`.

**IF-02 — `detect_structure_event` function name**
The public name is `detect_structure_event`, not `detect_struct_event`.

**IF-03 — `check()` strategy signature**
All 10 strategy `check()` functions take `(state, debug=False)` — not
`(cfg, state, ts, symbol)`. The `cfg`, `ts`, and `symbol` are already
embedded in the state dict.

**IF-04 — SQLite NaN → NULL round-trip**
Python's `sqlite3` converts `float("nan")` to SQL NULL on insertion; it comes
back as `None` on retrieval. NaN detection must check for `None`, not
`math.isnan()`. Health check updated accordingly.

**IF-05 — Session OFF window boundary**
The OFF dead zone is **21:00–22:59 UTC** (hour >= 21 and hour < 23).
20:00 UTC is still inside the NY session (12:00–20:59 UTC).

**IF-06 — London/NY overlap window**
Overlap fires at **12:00–15:59 UTC** (both `in_london` and `in_ny` are True).
The boundary is 12:00, not 10:00.

**IF-07 — `validate_db` collector signature**
`collector.collect.validate_db(conn)` takes an open `sqlite3.Connection`
object, not `(symbols, timeframes, db_path)` keyword arguments.

---

## v12 — 25-Category Institutional Verification Audit Pass 5 (June 2026)

Full fifth pass over all 25 audit categories. Four new bugs confirmed and
fixed. 214 new adversarial tests added in `tests/test_v12_audit.py`
covering all 25 audit objectives with further depth beyond the v11 baseline.
Total test suite: **1215 tests, 1215 pass**.

---

### BUG B-CHART-LOOKBACK-ZERO (`dashboard/chart_api.py` · `_run_engines`)

**Severity:** HIGH
**Category:** Audit 13 (TradingView Chart), Audit 11 (Dashboard API), Audit 24 (Regression)

**What was wrong:**
`_run_engines()` passed `lookback_hours=0` to both `detect_bos()` and
`detect_choch()`. Inside those engines the filter is:

```python
cutoff    = times_arr[-1] - (lookback_hours * 3600)
bos_events = [e for e in bos_events if e["time"] >= cutoff]
```

With `lookback_hours=0`, `cutoff = times_arr[-1] - 0 = times_arr[-1]`.
Only events with `time >= last_bar_timestamp` would survive the filter.
Because `FRACTAL_GUARD` requires fractal_n confirmation bars, **no BOS or
CHoCH event can ever fire exactly at the last bar** — they are always
confirmed at `last_bar_idx - fractal_n` or earlier. The net result: every
call to `_run_engines()` returned empty `bos` and `choch` lists, making the
chart overlay completely blank for structural events regardless of how much
history was loaded.

**Fix (`dashboard/chart_api.py` · `_run_engines` — 2 lines + comment):**
```python
# BEFORE (broken — filters all events):
bos   = detect_bos(df, sw, lbl, trend="neutral", lookback_hours=0, fractal_n=fn)
choch = detect_choch(df, sw, lbl, trend="neutral", lookback_hours=0, fractal_n=fn)

# AFTER (fixed — show full loaded history):
bos   = detect_bos(df, sw, lbl, trend="neutral", lookback_hours=999999, fractal_n=fn)
choch = detect_choch(df, sw, lbl, trend="neutral", lookback_hours=999999, fractal_n=fn)
```

**New regression tests:** CHART05, CHART06, API10, REG01 (in `test_v12_audit.py`)

---

### BUG B-OVERVIEW-WIN-RATE-DENOM (`dashboard/research_api.py` · `_compute_overview`)

**Severity:** MEDIUM
**Category:** Audit 12 (Dashboard Frontend Math), Audit 15 (Research Integrity), Audit 24 (Regression)

**What was wrong:**
`_compute_overview()` calculated win rate as:

```python
win_rate = (n_wins / n_closed * 100) if n_closed else 0.0
```

Where `n_closed = len([t for t in trades if result not in ("OPEN_AT_END", None)])`.
This includes any `MANUAL_CLOSE` trades (result is neither TP nor SL) in the
denominator, silently diluting the displayed win rate. For example, with 6 TP,
4 SL, and 10 MANUAL_CLOSE trades, the real win rate is 6/(6+4)=60% but the
function reported 6/20=30%.

This was inconsistent with the A3 fix applied to `_compute_stats()` in the
backtest engine, which uses `len(wins) + len(losses)` as the denominator.

**Fix (`dashboard/research_api.py` · `_compute_overview` — 3 lines):**
```python
# BEFORE:
win_rate = (n_wins / n_closed * 100) if n_closed else 0.0

# AFTER (consistent with backtest_engine A3 fix):
_wl = n_wins + n_losses
win_rate = (n_wins / _wl * 100) if _wl else 0.0
```

**New regression tests:** REG11, SUITE06 (in `test_v12_audit.py`)

---

### BUG B-RANKINGS-WIN-RATE-DENOM (`dashboard/research_api.py` · `_compute_strategy_rankings`)

**Severity:** MEDIUM
**Category:** Audit 12 (Dashboard Frontend Math), Audit 15 (Research Integrity), Audit 24 (Regression)

**What was wrong:**
Identical denominator error as B-OVERVIEW-WIN-RATE-DENOM, but in the
per-strategy rankings function:

```python
n  = s["total"]    # all closed trades including MANUAL_CLOSE
wr = (s["wins"] / n * 100) if n else 0.0
```

Any strategy with MANUAL_CLOSE trades would show an artificially low win rate
in the Research Dashboard strategy rankings table, misranking strategies.

**Fix (`dashboard/research_api.py` · `_compute_strategy_rankings` — 3 lines):**
```python
# AFTER:
_rwl = s["wins"] + s["losses"]
wr   = (s["wins"] / _rwl * 100) if _rwl else 0.0
```

**New regression tests:** REG12, PROD06 (in `test_v12_audit.py`)

---

### BUG B-CALC-PNL-ZERO-EXIT (`backtest_engine.py` · `calc_pnl`)

**Severity:** LOW
**Category:** Audit 8 (Symbol Isolation), Audit 19 (Missing & Corrupted Data), Audit 22 (Security & Robustness)

**What was wrong:**
For JPY-quoted pairs, `calc_pnl()` divides by `exit_price` to convert pip
value to USD:

```python
pip_val = (lot_size * 100_000 * pip / exit_price) if "JPY" in symbol else ...
```

If `exit_price` is `0.0` — which can occur with corrupted bars, synthetic
test data, or a DB row with a zeroed close — the expression raises
`ZeroDivisionError`, crashing the replay loop. Non-JPY pairs do not divide
by exit price and were unaffected.

**Fix (`backtest_engine.py` · `calc_pnl` — 4 lines):**
```python
if "JPY" in symbol:
    pip_val = (lot_size * 100_000 * pip / exit_price) if exit_price != 0.0 else 0.0
else:
    pip_val = lot_size * 100_000 * pip
```
Returns `0.0` PnL (flat trade) rather than crashing — consistent with how
NaN prices are handled elsewhere in the engine.

**New regression tests:** SYM03, REG10 (in `test_v12_audit.py`)

---

### New Test File

`tests/test_v12_audit.py` — 214 new adversarial tests across all 25 audit categories:

| Audit | Tests | Focus |
|-------|-------|-------|
| 1 — Repo-Wide Code Review          | RW01–RW12 (12)   | STRATEGY_MAP, config values, pip sizes, folder kinds |
| 2 — Look-Ahead Bias                | LA01–LA08 (8)    | FRACTAL_GUARD offset, future-bar prohibition, BOS/CHoCH ordering |
| 3 — Historical Replay Equivalence  | REP01–REP06 (6)  | Incremental vs batch, determinism across modules |
| 4 — Repainting Detection           | RPNT01–RPNT06 (6)| Confirmed pivot immutability across data slice growth |
| 5 — Timestamp Verification         | TS01–TS10 (10)   | Session hours, midnight wrap, bar alignment, overlap |
| 6 — Multi-TF Synchronization       | MTF01–MTF06 (6)  | State TF keys, HTF no-lookahead, cache isolation |
| 7 — Strategy Isolation             | ISO01–ISO08 (8)  | None/list/string inputs, by_strategy independence |
| 8 — Symbol Isolation               | SYM01–SYM08 (8)  | pip sizes, zero-exit fix, all symbol config keys |
| 9 — Database Integrity             | DB01–DB06 (6)    | PK constraint, upsert, rollback, multi-symbol |
| 10 — Collector Validation          | COL01–COL10 (10) | NaN/Inf/inverted/empty/extreme DataFrame handling |
| 11 — Dashboard Flask API           | API01–API10 (10) | NY key, alias, session dict, lookback fix |
| 12 — Dashboard Frontend Math       | DASH01–DASH08 (8)| WR/PF/expectancy/drawdown, OPEN_AT_END exclusion |
| 13 — TradingView Chart             | CHART01–CHART10 (10)| Session boxes, zigzag lines, zone top>bottom |
| 14 — Replay Mode                   | RPLY01–RPLY06 (6)| Monotonic ts, no future BOS/CHoCH, equity curve |
| 15 — Research Integrity            | RES01–RES10 (10) | Phase/session/volatility/struct event detection |
| 16 — Mathematical Verification     | MATH01–MATH12 (12)| All-TP/SL edge cases, OPEN_AT_END, zone visited |
| 17 — Monte Carlo                   | MC01–MC10 (10)   | Seed, percentile order, OPEN_AT_END, prob_positive |
| 18 — Walk-Forward Validation       | WF01–WF10 (10)   | Flags, thresholds, expectancy/avg_rr in WF result |
| 19 — Missing & Corrupted Data      | CORRUPT01–CORRUPT10 (10)| All-NaN, all-Inf, flat market, zero trades |
| 20 — Stress Testing                | STRESS01–STRESS06 (6)| 5k bars, 10k trades, 100 repeated calls |
| 21 — Deterministic Execution       | DET01–DET08 (8)  | 20-run identity on all 6 engines + stats |
| 22 — Security & Robustness         | SEC01–SEC10 (10) | Negative exit, empty inputs, unknown filter values |
| 23 — Production Consistency        | PROD01–PROD06 (6)| Engine/research session label alignment |
| 24 — Regression Verification       | REG01–REG12 (12) | All v1–v11 + v12 confirmed bugs |
| 25 — Existing Suite Review         | SUITE01–SUITE06 (6)| All 9 test files present, all modules importable |

---

## Test Coverage

| Version | Tests | New in version |
|---------|-------|----------------|
| v1 | 120 | — |
| v2 | 180 | +60 |
| v3 | 241 | +61 |
| v4 | 243 | +2 |
| v5 | 253 | +10 |
| v6 | 257 | +4 (R91–R94) |
| v7 | 265 | +8 (T47–T54) |
| v8 | 417 | +152 (test_institutional_audit.py) |
| v9 | 651 | +234 (test_v9_audit.py) |
| v10 | 800 | +149 (test_comprehensive_audit.py) |
| v11 | 1001 | +201 (test_v11_audit.py) |
| **v12** | **1215** | **+214 (test_v12_audit.py)** |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```

---

## v11 — 25-Category Institutional Verification Audit Pass 4 (June 2026)

Full fourth pass over all 25 audit categories. Two new bugs confirmed and
fixed. 201 new adversarial tests added in `tests/test_v11_audit.py`
covering all 25 audit objectives with further depth beyond the v10 baseline.
Total test suite: **1001 tests, 1001 pass**.

---

### BUG B-ZONE-VISITED-TRUTHINESS (`backtest_engine.py` · `_is_zone_visited`)

**Severity:** HIGH
**Category:** Audit 1 (Core Logic), Audit 22 (Robustness)

**What was wrong:**
`_is_zone_visited()` used `if not hi or not lo` to check whether the zone
boundary variables were absent. Because `hi` and `lo` are floats, the
truthiness check `not hi` evaluates to `True` for any numeric value of `0.0`,
meaning that a perfectly valid zone with either boundary at exactly 0.0 (e.g.
currency pairs quoted near zero, synthetic instruments, or test data anchored
to zero) would incorrectly short-circuit as if the zone had never been visited.
This silently skipped zone-cross detection, causing false "zone unvisited"
returns and missed trade entries on such instruments.

**Fix (`backtest_engine.py` · `_is_zone_visited`):**
```python
# Before (wrong — excludes valid float 0.0)
if not hi or not lo:
    return False

# After (correct — only skips when genuinely None)
if hi is None or lo is None:
    return False
```

**New regression tests:** Audit 1 in `tests/test_v11_audit.py` (zone-visited truthiness suite)

---

### BUG B-MC-STUB-KEYS (`backtest_engine.py` · `_compute_monte_carlo`)

**Severity:** MEDIUM
**Category:** Audit 10 (Math), Audit 22 (Robustness)

**What was wrong:**
`_compute_monte_carlo()` was called with 0 or 1 realised trades and returned
a partial stub dict missing `final_p5`, `final_p50`, `final_p95`, and
`prob_positive`. Any downstream code accessing those keys would raise
`KeyError`. The guard was `n < 2` but returned `{"p5": [], "p50": [], "p95": []}`,
an incomplete response with missing final-equity fields.

**Fix (`backtest_engine.py` · `_compute_monte_carlo`):**
Return a complete stub dict with all expected keys (`iterations`, `p5`, `p50`,
`p95`, `final_p5`, `final_p50`, `final_p95`, `prob_positive`) so no caller
ever receives `undefined` for a downstream key access.

**New regression tests:** Audit 10 in `tests/test_v11_audit.py` (MC stub/threshold suite)

---

## v10 — 25-Category Institutional Verification Audit Pass 3 (June 2026)

Full third pass over all 25 audit categories. Seven new bugs confirmed and
fixed. 149 new adversarial tests added in `tests/test_comprehensive_audit.py`
covering all 25 audit objectives with new depth beyond the v9 baseline.
Total test suite: **800 tests, 800 pass**.

---

### FIX-ISO06-SW1 (`strategies/swing/swing1.py` · `check`)

**Severity:** HIGH
**Category:** Audit 7 (Strategy Isolation), Audit 22 (Security & Robustness), Audit 24 (Regression)

**What was wrong:**
`swing1.check()` had no guard against non-dict inputs. If called with `None`,
a list, a string, or any non-dict value, the function immediately attempted
`.get()` on the argument and raised `AttributeError`. This is a silent crash
in production — the engine would catch it with a generic `except` and log
`[WARN] build_state error`, masking the root cause entirely.

All SC strategies (SC1–SC6) and SW4 already had the `isinstance(state, dict)`
guard. SW1, SW2, and SW3 were the only strategies missing it.

**Fix (`swing1.py` · first line of `check()`):**
```python
if not isinstance(state, dict):
    return None
```

**New regression tests:** ISO05, ISO06, REG05

---

### FIX-ISO06-SW2 (`strategies/swing/swing2.py` · `check`)

**Severity:** HIGH
**Category:** Audit 7 (Strategy Isolation), Audit 22 (Security & Robustness), Audit 24 (Regression)

**What was wrong:** Identical missing guard as SW1. Same crash vector.

**Fix:** Same `isinstance(state, dict)` guard added as first line of `check()`.

**New regression tests:** ISO05, ISO06, REG05

---

### FIX-ISO06-SW3 (`strategies/swing/swing3.py` · `check`)

**Severity:** HIGH
**Category:** Audit 7 (Strategy Isolation), Audit 22 (Security & Robustness), Audit 24 (Regression)

**What was wrong:** Identical missing guard as SW1 and SW2. Same crash vector.

**Fix:** Same `isinstance(state, dict)` guard added as first line of `check()`.

**New regression tests:** ISO05, ISO06, REG05

---

### FIX-CHART02 (`dashboard/chart_api.py` · `SESSIONS` dict)

**Severity:** MEDIUM
**Category:** Audit 11 (Dashboard API), Audit 13 (Chart Verification), Audit 24 (Regression)

**What was wrong:**
The `SESSIONS` dict had no `"NY"` key — only `"New York"` existed:
```python
# BROKEN
SESSIONS = {
    "Asia":     (...),
    "London":   (...),
    "New York": (...),   # "NY" key did not exist
}
```
Any chart builder, session-box renderer, or template code using the short
key `"NY"` would raise `KeyError` at runtime. The key was referenced in
multiple places across the dashboard layer.

**Fix (`chart_api.py`):**
Made `"NY"` the canonical key and added `"New York"` as a backward-compat
alias pointing to the same dict object:
```python
SESSIONS["NY"] = {"start": 12, "end": 21, "label": "NY", "colour": "..."}
SESSIONS["New York"] = SESSIONS["NY"]   # alias for legacy references
```

**New regression tests:** API01, API06, CHART01, REG06

---

### FIX-CHART03 (`dashboard/chart_api.py` · `SESSIONS` values)

**Severity:** MEDIUM
**Category:** Audit 11 (Dashboard API), Audit 13 (Chart Verification), Audit 24 (Regression)

**What was wrong:**
`SESSIONS` values were plain tuples `(start_hour, end_hour, colour_string)`.
Any dict-style access (`sess["start"]`, `sess["end"]`, `sess["colour"]`,
`sess["label"]`) raised `TypeError: tuple indices must be integers`. The
session-box renderer, `_hour_in_session()`, and any consumer expecting dict
access were all broken.

```python
# BROKEN — tuple values
SESSIONS = {
    "Asia":   (23, 9, "rgba(88,166,255,0.08)"),
    ...
}
# sess["start"] → TypeError
```

**Fix:** Changed all values to dicts:
```python
{"start": 23, "end": 9, "label": "Asia", "colour": "rgba(88,166,255,0.08)"}
```

**New regression tests:** API02, CHART02, REG07

---

### FIX-CHART04 (`dashboard/chart_api.py` · `_hour_in_session`)

**Severity:** MEDIUM
**Category:** Audit 11 (Dashboard API), Audit 13 (Chart Verification), Audit 24 (Regression)

**What was wrong:**
After FIX-CHART03 changed session values to dicts, callers naturally passed
`(hour, session_dict)` as a 2-argument call. The function only accepted the
old 3-argument form `(hour, start_int, end_int)`. Passing a dict as the
second argument caused incorrect comparison behaviour (dict vs int).

**Fix:** Made the function detect the calling convention:
```python
def _hour_in_session(h, sh_or_session, eh=None):
    if isinstance(sh_or_session, dict):
        sh = sh_or_session["start"]
        eh = sh_or_session["end"]
    else:
        sh = sh_or_session   # legacy 3-arg form, eh already provided
```
Both forms are now fully supported and tested.

**New regression tests:** API03, API04, API05

---

### FIX-RES03 (`research/moment_detector.py` · `detect_volatility`)

**Severity:** LOW–MEDIUM
**Category:** Audit 15 (Research Integrity), Audit 22 (Security & Robustness), Audit 24 (Regression)

**What was wrong:**
`detect_volatility()` had `bar_idx` as a required positional argument with no
default value:
```python
# BROKEN — bar_idx required, no default
def detect_volatility(df_entry, bar_idx: int, atr_period=14, avg_period=20):
```
Any caller omitting `bar_idx` (the natural and expected "analyse the last bar"
call pattern) raised `TypeError: missing required argument: 'bar_idx'`. This
broke the `tag_moment()` pipeline which calls `detect_volatility(df)` without
an explicit index.

**Fix (`moment_detector.py`):**
```python
def detect_volatility(df_entry, bar_idx: int = -1, atr_period=14, avg_period=20):
    ...
    n_bars = len(df_entry)
    if bar_idx < 0:
        bar_idx = max(0, n_bars + bar_idx)   # resolve negative index
```
Default `-1` means "last bar", consistent with Python convention.

**New regression tests:** RES03, RES04, REG09

---

### New Test File

`tests/test_comprehensive_audit.py` — 149 new adversarial tests across all 25 audit categories:

| Audit | Tests | Focus |
|-------|-------|-------|
| 1 — Repo-Wide Code Review          | RW01–RW08 (8)    | Strategy map completeness, config sanity |
| 2 — Look-Ahead Bias                | LA01–LA06 (6)    | ZigZag boundary, build_state no-lookahead |
| 3 — Historical Replay Equivalence  | REP01–REP04 (4)  | Incremental vs full-batch consistency |
| 4 — Repainting Detection           | RPNT01–RPNT04 (4)| Confirmed pivot immutability |
| 5 — Timestamp Verification         | TS01–TS06 (6)    | Session gates, dead zone, research alignment |
| 6 — Multi-TF Synchronization       | MTF01–MTF04 (4)  | build_state keys, HTF no-lookahead |
| 7 — Strategy Isolation             | ISO01–ISO06 (6)  | None/non-dict inputs, execution order |
| 8 — Symbol Isolation               | SYM01–SYM05 (5)  | pip_size, calc_pnl, disabled symbols |
| 9 — Database Integrity             | DB01–DB04 (4)    | Unique constraint, rollback, schema types |
| 10 — Collector Validation          | COL01–COL06 (6)  | NaN/Inf/inverted OHLC/duplicate detection |
| 11 — Dashboard Flask API           | API01–API06 (6)  | NY key, dict format, 2-arg session check |
| 12 — Dashboard Frontend Math       | DASH01–DASH04 (4)| WR/PF/expectancy/drawdown formulas |
| 13 — TradingView Chart             | CHART01–CHART04 (4)| Session keys, Asia hour-23, no duplicate boxes |
| 14 — Replay Mode                   | RPLY01–RPLY04 (4)| build_state monotonic ts, no future BOS |
| 15 — Research Integrity            | RES01–RES08 (8)  | Volatility default, session overlap, struct event |
| 16 — Mathematical Verification     | MATH01–MATH10 (10)| All-TP/SL edge cases, OPEN_AT_END exclusion |
| 17 — Monte Carlo                   | MC01–MC08 (8)    | Seed determinism, percentile ordering, step count |
| 18 — Walk-Forward                  | WF01–WF08 (8)    | Stability flags, threshold customisation |
| 19 — Missing & Corrupted Data      | CORRUPT01–CORRUPT08 (8)| Empty df, NaN, flat market, negative PnL |
| 20 — Stress Testing                | STRESS01–STRESS04 (4)| 1000 bars, 10k trades, 1000 MC iterations |
| 21 — Deterministic Execution       | DET01–DET06 (6)  | 20-call reproducibility across all modules |
| 22 — Security & Robustness         | SEC01–SEC08 (8)  | Oversized state, None pnl, extreme prices |
| 23 — Production Consistency        | PROD01–PROD04 (4)| Engine/research session label alignment |
| 24 — Regression Verification       | REG01–REG10 (10) | All v1–v9 + v10 confirmed bugs |
| 25 — Existing Suite Review         | SUITE01–SUITE04 (4)| File presence, test ID coverage |

---

## Test Coverage

| Version | Tests | New in version |
|---------|-------|----------------|
| v1 | 120 | — |
| v2 | 180 | +60 |
| v3 | 241 | +61 |
| v4 | 243 | +2 |
| v5 | 253 | +10 |
| v6 | 257 | +4 (R91–R94) |
| v7 | 265 | +8 (T47–T54) |
| v8 | 417 | +152 (test_institutional_audit.py) |
| v9 | 651 | +234 (test_v9_audit.py) |
| **v10** | **800** | **+149 (test_comprehensive_audit.py)** |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```

---

## v9 — 25-Category Institutional Verification Audit Pass 2 (June 2026)

Full second pass over all 25 audit categories.  Five new bugs confirmed and
fixed.  116 new tests added in `tests/test_v9_audit.py` covering all 25 audit
objectives with extended depth beyond the v8 baseline.

### B-ASIA-RANGE-MIDNIGHT-WRAP (`backtest_engine.py` · `_calc_asia_range`)

**Severity:** HIGH
**Category:** Audit 1 (Repository-Wide Code Review), Audit 5 (Timestamp), Audit 24 (Regression)

**What was wrong:**
`_calc_asia_range()` computed the Asian session range by searching for 1H bars
between `day_start` (00:00 UTC of the current calendar day) and `asia_end`
(09:00 UTC).  The Asian session actually opens at **23:00 UTC the previous day**
(Sydney open), so the 23:xx 1H bar was always excluded.

SC6 depends on `state["asia_range"]["high"]` and `state["asia_range"]["low"]` for
boundary proximity detection (Gate 3) and sweep confirmation (Gate 5).  When the
session high or low printed during the 23:xx bar — which is common on volatile
opens — the stored `asia_range` would be artificially narrow and both boundary
levels would be wrong.  SC6 would then accept trades against an incorrect range
or miss valid boundary reactions entirely.

Approximately 1/10 of the Asian session window (the 23:xx hour) contributed zero
data to the range computation before this fix.

**Fix (`backtest_engine.py` · `_calc_asia_range` — 1 line + comment):**
```python
# OLD (misses 23:xx bar):
lo = int(np.searchsorted(ts_arr_1h, day_start, side="left"))

# NEW (includes 23:xx bar from previous calendar day):
asia_start = day_start - 3600   # 23:00 UTC previous day
lo = int(np.searchsorted(ts_arr_1h, asia_start, side="left"))
```

**New regression tests:** REG01, REG02, REG03, REG08

---

### B-SC6-DEBUG-STALE-MSG (`strategies/scalping/scalp6.py` · module docstring & `check`)

**Severity:** LOW
**Category:** Audit 1 (Repository-Wide Code Review), Audit 24 (Regression)

**What was wrong:**
After the v8 fix B-SC6-ASIAN-HOUR23 corrected `_in_asian_session()` to include
23:xx UTC, the module-level docstring and the debug print inside `check()` still
said `"(00:00–09:00 UTC)"`.  These stale strings were misleading to anyone
reading the source and would cause confusion during future audits.

**Fix (`scalp6.py` · 2 locations):**
- Module docstring lines 5 and 9: `00:00–09:00` → `23:00–09:00`
- Debug message in `check()` line 300: `"(00:00–09:00 UTC)"` → `"(23:00–09:00 UTC)"`

**New regression tests:** REG04

---

### B-SWING-NONE-TRUTHINESS (`backtest_engine.py` · `build_state` inner loop)

**Severity:** LOW
**Category:** Audit 1 (Repository-Wide Code Review), Audit 22 (Security & Robustness)

**What was wrong:**
The early-exit condition inside the swing-scanner loop of `build_state()` used
Python truthiness:
```python
if swing_hi and swing_lo:   # BUG: 0.0 is falsy
    break
```
A price of exactly `0.0` — while not realistic for Forex — would be treated as
"pivot not yet found", causing the loop to continue searching unnecessarily.  This
is a robustness issue: any data pathology that produces a zero price would silently
cause incorrect swing_hi/lo values to be stored in state.

**Fix (`backtest_engine.py` · 1 line):**
```python
if swing_hi is not None and swing_lo is not None:
    break
```

**New regression tests:** REG05

---

### B-COLLECTOR-NAN-VOLUME (`collector/collect.py` · `_df_to_rows`)

**Severity:** LOW
**Category:** Audit 10 (Collector Validation)

**What was wrong:**
`_df_to_rows()` validated all four OHLC price columns for NaN/inf (added by
B-COLLECTOR-NAN-HIGH-LOW in v8), but applied no validation to the `volume` column.
`float(NaN)` returns `nan`; `float("inf")` returns `inf`.  Both would be passed
directly to the SQLite upsert, which stores them as NULL or raises a constraint
error depending on the SQLite binding.  The `volume REAL NOT NULL DEFAULT 0`
column definition makes `NULL` insertion fail silently in some drivers.

**Fix (`collect.py` · `_df_to_rows` — 8 lines):**
```python
import math                           # added at module level
# …
vol_raw = row.get("volume", 0)
try:
    vol_f = float(vol_raw)
except (TypeError, ValueError):
    vol_f = 0.0
if pd.isna(vol_f) or not math.isfinite(vol_f):   # pandas has no isfinite(); use math
    vol_f = 0.0
```
*Note: an earlier draft of this fix used `pd.isfinite()` which does not exist in pandas;
the correct stdlib call is `math.isfinite()`.  `import math` was added to the module-level
imports and verified by the test run.*

**New regression tests:** COL07, REG06

---

### B-DETECT-SESSION-STALE-DOCSTRING (`research/moment_detector.py` · `detect_session`)

**Severity:** LOW
**Category:** Audit 15 (Research Integrity)

**What was wrong:**
`detect_session()`'s docstring listed the session boundaries from before the v8
B-SESSION-INCONSISTENCY fix.  The docstring said:
```
London:  07:00 – 17:00
NY:      13:00 – 22:00
Overlap: 13:00 – 17:00
```
but the actual code implements:
```
London:  07:00 – 15:59  (7 <= hour < 16)
NY:      12:00 – 20:59  (12 <= hour < 21)
Overlap: 12:00 – 15:59  (both active)
```
A reader relying on the docstring for session-boundary expectations would apply
wrong hours in any downstream analysis.

**Fix (`moment_detector.py` · docstring replaced):**
Updated to reflect the corrected boundaries, including the OFF zone
(21:00–22:59 UTC) and exact boundary hours.

**New regression tests:** RES07, REG07

---

## v8 — 25-Category Institutional Verification Audit (June 2026)

Full institutional audit across 25 categories.  Three new bugs confirmed and
fixed.  One additional collector defence added.  152 new tests added in
`tests/test_institutional_audit.py` covering all 25 audit objectives.

### B-SC6-ASIAN-HOUR23 (`strategies/scalping/scalp6.py` · `_in_asian_session`)

**Severity:** HIGH  
**Category:** Audit 1 (Repository-Wide Code Review), Audit 24 (Regression)

**What was wrong:**  
`_in_asian_session()` checked `0 <= mins < 9 * 60`, which covers 00:00–08:59 UTC
only.  The Asian session opens at 23:00 UTC (Sydney open).  SC6 could therefore
never fire during 23:xx bars — the first full hour of the Asian session — despite
all other session definitions in the codebase correctly including that hour:

| Module | Session gate |
|--------|-------------|
| `backtest_engine._classify_session` | `mins >= 23*60 or mins < 9*60` ✓ |
| `research/moment_detector.detect_session` | `hour >= 23 or hour < 9` ✓ |
| `dashboard/chart_api.SESSIONS["Asia"]` | `start=23` ✓ (fixed in v7) |
| **`strategies/scalping/scalp6._in_asian_session`** | `0 <= mins < 9*60` ✗ |

The result: SC6 was silently unable to generate signals during 23:xx, losing
approximately 1/10th of its eligible Asian session window.

**Fix (`scalp6.py` · 1 line):**  
`return 0 <= mins < 9 * 60`  
→ `return mins >= 23 * 60 or mins < 9 * 60`

**New regression tests:** REG01, TS03, CHART03, CHART04 (in `test_institutional_audit.py`)

---

### B-COLLECTOR-NAN-HIGH-LOW (`collector/collect.py` · `_df_to_rows`)

**Severity:** LOW  
**Category:** Audit 10 (Collector Validation)

**What was wrong:**  
The NaN-filter in `_df_to_rows()` only checked `open` and `close`:
```python
if pd.isna(row.get("open")) or pd.isna(row.get("close")):
    continue
```
A bar with valid open/close but `NaN` high or low would pass the filter and be
stored in the database.  At runtime `build_state()` drops NaN rows (A1 fix), but
storing corrupted bars wastes DB space, makes the runtime filter a workaround
rather than a safeguard, and could cause subtle issues in broker APIs that consume
raw DB rows without the A1 guard.

**Fix (`collect.py` · `_df_to_rows` — NaN check extended):**  
All four price columns (`open`, `high`, `low`, `close`) are now checked for NaN
before a row is appended.

**New regression tests:** COL03, COL04, REG09 (in `test_institutional_audit.py`)

---

### B-COLLECTOR-OHLCV-VALIDATION (`collector/collect.py` · `_df_to_rows`)

**Severity:** MEDIUM  
**Category:** Audit 10 (Collector Validation), Audit 22 (Security & Robustness)

**What was wrong:**  
No check was performed on OHLCV ordering or price positivity.  A broker API
returning a bar with `high < low` (inverted candle), a zero price, or a negative
price would be stored verbatim and later produce nonsensical structure labels,
phantom BOS/CHoCH events, and incorrect zone detection.

**Fix (`collect.py` · `_df_to_rows` — structural validation added):**  
After the NaN check, each row is validated:
- `high >= open >= low > 0`  (correct OHLCV ordering with positive prices)
- `high >= close >= low`

Bars that fail the validation are silently skipped.

**New regression tests:** COL05, COL06 (in `test_institutional_audit.py`)

---

### B-WF-MISSING-STATS (`backtest_engine.py` · `BacktestEngine.run` walk-forward block)

**Severity:** MEDIUM  
**Category:** Audit 18 (Walk-Forward Validation), Audit 12 (Dashboard Frontend)

**What was wrong:**  
The `results["walk_forward"]["in_sample"]` and `["out_of_sample"]` dicts were
populated with only 6 fields from `_compute_stats`:

```
trades / win_rate / total_pnl / max_drawdown / profit_factor / equity_curve
```

Three additional fields computed by `_compute_stats` were silently dropped:

| Field | Purpose |
|-------|---------|
| `expectancy` | Primary edge-size metric (WR × avg_win − (1−WR) × avg_loss) |
| `avg_rr` | Average realised risk:reward — key OOS vs IS comparison |
| `by_strategy` | Per-strategy breakdown for OOS strategy selection |

`check_wf_stability` callers and the viewer therefore could not display per-segment
expectancy, compare avg_rr between IS and OOS, or show which strategies contributed
positively in the OOS period.

**Fix (`backtest_engine.py` · walk-forward result block — 6 new lines):**  
Both `"in_sample"` and `"out_of_sample"` sub-dicts now include
`"expectancy"`, `"avg_rr"`, and `"by_strategy"`.

**New regression tests:** WF07, REG10 (in `test_institutional_audit.py`)

---

### False Positives (correct code, no changes made)

**WF OOS warmup:** The OOS replay starts at `bar_start=oos_start` but
`build_state()` uses `np.searchsorted` through the **full** historical TF arrays,
including all IS-period bars.  OOS bars have full engine context; only the module-
level strategy state (SC6 cooldowns, SW1-4 fired-swing guards) is reset, which is
correct walk-forward design.

**ZigZag flat market (duplicate pivots):** When two adjacent bars share the same
high, both could be marked as pivot highs by the window-max check.  The alternating
filter (lines 57–65 of `zigzag_engine.py`) silently drops the second duplicate
because its price is not strictly greater than the first.  Behaviour is correct and
consistent with live Struct.ai.

**SW1 duplicate-guard order:** The `_fired_swings` guard runs before the RR check,
but registration only occurs after the RR check passes.  If RR fails, the guard
does not lock the swing — allowing the strategy to re-evaluate on the next bar.
This is intentional: the strategy should wait for favourable RR before committing.

**CHoCH single-direction only:** `detect_choch` checks bullish CHoCH only in
bearish/neutral trends and bearish CHoCH only in bullish/neutral trends.  This is
correct SMC definition: a CHoCH breaks the structural integrity of the current trend
in the opposite direction.

---

### New Test File

`tests/test_institutional_audit.py` — 152 new tests across all 25 audit categories:

| Audit | Tests | Focus |
|-------|-------|-------|
| 1 — Repo-Wide Code Review          | RW01–RW08 (8)    | Engine exports, config constants |
| 2 — Look-Ahead Bias                | LA01–LA06 (6)    | BOS/CHoCH scan start, ZigZag boundary |
| 3 — Historical Replay Equivalence  | REP01–REP04 (4)  | Determinism, full vs seq |
| 4 — Repainting Detection           | RPNT01–RPNT04 (4)| Stable pivots on bar addition |
| 5 — Timestamp Verification         | TS01–TS06 (6)    | Session gates, event ordering |
| 6 — Multi-TF Synchronization       | MTF01–MTF04 (4)  | build_state TF keys + bias |
| 7 — Strategy Isolation             | ISO01–ISO06 (6)  | Module reset, edge cases |
| 8 — Symbol Isolation               | SYM01–SYM04 (4)  | pip_size, calc_pnl, disabled |
| 9 — Database Integrity             | DB01–DB04 (4)    | Schema, dedup, store_rows |
| 10 — Collector Validation          | COL01–COL06 (6)  | NaN/OHLCV/zero filters |
| 11 — Dashboard Flask API           | API01–API06 (6)  | source/mc_iter/wf_split validation |
| 12 — Dashboard Frontend Math       | DASH01–DASH04 (4)| WR, PF, expectancy, OPEN_AT_END |
| 13 — TradingView Chart             | CHART01–CHART04 (4)| Blueprint, SESSIONS, Asia hour-23 |
| 14 — Replay Mode                   | RPLY01–RPLY04 (4)| build_state at N, N+1 |
| 15 — Research Integrity            | RES01–RES06 (6)  | Session/phase consistency, matrix |
| 16 — Mathematical Verification     | MATH01–MATH10 (10)| WR/PF/DD/expectancy edge cases |
| 17 — Monte Carlo                   | MC01–MC08 (8)    | Seed, percentile order, OPEN_AT_END |
| 18 — Walk-Forward                  | WF01–WF08 (8)    | Stability flags, missing stats |
| 19 — Missing & Corrupted Data      | CORRUPT01–CORRUPT08 (8)| Empty/NaN/inf edge cases |
| 20 — Stress Testing                | STRESS01–STRESS04 (4)| 1000–5000 bar datasets |
| 21 — Deterministic Execution       | DET01–DET06 (6)  | 20-call reproducibility |
| 22 — Security & Robustness         | SEC01–SEC08 (8)  | API injection, extreme inputs |
| 23 — Production Consistency        | PROD01–PROD04 (4)| Engine/research session alignment |
| 24 — Regression Verification       | REG01–REG10 (10) | All v1–v8 confirmed bugs |
| 25 — Existing Test Suite Review    | SUITE01–SUITE04 (4)| File presence, import safety |

---

## Test Coverage

| Version | Tests | New in version |
|---------|-------|----------------|
| v1 | 120 | — |
| v2 | 180 | +60 |
| v3 | 241 | +61 |
| v4 | 243 | +2 |
| v5 | 253 | +10 |
| v6 | 257 | +4 (R91–R94) |
| v7 | 265 | +8 (T47–T54) |
| v8 | **417** | **+152 (test_institutional_audit.py)** |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```

---

## v7 — Session / Job-Leak / API-Validation Fixes (June 2026)

Four confirmed bugs fixed; two reported issues verified as false positives.

### B-SESSION-ASIAN-HOUR23 (`backtest_engine.py` · `_classify_session`, `dashboard/chart_api.py` · `SESSIONS` + `_build_sessions`)

**Confirmed:** Real inconsistency across three modules.

**What was wrong:**
`_classify_session()` in the backtest engine checked `0 <= mins < 9*60`, which excludes
the 23:00–23:59 UTC window.  Bars at hour 23 were therefore returned with an empty session
list, making `_is_tradeable_session()` return False and leaving those bars completely
untagged.  `moment_detector.detect_session()` already used `hour >= 23 or hour < 9`
correctly, so research output labelled 23:xx bars as ASIAN while the engine treated them as
OFF — causing a mismatch between research session statistics and the actual session gates
applied during backtesting.

The chart API's `SESSIONS` dict used `(0, 9)` for Asia, so the chart session boxes also
omitted 23:xx bars, creating a third inconsistency.

**Fixes:**
1. `backtest_engine.py` — `_classify_session`: condition changed to
   `mins >= 23 * 60 or mins < 9 * 60` so hour 23 is correctly appended as "asia".
2. `dashboard/chart_api.py` — `SESSIONS["Asia"]` start hour changed from `0` to `23`.
3. `dashboard/chart_api.py` — New `_hour_in_session(h, sh, eh)` helper handles
   midnight-wrapping sessions (`sh > eh`).  `_build_sessions` updated to use this helper
   and to anchor overnight (post-midnight) candles to the session-open day so that the
   23:xx + 00:xx–08:xx candles group into a single contiguous box.

No trading logic changed.  `moment_detector.detect_session()` was already correct.

---

### B-JOB-LEAK (`dashboard/app.py` · `_jobs` / `api_stream`)

**Confirmed:** Real memory leak.

**What was wrong:**
Completed jobs were never removed from the `_jobs` dict.  Each entry holds a `queue.Queue`,
subprocess handle, and result metadata.  A dashboard instance running many backtests over a
session would accumulate unbounded memory.

**Fix:**
After the `finished` SSE event is sent and the generator breaks, `_jobs.pop(job_id, None)`
is called to remove the entry.  The pop happens inside the generator (after the client has
received the finished message) rather than inside `_stream_proc`, so `on_done()` can still
write `result_path`/`result_html` into the job dict before the generator reads them.
`pop(…, None)` is safe if a concurrent request has already removed the entry.

---

### B-API-VALIDATION (`dashboard/app.py` · `api_collect`, `api_run`)

**Confirmed:** Three unvalidated inputs.

**What was wrong:**
- `api_collect`: `source` parameter was passed directly to the subprocess `--source` flag
  with no allowlist check.  An unexpected string would either silently fail or reach the
  collector's argument parser unguarded.
- `api_run`: `mc_iter` had no range check — a caller could pass `0` (division-by-zero in
  Monte Carlo) or `100000` (multi-minute freeze).  `wf_split` had no range check — `0.0`
  or `1.0` would produce an empty IS or OOS segment and crash walk-forward validation.

**Fixes:**
- `api_collect`: `source` validated against `VALID_SOURCES = {"auto", "mt5", "yfinance"}`;
  returns HTTP 400 with a clear message on rejection.
- `api_run`: `mc_iter` must be an integer in `[1, 10 000]`; `wf_split` must be a float in
  `[0.1, 0.9]`.  Both return HTTP 400 with a descriptive message on rejection.

---

### False Positives (no changes made)

**Issue 5 — MT5 Configuration Loading:**
`config.MT5_SYMBOL` and `config.PIP_SIZE` are module-level constants baked at import time
from the default symbol `USD/JPY`.  However, neither is used anywhere in the strategy
files — all strategies call `config.get_symbol_cfg(symbol)[…]` dynamically.
`MT5_SYMBOL` is only used by the MT5 data collector, where the default symbol is correct.
No fix required.

**Issue 6 — SSE Stream Completion:**
The `eof` → `finished` two-event sequence is intentional and fully consistent.
`_stream_proc` always emits exactly one `("eof", "")` via `finally`; `api_stream` converts
it to both an `eof` event (end of subprocess output) and a `finished` event (carries result
metadata).  The frontend handles only `finished`; the `eof` event is harmless.  No fix required.

---

## v6 — B-VOL-CIRCULAR Fix (June 2025)

Single targeted fix to the volatility classifier's Wilder-ATR baseline.

### B-VOL-CIRCULAR (`research/moment_detector.py` · `detect_volatility`)

**What was wrong:**
The Wilder-ATR baseline used to classify a bar as HIGH/NORMAL/LOW volatility was
circular.  `atr_vals[-1]` is the Wilder-smoothed ATR **after** folding the current
bar's True Range into the smoother.  The old code included `atr_vals[-1]` in the
average that the current bar was then compared against — so the current bar
partially raised or lowered its own baseline.

Concretely: with `atr_period=14` and `avg_period=1`, a spike bar with TR = 1.511×
historical ATR should produce ratio 1.511 → HIGH.  The buggy baseline, which
included the Wilder update for that spike, produced ratio ≈ 1.457 → NORMAL.  The
bias is small for large `avg_period` values but grows to significance as
`avg_period` approaches 1.

There was also a secondary guard bug: the early-return guard was
`if len(atr_vals) < avg_period` (strict less-than), which allowed the code to
proceed with exactly `avg_period` ATR values — still a circular scenario because
the last of those values was computed from the current bar.

**Fix (2-line change):**
1. Guard tightened: `< avg_period` → `< avg_period + 1`
2. Baseline slice changed: `atr_vals[-avg_period:]` → `atr_vals[-(avg_period+1):-1]`

This guarantees the baseline average contains only the `avg_period` Wilder-ATR
values that predate the current bar, with `atr_vals[-1]` excluded entirely.

**New regression tests:** R91, R92, R93, R94

| Test | What it proves |
|------|---------------|
| R91 | Tightened guard fires for exactly `avg_period` ATR values → NORMAL before ratio is computed |
| R92 | 200× spike correctly classified HIGH with pure-historical baseline |
| R93 | 100× compression correctly classified LOW with pure-historical baseline |
| R94 | Circular reference is definitively broken (`avg_period=1` magnifies the effect; fixed code returns HIGH where buggy code returns NORMAL) |

---

## Walk-Forward Stability Guard (`backtest_engine.py` · `check_wf_stability`)

New utility function that acts as a go/no-go gate before deploying a strategy live.
Call it on the `results["walk_forward"]` dict returned by `BacktestEngine.run()`.

**What it checks:**

| Check | Default threshold | Flag raised |
|-------|------------------|-------------|
| OOS win-rate degradation | 15 percentage points | `WR_DEGRADED` |
| OOS profit-factor degradation | 0.30 absolute units | `PF_DEGRADED` |
| Minimum OOS trade count | 10 trades | `INSUFFICIENT_DATA` |

All three thresholds are configurable keyword arguments (`wr_threshold`, `pf_threshold`,
`min_oos_trades`).  Returns a structured dict with `passed` (bool), `flags` (list of
human-readable strings), and the raw IS/OOS metrics for logging.

**Usage example:**
```python
results = engine.run()
guard   = check_wf_stability(results["walk_forward"], wr_threshold=10.0)
if not guard["passed"]:
    print("DO NOT DEPLOY:", guard["flags"])
```

**New regression tests:** T47–T54

| Test | What it proves |
|------|---------------|
| T47 | Stable system (5 pp WR drop) passes default thresholds |
| T48 | 20 pp WR drop raises `WR_DEGRADED` |
| T49 | 0.5 PF drop raises `PF_DEGRADED` |
| T50 | Fewer than `min_oos_trades` raises `INSUFFICIENT_DATA` (WR/PF checks suppressed) |
| T51 | Custom strict threshold (5 pp) flags moderate 8 pp drop |
| T52 | Custom lenient threshold (25 pp) passes same 8 pp drop |
| T53 | Both WR and PF degraded → exactly two flags returned simultaneously |
| T54 | Result dict always contains all required output keys |

---

## Test Coverage

| Version | Tests | New in version |
|---------|-------|----------------|
| v1 | 120 | — |
| v2 | 180 | +60 |
| v3 | 241 | +61 |
| v4 | 243 | +2 |
| v5 | 253 | +10 |
| v6 | 257 | +4 (R91–R94) |
| v7 | **265** | +8 (T47–T54) |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```

---

## v5 — Research-Mode Bug-Fix Audit (June 2025)

Four research-mode bugs identified in an independent audit and proven against the
test suite.  No backtesting, statistics, strategy logic, or live-trading behaviour
is affected — all four bugs were confined to the research/reporting pipeline.

### B-PHASE-INTERLEAVE (`research/moment_detector.py` · `detect_market_phase`)

**What was wrong:**
The DISTRIBUTION scan (HH→LH) ran first and returned immediately on its first
qualifying match — before the ACCUMULATION scan ever ran.  When both patterns
were present in the label sequence, DISTRIBUTION always won regardless of which
pattern was more recent.  Example: a sequence `[HH, LH, LL, HL]` (distribution
then accumulation) returned `"DISTRIBUTION"` even though the ACCUMULATION pair at
indices 2–3 was more recent than the DISTRIBUTION pair at 0–1.

**Fix:**
Both scans now collect their best candidate independently (most recent qualifying
pair, same recency + recovery guards as before).  After both scans, the candidate
at the **higher pivot index** (= more recent) is returned.  If only one pattern
qualifies, it is returned as before.

**New regression tests:** R81, R82

---

### B-STRUCT-EVENT-STALE (`research/moment_detector.py` · `detect_structure_event._add`)

**What was wrong:**
The inner `_add()` function always picked `events[-1]` — the last element of the
event list — assuming it was the most recent event.  For CHoCH lists this
assumption is violated: the bearish CHoCH event is always appended first by the
engine (see B-CHOCH-EVENT-ORDER below), so `events[-1]` is unconditionally the
bullish event.  If the bearish event was more recent, `_add()` returned a stale
`bars_since` value for the CHoCH candidate, corrupting the recency-based selection
in `detect_structure_event`.

**Fix:**
`_add()` now uses `max(events, key=lambda e: e.get("time", 0))` to pick the event
with the largest timestamp, regardless of list insertion order.

**New regression tests:** R83, R84

---

### B-CHOCH-EVENT-ORDER (`engines/choch_engine.py` · `detect_choch`)

**What was wrong:**
`detect_choch` processes the bearish CHoCH branch first (break below last HL) and
the bullish branch second (break above last LH).  Events are appended in that code
order, not in chronological trigger order.  When `trend="neutral"` and both
branches fire, the returned list is always `[bearish_event, bullish_event]` —
even when the bullish event fired at an earlier bar.

**Fix:**
`choch_events.sort(key=lambda e: e.get("time", 0))` is applied after both branches
run, before the lookback filter.  This ensures the list is always in ascending
trigger-time order, so `events[-1]` is the most recent CHoCH regardless of
direction.

**New regression test:** R85

---

### B-BOS-EVENT-ORDER (`engines/bos_engine.py` · `detect_bos`)

**What was wrong:**
BOS events are appended as the outer loop iterates through `structure_labels` in
swing-creation order (oldest swing first).  The bar at which a level is actually
broken is not guaranteed to be in the same chronological order as swing creation.
In ranging or reversing markets, a newer swing's level can be triggered before an
older swing's level, producing a misordered list where `events[-1]` is not the
most recently triggered BOS.

**Fix:**
`bos_events.sort(key=lambda e: e.get("time", 0))` applied before the lookback
filter, identical to the CHoCH fix.

**New regression test:** R86

---

### B-SESSION-INCONSISTENCY (`research/moment_detector.py` · `detect_session`)

**What was wrong:**
`detect_session()` (used by research/reporting) and `_classify_session()` (used by
the backtesting engine to gate trades) used different session boundary hours:

| Session | `_classify_session` | old `detect_session` |
|---------|--------------------|--------------------|
| London end  | 16:00 UTC | 17:00 UTC |
| NY start    | 12:00 UTC | 13:00 UTC |
| NY end      | 21:00 UTC | 22:00 UTC |

This caused three one-hour windows to receive incorrect session labels in research:
- **12:00–12:59 UTC** → research tagged `LONDON`; engine treated as `london+ny` (OVERLAP)
- **16:00–16:59 UTC** → research tagged `OVERLAP`; engine treated as `ny` only
- **21:00–21:59 UTC** → research tagged `NY`; engine treated as no session (OFF)

**Fix:**
Updated `detect_session()` to use the same boundary hours as `_classify_session()`:
`in_london = 7 <= hour < 16`, `in_ny = 12 <= hour < 21`.  All 80 existing session
tests continue to pass; the three corrected hours now agree between both functions.

**New regression tests:** R87, R88, R89, R90

---

## Test Coverage

| Version | Tests |
|---------|-------|
| v1 | 120 |
| v2 | 180 |
| v3 | 241 |
| v4 | 243 |
| v5 | **253** |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```

---

## v4 — Post-16-Audit Follow-Up (June 2025)

Two additional bugs found during the full 16-audit deep inspection.

### A6 — MC-OPEN-AT-END (`backtest_engine.py` · `_compute_monte_carlo`)

**What was wrong:**
The Monte Carlo simulation shuffled the PnL of *every* trade, including trades
closed with `OPEN_AT_END`. An `OPEN_AT_END` trade is not a completed trade — it
is marked to market at the last bar's close price when the replay window ends.
That value is unrealised and arbitrary (it depends purely on when the backtest
stops). Mixing it into the shuffle contaminates the path distribution and biases
the p5/p50/p95 equity bands up or down depending on whether open positions were
in profit or loss at the cutoff.

**Fix:**
Filter `OPEN_AT_END` trades before building `pnl_values`. The Monte Carlo now
shuffles only realised TP and SL outcomes.

**Regression test:** `MATH11`

---

### A7 — B-BY-STRATEGY-WIN-RATE-DENOM (`backtest_engine.py` · `_compute_stats`)

**What was wrong:**
The v3 audit (A3) fixed the *top-level* win rate to use `wins + losses` as its
denominator instead of `all-closed`. The *per-strategy* `by_strategy` block was
never updated — it still used `snc` (all closed, including any `MANUAL_CLOSE`
trades) as the denominator and computed losses as `snc - wins` rather than an
explicit count of `SL` trades. In normal operation (only TP / SL / OPEN_AT_END)
the numbers came out identical, masking the inconsistency.

**Fix:**
Added an explicit `sl` list to the per-strategy block. `losses` is now
`len(sl)` and `win_rate` uses `len(sw) + len(sl)` as its denominator —
identical logic to the top-level fix.

**Regression test:** `MATH12`

---

## v3 — 16-Audit Deep Review

Full 16-category audit. Five fixes applied.

### A1 — B-NAN (`backtest_engine.py` · `build_state`)

**What was wrong:**
A single bar with `NaN` or `inf` in `high`, `low`, `close`, or `open` caused
the fractal max/min to be `NaN`. Because `NaN == NaN` is `False`, the pivot was
either never recorded or appended as a `NaN` price, silently propagating
incorrect levels through structure, BOS, CHoCH, and zone detection.

**Fix:**
`build_state` now filters out any row where a price column contains `NaN` or
`±inf` before passing the slice to the engines. If fewer than 10 clean bars
remain for a given timeframe, that TF is skipped for the current bar.

---

### A2 — B-EXPECTANCY (`backtest_engine.py` · `_compute_stats`)

**What was wrong:**
The stats output had no expectancy field. Win rate and profit factor alone do
not quantify edge size — a strategy with 70% win rate and tiny wins can still
lose money.

**Fix:**
`_compute_stats` now returns an `expectancy` field:
```
expectancy = WR × avg_win_pnl − (1 − WR) × avg_loss_pnl
```
A positive expectancy confirms a statistical edge per trade.

---

### A3 — B-WIN-RATE-DENOM (`backtest_engine.py` · `_compute_stats`)

**What was wrong:**
Win rate was computed as `wins / all-closed`. If any trade carried an unexpected
result tag (e.g. `MANUAL_CLOSE`) it would land in `all-closed` but not in
`wins` or `losses`, silently diluting the win rate.

**Fix:**
Denominator changed to `len(wins) + len(losses)`. In normal operation
(TP / SL / OPEN_AT_END only) the result is identical.

---

### A4 — B-INTRA-CACHE-DOC (`backtest_engine.py` · `build_state`)

**What was wrong:**
The 5M engine cache (which reuses engine output for the 2nd and 3rd bar of each
15-minute window) was undocumented. Reviewers reading the code could not tell
whether the cache hit represented stale data or a deliberate trade-off.

**Fix:**
Documented in comments: the 1-bar (5-min) staleness is intentional. All
strategy freshness windows are ≥ 30 minutes, so 5 minutes of staleness does
not affect signal correctness.

---

### A5 — B-REPAINT-DOC (`engines/zigzag_engine.py`)

**What was wrong:**
The ZigZag engine's fractal repainting behaviour was undocumented. The last
`fractal_n` bars of any slice are never pivot candidates — they need `fractal_n`
future bars within the slice to confirm the fractal. This is expected behaviour
for any fractal-based system, but it looked like a bug without documentation.

**Fix:**
Documented as correct behaviour. Pivots older than `fractal_n` bars are stable
and will not repaint when new bars arrive.

---

## v2 — Walk-Forward + Monte Carlo

### N1 — Walk-Forward Validation
Added 70/30 in-sample / out-of-sample split. Each segment runs independently
with fresh module state to prevent data leakage between periods.

### N2 — Monte Carlo Simulation
Added 1000-iteration PnL shuffle. Returns p5/p50/p95 equity bands and
`prob_positive` — the fraction of shuffled paths that ended in profit.

### N3 — `_replay_bars()` Refactor
Extracted the bar-replay loop into a shared helper used by the full run,
in-sample, and out-of-sample segments.

### N4 — Entry TF Auto-Detect Fix
Removed a redundant compound condition that caused the entry timeframe
auto-detection to fail for mixed scalp/swing strategy lists.

### N5 — Scalp Strategy Audit
Confirmed no critical logic bugs in scalp1–6. The news filter indent in scalp5
is cosmetic only.

---

## v1 — Core Fixes

### F1 — O(log n) Slice (`build_state`)
Replaced `O(n)` boolean mask slicing with `np.searchsorted` — `O(log n)` per
timeframe per bar. Primary performance fix for the replay loop.

### F2 — Module-Level State Reset
Strategy modules carry module-level cooldown/dedup state (`_fired_today`,
`_fired_swings`, `_pending_sw4`). Without a reset between runs, a previous
backtest or live session would contaminate the next run's signal logic. Added
`_reset_strategy_state()` called at the start of every replay segment.

### F3 — None Entry/SL/TP Guard
Strategies that return `None` for `sl` or `tp` no longer crash the engine —
trades with missing levels are silently skipped.

### F4 — Profit Factor Division-by-Zero Guard
`_compute_stats` now returns `999.0` when gross loss is zero (all-winner run)
and `0.0` when both gross win and gross loss are zero.

### F5 — Zone Visited Scoping Fix
`zone_visited` was computed before `current_price` was set in some code paths,
reading a stale `0.0` value. Moved the computation to after `current_price` is
finalised.

### F6 — TF Key Pre-Initialisation
`build_state` now pre-fills all TF keys with empty dicts before the engine loop.
Strategies that access `state["d1"]` on bars where D1 data is not yet available
no longer raise `KeyError`.

### F7 — Same-Bar TP/SL Priority
When both TP and SL levels are touched on the same bar, TP is checked first
(benefit of the doubt). Previously the order depended on which branch was
written first.

### F8 — SL/TP Sanity Check
Trades where `SL` and `TP` are on the wrong sides of the entry price are
rejected before being opened. BUY must have `SL < entry < TP`; SELL vice-versa.

### B-BOS-LOOKAHEAD (`engines/bos_engine.py`)
The BOS engine previously scanned for a level break starting from
`swing_idx + 1`. A ZigZag pivot at index `i` is only confirmed once `fractal_n`
bars beyond it are available — scanning from `swing_idx + 1` allowed BOS events
to fire on bars that were used to confirm the pivot itself (pure look-ahead).

**Fix:** `scan_start = swing_idx + fractal_n + 1`

### B-CHOCH-LOOKAHEAD (`engines/choch_engine.py`)
Same issue as B-BOS-LOOKAHEAD. Same fix.

### B2/B3/B4 — Vectorised Timestamp Conversion
All three engines (`bos_engine.py`, `choch_engine.py`, `zigzag_engine.py`)
previously called `pd.Timestamp(t).timestamp()` inside inner loops — 30–100×
slower than accessing the already-integer `ts_unix` column directly. Replaced
with `df["ts_unix"].astype("int64")` (vectorised, called once per engine call).

---

## Test Coverage

| Version | Tests |
|---------|-------|
| v1 | 120 |
| v2 | 180 |
| v3 | 241 |
| v4 | **243** |

All tests are synthetic (no live database required). Run with:
```
python -m pytest tests/ -v
```
