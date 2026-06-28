"""
scripts/health_check.py
=======================
System health monitor — runs 11 checks before any backtest or research run.

HC-01  Filesystem            — all required dirs and files present
HC-02  Config Validity       — all required config attrs present with sane values
HC-03  Symbol Config         — pip_size, digits, spread_pips for every scan symbol
HC-04  Strategy Loading      — all 10 strategies import and expose callable check()
HC-05  Engine Loading        — all 6 engines import without error
HC-06  DB Existence          — market_data.db exists, readable, non-empty
HC-07  Database Schema       — ohlcv table present with all 8 required columns
HC-08  Data Sufficiency      — every active symbol has >= MIN_BARS (200) per TF slot
HC-09  Data Integrity        — sample of 500 rows passes OHLCV sanity checks
HC-10  Timestamp Monotonicity— all (symbol, TF) slots have strictly increasing timestamps
HC-11  Research Output       — research_output.json schema is valid if file exists

Usage:
    python -m scripts.health_check [--db PATH] [--quiet]
    from scripts.health_check import run_all
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sqlite3
import sys
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_WARN = "WARN"
STATUS_SKIP = "SKIP"

MIN_BARS    = 200
SAMPLE_ROWS = 500

REQUIRED_DIRS = [
    "strategies",
    "strategies/scalping",
    "strategies/swing",
    "engines",
    "dashboard",
    "data",
    "tests",
]

REQUIRED_FILES = [
    "backtest_engine.py",
    "config.py",
    "requirements.txt",
]

REQUIRED_CONFIG_ATTRS = [
    "SCAN_SYMBOLS",
    "SYMBOL_CONFIG",
    "DEFAULT_LOT",
    "MAX_LOT",
    "MIN_RR",
    "NET_MIN_RR",
    "ACCOUNT_BALANCE",
    "MIN_CONFIDENCE",
    "MAX_RISK_PERCENT",
    "DISABLED_SYMBOLS",
]

REQUIRED_SYMBOL_KEYS = ["pip_size", "digits", "spread_pips"]

REQUIRED_OHLCV_COLUMNS = [
    "symbol", "timeframe", "ts", "open", "high", "low", "close", "volume"
]

STRATEGY_MAP = {
    "SC1": ("scalping", "scalp1"),
    "SC2": ("scalping", "scalp2"),
    "SC3": ("scalping", "scalp3"),
    "SC4": ("scalping", "scalp4"),
    "SC5": ("scalping", "scalp5"),
    "SC6": ("scalping", "scalp6"),
    "SW1": ("swing",    "swing1"),
    "SW2": ("swing",    "swing2"),
    "SW3": ("swing",    "swing3"),
    "SW4": ("swing",    "swing4"),
}

ENGINE_NAMES = [
    "zigzag_engine",
    "structure_engine",
    "bos_engine",
    "choch_engine",
    "trend_engine",
    "zones_engine",
]

REQUIRED_RESEARCH_KEYS = [
    "run_timestamp",
    "strategies",
    "all_trades_count",
    "tagged_trades_count",
]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _result(name: str, status: str, message: str, details: list | None = None) -> dict:
    return {
        "name":    name,
        "status":  status,
        "message": message,
        "details": details or [],
    }


# ---------------------------------------------------------------------------
# HC-01  Filesystem
# ---------------------------------------------------------------------------

def check_filesystem(root: str) -> dict:
    name    = "HC-01 Filesystem"
    details = []

    for d in REQUIRED_DIRS:
        path = os.path.join(root, d)
        if not os.path.isdir(path):
            details.append(f"dir missing: {d}")

    for f in REQUIRED_FILES:
        path = os.path.join(root, f)
        if not os.path.isfile(path):
            details.append(f"file missing: {f}")

    if details:
        return _result(name, STATUS_FAIL,
                       f"{len(details)} missing items", details)
    return _result(name, STATUS_PASS, "All required dirs and files present")


# ---------------------------------------------------------------------------
# HC-02  Config Validity
# ---------------------------------------------------------------------------

def check_config(cfg: Any) -> dict:
    name    = "HC-02 Config Validity"
    details = []

    for attr in REQUIRED_CONFIG_ATTRS:
        if not hasattr(cfg, attr):
            details.append(f"missing attr: {attr}")

    if details:
        return _result(name, STATUS_FAIL,
                       f"{len(details)} required config attrs missing", details)

    scan = getattr(cfg, "SCAN_SYMBOLS", None)
    if not isinstance(scan, list):
        details.append("SCAN_SYMBOLS must be a list")
    elif len(scan) == 0:
        details.append("SCAN_SYMBOLS is empty — no symbols to scan")

    default_lot = getattr(cfg, "DEFAULT_LOT", None)
    max_lot     = getattr(cfg, "MAX_LOT",     None)
    if default_lot is not None and default_lot <= 0:
        details.append(f"DEFAULT_LOT must be > 0, got {default_lot}")
    if max_lot is not None and max_lot <= 0:
        details.append(f"MAX_LOT must be > 0, got {max_lot}")
    if default_lot is not None and max_lot is not None and default_lot > max_lot:
        details.append(f"DEFAULT_LOT ({default_lot}) > MAX_LOT ({max_lot})")

    min_rr = getattr(cfg, "MIN_RR", None)
    if min_rr is not None and min_rr <= 0:
        details.append(f"MIN_RR must be > 0, got {min_rr}")

    net_min_rr = getattr(cfg, "NET_MIN_RR", None)
    if net_min_rr is not None and net_min_rr <= 0:
        details.append(f"NET_MIN_RR must be > 0, got {net_min_rr}")

    balance = getattr(cfg, "ACCOUNT_BALANCE", None)
    if balance is not None and balance <= 0:
        details.append(f"ACCOUNT_BALANCE must be > 0, got {balance}")

    confidence = getattr(cfg, "MIN_CONFIDENCE", None)
    if confidence is not None and (confidence < 0 or confidence > 100):
        details.append(f"MIN_CONFIDENCE must be 0-100, got {confidence}")

    risk = getattr(cfg, "MAX_RISK_PERCENT", None)
    if risk is not None and (risk <= 0 or risk > 1.0):
        details.append(f"MAX_RISK_PERCENT must be (0, 1.0], got {risk}")

    if details:
        return _result(name, STATUS_FAIL,
                       f"{len(details)} config validation failures", details)
    return _result(name, STATUS_PASS, "Config valid")


# ---------------------------------------------------------------------------
# HC-03  Symbol Config
# ---------------------------------------------------------------------------

def check_symbol_config(cfg: Any) -> dict:
    name    = "HC-03 Symbol Config"
    details = []

    scan        = getattr(cfg, "SCAN_SYMBOLS", []) or []
    sym_config  = getattr(cfg, "SYMBOL_CONFIG", {}) or {}

    if not scan:
        return _result(name, STATUS_PASS, "No symbols to validate (SCAN_SYMBOLS empty)")

    for sym in scan:
        if sym not in sym_config:
            details.append(f"{sym}: missing from SYMBOL_CONFIG")
            continue
        entry = sym_config[sym]
        for key in REQUIRED_SYMBOL_KEYS:
            if key not in entry:
                details.append(f"{sym}: missing key '{key}'")
        pip = entry.get("pip_size")
        if pip is not None and pip <= 0:
            details.append(f"{sym}: pip_size must be > 0, got {pip}")
        digits = entry.get("digits")
        if digits is not None and digits < 0:
            details.append(f"{sym}: digits must be >= 0, got {digits}")

    if details:
        return _result(name, STATUS_FAIL,
                       f"{len(details)} symbol config issues", details)
    return _result(name, STATUS_PASS,
                   f"Symbol config valid for {len(scan)} symbols")


# ---------------------------------------------------------------------------
# HC-04  Strategy Loading
# ---------------------------------------------------------------------------

def check_strategies(root: str) -> dict:
    name    = "HC-04 Strategy Loading"
    details = []

    scalping_dir = os.path.join(root, "strategies", "scalping")
    swing_dir    = os.path.join(root, "strategies", "swing")

    if root not in sys.path:
        sys.path.insert(0, root)

    loaded = 0
    for code, (kind, modname) in STRATEGY_MAP.items():
        folder  = scalping_dir if kind == "scalping" else swing_dir
        mod_key = f"strategies.{kind}.{modname}"
        try:
            mod = sys.modules.get(mod_key)
            if mod is None:
                fpath = os.path.join(folder, f"{modname}.py")
                import importlib.util
                spec   = importlib.util.spec_from_file_location(modname, fpath)
                mod    = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                sys.modules[mod_key] = mod
            check_fn = getattr(mod, "check", None)
            if not callable(check_fn):
                details.append(f"{modname}: 'check' is not callable (got {type(check_fn).__name__})")
            else:
                loaded += 1
        except Exception as e:
            details.append(f"{modname}: import error — {e}")

    if details:
        return _result(name, STATUS_FAIL,
                       f"{loaded}/{len(STRATEGY_MAP)} strategies loaded OK",
                       details)
    return _result(name, STATUS_PASS,
                   f"All {loaded} strategies loaded with callable check()")


# ---------------------------------------------------------------------------
# HC-05  Engine Loading
# ---------------------------------------------------------------------------

def check_engines(root: str) -> dict:
    name       = "HC-05 Engine Loading"
    details    = []
    engine_dir = os.path.join(root, "engines")

    if engine_dir not in sys.path:
        sys.path.insert(0, engine_dir)

    loaded = 0
    for eng in ENGINE_NAMES:
        full_name = f"engines.{eng}"
        try:
            importlib.import_module(full_name)
            loaded += 1
        except Exception as e:
            details.append(f"{eng}: import error — {e}")

    if details:
        return _result(name, STATUS_FAIL,
                       f"{loaded}/{len(ENGINE_NAMES)} engines loaded OK",
                       details)
    return _result(name, STATUS_PASS,
                   f"All {loaded} engines loaded without error")


# ---------------------------------------------------------------------------
# HC-06  DB Existence
# ---------------------------------------------------------------------------

def check_db_exists(db_path: str) -> dict:
    name = "HC-06 DB Existence"

    if not os.path.isfile(db_path):
        return _result(name, STATUS_FAIL,
                       f"Database not found: {db_path}")

    size_bytes = os.path.getsize(db_path)
    if size_bytes == 0:
        return _result(name, STATUS_FAIL,
                       f"Database file is empty: {db_path}")

    try:
        conn = sqlite3.connect(db_path)
        conn.execute("SELECT name FROM sqlite_master LIMIT 1")
        conn.close()
    except Exception as e:
        return _result(name, STATUS_FAIL,
                       f"Database not readable: {e}")

    size_kb = size_bytes / 1024
    return _result(name, STATUS_PASS,
                   f"Database exists and readable ({size_kb:.1f} KB)")


# ---------------------------------------------------------------------------
# HC-07  Database Schema
# ---------------------------------------------------------------------------

def check_db_schema(db_path: str) -> dict:
    name    = "HC-07 Database Schema"
    details = []

    try:
        conn   = sqlite3.connect(db_path)
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()]

        if "ohlcv" not in tables:
            conn.close()
            return _result(name, STATUS_FAIL,
                           "ohlcv table not found in database")

        columns = [r[1].lower() for r in conn.execute(
            "PRAGMA table_info(ohlcv)"
        ).fetchall()]
        conn.close()

        for col in REQUIRED_OHLCV_COLUMNS:
            if col not in columns:
                details.append(f"column missing: {col}")

    except Exception as e:
        return _result(name, STATUS_FAIL, f"Schema check failed: {e}")

    if details:
        return _result(name, STATUS_FAIL,
                       f"{len(details)} required columns missing from ohlcv",
                       details)
    return _result(name, STATUS_PASS,
                   f"ohlcv table present with all {len(REQUIRED_OHLCV_COLUMNS)} required columns")


# ---------------------------------------------------------------------------
# HC-08  Data Sufficiency
# ---------------------------------------------------------------------------

def check_data_sufficiency(db_path: str, cfg: Any) -> dict:
    name    = "HC-08 Data Sufficiency"
    details = []

    scan     = list(getattr(cfg, "SCAN_SYMBOLS", []) or [])
    disabled = set(getattr(cfg, "DISABLED_SYMBOLS", set()) or set())
    active   = [s for s in scan if s not in disabled]

    if not active:
        return _result(name, STATUS_WARN,
                       "No active symbols to check (SCAN_SYMBOLS empty or all disabled)")

    any_fail = False
    any_warn = False

    try:
        conn = sqlite3.connect(db_path)
        for sym in active:
            rows = conn.execute(
                "SELECT timeframe, COUNT(*) as cnt FROM ohlcv "
                "WHERE symbol=? GROUP BY timeframe",
                (sym,)
            ).fetchall()
            if not rows:
                details.append(f"{sym}: no data in DB")
                any_fail = True
                continue
            tf_counts = {r[0]: r[1] for r in rows}
            for tf, cnt in tf_counts.items():
                if cnt < MIN_BARS:
                    details.append(f"{sym} {tf}: only {cnt} bars (min {MIN_BARS})")
                    any_warn = True
        conn.close()
    except Exception as e:
        return _result(name, STATUS_FAIL, f"DB query error: {e}")

    if any_fail:
        return _result(name, STATUS_FAIL,
                       "Some symbols have no data", details)
    if any_warn:
        return _result(name, STATUS_WARN,
                       f"Some (symbol, TF) slots below MIN_BARS={MIN_BARS}", details)
    return _result(name, STATUS_PASS,
                   f"All {len(active)} symbols have >= {MIN_BARS} bars per TF")


# ---------------------------------------------------------------------------
# HC-09  Data Integrity
# ---------------------------------------------------------------------------

def check_data_integrity(db_path: str) -> dict:
    name    = "HC-09 Data Integrity"
    details = []

    try:
        conn = sqlite3.connect(db_path)
        rows = conn.execute(
            "SELECT symbol, timeframe, ts, open, high, low, close "
            f"FROM ohlcv ORDER BY RANDOM() LIMIT {SAMPLE_ROWS}"
        ).fetchall()
        conn.close()
    except Exception as e:
        return _result(name, STATUS_FAIL, f"DB query error: {e}")

    for sym, tf, ts, o, h, l, c in rows:
        if len(details) >= 10:
            break

        # SQLite stores NaN as NULL (it cannot store IEEE NaN).
        # Check each column individually to produce a meaningful message.
        col_vals = [("open", o), ("high", h), ("low", l), ("close", c)]

        # NULL / None check — report as NaN (SQLite NULL = missing/NaN)
        null_cols = [name_c for name_c, v in col_vals if v is None]
        if null_cols:
            details.append(
                f"{sym} {tf} ts={ts}: NaN/NULL in {null_cols}"
            )
            continue

        # Convert to float
        try:
            o, h, l, c = float(o), float(h), float(l), float(c)
        except (TypeError, ValueError):
            details.append(f"{sym} {tf} ts={ts}: non-numeric price")
            continue

        if any(math.isnan(v) for v in (o, h, l, c)):
            which = [n for n, v in [("open", o), ("high", h), ("low", l), ("close", c)]
                     if math.isnan(v)]
            details.append(f"{sym} {tf} ts={ts}: NaN in {which}")
            continue
        if any(math.isinf(v) for v in (o, h, l, c)):
            which = [n for n, v in [("open", o), ("high", h), ("low", l), ("close", c)]
                     if math.isinf(v)]
            details.append(f"{sym} {tf} ts={ts}: Inf in {which}")
            continue
        if any(v < 0 for v in (o, h, l, c)):
            which = [n for n, v in [("open", o), ("high", h), ("low", l), ("close", c)]
                     if v < 0]
            details.append(f"{sym} {tf} ts={ts}: negative price in {which}")
            continue
        if h < l:
            details.append(f"{sym} {tf} ts={ts}: inverted candle high={h} < low={l}")
            continue
        if o > h:
            details.append(f"{sym} {tf} ts={ts}: open={o} above high={h}")
            continue
        if c < l:
            details.append(f"{sym} {tf} ts={ts}: close={c} below low={l}")
            continue

    if details:
        return _result(name, STATUS_FAIL,
                       f"{len(details)} integrity violations in sample", details)
    return _result(name, STATUS_PASS,
                   f"Sample of {len(rows)} rows passed OHLCV sanity checks")


# ---------------------------------------------------------------------------
# HC-10  Timestamp Monotonicity
# ---------------------------------------------------------------------------

def check_timestamp_monotonicity(db_path: str) -> dict:
    name    = "HC-10 Timestamp Monotonicity"
    details = []

    try:
        conn = sqlite3.connect(db_path)
        pairs = conn.execute(
            "SELECT DISTINCT symbol, timeframe FROM ohlcv"
        ).fetchall()

        for sym, tf in pairs:
            if len(details) >= 10:
                break
            rows = conn.execute(
                "SELECT ts FROM ohlcv WHERE symbol=? AND timeframe=? ORDER BY ts",
                (sym, tf)
            ).fetchall()
            timestamps = [r[0] for r in rows]
            prev = None
            for ts in timestamps:
                if prev is not None and ts <= prev:
                    if ts == prev:
                        details.append(
                            f"{sym} {tf}: duplicate timestamp ts={ts}"
                        )
                    else:
                        details.append(
                            f"{sym} {tf}: reversed timestamp ts={ts} after ts={prev}"
                        )
                    break
                prev = ts

        conn.close()
    except Exception as e:
        return _result(name, STATUS_FAIL, f"DB query error: {e}")

    if details:
        return _result(name, STATUS_FAIL,
                       "Timestamp monotonicity violations found", details)
    return _result(name, STATUS_PASS,
                   "All (symbol, TF) slots have strictly increasing timestamps")


# ---------------------------------------------------------------------------
# HC-11  Research Output
# ---------------------------------------------------------------------------

def check_research_output(root_or_path: str) -> dict:
    name = "HC-11 Research Output"

    if os.path.isdir(root_or_path):
        fpath = os.path.join(root_or_path, "research_output.json")
    else:
        fpath = root_or_path

    if not os.path.isfile(fpath):
        return _result(name, STATUS_SKIP,
                       "research_output.json not found — skipping")

    try:
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return _result(name, STATUS_FAIL, f"Invalid JSON: {e}")
    except Exception as e:
        return _result(name, STATUS_FAIL, f"Cannot read file: {e}")

    # Top-level must be an object (dict), not an array or scalar
    if not isinstance(data, dict):
        return _result(name, STATUS_FAIL,
                       "research_output.json must be a JSON object, not an array or scalar")

    details = []

    # Required keys
    for key in REQUIRED_RESEARCH_KEYS:
        if key not in data:
            details.append(f"missing top-level key: {key}")

    # Extra type/value validation (only if keys are present)
    if "strategies" in data:
        strats = data["strategies"]
        if not isinstance(strats, (dict, list)):
            details.append(
                f"strategies must be a dict or list, got {type(strats).__name__}"
            )

    if "all_trades_count" in data:
        atc = data["all_trades_count"]
        if not isinstance(atc, int) or atc < 0:
            details.append(
                f"all_trades_count must be a non-negative int, got {atc!r}"
            )

    if "tagged_trades_count" in data:
        ttc = data["tagged_trades_count"]
        if not isinstance(ttc, int):
            details.append(
                f"tagged_trades_count must be an int, got {type(ttc).__name__}"
            )

    if details:
        return _result(name, STATUS_FAIL,
                       "research_output.json schema invalid", details)
    return _result(name, STATUS_PASS,
                   "research_output.json schema valid")


# ---------------------------------------------------------------------------
# run_all
# ---------------------------------------------------------------------------

def run_all(root: str = None, db_path: str = None, cfg: Any = None) -> dict:
    """Run all 11 health checks. Returns summary dict with 'checks' key."""
    if root is None:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if db_path is None:
        db_path = os.path.join(root, "data", "market_data.db")

    if root not in sys.path:
        sys.path.insert(0, root)

    # Load config if not injected
    if cfg is None:
        try:
            import importlib as _il
            _cfg_mod = _il.import_module("config")
            cfg = _cfg_mod
        except Exception:
            cfg = None

    checks = []

    # HC-01
    checks.append(check_filesystem(root))

    # HC-02 + HC-03
    if cfg is not None:
        checks.append(check_config(cfg))
        checks.append(check_symbol_config(cfg))
    else:
        checks.append(_result("HC-02 Config Validity", STATUS_FAIL,
                               "config.py could not be imported"))
        checks.append(_result("HC-03 Symbol Config", STATUS_FAIL,
                               "config.py could not be imported — skipping symbol check"))

    # HC-04 + HC-05
    checks.append(check_strategies(root))
    checks.append(check_engines(root))

    # HC-06 — DB existence; determine if we can proceed with DB checks
    hc06 = check_db_exists(db_path)
    checks.append(hc06)
    db_ok = (hc06["status"] == STATUS_PASS)

    # HC-07 — skip if DB not available
    if db_ok:
        checks.append(check_db_schema(db_path))
    else:
        checks.append(_result("HC-07 Database Schema", STATUS_SKIP,
                               f"Skipped — database not available"))

    # HC-08
    if cfg is not None and db_ok:
        checks.append(check_data_sufficiency(db_path, cfg))
    elif not db_ok:
        checks.append(_result("HC-08 Data Sufficiency", STATUS_SKIP,
                               "Skipped — database not available"))
    else:
        checks.append(_result("HC-08 Data Sufficiency", STATUS_FAIL,
                               "config unavailable — cannot determine active symbols"))

    # HC-09 — skip if DB not available
    if db_ok:
        checks.append(check_data_integrity(db_path))
    else:
        checks.append(_result("HC-09 Data Integrity", STATUS_SKIP,
                               "Skipped — database not available"))

    # HC-10 — skip if DB not available
    if db_ok:
        checks.append(check_timestamp_monotonicity(db_path))
    else:
        checks.append(_result("HC-10 Timestamp Monotonicity", STATUS_SKIP,
                               "Skipped — database not available"))

    # HC-11
    checks.append(check_research_output(root))

    n_pass = sum(1 for r in checks if r["status"] == STATUS_PASS)
    n_warn = sum(1 for r in checks if r["status"] == STATUS_WARN)
    n_fail = sum(1 for r in checks if r["status"] == STATUS_FAIL)
    n_skip = sum(1 for r in checks if r["status"] == STATUS_SKIP)
    passed = n_fail == 0

    if passed:
        summary = f"OK — {n_pass} PASS, {n_warn} WARN, {n_skip} SKIP"
    else:
        summary = f"FAILED — {n_fail} FAIL, {n_pass} PASS, {n_warn} WARN, {n_skip} SKIP"

    return {
        "passed":  passed,
        "checks":  checks,
        "summary": summary,
        "counts":  {"pass": n_pass, "warn": n_warn, "fail": n_fail, "skip": n_skip},
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="STRUCT.ai system health check"
    )
    parser.add_argument("--db",    default=None, help="Path to market_data.db")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-check output")
    args = parser.parse_args(argv)

    root    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    db_path = args.db or os.path.join(root, "data", "market_data.db")

    report = run_all(root, db_path)

    if not args.quiet:
        for r in report["checks"]:
            status  = r["status"]
            chk_name = r["name"]
            message = r["message"]
            print(f"  [{status:<4}] {chk_name}: {message}")
            for d in r.get("details", []):
                print(f"           • {d}")
        print()
        print(report["summary"])

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
