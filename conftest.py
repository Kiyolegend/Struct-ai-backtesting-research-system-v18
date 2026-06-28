"""
conftest.py — pytest root configuration
Adds the project root to sys.path so all test modules can import
backtest_engine, config, engines.*, strategies.*, scripts.* etc.
"""
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
ENGINES_DIR = os.path.join(ROOT, "engines")

for path in (ROOT, ENGINES_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)
