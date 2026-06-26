"""Pytest configuration — add project root to sys.path and set hermetic env.

The suite must never depend on a real .env or live API keys. We seed safe dummy
credentials so config construction works regardless of the environment. Tests
that exercise the *missing key* behavior delete these explicitly via monkeypatch.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

os.environ.setdefault("DASHSCOPE_API_KEY", "test-dashscope-key")
os.environ.setdefault("BINANCE_TESTNET_API_KEY", "test-key")
os.environ.setdefault("BINANCE_TESTNET_SECRET", "test-secret")
