"""Proves the graceful-first-run behavior a fresh-clone user hits.

These tests deliberately DELETE the hermetic credentials seeded in conftest so
they simulate an empty .env, then assert:
  - dry-run builds a Config with NO credentials at all;
  - paper / testnet without the required key raise a CLEAN ValueError message;
  - main() converts that into a clean exit (SystemExit), never a raw traceback.
"""

import sys

import pytest

_CRED_VARS = ["DASHSCOPE_API_KEY", "BINANCE_TESTNET_API_KEY", "BINANCE_TESTNET_SECRET"]


def _strip_creds(monkeypatch):
    for var in _CRED_VARS:
        monkeypatch.delenv(var, raising=False)


def test_dry_run_config_needs_no_credentials(monkeypatch):
    from config import Config

    _strip_creds(monkeypatch)
    monkeypatch.setenv("TRADING_MODE", "dry-run")

    cfg = Config()  # must NOT raise
    assert cfg.trading_mode == "dry-run"
    assert cfg.dashscope_api_key == ""
    assert cfg.api_key == "" and cfg.secret == ""


def test_paper_without_dashscope_raises_clean_message(monkeypatch):
    from config import Config

    _strip_creds(monkeypatch)
    monkeypatch.setenv("TRADING_MODE", "paper")

    with pytest.raises(ValueError) as exc:
        Config()
    msg = str(exc.value)
    assert "DASHSCOPE_API_KEY" in msg
    assert "paper" in msg


def test_testnet_without_keys_raises_clean_message(monkeypatch):
    from config import Config

    _strip_creds(monkeypatch)
    monkeypatch.setenv("TRADING_MODE", "testnet")

    with pytest.raises(ValueError) as exc:
        Config()
    # Binance keys are validated first in testnet — a clean, specific message.
    assert "BINANCE_TESTNET" in str(exc.value)


def test_main_paper_without_key_exits_cleanly_not_traceback(monkeypatch, tmp_path):
    """main() must catch the config error and sys.exit(1), not propagate a trace."""
    import main as main_mod
    from loguru import logger

    _strip_creds(monkeypatch)
    monkeypatch.setenv("TRADING_MODE", "paper")
    monkeypatch.setattr(sys, "argv", ["main.py", "--once"])
    monkeypatch.chdir(tmp_path)  # keep records/ + log files inside the tmp dir

    try:
        with pytest.raises(SystemExit) as exc:
            main_mod.main()
        assert exc.value.code == 1
    finally:
        # main() reconfigures the global loguru sink (file handler into tmp_path);
        # drop it so it doesn't write into a deleted dir during later tests.
        logger.remove()
