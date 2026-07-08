"""Tests for scripts/rebuild_portfolio.py — legacy CSV replay math + CLI guards."""

import importlib.util
import sys
from decimal import Decimal
from pathlib import Path

import pytest

from core.portfolio import Portfolio

_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "rebuild_portfolio.py"
_spec = importlib.util.spec_from_file_location("rebuild_portfolio", _SCRIPT)
rb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rb)

_HEADER = ",".join(rb.LEGACY_CSV_FIELDS)


def _legacy_csv(tmp_path, rows):
    path = tmp_path / "legacy.csv"
    path.write_text(_HEADER + "\n" + "\n".join(rows) + "\n", encoding="utf-8")
    return path


# ts,mode,symbol,side,quantity,price,conf,reasoning,filter_passed,reasons,order_id
_ROWS = [
    '2026-05-27T08:00:00+00:00,testnet,BTC/USDT,HOLD,0.0,70000,0.5,hold,False,LLM signal is HOLD,',
    '2026-05-27T09:00:00+00:00,testnet,BTC/USDT,SELL,0.002,70000,0.75,bearish,True,,111',
    '2026-05-27T10:00:00+00:00,testnet,BTC/USDT,BUY,0.001,60000,0.6,oversold,False,MACD negative,',
    '2026-05-27T11:00:00+00:00,testnet,BTC/USDT,BUY,0.001,60000,0.8,reversal,True,,222',
]


def test_replay_matches_hand_computed(tmp_path):
    csv_path = _legacy_csv(tmp_path, _ROWS)
    portfolio, applied, skipped = rb.replay(csv_path, "1000", "0.01")
    # SELL 0.002@70000 → +140 ; BUY 0.001@60000 → -60
    assert portfolio.usdt == Decimal("1080")
    assert portfolio.btc == Decimal("0.009")
    assert applied == 2
    assert skipped == 2                       # HOLD + blocked BUY ignored


def test_replay_overdraw_exits_with_guidance(tmp_path, capsys):
    csv_path = _legacy_csv(tmp_path, _ROWS)
    with pytest.raises(SystemExit) as exc:
        rb.replay(csv_path, "1000", "0")      # all-SELL start from 0 BTC overdraws
    assert exc.value.code == 1
    assert "--start-usdt/--start-btc" in capsys.readouterr().err


def test_replay_rejects_wrong_header(tmp_path, capsys):
    path = tmp_path / "wrong.csv"
    path.write_text("foo,bar\n1,2\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        rb.replay(path, "1000", "0")
    assert "legacy 11-column header" in capsys.readouterr().err


def test_main_write_and_refuse_overwrite(tmp_path, monkeypatch):
    csv_path = _legacy_csv(tmp_path, _ROWS)
    out = tmp_path / "portfolio.json"
    argv = [
        "rebuild_portfolio.py", "--csv", str(csv_path),
        "--start-usdt", "1000", "--start-btc", "0.01",
        "--write", "--out", str(out),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    rb.main()
    loaded = Portfolio.load(out)
    assert loaded.usdt == Decimal("1080")
    assert loaded.btc == Decimal("0.009")

    # Second run without --force must refuse to clobber.
    with pytest.raises(SystemExit) as exc:
        rb.main()
    assert exc.value.code == 1
