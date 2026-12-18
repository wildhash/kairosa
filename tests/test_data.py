"""Tests for bundled data loading, fetch-data, and an offline backtest.

All data used here is SYNTHETIC (kairosa/synthetic, see its README),
never real market data.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd
import pytest

import kairosa
from kairosa import data as kdata
from kairosa.backtest import run_backtest_subprocess
from kairosa.spec import StrategySpec
from kairosa.template import render_strategy

SYNTHETIC_DIR = Path(kairosa.__file__).resolve().parent / "synthetic"


@pytest.fixture()
def synthetic_data_dir(monkeypatch):
    monkeypatch.setenv("KAIROSA_DATA_DIR", str(SYNTHETIC_DIR))
    return SYNTHETIC_DIR


def test_available_symbols_reads_synthetic_fixture(synthetic_data_dir):
    assert kdata.available_bundled_symbols() == ["QQQ", "SPY", "TLT"]


def test_load_bundled_frame_reads_synthetic_fixture(synthetic_data_dir):
    df = kdata.load_bundled_frame("spy")
    assert list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert len(df) == 262
    assert str(df.index.min().date()) == "2020-01-01"
    assert str(df.index.max().date()) == "2020-12-31"


def test_missing_symbol_mentions_fetch_data(synthetic_data_dir):
    with pytest.raises(FileNotFoundError, match="fetch-data"):
        kdata.load_bundled_frame("AAPL")


def test_fetch_data_writes_csvs_with_mocked_download(monkeypatch, tmp_path):
    def fake_download(symbol, start, end_inclusive):
        idx = pd.bdate_range("2021-01-04", periods=5)
        return pd.DataFrame(
            {
                "open": [1.0, 2.0, 3.0, 4.0, 5.0],
                "high": [1.5, 2.5, 3.5, 4.5, 5.5],
                "low": [0.5, 1.5, 2.5, 3.5, 4.5],
                "close": [1.2, 2.2, 3.2, 4.2, 5.2],
                "volume": [100] * 5,
            },
            index=pd.Index(idx, name="date"),
        )

    monkeypatch.setattr(kdata, "_download_yahoo", fake_download)
    written = kdata.fetch_data(["spy", "qqq"], start="2021-01-01", end="2021-01-10", out_dir=tmp_path)
    assert [w["symbol"] for w in written] == ["SPY", "QQQ"]
    assert written[0]["rows"] == 5
    assert (tmp_path / "SPY.csv").exists() and (tmp_path / "QQQ.csv").exists()
    monkeypatch.setenv("KAIROSA_DATA_DIR", str(tmp_path))
    loaded = kdata.load_bundled_frame("SPY")
    assert len(loaded) == 5


def test_offline_bundled_backtest_runs_on_synthetic_data(synthetic_data_dir, tmp_path):
    spec = StrategySpec.model_validate(
        {
            "universe": ["SPY"],
            "signal": {"type": "ma_cross", "parameters": {"fast": 5, "slow": 10}},
            "exit": {"stop_loss_pct": None, "take_profit_pct": None},
            "position_size": {"fraction": 0.95, "max_positions": 1},
            "max_drawdown_limit": 0.9,
        }
    )
    strategy_path = tmp_path / "strategy.py"
    strategy_path.write_text(render_strategy(spec), encoding="utf-8")
    request = {
        "start": "2020-01-01",
        "end": "2020-12-31",
        "budget": 100000.0,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled",
        "universe": ["SPY"],
        "reference_symbol": "SPY",
    }
    outcome = run_backtest_subprocess(strategy_path, request, tmp_path, timeout_s=300)
    assert outcome.ok, outcome.error
    assert outcome.stats["total_return"] is not None
    assert outcome.benchmarks["buy_hold"]["symbol"] == "SPY"
    assert outcome.benchmarks["buy_hold"]["stats"]["total_return"] is not None
    assert outcome.benchmarks["cash"]["stats"]["total_return"] == 0.0


def test_bundled_backtest_rejects_symbol_missing_from_data(synthetic_data_dir, tmp_path):
    spec = StrategySpec.model_validate(
        {
            "universe": ["AAPL"],
            "signal": {"type": "ma_cross", "parameters": {"fast": 5, "slow": 10}},
            "exit": {},
            "position_size": {"fraction": 0.5, "max_positions": 1},
            "max_drawdown_limit": 0.5,
        }
    )
    strategy_path = tmp_path / "strategy.py"
    strategy_path.write_text(render_strategy(spec), encoding="utf-8")
    request = {
        "start": "2020-01-01",
        "end": "2020-12-31",
        "budget": 100000.0,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled",
        "universe": ["AAPL"],
        "reference_symbol": "SPY",
    }
    outcome = run_backtest_subprocess(strategy_path, request, tmp_path, timeout_s=300)
    assert not outcome.ok
    assert "not in bundled data" in (outcome.error or "")
