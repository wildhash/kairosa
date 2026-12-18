"""Tests for the developer patch round prompt and window handling."""
from __future__ import annotations

import json

from kairosa.patcher import TEST_WINDOW, TRAIN_WINDOW, _window_request, build_patch_prompt
from kairosa.spec import StrategySpec


def _spec() -> StrategySpec:
    return StrategySpec.model_validate(
        {
            "universe": ["SPY", "QQQ"],
            "signal": {"type": "momentum", "parameters": {"lookback": 30, "buy_threshold": 0.0, "sell_threshold": -0.1}},
            "exit": {"stop_loss_pct": None, "take_profit_pct": None},
            "position_size": {"fraction": 0.5, "max_positions": 2},
            "max_drawdown_limit": 0.45,
        }
    )


def test_windows_split_2015_2024_at_2022():
    assert TRAIN_WINDOW == {"start": "2015-01-01", "end": "2021-12-31"}
    assert TEST_WINDOW == {"start": "2022-01-01", "end": "2024-12-31"}


def test_patch_prompt_never_mentions_the_holdout_window():
    train_result = {
        "stats": {"cagr": 0.1, "sharpe": 0.8, "max_drawdown": 0.15, "total_return": 0.9},
        "benchmarks": {"buy_hold": {"symbol": "SPY", "stats": {"cagr": 0.09, "sharpe": 0.7,
                                                               "max_drawdown": 0.2, "total_return": 0.8}}},
        "verdict": {"survived": True, "reasons": []},
    }
    messages = build_patch_prompt(_spec(), train_result, ["SPY", "QQQ", "TLT"])
    text = json.dumps(messages)
    assert "2015-01-01" in text and "2021-12-31" in text
    assert "2022-01-01" not in text and "2024-12-31" not in text


def test_window_request_only_changes_dates():
    base = {"start": "2015-01-01", "end": "2024-12-31", "fee_percent": 0.001, "universe": ["SPY"],
            "reference_symbol": "SPY", "parameters": {"spec": {"x": 1}}}
    req = _window_request(base, TEST_WINDOW)
    assert req["start"] == "2022-01-01" and req["end"] == "2024-12-31"
    assert req["fee_percent"] == base["fee_percent"]
    assert req["reference_symbol"] == "SPY"
    assert base["start"] == "2015-01-01"  # base not mutated
