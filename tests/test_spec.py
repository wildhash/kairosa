"""Tests for the strategy spec validator (kairosa.spec) and its template."""
from __future__ import annotations

import copy

import pytest
from pydantic import ValidationError

from kairosa.check import check_strategy_source
from kairosa.spec import SIGNAL_TYPES, StrategySpec
from kairosa.template import render_buy_and_hold, render_strategy


def base_spec() -> dict:
    return {
        "universe": ["SPY"],
        "signal": {"type": "ma_cross", "parameters": {"fast": 20, "slow": 50}},
        "exit": {"stop_loss_pct": 0.08, "take_profit_pct": None},
        "position_size": {"fraction": 0.9, "max_positions": 1},
        "max_drawdown_limit": 0.2,
    }


VALID_SIGNALS = [
    {"type": "ma_cross", "parameters": {"fast": 10, "slow": 30}},
    {"type": "rsi_threshold", "parameters": {"period": 14, "buy_below": 30, "sell_above": 70}},
    {"type": "momentum", "parameters": {"lookback": 60, "buy_threshold": 0.02, "sell_threshold": -0.02}},
    {"type": "breakout", "parameters": {"lookback": 20, "exit_lookback": 10}},
]


def make_spec(**overrides) -> dict:
    spec = base_spec()
    spec.update(overrides)
    return spec


# ------------------------------------------------------------------ valid
@pytest.mark.parametrize("signal", VALID_SIGNALS, ids=[s["type"] for s in VALID_SIGNALS])
def test_each_signal_type_validates_and_renders(signal):
    spec = StrategySpec.model_validate(make_spec(signal=signal))
    assert spec.signal.type in SIGNAL_TYPES
    code = render_strategy(spec)
    result = check_strategy_source(code)
    assert result.ok, result.violations


def test_universe_is_uppercased_and_deduplicated():
    spec = StrategySpec.model_validate(make_spec(universe=["spy", "SPY", "qqq"]))
    assert spec.universe == ["SPY", "QQQ"]


def test_exit_fields_are_optional():
    spec = StrategySpec.model_validate(make_spec(exit={}))
    assert spec.exit.stop_loss_pct is None
    assert spec.exit.take_profit_pct is None


def test_max_positions_may_equal_universe_size():
    spec = StrategySpec.model_validate(
        make_spec(universe=["SPY", "QQQ", "TLT"], position_size={"fraction": 0.3, "max_positions": 3})
    )
    assert spec.position_size.max_positions == 3


def test_describe_mentions_signal_and_universe():
    spec = StrategySpec.model_validate(base_spec())
    text = spec.describe()
    assert "ma_cross" in text and "SPY" in text


def test_model_validate_json_accepts_json_text():
    import json

    spec = StrategySpec.model_validate_json(json.dumps(base_spec()))
    assert spec.universe == ["SPY"]


# ---------------------------------------------------------------- invalid
def test_rejects_unknown_signal_type():
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(signal={"type": "magic", "parameters": {}}))


def test_rejects_extra_top_level_key():
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(leverage=3))


def test_rejects_extra_signal_parameter_key():
    bad = make_spec(signal={"type": "ma_cross", "parameters": {"fast": 10, "slow": 30, "leak": 1}})
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(bad)


def test_rejects_empty_universe():
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(universe=[]))


def test_rejects_too_many_symbols():
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(universe=["SPY", "QQQ", "TLT", "IWM", "DIA", "VTI"]))


@pytest.mark.parametrize("symbol", ["", "spy; import os", "1234", "TOOLONGSYMBOL", "SP Y"])
def test_rejects_invalid_ticker_symbol(symbol):
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(universe=[symbol]))


def test_rejects_ma_cross_fast_not_below_slow():
    bad = make_spec(signal={"type": "ma_cross", "parameters": {"fast": 50, "slow": 50}})
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(bad)


def test_rejects_ma_cross_out_of_range():
    bad = make_spec(signal={"type": "ma_cross", "parameters": {"fast": 1, "slow": 300}})
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(bad)


def test_rejects_rsi_thresholds_out_of_order():
    bad = make_spec(signal={"type": "rsi_threshold", "parameters": {"period": 14, "buy_below": 70, "sell_above": 30}})
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(bad)


def test_rejects_momentum_thresholds_out_of_order():
    bad = make_spec(signal={"type": "momentum", "parameters": {"lookback": 20, "buy_threshold": 0.0, "sell_threshold": 0.1}})
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(bad)


def test_rejects_breakout_exit_lookback_above_lookback():
    bad = make_spec(signal={"type": "breakout", "parameters": {"lookback": 10, "exit_lookback": 20}})
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(bad)


@pytest.mark.parametrize("fraction", [0, -0.1, 1.01])
def test_rejects_position_fraction_out_of_range(fraction):
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(position_size={"fraction": fraction, "max_positions": 1}))


def test_rejects_max_positions_above_universe_size():
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(universe=["SPY"], position_size={"fraction": 0.5, "max_positions": 2}))


@pytest.mark.parametrize("limit", [0, -0.1, 1.0, 1.5])
def test_rejects_max_drawdown_limit_out_of_range(limit):
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(max_drawdown_limit=limit))


@pytest.mark.parametrize("exit_cfg", [{"stop_loss_pct": 0}, {"stop_loss_pct": 0.9}, {"take_profit_pct": 0}, {"take_profit_pct": 3.0}])
def test_rejects_exit_values_out_of_range(exit_cfg):
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(make_spec(exit=exit_cfg))


def test_rejects_missing_required_field():
    spec = base_spec()
    del spec["position_size"]
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(spec)


def test_rejects_wrong_types():
    bad = copy.deepcopy(base_spec())
    bad["signal"]["parameters"]["fast"] = "twenty"
    with pytest.raises(ValidationError):
        StrategySpec.model_validate(bad)


# --------------------------------------------------------------- template
def test_rendered_template_embeds_valid_python_spec():
    spec = StrategySpec.model_validate(base_spec())
    code = render_strategy(spec)
    assert "class Strategy(Strategy)" in code
    assert "None" in code  # nulls rendered as Python None, not JSON null
    assert "null" not in code
    assert check_strategy_source(code).ok


def test_buy_and_hold_template_passes_check():
    code = render_buy_and_hold("SPY")
    assert check_strategy_source(code).ok
