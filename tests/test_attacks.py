"""Tests for attack change validation and verdicts."""
from __future__ import annotations

import pytest

from kairosa.attacks import build_attack_request, evaluate_attack, validate_change
from kairosa.spec import StrategySpec


@pytest.fixture()
def spec() -> StrategySpec:
    return StrategySpec.model_validate(
        {
            "universe": ["SPY"],
            "signal": {"type": "ma_cross", "parameters": {"fast": 20, "slow": 50}},
            "exit": {"stop_loss_pct": 0.08, "take_profit_pct": None},
            "position_size": {"fraction": 0.9, "max_positions": 1},
            "max_drawdown_limit": 0.2,
        }
    )


@pytest.fixture()
def base_request() -> dict:
    return {
        "start": "2015-01-01",
        "end": "2024-12-31",
        "budget": 100_000.0,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled",
        "universe": ["SPY"],
    }


def test_params_within_20_percent_accepted(spec, base_request):
    change = validate_change("params", {"parameters": {"fast": 24, "slow": 40}}, spec, base_request, None)
    assert change.parameters == {"fast": 24, "slow": 40}


def test_params_beyond_20_percent_rejected(spec, base_request):
    with pytest.raises(ValueError, match="20%"):
        validate_change("params", {"parameters": {"fast": 25}}, spec, base_request, None)


def test_params_unknown_key_rejected(spec, base_request):
    with pytest.raises(ValueError, match="unknown signal parameter"):
        validate_change("params", {"parameters": {"lookback": 10}}, spec, base_request, None)


def test_params_must_keep_spec_valid(spec, base_request):
    with pytest.raises(Exception):
        validate_change("params", {"parameters": {"fast": 24, "slow": 40.5}}, spec, base_request, None)


def test_params_attack_overrides_spec_in_request(spec, base_request):
    change = validate_change("params", {"parameters": {"fast": 24}}, spec, base_request, None)
    request = build_attack_request("params", change, spec, base_request)
    assert request["parameters"]["spec"]["signal"]["parameters"]["fast"] == 24
    assert request["parameters"]["spec"]["signal"]["parameters"]["slow"] == 50


def test_period_attack_rejected_outside_bundled_range(spec, base_request):
    with pytest.raises(ValueError, match="bundled data"):
        validate_change(
            "period", {"start": "2010-01-01", "end": "2012-12-31"}, spec, base_request, ["SPY", "QQQ", "TLT"]
        )


def test_period_attack_too_short_rejected(spec, base_request):
    with pytest.raises(Exception):
        validate_change("period", {"start": "2020-01-01", "end": "2020-03-01"}, spec, base_request, None)


def test_universe_attack_restricted_to_bundled_symbols(spec, base_request):
    with pytest.raises(ValueError, match="bundled data"):
        validate_change("universe", {"universe": ["AAPL"]}, spec, base_request, ["SPY", "QQQ", "TLT"])
    change = validate_change("universe", {"universe": ["qqq"]}, spec, base_request, ["SPY", "QQQ", "TLT"])
    request = build_attack_request("universe", change, spec, base_request)
    assert request["universe"] == ["QQQ"]


def test_universe_attack_keeps_base_reference_symbol(spec, base_request):
    base_request["reference_symbol"] = "SPY"
    change = validate_change("universe", {"universe": ["QQQ"]}, spec, base_request, ["SPY", "QQQ", "TLT"])
    request = build_attack_request("universe", change, spec, base_request)
    assert request["universe"] == ["QQQ"]
    assert request["reference_symbol"] == "SPY"


def test_split_attack_must_be_inside_window_with_margin(spec, base_request):
    with pytest.raises(ValueError):
        validate_change("split", {"split_date": "2015-01-15"}, spec, base_request, None)
    change = validate_change("split", {"split_date": "2020-01-01"}, spec, base_request, None)
    request = build_attack_request("split", change, spec, base_request)
    assert request["start"] == "2020-01-01" and request["end"] == "2024-12-31"


def test_costs_attack_sets_fee(spec, base_request):
    change = validate_change("costs", {"fee_percent": 0.005}, spec, base_request, None)
    assert build_attack_request("costs", change, spec, base_request)["fee_percent"] == 0.005


def test_evaluate_attack_survived():
    verdict = evaluate_attack({"total_return": 0.3, "max_drawdown": 0.1}, {"total_return": 0.2}, 0.2)
    assert verdict["survived"] is True
    assert verdict["reasons"] == []


def test_evaluate_attack_trails_buy_hold():
    verdict = evaluate_attack({"total_return": 0.1, "max_drawdown": 0.1}, {"total_return": 0.2}, 0.2)
    assert verdict["survived"] is False
    assert verdict["trails_buy_hold"] is True
    assert verdict["breaks_max_drawdown"] is False


def test_evaluate_attack_breaks_drawdown_limit():
    verdict = evaluate_attack({"total_return": 0.3, "max_drawdown": 0.25}, {"total_return": 0.2}, 0.2)
    assert verdict["survived"] is False
    assert verdict["breaks_max_drawdown"] is True
