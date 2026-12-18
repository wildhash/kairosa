"""Tests for the hand-written known-pass fixture.

The fixture is validated against real fetched data. The slow end-to-end test
only runs when the bundled CSVs exist locally (kairosa fetch-data) and
KAIROSA_SLOW_TESTS=1 is set.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from kairosa.attacks import build_attack_request, evaluate_attack, validate_change
from kairosa.backtest import run_backtest_subprocess
from kairosa.check import check_strategy_source
from kairosa.data import available_bundled_symbols
from kairosa.spec import StrategySpec
from kairosa.template import render_strategy

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "known_pass_spec.json"


def load_fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_known_pass_spec_is_valid_and_renders():
    fixture = load_fixture()
    spec = StrategySpec.model_validate(fixture["spec"])
    assert check_strategy_source(render_strategy(spec)).ok


def test_known_pass_universe_attack_keeps_reference_symbol():
    fixture = load_fixture()
    spec = StrategySpec.model_validate(fixture["spec"])
    base_request = {
        **fixture["window"],
        "budget": 100000.0,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled",
        "universe": list(spec.universe),
        "reference_symbol": fixture["reference_symbol"],
    }
    change = validate_change(
        "universe", fixture["expected"]["failing_attack"]["change"], spec, base_request, ["SPY", "QQQ", "TLT"]
    )
    request = build_attack_request("universe", change, spec, base_request)
    assert request["universe"] == ["SPY", "TLT"]
    assert request["reference_symbol"] == "SPY"


@pytest.mark.skipif(
    os.environ.get("KAIROSA_SLOW_TESTS") != "1"
    or not {"SPY", "QQQ", "TLT"}.issubset(set(available_bundled_symbols())),
    reason="needs local bundled data (kairosa fetch-data) and KAIROSA_SLOW_TESTS=1",
)
def test_known_pass_fixture_passes_baseline_and_fails_universe_attack():
    fixture = load_fixture()
    spec = StrategySpec.model_validate(fixture["spec"])
    workdir = Path(tempfile.mkdtemp(prefix="kairosa_fixture_"))
    strategy_path = workdir / "strategy.py"
    strategy_path.write_text(render_strategy(spec), encoding="utf-8")

    base_request = {
        **fixture["window"],
        "budget": 100000.0,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled",
        "universe": list(spec.universe),
        "reference_symbol": fixture["reference_symbol"],
    }
    base = run_backtest_subprocess(strategy_path, base_request, workdir, timeout_s=300)
    assert base.ok, base.error
    base_verdict = evaluate_attack(
        base.stats, base.benchmarks["buy_hold"]["stats"], spec.max_drawdown_limit
    )
    assert base_verdict["survived"] is True

    change = validate_change(
        "universe", fixture["expected"]["failing_attack"]["change"], spec, base_request, ["SPY", "QQQ", "TLT"]
    )
    attack_request = build_attack_request("universe", change, spec, base_request)
    attack_dir = workdir / "attack"
    attack_dir.mkdir(parents=True, exist_ok=True)
    attack = run_backtest_subprocess(
        strategy_path, attack_request, attack_dir, timeout_s=300
    )
    assert attack.ok, attack.error
    attack_verdict = evaluate_attack(
        attack.stats, attack.benchmarks["buy_hold"]["stats"], spec.max_drawdown_limit
    )
    assert attack_verdict["survived"] is False
    assert attack_verdict["trails_buy_hold"] is True
