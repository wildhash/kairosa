"""Holdout-boundary tests for the developer patch round.

The patcher must only ever see training-window (2015-2021) inputs. These
tests capture the complete outbound HTTP request body at the OpenAI
SDK/httpx transport boundary (messages and the whole JSON body; auth header
VALUES and keys are never stored or printed) and prove that replacing the
2022-2024 holdout results with distinctly different sentinel values leaves
the outbound patcher request and the patched spec identical - only holdout
scoring changes.
"""
from __future__ import annotations

import json

import httpx
import openai
import pytest

from kairosa import patcher as patcher_mod
from kairosa.backtest import BacktestOutcome
from kairosa.config import Limits, Seat, SeatConfig
from kairosa.patcher import (
    TEST_WINDOW,
    TRAIN_WINDOW,
    build_patch_prompt,
    build_patcher_context,
    run_patch_round,
)
from kairosa.seats import RunBudget, call_seat
from kairosa.spec import StrategySpec
from kairosa.template import render_strategy

# Distinct, unique values used only for the 2022-2024 holdout scenario.
HOLDOUT_SENTINELS = {
    "total_return": -0.987654321,
    "max_drawdown": 0.876543219,
    "cagr": -0.111111111,
    "sharpe": -9.123456789,
    "bh_total_return": 0.555555555,
    "bh_max_drawdown": 0.444444444,
}
SENTINEL_STRINGS = [
    "-0.987654321",
    "0.876543219",
    "-0.111111111",
    "-9.123456789",
    "0.555555555",
    "0.444444444",
]

TRAIN_STATS = {
    "cagr": 0.11,
    "volatility": 0.09,
    "sharpe": 0.9,
    "max_drawdown": 0.12,
    "romad": 0.9,
    "total_return": 0.5,
}
TRAIN_BH = {
    "cagr": 0.10,
    "volatility": 0.1,
    "sharpe": 0.8,
    "max_drawdown": 0.2,
    "romad": 0.5,
    "total_return": 0.45,
}

# Fixed upstream model response: the patched spec the "model" returns.
PATCHED_SPEC = {
    "universe": ["SPY", "QQQ"],
    "signal": {
        "type": "momentum",
        "parameters": {"lookback": 36, "buy_threshold": 0.0, "sell_threshold": -0.08},
    },
    "exit": {"stop_loss_pct": None, "take_profit_pct": None},
    "position_size": {"fraction": 0.5, "max_positions": 2},
    "max_drawdown_limit": 0.45,
}


def _spec() -> StrategySpec:
    return StrategySpec.model_validate(
        {
            "universe": ["SPY", "QQQ"],
            "signal": {
                "type": "momentum",
                "parameters": {"lookback": 30, "buy_threshold": 0.0, "sell_threshold": -0.1},
            },
            "exit": {"stop_loss_pct": None, "take_profit_pct": None},
            "position_size": {"fraction": 0.5, "max_positions": 2},
            "max_drawdown_limit": 0.45,
        }
    )


class TransportCapture:
    """Captures outbound request bodies; stores header NAMES only, never values."""

    def __init__(self, response_text: str, events: list[str] | None = None):
        self.requests: list[dict] = []
        self.response_text = response_text
        self.events = events

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        self.requests.append(
            {
                "method": request.method,
                "path": request.url.path,
                "body": body,
                "header_names": sorted(k.lower() for k in request.headers.keys()),
            }
        )
        if self.events is not None:
            self.events.append("patcher_request")
        payload = {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "fixed-returned-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": self.response_text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 11, "completion_tokens": 22, "total_tokens": 33},
        }
        return httpx.Response(200, json=payload)


@pytest.fixture()
def install_transport(monkeypatch):
    # Capture the real class once so repeated installs do not wrap each other.
    real_openai = openai.OpenAI

    def _install(response_text: str, events: list[str] | None = None) -> TransportCapture:
        capture = TransportCapture(response_text, events)

        class PatchedOpenAI(real_openai):
            def __init__(self, *args, **kwargs):
                kwargs["http_client"] = httpx.Client(transport=httpx.MockTransport(capture.handler))
                super().__init__(*args, **kwargs)

        monkeypatch.setattr(openai, "OpenAI", PatchedOpenAI)
        return capture

    return _install


def _seat() -> Seat:
    return Seat(
        name="nexus",
        family="fireworks",
        model="auto",
        api_key_env="FIREWORKS_API_KEY",
        base_url="https://api.fireworks.ai/inference/v1",
        required=True,
        role="builder",
    )


def _cfg() -> SeatConfig:
    return SeatConfig(seats=[_seat()], limits=Limits(max_tokens_per_call=4000, max_calls_per_run=10))


def _base_request() -> dict:
    return {
        "start": "2015-01-01",
        "end": "2024-12-31",
        "budget": 100000.0,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled",
        "universe": ["SPY", "QQQ"],
        "reference_symbol": "SPY",
    }


def _fake_run_backtest(holdout_stats: dict, holdout_bh: dict, events: list[str]):
    def _fake(strategy_path, request, workdir, timeout_s=300):
        window = (request["start"], request["end"])
        if window == (TRAIN_WINDOW["start"], TRAIN_WINDOW["end"]):
            events.append("train_backtest")
            stats, bh = dict(TRAIN_STATS), dict(TRAIN_BH)
        else:
            events.append("test_backtest")
            stats, bh = dict(holdout_stats), dict(holdout_bh)
        return BacktestOutcome(
            ok=True,
            stats=stats,
            benchmarks={
                "buy_hold": {"symbol": request.get("reference_symbol", "SPY"), "stats": bh},
                "cash": {"stats": {"total_return": 0.0, "max_drawdown": 0.0}},
            },
        )

    return _fake


# --------------------------------------------------------------- transport
def test_outbound_patcher_request_body_captured_at_transport_boundary(
    install_transport, monkeypatch
):
    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key-not-a-real-secret")
    capture = install_transport(json.dumps(PATCHED_SPEC))

    train_result = {
        "stats": dict(TRAIN_STATS),
        "benchmarks": {"buy_hold": {"symbol": "SPY", "stats": dict(TRAIN_BH)}},
        "verdict": {"survived": True, "reasons": []},
    }
    messages = build_patch_prompt(_spec(), train_result, ["SPY", "QQQ", "TLT"])
    reply = call_seat(_seat(), messages, Limits(), RunBudget(10))

    assert len(capture.requests) == 1
    req = capture.requests[0]
    assert req["method"] == "POST"
    assert req["path"].endswith("/chat/completions")

    body = req["body"]
    assert body["model"] == "auto"
    assert body["messages"] == messages
    assert body["max_tokens"] == 4000
    # Complete body: no tool definitions or other context ride along.
    assert set(body.keys()) == {"model", "messages", "max_tokens", "temperature"}
    assert "tools" not in body and "tool_choice" not in body

    # Only header NAMES are kept; the auth value is never stored or printed.
    assert "authorization" in req["header_names"]
    assert "test-key-not-a-real-secret" not in json.dumps(req)

    assert reply.returned_model == "fixed-returned-model"
    assert reply.text == json.dumps(PATCHED_SPEC)


# ------------------------------------------- holdout substitution test
def test_holdout_sentinels_do_not_change_patcher_request_or_patched_spec(
    install_transport, monkeypatch, tmp_path
):
    monkeypatch.setenv("FIREWORKS_API_KEY", "test-key-not-a-real-secret")
    spec = _spec()
    strategy_path = tmp_path / "strategy.py"
    strategy_path.write_text(render_strategy(spec), encoding="utf-8")

    def run_scenario(name: str, holdout_stats: dict, holdout_bh: dict):
        events: list[str] = []
        capture = install_transport(json.dumps(PATCHED_SPEC), events)
        monkeypatch.setattr(
            patcher_mod,
            "run_backtest_subprocess",
            _fake_run_backtest(holdout_stats, holdout_bh, events),
        )
        result = run_patch_round(
            seat=_seat(),
            cfg=_cfg(),
            spec=spec,
            base_request=_base_request(),
            strategy_path=strategy_path,
            run_dir=tmp_path / name,
            timeout_s=60,
            allowed_symbols=["SPY", "QQQ", "TLT"],
            budget=RunBudget(10),
        )
        return result, capture, events

    scenario_a = run_scenario(
        "a",
        {"cagr": 0.12, "sharpe": 0.6, "max_drawdown": 0.1, "total_return": 0.41},
        {"cagr": 0.09, "sharpe": 0.5, "max_drawdown": 0.15, "total_return": 0.28},
    )
    scenario_b = run_scenario(
        "b",
        {
            "cagr": HOLDOUT_SENTINELS["cagr"],
            "sharpe": HOLDOUT_SENTINELS["sharpe"],
            "max_drawdown": HOLDOUT_SENTINELS["max_drawdown"],
            "total_return": HOLDOUT_SENTINELS["total_return"],
        },
        {
            "cagr": 0.01,
            "sharpe": 0.1,
            "max_drawdown": HOLDOUT_SENTINELS["bh_max_drawdown"],
            "total_return": HOLDOUT_SENTINELS["bh_total_return"],
        },
    )
    (result_a, capture_a, events_a), (result_b, capture_b, events_b) = scenario_a, scenario_b

    # Outbound patcher request body is byte-for-byte identical.
    assert len(capture_a.requests) == len(capture_b.requests) == 1
    assert capture_a.requests[0]["body"] == capture_b.requests[0]["body"]
    # ...and the patched spec is identical.
    assert result_a["ok"] and result_b["ok"]
    assert result_a["patched_spec"] == result_b["patched_spec"]
    assert result_a["original"]["train"]["stats"] == result_b["original"]["train"]["stats"]

    # Only holdout scoring differs.
    assert result_a["original"]["test"]["stats"]["total_return"] == 0.41
    assert result_b["original"]["test"]["stats"]["total_return"] == HOLDOUT_SENTINELS["total_return"]
    assert result_a["patched"]["test"]["stats"]["total_return"] == 0.41
    assert result_b["patched"]["test"]["stats"]["total_return"] == HOLDOUT_SENTINELS["total_return"]

    # No holdout sentinel ever appears in the outbound request.
    outbound = json.dumps(capture_b.requests[0]["body"])
    for sentinel in SENTINEL_STRINGS:
        assert sentinel not in outbound

    # Holdout is backtested only after the patcher call returned.
    for events in (events_a, events_b):
        assert events[0] == "train_backtest"
        patcher_index = events.index("patcher_request")
        assert "test_backtest" not in events[: patcher_index + 1]
        assert events.count("test_backtest") == 2  # original + patched holdout scores


# --------------------------------------------------------- negative control
def test_negative_control_holdout_fields_cannot_enter_the_prompt():
    """Fails if any holdout result (or non-allowlisted field) leaks into the prompt."""
    train_result = {
        "stats": {**TRAIN_STATS, "volatility": HOLDOUT_SENTINELS["max_drawdown"]},
        "benchmarks": {
            "buy_hold": {"symbol": "SPY", "stats": {**TRAIN_BH, "max_drawdown_date": "9999-12-31"}},
            "cash": {"stats": {"total_return": HOLDOUT_SENTINELS["bh_total_return"]}},
        },
        "verdict": {"survived": True, "reasons": []},
        "holdout": {"stats": dict(HOLDOUT_SENTINELS), "test_window": dict(TEST_WINDOW)},
        "test": dict(HOLDOUT_SENTINELS),
    }
    context = build_patcher_context(_spec(), train_result, ["SPY", "QQQ", "TLT"])
    assert set(context.keys()) == {"current_spec", "training_window", "training_results", "allowed_symbols"}
    assert set(context["training_results"].keys()) == {
        "strategy",
        "buy_hold",
        "max_drawdown_limit",
        "verdict",
    }
    prompt_text = json.dumps(build_patch_prompt(_spec(), train_result, ["SPY", "QQQ", "TLT"]))
    for sentinel in SENTINEL_STRINGS + ["9999-12-31", TEST_WINDOW["start"], TEST_WINDOW["end"]]:
        assert sentinel not in prompt_text

    # Sensitivity control: the same check does catch a prompt that carries a
    # holdout value, so this negative control would fail on a real leak.
    leaky_prompt = build_patch_prompt(_spec(), train_result, ["SPY", "QQQ", "TLT"]) + [
        {"role": "user", "content": f"holdout total_return={HOLDOUT_SENTINELS['total_return']}"}
    ]
    assert any(s in json.dumps(leaky_prompt) for s in SENTINEL_STRINGS)
