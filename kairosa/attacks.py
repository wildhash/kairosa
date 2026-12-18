"""Attack round.

Each attacker is a separate Nexus call with its own role prompt. It proposes
ONE JSON change to backtest() arguments along its axis (period, costs, params
+/-20%, universe, split). Each change gets its own backtest.

An attack fails the strategy if the attacked backtest trails buy-and-hold of
the same symbol, or breaks the spec's max drawdown limit.
"""
from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from kairosa.backtest import run_backtest_subprocess
from kairosa.config import Seat, SeatConfig
from kairosa.seats import RunBudget, call_seat, extract_json
from kairosa.spec import StrategySpec

ATTACK_TYPES = ("period", "costs", "params", "universe", "split")
MAX_ATTACK_ATTEMPTS = 2
MIN_WINDOW_DAYS = 180
MIN_SPLIT_DAYS = 90
PARAM_MAX_RELATIVE_CHANGE = 0.20
PARAM_MIN_ABS_CHANGE = 0.02  # allows moving a zero-valued threshold by a small amount

ATTACK_SPECS: dict[str, dict[str, str]] = {
    "period": {
        "rule": (
            "Pick a different backtest window (start and end dates, YYYY-MM-DD) that is at least "
            "180 days long, to test whether the strategy only works in the original period."
        ),
        "schema": '{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD", "rationale": "one sentence"}',
    },
    "costs": {
        "rule": (
            "Pick a more demanding trading cost (fee_percent per side, from 0.0005 to 0.02, i.e. "
            "0.05% to 2% per side) to test whether the returns survive realistic costs."
        ),
        "schema": '{"fee_percent": 0.002, "rationale": "one sentence"}',
    },
    "params": {
        "rule": (
            "Change the strategy signal parameters. Each changed numeric parameter must stay "
            "within +/-20% of its current value, and the resulting spec must remain valid "
            "(ranges and ordering, e.g. fast < slow). Change at least one parameter."
        ),
        "schema": '{"parameters": {"<param>": <number>}, "rationale": "one sentence"}',
    },
    "universe": {
        "rule": (
            "Replace the traded universe with other ticker symbols (1-5 symbols, at least as many "
            "as position_size.max_positions) to test whether the strategy depends on this symbol."
        ),
        "schema": '{"universe": ["SYMBOL"], "rationale": "one sentence"}',
    },
    "split": {
        "rule": (
            "Pick a split_date (YYYY-MM-DD) inside the base window. The strategy will be "
            "re-backtested only from split_date to the end date (out-of-sample), leaving at least "
            f"{MIN_SPLIT_DAYS} days on each side of the split."
        ),
        "schema": '{"split_date": "YYYY-MM-DD", "rationale": "one sentence"}',
    },
}


class _AttackChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    rationale: str = ""


class PeriodChange(_AttackChange):
    start: date
    end: date

    @model_validator(mode="after")
    def _ordered(self) -> "PeriodChange":
        if (self.end - self.start).days < MIN_WINDOW_DAYS:
            raise ValueError(f"window must be at least {MIN_WINDOW_DAYS} days")
        return self


class CostsChange(_AttackChange):
    fee_percent: float = Field(ge=0.0005, le=0.02)


class ParamsChange(_AttackChange):
    parameters: dict[str, float] = Field(min_length=1)


class UniverseChange(_AttackChange):
    universe: list[str] = Field(min_length=1, max_length=5)


class SplitChange(_AttackChange):
    split_date: date


CHANGE_MODELS: dict[str, type[_AttackChange]] = {
    "period": PeriodChange,
    "costs": CostsChange,
    "params": ParamsChange,
    "universe": UniverseChange,
    "split": SplitChange,
}


def build_attack_prompt(
    attack_type: str,
    spec: StrategySpec,
    base_request: dict,
    base_stats: dict,
    base_bh_stats: dict,
    allowed_symbols: list[str] | None,
) -> list[dict[str, str]]:
    meta = ATTACK_SPECS[attack_type]
    system = (
        f"You are the {attack_type} attacker in a red-team round against a trading strategy backtest.\n"
        f"Your attack: {meta['rule']}\n\n"
        "You will be given the strategy spec, the base backtest settings and the base results. "
        "Propose one change along your attack axis that is most likely to make the strategy fail: "
        "trail buy-and-hold of the same symbol, or break the max drawdown limit.\n"
        "Return exactly ONE JSON object and nothing else (no prose, no markdown fences), matching:\n"
        f"{meta['schema']}\n"
    )
    context: dict[str, Any] = {
        "spec": spec.model_dump(mode="json"),
        "base_backtest": {
            "start": base_request["start"],
            "end": base_request["end"],
            "fee_percent": base_request.get("fee_percent", 0.001),
            "data_source": base_request.get("data_source", "yahoo"),
            "budget": base_request.get("budget", 100_000),
        },
        "base_results": {
            "strategy": {k: base_stats.get(k) for k in ("cagr", "sharpe", "max_drawdown", "total_return")},
            "buy_hold": {k: base_bh_stats.get(k) for k in ("cagr", "sharpe", "max_drawdown", "total_return")},
            "max_drawdown_limit": spec.max_drawdown_limit,
        },
    }
    if allowed_symbols:
        context["allowed_symbols"] = allowed_symbols
        from kairosa.data import bundled_date_range

        data_range = bundled_date_range()
        if data_range:
            context["bundled_data_range"] = {"start": data_range[0], "end": data_range[1]}
    user = json.dumps(context, indent=2)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def validate_change(
    attack_type: str,
    raw: dict,
    spec: StrategySpec,
    base_request: dict,
    allowed_symbols: list[str] | None,
) -> _AttackChange:
    """Validate an attacker's JSON change against the spec and base request."""
    change = CHANGE_MODELS[attack_type].model_validate(raw)
    spec_dict = spec.model_dump(mode="json")

    if attack_type == "period":
        start, end = change.start.isoformat(), change.end.isoformat()
        if start == base_request["start"] and end == base_request["end"]:
            raise ValueError("period must differ from the base window")
        if allowed_symbols is not None:
            from kairosa.data import BUNDLED_END, BUNDLED_START, bundled_date_range

            range_start, range_end = bundled_date_range() or (BUNDLED_START, BUNDLED_END)
            if start < range_start or end > range_end:
                raise ValueError(f"bundled data covers {range_start} to {range_end}")

    elif attack_type == "costs":
        base_fee = float(base_request.get("fee_percent", 0.001))
        if abs(change.fee_percent - base_fee) < 1e-9:
            raise ValueError("fee_percent must differ from the base fee")

    elif attack_type == "params":
        original = spec.signal.parameters.model_dump()
        normalized: dict[str, float] = {}
        for key, value in change.parameters.items():
            if key not in original:
                raise ValueError(f"unknown signal parameter {key!r} (allowed: {', '.join(original)})")
            orig_val = float(original[key])
            allowed_delta = max(PARAM_MAX_RELATIVE_CHANGE * abs(orig_val), PARAM_MIN_ABS_CHANGE)
            if abs(float(value) - orig_val) > allowed_delta + 1e-9:
                raise ValueError(
                    f"{key}: change from {orig_val} to {value} exceeds +/-20%"
                )
            if isinstance(original[key], int):
                if float(value) != int(value):
                    raise ValueError(f"{key} must be an integer")
                normalized[key] = int(value)
            else:
                normalized[key] = float(value)
        new_params = {**original, **normalized}
        StrategySpec.model_validate(
            {**spec_dict, "signal": {**spec_dict["signal"], "parameters": new_params}}
        )
        change.parameters = normalized

    elif attack_type == "universe":
        new_universe = [s.strip().upper() for s in change.universe]
        if new_universe == list(spec.universe):
            raise ValueError("universe must differ from the base universe")
        if allowed_symbols is not None:
            bad = [s for s in new_universe if s not in allowed_symbols]
            if bad:
                raise ValueError(
                    f"symbols not in bundled data: {', '.join(bad)} (available: {', '.join(allowed_symbols)})"
                )
        StrategySpec.model_validate({**spec_dict, "universe": new_universe})
        change.universe = new_universe

    elif attack_type == "split":
        split = change.split_date
        base_start = date.fromisoformat(base_request["start"])
        base_end = date.fromisoformat(base_request["end"])
        if not (base_start < split < base_end):
            raise ValueError("split_date must be inside the base window")
        if (split - base_start).days < MIN_SPLIT_DAYS or (base_end - split).days < MIN_SPLIT_DAYS:
            raise ValueError(f"split_date must leave at least {MIN_SPLIT_DAYS} days on each side")

    return change


def build_attack_request(
    attack_type: str, change: _AttackChange, spec: StrategySpec, base_request: dict
) -> dict:
    """Turn a validated change into the backtest() arguments for this attack."""
    request = copy.deepcopy(base_request)
    spec_dict = spec.model_dump(mode="json")

    if attack_type == "period":
        request["start"] = change.start.isoformat()
        request["end"] = change.end.isoformat()
    elif attack_type == "costs":
        request["fee_percent"] = float(change.fee_percent)
    elif attack_type == "params":
        new_params = dict(spec_dict["signal"]["parameters"])
        new_params.update(change.parameters)
        new_spec = StrategySpec.model_validate(
            {**spec_dict, "signal": {**spec_dict["signal"], "parameters": new_params}}
        )
        request["parameters"] = {"spec": new_spec.model_dump(mode="json")}
    elif attack_type == "universe":
        new_spec = StrategySpec.model_validate({**spec_dict, "universe": change.universe})
        request["universe"] = list(new_spec.universe)
        request["parameters"] = {"spec": new_spec.model_dump(mode="json")}
    elif attack_type == "split":
        request["start"] = change.split_date.isoformat()

    return request


def describe_change(attack_type: str, change: dict) -> str:
    if attack_type == "period":
        return f"{change.get('start')}..{change.get('end')}"
    if attack_type == "costs":
        return f"fee {float(change.get('fee_percent', 0)):.2%}/side"
    if attack_type == "params":
        return ", ".join(f"{k}={v}" for k, v in (change.get("parameters") or {}).items())
    if attack_type == "universe":
        return ",".join(change.get("universe") or [])
    if attack_type == "split":
        return f"OOS from {change.get('split_date')}"
    return json.dumps(change)


def evaluate_attack(stats: dict, bh_stats: dict, max_drawdown_limit: float) -> dict:
    """An attack fails the strategy if it trails buy-and-hold or breaks its max drawdown limit."""
    reasons: list[str] = []
    strat_ret = stats.get("total_return")
    bh_ret = bh_stats.get("total_return")
    trails = (
        strat_ret is not None and bh_ret is not None and float(strat_ret) < float(bh_ret)
    )
    if trails:
        reasons.append(
            f"trails buy-and-hold ({float(strat_ret) * 100:.2f}% vs {float(bh_ret) * 100:.2f}%)"
        )
    dd = stats.get("max_drawdown")
    breaks = dd is not None and float(dd) > float(max_drawdown_limit)
    if breaks:
        reasons.append(
            f"max drawdown {float(dd) * 100:.2f}% exceeds limit {float(max_drawdown_limit) * 100:.2f}%"
        )
    return {
        "trails_buy_hold": bool(trails),
        "breaks_max_drawdown": bool(breaks),
        "survived": not reasons,
        "reasons": reasons,
    }


def run_attack_round(
    seat: Seat,
    cfg: SeatConfig,
    spec: StrategySpec,
    base_request: dict,
    base_stats: dict,
    base_benchmarks: dict,
    strategy_path: Path,
    run_dir: Path,
    timeout_s: int,
    allowed_symbols: list[str] | None,
    budget: RunBudget,
) -> tuple[list[dict], list[dict]]:
    """Run all five attackers; each is its own Nexus call and its own backtest."""
    base_bh_stats = (base_benchmarks.get("buy_hold") or {}).get("stats") or {}
    attacks: list[dict] = []
    calls: list[dict] = []

    for attack_type in ATTACK_TYPES:
        messages = build_attack_prompt(
            attack_type, spec, base_request, base_stats, base_bh_stats, allowed_symbols
        )
        change: _AttackChange | None = None
        error_text = ""
        for attempt in range(1, MAX_ATTACK_ATTEMPTS + 1):
            try:
                reply = call_seat(seat, messages, cfg.limits, budget)
            except Exception as exc:  # noqa: BLE001 - record and stop this attack
                error_text = f"{type(exc).__name__}: {exc}"
                break
            call = {
                "role": f"attacker:{attack_type}",
                "attempt": attempt,
                "seat": reply.seat,
                "requested_model": reply.requested_model,
                "returned_model": reply.returned_model,
                "usage": reply.usage,
            }
            calls.append(call)
            print(
                f"[Kairosa] attacker={attack_type} attempt={attempt} returned_model={reply.returned_model}"
            )
            try:
                raw = json.loads(extract_json(reply.text))
                if not isinstance(raw, dict):
                    raise ValueError("response must be a JSON object")
                change = validate_change(attack_type, raw, spec, base_request, allowed_symbols)
                break
            except (ValidationError, ValueError) as exc:
                error_text = str(exc)
                messages = messages + [
                    {"role": "assistant", "content": reply.text},
                    {
                        "role": "user",
                        "content": f"That JSON failed validation:\n{error_text}\nReturn only a corrected JSON object.",
                    },
                ]

        if change is None:
            attacks.append(
                {
                    "type": attack_type,
                    "status": "error",
                    "error": error_text or "no valid change proposed",
                    "survived": False,
                }
            )
            continue

        change_dict = change.model_dump(mode="json")
        attack_request = build_attack_request(attack_type, change, spec, base_request)
        attack_dir = run_dir / "attacks" / attack_type
        attack_dir.mkdir(parents=True, exist_ok=True)
        outcome = run_backtest_subprocess(strategy_path, attack_request, attack_dir, timeout_s=timeout_s)

        if not outcome.ok:
            attacks.append(
                {
                    "type": attack_type,
                    "status": "error",
                    "change": change_dict,
                    "backtest_request": attack_request,
                    "error": outcome.error,
                    "survived": False,
                }
            )
            continue

        stats = outcome.stats or {}
        benchmarks = outcome.benchmarks or {}
        bh_stats = (benchmarks.get("buy_hold") or {}).get("stats") or {}
        verdict = evaluate_attack(stats, bh_stats, spec.max_drawdown_limit)
        last_call = next(
            (c for c in reversed(calls) if c["role"] == f"attacker:{attack_type}"), None
        )
        attacks.append(
            {
                "type": attack_type,
                "status": "survived" if verdict["survived"] else "failed",
                "change": change_dict,
                "rationale": change_dict.get("rationale", ""),
                "description": describe_change(attack_type, change_dict),
                "attacker": last_call,
                "backtest_request": {
                    "start": attack_request["start"],
                    "end": attack_request["end"],
                    "fee_percent": attack_request.get("fee_percent"),
                    "universe": attack_request.get("universe"),
                },
                "stats": stats,
                "benchmarks": benchmarks,
                "max_drawdown_limit": spec.max_drawdown_limit,
                **verdict,
            }
        )

    return attacks, calls
