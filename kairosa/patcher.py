"""Developer patch round.

One patcher call sees ONLY the training window (2015-2021) results and
proposes a patched strategy spec. The patched strategy is then scored once
on the holdout window (2022-2024), which the patcher never sees.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from pydantic import ValidationError

from kairosa.attacks import evaluate_attack
from kairosa.backtest import run_backtest_subprocess
from kairosa.config import Seat, SeatConfig
from kairosa.prompts import SPEC_SYSTEM_PROMPT
from kairosa.seats import RunBudget, call_seat, extract_json
from kairosa.spec import StrategySpec
from kairosa.template import render_strategy

TRAIN_WINDOW = {"start": "2015-01-01", "end": "2021-12-31"}
TEST_WINDOW = {"start": "2022-01-01", "end": "2024-12-31"}
MAX_PATCH_ATTEMPTS = 2

PATCH_ROLE = (
    "You are the developer patcher in Kairosa's strategy workshop. You are shown the current "
    "strategy spec and its backtest on the TRAINING window only. You will never see the holdout "
    "window; your patched spec is scored once on it afterwards. Propose a patched spec that "
    "beats buy-and-hold of the same reference symbol and stays within its max drawdown limit "
    "on the training window, without overfitting to it (prefer robust, simple changes). "
    "Return exactly ONE JSON object with the same strict schema as the spec and nothing else."
)

# Explicit allowlist of the only result fields that may enter the patcher prompt.
# Everything else in a backtest result (other stat keys, cash benchmark, any
# holdout/test fields, nested extras) is dropped before serialization.
PATCH_INPUT_ALLOWLIST: dict[str, tuple[str, ...]] = {
    "strategy_stats": ("cagr", "sharpe", "max_drawdown", "total_return"),
    "buy_hold_stats": ("cagr", "sharpe", "max_drawdown", "total_return"),
}


def build_patcher_context(
    spec: StrategySpec,
    train_result: dict,
    allowed_symbols: list[str] | None,
) -> dict:
    """Build the patcher prompt context from training-window inputs only.

    Only fields named in PATCH_INPUT_ALLOWLIST (plus the spec and the fixed
    training window) are copied; nothing from the holdout window can enter.
    """
    stats = train_result.get("stats") or {}
    bh_stats = ((train_result.get("benchmarks") or {}).get("buy_hold") or {}).get("stats") or {}
    verdict = train_result.get("verdict") or {}
    context: dict = {
        "current_spec": spec.model_dump(mode="json"),
        "training_window": dict(TRAIN_WINDOW),
        "training_results": {
            "strategy": {k: stats.get(k) for k in PATCH_INPUT_ALLOWLIST["strategy_stats"]},
            "buy_hold": {k: bh_stats.get(k) for k in PATCH_INPUT_ALLOWLIST["buy_hold_stats"]},
            "max_drawdown_limit": spec.max_drawdown_limit,
            "verdict": {
                "survived": bool(verdict.get("survived")),
                "reasons": [str(r) for r in (verdict.get("reasons") or [])],
            },
        },
    }
    if allowed_symbols:
        context["allowed_symbols"] = [str(s).upper() for s in allowed_symbols]
    return context


def build_patch_prompt(
    spec: StrategySpec,
    train_result: dict,
    allowed_symbols: list[str] | None,
) -> list[dict[str, str]]:
    """Prompt built from training-window information only."""
    system = f"{SPEC_SYSTEM_PROMPT}\n\n{PATCH_ROLE}"
    context = build_patcher_context(spec, train_result, allowed_symbols)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(context, indent=2)},
    ]


def _window_request(base_request: dict, window: dict) -> dict:
    request = copy.deepcopy(base_request)
    request["start"] = window["start"]
    request["end"] = window["end"]
    return request


def _score(
    strategy_path: Path, request: dict, workdir: Path, timeout_s: int, spec: StrategySpec
) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    outcome = run_backtest_subprocess(strategy_path, request, workdir, timeout_s=timeout_s)
    if not outcome.ok:
        raise RuntimeError(outcome.error or "patch backtest failed")
    stats = outcome.stats or {}
    benchmarks = outcome.benchmarks or {}
    bh_stats = (benchmarks.get("buy_hold") or {}).get("stats") or {}
    verdict = evaluate_attack(stats, bh_stats, spec.max_drawdown_limit)
    return {
        "window": {"start": request["start"], "end": request["end"]},
        "max_drawdown_limit": spec.max_drawdown_limit,
        "stats": stats,
        "benchmarks": benchmarks,
        "verdict": verdict,
    }


def run_patch_round(
    seat: Seat,
    cfg: SeatConfig,
    spec: StrategySpec,
    base_request: dict,
    strategy_path: Path,
    run_dir: Path,
    timeout_s: int,
    allowed_symbols: list[str] | None,
    budget: RunBudget,
) -> dict:
    """One patch round: tune on 2015-2021, score once on 2022-2024.

    The holdout window is never backtested until after the patcher has
    returned its patched spec, so no holdout result can reach the prompt.
    """
    calls: list[dict] = []
    train_request = _window_request(base_request, TRAIN_WINDOW)
    test_request = _window_request(base_request, TEST_WINDOW)

    patch_dir = run_dir / "patch"
    original_train = _score(
        strategy_path, train_request, patch_dir / "original_train", timeout_s, spec
    )

    messages = build_patch_prompt(spec, original_train, allowed_symbols)
    (patch_dir / "prompt.json").write_text(json.dumps(messages, indent=2), encoding="utf-8")
    patched_spec: StrategySpec | None = None
    last_error = ""
    for attempt in range(1, MAX_PATCH_ATTEMPTS + 1):
        reply = call_seat(seat, messages, cfg.limits, budget)
        call = {
            "role": "patcher",
            "attempt": attempt,
            "seat": reply.seat,
            "requested_model": reply.requested_model,
            "returned_model": reply.returned_model,
            "usage": reply.usage,
        }
        calls.append(call)
        print(
            f"[Kairosa] patcher attempt={attempt} returned_model={reply.returned_model}"
        )
        (patch_dir / f"response_attempt{attempt}.txt").write_text(reply.text, encoding="utf-8")
        try:
            patched_spec = StrategySpec.model_validate_json(extract_json(reply.text))
            break
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            messages = messages + [
                {"role": "assistant", "content": reply.text},
                {
                    "role": "user",
                    "content": f"That JSON failed validation:\n{last_error}\nReturn only a corrected JSON object.",
                },
            ]

    result: dict = {
        "ok": patched_spec is not None,
        "training_window": dict(TRAIN_WINDOW),
        "test_window": dict(TEST_WINDOW),
        "calls": calls,
    }
    if patched_spec is None:
        result["error"] = last_error or "patcher returned no valid spec"
        result["original"] = {"train": original_train}
        return result

    # Holdout scoring happens only now, after the patched spec is fixed.
    patched_path = patch_dir / "patched_strategy.py"
    patched_path.write_text(render_strategy(patched_spec), encoding="utf-8")
    patched_train = _score(
        patched_path, train_request, patch_dir / "patched_train", timeout_s, patched_spec
    )
    original_test = _score(
        strategy_path, test_request, patch_dir / "original_test", timeout_s, spec
    )
    patched_test = _score(
        patched_path, test_request, patch_dir / "patched_test", timeout_s, patched_spec
    )
    result["patched_spec"] = patched_spec.model_dump(mode="json")
    result["original"] = {"train": original_train, "test": original_test}
    result["patched"] = {"train": patched_train, "test": patched_test}
    return result
