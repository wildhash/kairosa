"""Streamlit UI for Kairosa.

Run with:  streamlit run app.py

Flow: idea box + risk level -> Run -> Nexus returns a JSON strategy spec ->
fixed template renders the Lumibot strategy -> local bundled-data backtest
(strategy vs buy-and-hold vs cash) -> five-attacker round -> scoreboard table.
No model-written Python path is exposed here.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError

from kairosa import branding
from kairosa.attacks import evaluate_attack, run_attack_round
from kairosa.backtest import run_backtest_subprocess
from kairosa.check import check_strategy_source
from kairosa.config import load_seats
from kairosa.data import available_bundled_symbols, fetch_data, last_completed_us_session
from kairosa.prompts import build_spec_prompt
from kairosa.seats import RunBudget, call_seat, extract_json
from kairosa.spec import StrategySpec
from kairosa.template import render_strategy

MAX_BUILD_ATTEMPTS = 2
RISK_CHOICES = ("low", "medium", "high")

# The committed synthetic fixture is the default demo data for the UI.
DEMO_DATA_DIR = Path(__file__).resolve().parent / "synthetic"
SYNTHETIC_LABEL = "SYNTHETIC DATA"
DEMO_START = "2020-01-01"
DEMO_END = "2020-12-31"
EXAMPLE_SPEC_PATH = Path(__file__).resolve().parent / "config" / "example_spec.json"

DATA_SOURCE_SAMPLE = "Sample (synthetic 2020)"
DATA_SOURCE_REAL = "Real prices (downloads to this computer)"
REAL_START = "2020-01-01"
REAL_DOWNLOAD_START = "2015-01-01"
REAL_FALLBACK_MESSAGE = "Couldn't download real prices. Showing the sample instead."


def real_prices_cache_dir() -> Path:
    """Local-only cache for downloaded real prices (under gitignored data/)."""
    return Path.cwd() / "data" / "real"


def _prepare_data_source(data_source: str) -> dict:
    """Resolve the active data dir, date defaults and labels for the chosen source."""
    info = {
        "source": "sample",
        "dir": DEMO_DATA_DIR,
        "label": SYNTHETIC_LABEL,
        "synthetic": True,
        "through": None,
        "default_start": DEMO_START,
        "default_end": DEMO_END,
        "fallback_message": None,
    }
    if data_source != DATA_SOURCE_REAL:
        return info

    try:
        through = last_completed_us_session()
    except Exception:  # noqa: BLE001 - fall back to the sample, no stack trace
        info["fallback_message"] = REAL_FALLBACK_MESSAGE
        return info

    cache_dir = real_prices_cache_dir()
    ready = (
        st.session_state.get("_real_prices_through") == through
        and all((cache_dir / f"{sym}.csv").exists() for sym in ("SPY", "QQQ", "TLT"))
    )
    if not ready:
        if st.session_state.get("_real_prices_failed") == through:
            info["fallback_message"] = REAL_FALLBACK_MESSAGE
            return info
        try:
            fetch_data(
                ("SPY", "QQQ", "TLT"),
                start=REAL_DOWNLOAD_START,
                end=through,
                out_dir=cache_dir,
            )
        except Exception:  # noqa: BLE001 - fall back to the sample, no stack trace
            st.session_state["_real_prices_failed"] = through
            info["fallback_message"] = REAL_FALLBACK_MESSAGE
            return info
        st.session_state["_real_prices_through"] = through
        st.session_state.pop("_real_prices_failed", None)

    info.update(
        source="real",
        dir=cache_dir,
        label=f"Real prices through {through}",
        synthetic=False,
        through=through,
        default_start=REAL_START,
        default_end=through,
    )
    return info


def _fixture_hash() -> str:
    digest = hashlib.sha256()
    for path in sorted(DEMO_DATA_DIR.glob("*.csv")):
        digest.update(path.name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent.parent),
            capture_output=True,
            text=True,
            timeout=10,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _build_spec(
    seat, cfg, goal: str, risk: str, allowed_symbols: list[str], run_dir: Path
) -> tuple[StrategySpec, list[dict]]:
    messages = build_spec_prompt(goal, risk, allowed_symbols=allowed_symbols)
    (run_dir / "prompt.json").write_text(json.dumps(messages, indent=2), encoding="utf-8")
    budget = RunBudget(cfg.limits.max_calls_per_run)
    calls: list[dict] = []
    last_error = ""
    for attempt in range(1, MAX_BUILD_ATTEMPTS + 1):
        reply = call_seat(seat, messages, cfg.limits, budget)
        calls.append(
            {
                "role": "builder",
                "attempt": attempt,
                "seat": reply.seat,
                "requested_model": reply.requested_model,
                "returned_model": reply.returned_model,
                "usage": reply.usage,
            }
        )
        (run_dir / f"response_attempt{attempt}.txt").write_text(reply.text, encoding="utf-8")
        try:
            spec = StrategySpec.model_validate_json(extract_json(reply.text))
            return spec, calls
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            messages = messages + [
                {"role": "assistant", "content": reply.text},
                {
                    "role": "user",
                    "content": f"That JSON failed validation:\n{last_error}\nReturn only a corrected JSON object.",
                },
            ]
    raise ValueError(f"no valid spec after {MAX_BUILD_ATTEMPTS} attempts: {last_error}")


def _sum_usage(calls: list[dict]) -> dict:
    total = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0.0}
    for call in calls:
        usage = call.get("usage") or {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            if isinstance(usage.get(key), (int, float)):
                total[key] += int(usage[key])
        if isinstance(usage.get("cost"), (int, float)):
            total["cost"] += float(usage["cost"])
    return total


def _run_pipeline(
    goal: str,
    risk: str,
    start: str,
    end: str,
    allowed_symbols: list[str],
    data_dir: Path | None = None,
    data_source_info: dict | None = None,
) -> dict:
    load_dotenv(Path.cwd() / ".env", override=False)
    cfg = load_seats()
    seat = cfg.by_name("nexus")
    if not seat.available:
        raise RuntimeError(f"Nexus seat needs {seat.api_key_env} in .env")

    active_dir = Path(data_dir) if data_dir is not None else DEMO_DATA_DIR
    os.environ["KAIROSA_DATA_DIR"] = str(active_dir)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path("runs") / f"ui-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    with st.status("Running Kairosa...", expanded=True) as status:
        st.write(f"Asking Nexus (model `{seat.model}`) for a strategy spec...")
        spec, builder_calls = _build_spec(seat, cfg, goal, risk, allowed_symbols, run_dir)
        (run_dir / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        st.write(f"Spec: {spec.describe()}")

        strategy_source = render_strategy(spec)
        strategy_path = run_dir / "strategy.py"
        strategy_path.write_text(strategy_source, encoding="utf-8")
        check = check_strategy_source(strategy_source)
        (run_dir / "check.json").write_text(
            json.dumps({"ok": check.ok, "violations": check.violations}, indent=2), encoding="utf-8"
        )
        if not check.ok:
            raise RuntimeError("AST check failed: " + "; ".join(check.violations))

        st.write("Running base backtest on local daily data...")
        base_request = {
            "start": start,
            "end": end,
            "budget": 100_000.0,
            "fee_percent": 0.001,
            "benchmark_asset": "SPY",
            "parameters": {},
            "data_source": "bundled",
            "universe": list(spec.universe),
            "reference_symbol": spec.universe[0],
        }
        outcome = run_backtest_subprocess(strategy_path, base_request, run_dir, timeout_s=300)
        if not outcome.ok:
            raise RuntimeError(outcome.error or "base backtest failed")
        stats = outcome.stats or {}
        benchmarks = outcome.benchmarks or {}
        (run_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
        (run_dir / "benchmarks.json").write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
        base_verdict = evaluate_attack(
            stats, (benchmarks.get("buy_hold") or {}).get("stats") or {}, spec.max_drawdown_limit
        )

        st.write("Running the attack round: 5 Nexus calls, one backtest each...")
        attacks, attack_calls = run_attack_round(
            seat=seat,
            cfg=cfg,
            spec=spec,
            base_request=base_request,
            base_stats=stats,
            base_benchmarks=benchmarks,
            strategy_path=strategy_path,
            run_dir=run_dir,
            timeout_s=300,
            allowed_symbols=allowed_symbols,
            budget=RunBudget(cfg.limits.max_calls_per_run),
        )
        all_calls = list(builder_calls) + attack_calls
        source_info = data_source_info or {"synthetic": True, "through": None}
        if source_info.get("synthetic", True):
            data_info = {
                "label": SYNTHETIC_LABEL,
                "synthetic": True,
                "dir": str(DEMO_DATA_DIR),
                "fixture_sha256": _fixture_hash(),
                "symbols": list(allowed_symbols),
                "window": {"start": start, "end": end},
            }
        else:
            data_info = {
                "label": source_info["label"],
                "synthetic": False,
                "dir": str(active_dir),
                "through": source_info.get("through"),
                "symbols": list(allowed_symbols),
                "window": {"start": start, "end": end},
            }
        tokens = _sum_usage(all_calls)
        scoreboard = {
            "goal": goal,
            "risk": risk,
            "data": data_info,
            "spec": spec.model_dump(mode="json"),
            "base": {
                "start": start,
                "end": end,
                "fee_percent": base_request["fee_percent"],
                "data_source": "bundled",
                "stats": stats,
                "benchmarks": benchmarks,
                "max_drawdown_limit": spec.max_drawdown_limit,
                **base_verdict,
            },
            "attacks": attacks,
            "summary": {
                "total": len(attacks),
                "survived": sum(1 for a in attacks if a.get("status") == "survived"),
                "failed": sum(1 for a in attacks if a.get("status") == "failed"),
                "errors": sum(1 for a in attacks if a.get("status") == "error"),
            },
            "models": [
                {
                    "role": c["role"],
                    "requested_model": c["requested_model"],
                    "returned_model": c["returned_model"],
                }
                for c in all_calls
            ],
            "tokens": tokens,
        }
        (run_dir / "scoreboard.json").write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")

        cost_reported = any(
            isinstance((c.get("usage") or {}).get("cost"), (int, float)) for c in all_calls
        )
        receipt = {
            "receipt": f"{branding.PRODUCT_NAME} demo receipt",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "data_label": data_info["label"],
            "data": data_info,
            "git_commit": _git_commit(),
            "goal": goal,
            "risk": risk,
            "spec": spec.model_dump(mode="json"),
            "scoreboard": scoreboard,
            "returned_models": [m["returned_model"] for m in scoreboard["models"]],
            "tokens": tokens,
            "reported_or_estimated_cost": {
                "usd": tokens["cost"],
                "source": "reported by API usage.cost" if cost_reported else "unavailable",
            },
            "generation": {
                "mode": "live Nexus API call (online)",
                "seat": seat.name,
                "requested_model": seat.model,
                "base_url": seat.base_url,
            },
        }
        (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        status.update(label="Done", state="complete", expanded=False)

    return {"run_dir": str(run_dir.resolve()), "scoreboard": scoreboard}


def _load_example() -> tuple[str, StrategySpec]:
    """Load the checked-in, already-validated moving-average example spec."""
    data = json.loads(EXAMPLE_SPEC_PATH.read_text(encoding="utf-8"))
    return str(data["idea"]), StrategySpec.model_validate(data["spec"])


def _run_example(idea: str, spec: StrategySpec, start: str, end: str) -> dict:
    """Run the checked-in example on the synthetic fixture. No Nexus call, no API key."""
    # Try an example always uses the sample data, whatever data source is selected.
    previous_data_dir = os.environ.get("KAIROSA_DATA_DIR")
    os.environ["KAIROSA_DATA_DIR"] = str(DEMO_DATA_DIR)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path("runs") / f"ui-example-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    strategy_source = render_strategy(spec)
    strategy_path = run_dir / "strategy.py"
    strategy_path.write_text(strategy_source, encoding="utf-8")
    check = check_strategy_source(strategy_source)
    (run_dir / "check.json").write_text(
        json.dumps({"ok": check.ok, "violations": check.violations}, indent=2), encoding="utf-8"
    )
    if not check.ok:
        raise RuntimeError("AST check failed: " + "; ".join(check.violations))

    base_request = {
        "start": start,
        "end": end,
        "budget": 100_000.0,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled",
        "universe": list(spec.universe),
        "reference_symbol": spec.universe[0],
    }
    outcome = run_backtest_subprocess(strategy_path, base_request, run_dir, timeout_s=300)
    if not outcome.ok:
        raise RuntimeError(outcome.error or "example backtest failed")
    stats = outcome.stats or {}
    benchmarks = outcome.benchmarks or {}
    (run_dir / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (run_dir / "benchmarks.json").write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")
    base_verdict = evaluate_attack(
        stats, (benchmarks.get("buy_hold") or {}).get("stats") or {}, spec.max_drawdown_limit
    )

    data_info = {
        "label": SYNTHETIC_LABEL,
        "synthetic": True,
        "dir": str(DEMO_DATA_DIR),
        "fixture_sha256": _fixture_hash(),
        "symbols": sorted(spec.universe) + sorted(set(("SPY", "QQQ", "TLT")) - set(spec.universe)),
        "window": {"start": start, "end": end},
    }
    tokens = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "cost": 0.0}
    scoreboard = {
        "goal": idea,
        "risk": "medium",
        "data": data_info,
        "spec": spec.model_dump(mode="json"),
        "base": {
            "start": start,
            "end": end,
            "fee_percent": base_request["fee_percent"],
            "data_source": "bundled",
            "stats": stats,
            "benchmarks": benchmarks,
            "max_drawdown_limit": spec.max_drawdown_limit,
            **base_verdict,
        },
        "attacks": [],
        "summary": {"total": 0, "survived": 0, "failed": 0, "errors": 0},
        "models": [],
        "tokens": tokens,
        "example": True,
    }
    (run_dir / "scoreboard.json").write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
    receipt = {
        "receipt": f"{branding.PRODUCT_NAME} example receipt",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_label": SYNTHETIC_LABEL,
        "data": data_info,
        "git_commit": _git_commit(),
        "goal": idea,
        "risk": "medium",
        "spec": spec.model_dump(mode="json"),
        "scoreboard": scoreboard,
        "returned_models": [],
        "tokens": tokens,
        "reported_or_estimated_cost": {"usd": 0.0, "source": "no model calls"},
        "generation": {"mode": "checked-in example spec (no model calls)"},
    }
    (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    if previous_data_dir is None:
        os.environ.pop("KAIROSA_DATA_DIR", None)
    else:
        os.environ["KAIROSA_DATA_DIR"] = previous_data_dir
    return {"run_dir": str(run_dir.resolve()), "scoreboard": scoreboard}


def _pct(value) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "n/a"


def _num(value) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _render_result(result: dict) -> None:
    run_dir = Path(result["run_dir"])
    sb = result["scoreboard"]
    base = sb["base"]
    stats = base["stats"]
    benchmarks = base["benchmarks"]
    bh = benchmarks.get("buy_hold") or {}
    bh_symbol = bh.get("symbol", "benchmark")
    data = sb.get("data") or {}
    data_label = data.get("label", SYNTHETIC_LABEL)
    data_note = (
        "committed synthetic fixture, not real market data"
        if data.get("synthetic", True)
        else "daily prices downloaded to this computer"
    )

    st.subheader("Strategy spec")
    st.caption(f"Risk level: {sb['risk']}")
    st.code(json.dumps(sb["spec"], indent=2), language="json")

    st.subheader("Result: strategy vs buy-and-hold vs cash")
    st.caption(f"{data_label} — {data_note}")
    comparison = pd.DataFrame(
        [
            {
                "": "strategy",
                "cagr": _pct(stats.get("cagr")),
                "sharpe": _num(stats.get("sharpe")),
                "max_drawdown": _pct(stats.get("max_drawdown")),
                "total_return": _pct(stats.get("total_return")),
            },
            {
                "": f"buy-and-hold {bh_symbol}",
                "cagr": _pct((bh.get("stats") or {}).get("cagr")),
                "sharpe": _num((bh.get("stats") or {}).get("sharpe")),
                "max_drawdown": _pct((bh.get("stats") or {}).get("max_drawdown")),
                "total_return": _pct((bh.get("stats") or {}).get("total_return")),
            },
            {
                "": "cash",
                "cagr": _pct((benchmarks.get("cash", {}).get("stats") or {}).get("cagr")),
                "sharpe": _num((benchmarks.get("cash", {}).get("stats") or {}).get("sharpe")),
                "max_drawdown": _pct((benchmarks.get("cash", {}).get("stats") or {}).get("max_drawdown")),
                "total_return": _pct((benchmarks.get("cash", {}).get("stats") or {}).get("total_return")),
            },
        ]
    )
    st.dataframe(comparison, hide_index=True, width="stretch")

    verdict = "SURVIVED" if base.get("survived") else "FAILED"
    message = (
        f"Baseline verdict: {verdict} — beats buy-and-hold {bh_symbol} and stays within the "
        f"{base['max_drawdown_limit'] * 100:.0f}% max drawdown limit."
        if base.get("survived")
        else f"Baseline verdict: {verdict} — " + "; ".join(base.get("reasons") or [])
    )
    (st.success if base.get("survived") else st.error)(message)
    for reason in base.get("reasons") or []:
        st.write(f"- {reason}")

    equity_path = run_dir / "equity.csv"
    if equity_path.exists():
        equity = pd.read_csv(equity_path, parse_dates=["date"])
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=equity["date"], y=equity["strategy"], name="strategy", mode="lines"))
        fig.add_trace(
            go.Scatter(x=equity["date"], y=equity["buy_hold"], name=f"buy-and-hold {bh_symbol}", mode="lines")
        )
        fig.add_trace(go.Scatter(x=equity["date"], y=equity["cash"], name="cash", mode="lines",
                                 line={"dash": "dash"}))
        fig.update_layout(
            title=f"{data_label} — Equity over {base['start']} to {base['end']} (local daily data)",
            xaxis_title="Date",
            yaxis_title="Equity ($)",
            legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
            margin={"l": 10, "r": 10, "t": 60, "b": 10},
        )
        st.plotly_chart(fig, width="stretch")

    if not sb.get("attacks"):
        st.caption(f"{SYNTHETIC_LABEL} — example run: backtest only, no model calls or stress tests.")
        return

    st.subheader("Attack table")
    st.caption(
        f"{data_label} — an attack fails the strategy if the attacked backtest trails buy-and-hold "
        "of the base symbol or breaks its max drawdown limit. Model = the model Nexus returned for "
        "that attacker's call."
    )
    rows = []
    for attack in sb["attacks"]:
        attacker = attack.get("attacker") or {}
        model = attacker.get("returned_model") or "-"
        if attack.get("status") == "error":
            rows.append(
                {
                    "attack": attack["type"],
                    "model returned": model,
                    "change": "-",
                    "strategy": "-",
                    "buy&hold": "-",
                    "max_dd": "-",
                    "limit": f"{base['max_drawdown_limit'] * 100:.0f}%",
                    "result": "error",
                    "reasons": str(attack.get("error") or "")[:200],
                }
            )
            continue
        a_stats = attack.get("stats") or {}
        a_bh = ((attack.get("benchmarks") or {}).get("buy_hold") or {}).get("stats") or {}
        rows.append(
            {
                "attack": attack["type"],
                "model returned": model,
                "change": attack.get("description") or "",
                "strategy": _pct(a_stats.get("total_return")),
                "buy&hold": _pct(a_bh.get("total_return")),
                "max_dd": _pct(a_stats.get("max_drawdown")),
                "limit": f"{attack['max_drawdown_limit'] * 100:.0f}%",
                "result": "survived" if attack.get("survived") else "FAILED",
                "reasons": "; ".join(attack.get("reasons") or []),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    summary = sb["summary"]
    st.write(
        f"Survived {summary['survived']}/{summary['total']} attacks"
        + (f" ({summary['errors']} errors)" if summary.get("errors") else "")
    )

    with st.expander("Models and token usage"):
        st.dataframe(pd.DataFrame(sb["models"]), hide_index=True, width="stretch")
        tokens = sb["tokens"]
        st.write(
            f"Tokens: prompt {tokens['prompt_tokens']}, completion {tokens['completion_tokens']}, "
            f"total {tokens['total_tokens']} — cost ${tokens['cost']:.6f}"
        )
        st.caption(f"Artifacts: {run_dir}")


def main() -> None:
    st.set_page_config(page_title=branding.PRODUCT_NAME, layout="wide")
    st.title(branding.PRODUCT_NAME)
    st.caption(
        f"{branding.TAGLINE} — built on open-source Lumibot. {branding.DISCLAIMER}"
    )

    with st.sidebar:
        st.subheader("Settings")
        risk = st.selectbox("Risk level", RISK_CHOICES, index=1)
        data_source = st.radio(
            "Data source", [DATA_SOURCE_SAMPLE, DATA_SOURCE_REAL], index=0
        )
        source_info = _prepare_data_source(data_source)
        os.environ["KAIROSA_DATA_DIR"] = str(source_info["dir"])
        allowed_symbols = available_bundled_symbols()
        marker = (source_info["source"], source_info["through"])
        if st.session_state.get("_data_defaults_marker") != marker:
            st.session_state["bt_start"] = source_info["default_start"]
            st.session_state["bt_end"] = source_info["default_end"]
            st.session_state["_data_defaults_marker"] = marker
        start = st.text_input("Backtest start", key="bt_start")
        end = st.text_input("Backtest end", key="bt_end")
        st.caption("The built-in example uses synthetic prices for 2020.")
        st.subheader("Data")
        if source_info["fallback_message"]:
            st.warning(source_info["fallback_message"])
        if source_info["synthetic"]:
            if allowed_symbols:
                st.write(f"{SYNTHETIC_LABEL}: {', '.join(allowed_symbols)}")
                st.caption("Committed synthetic fixture packaged in kairosa/synthetic — not real market data.")
            else:
                st.error("Synthetic fixture not found in kairosa/synthetic.")
        else:
            st.write(f"Real prices through {source_info['through']}")
            st.caption("Downloaded daily prices stored on this computer in data/real (gitignored).")
        with st.expander("Known-pass regression example"):
            st.caption(
                "tests/fixtures/known_pass_spec.json is a regression example selected after "
                "screening about 825 specs on 2015-2024 data. It shows the stress test can "
                "change a verdict; it is not out-of-sample evidence."
            )

    example_clicked = st.button("Try an example", type="primary")
    if example_clicked:
        example_idea, _ = _load_example()
        st.session_state["idea_text"] = example_idea

    goal = st.text_area(
        "Trading idea (plain English)",
        key="idea_text",
        placeholder="e.g. Buy SPY when its 20-day moving average is above its 50-day moving average, "
        "and sell when it crosses below.",
        height=100,
    )
    run_clicked = st.button("Run", type="primary", disabled=not goal.strip() or not allowed_symbols)

    if example_clicked:
        try:
            example_idea, example_spec = _load_example()
            st.session_state["result"] = _run_example(
                example_idea, example_spec, DEMO_START, DEMO_END
            )
        except Exception as exc:  # noqa: BLE001 - show the failure in the UI
            st.session_state.pop("result", None)
            st.error(f"Example run failed: {exc}")
    elif run_clicked:
        load_dotenv(Path.cwd() / ".env", override=False)
        cfg = load_seats()
        try:
            seat = cfg.by_name("nexus")
        except KeyError:
            seat = None
        if seat is None or not seat.available:
            st.warning(
                "Running your own idea needs a Fireworks API key. Try an example works without one."
            )
        else:
            try:
                st.session_state["result"] = _run_pipeline(
                    goal.strip(),
                    risk,
                    start.strip(),
                    end.strip(),
                    allowed_symbols,
                    data_dir=source_info["dir"],
                    data_source_info=source_info,
                )
            except Exception as exc:  # noqa: BLE001 - show the failure in the UI
                st.session_state.pop("result", None)
                st.error(f"Run failed: {exc}")

    result = st.session_state.get("result")
    if result:
        _render_result(result)
    else:
        st.info("Describe an idea, pick a risk level, and press Run. "
                "Kairosa asks Nexus for a JSON strategy spec, backtests it locally, then attacks it.")
