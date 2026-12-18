"""kairosa command line."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from pydantic import ValidationError

from kairosa import branding
from kairosa.backtest import run_backtest_subprocess
from kairosa.check import check_strategy_source
from kairosa.config import Seat, SeatConfig, load_seats
from kairosa.prompts import build_spec_prompt
from kairosa.seats import RunBudget, SeatUnavailable, call_seat, extract_json
from kairosa.spec import StrategySpec
from kairosa.template import render_strategy

RISK_CHOICES = ("low", "medium", "high")
MAX_BUILD_ATTEMPTS = 2


def _fmt_pct(value) -> str:
    try:
        return f"{float(value) * 100:.2f}%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_num(value) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "n/a"


def _print_call(call: dict) -> None:
    print(
        f"[{branding.PRODUCT_NAME}] seat={call['seat']} requested_model={call['requested_model']} "
        f"returned_model={call['returned_model']}"
    )
    usage = call.get("usage") or {}
    if usage:
        cost = usage.get("cost")
        cost_part = f" cost=${cost:.6f}" if isinstance(cost, (int, float)) else ""
        print(
            f"[{branding.PRODUCT_NAME}] tokens: prompt={usage.get('prompt_tokens')} "
            f"completion={usage.get('completion_tokens')} total={usage.get('total_tokens')}{cost_part}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=branding.PACKAGE_NAME,
        description=f"{branding.PRODUCT_NAME}: plain-English trading idea -> backtested Lumibot strategy. "
        f"{branding.DISCLAIMER}",
    )
    parser.add_argument("goal", nargs="?", help="plain-English trading goal")
    parser.add_argument("--risk", choices=RISK_CHOICES, default="medium", help="risk level (default: medium)")
    parser.add_argument("--start", default="2023-01-01", help="backtest start date YYYY-MM-DD")
    parser.add_argument("--end", default="2024-12-31", help="backtest end date YYYY-MM-DD")
    parser.add_argument("--budget", type=float, default=100_000.0, help="starting budget (default: 100000)")
    parser.add_argument("--seat", default="nexus", help="model seat name from seats.yaml (default: nexus)")
    parser.add_argument("--out", default=None, help="output directory (default: runs/<UTC timestamp>)")
    parser.add_argument("--timeout", type=int, default=300, help="backtest subprocess timeout in seconds")
    parser.add_argument(
        "--strategy-file",
        default=None,
        help="skip the model and use this existing strategy file (for testing the backtest path)",
    )
    parser.add_argument(
        "--bundled",
        action="store_true",
        help="use bundled offline daily data (SPY, QQQ, TLT, 2015-2024) instead of Yahoo",
    )
    parser.add_argument(
        "--no-attacks",
        action="store_true",
        help="skip the attack round (by default five attackers each propose a JSON change and get their own backtest)",
    )
    parser.add_argument(
        "--patch",
        action="store_true",
        help="run one developer patch round tuned on 2015-2021 only, then score it once on 2022-2024",
    )
    parser.add_argument("--version", action="version", version=f"{branding.PRODUCT_NAME} 0.1.0")
    return parser


def _get_seat(cfg: SeatConfig, name: str) -> Seat | None:
    try:
        seat = cfg.by_name(name)
    except KeyError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    if not seat.available:
        print(
            f"error: seat {seat.name!r} has no key; set {seat.api_key_env} in .env or the environment",
            file=sys.stderr,
        )
        return None
    return seat


def _build_spec(
    seat: Seat,
    cfg: SeatConfig,
    goal: str,
    risk: str,
    run_dir: Path,
    allowed_symbols: list[str] | None = None,
) -> tuple[StrategySpec, list[dict]]:
    """Ask the seat for a JSON spec; validate it and retry once on failure."""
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
        _print_call(calls[-1])
        (run_dir / f"response_attempt{attempt}.txt").write_text(reply.text, encoding="utf-8")
        try:
            spec = StrategySpec.model_validate_json(extract_json(reply.text))
            return spec, calls
        except (ValidationError, ValueError) as exc:
            last_error = str(exc)
            print(f"[{branding.PRODUCT_NAME}] spec attempt {attempt} failed validation", file=sys.stderr)
            messages = messages + [
                {"role": "assistant", "content": reply.text},
                {
                    "role": "user",
                    "content": f"That JSON failed validation:\n{last_error}\nReturn only a corrected JSON object.",
                },
            ]

    raise ValueError(f"no valid spec after {MAX_BUILD_ATTEMPTS} attempts: {last_error}")


def _run(args: argparse.Namespace) -> int:
    load_dotenv(Path.cwd() / ".env", override=False)

    if not args.strategy_file and not args.goal:
        print("error: provide a goal, or --strategy-file", file=sys.stderr)
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.out) if args.out else Path("runs") / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    calls: list[dict] = []
    universe: list[str] = []
    spec: StrategySpec | None = None
    allowed_symbols: list[str] | None = None
    if args.strategy_file:
        strategy_source = Path(args.strategy_file).read_text(encoding="utf-8")
        seat_info = {"source": str(args.strategy_file)}
    else:
        cfg = load_seats()
        seat = _get_seat(cfg, args.seat)
        if seat is None:
            return 2
        if args.bundled:
            from kairosa.data import available_bundled_symbols

            allowed_symbols = available_bundled_symbols()
            if not allowed_symbols:
                print("error: --bundled set but no bundled CSVs found in data/", file=sys.stderr)
                return 2
        try:
            spec, calls = _build_spec(
                seat, cfg, args.goal, args.risk, run_dir, allowed_symbols=allowed_symbols
            )
            (run_dir / "spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
            print(f"[{branding.PRODUCT_NAME}] spec: {spec.describe()}")
            universe = list(spec.universe)
            strategy_source = render_strategy(spec)
        except (SeatUnavailable, RuntimeError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

        last = calls[-1]
        seat_info = {
            "seat": last["seat"],
            "requested_model": last["requested_model"],
            "returned_model": last["returned_model"],
            "usage": last["usage"],
            "calls": calls,
        }
        (run_dir / "seat.json").write_text(json.dumps(seat_info, indent=2), encoding="utf-8")

    strategy_path = run_dir / "strategy.py"
    strategy_path.write_text(strategy_source, encoding="utf-8")

    check = check_strategy_source(strategy_source)
    (run_dir / "check.json").write_text(
        json.dumps({"ok": check.ok, "violations": check.violations}, indent=2), encoding="utf-8"
    )
    if not check.ok:
        print("AST check failed; generated strategy was not executed:", file=sys.stderr)
        for violation in check.violations:
            print(f"  - {violation}", file=sys.stderr)
        return 1

    request = {
        "start": args.start,
        "end": args.end,
        "budget": args.budget,
        "fee_percent": 0.001,
        "benchmark_asset": "SPY",
        "parameters": {},
        "data_source": "bundled" if args.bundled else "yahoo",
        "universe": universe,
        "reference_symbol": universe[0] if universe else "SPY",
    }
    outcome = run_backtest_subprocess(strategy_path, request, run_dir, timeout_s=args.timeout)
    if not outcome.ok:
        print(f"backtest failed: {outcome.error}", file=sys.stderr)
        if outcome.stderr:
            print(outcome.stderr[-2000:], file=sys.stderr)
        return 1

    stats = outcome.stats or {}
    benchmarks = outcome.benchmarks or {}
    (run_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (run_dir / "benchmarks.json").write_text(json.dumps(benchmarks, indent=2), encoding="utf-8")

    data_label = "bundled CSV daily data" if args.bundled else "Yahoo daily data"
    print()
    print(f"Backtest {args.start} to {args.end} ({data_label}, benchmark SPY, 0.1% fees per side)")
    _print_comparison(stats, benchmarks)
    print(f"  artifacts     {run_dir}")

    if spec is not None and not args.no_attacks:
        _run_attacks(
            args=args,
            spec=spec,
            base_request=request,
            base_stats=stats,
            base_benchmarks=benchmarks,
            strategy_path=strategy_path,
            run_dir=run_dir,
            allowed_symbols=allowed_symbols,
            builder_calls=calls,
            timeout_s=args.timeout,
        )

    if spec is not None and args.patch:
        _run_patch(
            args=args,
            spec=spec,
            base_request=request,
            strategy_path=strategy_path,
            run_dir=run_dir,
            allowed_symbols=allowed_symbols,
            timeout_s=args.timeout,
        )

    print(f"\n{branding.DISCLAIMER}")
    return 0


def _run_patch(
    args: argparse.Namespace,
    spec: StrategySpec,
    base_request: dict,
    strategy_path: Path,
    run_dir: Path,
    allowed_symbols: list[str] | None,
    timeout_s: int,
) -> dict:
    from kairosa.patcher import run_patch_round
    from kairosa.seats import RunBudget

    cfg = load_seats()
    seat = cfg.by_name(args.seat)
    result = run_patch_round(
        seat=seat,
        cfg=cfg,
        spec=spec,
        base_request=base_request,
        strategy_path=strategy_path,
        run_dir=run_dir,
        timeout_s=timeout_s,
        allowed_symbols=allowed_symbols,
        budget=RunBudget(cfg.limits.max_calls_per_run),
    )
    (run_dir / "patch.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    _print_patch(result)
    return result


def _print_patch(result: dict) -> None:
    train = result["training_window"]
    test = result["test_window"]
    print()
    print(
        f"Developer patch round (tuned on {train['start']}..{train['end']} only; "
        f"holdout {test['start']}..{test['end']} never shown to the patcher)"
    )
    if not result.get("ok"):
        print(f"  patcher failed: {result.get('error')}")
        return
    patcher_model = (result.get("calls") or [{}])[-1].get("returned_model") or "-"
    header = (
        f"  {'window':<6} {'version':<9} {'model':<32} {'cagr':>8} {'sharpe':>7} "
        f"{'max_dd':>8} {'limit':>7} {'total_return':>13} {'buy&hold':>10}  verdict"
    )
    print(header)
    for window_key in ("train", "test"):
        for version in ("original", "patched"):
            entry = result[version][window_key]
            stats = entry["stats"]
            bh_stats = ((entry.get("benchmarks") or {}).get("buy_hold") or {}).get("stats") or {}
            verdict = entry["verdict"]
            model = "-" if version == "original" else patcher_model[:32]
            verdict_text = "survived" if verdict["survived"] else "FAILED: " + "; ".join(verdict["reasons"])
            print(
                f"  {window_key:<6} {version:<9} {model:<32} "
                f"{_fmt_pct(stats.get('cagr')):>8} {_fmt_num(stats.get('sharpe')):>7} "
                f"{_fmt_pct(stats.get('max_drawdown')):>8} {entry['max_drawdown_limit'] * 100:>6.1f}% "
                f"{_fmt_pct(stats.get('total_return')):>13} {_fmt_pct(bh_stats.get('total_return')):>10}  "
                f"{verdict_text}"
            )


def _run_attacks(
    args: argparse.Namespace,
    spec: StrategySpec,
    base_request: dict,
    base_stats: dict,
    base_benchmarks: dict,
    strategy_path: Path,
    run_dir: Path,
    allowed_symbols: list[str] | None,
    builder_calls: list[dict],
    timeout_s: int,
) -> dict:
    from kairosa.attacks import run_attack_round
    from kairosa.seats import RunBudget

    cfg = load_seats()
    seat = cfg.by_name(args.seat)
    budget = RunBudget(cfg.limits.max_calls_per_run)
    attacks, calls = run_attack_round(
        seat=seat,
        cfg=cfg,
        spec=spec,
        base_request=base_request,
        base_stats=base_stats,
        base_benchmarks=base_benchmarks,
        strategy_path=strategy_path,
        run_dir=run_dir,
        timeout_s=timeout_s,
        allowed_symbols=allowed_symbols,
        budget=budget,
    )

    base_verdict = _evaluate_base(base_stats, base_benchmarks, spec.max_drawdown_limit)
    all_calls = list(builder_calls) + calls
    scoreboard = {
        "goal": args.goal,
        "risk": args.risk,
        "spec": spec.model_dump(mode="json"),
        "base": {
            "start": base_request["start"],
            "end": base_request["end"],
            "fee_percent": base_request.get("fee_percent"),
            "data_source": base_request.get("data_source"),
            "stats": base_stats,
            "benchmarks": base_benchmarks,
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
        "tokens": _sum_usage(all_calls),
    }
    (run_dir / "scoreboard.json").write_text(json.dumps(scoreboard, indent=2), encoding="utf-8")
    _print_scoreboard(scoreboard)
    return scoreboard


def _evaluate_base(stats: dict, benchmarks: dict, limit: float) -> dict:
    from kairosa.attacks import evaluate_attack

    bh_stats = (benchmarks.get("buy_hold") or {}).get("stats") or {}
    return evaluate_attack(stats, bh_stats, limit)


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


def _print_scoreboard(scoreboard: dict) -> None:
    base = scoreboard["base"]
    summary = scoreboard["summary"]
    print()
    print("Attack scoreboard (an attack fails the strategy if it trails buy-and-hold or breaks its max drawdown limit)")
    header = (
        f"  {'attack':<9} {'model':<34} {'change':<28} {'strategy':>9} {'buy&hold':>9} "
        f"{'max_dd':>8} {'limit':>7}  result"
    )
    print(header)
    for attack in scoreboard["attacks"]:
        if attack.get("status") == "error":
            model = ((attack.get("attacker") or {}).get("returned_model") or "-")[:34]
            print(
                f"  {attack['type']:<9} {model:<34} {'-':<28} {'-':>9} {'-':>9} {'-':>8} "
                f"{base['max_drawdown_limit'] * 100:>6.1f}%  error: {str(attack.get('error'))[:60]}"
            )
            continue
        stats = attack.get("stats") or {}
        bh_stats = ((attack.get("benchmarks") or {}).get("buy_hold") or {}).get("stats") or {}
        model = ((attack.get("attacker") or {}).get("returned_model") or "-")[:34]
        change = str(attack.get("description") or "")[:28]
        if attack["survived"]:
            result = "survived"
        else:
            result = "FAILED: " + "; ".join(attack.get("reasons") or [])
        print(
            f"  {attack['type']:<9} {model:<34} {change:<28} "
            f"{_fmt_pct(stats.get('total_return')):>9} {_fmt_pct(bh_stats.get('total_return')):>9} "
            f"{_fmt_pct(stats.get('max_drawdown')):>8} {attack['max_drawdown_limit'] * 100:>6.1f}%  {result}"
        )
    print(
        f"  survived {summary['survived']}/{summary['total']}"
        + (f", errors {summary['errors']}" if summary["errors"] else "")
        + f"; base strategy: {'survived' if base['survived'] else 'FAILED: ' + '; '.join(base['reasons'])}"
    )


def _print_comparison(stats: dict, benchmarks: dict) -> None:
    """Three rows for the same window: strategy, buy-and-hold of the same symbol, cash."""
    bh = benchmarks.get("buy_hold") or {}
    bh_symbol = bh.get("symbol", "benchmark")
    rows = [
        ("strategy", stats),
        (f"buy-and-hold {bh_symbol}", bh.get("stats") or {}),
        ("cash", (benchmarks.get("cash") or {}).get("stats") or {}),
    ]
    header = f"  {'':<20} {'cagr':>9} {'sharpe':>8} {'max_drawdown':>14} {'total_return':>14}"
    print(header)
    for label, row in rows:
        print(
            f"  {label:<20} {_fmt_pct(row.get('cagr')):>9} {_fmt_num(row.get('sharpe')):>8} "
            f"{_fmt_pct(row.get('max_drawdown')):>14} {_fmt_pct(row.get('total_return')):>14}"
        )


def _fetch_data(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(
        prog=f"{branding.PACKAGE_NAME} fetch-data",
        description="Download daily SPY, QQQ and TLT CSVs locally with yfinance for --bundled runs.",
    )
    parser.add_argument("--symbols", default="SPY,QQQ,TLT", help="comma-separated tickers (default: SPY,QQQ,TLT)")
    parser.add_argument("--start", default="2015-01-01", help="start date YYYY-MM-DD")
    parser.add_argument("--end", default="2024-12-31", help="end date YYYY-MM-DD (inclusive)")
    parser.add_argument("--out", default=None, help="output directory (default: data/)")
    args = parser.parse_args(argv)

    from kairosa.data import fetch_data

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    if not symbols:
        print("error: no symbols given", file=sys.stderr)
        return 2
    try:
        written = fetch_data(symbols, args.start, args.end, args.out)
    except Exception as exc:  # noqa: BLE001 - report download failures clearly
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for info in written:
        print(
            f"[{branding.PRODUCT_NAME}] wrote {info['path']} "
            f"({info['rows']} rows, {info['first']} to {info['last']})"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "fetch-data":
        return _fetch_data(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    return _run(args)


if __name__ == "__main__":
    raise SystemExit(main())
