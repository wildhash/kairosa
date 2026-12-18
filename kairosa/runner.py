"""Subprocess entry point: load one strategy file and run headless backtests.

Invoked as: python -m kairosa.runner <strategy.py> <request.json> <result.json>
The parent process passes a scrubbed environment (no API keys) and enforces a timeout.

Runs the strategy, then buy-and-hold of the reference symbol, and reports cash
(0% return) over the same window so every result shows all three side by side.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from kairosa.template import render_buy_and_hold

CASH_STATS = {
    "cagr": 0.0,
    "volatility": 0.0,
    "sharpe": None,
    "max_drawdown": 0.0,
    "romad": None,
    "total_return": 0.0,
}


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _load_strategy_class(path: Path, expected_name: str | None = None):
    from lumibot.strategies import Strategy

    spec = importlib.util.spec_from_file_location(f"kairosa_generated_{path.stem}", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load strategy file: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    classes = [
        obj
        for obj in vars(module).values()
        if inspect.isclass(obj)
        and issubclass(obj, Strategy)
        and obj is not Strategy
        and obj.__module__ == module.__name__
    ]
    if expected_name:
        classes = [c for c in classes if c.__name__ == expected_name]
    if not classes:
        raise RuntimeError("no Strategy subclass found in generated file")
    if len(classes) > 1:
        raise RuntimeError(f"expected one Strategy subclass, found {len(classes)}")
    return classes[0]


def _extract_stats(results: dict) -> dict:
    """Read Lumibot's own stats keys; never recompute them."""
    stats: dict[str, Any] = {}
    for key in ("cagr", "volatility", "sharpe", "max_drawdown", "romad", "total_return"):
        value = results.get(key)
        if key == "max_drawdown" and isinstance(value, dict):
            stats["max_drawdown"] = _jsonable(value.get("drawdown"))
            stats["max_drawdown_date"] = _jsonable(value.get("date"))
        else:
            stats[key] = _jsonable(value)
    return stats


def _run_one(
    strategy_cls,
    datasource_cls,
    request: dict,
    workdir: Path,
    tag: str,
    extra_kwargs: dict,
) -> tuple[dict, Any]:
    from lumibot.entities import TradingFee

    fee_pct = float(request.get("fee_percent", 0.001))
    suffix = f"_{tag}" if tag else ""
    results, strategy = strategy_cls.run_backtest(
        datasource_cls,
        datetime.fromisoformat(request["start"]),
        datetime.fromisoformat(request["end"]),
        parameters=dict(request.get("parameters") or {}),
        budget=float(request.get("budget", 100_000)),
        benchmark_asset=request.get("benchmark_asset", "SPY"),
        buy_trading_fees=[TradingFee(percent_fee=fee_pct)],
        sell_trading_fees=[TradingFee(percent_fee=fee_pct)],
        show_plot=False,
        show_tearsheet=False,
        save_tearsheet=False,
        show_indicators=False,
        show_progress_bar=False,
        stats_file=str(workdir / f"stats{suffix}.csv"),
        trades_file=str(workdir / f"trades{suffix}.csv"),
        tearsheet_metrics_file=str(workdir / f"tearsheet_metrics{suffix}.json"),
        **extra_kwargs,
    )
    if not isinstance(results, dict):
        raise RuntimeError(f"backtest returned {type(results).__name__}, expected dict")
    return results, strategy


def _equity_series(strategy, budget: float) -> "pd.Series":
    """Portfolio value per day from Lumibot's own stats dataframe."""
    import pandas as pd

    df = getattr(strategy, "_strategy_returns_df", None)
    if df is None or "portfolio_value" not in getattr(df, "columns", []):
        return pd.Series(dtype=float)
    values = pd.to_numeric(df["portfolio_value"], errors="coerce").dropna()
    index = pd.to_datetime(values.index)
    if getattr(index, "tz", None) is not None:
        index = index.tz_localize(None)
    values.index = index.normalize()
    return values[~values.index.duplicated(keep="last")]


def _write_equity_csv(
    path: Path, strategy, bh_strategy, budget: float
) -> None:
    import pandas as pd

    strat = _equity_series(strategy, budget)
    bh = _equity_series(bh_strategy, budget)
    index = strat.index.union(bh.index).sort_values()
    frame = pd.DataFrame(index=index)
    frame["strategy"] = strat.reindex(index).ffill().bfill().fillna(budget)
    frame["buy_hold"] = bh.reindex(index).ffill().bfill().fillna(budget)
    frame["cash"] = float(budget)
    frame.index.name = "date"
    frame.to_csv(path, date_format="%Y-%m-%d")


def _build_datasource(request: dict) -> tuple[Any, dict]:
    data_source = str(request.get("data_source", "yahoo")).lower()
    if data_source == "bundled":
        from lumibot.backtesting import PandasDataBacktesting
        from lumibot.entities import Asset, Data

        from kairosa.data import available_bundled_symbols, load_bundled_frame

        available = available_bundled_symbols()
        needed = (
            [request.get("benchmark_asset", "SPY"), request.get("reference_symbol") or ""]
            + list(request.get("universe") or [])
        )
        missing = [s for s in dict.fromkeys(needed) if s and s.upper() not in available]
        if missing:
            raise ValueError(
                f"symbols not in bundled data: {', '.join(missing)} (available: {', '.join(available)})"
            )
        pandas_data = {}
        for symbol in available:
            asset = Asset(symbol, Asset.AssetType.STOCK)
            pandas_data[asset] = Data(asset, load_bundled_frame(symbol), timestep="day")
        return PandasDataBacktesting, {"pandas_data": pandas_data}

    from lumibot.backtesting import YahooDataBacktesting

    return YahooDataBacktesting, {}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 3:
        print("usage: python -m kairosa.runner <strategy.py> <request.json> <result.json>", file=sys.stderr)
        return 2

    strategy_path = Path(argv[0]).resolve()
    request = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    result_path = Path(argv[2]).resolve()
    workdir = result_path.parent

    try:
        datasource_cls, extra_kwargs = _build_datasource(request)
        strategy_cls = _load_strategy_class(strategy_path)
        results, strategy = _run_one(strategy_cls, datasource_cls, request, workdir, "", extra_kwargs)

        reference_symbol = (
            request.get("reference_symbol")
            or (list(request.get("universe") or []) or [request.get("benchmark_asset", "SPY")])[0]
        )
        bh_path = workdir / "buy_and_hold.py"
        bh_path.write_text(render_buy_and_hold(reference_symbol), encoding="utf-8")
        bh_cls = _load_strategy_class(bh_path, expected_name="BuyAndHold")
        bh_results, bh_strategy = _run_one(
            bh_cls, datasource_cls, request, workdir, "buy_hold", extra_kwargs
        )
        _write_equity_csv(
            workdir / "equity.csv", strategy, bh_strategy, float(request.get("budget", 100_000))
        )

        payload: dict[str, Any] = {
            "ok": True,
            "stats": _extract_stats(results),
            "benchmarks": {
                "buy_hold": {"symbol": reference_symbol, "stats": _extract_stats(bh_results)},
                "cash": {"stats": dict(CASH_STATS)},
            },
            "equity_file": "equity.csv",
            "result_keys": sorted(str(k) for k in results.keys()),
        }
    except Exception as exc:  # noqa: BLE001 - report any failure back to the parent
        payload = {
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }

    result_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return 0 if payload["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
