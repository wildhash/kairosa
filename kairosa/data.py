"""Bundled daily OHLCV data (SPY, QQQ, TLT, 2015-2024) so demos run offline."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

BUNDLED_SYMBOLS = ("SPY", "QQQ", "TLT")
BUNDLED_START = "2015-01-01"
BUNDLED_END = "2024-12-31"


def bundled_data_dir() -> Path:
    env = os.environ.get("KAIROSA_DATA_DIR")
    if env:
        return Path(env)
    repo_dir = Path(__file__).resolve().parent.parent / "data"
    if repo_dir.is_dir():
        return repo_dir
    return Path.cwd() / "data"


def available_bundled_symbols() -> list[str]:
    directory = bundled_data_dir()
    if not directory.is_dir():
        return []
    return sorted(p.stem.upper() for p in directory.glob("*.csv"))


def bundled_date_range() -> tuple[str, str] | None:
    """First and last date across the locally available bundled CSVs."""
    starts, ends = [], []
    for symbol in available_bundled_symbols():
        try:
            df = load_bundled_frame(symbol)
        except Exception:
            continue
        if len(df):
            starts.append(df.index.min())
            ends.append(df.index.max())
    if not starts:
        return None
    return (min(starts).strftime("%Y-%m-%d"), max(ends).strftime("%Y-%m-%d"))


def load_bundled_frame(symbol: str) -> pd.DataFrame:
    path = bundled_data_dir() / f"{symbol.upper()}.csv"
    if not path.exists():
        available = ", ".join(available_bundled_symbols()) or "none"
        raise FileNotFoundError(
            f"no bundled data for {symbol!r} in {bundled_data_dir()} (available: {available}); "
            "run `kairosa fetch-data` to download SPY, QQQ and TLT"
        )
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    df = df[["open", "high", "low", "close", "volume"]].astype(float)
    df = df.dropna()
    return df


def _download_yahoo(symbol: str, start: str, end_inclusive: str) -> pd.DataFrame:
    """Download daily auto-adjusted OHLCV from Yahoo via yfinance."""
    import yfinance as yf

    end_exclusive = (pd.Timestamp(end_inclusive) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    df = yf.download(
        symbol, start=start, end=end_exclusive, auto_adjust=True, progress=False, threads=False
    )
    if df is None or len(df) == 0:
        raise RuntimeError(f"yfinance returned no data for {symbol}")
    if getattr(df.columns, "nlevels", 1) > 1:
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
    df.columns = ["open", "high", "low", "close", "volume"]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "date"
    return df.dropna()


def last_completed_us_session(now=None) -> str:
    """Latest fully closed US equity (NYSE) session as YYYY-MM-DD.

    Uses America/New_York time and the 16:00 close: weekends and market
    holidays map back to the previous session, and before 16:00 ET on a
    trading day that session is not counted (never a partial session).
    """
    from datetime import datetime, time, timedelta
    from zoneinfo import ZoneInfo

    import pandas_market_calendars as mcal

    ny = ZoneInfo("America/New_York")
    if now is None:
        now_ny = datetime.now(ny)
    elif now.tzinfo is None:
        now_ny = now.replace(tzinfo=ny)
    else:
        now_ny = now.astimezone(ny)
    today = now_ny.date()
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(
        start_date=(today - timedelta(days=20)).isoformat(), end_date=today.isoformat()
    )
    sessions = [ts.date() for ts in schedule.index]
    if not sessions:
        raise RuntimeError("no NYSE session found near today")
    candidate = sessions[-1]
    if candidate == today and now_ny.time() < time(16, 0) and len(sessions) > 1:
        candidate = sessions[-2]
    return candidate.isoformat()


def fetch_data(
    symbols: tuple[str, ...] | list[str] = BUNDLED_SYMBOLS,
    start: str = BUNDLED_START,
    end: str = BUNDLED_END,
    out_dir: str | Path | None = None,
) -> list[dict]:
    """Download daily CSVs locally with yfinance. Returns one info dict per symbol."""
    directory = Path(out_dir) if out_dir else bundled_data_dir()
    directory.mkdir(parents=True, exist_ok=True)
    written: list[dict] = []
    for symbol in symbols:
        sym = symbol.strip().upper()
        df = _download_yahoo(sym, start, end)
        path = directory / f"{sym}.csv"
        df.to_csv(path, float_format="%.6f")
        written.append(
            {
                "symbol": sym,
                "path": str(path),
                "rows": int(len(df)),
                "first": str(df.index.min().date()),
                "last": str(df.index.max().date()),
            }
        )
    return written
