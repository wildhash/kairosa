"""Generate the SYNTHETIC OHLCV fixtures in this directory.

These prices are deterministic math (no randomness) and are NOT real market
data. They exist only so tests can exercise the bundled-data code path
offline with small files.
"""
import math
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATES = pd.bdate_range("2020-01-01", "2020-12-31")

SERIES = {
    # symbol: (base, daily_drift, wave_amp, wave_period)
    "SPY": (100.0, 0.0005, 5.0, 15.0),
    "QQQ": (200.0, 0.0008, 8.0, 11.0),
    "TLT": (130.0, 0.0, 3.0, 20.0),
}


def main() -> None:
    for symbol, (base, drift, amp, period) in SERIES.items():
        closes = [base * (1.0 + drift) ** i + amp * math.sin(i / period) for i in range(len(DATES))]
        rows = []
        prev = closes[0]
        for i, close in enumerate(closes):
            open_ = prev
            high = max(open_, close) * 1.005
            low = min(open_, close) * 0.995
            rows.append({"date": DATES[i].date().isoformat(), "open": round(open_, 4),
                         "high": round(high, 4), "low": round(low, 4),
                         "close": round(close, 4), "volume": 1_000_000})
            prev = close
        pd.DataFrame(rows).to_csv(HERE / f"{symbol}.csv", index=False)
        print("wrote", symbol, len(rows), "synthetic rows")


if __name__ == "__main__":
    main()
