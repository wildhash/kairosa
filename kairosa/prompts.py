"""Prompts for the builder seat."""
from __future__ import annotations

RISK_GUIDANCE = {
    "low": (
        "Low risk: prioritize capital preservation. Small position sizes, "
        "defensive universe (broad ETFs or large caps), tight stop-losses, "
        "and stay in cash when the trend is unclear."
    ),
    "medium": (
        "Medium risk: balance growth and drawdown control. Moderate position "
        "sizes, a liquid large-cap or ETF universe, and clear exit rules."
    ),
    "high": (
        "High risk: pursue aggressive growth. Concentrated positions and "
        "momentum-oriented entries are acceptable, but every position must "
        "still have an explicit exit rule."
    ),
}

SPEC_SYSTEM_PROMPT = """You design rules-based trading strategies as JSON specs for the open-source Lumibot backtesting framework.

Return exactly ONE JSON object and nothing else (no prose, no markdown fences).

Schema (strict: no extra keys anywhere):
{
  "universe": ["SPY"],                  // 1-5 uppercase US stock/ETF tickers
  "signal": {                           // exactly one of the four types below
    "type": "ma_cross",
    "parameters": {"fast": 20, "slow": 50}
  },
  "exit": {
    "stop_loss_pct": 0.05,              // number in (0, 0.5] or null
    "take_profit_pct": null             // number in (0, 2.0] or null
  },
  "position_size": {
    "fraction": 0.9,                    // number in (0, 1]: share of portfolio per position
    "max_positions": 1                  // integer 1-5 and <= number of symbols in universe
  },
  "max_drawdown_limit": 0.2             // number in (0, 1)
}

Signal types and their parameters:
- "ma_cross": {"fast": int 2..100, "slow": int 3..250} with fast < slow.
  Buys when the fast simple moving average is above the slow one; sells when it is below.
- "rsi_threshold": {"period": int 2..50, "buy_below": number 5..50, "sell_above": number 50..95}
  with buy_below < sell_above. Buys when RSI < buy_below; sells when RSI > sell_above.
- "momentum": {"lookback": int 5..250, "buy_threshold": number 0..0.5, "sell_threshold": number -0.5..0}
  with sell_threshold < buy_threshold. Buys when the lookback return is above buy_threshold;
  sells when it falls below sell_threshold.
- "breakout": {"lookback": int 5..250, "exit_lookback": int 2..100} with exit_lookback <= lookback.
  Buys on a close above the prior lookback-day high; sells on a close below the prior exit_lookback-day low.

Rules:
- Long-only, daily bars, whole shares, deterministic and rules-based.
- The engine also exits on stop_loss_pct / take_profit_pct if set, and halts when drawdown from peak
  equity reaches max_drawdown_limit.
- Pick liquid US-listed stocks or ETFs that exist on Yahoo Finance for the backtest window.
- Choose max_drawdown_limit consistent with the requested risk level.
"""


def build_spec_prompt(
    goal: str, risk: str, allowed_symbols: list[str] | None = None
) -> list[dict[str, str]]:
    guidance = RISK_GUIDANCE.get(risk, RISK_GUIDANCE["medium"])
    user = (
        f"Trading idea (plain English): {goal}\n"
        f"Risk level: {risk}. {guidance}\n\n"
        "Return only the JSON spec that best implements this idea."
    )
    if allowed_symbols:
        user += (
            "\nThe backtest uses bundled offline data, so the universe may only contain: "
            f"{', '.join(allowed_symbols)}."
        )
    return [
        {"role": "system", "content": SPEC_SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]
