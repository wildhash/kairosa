"""Fixed Lumibot strategy template.

The model never writes Python in the default path. It returns a JSON spec
validated by kairosa.spec; render_strategy() embeds that spec into this
trusted template, which implements every allowed signal type.
"""
from __future__ import annotations

import pprint

from kairosa.spec import StrategySpec

TEMPLATE = '''"""Strategy rendered from a validated Kairosa spec by the fixed template."""

from lumibot.strategies import Strategy


class Strategy(Strategy):
    parameters = {
        "spec": __SPEC_JSON__,
    }

    def initialize(self):
        self.sleeptime = "1D"
        self._entry_price = {}
        self._peak_value = None
        self._halted = False

    # ------------------------------------------------------------------ data
    def _history(self, symbol, length):
        bars = self.get_historical_prices(symbol, length, timestep="day")
        if bars is None:
            return None
        df = bars.df
        if df is None or len(df) < length:
            return None
        return df

    @staticmethod
    def _rsi(closes, period):
        delta = closes.diff()
        gain = delta.clip(lower=0.0)
        loss = -delta.clip(upper=0.0)
        avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
        last_gain = float(avg_gain.iloc[-1])
        last_loss = float(avg_loss.iloc[-1])
        if last_gain != last_gain or last_loss != last_loss:
            return None
        if last_loss == 0.0:
            return 100.0
        rs = last_gain / last_loss
        return float(100.0 - 100.0 / (1.0 + rs))

    # ---------------------------------------------------------------- signals
    def _signal(self, symbol):
        """Return 1 (enter long), -1 (exit long), 0 (hold) or None (no data)."""
        sig = self.parameters["spec"]["signal"]
        kind = sig["type"]
        p = sig["parameters"]

        if kind == "ma_cross":
            fast = int(p["fast"])
            slow = int(p["slow"])
            df = self._history(symbol, slow)
            if df is None:
                return None
            closes = df["close"].astype(float)
            fast_ma = float(closes.iloc[-fast:].mean())
            slow_ma = float(closes.iloc[-slow:].mean())
            if fast_ma > slow_ma:
                return 1
            if fast_ma < slow_ma:
                return -1
            return 0

        if kind == "rsi_threshold":
            period = int(p["period"])
            df = self._history(symbol, period + 1)
            if df is None:
                return None
            rsi = self._rsi(df["close"].astype(float), period)
            if rsi is None:
                return None
            if rsi < float(p["buy_below"]):
                return 1
            if rsi > float(p["sell_above"]):
                return -1
            return 0

        if kind == "momentum":
            lookback = int(p["lookback"])
            df = self._history(symbol, lookback + 1)
            if df is None:
                return None
            closes = df["close"].astype(float)
            base = float(closes.iloc[-lookback - 1])
            if base <= 0:
                return None
            mom = float(closes.iloc[-1]) / base - 1.0
            if mom > float(p["buy_threshold"]):
                return 1
            if mom < float(p["sell_threshold"]):
                return -1
            return 0

        if kind == "breakout":
            lookback = int(p["lookback"])
            exit_lookback = int(p["exit_lookback"])
            df = self._history(symbol, lookback + 1)
            if df is None:
                return None
            prior = df.iloc[-lookback - 1:-1]
            last_close = float(df["close"].iloc[-1])
            if last_close > float(prior["high"].max()):
                return 1
            recent = df.iloc[-exit_lookback - 1:-1]
            if last_close < float(recent["low"].min()):
                return -1
            return 0

        return None

    # ----------------------------------------------------------------- orders
    def _is_held(self, symbol):
        pos = self.get_position(symbol)
        return pos is not None and pos.quantity is not None and pos.quantity > 0

    def _close(self, symbol, reason):
        self.close_position(symbol, fraction=1.0)
        self._entry_price.pop(symbol, None)
        self.log_message(f"SELL {symbol} ({reason})")

    def on_trading_iteration(self):
        if self._halted:
            return

        spec = self.parameters["spec"]
        universe = spec["universe"]
        exit_cfg = spec["exit"]
        stop_loss = exit_cfg.get("stop_loss_pct")
        take_profit = exit_cfg.get("take_profit_pct")
        fraction = float(spec["position_size"]["fraction"])
        max_positions = int(spec["position_size"]["max_positions"])
        dd_limit = float(spec["max_drawdown_limit"])

        pv = self.portfolio_value
        if pv is None or pv <= 0:
            return
        if self._peak_value is None or pv > self._peak_value:
            self._peak_value = pv
        if (self._peak_value - pv) / self._peak_value >= dd_limit:
            for symbol in universe:
                if self._is_held(symbol):
                    self._close(symbol, "max drawdown limit")
            self._halted = True
            self.log_message(f"HALT: max drawdown limit {dd_limit:.2%} reached")
            return

        for symbol in universe:
            price = self.get_last_price(symbol)
            if price is None or price <= 0:
                continue
            held = self._is_held(symbol)

            if held:
                entry = float(self._entry_price.get(symbol, price))
                if stop_loss and price <= entry * (1.0 - float(stop_loss)):
                    self._close(symbol, "stop loss")
                    continue
                if take_profit and price >= entry * (1.0 + float(take_profit)):
                    self._close(symbol, "take profit")
                    continue

            action = self._signal(symbol)
            if action is None:
                continue

            if action > 0 and not held:
                open_count = sum(1 for s in universe if self._is_held(s))
                if open_count >= max_positions:
                    continue
                cash = self.get_cash()
                if cash is None or cash <= 0:
                    continue
                budget = min(pv * fraction, cash * 0.995)
                qty = int(budget // price)
                if qty >= 1:
                    order = self.create_order(symbol, quantity=qty, side="buy")
                    self.submit_order(order)
                    self._entry_price[symbol] = float(price)
                    self.log_message(f"BUY {qty} {symbol} @ {price:.2f}")
            elif action < 0 and held:
                self._close(symbol, "signal")
'''


def render_strategy(spec: StrategySpec) -> str:
    """Turn a validated spec into Lumibot strategy source code."""
    literal = pprint.pformat(
        spec.model_dump(mode="json"), indent=4, sort_dicts=False, width=100
    ).replace("\n", "\n        ")
    return TEMPLATE.replace("__SPEC_JSON__", literal)


BUY_AND_HOLD_TEMPLATE = '''"""Buy-and-hold baseline rendered by Kairosa for the same backtest window."""

from lumibot.strategies import Strategy


class BuyAndHold(Strategy):
    parameters = {"symbol": __SYMBOL__}

    def initialize(self):
        self.sleeptime = "1D"

    def on_trading_iteration(self):
        symbol = self.parameters["symbol"]
        if self.get_position(symbol) is not None:
            return
        price = self.get_last_price(symbol)
        if price is None or price <= 0:
            return
        cash = self.get_cash()
        if cash is None or cash <= 0:
            return
        qty = int((cash * 0.995) // price)
        if qty >= 1:
            order = self.create_order(symbol, quantity=qty, side="buy")
            self.submit_order(order)
'''


def render_buy_and_hold(symbol: str) -> str:
    return BUY_AND_HOLD_TEMPLATE.replace("__SYMBOL__", repr(symbol.upper()))
