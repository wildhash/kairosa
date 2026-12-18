"""Validated strategy spec.

The model returns only a JSON spec; a fixed template (kairosa/template.py)
turns the validated spec into a Lumibot strategy. This module defines the
schema and every allowed range.
"""
from __future__ import annotations

import re
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9.\-]{0,9}$")
SIGNAL_TYPES = ("ma_cross", "rsi_threshold", "momentum", "breakout")


class SpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MaCrossParams(SpecModel):
    fast: int = Field(ge=2, le=100, description="fast moving-average window in days")
    slow: int = Field(ge=3, le=250, description="slow moving-average window in days")

    @model_validator(mode="after")
    def _fast_below_slow(self) -> "MaCrossParams":
        if self.fast >= self.slow:
            raise ValueError("ma_cross: fast must be strictly less than slow")
        return self


class RsiThresholdParams(SpecModel):
    period: int = Field(ge=2, le=50, description="RSI lookback in days")
    buy_below: float = Field(ge=5, le=50, description="buy when RSI is below this")
    sell_above: float = Field(ge=50, le=95, description="sell when RSI is above this")

    @model_validator(mode="after")
    def _ordered(self) -> "RsiThresholdParams":
        if self.buy_below >= self.sell_above:
            raise ValueError("rsi_threshold: buy_below must be less than sell_above")
        return self


class MomentumParams(SpecModel):
    lookback: int = Field(ge=5, le=250, description="momentum lookback in days")
    buy_threshold: float = Field(ge=0.0, le=0.5, description="buy when lookback return exceeds this")
    sell_threshold: float = Field(ge=-0.5, le=0.0, description="sell when lookback return falls below this")

    @model_validator(mode="after")
    def _ordered(self) -> "MomentumParams":
        if self.sell_threshold >= self.buy_threshold:
            raise ValueError("momentum: sell_threshold must be less than buy_threshold")
        return self


class BreakoutParams(SpecModel):
    lookback: int = Field(ge=5, le=250, description="buy on a close above the prior N-day high")
    exit_lookback: int = Field(ge=2, le=100, description="sell on a close below the prior N-day low")

    @model_validator(mode="after")
    def _ordered(self) -> "BreakoutParams":
        if self.exit_lookback > self.lookback:
            raise ValueError("breakout: exit_lookback must be <= lookback")
        return self


class MaCrossSignal(SpecModel):
    type: Literal["ma_cross"]
    parameters: MaCrossParams


class RsiThresholdSignal(SpecModel):
    type: Literal["rsi_threshold"]
    parameters: RsiThresholdParams


class MomentumSignal(SpecModel):
    type: Literal["momentum"]
    parameters: MomentumParams


class BreakoutSignal(SpecModel):
    type: Literal["breakout"]
    parameters: BreakoutParams


Signal = Annotated[
    Union[MaCrossSignal, RsiThresholdSignal, MomentumSignal, BreakoutSignal],
    Field(discriminator="type"),
]


class ExitSpec(SpecModel):
    stop_loss_pct: float | None = Field(default=None, gt=0, le=0.5,
                                        description="close when price falls this fraction below entry")
    take_profit_pct: float | None = Field(default=None, gt=0, le=2.0,
                                          description="close when price rises this fraction above entry")


class PositionSizeSpec(SpecModel):
    fraction: float = Field(gt=0, le=1.0, description="share of portfolio value per position")
    max_positions: int = Field(ge=1, le=5, description="maximum number of simultaneous positions")


class StrategySpec(SpecModel):
    universe: list[str] = Field(min_length=1, max_length=5, description="ticker symbols to trade")
    signal: Signal
    exit: ExitSpec = Field(default_factory=ExitSpec)
    position_size: PositionSizeSpec
    max_drawdown_limit: float = Field(gt=0, lt=1, description="max allowed drawdown as a fraction of peak equity")

    @field_validator("universe")
    @classmethod
    def _clean_universe(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        for symbol in value:
            sym = symbol.strip().upper()
            if not SYMBOL_RE.match(sym):
                raise ValueError(f"invalid ticker symbol: {symbol!r}")
            if sym not in cleaned:
                cleaned.append(sym)
        return cleaned

    @model_validator(mode="after")
    def _positions_fit_universe(self) -> "StrategySpec":
        if self.position_size.max_positions > len(self.universe):
            raise ValueError("position_size.max_positions cannot exceed the number of symbols in universe")
        return self

    def describe(self) -> str:
        sig = self.signal
        params = ", ".join(f"{k}={v}" for k, v in sig.parameters.model_dump().items())
        return f"{sig.type}({params}) on {','.join(self.universe)}"
