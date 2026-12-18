"""Model seat clients and per-run call budget."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kairosa.config import Limits, Seat


class SeatUnavailable(RuntimeError):
    """Seat has no API key configured."""


class SeatUnsupported(RuntimeError):
    """Seat family has no client implementation yet."""


class BudgetExceeded(RuntimeError):
    """Per-run call cap reached."""


@dataclass
class SeatReply:
    seat: str
    requested_model: str
    returned_model: str | None
    text: str
    usage: dict[str, Any] = field(default_factory=dict)


@dataclass
class RunBudget:
    max_calls: int
    calls_used: int = 0

    def consume(self) -> None:
        if self.calls_used >= self.max_calls:
            raise BudgetExceeded(f"call cap reached ({self.max_calls} calls per run)")
        self.calls_used += 1


def call_seat(
    seat: Seat,
    messages: list[dict[str, str]],
    limits: Limits,
    budget: RunBudget,
) -> SeatReply:
    """Ask one seat for a completion. Caps tokens per call and calls per run."""
    if not seat.available:
        raise SeatUnavailable(f"seat {seat.name!r} has no key in {seat.api_key_env}")
    budget.consume()

    if seat.family in ("fireworks", "openai"):
        return _call_openai_compatible(seat, messages, limits)
    raise SeatUnsupported(f"seat family {seat.family!r} is not implemented yet")


def _call_openai_compatible(
    seat: Seat, messages: list[dict[str, str]], limits: Limits
) -> SeatReply:
    from openai import OpenAI

    client = OpenAI(api_key=seat.api_key, base_url=seat.base_url, timeout=180.0)
    resp = client.chat.completions.create(
        model=seat.model,
        messages=messages,
        max_tokens=limits.max_tokens_per_call,
        temperature=0.4,
    )
    choice = resp.choices[0]
    usage = {}
    if resp.usage is not None:
        usage = resp.usage.model_dump() if hasattr(resp.usage, "model_dump") else dict(resp.usage)
    return SeatReply(
        seat=seat.name,
        requested_model=seat.model,
        returned_model=getattr(resp, "model", None),
        text=choice.message.content or "",
        usage=usage,
    )


def extract_json(text: str) -> str:
    """Pull the first JSON object out of a model reply."""
    fence = "```"
    if fence in text:
        parts = text.split(fence)
        for i in range(1, len(parts), 2):
            block = parts[i]
            first_nl = block.find("\n")
            if first_nl != -1 and block[:first_nl].strip().lower() in ("json", "json5"):
                block = block[first_nl + 1 :]
            if block.strip():
                text = block
                break
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text.strip()
