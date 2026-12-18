"""Seat configuration loading.

Seats live in kairosa/config/seats.yaml. Keys are read from the environment
(loaded from .env by the CLI) and never stored in the repo.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config" / "seats.yaml"


@dataclass(frozen=True)
class Seat:
    name: str
    family: str
    model: str
    api_key_env: str
    base_url: str | None = None
    required: bool = False
    role: str = "builder"

    @property
    def api_key(self) -> str | None:
        key = os.environ.get(self.api_key_env, "").strip()
        return key or None

    @property
    def available(self) -> bool:
        return self.api_key is not None


@dataclass(frozen=True)
class Limits:
    max_tokens_per_call: int = 4000
    max_calls_per_run: int = 12


@dataclass(frozen=True)
class SeatConfig:
    seats: list[Seat]
    limits: Limits

    def by_name(self, name: str) -> Seat:
        for seat in self.seats:
            if seat.name == name:
                return seat
        raise KeyError(f"no seat named {name!r} in seat config")

    def available(self) -> list[Seat]:
        return [s for s in self.seats if s.available]


def load_seats(path: str | Path | None = None) -> SeatConfig:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    limits_raw = raw.get("limits") or {}
    limits = Limits(
        max_tokens_per_call=int(limits_raw.get("max_tokens_per_call", 4000)),
        max_calls_per_run=int(limits_raw.get("max_calls_per_run", 12)),
    )

    seats = []
    for item in raw.get("seats") or []:
        seats.append(
            Seat(
                name=str(item["name"]),
                family=str(item["family"]),
                model=str(item["model"]),
                api_key_env=str(item["api_key_env"]),
                base_url=item.get("base_url") or None,
                required=bool(item.get("required", False)),
                role=str(item.get("role", "builder")),
            )
        )
    return SeatConfig(seats=seats, limits=limits)
