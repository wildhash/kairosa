"""Run a generated strategy in an isolated subprocess with a timeout.

The parent process never imports or executes generated code. It spawns
`python -m kairosa.runner` with a scrubbed environment (no API keys) and
waits at most `timeout_s` seconds.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

# Env vars kept in the child process; everything else (API keys, tokens) is dropped.
_SAFE_ENV_PREFIXES = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "HOME", "USERPROFILE",
                      "APPDATA", "LOCALAPPDATA", "COMSPEC", "PATHEXT", "NUMBER_OF_PROCESSORS",
                      "PROCESSOR_ARCHITECTURE", "OS", "USERNAME", "PYTHONIOENCODING",
                      "PYTHONPATH", "VIRTUAL_ENV", "LANG", "LC_ALL", "TZ", "KAIROSA_")


@dataclass
class BacktestOutcome:
    ok: bool
    stats: dict | None = None
    benchmarks: dict | None = None
    error: str | None = None
    timed_out: bool = False
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""


def _clean_env() -> dict[str, str]:
    env = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper.startswith(_SAFE_ENV_PREFIXES) and "KEY" not in upper and "TOKEN" not in upper and "SECRET" not in upper:
            env[key] = value
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_backtest_subprocess(
    strategy_path: Path,
    request: dict,
    workdir: Path,
    timeout_s: int = 300,
) -> BacktestOutcome:
    workdir = workdir.resolve()
    strategy_path = strategy_path.resolve()
    request_path = workdir / "request.json"
    result_path = workdir / "result.json"
    request_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    if result_path.exists():
        result_path.unlink()

    cmd = [sys.executable, "-m", "kairosa.runner", str(strategy_path), str(request_path), str(result_path)]
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(workdir),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired as exc:
        return BacktestOutcome(
            ok=False,
            error=f"backtest subprocess timed out after {timeout_s}s",
            timed_out=True,
            stdout=_decode(exc.stdout),
            stderr=_decode(exc.stderr),
        )

    stdout = proc.stdout or ""
    stderr = proc.stderr or ""
    if result_path.exists():
        try:
            data = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception as exc:  # pragma: no cover - defensive
            return BacktestOutcome(
                ok=False, error=f"unreadable result file: {exc}", returncode=proc.returncode,
                stdout=stdout, stderr=stderr,
            )
        if data.get("ok"):
            return BacktestOutcome(ok=True, stats=data.get("stats"), benchmarks=data.get("benchmarks"),
                                   returncode=proc.returncode, stdout=stdout, stderr=stderr)
        return BacktestOutcome(ok=False, error=data.get("error", "backtest failed"),
                               returncode=proc.returncode, stdout=stdout, stderr=stderr)

    return BacktestOutcome(
        ok=False,
        error=f"backtest subprocess exited with code {proc.returncode} and wrote no result",
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _decode(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value
