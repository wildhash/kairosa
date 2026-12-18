"""Real-prices data source: mocked download, date defaults, cache path, fallback."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from kairosa import data as kdata
from kairosa import ui as kui

REAL_CHOICE = "Real prices (downloads to this computer)"
FALLBACK = "Couldn't download real prices. Showing the sample instead."
LAST_CLOSE = "2026-12-17"


def _fake_frame(end: str = LAST_CLOSE, periods: int = 60) -> pd.DataFrame:
    idx = pd.bdate_range(end=end, periods=periods)
    n = len(idx)
    return pd.DataFrame(
        {
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.5] * n,
            "volume": [1000.0] * n,
        },
        index=pd.Index(idx, name="date"),
    )


def _app_test():
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parent.parent
    return AppTest.from_file(str(root / "app.py"), default_timeout=300)


def _visible_texts(at) -> list[str]:
    texts: list[str] = []
    for coll in (
        at.markdown,
        at.caption,
        at.sidebar.markdown,
        at.sidebar.caption,
        at.warning,
        at.error,
        at.info,
    ):
        texts.extend(str(x.value) for x in coll)
    return texts


def _input_value(at, label: str):
    for ti in list(at.sidebar.text_input) + list(at.text_input):
        if ti.label == label:
            return ti.value
    raise AssertionError(f"no text_input labelled {label!r}")


def test_real_prices_defaults_label_and_gitignored_cache(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    monkeypatch.setattr(kui, "last_completed_us_session", lambda: LAST_CLOSE)
    calls: list[tuple[str, str, str]] = []

    def fake_download(symbol, start, end_inclusive):
        calls.append((symbol, start, end_inclusive))
        return _fake_frame()

    monkeypatch.setattr(kdata, "_download_yahoo", fake_download)

    at = _app_test()
    at.run()
    assert not at.exception, at.exception
    at.radio[0].set_value(REAL_CHOICE)
    at.run()
    assert not at.exception, at.exception

    # Download went through the existing fetch-data path into the local cache.
    cache = tmp_path / "data" / "real"
    assert kui.real_prices_cache_dir() == cache
    assert sorted(calls) == [
        ("QQQ", "2015-01-01", LAST_CLOSE),
        ("SPY", "2015-01-01", LAST_CLOSE),
        ("TLT", "2015-01-01", LAST_CLOSE),
    ]
    for sym in ("SPY", "QQQ", "TLT"):
        assert (cache / f"{sym}.csv").exists()

    # Cache path is ignored: under data/ and data/ is in .gitignore.
    repo = Path(__file__).resolve().parent.parent
    assert "data/" in (repo / ".gitignore").read_text(encoding="utf-8")
    assert kui.real_prices_cache_dir().parts[-2:] == ("data", "real")

    # Date defaults: 2020-01-01 .. last completed US close.
    assert _input_value(at, "Backtest start") == "2020-01-01"
    assert _input_value(at, "Backtest end") == LAST_CLOSE
    texts = _visible_texts(at)
    assert any(f"Real prices through {LAST_CLOSE}" in t for t in texts)
    assert any("Education and research only, not investment advice." in t for t in texts)


def test_real_prices_download_failure_falls_back_to_sample(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    monkeypatch.setattr(kui, "last_completed_us_session", lambda: LAST_CLOSE)

    def failing_download(symbol, start, end_inclusive):
        raise OSError("no network")

    monkeypatch.setattr(kdata, "_download_yahoo", failing_download)

    at = _app_test()
    at.run()
    at.radio[0].set_value(REAL_CHOICE)
    at.run()
    assert not at.exception, at.exception
    texts = _visible_texts(at)
    assert any(FALLBACK in t for t in texts)
    assert not (tmp_path / "data" / "real" / "SPY.csv").exists()
    assert _input_value(at, "Backtest start") == "2020-01-01"
    assert _input_value(at, "Backtest end") == "2020-12-31"
    assert any("SYNTHETIC DATA" in t for t in texts)


def test_example_uses_sample_even_when_real_prices_selected(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)
    monkeypatch.setattr(kui, "last_completed_us_session", lambda: LAST_CLOSE)
    monkeypatch.setattr(kdata, "_download_yahoo", lambda symbol, start, end: _fake_frame())

    at = _app_test()
    at.run()
    at.radio[0].set_value(REAL_CHOICE)
    at.run()
    labels = [b.label for b in at.button]
    at.button[labels.index("Try an example")].click()
    at.run()
    assert not at.exception, at.exception
    result = at.session_state.get("result")
    assert result, "example result missing"
    data = result["scoreboard"]["data"]
    assert data["label"] == "SYNTHETIC DATA"
    assert data["synthetic"] is True
    assert Path(data["dir"]) == kui.DEMO_DATA_DIR
    assert result["scoreboard"]["base"]["start"] == "2020-01-01"
    assert result["scoreboard"]["base"]["end"] == "2020-12-31"
