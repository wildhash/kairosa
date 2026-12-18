"""Onboarding: "Try an example" and the keyless Run message, both offline."""
from __future__ import annotations

import json
import socket
from pathlib import Path

import pytest

KEYLESS_MESSAGE = (
    "Running your own idea needs a Fireworks API key. Try an example works without one."
)


@pytest.fixture()
def offline_no_key(monkeypatch, tmp_path):
    """Block non-loopback network, unset the key, run from a dir without .env."""
    import openai

    def _is_loopback(address) -> bool:
        if isinstance(address, tuple) and address:
            return str(address[0]) in ("127.0.0.1", "::1", "localhost")
        return False

    _orig_connect = socket.socket.connect
    _orig_connect_ex = socket.socket.connect_ex
    _orig_create_connection = socket.create_connection
    _orig_getaddrinfo = socket.getaddrinfo

    def guarded_connect(self, address):
        if _is_loopback(address):
            return _orig_connect(self, address)
        raise OSError("network blocked in test")

    def guarded_connect_ex(self, address):
        if _is_loopback(address):
            return _orig_connect_ex(self, address)
        raise OSError("network blocked in test")

    def guarded_create_connection(address, *args, **kwargs):
        if _is_loopback(address):
            return _orig_create_connection(address, *args, **kwargs)
        raise OSError("network blocked in test")

    def guarded_getaddrinfo(host, *args, **kwargs):
        if str(host) in ("127.0.0.1", "::1", "localhost"):
            return _orig_getaddrinfo(host, *args, **kwargs)
        raise OSError("network blocked in test")

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    monkeypatch.setattr(socket, "create_connection", guarded_create_connection)
    monkeypatch.setattr(socket, "getaddrinfo", guarded_getaddrinfo)
    monkeypatch.delenv("FIREWORKS_API_KEY", raising=False)

    class NoModelClient:
        def __init__(self, *args, **kwargs):
            raise AssertionError("model call attempted in offline test")

    monkeypatch.setattr(openai, "OpenAI", NoModelClient)
    monkeypatch.chdir(tmp_path)
    return tmp_path


def _app_test():
    from streamlit.testing.v1 import AppTest

    root = Path(__file__).resolve().parent.parent
    return AppTest.from_file(str(root / "app.py"), default_timeout=300)


def test_try_example_runs_offline_without_api_key(offline_no_key):
    root = Path(__file__).resolve().parent.parent
    example = json.loads(
        (root / "kairosa" / "config" / "example_spec.json").read_text(encoding="utf-8")
    )

    at = _app_test()
    at.run()
    assert not at.exception, at.exception

    labels = [b.label for b in at.button]
    assert "Try an example" in labels
    at.button[labels.index("Try an example")].click()
    at.run()
    assert not at.exception, at.exception

    # Chart appears.
    charts = at.get("plotly_chart")
    assert len(charts) == 1
    proto = charts[0].proto
    chart_text = getattr(proto, "spec", None) or str(proto)
    assert "SYNTHETIC DATA" in chart_text

    # Verdict appears with its label.
    verdict_texts = [e.value for e in at.error] + [s.value for s in at.success]
    assert any(str(t).startswith("Baseline verdict:") for t in verdict_texts), verdict_texts

    # SYNTHETIC DATA label and the synthetic-prices note are visible.
    visible = (
        [str(m.value) for m in at.markdown]
        + [str(c.value) for c in at.caption]
        + [str(c.value) for c in at.sidebar.caption]
    )
    assert any("SYNTHETIC DATA" in t for t in visible)
    assert any("The built-in example uses synthetic prices for 2020." in t for t in visible)

    # The idea box shows the plain-English words that produced the result.
    assert at.text_area[0].value == example["idea"]


def test_keyless_run_keeps_example_result_and_shows_message(offline_no_key):
    at = _app_test()
    at.run()
    assert not at.exception, at.exception

    labels = [b.label for b in at.button]
    at.button[labels.index("Try an example")].click()
    at.run()
    assert not at.exception, at.exception
    assert len(at.get("plotly_chart")) == 1

    # Click Run with no Fireworks key loaded: message shown, example result kept.
    labels = [b.label for b in at.button]
    at.button[labels.index("Run")].click()
    at.run()
    assert not at.exception, at.exception

    warnings = [str(w.value) for w in at.warning]
    assert KEYLESS_MESSAGE in warnings, warnings

    assert len(at.get("plotly_chart")) == 1
    verdict_texts = [e.value for e in at.error] + [s.value for s in at.success]
    assert any(str(t).startswith("Baseline verdict:") for t in verdict_texts), verdict_texts
