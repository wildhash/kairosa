"""Tests for the static AST safety gate (kairosa.check)."""
from __future__ import annotations

import textwrap

import pytest

from kairosa.check import check_strategy_source

GOOD = textwrap.dedent(
    """
    from lumibot.strategies import Strategy
    import math
    import datetime
    import pandas as pd
    import numpy as np

    class Strategy(Strategy):
        parameters = {"symbol": "SPY"}

        def initialize(self):
            self.sleeptime = "1D"

        def on_trading_iteration(self):
            price = self.get_last_price(self.parameters["symbol"])
            if price and price > 0:
                order = self.create_order(self.parameters["symbol"], quantity=1, side="buy")
                self.submit_order(order)
    """
)


def test_accepts_allowlisted_imports_and_normal_strategy():
    result = check_strategy_source(GOOD)
    assert result.ok, result.violations


@pytest.mark.parametrize(
    "module",
    ["os", "subprocess", "requests", "socket", "sys", "importlib", "shutil", "pathlib", "ctypes", "pickle"],
)
def test_rejects_forbidden_import(module):
    code = f"import {module}\n" + GOOD
    result = check_strategy_source(code)
    assert not result.ok
    assert any(module in v for v in result.violations)


def test_rejects_forbidden_from_import():
    code = "from os import system\n" + GOOD
    assert not check_strategy_source(code).ok


def test_rejects_star_import():
    code = "from lumibot.strategies import *\n" + GOOD
    assert not check_strategy_source(code).ok


def test_allows_import_of_allowed_submodule():
    code = "from lumibot.backtesting import YahooDataBacktesting\n" + GOOD
    assert check_strategy_source(code).ok


@pytest.mark.parametrize("call", ['open("f")', 'exec("x=1")', 'eval("1+1")', '__import__("os")', 'compile("1", "f", "eval")'])
def test_rejects_forbidden_calls(call):
    code = GOOD + f"\n        {call}\n"
    result = check_strategy_source(code)
    assert not result.ok
    assert any("not allowed" in v or "forbidden" in v for v in result.violations)


def test_rejects_self_agents():
    code = textwrap.dedent(
        """
        from lumibot.strategies import Strategy

        class Strategy(Strategy):
            def on_trading_iteration(self):
                self.agents["trader"].run(task_prompt="go")
        """
    )
    result = check_strategy_source(code)
    assert not result.ok
    assert any("agents" in v for v in result.violations)


@pytest.mark.parametrize("attr", ["alpaca", "broker", "coinbase", "robinhood", "ib"])
def test_rejects_broker_related_attributes(attr):
    code = textwrap.dedent(
        f"""
        from lumibot.strategies import Strategy

        class Strategy(Strategy):
            def on_trading_iteration(self):
                x = self.{attr}
        """
    )
    result = check_strategy_source(code)
    assert not result.ok
    assert any(attr in v for v in result.violations)


def test_rejects_os_attribute_usage_without_import():
    code = textwrap.dedent(
        """
        from lumibot.strategies import Strategy

        class Strategy(Strategy):
            def on_trading_iteration(self):
                os.system("echo hi")
        """
    )
    assert not check_strategy_source(code).ok


def test_rejects_syntax_error():
    result = check_strategy_source("def broken(:\n")
    assert not result.ok
    assert any("syntax" in v for v in result.violations)


def test_rejects_missing_strategy_subclass():
    code = "from lumibot.strategies import Strategy\n\nclass NotAStrategy:\n    pass\n"
    result = check_strategy_source(code)
    assert not result.ok
    assert any("Strategy" in v for v in result.violations)


def test_rejects_missing_on_trading_iteration():
    code = textwrap.dedent(
        """
        from lumibot.strategies import Strategy

        class Strategy(Strategy):
            def initialize(self):
                self.sleeptime = "1D"
        """
    )
    result = check_strategy_source(code)
    assert not result.ok
    assert any("on_trading_iteration" in v for v in result.violations)


def test_rejects_dunder_builtins():
    code = GOOD + "\n        y = __builtins__\n"
    assert not check_strategy_source(code).ok
