"""Static safety gate for generated strategy code.

Generated code is untrusted. It is only executed in a subprocess after this
AST check passes. Milestone 1 scope: allowed imports and banned builtins /
module names. The allowlist is intentionally strict.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

ALLOWED_IMPORTS = {"lumibot", "math", "datetime", "pandas", "numpy"}

FORBIDDEN_CALL_NAMES = {
    "open",
    "exec",
    "eval",
    "__import__",
    "compile",
    "input",
    "breakpoint",
    "memoryview",
}

FORBIDDEN_NAMES = {"__builtins__", "__loader__", "__spec__"}

FORBIDDEN_MODULES = {
    "os",
    "sys",
    "subprocess",
    "requests",
    "socket",
    "http",
    "urllib",
    "importlib",
    "shutil",
    "pathlib",
    "ctypes",
    "pickle",
    "marshal",
    "builtins",
    "threading",
    "multiprocessing",
    "signal",
    "asyncio",
}

BROKER_MARKERS = {
    "alpaca",
    "interactivebrokers",
    "ib",
    "tradier",
    "coinbase",
    "kraken",
    "robinhood",
    "schwab",
    "webull",
    "binance",
    "ccxt",
    "broker",
    "agents",
}


@dataclass
class CheckResult:
    ok: bool
    violations: list[str] = field(default_factory=list)


def _is_allowed_import(module: str) -> bool:
    root = module.split(".")[0]
    return root in ALLOWED_IMPORTS


def _dotted_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def check_strategy_source(source: str) -> CheckResult:
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return CheckResult(ok=False, violations=[f"syntax error: {exc}"])

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_import(alias.name):
                    violations.append(f"line {node.lineno}: import not allowed: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if not module or not _is_allowed_import(module):
                violations.append(f"line {node.lineno}: import not allowed: {module or '.'}")
            for alias in node.names:
                if alias.name == "*":
                    violations.append(f"line {node.lineno}: star import not allowed")
        elif isinstance(node, ast.Call):
            name = _dotted_name(node.func)
            if name and name.split(".")[-1] in FORBIDDEN_CALL_NAMES:
                violations.append(f"line {node.lineno}: call not allowed: {name}")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_MODULES:
                violations.append(f"line {node.lineno}: forbidden name: {node.id}")
            if node.id in FORBIDDEN_CALL_NAMES:
                violations.append(f"line {node.lineno}: forbidden name: {node.id}")
            if node.id in FORBIDDEN_NAMES:
                violations.append(f"line {node.lineno}: forbidden name: {node.id}")
        elif isinstance(node, ast.Attribute):
            low = node.attr.lower()
            if node.attr == "agents":
                violations.append(f"line {node.lineno}: self.agents is not allowed")
            elif any(marker == low for marker in BROKER_MARKERS if marker != "agents"):
                violations.append(f"line {node.lineno}: broker-related attribute: {node.attr}")
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            pass
        if isinstance(node, ast.Name) and node.id == "__import__":
            violations.append(f"line {node.lineno}: forbidden name: __import__")

    # Require one Strategy subclass with on_trading_iteration.
    strategy_classes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.ClassDef)
        and any(
            (isinstance(b, ast.Name) and b.id == "Strategy")
            or (isinstance(b, ast.Attribute) and b.attr == "Strategy")
            for b in n.bases
        )
    ]
    if not strategy_classes:
        violations.append("no Strategy subclass found")
    else:
        cls = strategy_classes[0]
        methods = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
        if "on_trading_iteration" not in methods:
            violations.append("Strategy subclass has no on_trading_iteration method")

    return CheckResult(ok=not violations, violations=violations)
