"""Tests that still contain only `pass` are reported as skipped, never as passed.

Write a test's body and it runs automatically: there is nothing to switch on here.
"""
import ast
import inspect
import textwrap

import pytest


def _not_written(func) -> bool:
    body = ast.parse(textwrap.dedent(inspect.getsource(func))).body[0].body
    return all(
        isinstance(node, ast.Pass) or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
        for node in body
    )


def pytest_collection_modifyitems(items):
    for item in items:
        if _not_written(item.function):
            item.add_marker(pytest.mark.skip(reason="TODO: this test is not written yet"))
