# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

import ast
from typing import Any

from pharmpy.deps import sympy

# sympy evaluates a string given to any other class as Python code
CLASSES_WITH_STRINGS = ('Symbol', 'Function', 'Float')


def parse_srepr(s: str) -> Any:
    """Parse an expression written by sympy.srepr.

    The string can come from a file that someone else wrote, for example a .datainfo file.
    sympy.parse_expr evaluates its input as Python code. Here only calls that create sympy
    objects are accepted.
    """
    try:
        return _parse_node(ast.parse(s.strip(), mode='eval').body)
    except SyntaxError as e:
        raise ValueError(f'Cannot parse serialized expression: {s!r}') from e


def _not_allowed(node: ast.expr) -> ValueError:
    return ValueError(f'Not allowed in a serialized expression: {ast.unparse(node)}')


def _parse_node(node: ast.expr) -> Any:
    if isinstance(node, ast.Call):
        return _parse_call(node)
    elif isinstance(node, ast.Name):
        value = getattr(sympy, node.id, None)
        if value is None:
            return sympy.Symbol(node.id)
        elif isinstance(value, sympy.Basic):
            # A constant, e.g. pi, oo or true
            return value
    elif isinstance(node, ast.List | ast.Tuple):
        return [_parse_node(element) for element in node.elts]
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        # e.g. -oo
        value = _parse_node(node.operand)
        if isinstance(value, int | float | sympy.Expr):
            return -value
    elif isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    raise _not_allowed(node)


def _parse_call(node: ast.Call) -> Any:
    options = {}
    for keyword in node.keywords:
        # e.g. precision=53 or real=True
        if keyword.arg is None or not isinstance(keyword.value, ast.Constant):
            raise _not_allowed(node)
        options[keyword.arg] = keyword.value.value

    if isinstance(node.func, ast.Call):
        # e.g. Function('A')(Symbol('t'))
        func = _parse_call(node.func)
        if not isinstance(func, sympy.core.function.UndefinedFunction):
            raise _not_allowed(node)
    elif isinstance(node.func, ast.Name):
        name = node.func.id
        if (
            name in CLASSES_WITH_STRINGS
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            return getattr(sympy, name)(node.args[0].value, **options)
        func = getattr(sympy, name, None)
        if func is None:
            func = sympy.Function(name)
        elif not (isinstance(func, type) and issubclass(func, (sympy.Basic, sympy.MatrixBase))):
            raise _not_allowed(node)
    else:
        raise _not_allowed(node)
    return func(*(_parse_node(arg) for arg in node.args), **options)
