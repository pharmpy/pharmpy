# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import json

import pytest
import sympy

from pharmpy.internals.expr.srepr import parse_srepr
from pharmpy.model import DataInfo

x, t = sympy.symbols('x t')
A = sympy.Function('A_CENTRAL')


@pytest.mark.parametrize(
    'expr',
    [
        x,
        sympy.Symbol('ETA(1)', real=True),
        sympy.Integer(-2),
        sympy.Rational(1, 3),
        sympy.Float(0.1),
        sympy.pi * sympy.E,
        -sympy.oo,
        sympy.true,
        sympy.exp(x) + sympy.log(x) - sympy.sqrt(x),
        sympy.Eq(sympy.Derivative(A(t), t), -x * A(t)),
        sympy.Piecewise((1, sympy.And(x > 1, sympy.Ne(t, 0))), (x, sympy.Not(x < 0)), (0, True)),
        sympy.Function('PHI')(x),
        sympy.Matrix([[x, 1], [0, 0.5]]),
        sympy.zeros(0, 0),
    ],
)
def test_parse_srepr(expr):
    assert parse_srepr(sympy.srepr(expr)) == expr


def test_parse_srepr_other_names():
    # As in sympy.parse_expr
    assert parse_srepr('Eq(x, 1)') == sympy.Eq(x, 1)
    assert parse_srepr("PHI(Symbol('x'))") == sympy.Function('PHI')(x)


@pytest.mark.parametrize(
    's',
    [
        "print('x')",
        "__import__('os').getcwd()",
        "Symbol('x').name",
        "(lambda: Symbol('x'))()",
        "[print('x') for _ in (1,)]",
        # sympy functions and classes that evaluate a string
        "sympify('print(1)')",
        "Add('print(1)', Integer(1))",
        "Matrix(['print(1)'])",
        "Function('f')('print(1)')",
        "PHI('print(1)')",
        "Symbol('x', real=print(1))",
        "Symbol(*['x'])",
        "Symbol('x'",
        '',
    ],
)
def test_parse_srepr_refuses_code(s, capsys):
    with pytest.raises(ValueError, match='serialized expression'):
        parse_srepr(s)
    assert capsys.readouterr().out == ''


def test_datainfo_does_not_run_code(tmp_path, capsys):
    path = tmp_path / 'data.datainfo'
    di = json.loads(DataInfo.create(['ID', 'DV']).to_json())
    di['provenance'] = {
        'operations': [{'class': 'Ignore', 'expression': "print('x')", 'strings': {}}]
    }
    path.write_text(json.dumps(di))
    with pytest.raises(ValueError, match='serialized expression'):
        DataInfo.read_json(path)
    assert capsys.readouterr().out == ''
