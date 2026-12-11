# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

import pytest
import sympy

from pharmpy.basic import BooleanExpr, equals
from pharmpy.basic.expr import Expr, ExprPrinter, remove_variable_impact, solve


def test_init_expr():
    expr = Expr("1")
    assert expr == 1
    expr2 = Expr(expr)
    assert expr == expr2
    with pytest.raises(TypeError):
        Expr(Exception)


def test_symbol():
    expr = Expr.symbol("CL")
    assert expr.name == "CL"
    expr = Expr.integer(1)
    with pytest.raises(TypeError):
        expr.name
    expr = Expr.function("f", "t")
    assert expr.name == "f"
    expr = Expr.function('f', ('x', 'y'))
    assert expr.name == "f"
    assert Expr.log(Expr.symbol("x")).name == 'log'


def test_is_rational():
    expr = Expr("1/1000")
    assert expr.is_rational()


def test_piecewise():
    expr = Expr.piecewise(("1", "x > 0"), ("2", "x < 0"))
    assert expr.is_piecewise()

    assert expr.piecewise_args[0][0] == Expr.integer(1)
    assert expr.piecewise_args[1][0] == Expr.integer(2)

    expr = Expr.symbol("x")
    with pytest.raises(TypeError):
        expr.piecewise_args


def test_piecewise_fold():
    expr1 = Expr.piecewise(("1", "x > 0"), ("2", "x < 0"))
    expr2 = Expr.piecewise((expr1, "y > 0"))
    expr_fold = expr2.piecewise_fold()
    assert expr2 != expr_fold
    assert expr2.piecewise_args[0][0].is_piecewise()
    assert not expr_fold.piecewise_args[0][0].is_piecewise()


def test_expand():
    assert Expr('x*(y + z)').expand() == Expr('x*y + x*z')


def test_integer():
    expr = Expr.integer(23)
    assert 23 == expr


def test_rational():
    expr = Expr.rational(1, 2)
    assert expr * 2 == 1
    expr = Expr.rational("0.001")
    assert expr * 1000 == 1
    expr = Expr.rational(0.001)
    assert expr * 1000 == 1


@pytest.mark.parametrize(
    'expr,alternative',
    [
        (Expr.symbol("CL") + 1, 1 + Expr.symbol("CL")),
        (Expr.symbol("CL") * 2, 2 * Expr.symbol("CL")),
        (Expr.symbol("CL") / 2, (2 * Expr.symbol("CL")) / 4),
        (2 / Expr.symbol("CL"), 4 / (2 * Expr.symbol("CL"))),
        (Expr.symbol("CL") - 2, (2 + Expr.symbol("CL")) - 4),
        (2 - Expr.symbol("CL"), (4 - Expr.symbol("CL")) - 2),
        (Expr.integer(2) ** 2, Expr.integer(4) ** 1),
        (2 ** Expr.integer(2), 4 ** Expr.integer(1)),
        (-Expr.integer(2), Expr.integer(-2)),
        (+Expr.integer(2), Expr.integer(2)),
    ],
)
def test_operators(expr, alternative):
    assert expr == alternative


@pytest.mark.parametrize(
    'expr, method_type, ref',
    [
        (Expr(1), float, 1.0),
        (Expr(1), int, 1),
        (Expr(-1), abs, 1),
    ],
)
def test_type_conversion(expr, method_type, ref):
    assert method_type(expr) == ref


def test_init_boolean_expr():
    expr1 = BooleanExpr(sympy.Eq(Expr('x'), Expr('y')))
    expr2 = BooleanExpr(expr1)
    assert expr1 == expr2
    expr3 = BooleanExpr(sympy.Gt(Expr('x'), Expr(0)))
    assert expr3.lhs == Expr('x')
    assert expr3 == BooleanExpr.gt(Expr('x'), Expr(0))
    expr4 = BooleanExpr('x & y')
    assert expr4.free_symbols == {Expr.symbol('x'), Expr.symbol('y')}
    assert expr4 == BooleanExpr(expr4)
    expr5 = BooleanExpr('S > 1')
    assert expr5.free_symbols == {Expr.symbol('S')}


@pytest.mark.parametrize(
    'expr,alternative',
    [
        (Expr.symbol("CL") <= 1, BooleanExpr('CL <= 1')),
        (Expr.symbol("CL") >= 1, BooleanExpr('CL >= 1')),
        (Expr.symbol("CL") < 1, BooleanExpr('CL < 1')),
        (
            (Expr.symbol("TIME") <= 0) & (Expr.symbol("TRT") <= 0),
            BooleanExpr('(TIME <= 0) & (TRT <= 0)'),
        ),
        (
            (Expr.symbol("TIME") <= 0) | (Expr.symbol("TRT") <= 0),
            BooleanExpr('(TIME <= 0) | (TRT <= 0)'),
        ),
        (
            ~(Expr.symbol("TIME") <= 0) | (Expr.symbol("TRT") <= 0),
            BooleanExpr('~(TIME <= 0) | (TRT <= 0)'),
        ),
    ],
)
def test_boolean_operators(expr, alternative):
    assert expr == alternative


def test_boolean_atoms():
    expr = BooleanExpr.true()
    assert expr._sympy_() == sympy.true
    expr = BooleanExpr.false()
    assert expr._sympy_() == sympy.false


def test_boolean_expr_free_symbols():
    expr1 = BooleanExpr(sympy.Eq(Expr('x'), Expr('y')))
    assert expr1.free_symbols == {Expr.symbol('x'), Expr.symbol('y')}
    expr2 = BooleanExpr(sympy.Gt(Expr('x'), Expr(0)))
    assert expr2.free_symbols == {Expr.symbol('x')}
    expr3 = BooleanExpr('x & y')
    assert expr3.free_symbols == {Expr.symbol('x'), Expr.symbol('y')}


def test_boolean_expr_args():
    expr1 = BooleanExpr(sympy.Eq(Expr('x'), Expr('y')))
    assert expr1.args[0] == Expr.symbol('x')
    assert expr1.args[1] == Expr.symbol('y')
    expr2 = BooleanExpr(sympy.Gt(Expr('x'), Expr(0)))
    assert expr2.args[0] == Expr.symbol('x')
    assert expr2.args[1] == Expr(0)
    expr3 = BooleanExpr('x | (y & z)')
    assert expr3.free_symbols == {Expr.symbol('x'), Expr.symbol('y'), Expr.symbol('z')}
    assert expr3.args[0] == Expr.symbol('x')
    assert expr3.args[1] == BooleanExpr('y & z')
    assert expr3.args[1].args[0] == Expr.symbol('y')


@pytest.mark.parametrize(
    'lhs, rhs',
    [
        (Expr('x'), Expr('y')),
        (Expr('x'), Expr('y + 1')),
        (Expr('x'), Expr.function('f', 't')),
    ],
)
def test_boolean_expr_args_rel(lhs, rhs):
    expr = BooleanExpr.eq(lhs, rhs)
    assert expr.is_relational()
    assert expr.is_eq()
    assert expr.args == (lhs, rhs)
    expr = BooleanExpr.ne(lhs, rhs)
    assert expr.is_relational()
    assert expr.is_ne()
    assert expr.args == (lhs, rhs)
    expr = BooleanExpr.lt(lhs, rhs)
    assert expr.is_lt()
    expr = BooleanExpr.le(lhs, rhs)
    assert expr.is_le()
    expr = BooleanExpr.gt(lhs, rhs)
    assert expr.is_gt()
    expr = BooleanExpr.ge(lhs, rhs)
    assert expr.is_ge()


@pytest.mark.parametrize(
    'expr, ref',
    [
        (BooleanExpr.eq(Expr('x'), Expr('y + 1')), 'x = y + 1'),
        (BooleanExpr.eq(Expr('y + 1'), Expr('x')), 'x = y + 1'),
    ],
)
def test_boolean_expr_unicode(expr, ref):
    assert expr.unicode() == ref


@pytest.mark.parametrize(
    'expr, ref',
    [
        (BooleanExpr(True), True),
        (BooleanExpr(False), False),
        (BooleanExpr(True & False), False),
        (BooleanExpr(True | False), True),
        (BooleanExpr('x & y'), False),
    ],
)
def test_boolean_expr_is_true(expr, ref):
    assert expr.is_true() == ref


@pytest.mark.parametrize(
    'expr, ref',
    [
        (BooleanExpr(True), False),
        (BooleanExpr(False), True),
        (BooleanExpr(True & False), True),
        (BooleanExpr(True | False), False),
        (BooleanExpr('x & y'), False),
    ],
)
def test_boolean_expr_is_false(expr, ref):
    assert expr.is_false() == ref


@pytest.mark.parametrize(
    'expr, ref',
    [
        (BooleanExpr(True), False),
        (BooleanExpr(False), False),
        (BooleanExpr(True & False), False),
        (BooleanExpr(True | False), False),
        (BooleanExpr('x & y'), True),
    ],
)
def test_boolean_expr_is_indeterminate(expr, ref):
    assert expr.is_indeterminate() == ref


@pytest.mark.parametrize(
    'expr, ref',
    [
        (Expr(1), '1'),
        (Expr('x'), 'x'),
        (Expr('x + y'), 'x + y'),
        (BooleanExpr.eq(Expr('x'), Expr('y + 1')), 'Eq(x, y + 1)'),
        (BooleanExpr.eq(Expr('y + 1'), Expr('x')), 'Eq(y + 1, x)'),
    ],
)
def test_printer(expr, ref):
    printer = ExprPrinter()
    assert str(printer._print(expr)) == ref


def test_first():
    expr = Expr.first("WGT", "ID")
    assert expr == Expr.function("first", ("WGT", "ID"))


def test_newind():
    expr = Expr.newind()
    assert expr == Expr.function("newind", ())


def test_forward():
    expr = Expr.forward(Expr.symbol('TIME'), Expr.symbol('AMT') > 0)
    assert expr == Expr.function("forward", ('TIME', 'AMT > 0'))
    assert isinstance(expr.args[0], Expr)
    assert isinstance(expr.args[1], BooleanExpr)

    expr = Expr.forward(Expr.symbol('TIME'), Expr.symbol('AMT') > 0, Expr.symbol('ID'))
    assert expr == Expr.function("forward", ('TIME', 'AMT > 0', 'ID'))
    assert isinstance(expr.args[0], Expr)
    assert isinstance(expr.args[1], BooleanExpr)
    assert isinstance(expr.args[2], Expr)


def test_count_if():
    expr = Expr.count_if(Expr.symbol("AMT") > 0, Expr.symbol("ID"))
    assert expr == Expr.function("count_if", ('AMT > 0', 'ID'))
    assert isinstance(expr.args[0], BooleanExpr)
    assert isinstance(expr.args[1], Expr)


def test_loggamma():
    expr = Expr('x').loggamma()
    assert str(expr) == 'loggamma(x)'


def test_erfc():
    expr = Expr('x').erfc()
    assert str(expr) == 'erfc(x)'


def test_phi():
    expr = Expr(0).phi()
    assert expr == Expr(1) / Expr(2)
    assert Expr(float("inf")).phi()._sympy_() == Expr(1)


def test_cos():
    expr = Expr.integer(0).cos()
    assert expr == Expr.integer(1)


def test_pi():
    expr = Expr.pi()
    assert expr.cos() == Expr.integer(-1)


def test_series():
    x = Expr.symbol('x')
    y = x.exp()
    ser = y.series(x, n=2)
    assert ser == x + 1


def test_hashability():
    x = Expr.symbol('x')
    assert isinstance(hash(x), int)
    y = BooleanExpr.true()
    assert isinstance(hash(y), int)


@pytest.mark.parametrize(
    'expr, ref',
    [
        (Expr('x'), "Symbol('x')"),
        (Expr('x + y'), "Add(Symbol('x'), Symbol('y'))"),
        (
            BooleanExpr.eq(Expr('x'), Expr('y + 1')),
            "Equality(Symbol('x'), Add(Symbol('y'), Integer(1)))",
        ),
    ],
)
def test_serialize(expr, ref):
    s = expr.serialize()
    assert s == ref
    if isinstance(expr, Expr):
        deser = Expr.deserialize(s)
    else:
        deser = BooleanExpr.deserialize(s)
    assert deser == expr


def test_solve():
    sol = solve([])
    assert sol == {}


@pytest.mark.parametrize(
    'expr, x, ref',
    [
        (Expr('x'), Expr('x'), 0),
        (Expr("B*(1 + E)"), Expr('E'), Expr("B")),
        (Expr("B*E"), Expr('E'), Expr("B")),
        (Expr("B"), Expr("E"), Expr("B")),
    ],
)
def test_remove_variable_impact(expr, x, ref):
    new = remove_variable_impact(expr, x)
    assert new == ref


@pytest.mark.parametrize(
    'expr1, expr2, assumptions, correct',
    [
        (Expr('x'), Expr('y'), (), False),
        (Expr('x'), Expr('x'), (), True),
        (Expr.integer(1), Expr.integer(1), (), True),
        (abs(Expr.symbol('x')), Expr('x'), (Expr.symbol('x') > 0,), True),
        (abs(Expr.symbol('x')), Expr('x'), (Expr.symbol('x') >= 0,), True),
        (abs(Expr.symbol('x')), Expr('x'), (Expr.symbol('x') < 0,), False),
        (abs(Expr.symbol('x')), Expr('x'), (Expr.symbol('x') <= 0,), False),
    ],
)
def test_equals(expr1, expr2, assumptions, correct):
    assert equals(expr1, expr2, assumptions) is correct


def test_bad_equals():
    with pytest.raises(ValueError):
        equals(Expr.symbol("x"), Expr.symbol("x"), (BooleanExpr.true(),))
