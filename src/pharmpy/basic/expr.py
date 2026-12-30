# SPDX-FileCopyrightText: 2018-2026 The Pharmpy Contributors (see AUTHORS.rst)
#
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from typing import Self

from pharmpy.deps import symengine, sympy, sympy_printing
from pharmpy.internals.expr.assumptions import assume_all
from pharmpy.internals.expr.leaves import free_images_and_symbols
from pharmpy.internals.expr.srepr import parse_srepr
from pharmpy.internals.expr.subs import subs


class ExprPrinter(sympy_printing.pretty.PrettyPrinter):
    def __init__(self):
        super().__init__(settings={'wrap_line': False, 'use_unicode': True})

    def _print_Equality(self, e):
        # symengine can turn some Equations around
        if isinstance(e.rhs, sympy.Symbol):
            lhs = e.rhs
            rhs = e.lhs
        else:
            lhs = e.lhs
            rhs = e.rhs
        return super()._print_Relational(sympy.Eq(lhs, rhs))


class ExprStrPrinter(sympy_printing.str.StrPrinter):
    def _print_Float(self, expr):
        s = str(super()._print_Float(expr))
        s = s.rstrip('0').rstrip('.')
        return s


class Expr:
    """A real valued symbolic expression with real symbols."""

    def __init__(self, source: TExpr):
        if isinstance(source, Expr):
            self._expr = source._expr
        else:
            try:
                self._expr = symengine.sympify(source)
            except symengine.SympifyError:
                raise TypeError(
                    f'Cannot convert input to Expr: expression `{source}` of type `{type(source)}`'
                )

    @property
    def name(self) -> str:
        if isinstance(self._expr, symengine.Symbol):
            return self._expr.name
        elif isinstance(self._expr, symengine.Function):
            try:
                return self._expr.get_name()
            except AttributeError:
                return str(self._expr).partition("(")[0]
        else:
            raise TypeError("Expression has no name")

    @property
    def args(self) -> tuple[Expr | BooleanExpr, ...]:
        x = self._expr.args
        if isinstance(self._expr, symengine.Function):
            if self.name == 'forward':
                if len(x) == 2:
                    args = (Expr(x[0]), BooleanExpr(x[1]))
                else:
                    args = (Expr(x[0]), BooleanExpr(x[1]), Expr(x[2]))
            elif self.name == 'count_if':
                args = (BooleanExpr(x[0]), Expr(x[1]))
            else:
                args = tuple(Expr(a) for a in x)
        else:
            args = tuple(Expr(a) for a in x)
        return args

    @property
    def expr_args(self) -> tuple[Expr, ...]:
        return tuple(Expr(a) for a in self._expr.args)

    @property
    def piecewise_args(self) -> tuple[tuple[Expr, BooleanExpr], ...]:
        if isinstance(self._expr, symengine.Piecewise):
            x = self._expr.args
            args = tuple((Expr(x[i]), BooleanExpr(x[i + 1])) for i in range(0, len(x), 2))
        else:
            raise TypeError("Expression is not a piecewise")
        return args

    def make_args(self, expr):
        return sympy.sympify(self._expr).make_args(sympy.sympify(expr))

    @property
    def free_symbols(self) -> set[Expr]:
        symbs = {Expr(a) for a in self._expr.free_symbols}
        return symbs

    def subs(self, d: Mapping[TExpr, TExpr]) -> Expr:
        return Expr(self._expr.subs(d))

    def as_numer_denom(self) -> tuple[Expr, Expr]:
        numer, denom = sympy.sympify(self._expr).as_numer_denom()
        return Expr(numer), Expr(denom)

    def simplify(self) -> Expr:
        return Expr(sympy.sympify(self._expr).simplify())

    def expand(self) -> Expr:
        # NOTE: the expression exp(x+y) will be expanded to
        #  exp(x)+exp(y) in sympy but kept as exp(x+y) in symengine
        return Expr(self._expr.expand())

    def __add__(self, other) -> Expr:
        return Expr(self._expr + other)

    def __radd__(self, other) -> Expr:
        return Expr(other + self._expr)

    def __sub__(self, other) -> Expr:
        return Expr(self._expr - other)

    def __rsub__(self, other) -> Expr:
        return Expr(other - self._expr)

    def __mul__(self, other) -> Expr:
        return Expr(self._expr * other)

    def __rmul__(self, other) -> Expr:
        return Expr(other * self._expr)

    def __truediv__(self, other) -> Expr:
        return Expr(self._expr / other)

    def __rtruediv__(self, other) -> Expr:
        return Expr(other / self._expr)

    def __pow__(self, other) -> Expr:
        return Expr(self._expr**other)

    def __rpow__(self, other) -> Expr:
        return Expr(other**self._expr)

    def __neg__(self) -> Expr:
        return Expr(-self._expr)

    def __pos__(self) -> Expr:
        return Expr(self._expr)

    def __abs__(self) -> Expr:
        return Expr(abs(self._expr))

    def __eq__(self, other) -> bool:
        return self._expr == other

    def __hash__(self):
        return hash(self._expr)

    def __float__(self) -> float:
        return float(self._expr)

    def __int__(self) -> int:
        return int(self._expr)

    def __bool__(self) -> bool:
        return self._expr != 0

    def __repr__(self) -> str:
        printer = ExprStrPrinter()
        expr_str = printer.doprint(sympy.sympify(self._expr))
        return expr_str

    def serialize(self) -> str:
        return sympy.srepr(sympy.sympify(self._expr))

    @classmethod
    def deserialize(cls, s: str) -> Expr:
        return cls(parse_srepr(s))

    def unicode(self) -> str:
        s = sympy.pretty(sympy.sympify(self._expr), wrap_line=False, use_unicode=True)
        return s

    def latex(self) -> str:
        expr = sympy.sympify(self._expr)
        s = sympy.latex(expr, mul_symbol='dot')
        return s

    def _sympy_(self) -> sympy.core.expr.Expr:
        return sympy.sympify(self._expr)

    def _symengine_(self) -> symengine.Expr:
        return self._expr

    def exp(self) -> Expr:
        return Expr(symengine.exp(self._expr))

    def log(self) -> Expr:
        return Expr(symengine.log(self._expr))

    def cos(self) -> Expr:
        return Expr(symengine.cos(self._expr))

    def sqrt(self) -> Expr:
        return Expr(symengine.sqrt(self._expr))

    def erfc(self) -> Expr:
        return Expr(symengine.erfc(self._expr))

    def phi(self) -> Expr:
        two = symengine.Integer(2)
        return Expr(symengine.erfc(-self._expr / symengine.sqrt(two)) / two)

    def loggamma(self) -> Expr:
        return Expr(symengine.loggamma(self._expr))

    def sign(self) -> Expr:
        return Expr(symengine.sign(self._expr))

    def diff(self, x: Expr) -> Expr:
        return Expr(self._expr.diff(x._expr))

    def series(self, expr: Expr, n: int) -> Expr:
        # Series expansion to n terms without O
        y = sympy.sympify(self)
        x = sympy.sympify(expr)
        series = y.series(x, n=n).removeO()  # pyright: ignore [reportAttributeAccessIssue]
        return Expr(series)

    def is_symbol(self) -> bool:
        # NOTE: The concept of a symbol is wider than that of sympy and symengine
        return (
            self._expr.is_Symbol
            or self._expr.is_Derivative
            or isinstance(self._expr, symengine.FunctionSymbol)
        )

    def is_integer(self) -> bool:
        return isinstance(self._expr, symengine.Integer)

    def is_rational(self) -> bool:
        return isinstance(self._expr, symengine.Rational)

    def is_number(self) -> bool:
        return isinstance(self._expr, symengine.Number)

    def is_mul(self) -> bool:
        return hasattr(self._expr, 'func') and self._expr.func == symengine.Mul

    def is_add(self) -> bool:
        return hasattr(self._expr, 'func') and self._expr.func == symengine.Add

    def is_exp(self) -> bool:
        return self.is_pow() and self._expr.args[0] == symengine.E

    def is_pow(self) -> bool:
        return isinstance(self._expr, symengine.Pow)

    def is_function(self) -> bool:
        return self._expr.is_Function

    def is_derivative(self) -> bool:
        return hasattr(self._expr, 'func') and self._expr.func == symengine.Derivative

    def is_piecewise(self) -> bool:
        return isinstance(self._expr, symengine.Piecewise)

    def is_nonnegative(self) -> bool | None:
        return self._expr.is_nonnegative

    def is_real(self) -> bool | None:
        sympy_expr = self._sympy_()
        return sympy.ask(
            sympy.Q.real(sympy_expr), assume_all(sympy.Q.real, free_images_and_symbols(sympy_expr))
        )

    def piecewise_fold(self) -> Expr:
        if isinstance(self._expr, symengine.Piecewise):
            expr = sympy.sympify(self._expr)
            expr = sympy.piecewise_fold(expr)
            return Expr(expr)
        else:
            return self

    @classmethod
    def symbol(cls, name: str) -> Expr:
        symb = symengine.Symbol(name)
        return cls(symb)

    @classmethod
    def dummy(cls, name: str) -> Expr:
        symb = symengine.Dummy(name)
        return cls(symb)

    @classmethod
    def integer(cls, value: int) -> Expr:
        n = symengine.Integer(value)
        return cls(n)

    @classmethod
    def rational(cls, p: int | str | float, q: int | None = None) -> Expr:
        if q is None:
            return cls(sympy.Rational(str(p)))
        else:
            r = symengine.Rational(int(p), q)
            return cls(r)

    @classmethod
    def float(cls, value: float) -> Expr:
        x = symengine.RealDouble(value)
        return cls(x)

    @classmethod
    def derivative(cls, f, *x: Expr) -> Expr:
        dfdx = symengine.Derivative(f, *x)
        return cls(dfdx)

    @classmethod
    def function(cls, f: str, x) -> Expr:
        if isinstance(x, tuple):
            func = symengine.Function(f)(*x)
        else:
            func = symengine.Function(f)(x)
        return cls(func)

    @classmethod
    def piecewise(cls, *args: tuple[Expr | int | float, BooleanExpr | bool]) -> Self:
        pw = symengine.Piecewise(*args)
        return cls(pw)

    @classmethod
    def first(cls, col, group) -> Expr:
        """Function giving the first value of col for all records in group."""
        return cls.function("first", (col, group))

    @classmethod
    def newind(cls) -> Expr:
        """The newind function.

        0 - For the first record of the dataset
        1 - For the first record of each individual (except if it is the first in the dataset)
        2 - For any other record
        """
        return cls.function("newind", ())

    @classmethod
    def forward(cls, value, condition, group=None) -> Expr:
        """Function to carry forward value at a certain condition."""
        if group is None:
            func = cls.function("forward", (value, condition))
        else:
            func = cls.function("forward", (value, condition, group))
        return func

    @classmethod
    def count_if(cls, condition, group) -> Expr:
        """Function to increase and give count if condition is true."""
        return cls.function("count_if", (condition, group))

    @classmethod
    def pi(cls) -> Expr:
        """The constant pi."""
        return cls(symengine.pi)

    def __gt__(self, other) -> BooleanExpr:
        return BooleanExpr(sympy.StrictGreaterThan(self._expr, other))

    def __ge__(self, other) -> BooleanExpr:
        return BooleanExpr(sympy.Ge(self._expr, other))

    def __lt__(self, other) -> BooleanExpr:
        return BooleanExpr(sympy.StrictLessThan(self._expr, other))

    def __le__(self, other) -> BooleanExpr:
        return BooleanExpr(sympy.Le(self._expr, other))


class BooleanExpr:
    # A boolean expression with all symbols real
    def __init__(self, source: TBooleanExpr):
        if isinstance(source, BooleanExpr):
            self._expr = source._expr
        else:
            ns = {
                'Q': sympy.Symbol('Q'),
                'LT': sympy.Symbol('LT'),
                'N': sympy.Symbol('N'),
                'S': sympy.Symbol('S'),
            }
            expr = sympy.sympify(source, evaluate=False, locals=ns)  # pyright: ignore [reportCallIssue]
            if (
                isinstance(expr, sympy.StrictLessThan)
                and expr.rhs.is_Symbol
                and not expr.lhs.is_Symbol
            ):
                expr = sympy.StrictGreaterThan(expr.rhs, expr.lhs)
            self._expr = expr

    def serialize(self) -> str:
        return sympy.srepr(sympy.sympify(self._expr))

    @classmethod
    def deserialize(cls, s: str) -> BooleanExpr:
        return cls(parse_srepr(s))

    @property
    def free_symbols(self) -> set[Expr]:
        symbs = {Expr(a) for a in self._expr.free_symbols}
        return symbs

    @property
    def args(self) -> tuple[BooleanExpr | Expr, ...]:
        args = tuple(
            BooleanExpr(a) if len(self._expr.args) > 1 else Expr(a) for a in self._expr.args
        )
        return args

    def subs(self, d: Mapping[TBooleanExpr | TExpr, TBooleanExpr | TExpr]) -> BooleanExpr:
        expr = self._expr.subs(d)  # pyright: ignore [reportCallIssue,reportArgumentType]
        return BooleanExpr(expr)

    @property
    def lhs(self) -> Expr:
        assert isinstance(self._expr, sympy.core.relational.Relational)
        lhs = self._expr.lhs
        rhs = self._expr.rhs
        # Coming from piecewise and symengine changed the order
        if isinstance(rhs, sympy.Symbol) and isinstance(lhs, sympy.Number):
            return Expr(rhs)
        else:
            return Expr(lhs)

    @property
    def rhs(self) -> Expr:
        assert isinstance(self._expr, sympy.core.relational.Relational)
        lhs = self._expr.lhs
        rhs = self._expr.rhs
        # Coming from piecewise and symengine changed the order
        if isinstance(rhs, sympy.Symbol) and isinstance(lhs, sympy.Number):
            return Expr(lhs)
        else:
            return Expr(rhs)

    def __eq__(self, other) -> bool:
        return self._expr == other

    def __hash__(self):
        return hash(self._expr)

    def __and__(self, other: BooleanExpr) -> BooleanExpr:
        return BooleanExpr(sympy.And(self._expr, other._expr))

    def __or__(self, other: BooleanExpr) -> BooleanExpr:
        return BooleanExpr(sympy.Or(self._expr, other._expr))

    def __invert__(self):
        return BooleanExpr(sympy.Not(self._expr))

    @classmethod
    def eq(cls, lhs: TExpr, rhs: TExpr) -> BooleanExpr:
        return cls(sympy.Eq(lhs, rhs))

    @classmethod
    def ne(cls, lhs: TExpr, rhs: TExpr) -> BooleanExpr:
        return cls(sympy.Ne(lhs, rhs))

    @classmethod
    def gt(cls, lhs: TExpr, rhs: TExpr) -> BooleanExpr:
        return cls(sympy.Gt(lhs, rhs))

    @classmethod
    def ge(cls, lhs: TExpr, rhs: TExpr) -> BooleanExpr:
        return cls(sympy.Ge(lhs, rhs))

    @classmethod
    def le(cls, lhs: TExpr, rhs: TExpr) -> BooleanExpr:
        return cls(sympy.Le(lhs, rhs))

    @classmethod
    def lt(cls, lhs: TExpr, rhs: TExpr) -> BooleanExpr:
        return cls(sympy.Lt(lhs, rhs))

    @classmethod
    def true(cls) -> BooleanExpr:
        return cls(sympy.true)

    @classmethod
    def false(cls) -> BooleanExpr:
        return cls(sympy.false)

    def unicode(self) -> str:
        return ExprPrinter().doprint(sympy.sympify(self._expr))

    def atoms(self, *types: type):
        return self._expr.atoms(types)  # pyright: ignore [reportArgumentType]

    def _symengine_(self) -> symengine.Expr:
        return symengine.sympify(self._expr)

    def _sympy_(self) -> sympy.Expr:
        return self._expr

    def __repr__(self) -> str:
        return repr(self._expr)

    def is_relational(self) -> bool:
        return isinstance(self._expr, sympy.core.relational.Relational)

    def is_lt(self) -> bool:
        return isinstance(self._expr, sympy.StrictLessThan)

    def is_le(self) -> bool:
        return isinstance(self._expr, sympy.LessThan)

    def is_gt(self) -> bool:
        return isinstance(self._expr, sympy.StrictGreaterThan)

    def is_ge(self) -> bool:
        return isinstance(self._expr, sympy.GreaterThan)

    def is_eq(self) -> bool:
        return isinstance(self._expr, sympy.Equality)

    def is_ne(self) -> bool:
        return isinstance(self._expr, sympy.Unequality)

    def is_true(self) -> bool:
        return self._expr == sympy.true

    def is_false(self) -> bool:
        return self._expr == sympy.false

    def is_indeterminate(self) -> bool:
        return not self.is_true() and not self.is_false()


# Type hint for public functions taking an expression as input
TExpr = int | float | str | sympy.Expr | symengine.Basic | Expr
TSymbol = str | sympy.Expr | symengine.Basic | Expr
TBooleanExpr = str | sympy.Basic | symengine.Basic | BooleanExpr


def solve(eqs: Iterable[BooleanExpr], exclude: Iterable[Expr] | None = None) -> dict[Expr, Expr]:
    if exclude is None:
        exclude = []
    sol = sympy.solve(eqs, exclude=list(exclude), dict=True)
    if sol:
        sol = sol[0]
    else:
        return {}
    solution = {Expr(key): Expr(value) for key, value in sol.items()}
    return solution


def remove_variable_impact(expr: Expr, x: Expr) -> Expr:
    # Remove the impact of variable x on expr
    # Handles polynomials currently
    if expr.is_mul():
        product = Expr.integer(1)
        for factor in expr.args:
            assert isinstance(factor, Expr)
            if factor != x:
                product *= remove_variable_impact(factor, x)
        return product
    elif expr.is_add():
        s = Expr.integer(0)
        for term in expr.args:
            assert isinstance(term, Expr)
            if term != x:
                s += remove_variable_impact(term, x)
        return s
    elif expr == x:
        return Expr.integer(0)
    else:
        return expr


def equals(expr1: Expr, expr2: Expr, assumptions: Collection[BooleanExpr] = ()) -> bool | None:
    # Checks if two expressions are equal
    # Will assume assumptions and that all symbols are real
    d = {}
    for a in assumptions:
        if a.is_lt():  # Assuming 0 here for now
            s = sympy.Symbol(a.lhs.name, real=True, negative=True)
        elif a.is_le():
            s = sympy.Symbol(a.lhs.name, real=True, nonpositive=True)
        elif a.is_gt():
            s = sympy.Symbol(a.lhs.name, real=True, positive=True)
        elif a.is_ge():
            s = sympy.Symbol(a.lhs.name, real=True, nonnegative=True)
        else:
            raise ValueError(f"Unknown assumption {a}")
        d[a.lhs] = s
    # Remaining symbols should be real
    for s in expr1.free_symbols | expr2.free_symbols:
        if s not in d:
            new = sympy.Symbol(s.name, real=True)
            d[s] = new

    sympy_e1 = subs(expr1._sympy_(), d)
    sympy_e2 = subs(expr2._sympy_(), d)
    return sympy_e1.equals(sympy_e2)
