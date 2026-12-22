"""
Shortens the matrix elements that the solver builds up from order to order.

Each order is made of products and sums of the orders before it, so its elements are deeply nested, while most of it often
cancels: a fifth order with 27000 operations can be a sum of ten terms, or zero. `Shortener` multiplies such an element
out, which is much faster than ``sympy.expand``: every part is worked out once, however often it occurs, and most products
only need their exponents added. Fractions with different denominators are not combined.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from fractions import Fraction
from math import prod
from typing import Any

from sympy import Add, Dummy, Expr, Mul, Pow, Rational, S
from sympy.physics.quantum import Dagger
from sympy.physics.quantum.boson import BosonOp

# A product: the integer powers of symbols and sums, as pairs of the number of the factor in `Shortener.factors` and the
# exponent, sorted; and the number of what is left (roots, exponentials, I, functions) in `Shortener.others`.
type Product = tuple[tuple[tuple[int, int], ...], int]
# A sum of products with their coefficients. Zero is the empty sum.
type Sum = dict[Product, Fraction]

# Elements that have more terms than this along the way stay as they are.
MAX_TERMS = 3000

# The number of terms that may be worked out in vain before anything has been gained: a fraction of a second.
BUDGET = 2000


class NotShortened(Exception):
    """The expression is too long when multiplied out, not exact, or not a function of number operators."""


class Shortener:
    """
    Shortens functions of commuting symbols and of the number operators ``Dagger(a) * a``.

    Use one object for expressions that share parts, such as the elements of a matrix.
    """

    def __init__(self, symbols: dict[Any, Dummy] | None = None) -> None:
        """
        Parameters
        ----------
        symbols : dict, optional
            The symbols that stand for number operators, ``{Dagger(a) * a: symbol}`` (default is None: new ones).
        """
        self.factors: list[Any] = []
        self.factor_numbers: dict[Any, int] = {}
        self.others: list[Any] = [S.One]
        self.other_numbers: dict[Any, int] = {S.One: 0}
        self.multiplied: dict[tuple[int, int], tuple[Product, Fraction]] = {}
        self.sums: dict[Any, Sum | None] = {}
        self.sizes: dict[Any, int] = {}
        self.built: dict[Product, Any] = {}
        self.bounds: dict[Any, int] = {}
        self.symbols = dict(symbols or {})  # {number operator: the symbol that stands for it}
        self.shortened: dict[Any, Any] = {}
        self.budget = BUDGET

    def shorten(self, expr: Expr) -> Expr:
        """
        Returns the expression multiplied out if that makes it shorter, otherwise the expression itself.

        Parameters
        ----------
        expr : Expr
            The expression. With Floats it is returned as it is.

        Returns
        -------
        Expr
            An equal expression, not longer than `expr`.
        """
        if not expr.args:
            return expr
        result = self.shortened.get(expr)
        if result is None:
            result = self.shortened[expr] = self.try_to_shorten(expr)
            self.shortened[result] = result
        return result

    def try_to_shorten(self, expr: Expr) -> Expr:
        """
        The work of `shorten`, as long as there is a budget for it.

        Whether it pays off depends on the problem: in some, most of every element cancels, in others nothing does. So an
        attempt has to be paid for with the number of terms to work out, and what an expression gets shorter is earned:
        the work that is wasted stays in proportion to what is gained.
        """
        cost = self.most_terms(expr)
        if cost > self.budget:
            return expr
        self.budget -= cost
        try:
            terms = self.sum(self.commuting(expr))
        except NotShortened:
            return expr
        if self.size_of(terms) >= self.size(expr):  # before building it, which takes longest
            return expr
        result = self.expression(terms)
        gain = self.size(expr) - self.size(result)
        if gain <= 0:
            return expr
        self.budget += cost + gain
        return result

    def most_terms(self, expr: Any) -> int:
        """The number of terms of an expression when it is multiplied out, if nothing cancels."""
        terms = self.bounds.get(expr)
        if terms is None:
            if isinstance(expr, Add):
                terms = sum(self.most_terms(arg) for arg in expr.args)
            elif isinstance(expr, Mul):
                terms = prod(self.most_terms(arg) for arg in expr.args)
            elif isinstance(expr, Pow) and expr.exp.is_Integer and expr.exp > 0:
                terms = self.most_terms(expr.base) ** int(expr.exp)
            else:
                terms = 1
            self.bounds[expr] = terms
        return terms

    def size(self, expr: Any) -> int:
        """The number of nodes of an expression."""
        size = self.sizes.get(expr)
        if size is None:
            size = self.sizes[expr] = 1 + sum(self.size(arg) for arg in expr.args)
        return size

    def size_of(self, terms: Sum) -> int:
        """The number of nodes that a sum of products has as an expression."""
        total = 1
        for (powers, other), coeff in terms.items():
            total += 1 + (coeff != 1) + (self.size(self.others[other]) if other else 0)
            for number, exponent in powers:
                total += self.size(self.factors[number]) + (2 if exponent != 1 else 0)
        return total

    def commuting(self, expr: Any) -> Any:
        """
        Returns the expression with a symbol for each number operator: functions of them commute.

        Raises
        ------
        NotShortened
            If there are other operators than number operators.
        """
        if expr.is_commutative:
            return expr
        if not expr.args or isinstance(expr, BosonOp):
            raise NotShortened
        args = []
        rest = list(expr.args)
        while rest:
            arg = rest.pop(0)
            if isinstance(expr, Mul) and isinstance(arg, BosonOp) and rest and rest[0] == Dagger(arg):
                a = rest.pop(0)
                if not a.is_annihilation:  # a * Dagger(a) is not the number operator
                    raise NotShortened
                args.append(self.symbols.setdefault(arg * a, Dummy(f"N_{a.name}")))
            else:
                args.append(self.commuting(arg))
        return expr.func(*args)

    def sum(self, expr: Any) -> Sum:
        """
        Returns a commuting expression as a sum of products, worked out only once.

        Raises
        ------
        NotShortened
            If it has more than `MAX_TERMS` terms, or parts that are not exact.
        """
        if expr not in self.sums:
            try:
                self.sums[expr] = self.multiply_out(expr)
            except NotShortened:
                self.sums[expr] = None
        result = self.sums[expr]
        if result is None:
            raise NotShortened
        return result

    def multiply_out(self, expr: Any) -> Sum:
        """The work of `sum`."""
        result: Sum = {}
        if isinstance(expr, Add):
            for arg in expr.args:
                for product, coeff in self.sum(arg).items():
                    add_term(result, product, coeff)
            return result
        if isinstance(expr, Mul):
            factors = expr.args
        elif isinstance(expr, Pow) and expr.exp.is_Integer and expr.exp > 0 and isinstance(expr.base, (Add, Mul)):
            factors = [expr.base] * int(expr.exp)
        elif expr.is_Float or expr.is_finite is False or expr is S.NaN:
            raise NotShortened
        elif expr.is_Rational:
            return {((), 0): fraction(expr)} if expr else {}
        else:
            base, exponent = (expr.base, expr.exp) if isinstance(expr, Pow) else (expr, S.One)
            if exponent.is_Integer and (base.is_Symbol or isinstance(base, Add)):
                number = numbered(base, self.factors, self.factor_numbers)
                return {(((number, int(exponent)),), 0): Fraction(1)}
            coeff, other = expr.as_coeff_Mul()
            return {((), numbered(other, self.others, self.other_numbers)): fraction(coeff)}
        result[(), 0] = Fraction(1)
        for factor in factors:
            result = self.multiply(result, self.sum(factor))
        return result

    def multiply(self, left: Sum, right: Sum) -> Sum:
        """Returns the product of two sums."""
        if len(left) * len(right) > 50 * MAX_TERMS:
            raise NotShortened
        if len(right) == 1 and ((), 0) in right:
            left, right = right, left
        if len(left) == 1 and ((), 0) in left:
            number = left[(), 0]
            return right if number == 1 else {product: coeff * number for product, coeff in right.items()}
        result: Sum = {}
        for (powers_l, other_l), coeff_l in left.items():
            for (powers_r, other_r), coeff_r in right.items():
                powers = add_exponents(powers_l, powers_r)
                coeff = coeff_l * coeff_r
                other = other_l or other_r
                if other_l and other_r:
                    (more, other), number = self.multiply_others(other_l, other_r)
                    powers = add_exponents(powers, more)
                    coeff *= number
                add_term(result, (powers, other), coeff)
        if len(result) > MAX_TERMS:
            raise NotShortened
        return result

    def multiply_others(self, left: int, right: int) -> tuple[Product, Fraction]:
        """
        Returns the product of what are not plain powers, and the number that comes out of it. sympy knows the rules:
        sqrt(2) * sqrt(2) = 2, sqrt(x) * sqrt(x) = x, exp(x) * exp(-x) = 1, I * I = -1, ...
        """
        known = self.multiplied.get((left, right))
        if known is None:
            coeff, product = Mul(self.others[left], self.others[right]).as_coeff_Mul()
            powers: list[tuple[int, int]] = []
            rest = []
            for factor in Mul.make_args(product):
                base, exponent = factor.as_base_exp()
                if exponent.is_Integer and (base.is_Symbol or isinstance(base, Add)):
                    powers.append((numbered(base, self.factors, self.factor_numbers), int(exponent)))
                else:
                    rest.append(factor)
            other = numbered(Mul(*rest), self.others, self.other_numbers)
            known = self.multiplied[left, right] = (tuple(sorted(powers)), other), fraction(coeff)
        return known

    def terms(self, expr: Expr) -> list[Expr]:
        """Returns the terms of a commuting expression, multiplied out (raises NotShortened as `sum`)."""
        return [self.term(product, coeff) for product, coeff in self.sum(expr).items()]

    def term(self, product: Product, coeff: Fraction) -> Expr:
        """Returns a product with its coefficient as a sympy expression."""
        term = self.built.get(product)
        if term is None:
            powers, other = product
            factors = [self.factors[number] ** exponent for number, exponent in powers]
            term = self.built[product] = Mul(*factors, self.others[other])
        return term if coeff == 1 else Mul(Rational(coeff.numerator, coeff.denominator), *Mul.make_args(term))

    def expression(self, terms: Sum) -> Expr:
        """Returns a sum of products as a sympy expression, with the number operators."""
        result = Add(*[self.term(product, coeff) for product, coeff in terms.items()])
        if not self.symbols:
            return result
        return result.xreplace({symbol: operator for operator, symbol in self.symbols.items()})


SHARED: ContextVar[Shortener | None] = ContextVar("shared shortener", default=None)


def current_shortener() -> Shortener:
    """Returns the shortener of the solve that is running, or a new one."""
    return SHARED.get() or Shortener()


@contextmanager
def shared_shortener() -> Generator[Shortener]:
    """Uses one shortener, and what it remembers, for everything inside; it is forgotten afterwards."""
    token = SHARED.set(Shortener())
    try:
        yield current_shortener()
    finally:
        SHARED.reset(token)


def fraction(number: Any) -> Fraction:
    """Returns a sympy Rational as a Fraction, which is faster to calculate with."""
    return Fraction(int(number.p), int(number.q))


def numbered(expr: Any, known: list[Any], numbers: dict[Any, int]) -> int:
    """Returns the number of an expression in a list, which it is added to if it is new."""
    number = numbers.get(expr)
    if number is None:
        number = numbers[expr] = len(known)
        known.append(expr)
    return number


def add_exponents(left: tuple[tuple[int, int], ...], right: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
    """Returns the product of two products of powers."""
    if not left or not right:
        return left or right
    powers = dict(left)
    for number, exponent in right:
        total = powers.get(number, 0) + exponent
        if total:
            powers[number] = total
        else:
            del powers[number]
    return tuple(sorted(powers.items()))


def add_term(terms: Sum, product: Product, coeff: Fraction) -> None:
    """Adds a term to a sum, in place."""
    total = terms.get(product, 0) + coeff
    if total:
        terms[product] = total
    else:
        terms.pop(product, None)
