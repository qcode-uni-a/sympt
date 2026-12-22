"""
Shortens the matrix elements that the solver builds up from order to order.

Each order is made of products and sums of the orders before it, so its elements are deeply nested, while most of it often
cancels: a fifth order with 27000 operations can be a sum of ten terms, or zero. `Shortener` multiplies such an element
out, which is much faster than ``sympy.expand``: every part, and every product of two factors, is worked out once, however
often it occurs. Fractions with different denominators are not combined.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from sympy import Add, Dummy, Expr, Mul, Pow, Rational, S
from sympy.physics.quantum import Dagger
from sympy.physics.quantum.boson import BosonOp

# A sum of products, by their number in `Shortener.products`, with their coefficients. Zero is the empty sum.
type Sum = dict[int, Fraction]

# Elements that have more terms than this along the way stay as they are.
MAX_TERMS = 3000


class NotShortened(Exception):
    """The expression is too long when multiplied out, not exact, or not a function of number operators."""


class Shortener:
    """
    Shortens functions of commuting symbols and of the number operators ``Dagger(a) * a``.

    Use one object for expressions that share parts, such as the elements of a matrix.
    """

    def __init__(self) -> None:
        self.products: list[Any] = []
        self.numbers: dict[Any, int] = {}
        self.multiplied: dict[tuple[int, int], tuple[int, Fraction]] = {}
        self.sums: dict[Any, Sum | None] = {}
        self.sizes: dict[Any, int] = {}
        self.symbols: dict[Any, Dummy] = {}  # {number operator: the symbol that stands for it}
        self.one = self.number(S.One)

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
        try:
            terms = self.sum(self.commuting(expr))
        except NotShortened:
            return expr
        if len(terms) >= self.size(expr):
            return expr
        result = self.expression(terms)
        return result if self.size(result) < self.size(expr) else expr

    def size(self, expr: Any) -> int:
        """The number of nodes of an expression."""
        size = self.sizes.get(expr)
        if size is None:
            size = self.sizes[expr] = 1 + sum(self.size(arg) for arg in expr.args)
        return size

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
                for number, coeff in self.sum(arg).items():
                    add_term(result, number, coeff)
            return result
        if isinstance(expr, Mul):
            factors = expr.args
        elif isinstance(expr, Pow) and expr.exp.is_Integer and expr.exp > 0:
            factors = [expr.base] * int(expr.exp)
        elif expr.is_Float or expr.is_finite is False or expr is S.NaN:
            raise NotShortened
        else:
            coeff, product = expr.as_coeff_Mul()
            return {self.number(product): fraction(coeff)} if coeff else {}
        result[self.one] = Fraction(1)
        for factor in factors:
            result = self.multiply(result, self.sum(factor))
        return result

    def multiply(self, left: Sum, right: Sum) -> Sum:
        """Returns the product of two sums."""
        if len(left) * len(right) > 50 * MAX_TERMS:
            raise NotShortened
        result: Sum = {}
        for i, coeff_i in left.items():
            for j, coeff_j in right.items():
                known = self.multiplied.get((i, j))
                if known is None:
                    # sympy knows the rules: sqrt(2) * sqrt(2) = 2, exp(x) * exp(-x) = 1, I * I = -1, ...
                    coeff, product = Mul(self.products[i], self.products[j]).as_coeff_Mul()
                    known = self.multiplied[i, j] = self.number(product), fraction(coeff)
                add_term(result, known[0], coeff_i * coeff_j * known[1])
        if len(result) > MAX_TERMS:
            raise NotShortened
        return result

    def number(self, product: Any) -> int:
        """The number of a product, a new one if it has not occurred before."""
        number = self.numbers.get(product)
        if number is None:
            number = self.numbers[product] = len(self.products)
            self.products.append(product)
        return number

    def expression(self, terms: Sum) -> Expr:
        """Returns a sum of products as a sympy expression, with the number operators."""
        result = Add(*[Rational(c.numerator, c.denominator) * self.products[number] for number, c in terms.items()])
        return result.xreplace({symbol: operator for operator, symbol in self.symbols.items()})


def fraction(number: Any) -> Fraction:
    """Returns a sympy Rational as a Fraction, which is faster to calculate with."""
    return Fraction(int(number.p), int(number.q))


def add_term(terms: Sum, number: int, coeff: Fraction) -> None:
    """Adds a term to a sum, in place."""
    total = terms.get(number, 0) + coeff
    if total:
        terms[number] = total
    else:
        terms.pop(number, None)
