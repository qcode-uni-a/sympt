"""
Shortens the matrix elements that the solver builds up from order to order.

Each order is made of products and sums of the orders before it, so its elements are deeply nested, while most of it often
cancels: a fifth order with 27000 operations can be a sum of ten terms, or zero. `Shortener` multiplies such an element
out as a polynomial in the quantities it is made of (symbols, exponentials, energy denominators, number operators, ...),
which is much faster than ``sympy.expand``: every part is worked out once, however often it occurs. Fractions with
different denominators are not combined.
"""

from __future__ import annotations

from fractions import Fraction
from math import floor
from typing import Any

from sympy import Add, Expr, I, Integer, Mul, Pow, Rational, S, exp
from sympy.physics.quantum import Dagger, Operator
from sympy.physics.quantum.boson import BosonOp

# A product of powers of the quantities (their number, the exponent), sorted, and a sum of such products with their
# coefficients. Zero is the empty sum. Exponents can be negative, and fractions for roots.
type Monomial = tuple[tuple[int, int | Fraction], ...]
type Polynomial = dict[Monomial, Fraction]

# Elements that have more terms than this along the way stay as they are.
MAX_TERMS = 3000


class NotShortened(Exception):
    """The expression is too long when multiplied out, or not a polynomial that can be worked out exactly."""


class Shortener:
    """
    Shortens expressions: functions of commuting symbols and of the number operators ``Dagger(a) * a``.

    Use one object for expressions that share parts, such as the elements of a matrix.
    """

    def __init__(self) -> None:
        self.quantities: list[Any] = []
        self.numbers: dict[Any, int] = {}
        self.polynomials: dict[Any, Polynomial | None] = {}
        self.sizes: dict[Any, int] = {}
        # the numbers that occur under a root, by the number of the quantity
        self.roots: dict[int, Fraction] = {}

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
            polynomial = self.polynomial(expr)
        except NotShortened:
            return expr
        if sum(1 + len(monomial) for monomial in polynomial) >= self.size(expr):
            return expr
        result = self.expression(polynomial)
        return result if self.size(result) < self.size(expr) else expr

    def size(self, expr: Any) -> int:
        """The number of nodes of an expression."""
        size = self.sizes.get(expr)
        if size is None:
            size = self.sizes[expr] = 1 + sum(self.size(arg) for arg in expr.args)
        return size

    def number(self, quantity: Any) -> int:
        """The number of a quantity, a new one if it has not occurred before."""
        number = self.numbers.get(quantity)
        if number is None:
            number = self.numbers[quantity] = len(self.quantities)
            self.quantities.append(quantity)
        return number

    def polynomial(self, expr: Any) -> Polynomial:
        """
        Returns the expression as a polynomial, worked out only once.

        Raises
        ------
        NotShortened
            If it has more than `MAX_TERMS` terms, or parts that can't be treated as commuting and exact.
        """
        if expr not in self.polynomials:
            try:
                self.polynomials[expr] = self._polynomial(expr)
            except NotShortened:
                self.polynomials[expr] = None
        polynomial = self.polynomials[expr]
        if polynomial is None:
            raise NotShortened
        return polynomial

    def _polynomial(self, expr: Any) -> Polynomial:
        if expr.is_Rational:
            return {(): Fraction(int(expr.p), int(expr.q))} if expr else {}
        if expr.is_Float or expr in (S.Infinity, S.NegativeInfinity, S.ComplexInfinity, S.NaN):
            raise NotShortened
        result: Polynomial = {(): Fraction(1)}
        if isinstance(expr, Add):
            result = {}
            for arg in expr.args:
                for monomial, coeff in self.polynomial(arg).items():
                    add_term(result, monomial, coeff)
            return result
        if isinstance(expr, Mul):
            factors = number_operators(expr)
            if len(factors) == 1:  # expr is a number operator
                return {((self.number(expr), 1),): Fraction(1)}
            for factor in factors:
                result = self.product(result, self.polynomial(factor))
            return result
        if isinstance(expr, Pow) and expr.exp.is_Integer and expr.exp > 0:
            base = self.polynomial(expr.base)
            for _ in range(int(expr.exp)):
                result = self.product(result, base)
            return result
        return self.single(expr)

    def single(self, expr: Any) -> Polynomial:
        """The polynomial of an expression that is one quantity, or an integer power of one."""
        if isinstance(expr, exp):
            # exp(2*I*w*t) and exp(-I*w*t) are powers of exp(I*w*t)
            coeff, rest = expr.args[0].as_coeff_Mul()
            if isinstance(rest, Add):  # the same for sums: exp(2*x + 2*y) and exp(-x - y)
                content, rest = rest.primitive()
                coeff *= content
                if rest.could_extract_minus_sign():
                    coeff, rest = -coeff, -rest
            if coeff.is_Rational:
                return {((self.number(exp(rest / coeff.q)), int(coeff.p)),): Fraction(1)}
        if not expr.is_commutative:
            # only functions of number operators commute with each other
            operators = expr.atoms(Operator)
            if isinstance(expr, BosonOp) or not operators or not all(isinstance(op, BosonOp) for op in operators):
                raise NotShortened
        if expr == I:  # the square root of -1
            return self.power(Integer(-1), Rational(1, 2))
        if isinstance(expr, Pow) and expr.exp.is_Rational:
            return self.power(expr.base, expr.exp)
        return {((self.number(expr), 1),): Fraction(1)}

    def power(self, base: Any, exponent: Any) -> Polynomial:
        """The polynomial of a rational power of one quantity."""
        number = self.number(base)
        if base.is_Rational:
            self.roots[number] = Fraction(int(base.p), int(base.q))
        power = Fraction(int(exponent.p), int(exponent.q))
        return {((number, int(power) if power.denominator == 1 else power),): Fraction(1)}

    def product(self, left: Polynomial, right: Polynomial) -> Polynomial:
        """Returns the product of two polynomials."""
        if len(left) * len(right) > 50 * MAX_TERMS:
            raise NotShortened
        result: Polynomial = {}
        for monomial_l, coeff_l in left.items():
            for monomial_r, coeff_r in right.items():
                monomial, factor = self.multiply(monomial_l, monomial_r)
                add_term(result, monomial, coeff_l * coeff_r * factor)
        if len(result) > MAX_TERMS:
            raise NotShortened
        return result

    def multiply(self, left: Monomial, right: Monomial) -> tuple[Monomial, Fraction | int]:
        """Returns the product of two monomials, and the number that comes out of it (sqrt(2) * sqrt(2) = 2)."""
        if not left or not right:
            return left or right, 1
        factor: Fraction | int = 1
        powers = dict(left)
        for number, power in right:
            if number not in powers:
                powers[number] = power
                continue
            total = powers[number] + power
            root = self.roots.get(number)
            if root is not None:
                factor *= root ** floor(total)
                total -= floor(total)
            if total:
                powers[number] = int(total) if total.denominator == 1 else total
            else:
                del powers[number]
        return tuple(sorted(powers.items())), factor

    def expression(self, polynomial: Polynomial) -> Expr:
        """Returns a polynomial as a sympy expression."""
        terms = []
        for monomial, coeff in polynomial.items():
            factors: list[Any] = [Rational(coeff.numerator, coeff.denominator)]
            operators = []
            for number, power in monomial:
                quantity = self.quantities[number]
                exponent = Rational(power.numerator, power.denominator)
                if isinstance(quantity, exp):
                    factors.append(exp(exponent * quantity.args[0]))
                elif isinstance(quantity, Mul) and isinstance(power, int) and power > 0:
                    operators.extend([quantity] * power)  # a number operator: N**2 is written out, as sympy does
                else:
                    factors.append(quantity**exponent)
            terms.append(Mul(*factors, *operators))
        return Add(*terms)


def add_term(polynomial: Polynomial, monomial: Monomial, coeff: Fraction) -> None:
    """Adds a term to a polynomial, in place."""
    total = polynomial.get(monomial, 0) + coeff
    if total:
        polynomial[monomial] = total
    else:
        polynomial.pop(monomial, None)


def number_operators(product: Mul) -> list[Any]:
    """
    Returns the factors of a product, with each ``Dagger(a), a`` joined to the number operator ``Dagger(a) * a``.

    Raises
    ------
    NotShortened
        If a ladder operator is left over.
    """
    factors: list[Any] = []
    rest = list(product.args)
    while rest:
        factor = rest.pop(0)
        if isinstance(factor, BosonOp):
            if factor.is_annihilation or not rest or rest[0] != Dagger(factor):
                raise NotShortened
            factor = factor * rest.pop(0)
        factors.append(factor)
    return factors
