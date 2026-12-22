"""Multiplying out the solver's nested elements: the result is equal, never longer, and 0 if everything cancels."""

import random

import pytest
import sympy as sp

from sympt import BosonOp, Dagger, RDSymbol, t
from sympt.shorten import NotShortened, Shortener

a, b = BosonOp("a"), BosonOp("b")
N, M = Dagger(a) * a, Dagger(b) * b
w = RDSymbol("w", order=0, positive=True)
x, y = sp.symbols("x y", positive=True)
theta, z = sp.Symbol("theta", real=True), sp.Symbol("z")
phase = sp.exp(sp.I * w * t)
# everything the elements are made of: symbols, exponentials, energy denominators, number operators, numbers
PARTS: list[sp.Expr] = [
    *(x, y, w, sp.sqrt(x), 1 / x, 1 / (x - y), sp.cos(theta), sp.conjugate(z)),
    *(phase, 1 / phase, phase**2, sp.exp(2 * sp.I * w * t + x), sp.exp(x / 3)),
    *(N, M, N**2, 1 / (w + N), (w - N) ** -2),
    *(sp.I, sp.Rational(2, 3), sp.sqrt(2), sp.pi),
]


def nested(depth: int, rng: random.Random, parts: list[sp.Expr] = PARTS) -> sp.Expr:
    """A random expression of nested sums, products and powers."""
    if depth == 0:
        return rng.choice(parts)
    kind = rng.choice([sp.Add, sp.Mul, sp.Pow])
    if kind is sp.Pow:
        return nested(depth - 1, rng, parts) ** rng.choice([2, 3])
    return kind(*[nested(depth - 1, rng, parts) for _ in range(rng.randint(2, 3))])


def value(expression: sp.Expr) -> complex:
    """The value for some numbers, with 3 bosons in a and 5 in b."""
    occupied = expression.xreplace({Dagger(a): sp.Integer(3), a: sp.S.One, Dagger(b): sp.Integer(5), b: sp.S.One})
    return complex(occupied.subs({x: 1.3, y: 0.7, w: 2.1, theta: 0.4, z: 0.3 + 0.8j, t: 0.9}).evalf(30))


def test_multiplied_out_is_equal() -> None:
    rng = random.Random(1)
    for _ in range(300):
        expression = nested(rng.randint(1, 3), rng)
        shortener = Shortener()
        try:
            result = shortener.expression(shortener.polynomial(expression))
        except NotShortened:
            continue
        assert value(result) == pytest.approx(value(expression)), expression
        assert shortener.size(shortener.shorten(expression)) <= shortener.size(expression)


def test_hidden_zeros_are_found() -> None:
    # without w + N in a denominator: (w + N) / (w + N) = 1 needs fractions to be combined
    parts = [part for part in PARTS if part != 1 / (w + N)]
    rng = random.Random(2)
    for _ in range(300):
        p, q, r = (nested(1, rng, parts) for _ in range(3))
        assert Shortener().shorten(p * (q + r) * q - p * q**2 - p * r * q) == 0


def test_what_stays_as_it_is() -> None:
    for expression in (
        (x + y) ** 3,  # longer when multiplied out
        x * (0.1 + y) - 0.1 * x - x * y,  # Floats: not exact
        a * (x + y) - a * x - a * y,  # not a function of number operators
        sum(sp.symbols("c:40")) ** 9 - 1,  # far too many terms
    ):
        assert Shortener().shorten(expression) is expression
