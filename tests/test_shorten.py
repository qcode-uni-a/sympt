"""Multiplying out the solver's nested elements: the result is equal, never longer, and 0 if everything cancels."""

import random

import pytest
import sympy as sp

from sympt import BosonOp, Dagger, RDSymbol, t
from sympt.shorten import BUDGET, NotShortened, Shortener, current_shortener, shared_shortener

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
            result = shortener.expression(shortener.sum(shortener.commuting(expression)))
        except NotShortened:
            continue
        assert value(result) == pytest.approx(value(expression)), expression
        with_symbols = shortener.commuting(expression)
        assert shortener.cost(shortener.shorten(with_symbols)) <= shortener.cost(with_symbols)


def test_hidden_zeros_are_found() -> None:
    # without w + N in a denominator: (w + N) / (w + N) = 1 needs fractions to be combined
    parts = [part for part in PARTS if part != 1 / (w + N)]
    rng = random.Random(2)
    for _ in range(300):
        p, q, r = (nested(1, rng, parts) for _ in range(3))
        assert Shortener().shorten(p * (q + r) * q - p * q**2 - p * r * q) == 0


@pytest.mark.parametrize(
    "zero",
    [
        sp.sqrt(2) * (sp.sqrt(2) * x + y) - 2 * x - sp.sqrt(2) * y,
        sp.I * (sp.I * x + y) + x - sp.I * y,
        phase * (1 / phase + x) - 1 - x * phase,
        sp.exp(2 * x + 2 * y) - sp.exp(x + y) * (sp.exp(x + y) + 1) + sp.exp(x + y),
        sp.sqrt(x) * (sp.sqrt(x) + y) - x - y * sp.sqrt(x),
        N * (M + x) - (M + x) * N,  # number operators commute
        N * (N + 1) - N**2 - N,
        (x + 1 / (w + N)) * M - x * M - M / (w + N),
    ],
    ids=str,
)
def test_rules_for_products(zero: sp.Expr) -> None:
    assert zero != 0
    assert Shortener().shorten(zero) == 0


def test_number_operators_keep_their_order() -> None:
    # a * Dagger(a) is N + 1, not N, and Dagger(a)**2 * a**2 is N (N - 1): left alone rather than mixed up
    for operator in (a * Dagger(a), Dagger(a) ** 2 * a**2):
        expression = operator * (x + y) - operator * x - operator * y + (x + y) ** 2 - x**2 - 2 * x * y - y**2
        assert Shortener().shorten(expression) is expression


def test_infinities_do_not_cancel() -> None:
    expression = sp.Add(x * (sp.zoo + y), sp.Mul(-x, sp.zoo + y, evaluate=False), evaluate=False)
    assert Shortener().shorten(expression) is expression


def test_wasted_work_is_limited() -> None:
    # nothing cancels in these: it stops trying when the budget is used up, until something is gained
    shortener = Shortener()
    symbols = sp.symbols("d:30")
    for i in range(1, 40):
        long = sp.Mul(*[sum(symbols) + i * j for j in range(1, 4)])
        assert shortener.shorten(long) is long
    assert shortener.work < 3 * BUDGET
    assert shortener.budget == 0
    # what costs no more than an operation on the expression is still tried, and earns a new budget
    nested = sp.S.Zero
    for symbol in symbols[:4]:
        nested = (nested + symbol) * (x + 1) - symbol * x - symbol
    assert shortener.shorten(nested) == 0
    assert shortener.budget > 0
    # and every result is remembered
    assert shortener.shorten(long) is long


def test_the_form_with_fewer_different_parts() -> None:
    # the same sum many times: a tree with millions of nodes, but only a few parts, so it stays as it is
    nested: sp.Expr = x + y
    for i in range(20):
        nested = nested * (nested + i)
    shortener = Shortener()
    cost = shortener.cost(nested)
    assert cost < 300
    assert shortener.shorten(nested) is nested


def test_one_shortener_for_a_solve() -> None:
    assert current_shortener() is not current_shortener()
    with shared_shortener() as shared:
        assert current_shortener() is current_shortener() is shared
    assert current_shortener() is not shared


def test_what_stays_as_it_is() -> None:
    for expression in (
        (x + y) ** 3,  # longer when multiplied out
        x * (0.1 + y) - 0.1 * x - x * y,  # Floats: not exact
        a * (x + y) - a * x - a * y,  # not a function of number operators
        sum(sp.symbols("c:40")) ** 9 - 1,  # far too many terms
    ):
        assert Shortener().shorten(expression) is expression
