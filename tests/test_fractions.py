"""Adding up fractions one by one gives the same as sympy's cancel."""

import random

import pytest
import sympy as sp

from sympt import BosonOp, Dagger, RDSymbol, t
from sympt.fractions import cancel, exponentials

w, u, v = (RDSymbol(name, order=0, positive=True) for name in "wuv")
phase = sp.exp(sp.I * w * t)


def fractions(rng: random.Random, imaginary: bool) -> sp.Expr:
    """A sum of six fractions with exponentials (sympy's cancel, to compare with, takes very long for more)."""
    numbers = [1, 2, -3, sp.Rational(1, 2)] + ([sp.I, 1 + sp.I] if imaginary else [])
    factors = [w, u, w + u, w - u, u - 2 * v]
    terms = []
    for _ in range(6):
        numerator = rng.choice(numbers) * rng.choice([w, u, 1]) * phase ** rng.choice([-2, 0, 1, 2])
        terms.append(numerator / (rng.choice(factors) * rng.choice(factors)))
    return sp.Add(*terms)


def value(expr: sp.Expr) -> complex:
    return complex(expr.subs({w: 1.3, u: 0.7, v: 2.9, t: 0.4, BosonOp("a"): 1, Dagger(BosonOp("a")): 3}).evalf(30))


@pytest.mark.parametrize("seed", range(8))
def test_same_as_sympy(seed: int) -> None:
    expr = fractions(random.Random(seed), imaginary=False)
    assert cancel(expr) == expr.cancel()


@pytest.mark.parametrize("seed", range(8))
def test_complex_numbers(seed: int) -> None:
    # one fraction with a real denominator (sympy takes many seconds for some of them)
    expr = fractions(random.Random(seed), imaginary=True)
    result = cancel(expr)
    assert value(result) == pytest.approx(value(expr))
    numerator, denominator = sp.fraction(result)
    assert not denominator.subs(phase, 1).has(sp.I)
    assert not any(term.as_numer_denom()[1].free_symbols - {t} - set(phase.free_symbols) for term in numerator.args)


@pytest.mark.parametrize(
    "extra",
    [
        sp.sqrt(w),  # roots
        0.5 * w,  # Floats
        sp.sqrt(2) * sp.exp(u * t),
        sp.cos(v),
        1 / (w + Dagger(BosonOp("a")) * BosonOp("a")),  # operators
    ],
    ids=str,
)
def test_what_is_left_to_sympy(extra: sp.Expr) -> None:
    expr = fractions(random.Random(0), imaginary=False) + extra
    assert value(cancel(expr)) == pytest.approx(value(expr))


def test_complex_denominators() -> None:
    expr = sp.Add(*[1 / (w + sp.I * u), 1 / (w - sp.I * u), w / (w + u), u / (w + u), sp.I * w / u])
    assert value(cancel(expr)) == pytest.approx(value(expr))


def test_cancels_to_zero_and_numbers() -> None:
    terms = [w / (w - u), -u / (w - u), v / (v + u), u / (v + u)]
    assert cancel(sp.Add(*terms, -2 * w / (w + v), -2 * v / (w + v))) == 0
    assert cancel(sp.Add(*terms, w / (w + v), v / (w + v))) == 3


def test_exponentials() -> None:
    # multiples of one exponent are powers of one symbol, also with fractions
    expr = sp.exp(sp.I * w * t / 2) + sp.exp(-sp.I * w * t) + sp.exp(u)
    symbols = exponentials(expr)
    half, minus = symbols[sp.exp(sp.I * w * t / 2)], symbols[sp.exp(-sp.I * w * t)]
    assert minus == half**-2
    assert symbols[sp.exp(u)] not in (half, 1 / half)
