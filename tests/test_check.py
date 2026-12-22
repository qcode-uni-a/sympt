"""`check` compares the energies of the effective Hamiltonian with exact ones."""

import warnings
from math import inf
from typing import Any

import numpy as np
import pytest
import sympy as sp

from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, hbar, t

W, w, u = (RDSymbol(name, order=0, positive=True) for name in ("W", "w", "u"))
g = RDSymbol("g", order=1, real=True)
a, b = BosonOp("a"), BosonOp("b")
spin = RDBasis("sigma", 2)
_, sx, sy, sz = spin.basis
rabi = w * Dagger(a) * a + W / 2 * sz, g * sx * (a + Dagger(a))
exchange = g * (Dagger(a) * b + Dagger(b) * a)
transmons = w * Dagger(a) * a + W * Dagger(b) * b - u / 2 * (Dagger(a) ** 2 * a**2 + Dagger(b) ** 2 * b**2)


def errors_of(frame: EffectiveFrame, *args: Any) -> list[float]:
    """The errors, without a warning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        errors = frame.check(*args)
    assert list(errors) == list(range(len(errors)))
    return list(errors.values())


@pytest.mark.parametrize("method", ["SW", "FD"])
def test_the_errors_fall_with_the_order_and_the_coupling(method: Any) -> None:
    frame = EffectiveFrame(*rabi, spin, verbose=False).solve(4, method)
    strong, weak = (errors_of(frame, {w: 1, W: 1.4, g: value}) for value in (0.01, 0.005))
    assert strong[0] > 100 * strong[2] > 1e4 * strong[4]
    # up to order n, the error is of order n + 1, or n + 2 for the even ones, since the odd ones vanish here
    for order in (0, 2, 4):
        assert strong[order] / weak[order] == pytest.approx(2 ** (order + 2), rel=0.1)


def test_a_state_whose_gap_to_a_missing_one_vanishes() -> None:
    # see test_numerical: |1, 2> and |0, 3> are degenerate, but the lowest states are not affected
    frame = EffectiveFrame(transmons, exchange, verbose=False).solve(4, "FD")
    errors = errors_of(frame, {w: 4.5, W: 5, u: 0.25, g: 0.01}, {a: 5, b: 5})
    assert errors[4] < 1e-7 < errors[2] < 1e-5


def test_couplings_that_are_kept_and_degenerate_states() -> None:
    V, mask = g * sp.Matrix([[0, 0, 1], [0, 0, 1], [1, 1, 0]]), Block(fin=sp.Matrix([[0, 0, 1], [0, 0, 1], [0, 0, 0]]))
    frame = EffectiveFrame(sp.diag(0, 0, W), V, symbol_values={W: 1, g: 0.05}, verbose=False).solve(4, "ACE", mask)
    assert errors_of(frame)[4] < 1e-6


@pytest.mark.parametrize(
    ("values", "bosons", "message"),
    [
        ({w: 1, W: 1.02, g: 0.01}, 10, "doesn't work well"),
        ({w: 1, W: 1, g: 0.01}, 10, "inf at order 4"),
        ({w: 1, W: 1.4, g: 0.1}, 4, "more than 4 states"),
    ],
)
def test_warnings(values: Any, bosons: int, message: str) -> None:
    frame = EffectiveFrame(*rabi, spin, verbose=False).solve(4, "FD")
    with pytest.warns(UserWarning, match=message):
        errors = frame.check(values, bosons)
    assert (errors[4] == inf) == (values[W] == 1)


def test_errors() -> None:
    frame = EffectiveFrame(*rabi, spin, verbose=False)
    with pytest.raises(AttributeError, match="solve"):
        frame.check()
    with pytest.raises(ValueError, match="need a value: g"):
        frame.solve(2).check({w: 1, W: 2})
    driven = EffectiveFrame(hbar * W * sz, hbar * g * sp.cos(w * t) * sx, spin, verbose=False).solve(2)
    with pytest.raises(ValueError, match="driven"):
        driven.check({w: 1, W: 2, g: 0.1})


def test_lambdify_with_a_resonance_in_the_symbol_values() -> None:
    values = {w: 4.5, W: 5, u: 0.25}
    frame = EffectiveFrame(transmons, exchange, symbol_values=values, verbose=False).solve(2, "FD")
    H = frame.lambdify([g], 3)(0.01)
    assert H[1, 1] == pytest.approx(5.0002) and not np.isfinite(H[5, 5])
