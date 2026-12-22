"""Input that would give a wrong result is refused, or gives a warning; other input doesn't."""

import re
import warnings
from typing import Any

import pytest
import sympy as sp
from sympy.physics.quantum import Dagger
from sympy.physics.quantum.fermion import FermionOp
from sympy.physics.quantum.pauli import SigmaX

from sympt import Block, BosonOp, EffectiveFrame, RDBasis, RDSymbol, hbar, t

W, w, alpha = (RDSymbol(name, order=0, positive=True) for name in ("W", "w", "alpha"))
g, c = RDSymbol("g", order=1, real=True), RDSymbol("c", order=1)  # c may be complex
a, b, f = BosonOp("a"), BosonOp("b"), FermionOp("f")
spin = RDBasis("sigma", 2)
_, sx, sy, sz = spin.basis
upper, lower = (sx + sp.I * sy) / 2, (sx - sp.I * sy) / 2
mode, coupling = w * Dagger(a) * a, sp.Matrix([[0, g], [g, 0]])


def messages(H: Any, V: Any, values: Any = None, max_order: int = 2, mask: Any = None) -> list[str]:
    """Solves a problem and returns its warnings, which have to point at this file."""
    subspaces = None if isinstance(H, sp.MatrixBase) else spin
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EffectiveFrame(H, V, subspaces, values, verbose=False).solve(max_order, "ACE" if mask else "FD", mask)
    assert all(warning.filename == __file__ for warning in caught)
    return [str(warning.message) for warning in caught]


@pytest.mark.parametrize(
    ("H", "V", "values", "message"),
    [
        (w * Dagger(f) * f, g * sx, None, "FermionOp"),
        (mode, g * (a + Dagger(a)) * SigmaX(), None, "SigmaX.*RDBasis"),
        (mode, g * sp.Symbol("X", commutative=False), None, "calculate with X"),
        (mode + W * sz, g * a * sx, None, r"not Hermitian.*g\*a"),
        (mode + W * sz, g * (a * upper - Dagger(a) * lower), None, "not Hermitian"),
        (mode, c * a, None, "not Hermitian"),
        (sp.diag(0, W), sp.Matrix([[0, c], [2 * c, 0]]), None, "not Hermitian"),
        (W * sz, g * sp.exp(sp.I * w * t) * sx, None, "not Hermitian"),
        (W * sz, c * sx, {c: 0.1j}, "not Hermitian"),
    ],
    ids=str,
)
def test_refused(H: Any, V: Any, values: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        messages(H, V, values)


def test_rotate_refuses_unknown_operators() -> None:
    with pytest.raises(ValueError, match="FermionOp"):
        EffectiveFrame(W * sz, g * sx, spin, verbose=False).solve(1).rotate(f)


transmons = w * Dagger(a) * a + W * Dagger(b) * b - alpha / 2 * (Dagger(a) ** 2 * a**2 + Dagger(b) ** 2 * b**2)


@pytest.mark.parametrize(
    ("H", "V", "values", "max_order", "message"),
    [
        (RDSymbol("E", order=0) * sz, c * sx, None, 2, "real: E, c"),
        (W * sz, g * sp.sqrt(RDSymbol("x", order=0, real=True)) * sx, None, 2, r"real: sqrt\(x\)"),
        # sqrt(2) g / (W - w) with two bosons
        (mode + W * sz / 2, g * (a * upper + Dagger(a) * lower), {w: 1, W: 1.001, g: 0.05}, 2, "71 times"),
        (transmons, g * (Dagger(a) * b + Dagger(b) * a), {w: 5, W: 5.3, alpha: 0.25, g: 0.005}, 2, "b: 2 -> 1.*0.14"),
        # three photons have nearly the energy of the spin
        (mode + W * sz / 2, g * (a + Dagger(a)) * sx, {w: 1, W: 3.0001, g: 0.05}, 3, "a: 1 -> 4"),
        (hbar * W * sz / 2, hbar * g * sp.cos(w * t) * sx, {W: 1, w: 0.99, g: 0.01}, 2, "0.5 times"),
    ],
    ids=str,
)
def test_warning(H: Any, V: Any, values: Any, max_order: int, message: str) -> None:
    (warning,) = messages(H, V, values, max_order)
    assert re.search(message, warning)


@pytest.mark.parametrize(
    ("H", "V", "values"),
    [
        (mode + W * sz, c * a * upper + sp.conjugate(c) * Dagger(a) * lower, None),
        (W * sz, c * sx, {c: 0.01}),
        # rounding errors, and what sympy doesn't simplify
        (sp.diag(0, W), g * sp.Matrix([[0, 0.1 + 0.2], [0.3, 0]]), None),
        (sp.diag(0, W), g * sp.Matrix([[0, sp.sin(w) ** 2 + sp.cos(w) ** 2], [1, 0]]), None),
        # far from resonances, at the limit, and without a value for g
        (mode + W * sz / 2, g * (a + Dagger(a)) * sx, {w: 1, W: 3.0001, g: 0.05}),
        (hbar * W * sz / 2, hbar * g * sp.cos(w * t) * sx, {W: 1, w: 0.5, g: 0.01}),
        (sp.diag(0, W), coupling, {W: 0.3, g: 0.03}),
        (sp.diag(0, W), coupling, {W: 0.001}),
    ],
    ids=str,
)
def test_no_warning(H: Any, V: Any, values: Any) -> None:
    assert messages(H, V, values) == []


def test_only_eliminated_couplings_count() -> None:
    H, V = sp.diag(0, w, W), g * (sp.ones(3) - sp.eye(3))
    values, mask = {w: 0.001, W: 5, g: 0.05}, Block(fin=sp.Matrix([[0, 0, 1], [0, 0, 1], [0, 0, 0]]))
    assert messages(H, V, values, mask=mask) == []
    assert "state 1 -> 0" in messages(H, V, values)[0]
