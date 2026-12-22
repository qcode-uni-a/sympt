"""Energies and interactions against published formulas and exact diagonalization."""

import numpy as np
import pytest
import sympy as sp

from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol

w1, w2, wc, alpha, W = (RDSymbol(name, order=0, positive=True) for name in ("w1", "w2", "wc", "alpha", "W"))
g, h = RDSymbol("g", order=1, positive=True), RDSymbol("h", order=1, positive=True)
a, b, c = BosonOp("a"), BosonOp("b"), BosonOp("c")
spin, orbital = RDBasis("sigma", 2), RDBasis("tau", 3)
_, sx, sy, sz = spin.basis


def number(mode: BosonOp) -> sp.Expr:
    return Dagger(mode) * mode


def exchange(x: BosonOp, y: BosonOp) -> sp.Expr:
    return Dagger(x) * y + Dagger(y) * x


def transmon(frequency: sp.Expr, mode: BosonOp) -> sp.Expr:
    return frequency * number(mode) - alpha / 2 * Dagger(mode) ** 2 * mode**2


def test_two_transmons() -> None:
    frame = EffectiveFrame(transmon(w1, a) + transmon(w2, b), g * exchange(a, b), verbose=False).solve(2, "FD")
    zz = 2 * g**2 * (1 / (w1 - w2 - alpha) + 1 / (w2 - w1 - alpha))
    assert sp.simplify(frame.interaction(a, b) + zz) == 0
    assert frame.interaction(a, a, order=0) == -alpha and frame.interaction(a, b, order=0) == 0
    assert sp.simplify(frame.energy({a: 1}) - w1 - g**2 / (w1 - w2)) == 0 and frame.energy() == 0
    # factored, so that the resonances can be seen
    denominator = sp.denom(frame.interaction(a, b))
    assert denominator.is_Mul and {abs(f.subs({w1: 9, w2: 5, alpha: 1})) for f in denominator.args} == {3, 5}


def test_dispersive_shift_of_a_qubit() -> None:
    raising = (sx + sp.I * sy) / 2
    V = g * (a * raising + Dagger(a) * (sx - sp.I * sy) / 2)
    frame = EffectiveFrame(w1 * number(a) + W / 2 * sz, V, spin, verbose=False).solve(2)
    # chi = g**2 / (W - w1); the state 0 of the spin has the higher energy, so the shift is -2 chi
    assert sp.simplify(frame.interaction(a, spin) + 2 * g**2 / (W - w1)) == 0
    assert frame.interaction(spin, a) == frame.interaction(a, spin)
    assert sp.simplify(frame.energy({spin: 0}) - frame.energy({spin: 1}) - W - g**2 / (W - w1)) == 0


def test_zz_of_two_transmons_with_a_coupler_is_exact_for_weak_coupling() -> None:
    H = transmon(w1, a) + transmon(w2, b) + wc * number(c)
    frame = EffectiveFrame(H, g * (exchange(a, c) + exchange(b, c)), verbose=False).solve(4, "FD")
    zz = float(frame.interaction(a, b).subs({w1: 5, w2: 5.3, wc: 7, alpha: 0.25, g: 0.02}))
    lower, one = np.diag(np.sqrt(np.arange(1.0, 5)), 1), np.eye(5)
    A, B, C = (
        np.kron(np.kron(*pair), last) for *pair, last in ((lower, one, one), (one, lower, one), (one, one, lower))
    )
    full = 5 * A.T @ A + 5.3 * B.T @ B + 7 * C.T @ C - 0.125 * (A.T @ A.T @ A @ A + B.T @ B.T @ B @ B)
    full += 0.02 * ((A + B).T @ C + C.T @ (A + B))
    energies, states = np.linalg.eigh(full)
    E = {(i, j): energies[np.argmax(abs(states[25 * i + 5 * j]))] for i in (0, 1) for j in (0, 1)}
    assert zz == pytest.approx(E[1, 1] - E[1, 0] - E[0, 1] + E[0, 0], rel=1e-2)


def test_states_of_several_subspaces() -> None:
    H = W * sp.diag(0, 1, 10, 11, 20, 21)  # tau: 0, 10, 20; sigma: 0, 1
    frame = EffectiveFrame(H, h * sp.eye(6)[:, ::-1], [orbital, spin], verbose=False).solve(1, "FD")
    assert frame.energy({orbital: 2, spin: 1}, order=0) == 21 * W and frame.energy({orbital: 1}, order=0) == 10 * W


def test_rows_of_a_matrix() -> None:
    frame = EffectiveFrame(sp.diag(0, W, 3 * W), g * (sp.ones(3) - sp.eye(3)), verbose=False).solve(2, "FD")
    assert frame.energy(1) == W + g**2 / (2 * W) and frame.energy(0) == frame.energy()
    assert [frame.energy(row, order=0) for row in range(3)] == [0, W, 3 * W]
    with pytest.raises(ValueError, match="states 0 to 2, not 3"):
        frame.energy(3)


def test_values_with_floats() -> None:
    V = g * exchange(a, b)
    values = {w1: 5.0, w2: 5.3, alpha: 0.25}
    frame = EffectiveFrame(transmon(w1, a) + transmon(w2, b), V, symbol_values=values, verbose=False).solve(2, "FD")
    assert float(frame.interaction(a, b).subs(g, 0.01)) == pytest.approx(4 * 0.25 * 1e-4 / (0.25**2 - 0.3**2))


def test_errors() -> None:
    H, V = w1 * number(a) + W / 2 * sz, g * sx * (a + Dagger(a))
    with pytest.raises(AttributeError, match="solve"):
        EffectiveFrame(H, V, spin, verbose=False).energy()
    frame = EffectiveFrame(H, V, spin, verbose=False).solve(2)
    with pytest.raises(ValueError, match="couples this state"):  # by the terms with a**2
        frame.interaction(a, spin)
    frame.solve(2, "FD")
    assert frame.interaction(a, spin) != 0
    with pytest.raises(ValueError, match="Not a mode or subspace.*b"):
        frame.energy({b: 1})
    with pytest.raises(ValueError, match="states 0 to 1, not 2"):
        frame.energy({spin: 2})
