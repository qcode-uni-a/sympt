"""The numerical functions of `lambdify` against exact numerics and the symbolic results."""

from typing import Any

import numpy as np
import pytest
import sympy as sp

from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, hbar, t

W, w, g = (
    RDSymbol("W", order=0, positive=True),
    RDSymbol("w", order=0, positive=True),
    RDSymbol("g", order=1, real=True),
)
a, b = BosonOp("a"), BosonOp("b")
spin = RDBasis("sigma", 2)
_, sx, _, sz = spin.basis

SIZE = 30
lower = np.diag(np.sqrt(np.arange(1.0, SIZE)), 1)
number, X, Z = lower.T @ lower, np.array([[0, 1], [1, 0]]), np.diag([1, -1])


@pytest.fixture(scope="module")
def rabi() -> EffectiveFrame:
    return EffectiveFrame(w * Dagger(a) * a + W / 2 * sz, g * sx * (a + Dagger(a)), spin, verbose=False).solve(4, "FD")


def test_energies_are_exact_for_weak_coupling(rabi: EffectiveFrame) -> None:
    H = rabi.lambdify([W, w, g])(1.3, 1, 0.01)
    full = np.kron(np.eye(2), number) + 0.65 * np.kron(Z, np.eye(SIZE)) + 0.01 * np.kron(X, lower + lower.T)
    assert H.shape == (20, 20) and np.allclose(H, np.diag(np.diag(H)))
    assert np.sort(np.diag(H))[:8] == pytest.approx(np.linalg.eigvalsh(full)[:8], abs=1e-7)


def test_arrays_give_one_matrix_for_each_value(rabi: EffectiveFrame) -> None:
    H, values = rabi.lambdify([W, w, g], bosons=3), np.linspace(1.5, 2, 5)
    assert H(values, 1, 0.01).shape == (5, 6, 6)
    assert np.allclose(H(values, 1, 0.01)[3], H(values[3], 1, 0.01))
    assert H(values[:, None], 1, values[:2] / 100).shape == (5, 2, 6, 6)


def test_the_order_of_states_and_modes() -> None:
    # energies that tell the states apart; the terms that change both modes are kept
    H = w * Dagger(a) * a + W * Dagger(b) * b + g * (a * Dagger(b) + Dagger(a) * b)
    V = g * (a + Dagger(a))
    frame = EffectiveFrame(H, V, verbose=False).solve(1)
    matrix = frame.lambdify([w, W, g], {a: 3, b: 4})(100, 1, 0.5)
    a_, b_ = np.kron(lower[:3, :3], np.eye(4)), np.kron(np.eye(3), lower[:4, :4])
    assert np.allclose(matrix, 100 * a_.T @ a_ + b_.T @ b_ + 0.5 * (a_ @ b_.T + a_.T @ b_))


def test_operators_are_transformed(rabi: EffectiveFrame) -> None:
    # the expectation values in the exact eigenstates; the error falls with g**6
    full = np.kron(np.eye(2), number) + 0.65 * np.kron(Z, np.eye(SIZE)) + 0.005 * np.kron(X, lower + lower.T)
    _, states = np.linalg.eigh(full)
    H, sigma_z = (rabi.lambdify([W, w, g], operator=o)(1.3, 1, 0.005) for o in (None, sz))
    expected = np.einsum("ik,ij,jk->k", states, np.kron(Z, np.eye(SIZE)), states)
    assert np.diag(sigma_z)[np.argsort(np.diag(H))][:8] == pytest.approx(expected[:8], abs=1e-7)


def test_driven_matrix_and_values_of_symbols() -> None:
    H, V = sp.diag(hbar * W, 0), hbar * g * sp.cos(w * t) * sp.Matrix([[0, 1], [1, 0]])
    frame = EffectiveFrame(H, V, symbol_values={W: 1.3}, verbose=False).solve(2, "FD")
    expected: Any = sp.Matrix(frame.get_H("matrix")).subs({w: 0.7, g: 0.05, t: 0.4})
    for args, value in (([w, g, t], 1), ([w, g, t, hbar], 2)):  # hbar is 1 if it isn't an argument
        result = frame.lambdify(args)(0.7, 0.05, 0.4, *[value] * (len(args) - 3))
        assert np.allclose(result, np.array(expected.subs(hbar, value).evalf(), dtype=complex))


def test_states_that_do_not_exist() -> None:
    # see test_number_form: the states 1 and -1 have the same energy
    frame = EffectiveFrame(w * (Dagger(a) * a) ** 2, g * (a**2 + Dagger(a) ** 2), verbose=False).solve(4, "FD")
    H, n = frame.lambdify([w, g], 5)(1, 0.004), frame.lambdify([w, g], 5, Dagger(a) * a)(1, 0.004)
    energies, states = np.linalg.eigh(number @ number + 0.004 * (lower @ lower + lower.T @ lower.T))
    assert np.diag(H) == pytest.approx(energies[:5], abs=1e-12)
    assert np.diag(n) == pytest.approx(np.diag(states.T @ number @ states)[:5], abs=1e-12)


def test_gaps_to_states_that_do_not_exist_may_vanish() -> None:
    # for w = W - 2 u, the state (0, 1) has the energy of (-1, 2); (1, 2) and (0, 3) are really degenerate
    u = RDSymbol("u", order=0, positive=True)
    H = w * Dagger(a) * a + W * Dagger(b) * b - u / 2 * (Dagger(a) ** 2 * a**2 + Dagger(b) ** 2 * b**2)
    frame = EffectiveFrame(H, g * (Dagger(a) * b + Dagger(b) * a), verbose=False).solve(4, "FD")
    function = frame.lambdify([w, W, u, g], bosons=3)
    at, near = (np.diag(function(value, 5, 0.25, 0.01)) for value in (4.5, 4.5 + 1e-9))
    assert at[:5] == pytest.approx(near[:5], abs=1e-7) and not np.isfinite(at[5])
    assert np.allclose(np.diag(function(np.array([[4.4, 4.5]]), 5, 0.25, 0.01)[0, 1]), at, equal_nan=True)


def test_errors(rabi: EffectiveFrame) -> None:
    with pytest.raises(ValueError, match="need a value: W, g"):
        rabi.lambdify([w])
    with pytest.raises(ValueError, match="for each mode"):
        rabi.lambdify([W, w, g], {b: 3})
    with pytest.raises(AttributeError, match="solve"):
        EffectiveFrame(W * sz, g * sx, spin, verbose=False).lambdify([W, g])


def test_jax(rabi: EffectiveFrame) -> None:
    jax = pytest.importorskip("jax")
    H, H_numpy = rabi.lambdify([W, w, g], 3, modules="jax"), rabi.lambdify([W, w, g], 3)
    slope = jax.grad(lambda x: H(x, 1.0, 0.05)[1, 1])(1.3)
    assert slope == pytest.approx((H_numpy(1.31, 1, 0.05) - H_numpy(1.29, 1, 0.05))[1, 1] / 0.02, rel=1e-2)
