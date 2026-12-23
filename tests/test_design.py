"""`design` finds the parameters for a wanted effective Hamiltonian. The results are checked with exact numerics."""

from functools import cache
from typing import Any

import numpy as np
import pytest
import sympy as sp

from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, hbar, t

w1, w2, wc, alpha, W = (RDSymbol(name, order=0, positive=True) for name in ("w1", "w2", "wc", "alpha", "W"))
g, J = RDSymbol("g", order=1, positive=True), RDSymbol("J", order=2, positive=True)
a, b, c = BosonOp("a"), BosonOp("b"), BosonOp("c")
spin = RDBasis("sigma", 2)
_, sx, _, sz = spin.basis


def exchange(x: BosonOp, y: BosonOp) -> sp.Expr:
    return Dagger(x) * y + Dagger(y) * x


def transmon(frequency: sp.Expr, mode: BosonOp) -> sp.Expr:
    return frequency * Dagger(mode) * mode - alpha / 2 * Dagger(mode) ** 2 * mode**2


@cache
def coupler() -> tuple[EffectiveFrame, sp.Expr]:
    H = transmon(w1, a) + transmon(w2, b) + wc * Dagger(c) * c
    V = g * (exchange(a, c) + exchange(b, c)) + J * exchange(a, b)
    frame = EffectiveFrame(H, V, verbose=False).solve(4, "FD")
    return frame, frame.interaction(a, b)


def exact_zz(values: Any) -> float:
    lower, one = np.diag(np.sqrt(np.arange(1.0, 5)), 1), np.eye(5)
    A, B, C = (np.kron(np.kron(x, y), z) for x, y, z in ((lower, one, one), (one, lower, one), (one, one, lower)))
    H = values[w1] * A.T @ A + values[w2] * B.T @ B + values[wc] * C.T @ C
    H -= values[alpha] / 2 * (A.T @ A.T @ A @ A + B.T @ B.T @ B @ B)
    V = values[g] * (A.T @ C + B.T @ C) + values[J] * A.T @ B
    energies, states = np.linalg.eigh(H + V + V.T)
    E = {(i, j): energies[np.argmax(abs(states[25 * i + 5 * j]))] for i in (0, 1) for j in (0, 1)}
    return E[1, 1] - E[1, 0] - E[0, 1] + E[0, 0]


FIXED = {w1: 5, w2: 5.1, alpha: 0.25, g: 0.1, J: 0.007}


def test_a_coupler_without_zz() -> None:
    frame, zz = coupler()
    design = frame.design({zz: 0}, {wc: (5.5, 8)}, FIXED)
    assert len(design) == 2 and sorted(s.values[wc] for s in design) == pytest.approx([6.177, 6.470], abs=1e-3)
    for solution in design:
        # 1e-6 is 1 kHz; without the direct coupling, it would be more than 100 kHz
        assert abs(exact_zz(solution.values)) < 1e-6 < 1e-4 < abs(exact_zz({**solution.values, J: 0}))
        assert solution.error < 1e-5
        for symbol, change in solution.sensitivity[0].items():
            larger = zz.subs({**solution.values, symbol: 1.0001 * solution.values[symbol]})
            assert 100 * larger == pytest.approx(change, abs=1e-7)
    assert design[0].spread < design[1].spread
    text = repr(design)
    assert text.startswith("2 solutions.\nwc") and "0 ± 8.7e-06, mostly wc" in text
    assert "8.7e-06" in design._repr_html_() and "Targets" in design._repr_html_()


def test_several_parameters() -> None:
    frame, zz = coupler()
    fixed = {symbol: value for symbol, value in FIXED.items() if symbol is not g}
    # a line of solutions: some points of it, away from each other
    line = frame.design({zz: 0}, {wc: (5.5, 8), g: (0.05, 0.15)}, fixed)
    assert len(line) == 6 and all(abs(exact_zz(solution.values)) < 2e-6 for solution in line)
    # two targets: also flat. The only solution is close to the qubits, where the formula isn't valid
    both = frame.design({zz: 0, zz.diff(wc): 0}, {"wc": (5.5, 8), "g": (0.05, 0.15)}, fixed)
    assert len(both) == 0 and both.left_out == 1
    assert repr(both) == "No solution, and 1 left out because of a resonance nearby." and both._repr_html_()


def test_two_targets_of_a_spin_and_a_mode() -> None:
    frame = EffectiveFrame(w1 * Dagger(a) * a + W / 2 * sz, g * sx * (a + Dagger(a)), spin, verbose=False).solve(
        2, "FD"
    )
    targets = {frame.interaction(a, spin): -0.002, frame.energy({spin: 0}) - frame.energy({spin: 1}): 6.0}
    (solution,) = frame.design(targets, {W: (5.2, 8), g: (0.001, 0.1)}, {w1: 5})
    values = [float(target.subs(solution.values)) for target in targets]
    assert values == pytest.approx([-0.002, 6.0]) and len(solution.spread) == 2
    assert "Target 1, if all are 1 % off" in repr(frame.design(targets, {W: (5.2, 8), g: (0.001, 0.1)}, {w1: 5}))


def test_errors_and_no_solution() -> None:
    frame, zz = coupler()
    assert repr(frame.design({zz: 0}, {wc: (7.5, 8)}, FIXED)) == "No solution."
    with pytest.raises(ValueError, match="need a value or a range: J, w1"):
        frame.design({zz: 0}, {wc: (5.5, 8)}, {w2: 5, alpha: 0.25, g: 0.1})
    with pytest.raises(ValueError, match="without operators"):
        frame.design({zz * Dagger(a) * a: 0}, {wc: (5.5, 8)}, FIXED)
    driven = EffectiveFrame(hbar * W * sz, hbar * g * sp.cos(w1 * t) * sx, spin, verbose=False).solve(2)
    with pytest.raises(ValueError, match="driven"):
        driven.design({W: 1}, {W: (0, 2)})
