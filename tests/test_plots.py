"""Plots of a frame."""

import sys
from typing import Any

import numpy as np
import pytest
import sympy as sp

from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, hbar, t

plt = pytest.importorskip("matplotlib.pyplot")
plt.switch_backend("Agg")

W, w = RDSymbol("W", order=0, positive=True), RDSymbol("w", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)
a = BosonOp("a")
spin = RDBasis("sigma", 2)
_, sx, _, sz = spin.basis
VALUES = {w: 1, W: 1.6, g: 0.05}


@pytest.fixture
def rabi() -> Any:
    yield EffectiveFrame(w * Dagger(a) * a + W / 2 * sz, g * sx * (a + Dagger(a)), spin, verbose=False).solve(2, "FD")
    plt.close("all")


def names(axis: Any) -> list[str]:
    return [label.get_text() for label in axis.get_ticklabels()]


def test_matrix(rabi: EffectiveFrame) -> None:
    before, after = rabi.plot.matrix(VALUES, bosons=3)
    assert before.get_title(loc="left") == "Hamiltonian" and names(before.yaxis) == ["00", "01", "02", "10", "11", "12"]
    sizes = [np.ma.filled(ax.images[0].get_array(), np.nan) for ax in (before, after)]
    # g between (0, 0) and (1, 1), sqrt(2) g between (0, 1) and (1, 2); nothing after the diagonalization
    assert sizes[0][0, 4] == pytest.approx(0.05) and sizes[0][1, 5] == pytest.approx(0.05 * 2**0.5)
    assert np.isnan(sizes[1][~np.eye(6, dtype=bool)]).all() and np.isfinite(np.diag(sizes[1])).all()
    # the same colors in both
    assert before.images[0].get_clim() == after.images[0].get_clim()


def test_names_of_symbols(rabi: EffectiveFrame) -> None:
    values = {"w": 1, "g": 0.05}
    lines = [
        plot.lines[0].get_ydata()
        for plot in (rabi.plot.energies("W", [1.5, 1.6], values), rabi.plot.energies(W, [1.5, 1.6], {w: 1, g: 0.05}))
    ]
    assert np.array_equal(*lines)
    assert len(rabi.plot.levels({**values, "W": 1.6})) == 2 and len(rabi.plot.matrix({**values, "W": 1.6})) == 2


def test_matrix_at_a_resonance(rabi: EffectiveFrame) -> None:
    before, after = rabi.plot.matrix({**VALUES, W: 1}, bosons=3)
    before.figure.canvas.draw()
    infinite = np.ma.filled(after.images[0].get_array(), 0) > after.images[0].get_clim()[1]
    # (0, 0) and (1, 1) have the same energy, but not the lowest state (1, 0)
    assert infinite[0, 0] and infinite[4, 4] and not infinite[3, 3]


def test_own_axes_large_matrices_and_values_of_symbols(rabi: EffectiveFrame) -> None:
    _, axes = plt.subplots(1, 2)
    assert rabi.plot.matrix(VALUES, bosons=20, axes=axes) is axes
    assert len(names(axes[0].xaxis)) < 20  # too many states for a name each
    H, V = W * sp.diag(0, 1, 5), g * (sp.ones(3) - sp.eye(3))
    frame = EffectiveFrame(H, V, symbol_values={W: 1, g: 0.1}, verbose=False).solve(2, "FD")
    assert names(frame.plot.matrix()[0].xaxis) == ["0", "1", "2"]


def test_energies(rabi: EffectiveFrame) -> None:
    grid = np.linspace(0, 0.1, 80)
    ax = rabi.plot.energies(g, grid, {w: 1, W: 1.6}, [{spin: 1}, {a: 1, spin: 1}], shifts=True)
    lines = {line.get_label(): line.get_xydata() for line in ax.lines}
    assert list(lines)[0] == r"$|10\rangle$" and "exact" in lines and ax.get_xlabel() == "$g$"
    # the Bloch-Siegert and Lamb shift of the lowest state, -g**2 / (W + w), and its exact energy
    assert lines[r"$|10\rangle$"][:, 1] == pytest.approx(-(grid**2) / 2.6)
    lower = np.diag(np.sqrt(np.arange(1.0, 20)), 1)
    full = np.kron(np.eye(2), lower.T @ lower) + np.kron(np.diag([0.8, -0.8]), np.eye(20))
    x, y = ax.lines[1].get_xydata()[20]
    full += x * np.kron([[0, 1], [1, 0]], lower + lower.T)
    assert y == pytest.approx(np.linalg.eigvalsh(full)[0] + 0.8, abs=1e-9)


def test_energies_close_to_a_resonance_and_with_other_methods(rabi: EffectiveFrame) -> None:
    _, own = plt.subplots()
    assert rabi.plot.energies(W, np.linspace(0.8, 1.2, 41), {w: 1, g: 0.05}, ax=own) is own
    assert len(own.lines) == 8  # a line and dots for the four states with up to one boson
    assert any(np.isnan(line.get_ydata()).any() for line in own.lines)  # not drawn where it goes to infinity
    H, V = W * sp.diag(0, 1, 5), g * (sp.ones(3) - sp.eye(3))
    frame = EffectiveFrame(H, V, verbose=False).solve(2, "FD")
    ax = frame.plot.energies(g, [0, 0.1, 0.2], {W: 1}, [2])
    assert ax.lines[0].get_ydata() == pytest.approx([5, 5 + 0.01 * (1 / 5 + 1 / 4), 5 + 0.04 * (1 / 5 + 1 / 4)])


def test_levels(rabi: EffectiveFrame) -> None:
    axes = rabi.plot.levels({w: 1, W: 1.6, g: 0.05})
    texts = [[text.get_text() for text in ax.texts] for ax in axes]
    # up to two bosons, in two groups: the coupling changes the spin and the number of bosons together
    assert len(axes) == 2 and sum("rangle" in text for text in texts[0] + texts[1]) == 6
    # from (1; 1) to (0; 0): the coupling divided by the gap, and the shift of (1; 0), the lowest state
    assert "0.083" in texts[0] and "\N{MINUS SIGN}0.00096" in texts[1]
    colors = [line.get_color() for ax in axes for line in ax.lines if line.get_linestyle() == "-"]
    assert colors.count("#d9482b") == 1  # sqrt(2) g / 0.6 is above 0.1


def test_levels_with_couplings_that_are_kept() -> None:
    H, V = W * sp.diag(0, 0.4, 3, 9), g * sp.Matrix([[0, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
    mask = Block(fin=np.array([[0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]]))
    frame = EffectiveFrame(H, V, verbose=False).solve(2, "ACE", mask)
    (ax,) = frame.plot.levels({W: 1, g: 0.1})  # without the state that isn't coupled
    kept = [line for line in ax.lines if line.get_linestyle() == "-" and line.get_color() == "0.7"]
    assert len(ax.lines) == 6 and len(kept) == 1
    # states that aren't coupled with each other are drawn together
    (ax,) = frame.plot.levels({W: 1, g: 0.1}, [2, 3])
    assert len(ax.lines) == 2


def test_errors_of_levels(rabi: EffectiveFrame) -> None:
    values = {w: 1, W: 1.6, g: 0.05}
    with pytest.raises(ValueError, match="17 levels are too many"):
        rabi.plot.levels(values, [{a: n} for n in range(17)], bosons=20)
    driven = EffectiveFrame(hbar * W * sz, hbar * g * sp.cos(w * t) * sx, spin, verbose=False).solve(2)
    with pytest.raises(ValueError, match="driven"):
        driven.plot.levels(values)


def test_errors_of_energies(rabi: EffectiveFrame) -> None:
    with pytest.raises(ValueError, match="need a value: g"):
        rabi.plot.energies(w, [1, 2], {W: 2})
    with pytest.raises(ValueError, match="At most 8 states"):
        rabi.plot.energies(g, [0, 0.1], {w: 1, W: 2}, [{a: n} for n in range(9)], bosons=10)
    driven = EffectiveFrame(hbar * W * sz, hbar * g * sp.cos(w * t) * sx, spin, verbose=False).solve(2)
    with pytest.raises(ValueError, match="driven"):
        driven.plot.energies(g, [0, 0.1], {w: 1, W: 2})


def test_errors(rabi: EffectiveFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="need a value: g"):
        rabi.plot.matrix({w: 1, W: 2})
    with pytest.raises(AttributeError, match="solve"):
        EffectiveFrame(W * sz, g * sx, spin, verbose=False).plot.matrix(VALUES)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match=r"pip install sympt\[plot\]"):
        rabi.plot.matrix(VALUES)
