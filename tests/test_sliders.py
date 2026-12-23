"""A range as a value gives a slider in a notebook."""

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from sympt import BosonOp, Dagger, EffectiveFrame, RDSymbol, solver

plt = pytest.importorskip("matplotlib.pyplot")
ipywidgets = pytest.importorskip("ipywidgets")
plt.switch_backend("Agg")

w1, w2 = RDSymbol("w1", order=0, positive=True), RDSymbol("w2", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)
a, b = BosonOp("a"), BosonOp("b")
VALUES = {w1: (4.0, 4.5), w2: 5, g: (0, 0.1)}


@pytest.fixture
def frame() -> EffectiveFrame:
    H, V = w1 * Dagger(a) * a + w2 * Dagger(b) * b, g * (Dagger(a) * b + Dagger(b) * a)
    return EffectiveFrame(H, V, verbose=False).solve(2, "FD")


@pytest.fixture
def shown(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """What the sliders show, one after the other."""
    results: list[Any] = []
    for module in ("sympt.plots", "sympt.solver"):
        monkeypatch.setattr(f"{module}.display", results.append)
    return results


def test_plots(frame: EffectiveFrame, shown: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    compiled = []
    function = solver.numerical_function
    monkeypatch.setattr(solver, "numerical_function", lambda *args: compiled.append(args) or function(*args))
    widget = frame.plot.levels(VALUES)
    first, second, _ = widget.children
    assert isinstance(widget, ipywidgets.VBox) and (first.description, second.description) == ("$w_{1}$", "$g$")
    assert (first.min, first.max, first.value) == (4.0, 4.5, 4.25)
    times = len(compiled)
    first.value, second.value = 4.5, 0.01
    assert len(shown) == 3 and len(compiled) == times  # one formula for all positions
    texts = [text.get_text() for text in shown[-1].axes[0].texts]
    assert "0.02" in texts  # g / (w2 - w1)
    assert not plt.get_fignums()

    frame.plot.matrix(VALUES, bosons=3)
    frame.plot.energies(w1, np.linspace(4, 4.5, 20), {w2: 5, g: (0, 0.1)})
    assert len(shown) == 5 and not plt.get_fignums()


def test_symbols_without_values(frame: EffectiveFrame, shown: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="These symbols need a value: g, w1, w2"):
        frame.plot.levels()  # not in a notebook
    monkeypatch.setattr("sympt.sliders.get_ipython", lambda: SimpleNamespace(kernel=None))
    first, second, third, _ = frame.plot.levels().children
    assert [slider.description for slider in (first, second, third)] == ["$w_{1}$", "$w_{2}$", "$g$"]
    assert (first.min, first.max, third.max, third.value) == (0, 2, pytest.approx(0.1), pytest.approx(0.05))
    assert abs(first.value - second.value) > 0.5  # not at the resonance

    # on the scale of the other values, whose sliders start in the middle
    first, second, _ = frame.plot.matrix({w1: (4, 6), w2: 5}, bosons=3).children
    assert first.value == 5 and second.max == pytest.approx(0.5)
    _, second, _ = frame.plot.energies(w1).children
    assert second.description == "$g$" and shown[-1].axes[0].get_xlim() == (0, 2)
    assert len(shown) == 3


def test_explain(frame: EffectiveFrame, shown: list[Any]) -> None:
    slider = frame.explain({a: 1}, values=VALUES).children[1]
    assert float(shown[0].total) == pytest.approx(4.25 - 0.05**2 / 0.75)
    slider.value = 0.1
    assert float(shown[-1].total) == pytest.approx(4.25 - 0.1**2 / 0.75)


def test_functions_are_compiled_again_after_solve(frame: EffectiveFrame) -> None:
    values = {w1: 4, w2: 5, g: 0.05}
    assert frame.check(values)[2] < frame.solve(1, "FD").check(values)[1]
    assert list(frame.check({**values, g: 0})) == [0, 1] and max(frame.check({**values, g: 0}).values()) < 1e-12


def test_without_ipywidgets(frame: EffectiveFrame, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "ipywidgets", None)
    with pytest.raises(ImportError, match=r"pip install sympt\[plot\]"):
        frame.plot.levels(VALUES)
