"""`explain` lists the virtual transitions behind an energy. Their sum doesn't use the solver, so it also checks that."""

from functools import cache
from typing import Any

import pytest
import sympy as sp

from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, hbar, t

w1, w2, wc, alpha, W = (RDSymbol(name, order=0, positive=True) for name in ("w1", "w2", "wc", "alpha", "W"))
g, h = RDSymbol("g", order=1, real=True), RDSymbol("h", order=2, real=True)
a, b, c = BosonOp("a"), BosonOp("b"), BosonOp("c")
spin = RDBasis("sigma", 2)
_, sx, sy, sz = spin.basis
VALUES = {w1: 5, w2: 5.3, wc: 7, alpha: 0.25, W: 1.7, g: 0.02, h: 0.003}


def exchange(x: BosonOp, y: BosonOp) -> sp.Expr:
    return Dagger(x) * y + Dagger(y) * x


def transmon(frequency: sp.Expr, mode: BosonOp) -> sp.Expr:
    return frequency * Dagger(mode) * mode - alpha / 2 * Dagger(mode) ** 2 * mode**2


transmons = transmon(w1, a) + transmon(w2, b)
quadrature = a + Dagger(a)
SYSTEMS = {
    "transmons": (transmons, g * exchange(a, b), None, 4),
    "coupler": (transmons + wc * Dagger(c) * c, g * (exchange(a, c) + exchange(b, c)) + h * exchange(a, b), None, 4),
    # with terms that keep the state, and a coupling that is imaginary
    "rabi": (w1 * Dagger(a) * a + W / 2 * sz, (g * sx + h * sz) * quadrature + g * sz + h * sy, spin, 4),
    "matrix": (sp.diag(0, W, 3 * W), g * sp.ones(3) + h * sp.diag(1, 2, 3), None, 5),
}


@cache
def solved(name: str) -> EffectiveFrame:
    H, V, subspaces, order = SYSTEMS[name]
    return EffectiveFrame(H, V, subspaces, verbose=False).solve(order, "FD")


@pytest.mark.parametrize(
    ("name", "state"),
    [("transmons", {a: 1, b: 1}), ("coupler", {a: 1, b: 1}), ("rabi", {a: 1, spin: 1}), ("rabi", {}), ("matrix", 1)],
)
def test_the_sum_is_the_energy(name: str, state: Any) -> None:
    frame = solved(name)
    for k in range(SYSTEMS[name][-1] + 1):
        total, energy = frame.explain(state, values=VALUES, order=k).total, frame.energy(state, k)
        assert float(total) == pytest.approx(float(energy.subs({hbar: 1, **VALUES})), rel=1e-9, abs=1e-16)


@pytest.fixture(scope="module")
def frame() -> EffectiveFrame:
    return EffectiveFrame(transmons, g * exchange(a, b), verbose=False).solve(2, "FD")


def test_zz_of_two_transmons(frame: EffectiveFrame) -> None:
    formulas = frame.explain(a, b)
    paths = {part.name: part.value for part in formulas.contributions}
    # the paths of one transmon that don't depend on the other one are left out
    assert formulas.cancelled == 2 and set(paths) == {"|11⟩ → |02⟩ → |11⟩", "|11⟩ → |20⟩ → |11⟩"}
    assert sp.simplify(paths["|11⟩ → |02⟩ → |11⟩"] - 2 * g**2 / (alpha + w1 - w2)) == 0
    assert sp.simplify(formulas.total - frame.interaction(a, b)) == 0

    numbers = frame.explain(a, b, {**VALUES, g: 0.005})
    assert [part.name for part in numbers.contributions] == ["|11⟩ → |02⟩ → |11⟩", "|11⟩ → |20⟩ → |11⟩"]
    assert repr(numbers) == (
        "The states are |a b⟩. 2 paths cancel each other and are left out.\n"
        "Order  Path                Contribution  Mixing\n"
        "2      |11⟩ → |02⟩ → |11⟩  −0.001        ⚠ 0.14\n"
        "2      |11⟩ → |20⟩ → |11⟩  +9.09e−05     0.013\n"
        "       Sum                 −0.000909091"
    )
    html = numbers._repr_html_()
    assert "⚠ 0.14" in html and "<b>−0.000909091</b>" in html and "<math" in formulas._repr_html_()


def test_resonance(frame: EffectiveFrame) -> None:
    text = repr(frame.explain(a, b, {**VALUES, w1: 5.05}))
    assert "resonance     ⚠ inf" in text and text.endswith("resonance")


def test_anharmonicity(frame: EffectiveFrame) -> None:
    explanation = frame.explain(a, a)
    assert explanation.contributions[0].name == "without couplings" and explanation.contributions[0].value == -alpha
    assert sp.simplify(explanation.total - frame.interaction(a, a)) == 0


def test_many_paths_are_shortened() -> None:
    explanation = solved("coupler").explain({a: 2, b: 2, c: 2}, values=VALUES)
    more = len(explanation.contributions) - 20
    assert more > 0 and f"{more} more" in repr(explanation) and f"{more} more" in explanation._repr_html_()


def test_errors(frame: EffectiveFrame) -> None:
    with pytest.raises(ValueError, match="up to order 2, not for order 3"):
        frame.explain(a, b, order=3)
    kept = EffectiveFrame(w1 * Dagger(a) * a + W / 2 * sz, g * sx * quadrature, spin, verbose=False).solve(2)
    with pytest.raises(ValueError, match="couples this state to others"):
        kept.explain({a: 1})
    with pytest.raises(ValueError, match="needs two modes"):
        frame.explain(a)
    driven = EffectiveFrame(hbar * W * sz, hbar * g * sp.cos(w1 * t) * sx, spin, verbose=False).solve(2)
    with pytest.raises(ValueError, match="driven"):
        driven.explain({spin: 1})
