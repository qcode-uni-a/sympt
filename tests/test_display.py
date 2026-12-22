"""What notebooks show for a frame and a basis."""

import re
import time
from html.parser import HTMLParser
from typing import Any

import pytest
import sympy as sp

from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, display_dict, hbar, t
from sympt.display import Term, math

W, w, u = (RDSymbol(name, order=0, positive=True) for name in ("Omega", "omega", "alpha"))
g = RDSymbol("g", order=1, real=True)
a, b = BosonOp("a"), BosonOp("b")
spin, orbital = RDBasis("sigma", 2), RDBasis("tau", 3)
_, sx, sy, sz = spin.basis
rabi = w * Dagger(a) * a + W / 2 * sz, g * sx * (a + Dagger(a))


class Checker(HTMLParser):
    """Collects the text, and checks that every tag is closed."""

    def __init__(self) -> None:
        super().__init__()
        self.open: list[str] = []
        self.text = ""

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        self.open.append(tag)

    def handle_endtag(self, tag: str) -> None:
        assert self.open.pop() == tag

    def handle_data(self, data: str) -> None:
        self.text += data


def text_of(html: str) -> str:
    checker = Checker()
    checker.feed(html.split("</style>")[-1])
    assert not checker.open
    return checker.text.replace("\u2062", "")  # the invisible multiplication sign


def test_a_solved_frame_shows_the_formula_and_its_terms() -> None:
    frame = EffectiveFrame(*rabi, spin, verbose=False).solve(2)
    html = frame._repr_html_()
    text = text_of(html)
    for part in ("solved with SW to order 2", "1 mode, 1 finite subspace", "6 terms", "Order 0Order 2", "Eliminated"):
        assert part in text
    for description in ("energy of a, depending on σ", "removes two from a, depending on σ", "constant"):
        assert description in text
    # the plain version, for where the style is removed, is the result in LaTeX
    plain = re.search(r'<div class="sympt-plain">(.*?)</div>', html)
    assert plain and r"H_\mathrm{eff} = " in plain[1] and r"\Omega - \omega" in plain[1]
    # showing a frame doesn't change it
    assert not hasattr(frame, "H") and frame.subspaces == [spin]


def test_a_long_formula_is_folded() -> None:
    mode = BosonOp("a_t")
    H = w * Dagger(mode) * mode - u / 2 * Dagger(mode) ** 2 * mode**2 + W / 2 * sz
    html = EffectiveFrame(H, g * sx * (mode + Dagger(mode)), spin, verbose=False).solve(2)._repr_html_()
    assert '<details><summary class="soft">Whole formula' in html and "Nat = " in text_of(html)
    html = EffectiveFrame(*rabi, spin, verbose=False).solve(2)._repr_html_()
    assert '<details open><summary class="soft">Whole formula' in html
    assert '<details open><summary class="soft">Term by term' in html


def test_before_it_is_solved() -> None:
    text = text_of(EffectiveFrame(*rabi, spin, verbose=False)._repr_html_())
    assert "not solved yet" in text and "Effective Hamiltonian" not in text


def test_matrices_and_subspaces() -> None:
    frame = EffectiveFrame(sp.diag(0, W), g * sp.Matrix([[0, 1], [1, 0]]), verbose=False).solve(2, "FD")
    assert "1 → 0" in text_of(frame._repr_html_()) and frame.subspaces is None
    large = EffectiveFrame(W * sp.diag(*range(12)), g * (sp.ones(12) - sp.eye(12)), verbose=False).solve(1, "FD")
    text = text_of(large._repr_html_())
    assert "12 × 12 matrix" in text and "and 54 more" in text
    both = EffectiveFrame(W / 2 * sz + w * orbital.basis[7], g * sx * orbital.basis[1], [spin, orbital], verbose=False)
    text = text_of(both.solve(2)._repr_html_())
    assert "interaction of σ and τ" in text and "11 → 00" in text


def test_numbers_and_drives_are_readable() -> None:
    V = hbar * g * sp.cos(w * t) * sx
    text = text_of(EffectiveFrame(hbar * W / 2 * sz, V, spin, verbose=False).solve(2)._repr_html_())
    assert "cos" in text and "ℏ" in text and "hbar" not in text.split("$$")[-1]
    values = {W: 1.001, w: 1.0, g: 0.05}
    with pytest.warns(UserWarning, match="Perturbation theory may fail"):
        frame = EffectiveFrame(*rabi, spin, symbol_values=values, verbose=False).solve(2)
    assert "⚠" in text_of(frame._repr_html_())


def test_what_would_take_too_long_is_left_out() -> None:
    H = w * Dagger(a) * a + W * Dagger(b) * b - u / 2 * (Dagger(a) ** 2 * a**2 + Dagger(b) ** 2 * b**2)
    frame = EffectiveFrame(H, g * (Dagger(a) * b + Dagger(b) * a), verbose=False).solve(4, "FD")
    start = time.perf_counter()
    text = text_of(frame._repr_html_())
    assert time.perf_counter() - start < 5  # it would be minutes
    assert "Too long to show here: order 4" in text and "Order 2" in text and " + …" in text and "Na = a†a" in text


@pytest.mark.parametrize(
    ("finite", "bosonic", "is_diagonal", "description"),
    [
        (1, 1, True, "constant"),
        (sz, 1, True, "energy of σ"),
        (sx, 1, False, "changes σ"),
        (1, Dagger(a) ** 2 * a**2, True, "anharmonicity of a"),
        (1, Dagger(a) * a * Dagger(b) * b, True, "interaction of a and b"),
        (1, Dagger(a) * b, True, "moves one from b to a"),
        (sx, Dagger(a), False, "adds one to a, changes σ"),
        (1, Dagger(a) ** 2 * b, True, "adds two to a and removes one from b"),
        (1, Dagger(a) ** 2 * a, True, "adds one to a, depending on the number in a"),
    ],
)
def test_descriptions(finite: Any, bosonic: Any, is_diagonal: bool, description: str) -> None:
    term = Term(sp.sympify(finite), sp.sympify(bosonic), is_diagonal)
    assert text_of(term.description()) == description


def test_basis() -> None:
    assert text_of(spin._repr_html_()).startswith("RDBasis('sigma', dim=2)RDBasis σ · 2 states")
    assert "and 23 more" in text_of(RDBasis("s", 6)._repr_html_())


def test_names_in_latex() -> None:
    names = [r"\tilde{b}_{SL}", r"E_{\mathrm{ac}}", "varepsilon_0", "Omega"]
    shown = [text_of(math(RDSymbol(name, order=0))) for name in names]
    assert shown == ["b~SL", "Eac", "ε0", "Ω"]


def test_display_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[Any] = []
    monkeypatch.setattr("sympt.utils.display", lambda data, raw=False: shown.append(data))
    display_dict({1: w, sz * Dagger(a) * a: g**2 / W})
    display_dict({sp.Symbol("H_0"): w * Dagger(a) * a})
    table, names = (text_of(data["text/html"]) for data in shown)
    assert "2 termsTermWhat it doesCoefficient" in table and "energy of a, depending on σ" in table
    assert "H0 = ωa†a" in names and "What it does" not in names
    # for the terminal, and for programs that only show LaTeX
    assert shown[1]["text/plain"] == "H_0 : omega*Dagger(a)*a" and shown[1]["text/latex"].startswith("$$H_{0} : ")
