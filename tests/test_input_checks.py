"""Input that would give a wrong result is refused, or gives a warning; other input doesn't."""

import warnings
from typing import Any

import pytest
import sympy as sp
from sympy.physics.quantum import Dagger, Operator
from sympy.physics.quantum.fermion import FermionOp
from sympy.physics.quantum.pauli import SigmaX, SigmaZ

from sympt import Block, BosonOp, EffectiveFrame, RDBasis, RDSymbol, hbar, t
from sympt.input_checks import SAMPLES, Sample, difference_of, refuse_unknown_operators, shortened, size_of

W, w = RDSymbol("W", order=0, positive=True), RDSymbol("w", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)
c = RDSymbol("c", order=1)  # complex, as far as sympy knows
a, b = BosonOp("a"), BosonOp("b")
spin = RDBasis("sigma", 2)
_, sx, sy, sz = spin.basis
undefined: Any = sp.Function("f")(sp.Symbol("x", real=True))  # ty: ignore[not-callable]
lower, upper = (sx - sp.I * sy) / 2, (sx + sp.I * sy) / 2


def messages(H: Any, V: Any, max_order: int = 2, **options: Any) -> list[str]:
    """Solves a problem and returns its warnings, which have to point at this file."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        EffectiveFrame(H, V, verbose=False, **options).solve(max_order, "FD")
    assert all(warning.filename == __file__ for warning in caught)
    return [str(warning.message) for warning in caught]


# ---- Operators -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("H", "V", "message"),
    [
        (w * Dagger(FermionOp("f")) * FermionOp("f"), None, "FermionOp"),
        (w * Dagger(a) * a, g * (a + Dagger(a)) * SigmaX(), "SigmaX.*RDBasis"),
        (W * SigmaZ(), g * SigmaX(), "SigmaZ"),
        (w * Dagger(a) * a, g * Operator("X"), "Operator"),
        (w * Dagger(a) * a, g * sp.Symbol("X", commutative=False), "X"),
        (sp.diag(w * Dagger(FermionOp("f")) * FermionOp("f"), W), None, "FermionOp"),
    ],
)
def test_unknown_operators_are_refused(H: Any, V: Any, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EffectiveFrame(H, V, verbose=False)


def test_rotate_refuses_unknown_operators() -> None:
    frame = EffectiveFrame(W * sz, g * sx, subspaces=spin, verbose=False).solve(1)
    with pytest.raises(ValueError, match="FermionOp"):
        frame.rotate(FermionOp("f"))


def test_known_operators_are_accepted() -> None:
    for expr in (1, 2.5, w, a * sx + Dagger(a), sp.Matrix([[a, 0], [0, w]])):
        refuse_unknown_operators(expr)


# ---- Hermitian -------------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("H", "V", "subspaces"),
    [
        (w * Dagger(a) * a + W * sz, g * a * sx, spin),
        (w * Dagger(a) * a + W * sz, g * (a * upper - Dagger(a) * lower), spin),
        (w * Dagger(a) * a, c * a, None),
        (W * sz, sp.I * g * sx, spin),
        (sp.diag(0, W), sp.Matrix([[0, g], [2 * g, 0]]), None),
        (sp.diag(0, W), sp.Matrix([[0, c], [2 * c, 0]]), None),
        (hbar * W * sz, g * sp.exp(sp.I * w * t) * sx, spin),
        (sp.I * W * sz, g * sx, spin),
    ],
    ids=str,
)
def test_not_hermitian(H: Any, V: Any, subspaces: Any) -> None:
    with pytest.raises(ValueError, match="not Hermitian"):
        EffectiveFrame(H, V, subspaces=subspaces, verbose=False).solve(2, "FD")


def test_the_error_names_the_terms_and_the_perturbation() -> None:
    with pytest.raises(ValueError, match=r"perturbation V is not Hermitian.*g\*sigma_1\*a"):
        EffectiveFrame(w * Dagger(a) * a + W * sz, g * a * sx, subspaces=spin, verbose=False).solve(2, "SW")


@pytest.mark.parametrize(
    ("H", "V", "names"),
    [
        (W * sz, c * sx, ["c"]),
        (RDSymbol("E", order=0) * sz, c * sx, ["E", "c"]),
        (W * sz, g * sp.sqrt(RDSymbol("x", order=0, real=True)) * sx, ["sqrt(x)"]),
    ],
    ids=str,
)
def test_symbols_not_declared_as_real_give_a_warning(H: Any, V: Any, names: list[str]) -> None:
    (message,) = messages(H, V, subspaces=spin)
    assert f"only if {', '.join(names)} {'is' if len(names) == 1 else 'are'} real" in message


@pytest.mark.parametrize(
    ("H", "V", "options"),
    [
        (w * Dagger(a) * a + W * sz, c * a * upper + sp.conjugate(c) * Dagger(a) * lower, {"subspaces": spin}),
        (hbar * W * sz, hbar * g * sp.cos(w * t) * sx, {"subspaces": spin}),
        (w * Dagger(a) * a, g * (Dagger(a) * a**2 + Dagger(a) ** 2 * a), {}),
        # rounding errors, as in a matrix calculated with numpy
        (sp.diag(0, W), g * sp.Matrix([[0, 0.1 + 0.2], [0.3, 0]]), {}),
        # a real value for a symbol that isn't declared as real
        (W * sz, c * sx, {"subspaces": spin, "symbol_values": {c: 0.01}}),
        # different, but equal: sympy doesn't simplify it
        (sp.diag(0, W), g * sp.Matrix([[0, sp.sin(w) ** 2 + sp.cos(w) ** 2], [1, 0]]), {}),
    ],
    ids=str,
)
def test_hermitian_input_gives_no_warning(H: Any, V: Any, options: dict[str, Any]) -> None:
    assert messages(H, V, **options) == []


def test_a_complex_value_is_noticed() -> None:
    with pytest.raises(ValueError, match="not Hermitian"):
        EffectiveFrame(W * sz, c * sx, subspaces=spin, symbol_values={c: 0.1j}, verbose=False).solve(2, "FD")


def test_difference_of() -> None:
    x, z = sp.Symbol("x", real=True), sp.Symbol("z")
    difference, conditions = difference_of(sp.Matrix([[x, z]]), sp.Matrix([[x + 1, sp.conjugate(z)]]))
    assert difference == sp.Matrix([[-1, 0]]) and conditions == {z}
    # nothing is claimed about what has no value
    assert Sample(0).value(sp.oo) is None and Sample(0).value(undefined) is not None
    assert difference_of(sp.Matrix([[sp.oo]]), sp.Matrix([[0]])) == (sp.zeros(1), set())


def test_samples_are_the_same_every_time_and_fit_the_assumptions() -> None:
    n, negative, i = sp.Symbol("n", integer=True), sp.Symbol("m", negative=True), sp.Symbol("i", imaginary=True)
    for seed in range(SAMPLES):
        sample = Sample(seed)
        values = [sample.value(symbol) for symbol in (n, negative, i, w)]
        assert values == [Sample(seed).value(n), *values[1:]]
        value_n, value_m, value_i, value_w = values
        assert value_n is not None and value_n.real.is_integer() and value_m is not None and value_m.real < 0
        assert value_i is not None and value_i.real == 0 and value_w is not None and value_w.real > 0


def test_shortened() -> None:
    assert shortened("abc") == "abc" and shortened("abcdef", 3) == "abc ..."


# ---- Resonances ------------------------------------------------------------------------------------------------------


def test_close_to_a_resonance() -> None:
    H, V = w * Dagger(a) * a + W * sz / 2, g * (a * upper + Dagger(a) * lower)
    values = {w: 1.0, W: 1.001, g: 0.05}
    (message,) = messages(H, V, subspaces=spin, symbol_values=values)
    # sqrt(2) g / 0.001, with two bosons in the higher state
    assert "order 1" in message and "71 times their energy gap" in message and "mask" in message
    assert messages(H, V, subspaces=spin, symbol_values={**values, W: 2}) == []


def test_two_transmons_close_to_the_state_with_two_excitations() -> None:
    w1, w2, alpha = (RDSymbol(name, order=0, positive=True) for name in ("w1", "w2", "alpha"))
    H = w1 * Dagger(a) * a + w2 * Dagger(b) * b - alpha / 2 * (Dagger(a) ** 2 * a**2 + Dagger(b) ** 2 * b**2)
    V = g * (Dagger(a) * b + Dagger(b) * a)
    (message,) = messages(H, V, symbol_values={w1: 5, w2: 5.3, alpha: 0.25, g: 0.005})
    assert "(a: 0, b: 2)" in message and "(a: 1, b: 1)" in message and "0.14 times" in message


def test_a_resonance_of_a_higher_order() -> None:
    # three photons of the mode have nearly the energy of the spin
    H, V = w * Dagger(a) * a + W * sz / 2, g * (a + Dagger(a)) * sx
    values = {w: 1, W: 3.0001, g: 0.05}
    assert messages(H, V, 2, subspaces=spin, symbol_values=values) == []
    (message,) = messages(H, V, 3, subspaces=spin, symbol_values=values)
    assert "order 3" in message


def test_a_drive_close_to_resonance() -> None:
    H, V = hbar * W * sz / 2, hbar * g * sp.cos(w * t) * sx
    (message,) = messages(H, V, subspaces=spin, symbol_values={W: 1, w: 0.99, g: 0.01})
    # half of g cos(w t) is close to resonance
    assert "0.5 times" in message and "rotating frame" in message
    assert messages(H, V, subspaces=spin, symbol_values={W: 1, w: 0.5, g: 0.01}) == []


def test_the_limit_itself_gives_no_warning() -> None:
    H, V = sp.diag(0, W), sp.Matrix([[0, g], [g, 0]])
    assert messages(H, V, symbol_values={W: 0.3, g: 0.03}) == []
    assert len(messages(H, V, symbol_values={W: 0.3, g: 0.031})) == 1


def test_only_with_values_for_all_symbols() -> None:
    H, V = sp.diag(0, W), sp.Matrix([[0, g], [g, 0]])
    assert messages(H, V, symbol_values={W: 0.001}) == []
    assert messages(H, V) == []


def test_only_eliminated_couplings_count() -> None:
    H = sp.diag(0, w, W) + g * sp.Matrix([[0, 1, 1], [1, 0, 1], [1, 1, 0]])
    keep_the_first_two = Block(fin=sp.Matrix([[0, 0, 1], [0, 0, 1], [0, 0, 0]]))
    frame = EffectiveFrame(H, symbol_values={w: 0.001, W: 5, g: 0.05}, verbose=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        frame.solve(2, "ACE", mask=keep_the_first_two)
    with pytest.warns(UserWarning, match=r"states \(1\) and \(0\)"):
        frame.solve(2, "FD")


def test_size_of() -> None:
    assert size_of(sp.Integer(-3)) == 3
    assert size_of(3 * sp.exp(2 * sp.I * t) - 4 * sp.exp(-2 * sp.I * t)) == pytest.approx(7)
    assert size_of(undefined) == 0
