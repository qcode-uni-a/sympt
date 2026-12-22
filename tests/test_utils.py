"""utils.py: the order and boson count of every type of factor, and grouping by order and by operators."""

import os
import subprocess
import sys

import pytest
import sympy as sp

from sympt import BosonOp, Dagger, RDSymbol, t
from sympt.utils import (
    P,
    extract_frequencies,
    get_count_boson,
    get_order,
    group_by_operators,
    group_by_order,
    partitions,
    substituted_terms,
)

# what the fixtures of the same names return
type Symbols = tuple[RDSymbol, RDSymbol, BosonOp]
type Modes = tuple[BosonOp, sp.Expr, BosonOp, sp.Expr, sp.Symbol]


@pytest.fixture
def symbols() -> Symbols:
    x0 = RDSymbol("x0", order=0, real=True)
    g = RDSymbol("g", order=1, real=True)
    a = BosonOp("a")
    return x0, g, a


@pytest.mark.parametrize(
    "number", [2, 2.5, 1j, sp.Integer(3), sp.Float(1.5), sp.I, sp.S.One, sp.Rational(1, 3), sp.S.Half, sp.pi]
)
def test_numbers_have_order_zero(number: sp.Expr | complex) -> None:
    assert get_order(number) == (0, ("other", None))


def test_order_of_symbols_and_powers(symbols: Symbols) -> None:
    x0, g, a = symbols
    assert get_order(g)[0] == 1
    assert get_order(x0)[0] == 0
    assert get_order(g**3)[0] == 3
    assert get_order(sp.conjugate(g))[0] == 1


def test_partitions_are_each_composition_once() -> None:
    # every composition used to appear twice, once with a leading 0
    assert partitions(3) == [(3,), (1, 2), (2, 1), (1, 1, 1)]
    assert partitions(0) == [()]
    for n in range(1, 7):
        assert len(partitions(n)) == 2 ** (n - 1)
        assert sorted(partitions(n)) == sorted(P(n))


def test_functions_of_a_perturbation(symbols: Symbols) -> None:
    # sin(g) starts at g, cos(g) and exp(g) at 1
    x0, g, a = symbols
    assert get_order(sp.sin(g))[0] == 1
    assert get_order(sp.cos(g))[0] == 0
    assert get_order(sp.exp(g))[0] == 0


def test_bosons(symbols: Symbols) -> None:
    x0, g, a = symbols
    ad = Dagger(a)
    assert get_order(a)[1][0] == "infinite"
    assert get_count_boson(a) == -1
    assert get_count_boson(ad) == 1
    assert get_count_boson(ad**2) == 2
    for trivial in (2, sp.S.Half, sp.pi, x0, sp.exp(x0), sp.Symbol("x"), sp.cos(x0) * x0):
        assert get_count_boson(trivial) == 0


def test_types_without_an_order_or_boson_count(symbols: Symbols) -> None:
    # a TypeError that names the problem, not a guess
    x0, g, a = symbols
    with pytest.raises(TypeError, match="not an expression"):
        get_order(sp.Matrix([[g, 0], [0, g]]))  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="Only expressions and matrices"):
        group_by_order("g")  # ty: ignore[invalid-argument-type]
    for factor in (a * Dagger(a), a + 1, sp.exp(a), "a"):
        with pytest.raises(TypeError, match="Cannot count the bosons"):
            get_count_boson(factor)  # ty: ignore[invalid-argument-type]


def test_group_by_order_expression(symbols: Symbols) -> None:
    x0, g, a = symbols
    grouped = group_by_order(x0 + g + g**2 * x0)
    assert sorted(grouped) == [0, 1, 2]


@pytest.mark.parametrize("matrix_type", [sp.Matrix, sp.ImmutableDenseMatrix])
def test_group_by_order_matrix(symbols: Symbols, matrix_type: type[sp.Matrix] | type[sp.ImmutableDenseMatrix]) -> None:
    # an ImmutableDenseMatrix is also an Expr: it must still go to the matrix version,
    # which records each element's position as a projector
    x0, g, a = symbols
    grouped = group_by_order(matrix_type([[x0, g], [0, g**2]]))
    assert sorted(grouped) == [0, 1, 2]
    assert grouped[1][0]["other"][-1] == sp.Matrix([[0, 1], [0, 0]])


@pytest.fixture
def modes() -> Modes:
    a, b = BosonOp("a"), BosonOp("b")
    x = sp.Symbol("x", positive=True)
    return a, Dagger(a), b, Dagger(b), x


def test_group_by_operators_moves_functions_of_number_operators_left(modes: Modes) -> None:
    # issue #12: a^dagger f(N) a = f(N - 1) a^dagger a, not f(N) a^dagger a
    a, ad, b, bd, x = modes
    N = ad * a
    assert group_by_operators(ad * (N + x) ** -1 * a) == {ad * a: (N + x - 1) ** -1}
    # a f(N) = f(N + 1) a
    assert group_by_operators(a * (N + x) ** -1 * ad) == {a * ad: (N + x + 1) ** -1}
    # a a^dagger in the function is N + 1
    assert group_by_operators(ad * (a * ad + x) ** -1 * a) == {ad * a: (N + x) ** -1}


def test_group_by_operators_shifts_only_the_modes_passed(modes: Modes) -> None:
    a, ad, b, bd, x = modes
    Na, Nb = ad * a, bd * b
    grouped = group_by_operators(ad**2 * (Na + Nb + x) ** -1 * b)
    assert grouped == {ad**2 * b: (Na - 2 + Nb + x) ** -1}


def test_group_by_operators_keeps_functions_already_on_the_left(modes: Modes) -> None:
    # sympt's own results have their energy denominators on the left: unchanged
    a, ad, b, bd, x = modes
    N = ad * a
    assert group_by_operators((N + x) ** -1 * ad * a + 2 * ad * a) == {ad * a: (N + x) ** -1 + 2}


def test_group_by_operators_gives_sympy_objects(modes: Modes) -> None:
    a, ad, b, bd, x = modes
    grouped = group_by_operators(ad * a + x)
    assert grouped == {ad * a: 1, 1: x}
    assert all(isinstance(e, sp.Expr) for pair in grouped.items() for e in pair)


def test_group_by_operators_refuses_functions_of_ladder_operators(modes: Modes) -> None:
    a, ad, b, bd, x = modes
    with pytest.raises(ValueError, match="not a function of number operators"):
        group_by_operators(ad * (a + x) ** -1 * a)


def test_order_of_other_functions(symbols: Symbols) -> None:
    # log(g) has no single order: a clear error, not None (which failed later in an unrelated place)
    x0, g, a = symbols
    with pytest.raises(ValueError, match="order of log\\(g\\) is not defined"):
        get_order(sp.log(g))
    with pytest.raises(ValueError, match="not defined"):
        group_by_order(g * sp.log(g))
    # a function of unperturbed parameters is order 0
    assert get_order(sp.log(x0)) == (0, ("other", None))
    assert sorted(group_by_order(g * sp.log(x0))) == [1]


def test_extract_frequencies() -> None:
    x = RDSymbol("x_freq", order=0, real=True)
    w = RDSymbol("w_freq", order=0, positive=True)
    assert extract_frequencies(x) == 0
    assert extract_frequencies(x * sp.exp(sp.I * w * t)) == sp.I * w
    # two drives: the frequencies add up (used to raise "please report it to the developers")
    v = RDSymbol("v_freq", order=0, positive=True)
    assert extract_frequencies(x * sp.exp(sp.I * w * t) * sp.exp(-sp.I * v * t)) == sp.I * w - sp.I * v
    assert extract_frequencies(sp.exp(sp.I * (w * t + x))) == sp.I * w
    # t outside an exponential is not a periodic drive: an error, not 0 (static) or an IndexError
    for term in (t * x, t * sp.exp(x), t * sp.exp(sp.I * w * t), sp.exp(sp.I * w * t**2)):
        with pytest.raises(ValueError, match="not of the form exp"):
            extract_frequencies(term)


def test_results_do_not_depend_on_the_hash_seed() -> None:
    # the bosonic modes were numbered in the order of a set, which changes from run to run (hash randomization), and
    # with them the order of the terms in the results. A set's order only shows across processes.
    code = """
from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol
from sympt.utils import count_bosonic_subspaces
w = [RDSymbol(f"w{i}", order=0, positive=True) for i in range(3)]
g = RDSymbol("g", order=1, positive=True)
spin = RDBasis("sigma", dim=2)
modes = [BosonOp(name) for name in ("c", "a", "b")]
H0 = sum(wi * Dagger(m) * m for wi, m in zip(w, modes)) + w[0] * spin.basis[3]
V = g * spin.basis[1] * sum(m + Dagger(m) for m in modes)
frame = EffectiveFrame(H0, V, subspaces=[spin], verbose=False)
frame.solve(max_order=2, method="SW")
print(list(count_bosonic_subspaces(H0)))
print(frame.get_H(return_form="dict_operator"))
"""
    outputs = {
        subprocess.run(
            [sys.executable, "-c", code],
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            capture_output=True,
            text=True,
        ).stdout
        for seed in range(6)
    }
    assert len(outputs) == 1, outputs
    assert outputs.pop().startswith("[Dagger(a)*a, Dagger(b)*b, Dagger(c)*c]")


def test_normal_ordering_is_the_repeated_substitution() -> None:
    a, b = BosonOp("a"), BosonOp("b")
    ad = Dagger(a)
    rule = {a * ad: ad * a + 1}
    for operator in (a * ad, a**2 * ad**2, a * ad * a * ad, 3 * ad * a**3 * ad**2, (a + ad) * a):
        expected, previous = operator.expand(), None
        while expected != previous:
            previous, expected = expected, expected.subs(rule).expand()
        terms = substituted_terms(operator, tuple(rule.items()))
        assert sp.Add(*[coeff * term for coeff, term in terms]) == expected
    # modes without a rule stay as they are, also without any rules
    assert substituted_terms(b * Dagger(b), tuple(rule.items())) == ((1, b * Dagger(b)),)
    assert substituted_terms(a * ad, ()) == ((1, a * ad),)
