"""utils.py: the order and boson count of every type of factor, and grouping by order and by operators."""

import os
import subprocess
import sys

import numpy as np
import pytest
import sympy as sp

from sympt import BosonOp, Dagger, Expression, MulGroup, RDBasis, RDSymbol, t
from sympt.utils import (
    P,
    T,
    apply_commutation_relations,
    apply_substitutions,
    commutator,
    count_bosonic_subspaces,
    count_bosons,
    create_nest_commute,
    display_dict,
    domain_expansion,
    extract_frequencies,
    extract_ns,
    get_block_mask,
    get_count_boson,
    get_order,
    get_perturbative_expression,
    group_by_operators,
    group_by_order,
    is_normal_ordering,
    memoized,
    normal_ordered,
    partitions,
    separate_diagonal_off_diagonal,
    substituted_terms,
)

# what the fixtures of the same names return
type Symbols = tuple[RDSymbol, RDSymbol, BosonOp]
type Modes = tuple[BosonOp, sp.Expr, BosonOp, sp.Expr, sp.Symbol]
type OneMode = tuple[BosonOp, sp.Expr, sp.Expr, RDSymbol]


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


# ---- The helpers of the solver -----------------------------------------------------------------------------------------


@pytest.fixture
def one_mode() -> OneMode:
    a = BosonOp("a")
    return a, Dagger(a), Dagger(a) * a, RDSymbol("x", order=0, real=True)


def group(fn: sp.Expr | sp.Matrix, inf: sp.Expr | int, delta: int, N: sp.Expr) -> MulGroup:
    """A MulGroup with one mode."""
    return MulGroup(fn, np.array([inf], dtype=object), np.array([delta]), np.array([N]))


def test_order_errors(symbols: Symbols) -> None:
    x0, g, a = symbols
    for factor, message in (
        (sp.sin(a), "Functions of operators"),
        (sp.conjugate(a), "Conjugates of operators"),
        (1 / (a + x0), "powers of the operators"),
        ((x0 + g) ** 2, "terms with different orders"),
    ):
        with pytest.raises(ValueError, match=message):
            get_order(factor)
    with pytest.raises(ValueError, match="Conjugates of operators"):
        get_count_boson(sp.conjugate(a))
    # products and sums as the base of a power
    assert get_order(g * x0)[0] == 1
    assert get_order((g + 2 * g * x0) ** -2)[0] == -2


def test_perturbative_expression_errors(symbols: Symbols) -> None:
    x0, g, a = symbols
    with pytest.raises(ValueError, match="total negative order -1"):
        get_perturbative_expression(x0 / g, {})
    with pytest.raises(ValueError, match="not an integer(.|\n)*order 1/2"):
        get_perturbative_expression(x0 + sp.sqrt(g), {})


def test_counting_bosons(one_mode: OneMode) -> None:
    a, ad, N, x = one_mode
    b = BosonOp("b")
    M = Dagger(b) * b
    structure = count_bosonic_subspaces(x * ad * a + b + Dagger(b))
    assert structure == {N: 0, M: 1}  # sorted by name
    assert count_bosonic_subspaces(sp.Matrix([[b, 0], [0, 1]])) == {M: 0}
    assert list(count_bosons({N: [ad**2, a], M: [b]}, structure)) == [1, -1]
    assert list(count_bosons({}, structure)) == [0, 0]


def test_domain_expansion(one_mode: OneMode) -> None:
    a, ad, N, x = one_mode
    spin = RDBasis("sigma", dim=2)
    _, sx, _, sz = spin.basis
    (term,) = group_by_order(x * ad * sx)[0]
    result, is_diagonal = domain_expansion(term, {N: 0}, [spin])
    assert result.fn == x * sx.matrix and list(result.inf) == [ad] and list(result.delta) == [1]
    assert is_diagonal is False
    for expr, expected in ((x * N * sz, True), (x * N * sx, False), (x * a * sz, False)):
        assert domain_expansion(group_by_order(expr)[0][0], {N: 0}, [spin])[1] is expected
    # without subspaces only the scalar factors are kept, and without modes there is one entry, 1
    result, is_diagonal = domain_expansion(group_by_order(x**2)[0][0])
    assert result.fn == sp.Matrix([[x**2]]) and list(result.inf) == [1] and is_diagonal is True


def test_is_normal_ordering(one_mode: OneMode) -> None:
    a, ad, N, x = one_mode
    b = BosonOp("b")
    assert is_normal_ordering(((a * ad, N + 1), (b * Dagger(b), Dagger(b) * b + 1)))
    for rules in (((a * ad, N),), ((N, a * ad - 1),), ((a * Dagger(b), Dagger(b) * a + 1),), ((ad**2 * a, x),)):
        assert not is_normal_ordering(rules)


def test_normal_ordered(one_mode: OneMode) -> None:
    a, ad, N, x = one_mode
    assert normal_ordered(a * ad) == ad * a + 1
    assert normal_ordered(a**2 * ad**2) == ad**2 * a**2 + 4 * ad * a + 2
    assert normal_ordered(3 * x) == 3 * x
    # anything else is left to the general rules
    for operator in (a + ad, a * Dagger(BosonOp("b"))):
        assert normal_ordered(operator) is None


def test_substitutions_and_commutation_relations(one_mode: OneMode) -> None:
    a, ad, N, x = one_mode
    expression = Expression([group(sp.Matrix([[x]]), a * ad, 0, N)])
    for apply in (apply_commutation_relations, apply_substitutions):
        terms = {g.inf[0]: g.fn[0] for g in apply(expression, {a * ad: N + 1}).expr}
        assert terms == {N: x, 1: x}
    # number operators to the left: a^dagger^2 a = (N - 1) a^dagger
    rewritten, rules = extract_ns(Expression([group(sp.Matrix([[x]]), ad**2 * a, 1, N)]), {N: 0})
    assert rules == {ad**2 * a: (N - 1) * ad}
    assert {g.inf[0]: g.fn[0] for g in rewritten.expr} == {N * ad: x, ad: -x}
    assert extract_ns(expression, {}) == (expression, {})


def test_separate_diagonal_off_diagonal(one_mode: OneMode) -> None:
    a, ad, N, x = one_mode
    full = sp.Matrix([[x, 1], [2, 0]])
    off_diagonal, diagonal = separate_diagonal_off_diagonal(Expression([group(full, N, 0, N), group(full, a, -1, N)]))
    assert [(g.fn, g.inf[0]) for g in diagonal.expr] == [(sp.diag(x, 0), N)]
    # a group that changes the boson number is off-diagonal as a whole
    assert [(g.fn, g.inf[0]) for g in off_diagonal.expr] == [(full, a), (sp.Matrix([[0, 1], [2, 0]]), N)]
    assert [len(part.expr) for part in separate_diagonal_off_diagonal(Expression())] == [0, 0]


def test_get_block_mask() -> None:
    assert get_block_mask([1, 2]).tolist() == [[0, 1, 1], [1, 0, 0], [1, 0, 0]]
    assert get_block_mask([2]).tolist() == [[0, 0], [0, 0]]


def test_memoized() -> None:
    calls = []

    @memoized
    def square(n: int) -> int:
        calls.append(n)
        return n * n

    assert [square(3), square(3), square(4)] == [9, 9, 16]
    assert calls == [3, 4]


def test_commutators(one_mode: OneMode) -> None:
    sigma = {i: Expression([group(op.matrix, 1, 0, sp.S.One)]) for i, op in enumerate(RDBasis("s", 2).basis)}
    # [sigma_x, sigma_y] = 2 i sigma_z, and [[sigma_x, sigma_y], sigma_x] = 2 i [sigma_z, sigma_x] = -4 sigma_y
    assert commutator(sigma[1], sigma[2]).expr[0].fn == 2 * sp.I * sigma[3].expr[0].fn
    assert len(commutator(sigma[1], sigma[1]).expr) == 0
    nest_commute = create_nest_commute([sigma], sigma)
    assert nest_commute((1, 2, 1), 0).expr[0].fn == -4 * sigma[2].expr[0].fn
    assert len(nest_commute((7, 2), 0).expr) == 0  # a missing order counts as 0


def test_display_dict(monkeypatch: pytest.MonkeyPatch) -> None:
    shown = []
    monkeypatch.setattr("sympt.utils.display", lambda math: shown.append(math.data))
    x = sp.Symbol("x")
    # with the forms that the solver works with; test_display has the usual ones
    display_dict({x: x**2, Expression([group(sp.Matrix([[x]]), 1, 0, sp.S.One)]): 1})
    assert shown[0] == "x : x^{2}"
    assert len(shown) == 2


def test_ordered_tuples() -> None:
    assert T(3, 2) == [(1, 2), (2, 1)]
    assert T(2, 3) == []
    assert P(3) == [(3,), (1, 2), (2, 1), (1, 1, 1)]
