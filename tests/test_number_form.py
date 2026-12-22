"""The form the solver works in, f(N) times a power of a ladder operator, against explicit matrices."""

import random
from typing import Any

import numpy as np
import pytest
import sympy as sp

from sympt import Block, BosonOp, Dagger, EffectiveFrame, Expression, MulGroup, RDSymbol, hbar, t
from sympt.number_form import (
    NumberGroup,
    from_number_form,
    ladder_product,
    matrix_product,
    number_symbol,
    to_number_form,
)

a, b = BosonOp("a"), BosonOp("b")
N, M = Dagger(a) * a, Dagger(b) * b
x = sp.Symbol("x", positive=True)
SIZE, KEEP = 10, 3  # of the truncated space of a mode, and what truncating it leaves exact

lower = np.diag(np.sqrt(np.arange(1, SIZE)), 1)
OPERATORS: dict[Any, np.ndarray] = {a: np.kron(lower, np.eye(SIZE)), b: np.kron(np.eye(SIZE), lower)}
OPERATORS |= {Dagger(mode): matrix.T for mode, matrix in OPERATORS.items()}


def evaluate(expr: Any) -> np.ndarray:
    """An expression as a matrix on the truncated space of both modes."""
    if expr in OPERATORS:
        return OPERATORS[expr]
    one = np.eye(SIZE**2)
    if expr.is_Add:
        return sum((evaluate(arg) for arg in expr.args), 0 * one)
    if expr.is_Mul:
        result = one
        for arg in expr.args:
            result = result @ evaluate(arg)
        return result
    if expr.is_Pow and expr.base.has(BosonOp):
        return np.linalg.matrix_power(evaluate(expr.base), int(expr.exp))
    return complex(expr.subs(x, 1.37)) * one


def as_matrix(expression: Expression) -> np.ndarray:
    """The part of an expression (with 1x1 matrices) that is not affected by truncating the space."""
    total = np.zeros((SIZE**2, SIZE**2), dtype=complex)
    for group in expression.expr:
        total += evaluate(group.fn[0]) @ evaluate(sp.sympify(group.inf[0])) @ evaluate(sp.sympify(group.inf[1]))
    kept = [i * SIZE + j for i in range(KEEP) for j in range(KEEP)]
    return total[np.ix_(kept, kept)]


def random_expression(rng: random.Random) -> Expression:
    """Two terms: a function of N and M, times ladder operators in any order."""
    functions = [x, sp.S(2), 1 / (x + N), N * x + M, (x + N * M) ** 2, 1 / (x + N + 2 * M)]
    groups = []
    for _ in range(2):
        products = [[rng.choice([mode, Dagger(mode)]) for _ in range(rng.randint(0, 3))] for mode in (a, b)]
        inf = np.array([sp.Mul(*product) for product in products], dtype=object)
        delta = np.array([sum(-1 if op in (a, b) else 1 for op in product) for product in products])
        groups.append(MulGroup(sp.Matrix([[rng.choice(functions)]]), inf, delta, np.array([N, M], dtype=object)))
    return Expression(groups)


@pytest.mark.parametrize("seed", range(6))
def test_same_operators_as_in_the_usual_form(seed: int) -> None:
    rng = random.Random(seed)
    left, right = random_expression(rng), random_expression(rng)
    f, g = to_number_form(left), to_number_form(right)
    assert np.allclose(as_matrix(from_number_form(f)), as_matrix(left))
    assert np.allclose(as_matrix(from_number_form(f, extract_ns=True)), as_matrix(left))
    assert np.allclose(as_matrix(from_number_form(f.dagger())), as_matrix(left).conj().T)
    # the product of the usual forms, whose operators are only put next to each other
    assert np.allclose(as_matrix(from_number_form(f * g)), as_matrix(left * right))


def test_one_term_for_each_change_of_the_number() -> None:
    # a^dagger a, a^dagger^2 a^2, a a^dagger, ... are all functions of N
    products = [N, Dagger(a) ** 2 * a**2, a * Dagger(a), a, Dagger(a) * a**2]
    groups = [MulGroup(sp.Matrix([[x]]), [p], [0 if i < 3 else -1], np.array([N])) for i, p in enumerate(products)]
    form = to_number_form(Expression(groups))
    n = number_symbol(N)
    assert [(g.inf[0], sp.expand(g.fn[0] / x)) for g in form.expr] == [(1, n**2 + n + 1), (a, n + 1)]
    assert to_number_form(form).expr[0] is not None and len(to_number_form(form).expr) == 2


def test_ladder_product() -> None:
    n = number_symbol(N)
    assert ladder_product(n, -1, 1) == n + 1  # a a^dagger
    assert ladder_product(n, 1, -1) == n
    assert ladder_product(n, 2, 3) == 1
    assert sp.expand(ladder_product(n, 2, -2) - n * (n - 1)) == 0
    assert sp.expand(ladder_product(n, 2, -1) - (n - 1)) == 0  # a^dagger^2 a = (N - 1) a^dagger
    assert sp.expand(ladder_product(n, -2, 1) - (n + 2)) == 0  # a^2 a^dagger = (N + 2) a


def test_shifts_are_worked_out_once() -> None:
    form = to_number_form(Expression([MulGroup(sp.Matrix([[1 / (x + N)]]), [a], [-1], np.array([N]))]))
    group = form.expr[0]
    assert isinstance(group, NumberGroup)
    assert group.shifted([1]) == sp.Matrix([[1 / (x + number_symbol(N) + 1)]])
    assert group.shifted([1]) is group.shifted([1.0])
    assert group.shifted([0]) is group.fn


def test_product_of_large_matrices() -> None:
    rng = random.Random(0)
    g, h = RDSymbol("g", order=1), RDSymbol("h", order=1)
    elements = [0, sp.Rational(1, 3), g, 2 * g**2 + h, sp.sqrt(2) * g, 1 / g, 0.5 * h]
    for choices in (elements[:4], elements[:5], elements[:6], elements):  # polynomials, roots, fractions, Floats
        left, right = (sp.Matrix(9, 9, lambda i, j: rng.choice(choices)) for _ in range(2))
        assert (matrix_product(left, right) - left * right).expand() == sp.zeros(9)


def test_large_numerical_hamiltonian() -> None:
    # the eigenvalues of the low block, against an exact diagonalization
    size, half = 10, 5
    numbers = np.random.default_rng(1).integers(-9, 10, (size, size))
    V = sp.Matrix(size, size, lambda i, j: sp.Rational(int(numbers[i, j] + numbers[j, i]), 10))
    H0 = sp.diag(*[1 + i + 40 * (i >= half) for i in range(size)])
    g = RDSymbol("g", order=1, positive=True)
    mask = Block(fin=np.array([[int(i < half <= j) for j in range(size)] for i in range(size)]))
    H_eff = EffectiveFrame(H0 + g * V, verbose=False).solve(max_order=3, method="ACE", mask=mask).get_H("matrix")
    errors = []
    for value in (0.2, 0.1):
        low = np.array(sp.Matrix(H_eff)[:half, :half].subs(g, value), dtype=float)
        exact = np.linalg.eigvalsh(np.array(H0 + value * V, dtype=float))[:half]
        errors.append(abs(np.linalg.eigvalsh(low) - exact).max())
    assert errors[1] < errors[0] / 10  # fourth order: 16


def test_reading_a_state_where_a_term_vanishes() -> None:
    # N / (N + w - w) is 1 in every state, also without bosons
    w, g = RDSymbol("w", order=0, positive=True), RDSymbol("g", order=1, positive=True)
    frame = EffectiveFrame(w * Dagger(a) ** 2 * a**2 + w * N, g * (a + Dagger(a)), verbose=False).solve(max_order=2)
    # E(n) = w n^2: shift g^2 [n / (E(n) - E(n - 1)) + (n + 1) / (E(n) - E(n + 1))]
    assert sp.simplify(frame.project_bosons(0, order=2) + g**2 / w) == 0
    assert sp.simplify(frame.project_bosons(2, order=2) - g**2 / w * (sp.Rational(2, 3) - sp.Rational(3, 5))) == 0


# ---- States with a negative number of bosons -------------------------------------------------------------------------
# With energies N**2, the states 1 and -1 have the same energy, but -1 doesn't exist: a**2 gives 0 for one boson.

w, g = RDSymbol("w", order=0, positive=True), RDSymbol("g", order=1, real=True)
rotor, pairs = w * (Dagger(a) * a) ** 2, a**2 + Dagger(a) ** 2


def test_missing_states_do_not_contribute() -> None:
    frame = EffectiveFrame(rotor, g * pairs, verbose=False).solve(4, "FD")
    lower = np.diag(np.sqrt(np.arange(1.0, 30)), 1)
    exact = np.linalg.eigvalsh(np.diag(np.arange(30.0) ** 2) + 0.004 * (lower @ lower + lower.T @ lower.T))
    for n in range(5):
        assert float(frame.project_bosons(n).subs({w: 1, g: 0.004})) == pytest.approx(exact[n], abs=1e-12)
    # in the operator form, a**2 acts first: for one boson, its term is 0 and Dagger(a)*a is 1
    frame.get_H()
    others = [term for term in frame.H_corrections[2].args if not term.has(a**2)]
    assert sum(others).xreplace({a: sp.S.One, Dagger(a): sp.S.One}) == -3 * g**2 / (4 * w)


def test_missing_states_do_not_contribute_with_a_drive() -> None:
    nu = RDSymbol("nu", order=0, positive=True)
    frame = EffectiveFrame(rotor, g * (pairs + sp.cos(nu * t) * (a + Dagger(a))), verbose=False).solve(2, "FD")
    shift: Any = frame.project_bosons(1, order=2)
    times = [2 * sp.pi / 0.68 * k / 16 for k in range(16)]
    average = np.mean([complex(shift.subs({w: 1, nu: 0.68, g: 1, hbar: 1, t: time})) for time in times])
    # one boson goes to 3 by the static coupling, and to 2 and 0 by the drive
    driven = sum(2 / (-3 + sign * 0.68) + 1 / (1 + sign * 0.68) for sign in (1, -1)) / 4
    assert average == pytest.approx(-3 / 4 + driven)
