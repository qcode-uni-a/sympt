"""
Random Hamiltonians of several kinds against exact diagonalization: to find what the problems we think of don't show.

Every problem is made from its number, so that it is the same in every run.
"""

import random

import numpy as np
import pytest
import sympy as sp

from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol

a, b = BosonOp("a"), BosonOp("b")
s, r = RDBasis("s", dim=2), RDBasis("r", dim=2)
g = RDSymbol("g", order=1, positive=True)
LEVELS = 8  # of a mode in the exact diagonalization

lower = np.diag(np.sqrt(np.arange(1, LEVELS)), 1)


def as_array(H: sp.Expr, spaces: list[BosonOp | RDBasis]) -> np.ndarray:
    """A Hamiltonian with numbers as a matrix on the product of the spaces."""
    dims = [LEVELS if isinstance(space, BosonOp) else space.dim for space in spaces]
    operators = {}
    for i, space in enumerate(spaces):
        if isinstance(space, BosonOp):
            own = {space: lower, Dagger(space): lower.T}
        else:
            own = {op: np.array(op.matrix, dtype=complex) for op in space.basis}
        for operator, matrix in own.items():
            factors = [matrix if j == i else np.eye(dim) for j, dim in enumerate(dims)]
            full = factors[0]
            for factor in factors[1:]:
                full = np.kron(full, factor)
            operators[operator] = full
    total = np.zeros((int(np.prod(dims)),) * 2, dtype=complex)
    for term in sp.Add.make_args(sp.expand(H)):
        product = np.eye(len(total), dtype=complex)
        for factor in sp.Mul.make_args(term):
            base, power = factor.as_base_exp()
            if base in operators:
                product = product @ np.linalg.matrix_power(operators[base], int(power))
            else:
                product = complex(factor) * product
        total += product
    return total


def problem(number: int) -> tuple[sp.Expr, sp.Expr, list[BosonOp | RDBasis], int]:
    """H0, V, the spaces they act on, and the order to solve for."""
    rng = random.Random(number)
    w = [sp.Rational(rng.randint(70, 130), 100) * scale for scale in (1, sp.Rational(27, 10), sp.Rational(61, 10))]
    c = [sp.Rational(rng.randint(3, 9), 10) * rng.choice([1, -1]) for _ in range(3)]
    s1, s2, s3 = s.basis[1:]
    r1, r2, r3 = r.basis[1:]
    x, y = a + Dagger(a), b + Dagger(b)
    kind = number % 4
    if kind == 0:  # two spins
        H = w[0] * s3 + w[1] * r3
        V = c[0] * s1 * r1 + c[1] * rng.choice([s1, s2 * r2, s3 * r1]) + c[2] * rng.choice([r2, r3, s1 * r3])
        return H, g * V, [s, r], 4
    if kind == 1:  # a spin and a mode
        H = w[0] * Dagger(a) * a + w[1] * s3
        V = c[0] * s1 * x + c[1] * rng.choice([s2, x, s3 * x, sp.I * s1 * (a - Dagger(a))])
        return H, g * V, [s, a], 3
    if kind == 2:  # two modes, one of them anharmonic
        H = w[0] * Dagger(a) * a + w[1] * Dagger(b) * b + w[2] / 20 * Dagger(a) ** 2 * a**2
        V = c[0] * (Dagger(a) * b + Dagger(b) * a) + c[1] * rng.choice([x, y, a * b + Dagger(a) * Dagger(b)])
        return H, g * V, [a, b], 3
    # a mode and two spins
    H = w[0] * Dagger(a) * a + w[1] * s3 + w[2] * r3
    return H, g * (c[0] * s1 * x + c[1] * r1 * x + c[2] * rng.choice([s1 * r1, s3 * r1])), [s, r, a], 2


@pytest.mark.parametrize("number", range(16))
def test_energies_of_a_random_problem(number: int) -> None:
    H, V, spaces, order = problem(number)
    finite = [space for space in spaces if isinstance(space, RDBasis)]
    frame = EffectiveFrame(H, V, subspaces=finite or None, verbose=False).solve(max_order=order, method="FD")
    vacuum = sp.Matrix([frame.project_bosons(0, return_form="matrix" if finite else "operator")])
    errors = []
    for value in (sp.Rational(1, 10), sp.Rational(1, 20)):
        energies = np.array(vacuum.subs(g, value).diagonal().evalf(), dtype=complex).real.flatten()
        exact = np.linalg.eigvalsh(as_array(H + V.subs(g, value), spaces))
        errors.append(max(abs(exact - energy).min() for energy in energies))
    # half the coupling: the error is smaller by 2^(order + 1), or nothing is left of it
    assert errors[1] < 1e-11 or errors[0] / errors[1] > 0.7 * 2 ** (order + 1)
