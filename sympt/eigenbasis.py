"""
Unperturbed Hamiltonians that aren't diagonal, such as a double quantum dot with tunneling.

The solver needs a diagonal one. So the Hamiltonian is written in the eigenstates of its unperturbed part before it is
solved, and the results are written back. The states only change in the finite part, and are the same for any number of
bosons.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from itertools import product
from math import prod
from typing import Any

import numpy as np
from sympy import (
    Dummy,
    Expr,
    Float,
    I,
    Matrix,
    S,
    conjugate,
    degree,
    diag,
    expand,
    eye,
    factor_list,
    kronecker_product,
    sqrt,
    trigsimp,
)
from sympy import zeros as sp_zeros

from sympt.classes import Expression
from sympt.fractions import cancel


class Eigenbasis:
    """
    The eigenstates of a matrix, for writing operators with them and back.

    Two states are mixed as ``c |0> + s |1>`` and ``-s |0> + c |1>``. Their energies are the mean one plus and minus Omega,
    half of their splitting. The formulas for c, s and Omega are long, so symbols stand for them until the end. In
    operators they appear as ``c**2``, ``c*s`` and ``s**2``, which are fractions with Omega.

    Attributes
    ----------
    vectors : Matrix
        The eigenstates as columns, with these symbols.
    energies : list of Expr
        Their energies, with these symbols.
    formulas : dict
        What the symbols stand for.
    """

    def __init__(
        self, vectors: Matrix, energies: Sequence[Expr], formulas: Mapping[Any, Expr], pairs: Mapping[Any, Expr]
    ) -> None:
        self.vectors, self.energies, self.formulas, self._pairs = vectors, list(energies), dict(formulas), dict(pairs)
        self._operators: dict[int, list[Expr]] = {}
        self._products: dict[Any, Expr] = {}  # each product of two elements of `vectors`, worked out once

    @classmethod
    def of(cls, H0: Matrix, dims: Sequence[int], Ns: Sequence[Any] = ()) -> Eigenbasis | None:
        """
        Returns the eigenstates of a Hermitian matrix, or None if there is no formula for them.

        It can contain numbers of bosons `Ns`, but its eigenstates must be the same for all of them.

        `dims` are the dimensions of the finite subspaces. If each of them can be diagonalized on its own, the eigenstates
        are products again, and keep their numbers in each subspace.
        """
        matrix = H0.xreplace(dict.fromkeys(Ns, S.Zero))
        for parts in dict.fromkeys((tuple(dims), (prod(dims),))):
            formulas: dict[Any, Expr] = {}
            pairs: dict[Any, Expr] = {}
            local = [eigenstates(local_part(matrix, parts, k), formulas, pairs) for k in range(len(parts))]
            found = [states for states in local if states is not None]
            if len(found) < len(parts):
                continue
            # the mean energy is in the part of each subspace
            mean = (len(parts) - 1) * matrix.trace() / matrix.rows
            energies = [sum(energies, -mean) for energies in product(*[energies for _, energies in found])]
            vectors = [vectors for vectors, _ in found]
            basis = cls(kronecker_product(*vectors) if len(vectors) > 1 else vectors[0], energies, formulas, pairs)
            if basis.is_diagonal(matrix, energies) and basis.is_diagonal(H0 - matrix):
                return basis
        return None

    def is_diagonal(self, matrix: Matrix, energies: Sequence[Expr] | None = None) -> bool:
        """Whether a matrix is diagonal in the eigenstates, with some energies. Tested with numbers for the symbols."""
        result = self._transformed(matrix, self.vectors)
        elements = [element for (i, j), element in result.todok().items() if i != j]
        if energies is not None:
            elements += [result[i, i] - energy for i, energy in enumerate(energies)]
        elements = [element.xreplace(self.formulas) for element in elements]
        random = np.random.default_rng(1)
        for _ in range(3):
            values = {symbol: Float(random.uniform(0.5, 2)) for element in elements for symbol in element.free_symbols}
            if any(abs(complex(element.xreplace(values).evalf())) > 1e-9 for element in elements):
                return False
        return True

    def unperturbed(self, H0: Matrix, Ns: Sequence[Any]) -> Matrix:
        """Returns the Hamiltonian in its eigenstates, which `is_diagonal` has tested, with its energies as they are."""
        rest = self._transformed(H0 - H0.xreplace(dict.fromkeys(Ns, S.Zero)), self.vectors)
        return diag(*[energy + cancel(rest[i, i]) for i, energy in enumerate(self.energies)])

    def into(self, expression: Expression) -> Expression:
        """Writes an operator with the eigenstates."""
        return Expression([group.with_fn(self._transformed(group.fn, self.vectors)) for group in expression.expr])

    def back(self, expression: Expression) -> Expression:
        """Writes an operator with the original states, after `finish`."""
        return Expression([group.with_fn(self.matrix_back(group.fn)) for group in expression.expr])

    def shorten(self, matrix: Matrix) -> Matrix:
        """Writes the square roots with their symbols again."""
        roots = {root.as_base_exp()[0]: symbol for symbol, root in self.formulas.items() if root.is_Pow}

        def is_root(part: Any) -> bool:
            return part.is_Pow and part.base in roots and part.exp.is_Rational and part.exp.q == 2

        return (
            matrix.applyfunc(lambda e: e.replace(is_root, lambda part: roots[part.base] ** (2 * part.exp)))
            if roots
            else matrix
        )

    def matrix_back(self, matrix: Matrix) -> Matrix:
        """Writes a matrix with the original states."""
        return self._transformed(matrix, self._adjoint)

    def operator_back(
        self, m: int, matrix: Any, coefficients: Callable[[Matrix], Sequence[tuple[Any, Expr]]]
    ) -> list[Expr]:
        """Returns the coefficients of all operators in operator m of a basis, whose matrix is meant for the eigenstates."""
        if m not in self._operators:
            matrix = self.shorten(self.matrix_back(Matrix(matrix)))
            self._operators[m] = [value for _, value in coefficients(matrix)]
        return self._operators[m]

    def finish(self, expression: Expression) -> Expression:
        """Replaces the symbols by what they stand for."""
        return Expression([group.with_fn(group.fn.xreplace(self.formulas)) for group in expression.expr])

    @cached_property
    def _adjoint(self) -> Matrix:
        return self.vectors.H

    def _transformed(self, matrix: Matrix, vectors: Matrix) -> Matrix:
        """Returns vectors^dagger * matrix * vectors."""
        is_back = vectors is not self.vectors
        rows: dict[int, list[tuple[int, Expr]]] = {}
        for (i, k), element in vectors.todok().items():
            rows.setdefault(i, []).append((k, element))
        result = sp_zeros(*matrix.shape)
        for (i, j), element in matrix.todok().items():
            for k, left in rows[i]:
                for l, right in rows[j]:  # noqa: E741
                    key = is_back, i, k, j, l
                    if key not in self._products:
                        value = self._reduced(conjugate(left) * right)
                        self._products[key] = value.xreplace(self.formulas) if is_back else value
                    result[k, l] += element * self._products[key]
        return result

    def _reduced(self, product: Expr) -> Expr:
        """Replaces the pairs c**2, s**2 and c*s of each two states."""
        powers = product.as_powers_dict()
        for (first, second), value in self._pairs.items():
            while powers[first] and (powers[second] if first != second else powers[first] > 1):
                powers[first] -= 1
                powers[second] -= 1
                product = product / (first * second) * value
        return product


def local_part(matrix: Matrix, dims: Sequence[int], k: int) -> Matrix:
    """Returns the part of a matrix that acts on subspace k only: the mean over the states of the others."""
    size, before, after = dims[k], prod(dims[:k]), prod(dims[k + 1 :])
    return Matrix(
        size,
        size,
        lambda i, j: (
            sum(
                (
                    matrix[(p * size + i) * after + q, (p * size + j) * after + q]
                    for p in range(before)
                    for q in range(after)
                ),
                S.Zero,
            )
            / (before * after)
        ),
    )


def eigenstates(matrix: Matrix, formulas: dict[Any, Expr], pairs: dict[Any, Expr]) -> tuple[Matrix, list[Expr]] | None:
    """
    Returns the normalized eigenvectors of a Hermitian matrix as columns, and the energies, or None if there is no formula.

    Adds the symbols for each two mixed states to `formulas`, and what their products are to `pairs`.
    """
    vectors, energies = eye(matrix.rows), [matrix[i, i] for i in range(matrix.rows)]
    for group in connected(matrix):
        part = matrix.extract(group, group)
        states = two_states(part, formulas, pairs) if len(group) == 2 else several_states(part)
        if states is None:
            return None
        for i, row in enumerate(group):
            energies[row] = states[1][i]
            for j, column in enumerate(group):
                vectors[row, column] = states[0][i, j]
    return vectors, energies


def connected(matrix: Matrix) -> list[list[int]]:
    """Returns the groups of states that are coupled with each other, without those that aren't coupled."""
    groups: list[set[int]] = []
    for i, j in matrix.todok():
        if i != j:
            linked = [group for group in groups if group & {i, j}]
            groups = [group for group in groups if group not in linked] + [{i, j}.union(*linked)]
    return [sorted(group) for group in groups]


def two_states(matrix: Matrix, formulas: dict[Any, Expr], pairs: dict[Any, Expr]) -> tuple[Matrix, list[Expr]]:
    """Returns the eigenvectors and energies of a 2 x 2 matrix. The first one is higher, as for a Pauli matrix."""
    mean = (matrix[0, 0] + matrix[1, 1]) / 2
    half, coupling = cancel((matrix[0, 0] - matrix[1, 1]) / 2), matrix[0, 1]
    size = coupling if coupling.is_real else sqrt(trigsimp(expand(coupling * conjugate(coupling))))
    phase = coupling / size
    if half == 0:
        return Matrix([[1, -phase], [conjugate(phase), 1]]) / sqrt(2), [mean + size, mean - size]
    omega = sqrt(expand(half**2 + size**2))
    c = sqrt((1 + half / omega) / 2)
    if not omega.free_symbols:
        s = size / (2 * omega * c)
        return Matrix([[c, -phase * s], [conjugate(phase) * s, c]]), [mean + omega, mean - omega]
    Omega, C, s_symbol = Dummy("Omega", positive=True), Dummy("c", positive=True), Dummy("s", real=True)
    formulas.update({Omega: omega, C: c, s_symbol: size / (2 * omega * c)})
    pairs.update(
        {
            (C, C): (1 + half / Omega) / 2,
            (s_symbol, s_symbol): (1 - half / Omega) / 2,
            (C, s_symbol): size / (2 * Omega),
        }
    )
    return Matrix([[C, -phase * s_symbol], [conjugate(phase) * s_symbol, C]]), [mean + Omega, mean - Omega]


def several_states(matrix: Matrix) -> tuple[Matrix, list[Expr]] | None:
    """Returns the same for a matrix of numbers, or for one whose energies are at most square roots."""
    if not matrix.free_symbols and matrix.has(Float):
        values, columns = np.linalg.eigh(np.array(matrix.evalf(), dtype=complex))
        columns = columns.real if not matrix.has(I) else columns
        return Matrix(columns).applyfunc(lambda x: S.Zero if abs(x) < 1e-14 else x), [Float(value) for value in values]
    x = Dummy("x")
    factors = factor_list(matrix.charpoly(x).as_expr(x))[1]
    if any(degree(factor, x) > 2 for factor, _ in factors):
        return None
    vectors, energies = [], []
    for energy, _, states in matrix.eigenvects():
        vectors += [state / state.norm() for state in Matrix.orthogonalize(*states)]
        energies += [energy] * len(states)
    return Matrix.hstack(*vectors).applyfunc(cancel), energies
