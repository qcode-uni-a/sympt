"""Operators as fast numerical functions of their parameters."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cache
from importlib import import_module
from math import factorial, inf, prod, sqrt
from typing import Any

import numpy as np
from sympy import Integer, S, lambdify, sympify

from sympt.classes import Expression, hbar
from sympt.number_form import EPSILON, MODES, value_at
from sympt.shared_parts import replaced

# sympy can't write its infinity as numpy code
INFINITE = {S.ComplexInfinity: S.NaN}

# `largest_errors` compares the states with up to this number of bosons in each mode.
FEW = 1


def matrix_function(operator: Expression, args: Sequence[Any], bosons: Sequence[int], modules: str) -> Callable:
    """
    Returns a function of `args` for the matrix of an operator in the number form (see `EffectiveFrame.lambdify`).

    `bosons` has the number of states of each mode.
    """
    if not len(operator.expr):
        raise ValueError("The operator is 0.")
    Ns, dim = [n for n in operator.expr[0].Ns if n in MODES], operator.expr[0].fn.rows
    states = np.indices(bosons).reshape(len(bosons), prod(bosons))  # the number of bosons of each mode, for each state
    size = states.shape[1]
    elements, factors, places = [], [], np.zeros((dim * size, dim * size), dtype=int)
    for group in operator.expr:
        # f(N) L_k takes the state n - k to n
        before = states - np.array([int(d) for d in group.delta[: len(Ns)]], dtype=int).reshape(-1, 1)
        inside = np.flatnonzero(np.all((before >= 0) & (before < np.reshape(bosons, (-1, 1))), axis=0))
        factor = np.zeros(size)
        for n in inside:
            pairs = zip(states[:, n].tolist(), before[:, n].tolist(), strict=True)
            factor[n] = sqrt(prod(factorial(max(pair)) / factorial(min(pair)) for pair in pairs))
        columns = np.ravel_multi_index(tuple(before[:, inside]), tuple(bosons)) if Ns else inside
        for (i, j), element in group.fn.todok().items():
            element = element if hbar in args else element.xreplace({hbar: S.One})
            # usually one formula for all states; with EPSILON it needs the numbers of bosons before it is evaluated
            one_by_one = [[k] for k in range(len(inside))] if element.has(EPSILON) else [slice(None)]
            for part in one_by_one:
                n = inside[part]
                # 0 is the place of the elements that are 0
                places[i * size + n, j * size + columns[part]] = 1 + len(elements) * size + n
                numbers = {N: Integer(value) for N, value in zip(Ns, states[:, n[0]])} if element.has(EPSILON) else {}
                elements.append(value_at(element, numbers))
                factors.append(factor)

    missing = {x for element in elements for x in element.free_symbols} - {*Ns, *args}
    if missing:
        raise ValueError(f"These symbols need a value: {', '.join(sorted(map(str, missing)))}.")
    function = lambdify([*Ns, *args], [e.xreplace(INFINITE) for e in elements], modules=modules, cse=True)
    xp = import_module("jax.numpy" if modules == "jax" else modules)

    @cache
    def one_state(place: int) -> tuple[Callable, float]:
        """The formula of one element for one state, with its numbers of bosons, and its factor."""
        k, n = divmod(place - 1, size)
        numbers = {N: Integer(m) for N, m in zip(Ns, states[:, n])}
        return lambdify(args, value_at(elements[k], numbers).xreplace(INFINITE), modules=modules), factors[k][n]

    def matrix(*values: Any) -> Any:
        values = xp.broadcast_arrays(*[1.0 * xp.asarray(value)[..., None] for value in values]) if values else ()
        shape = values[0].shape[:-1] if values else ()
        with np.errstate(divide="ignore", invalid="ignore"):
            results = [
                xp.broadcast_to(xp.asarray(result), (*shape, size)) * factor
                for result, factor in zip(function(*(1.0 * states), *values), factors, strict=True)
            ]
            result = xp.concatenate([xp.zeros((*shape, 1)), *results], axis=-1)
            if modules == "numpy":
                # A transition to a negative number of bosons, which doesn't exist, gives 0 / 0 if its energy gap is 0 for
                # these values. With the numbers of bosons in the formula, its factor 0 removes it.
                for place in np.flatnonzero(~np.isfinite(result).reshape(-1, result.shape[-1]).all(axis=0)):
                    formula, factor = one_state(int(place))
                    result[..., place] = formula(*[value[..., 0] for value in values]) * factor
        return result[..., places]

    return matrix


def numerical_function(
    operator: Expression, values: Mapping[Any, Any], args: Sequence[Any], bosons: Sequence[int]
) -> Callable:
    """
    Returns a function of `args` for the matrix of an operator in the number form, or for 0 if the operator is 0.

    The other symbols get their `values` first, which is much faster than more arguments.
    """
    numbers = {symbol: sympify(value) for symbol, value in values.items()}
    groups = [group.with_fn(replaced(group.fn, numbers)) for group in operator.simplify(shorten=False).expr]
    groups = [group for group in groups if group != 0]
    return matrix_function(Expression(groups), args, bosons, "numpy") if groups else lambda *_: 0


def strongest_mixing(full: Any, effective: Any, H0: Any, bosons: Sequence[int]) -> Any:
    """
    Returns the largest eliminated coupling divided by the energy gap between its states, for those with few bosons.

    The matrices can have more dimensions in front, for several parameters.
    """
    few = np.tile([sum(state) <= 2 for state in np.ndindex(*bosons)], full.shape[-1] // prod(bosons))
    full, effective, H0 = (np.broadcast_to(M, full.shape)[..., few, :][..., few] for M in (full, effective, H0))
    energies = np.diagonal(H0, axis1=-2, axis2=-1).real
    with np.errstate(divide="ignore", invalid="ignore"):
        mixing = abs(full - effective) / abs(energies[..., :, None] - energies[..., None, :])
    mixing[..., np.eye(few.sum(), dtype=bool)] = 0
    # 0 / 0: states with the same energy that aren't coupled
    return np.nan_to_num(mixing, nan=0, posinf=inf).max(axis=(-2, -1))


def largest_errors(full: Any, effective: Sequence[Any], U: Any, bosons: Sequence[int]) -> tuple[list[float], float]:
    """
    Compares the energies of effective Hamiltonians with the exact ones, for the states with few bosons.

    Each effective state is transformed back with `U`, and compared with the exact state that it overlaps most with.

    Parameters
    ----------
    full, U : ndarray
        The matrices of the Hamiltonian and of the transformation.
    effective : list of ndarray
        The matrices of the effective Hamiltonians.
    bosons : list of int
        The number of states of each mode.

    Returns
    -------
    errors : list of float
        The largest error for each effective Hamiltonian; infinite if one of these states is at a resonance.
    edge : float
        The largest part of the exact states that is in the last state of a mode, where the matrices are cut off.
    """
    numbers = np.indices(bosons).reshape(len(bosons), prod(bosons))
    dim = len(full) // numbers.shape[1]
    few = np.tile((numbers <= FEW).all(axis=0), dim)
    last = np.tile((numbers == np.reshape(bosons, (-1, 1)) - 1).any(axis=0), dim)
    energies, states = np.linalg.eigh(full)
    errors, edge = [], 0.0
    for matrix in effective:
        finite = np.isfinite(matrix).all(axis=1)
        if not finite[few].all():
            errors.append(inf)
            continue
        values, vectors = np.linalg.eigh(matrix[np.ix_(finite, finite)])
        compared = (abs(vectors[few[finite]]) ** 2).sum(axis=0) > 0.5
        overlaps = abs(states.conj().T @ U.conj().T[:, finite] @ vectors[:, compared])
        partners = overlaps.argmax(axis=0)
        errors.append(float(abs(energies[partners] - values[compared]).max()))
        edge = max(edge, float((abs(states[last][:, partners]) ** 2).sum(axis=0).max()))
    return errors, edge
