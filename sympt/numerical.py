"""Operators as fast numerical functions of their parameters."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from importlib import import_module
from math import factorial, prod, sqrt
from typing import Any

import numpy as np
from sympy import Integer, S, lambdify

from sympt.classes import Expression, hbar
from sympt.number_form import EPSILON, MODES, value_at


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
        raise ValueError(f"These symbols need a value: {', '.join(sorted(map(str, missing)))}. Add them to `args`.")
    function = lambdify([*Ns, *args], elements, modules=modules, cse=True)
    xp = import_module("jax.numpy" if modules == "jax" else modules)

    @cache
    def one_state(place: int) -> tuple[Callable, float]:
        """The formula of one element for one state, with its numbers of bosons, and its factor."""
        k, n = divmod(place - 1, size)
        numbers = {N: Integer(m) for N, m in zip(Ns, states[:, n])}
        return lambdify(args, elements[k].xreplace(numbers), modules=modules), factors[k][n]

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
