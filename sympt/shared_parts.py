"""
Working with expressions whose parts occur many times.

The solver builds each order from the lower ones, so the same parts occur again and again, inside each other. As a tree such
an expression can have millions of nodes, but only a few thousand different ones. sympy's ``has``, ``xreplace`` and
``adjoint`` visit every node of the tree; the functions here remember the result for each part, so they visit it once.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from typing import Any

from sympy import Add, I, Matrix, Mul, Pow, cos, exp, sin
from sympy.physics.quantum import Dagger

# The number of parts whose results are remembered.
PARTS = 2**17


def contains(matrix: Matrix, symbols: frozenset[Any]) -> bool:
    """Whether a matrix contains one of the symbols."""
    return bool(symbols) and any(part_contains(element, symbols) for element in matrix.todok().values())


def replaced(matrix: Matrix, replacements: Mapping[Any, Any]) -> Matrix:
    """
    Returns the matrix with symbols replaced, as ``xreplace``.

    Denominators are multiplied out, so that equal ones look the same: ``w*(N + 1) - w`` is ``w*N``.
    """
    pairs = tuple(replacements.items())
    return matrix.applyfunc(lambda element: part_replaced(element, pairs))


def adjoint(matrix: Matrix) -> Matrix:
    """Returns the Hermitian conjugate of a matrix whose elements commute."""
    return matrix.T.applyfunc(part_adjoint)


def forget_parts() -> None:
    """Empties the caches, after a solve."""
    for function in (part_contains, part_replaced, part_adjoint):
        function.cache_clear()


@lru_cache(maxsize=PARTS)
def part_contains(part: Any, symbols: frozenset[Any]) -> bool:
    """Whether a part of an expression contains one of the symbols."""
    return any(part_contains(arg, symbols) for arg in part.args) if part.args else part in symbols


@lru_cache(maxsize=PARTS)
def part_replaced(part: Any, replacements: tuple[tuple[Any, Any], ...]) -> Any:
    """Returns a part of an expression with symbols replaced, given as pairs."""
    if not part.args:
        return dict(replacements).get(part, part)
    result = rebuilt(part, [part_replaced(arg, replacements) for arg in part.args])
    if result is not part and isinstance(result, Pow) and result.exp.is_negative:
        return result.base.expand() ** result.exp
    return result


@lru_cache(maxsize=PARTS)
def part_adjoint(part: Any) -> Any:
    """Returns the complex conjugate of a part of an expression."""
    if part.is_Rational or (part.is_Symbol and part.is_real):
        return part
    if isinstance(part, (Add, Mul, exp, cos, sin)) or (isinstance(part, Pow) and part.exp.is_Integer):
        return rebuilt(part, [part_adjoint(arg) for arg in part.args])
    return -I if part == I else Dagger(part)


def rebuilt(part: Any, args: list[Any]) -> Any:
    """Returns a part with other arguments; the same object if they are the same."""
    return part if all(new is old for new, old in zip(args, part.args, strict=True)) else part.func(*args)
