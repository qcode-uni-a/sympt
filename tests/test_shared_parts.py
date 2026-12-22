"""The operations that visit each different part of an expression once do the same as sympy's."""

import pytest
import sympy as sp
from sympy.physics.quantum import Dagger

from sympt import EffectiveFrame, RDSymbol, t
from sympt.shared_parts import adjoint, contains, part_contains, part_replaced, replaced

x, y = sp.Symbol("x", real=True), sp.Symbol("y", real=True)
z = sp.Symbol("z")
w = RDSymbol("w", order=0, positive=True)
nested = (x + sp.I * y) ** 2 * sp.exp(sp.I * w * t) / (w - x) + sp.sqrt(w) * sp.cos(x * t) + 3
matrix = sp.Matrix([[nested, 0, z * x], [sp.conjugate(z) + y, sp.sqrt(z), nested * (nested + 1)], [1, sp.I, z**-2]])


def test_contains() -> None:
    assert contains(matrix, frozenset([t])) and contains(matrix, frozenset([z, RDSymbol("no", order=0)]))
    assert not contains(matrix, frozenset([sp.Symbol("no")])) and not contains(matrix, frozenset())
    assert not contains(sp.zeros(2), frozenset([x]))
    assert contains(sp.Matrix([[x]]), frozenset([x]))


@pytest.mark.parametrize("replacements", [{x: x + 1}, {x: y, y: x}, {t: 0}, {sp.Symbol("no"): 1}], ids=str)
def test_replaced(replacements: dict[sp.Expr, sp.Expr]) -> None:
    replacements = {old: sp.sympify(new) for old, new in replacements.items()}
    difference = replaced(matrix, replacements) - matrix.xreplace(replacements)
    assert difference.applyfunc(sp.simplify) == sp.zeros(3)


def test_equal_denominators_look_the_same() -> None:
    # after replacing x by x + 1, w (x + 1) - w is w x: otherwise the sum of the two fractions would stay
    fractions = sp.Matrix([[1 / (w * x - w + 1), 1 / (w * x + 1)]])
    shifted = replaced(fractions, {x: x + 1})
    assert shifted[0] == fractions[1]
    assert (shifted[0] - fractions[1]) == 0


def test_adjoint() -> None:
    expected = matrix.T.applyfunc(Dagger)
    assert adjoint(matrix) == expected
    assert (adjoint(adjoint(matrix)) - matrix).applyfunc(sp.simplify) == sp.zeros(3)


def test_every_part_is_visited_once() -> None:
    # as a tree this has 2^40 nodes, which would take days
    element: sp.Expr = x
    for i in range(1, 41):
        element = element * (element + i)
    large = sp.Matrix([[element]])
    assert not contains(large, frozenset([t]))
    assert adjoint(large)[0] is element
    assert replaced(large, {t: x})[0] is element
    other = replaced(large, {x: y})
    assert contains(other, frozenset([y])) and not contains(other, frozenset([x]))
    assert part_contains.cache_info().currsize < 1000


def test_nothing_is_kept_after_a_solve() -> None:
    g = RDSymbol("g", order=1, positive=True)
    H = sp.Matrix([[w, g], [g, -w]])
    EffectiveFrame(H, verbose=False).solve(max_order=2, method="FD")
    assert part_contains.cache_info().currsize == part_replaced.cache_info().currsize == 0
