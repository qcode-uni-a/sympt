"""The type hints as a user's editor or type checker sees them.

`ty check` compares every `assert_type` with the type it derives from the hints (CI runs it); pytest runs the same code
and checks that the values really are of these types.
"""

from typing import Any, assert_type

import sympy as sp

from sympt import Block, BosonOp, Dagger, EffectiveFrame, Expression, RDBasis, RDSymbol, group_by_operators
from sympt.utils import get_perturbative_expression


def test_results_have_the_type_of_their_form() -> None:
    omega, Omega = RDSymbol("omega", order=0, positive=True), RDSymbol("Omega", order=0, positive=True)
    g = RDSymbol("g", order=1, real=True)
    spin, a = RDBasis("sigma", dim=2), BosonOp("a")
    _, sx, _, sz = spin.basis
    H0 = omega * Dagger(a) * a + Omega / 2 * sz
    frame = EffectiveFrame(H0, g * sx * (a + Dagger(a)), subspaces=spin, verbose=False)

    # solve gives the frame back, so that the methods can be chained
    assert_type(frame.solve(max_order=2, method="SW"), EffectiveFrame)

    default = frame.get_H()
    assert_type(default, sp.Expr | sp.ImmutableDenseMatrix)
    assert isinstance(default, sp.Expr)
    operator = frame.get_H("operator")
    assert_type(operator, sp.Expr)
    assert isinstance(operator, sp.Expr)
    matrix = frame.get_H(return_form="matrix")
    assert_type(matrix, sp.ImmutableDenseMatrix | Any)
    assert isinstance(matrix, sp.ImmutableDenseMatrix)
    by_bosons = frame.get_H("dict_matrix")
    assert_type(by_bosons, dict[Any, Any])
    assert isinstance(by_bosons[1], sp.Matrix)  # the terms without bosons
    assert all(isinstance(key, sp.Expr) for key in by_bosons)
    assert_type(frame.H_corrections, dict[int, Any])

    assert_type(frame.get_U("operator"), sp.Expr)
    assert_type(frame.get_S("operator", extract_ns=True), sp.Expr)
    assert_type(frame.rotate(sz, return_form="operator"), sp.Expr)
    assert_type(frame.project_bosons({a: 1}, return_form="operator"), sp.Expr)
    assert_type(frame.project_bosons(0), sp.Expr | sp.Matrix)
    projected = frame.project_bosons(0, return_form="matrix")
    assert_type(projected, sp.Matrix | Any)
    assert isinstance(projected, sp.Matrix)

    grouped = group_by_operators(operator)
    assert_type(grouped, dict[Any, sp.Expr])
    assert all(isinstance(coefficient, sp.Expr) for coefficient in grouped.values())


def test_input_types() -> None:
    g = RDSymbol("g", order=1, real=True)
    assert_type(g, RDSymbol)
    spin, a = RDBasis("sigma", dim=2), BosonOp("a")
    _, sx, _, sz = spin.basis
    assert_type(Block(fin=sx, inf=a).hermitian(), Block)
    by_order = get_perturbative_expression(g * sx + sz, {}, [spin])
    assert_type(by_order, dict[int, Expression])
    assert sorted(by_order) == [0, 1]
    # matrices, with or without subspaces, and numbers for symbols
    H, V = sp.Matrix([[1, 0], [0, -1]]), sp.Matrix([[0, g], [g, 0]])
    assert_type(EffectiveFrame(H, V, verbose=False).solve().get_H("matrix"), sp.ImmutableDenseMatrix | Any)
    EffectiveFrame(H, V, [spin], symbol_values={g: 0.1}, verbose=False).solve(max_order=2, method="fd")
