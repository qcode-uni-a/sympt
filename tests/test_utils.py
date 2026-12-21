"""The type dispatch in utils.py (multimethod): every registered type reaches its function."""

import pytest
import sympy as sp

from sympt import BosonOp, Dagger, RDSymbol
from sympt.utils import get_count_boson, get_order, group_by_order


@pytest.fixture
def symbols():
    x0 = RDSymbol("x0", order=0, real=True)
    g = RDSymbol("g", order=1, real=True)
    a = BosonOp("a")
    return x0, g, a


@pytest.mark.parametrize(
    "number", [2, 2.5, 1j, sp.Integer(3), sp.Float(1.5), sp.I, sp.S.One, sp.Rational(1, 3), sp.S.Half, sp.pi]
)
def test_numbers_have_order_zero(number):
    assert get_order(number) == (0, ("other", None))


def test_order_of_symbols_and_powers(symbols):
    x0, g, a = symbols
    assert get_order(g)[0] == 1
    assert get_order(x0)[0] == 0
    assert get_order(g**3)[0] == 3
    assert get_order(sp.conjugate(g))[0] == 1


def test_functions_of_a_perturbation(symbols):
    # sin(g) starts at g, cos(g) and exp(g) at 1
    x0, g, a = symbols
    assert get_order(sp.sin(g))[0] == 1
    assert get_order(sp.cos(g))[0] == 0
    assert get_order(sp.exp(g))[0] == 0


def test_bosons(symbols):
    x0, g, a = symbols
    ad = Dagger(a)
    assert get_order(a)[1][0] == "infinite"
    assert get_count_boson(a) == -1
    assert get_count_boson(ad) == 1
    assert get_count_boson(ad**2) == 2
    for trivial in (2, sp.S.Half, sp.pi, x0, sp.exp(x0)):
        assert get_count_boson(trivial) == 0


def test_group_by_order_expression(symbols):
    x0, g, a = symbols
    grouped = group_by_order(x0 + g + g**2 * x0)
    assert sorted(grouped) == [0, 1, 2]


@pytest.mark.parametrize("matrix_type", [sp.Matrix, sp.ImmutableDenseMatrix])
def test_group_by_order_matrix(symbols, matrix_type):
    # an ImmutableDenseMatrix is also an Expr: it must still go to the matrix version,
    # which records each element's position as a projector
    x0, g, a = symbols
    grouped = group_by_order(matrix_type([[x0, g], [0, g**2]]))
    assert sorted(grouped) == [0, 1, 2]
    assert grouped[1][0]["other"][-1] == sp.Matrix([[0, 1], [0, 0]])
