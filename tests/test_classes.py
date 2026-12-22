import copy
import pickle

import pytest
from numpy import all as np_all
from numpy import array as np_array
from numpy import ndarray
from sympy import Expr, I, Matrix, Rational, cos, exp, kronecker_product, sin, sqrt, symbols
from sympy import zeros as sp_zeros

from sympt import (
    Block,
    Blocks,
    BosonOp,
    Dagger,
    Expression,
    MulGroup,
    RDBasis,
    RDCompositeBasis,
    RDSymbol,
    get_perturbative_expression,
    group_by_order,
    t,
)
from sympt.classes import derivative, substitute


def test_RDSymbol() -> None:
    x = RDSymbol("x", real=True, order=2)
    assert x.name == "x"
    assert x.is_real
    assert x.order == 2

    z = RDSymbol("z", real=False, order=1)
    assert z.name == "z"
    assert z.order == 1
    assert not z.is_real
    assert list(group_by_order(z.conjugate()).keys())[0] == 1


def test_RDSymbol_order_is_part_of_the_symbol() -> None:
    # a second symbol with the same name and another order is a different symbol: it must not
    # change the first one, nor expressions built with it
    g1 = RDSymbol("g_same_name", order=1, real=True)
    expr = 3 * g1
    g2 = RDSymbol("g_same_name", order=2, real=True)
    assert g1 != g2
    assert g1.order == 1 and g2.order == 2
    assert list(group_by_order(expr)) == [1]
    assert list(group_by_order(g1 * g2)) == [3]
    # the same name, assumptions and order: the same symbol
    assert RDSymbol("g_same_name", order=1, real=True) is g1


def test_RDSymbol_copies_keep_the_order() -> None:
    g = RDSymbol("g_copied", order=2, real=True)
    for copied in (copy.copy(g), copy.deepcopy(g), pickle.loads(pickle.dumps(g))):
        assert copied == g
        assert copied.order == 2
    assert pickle.loads(pickle.dumps(t)) == t  # a reserved name


def test_RDBasis() -> None:
    Spin = RDBasis("sigma", 2)
    assert Spin.name == "sigma"

    s0, s1, s2, s3 = Spin.basis
    assert str(s0.name) == "sigma_0"
    assert str(s1.name) == "sigma_1"
    assert str(s2.name) == "sigma_2"
    assert str(s3.name) == "sigma_3"

    assert s0.matrix == Matrix([[1, 0], [0, 1]])
    assert s1.matrix == Matrix([[0, 1], [1, 0]])
    assert s2.matrix == Matrix([[0, -I], [I, 0]])
    assert s3.matrix == Matrix([[1, 0], [0, -1]])

    assert (Spin.project(Matrix([[1, 0], [0, 0]])) - Rational(1, 2) * (s0 + s3)).cancel() == 0
    assert (Spin.project(Matrix([[0, 1], [0, 0]])) - Rational(1, 2) * (s1 + I * s2)).cancel() == 0
    assert (Spin.project(Matrix([[0, 0], [1, 0]])) - Rational(1, 2) * (s1 - I * s2)).cancel() == 0
    assert (Spin.project(Matrix([[0, 0], [0, 1]])) - Rational(1, 2) * (s0 - s3)).cancel() == 0

    Projectors = RDBasis("P", 2, projector_form=True)
    P0, P1, P2, P3 = Projectors.basis

    assert str(P0.name) == "P_0"
    assert str(P1.name) == "P_1"
    assert str(P2.name) == "P_2"
    assert str(P3.name) == "P_3"

    assert P0.matrix == Matrix([[1, 0], [0, 0]])
    assert P1.matrix == Matrix([[0, 1], [0, 0]])
    assert P2.matrix == Matrix([[0, 0], [1, 0]])
    assert P3.matrix == Matrix([[0, 0], [0, 1]])

    assert (Projectors.project(Matrix([[1, 0], [0, 0]])) - P0).cancel() == 0
    assert (Projectors.project(Matrix([[0, 1], [0, 0]])) - P1).cancel() == 0
    assert (Projectors.project(Matrix([[0, 0], [1, 0]])) - P2).cancel() == 0
    assert (Projectors.project(Matrix([[0, 0], [0, 1]])) - P3).cancel() == 0


def test_RDCompositeBasis() -> None:
    Spin = RDBasis("sigma", 2)
    Projectors = RDBasis("P", 2, projector_form=True)
    Composite = RDCompositeBasis([Spin, Projectors])

    expr = kronecker_product(Spin.basis[0].matrix, Projectors.basis[0].matrix)
    assert (Composite.project(expr) - Projectors.basis[0]).cancel() == 0


def test_MulGroup() -> None:
    omega = RDSymbol("omega", real=True, order=0)
    a = BosonOp("a")
    ad = Dagger(a)

    omega_z = RDSymbol("omega_z", real=True, order=1)
    b = BosonOp("b")
    bd = Dagger(b)

    x = MulGroup(
        fn=omega * Matrix([[1, 0], [0, 1]]),
        inf=np_array([ad * a, 1]),
        delta=np_array([0, 0]),
        Ns=np_array([ad * a, bd * b]),
    )
    y = MulGroup(
        fn=omega_z * Matrix([[1, 0], [0, -1]]),
        inf=np_array([1, bd * b]),
        delta=np_array([0, 0]),
        Ns=np_array([ad * a, bd * b]),
    )

    multiplication = x * y
    assert (multiplication.fn - omega * omega_z * Matrix([[1, 0], [0, -1]])) == sp_zeros(2)
    assert np_all(multiplication.inf == [ad * a, bd * b])
    assert np_all(multiplication.delta == [0, 0])
    assert np_all(multiplication.Ns == [ad * a, bd * b])


def test_mulgroup_is_diagonal() -> None:
    # an off-diagonal group returned None instead of False
    assert MulGroup(Matrix([[1, 0], [0, 2]]), np_array([1]), np_array([0]), np_array([1])).is_diagonal() is True
    assert MulGroup(Matrix([[0, 1], [1, 0]]), np_array([1]), np_array([0]), np_array([1])).is_diagonal() is False


def test_block_sums_keep_their_subspaces() -> None:
    spin = RDBasis("sigma_mask", dim=2)
    s0, sx, sy, sz = spin.basis
    a = BosonOp("a_mask")
    b1 = Block(fin=sx, inf=a, subspaces=[spin])
    b2 = Block(fin=sx, inf=a**2, subspaces=[spin])
    b3 = Block(fin=sy, inf=a, subspaces=[spin])
    # stored as names, also for a block built from a matrix (it used to keep the RDBasis objects)
    assert Block(fin=sx.matrix, inf=a, subspaces=[spin]).subspaces == ["sigma_mask"]
    # a third block used to lose them
    assert (b1 + b2 + b3).subspaces == ["sigma_mask"]
    assert (b1 + (b2 + b3)).subspaces == ["sigma_mask"]
    tau = RDBasis("tau_mask", dim=2)
    other = Block(fin=tau.basis[1], inf=a, subspaces=[tau])
    with pytest.raises(ValueError, match="Subspaces are different"):
        (b1 + b2) + other


def test_mulgroup_times_expression() -> None:
    # term by term; it used to raise a TypeError
    x = RDSymbol("x_mul", order=0, real=True)
    one = MulGroup(Matrix([[x]]), np_array([1]), np_array([0]), np_array([1]))
    two = MulGroup(Matrix([[2]]), np_array([1]), np_array([0]), np_array([1]))
    product = one * Expression(np_array([two, two], dtype=object))
    assert isinstance(product, Expression)
    assert [term.fn for term in product.expr] == [Matrix([[2 * x]])] * 2


def test_project_checks_the_shape() -> None:
    # a 1x1 matrix used to broadcast silently (giving sigma_0 + sigma_1)
    spin = RDBasis("sigma_shape", dim=2)
    composite = RDCompositeBasis([spin, RDBasis("tau_shape", dim=2)])
    for basis, dim in ((spin, 2), (composite, 4)):
        with pytest.raises(ValueError, match="wrong shape"):
            basis.project(Matrix([[1]]))
        assert basis.project(Matrix.eye(dim)) != 0


def test_substitute_is_subs() -> None:
    x, y, z = symbols("x y z")
    matrix = Matrix([[x * y + z, x**2], [y / z, 1]])
    for substitutions in ({x: 2, y: 3.5, z: Rational(1, 3)}, {x: y, y: 2}, {x * y: z}, {}):
        assert substitute(matrix, substitutions) == matrix.subs(substitutions)


def test_derivative_is_diff() -> None:
    # the same expression, not only an equal one: the results keep their form
    w, x = RDSymbol("w_diff", order=1, positive=True), RDSymbol("x_diff", order=0, real=True)
    a = BosonOp("a")
    N = Dagger(a) * a
    drive = x * exp(I * w * t) / 2 + x * exp(-I * w * t) / (2 * (w + N))
    nested = 3 * (drive * (drive + x) ** 2 + w * drive) * drive / (w + x)
    fn = Matrix([[drive, nested], [x**2 + w, t * cos(w * t) + sqrt(2 + sin(t)) + t**2]])
    assert derivative(fn, t) == fn.diff(t)
    assert derivative(fn, x) == fn.diff(x)


def test_attributes_have_their_documented_types() -> None:
    # MulGroup kept lists as lists, the dimension was a sympy Integer, and no blocks gave a Blocks object
    group = MulGroup(Matrix([[1, 0], [0, 2]]), [1], [0])
    assert isinstance(group.inf, ndarray) and isinstance(group.delta, ndarray)
    assert type(RDCompositeBasis([RDBasis("s_types", 2), RDBasis("t_types", 3)]).dim) is int
    assert isinstance(Blocks().simplify_blocks(), ndarray)


def test_terms_of_an_order_are_merged() -> None:
    # they are merged once per order, not after every term
    g, x, y = RDSymbol("g_terms", order=1), RDSymbol("x_terms", order=0), RDSymbol("y_terms", order=0)
    H = Matrix([[x + y, g * x + g * y + g**2], [g * x, x * y + g**2]])
    orders = get_perturbative_expression(H, {})
    assert {order: len(expression.expr) for order, expression in orders.items()} == {0: 1, 1: 1, 2: 1}
    assert sum((expression.expr[0].fn for expression in orders.values()), sp_zeros(2)) == H


def test_simplify_adds_up_equal_groups() -> None:
    x, y = RDSymbol("x_sum", order=0), RDSymbol("y_sum", order=0)
    a = BosonOp("a")
    N = np_array([Dagger(a) * a])

    def group(fn: Expr, inf: Expr, delta: int) -> MulGroup:
        return MulGroup(Matrix([[fn, 1]]), np_array([inf]), np_array([delta]), N)

    groups = [group(x, a, -1), group(y, a, -1), group(-x, a, -1), group(y, Dagger(a), 1)]
    result = Expression(np_array(groups)).simplify(return_dict=True)
    assert result == {((a,), (-1,)): Matrix([[y, 3]]), ((Dagger(a),), (1,)): Matrix([[y, 1]])}
