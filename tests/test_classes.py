import copy
import pickle
from typing import Any

import pytest
from numpy import all as np_all
from numpy import array as np_array
from numpy import ndarray
from sympy import Expr, I, Matrix, Rational, S, cos, exp, eye, kronecker_product, latex, sin, sqrt, symbols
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
    group_by_operators,
    group_by_order,
    t,
)
from sympt.classes import as_subspaces, derivative, get_matrix, substitute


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
    assert all(isinstance(attribute, ndarray) for attribute in (group.inf, group.delta, group.Ns))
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


# ---- Blocks and masks --------------------------------------------------------------------------------------------------

spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
a, b = BosonOp("a"), BosonOp("b")
ad, bd = Dagger(a), Dagger(b)
N, M = ad * a, bd * b
x = RDSymbol("x_cls", order=0, real=True)


def one_mode(fn: Matrix, inf: Expr, delta: int, time_dependent: bool | None = None) -> Any:
    """A MulGroup with one mode."""
    return MulGroup(fn, np_array([inf], dtype=object), np_array([delta]), np_array([N]), time_dependent)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({}, "cannot be both None"),
        ({"fin": "sx"}, "fin must be"),
        ({"fin": Matrix([[0, 2], [2, 0]])}, "only 0"),
        ({"fin": sx * a}, "must not contain infinite parts"),
        ({"fin": x * eye(1)[0]}, "exactly one subspace"),
        ({"fin": sx, "inf": a + ad}, "inf must be a Mul"),
        ({"fin": sx, "inf": x * a}, "only BosonOp"),
        ({"fin": sz}, "fully diagonal"),
        ({"fin": sz, "inf": ad * a}, "fully diagonal"),
    ],
)
def test_block_errors(arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        Block(**arguments)


def test_block_attributes() -> None:
    block = Block(fin=sx + sy, inf=ad**2 * b)
    assert block.fin.tolist() == [[False, True], [True, False]]
    assert block.fin_not.tolist() == [[True, False], [False, True]]
    assert block.deltas == {N: 2, M: -1}
    assert block.subspaces == ["sigma"]
    conjugate = block.hermitian()
    assert conjugate.deltas == {N: -2, M: 1} and conjugate.inf == Dagger(ad**2 * b)
    assert Block(fin=sx).hermitian().inf is None
    # only bosons: one element
    assert Block(inf=a).fin.tolist() == [[True]]
    # the deltas in the order of the Hamiltonian's modes
    block.add_structure({M: 0, N: 1})
    assert list(block.new_deltas) == [-1, 2]
    assert block.fin == Matrix([[0, 1], [1, 0]])


def test_block_has_diagonal() -> None:
    block = Block(fin=sx)
    assert block.has_diagonal() is False
    block.fin = np_array([[True, False], [False, False]])
    assert block.has_diagonal() is True


def test_adding_blocks() -> None:
    upper, lower = Block(fin=np_array([[0, 1], [0, 0]]), inf=a), Block(fin=np_array([[0, 0], [1, 0]]), inf=a)
    both = upper + lower
    assert isinstance(both, Block) and both.fin.tolist() == [[False, True], [True, False]]
    blocks = both + Block(inf=ad, fin=sx.matrix)
    assert isinstance(blocks, Blocks) and len(blocks.expr) == 2
    assert upper + 0 is upper and blocks + 0 is blocks
    assert sum([upper, lower]).fin.tolist() == both.fin.tolist()  # ty: ignore[no-matching-overload]
    merged = upper + blocks
    assert isinstance(merged, Blocks) and len(merged.expr) == 2  # merged with the block of the same operator
    assert [block.inf for block in blocks.hermitian().expr] == [ad, a]
    for left in (upper, blocks):
        with pytest.raises(ValueError, match="Must be Block or Blocks"):
            left + 1  # ty: ignore[unsupported-operator]
    with pytest.raises(ValueError, match="cannot be multiplied"):
        upper * 2
    tau = RDBasis("tau", dim=2)
    with pytest.raises(ValueError, match="Subspaces are different"):
        Block(fin=sx) + Block(fin=tau.basis[1])


def test_masks_split_an_expression() -> None:
    full = Matrix([[x, 1], [2, 3]])
    mask = Blocks(np_array([Block(fin=sx, inf=a), Block(fin=s0 + sx, inf=ad)]))
    mask.add_structure({N: 0})
    # one term: the elements inside the block with its operator, and the others
    inside, outside = mask.apply_mask(one_mode(full, a, -1))
    assert inside.expr[0].fn == Matrix([[0, 1], [2, 0]]) and outside.expr[0].fn == Matrix([[x, 0], [0, 3]])
    # an operator without a block is outside
    inside, outside = mask.apply_mask(one_mode(full, a**2, -2))
    assert len(inside.expr) == 0 and outside.expr[0].fn == full
    # several terms
    inside, outside = mask.apply_mask(Expression([one_mode(full, a, -1), one_mode(full, ad, 1), one_mode(full, N, 0)]))
    assert [(g.inf[0], g.fn) for g in inside.expr] == [(a, Matrix([[0, 1], [2, 0]])), (ad, full)]
    assert [(g.inf[0], g.fn) for g in outside.expr] == [(a, Matrix([[x, 0], [0, 3]])), (N, full)]
    assert [len(part.expr) for part in mask.apply_mask(Expression())] == [0, 0]
    # a block by itself
    (block,) = Blocks(np_array([Block(fin=sx, inf=a)])).expr
    block.add_structure({N: 0})
    assert block.apply_mask(one_mode(full, a, -1))[0].expr[0].fn == Matrix([[0, 1], [2, 0]])


def test_blocks_that_were_not_merged_are_reported() -> None:
    mask = Blocks(np_array([Block(fin=sx, inf=a)]))
    mask.expr = np_array([Block(fin=sx, inf=a), Block(fin=sx, inf=a)])
    mask.add_structure({N: 0})
    group = one_mode(sx.matrix, a, -1)
    for expression in (group, Expression([group, group])):
        with pytest.raises(ValueError, match="Multiple blocks"):
            mask.apply_mask(expression)


# ---- Expression and MulGroup -------------------------------------------------------------------------------------------


def test_expression_arithmetic() -> None:
    one, two = one_mode(sx.matrix, a, -1), one_mode(sy.matrix, S.One, 0)
    expression = Expression([one, S.Zero, two])
    assert len(expression.expr) == 2  # zeros are dropped
    assert expression + 0 is expression and expression + S.Zero is expression
    assert [len((expression + other).expr) for other in (one, expression)] == [3, 4]
    assert len((expression - expression).simplify().expr) == 0
    assert [g.fn for g in (2 * expression).expr] == [2 * sx.matrix, 2 * sy.matrix]
    assert [g.fn for g in (-expression).expr] == [-sx.matrix, -sy.matrix]
    assert len((expression * expression).expr) == 4
    with pytest.raises(ValueError, match="Invalid type"):
        expression + 1


def test_expression_methods() -> None:
    w = RDSymbol("w_cls", order=0, positive=True)
    drive = exp(I * w * t)
    expression = Expression([one_mode(x * drive * eye(2), a, -1), one_mode(x * eye(2), S.One, 0)])
    assert expression.is_time_dependent
    assert [g.fn for g in expression.subs({x: 2}).expr] == [2 * drive * eye(2), 2 * eye(2)]
    assert [g.fn for g in expression.diff(t).expr] == [I * w * x * drive * eye(2)]
    assert len(expression.subs({t: 0}).diff(t).expr) == 0
    dagger = expression.dagger()
    assert [(g.fn, g.inf[0], g.delta[0]) for g in dagger.expr] == [
        (x * exp(-I * w * t) * eye(2), ad, 1),
        (x * eye(2), 1, 0),
    ]


def test_mulgroup_arithmetic() -> None:
    group = one_mode(x * eye(2), a, -1)
    assert (group + group).fn == 2 * x * eye(2)
    assert group - group == 0
    assert isinstance(group + one_mode(eye(2), ad, 1), Expression)
    assert len((group + Expression([group, group])).expr) == 3
    assert (3 * group).fn == (group * 3).fn == 3 * x * eye(2)
    assert MulGroup(0) == 0 and MulGroup(x, [0]) == 0  # zeros are no groups
    assert MulGroup(x).fn == Matrix([[x]])  # scalars are 1x1 matrices


def test_functions_of_N_shift_past_operators() -> None:
    # a f(N) = f(N + 1) a, and (f(N) a)^dagger = a^dagger f(N) = f(N - 1) a^dagger
    lower, function = one_mode(Matrix([[1]]), a, -1), one_mode(Matrix([[1 / (x + N)]]), S.One, 0)
    assert not lower.fn_has_bosons and function.fn_has_bosons
    product = lower * function
    assert product.fn[0] == 1 / (x + N + 1) and product.inf[0] == a and product.delta[0] == -1
    assert (function * lower).dagger().fn[0] == 1 / (x + N - 1)


@pytest.mark.parametrize(
    ("element", "periodic"),
    [
        (x, True),
        (cos(x * t), True),
        (sin(x * t + 1), True),
        (exp(I * x * t), True),
        (exp(-x * t), False),
        (x * t, False),
    ],
    ids=str,
)
def test_is_t_periodic(element: Expr, periodic: bool) -> None:
    assert one_mode(Matrix([[0, element], [0, 0]]), S.One, 0).is_t_periodic() is periodic


# ---- Bases and symbols -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3, 4])
def test_basis_matrices(dim: int) -> None:
    # orthogonal, Hermitian, and tr(B^2) = 2 except for the identity
    basis = RDBasis("lambda", dim)
    matrices = basis.get_gell_mann()
    assert len(matrices) == dim**2 and matrices[0] == eye(dim)
    for i, left in enumerate(matrices):
        assert left == left.H
        for j, right in enumerate(matrices):
            assert (left * right).trace() == (0 if i != j else dim if i == 0 else 2)
    units = basis.get_projector_matrices()
    assert [unit[i // dim, i % dim] for i, unit in enumerate(units)] == [1] * dim**2
    assert sum(units, sp_zeros(dim)) == Matrix.ones(dim, dim)


@pytest.mark.parametrize(
    "basis",
    [
        RDBasis("lambda", 4),
        RDBasis("P", 4, projector_form=True),
        RDCompositeBasis([spin, RDBasis("tau", 2)]),
        RDCompositeBasis([spin, RDBasis("P_3", 3, projector_form=True), RDBasis("tau", 2)]),
    ],
    ids=repr,
)
def test_projecting_and_back(basis: RDBasis | RDCompositeBasis) -> None:
    dim = basis.dim
    matrix = Matrix(dim, dim, lambda i, j: symbols(f"m_{i}_{j}"))
    coefficients = group_by_operators(basis.project(matrix))
    assert len(coefficients) == dim**2
    back = sum(
        (coefficients[op] * Matrix(op_matrix) for op, op_matrix in zip(basis.basis, basis.basis_matrices)),
        sp_zeros(dim),
    )
    assert (back - matrix).expand() == sp_zeros(dim)


def test_basis_errors() -> None:
    with pytest.raises(ValueError, match="Dimension must be provided"):
        RDBasis("sigma")
    with pytest.raises(ValueError, match="wrong shape"):
        spin._project(eye(3))
    assert spin._project(eye(2)) == 1  # the identity doesn't show up as an operator


def test_get_matrix() -> None:
    tau = RDBasis("tau", dim=2)
    assert get_matrix([sx, sy], [spin]) == sx.matrix * sy.matrix
    assert get_matrix([sx**2, sz], [spin]) == sz.matrix
    # one subspace after the other, with the identity where nothing acts
    assert get_matrix([tau.basis[1]], [spin, tau]) == kronecker_product(eye(2), sx.matrix)
    assert get_matrix([tau.basis[1], sz], [spin, tau]) == kronecker_product(sz.matrix, sx.matrix)
    with pytest.raises(KeyError):
        get_matrix([tau.basis[1]], [spin])


def test_as_subspaces() -> None:
    assert as_subspaces(None) is None
    assert as_subspaces(spin) == as_subspaces([spin]) == as_subspaces((spin,)) == [spin]
    assert as_subspaces("sigma") == ["sigma"]
    with pytest.raises(ValueError, match="must be an RDBasis"):
        as_subspaces([2])  # ty: ignore[no-matching-overload]


def test_symbol_errors() -> None:
    for name in ("t", "hbar"):
        with pytest.raises(ValueError, match="reserved name"):
            RDSymbol(name)
    with pytest.raises(ValueError, match="must be real"):
        RDSymbol("x", order=1j)  # ty: ignore[invalid-argument-type]


def test_printing() -> None:
    group = one_mode(x * eye(2), a, -1)
    assert str(sx) == "sigma_1" and latex(sx) == r"\sigma_{1}"
    assert sx.subspace == "sigma"
    assert str(group) == "Matrix([[x_cls, 0], [0, x_cls]]) * a"
    assert latex(group) == latex(x * eye(2)) + r"  \cdot {a}"
    assert str(Expression()) == "0" and Expression()._repr_latex_() == "$0$"
    assert str(Expression([group, group])) == f"{group} + {group}"
    assert Expression([group])._repr_latex_() == f"${latex(group)}$"
    matrix = latex(Matrix([[0, 1], [1, 0]]))
    assert Block(fin=sx)._repr_latex_() == f"${matrix}$"
    assert Block(fin=sx, inf=a)._repr_latex_() == rf"${matrix}  \cdot {{a}}$"
    assert Blocks()._repr_latex_() == "$0$"
    assert (Block(fin=sx) + Block(fin=sx, inf=a))._repr_latex_() == rf"${matrix} + {matrix}  \cdot {{a}}$"
