"""
Title: Solver for sympt package
Date: 8 January 2025
Authors:
- Giovanni Francesco Diotallevi
- Irving Leander Reascos Valencia

DOI: https://doi.org/10.48550/arXiv.2412.10240


Description:
------------
This module solves perturbative transformations of quantum systems: the Schrieffer-Wolff transformation (SW),
full diagonalization (FD) and arbitrary coupling elimination (ACE). The transformation is written as
U = 1 + sum_n (W_n + Eta_n), with W_n Hermitian and Eta_n anti-Hermitian, and the effective Hamiltonian is
U H U^dagger, computed order by order. If H is driven (depends on the time), so is U, and the effective Hamiltonian is
U H U^dagger + I*hbar * dU/dt * U^dagger.

Classes:
--------
1. EffectiveFrame: Sets up and solves the transformation for a Hamiltonian, and returns the effective
   Hamiltonian, U, S and rotated operators.

Functions:
----------
1. get_Eta: Computes the anti-Hermitian part Eta of U at one order, from the terms to eliminate.
2. w_uv_delta: Computes the energy denominator of one matrix element.
3. get_w_delta: Returns a cached function giving the matrix of energy denominators for a boson shift.
4. get_P_generator: Returns a cached function giving the terms of each order known from lower orders.
5. get_W_generator: Returns a cached function giving the Hermitian part W of U at each order.

Dependencies:
-------------
See `dependencies` in pyproject.toml.

- utils.py
- classes.py
"""

from __future__ import annotations

# Standard library imports
import re
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import copy
from functools import cached_property
from typing import Any, Literal, NoReturn, overload

from IPython.display import display

# Third-party imports
from numpy import any as np_any
from numpy import array as np_array
from numpy import eye as np_eye
from numpy import nan_to_num as np_nan_to_num
from numpy import ndarray as np_ndarray
from numpy import ndindex as np_ndindex
from numpy import nonzero as np_nonzero
from numpy import prod as np_prod
from numpy import sum as np_sum
from numpy import unravel_index as np_unravel_index
from numpy import vectorize as np_vectorize
from numpy import zeros as np_zeros
from sympy import Add as sp_Add
from sympy import (
    Dummy,
    Expr,
    Float,
    I,
    ImmutableDenseMatrix,
    Matrix,
    Mul,
    MutableDenseMatrix,
    Pow,
    Rational,
    S,
    Symbol,
    cos,
    exp,
    sin,
    sympify,
)
from sympy import Matrix as sp_Matrix
from sympy import Rational as sp_Rational
from sympy import eye as sp_eye
from sympy import factor as sp_factor
from sympy import factorial as sp_factorial
from sympy import nsimplify as sp_nsimplify
from sympy import simplify as sp_simplify
from sympy import sqrt as sp_sqrt
from sympy import zeros as sp_zeros
from sympy.matrices.dense import matrix_multiply_elementwise as sp_elementwise
from sympy.physics.quantum import Dagger
from sympy.physics.quantum.boson import BosonOp
from tqdm import tqdm

# Local imports
from sympt.classes import (
    Block,
    Blocks,
    Expression,
    MulGroup,
    RDBasis,
    RDCompositeBasis,
    RDOperator,
    as_subspaces,
    hbar,
    t,
)
from sympt.design import MANY, TOO_STRONG, Design, Solution, solutions_of
from sympt.display import (
    ROWS,
    Term,
    couplings_table,
    folded,
    formula,
    in_order,
    is_quick,
    math,
    page,
    plain_formula,
    readable,
    table,
    terms_table,
    whole_formula,
)
from sympt.eigenbasis import Eigenbasis
from sympt.explain import Paths, explanation
from sympt.fractions import cancel
from sympt.input_checks import (
    check_hermitian,
    refuse_unknown_operators,
    strongest_coupling,
    warn,
    warn_of_strong_coupling,
)
from sympt.logging_config import setup_logger
from sympt.number_form import (
    MODES,
    NumberGroup,
    for_existing_states,
    from_number_form,
    number_symbol,
    to_number_form,
    value_at,
)
from sympt.numerical import largest_errors, matrix_function, numerical_function, strongest_mixing
from sympt.plots import FramePlots
from sympt.shared_parts import forget_parts
from sympt.shorten import NotShortened, Shortener, current_shortener, shared_shortener
from sympt.sliders import has_ranges, with_sliders
from sympt.utils import (
    P,
    T,
    count_bosonic_subspaces,
    extract_frequencies,
    get_order,
    get_perturbative_expression,
    group_by_operators,
    memoized,
    separate_diagonal_off_diagonal,
)

logger = setup_logger(__name__)

# Sums with up to this number of parts are written as one fraction, in results with a non-diagonal H0.
SHORT = 200

# The attributes holding results converted from a solve: H, U and S (and their corrections) in each form. A new
# solve removes them all; S's are also kept apart by `extract_ns`.
CONVERTED_RESULT = re.compile(r"^(_EffectiveFrame__[HUS]_(operator|matrix|dict)_form\w*|[HUS]|[HUS]_corrections)$")


# The forms of a result (see `EffectiveFrame.get_H`). The matrix form is typed as a matrix `| Any`: it is a scalar for a
# 1x1 Hamiltonian without subspaces, which no one else should have to check for. The keys of a dict form are `Any`, so
# that the terms without bosons can be read with `[1]`.
type DictForm = Literal["dict", "dict_operator", "dict_matrix"]
type ReturnForm = Literal["operator", "matrix"] | DictForm
type Method = Literal["SW", "FD", "ACE", "sw", "fd", "ace"]


def progress[Item](items: Iterable[Item], desc: str, disable: bool = False) -> Iterable[Item]:
    """
    Shows a progress bar for work that takes longer than a second, and removes it when done.

    Parameters
    ----------
    items : iterable
        What is worked through.
    desc : str
        What is being done.
    disable : bool, optional
        If True, never shows the bar (default is False).

    Returns
    -------
    iterable
        The items.
    """
    return tqdm(items, desc=desc, disable=disable, leave=False, delay=1)


def raise_degenerate(i: Any, j: Any, Delta: np_ndarray) -> NoReturn:
    """
    Raises the error for a coupling that cannot be eliminated because its energy denominator is zero.

    Parameters
    ----------
    i, j : int
        The row and column of the coupling.
    Delta : ndarray
        The boson shift of the coupling.

    Raises
    ------
    ValueError
        Always.
    """
    raise ValueError(
        f"It is impossible to decouple the state with index {int(i)} from the state with index {int(j)} "
        f"(Delta {Delta}) because they are degenerate (see H0)."
    )


class Converted(Mapping[int, Expression]):
    """
    The orders of a result in the usual form, translated from the number form when they are read: a result that is
    already cached in the form asked for needs none of them.
    """

    def __init__(self, orders: Mapping[int, Expression], extract_ns: bool) -> None:
        self.orders = orders
        self.extract_ns = extract_ns

    def __getitem__(self, order: int) -> Expression:
        return from_number_form(self.orders[order], self.extract_ns)

    def __iter__(self) -> Iterator[int]:
        return iter(self.orders)

    def __len__(self) -> int:
        return len(self.orders)


def in_operators(matrix: Matrix, basis: RDCompositeBasis, eigenbasis: Eigenbasis | None = None) -> Expr:
    """
    Writes a matrix with the operators of a basis.

    Parameters
    ----------
    matrix : Matrix
        The matrix.
    basis : RDCompositeBasis
        The basis.
    eigenbasis : Eigenbasis, optional
        The states of the matrix, if they aren't those of the basis.

    Returns
    -------
    Expr
        The sum of the operators times their coefficients, each one reduced fraction.
    """
    if not all(element.is_commutative for element in matrix.todok().values()):
        # functions of number operators: products of them become part of the operators
        matrix = eigenbasis.matrix_back(matrix) if eigenbasis is not None else matrix
        return sp_Add(*[cancel(v) * k for k, v in group_by_operators(basis.project(matrix)).items()])
    return sp_Add(*[coefficient * operator for operator, coefficient in coefficients(matrix, basis, eigenbasis)])


def coefficients(
    matrix: Matrix, basis: RDCompositeBasis, eigenbasis: Eigenbasis | None = None
) -> list[tuple[Any, Expr]]:
    """
    Returns the operators of a basis and their coefficients in a matrix, whose elements commute.

    If the matrix is written with other states, each operator of these is a sum of a few operators of the basis.
    """
    if eigenbasis is not None:
        parts: dict[int, list[Expr]] = {}
        # with a symbol for each square root, which is much faster to simplify
        for m, (_, coefficient) in enumerate(coefficients(eigenbasis.shorten(matrix), basis)):
            if coefficient != 0:
                for n, factor in enumerate(
                    eigenbasis.operator_back(m, basis.basis_matrices[m], lambda M: coefficients(M, basis))
                ):
                    if factor != 0:
                        parts.setdefault(n, []).append(factor * coefficient)
        result = []
        for n in sorted(parts):
            total = sp_Add(*parts[n])
            # each part is a reduced fraction; a single one for a long sum takes too long
            if Shortener().cost(total) < SHORT:
                total = cancel(cancel(total).xreplace(eigenbasis.formulas))
            result.append((basis.basis[n], total.xreplace(eigenbasis.formulas)))
        return result
    norms = basis.basis_lin_alg_norm
    result = []
    for i, (operator, element) in enumerate(zip(basis.basis, basis.basis_matrices, strict=True)):
        # tr(B^dagger M) / tr(B^dagger B)
        products = [value.conjugate() * matrix[index] for index, value in sp_Matrix(element).todok().items()]
        result.append((operator, cancel(sp_Add(*products) / (norms if isinstance(norms, int) else norms[i]))))
    return result


def factored(expr: Expr) -> Expr:
    """Returns an expression as one reduced fraction with its factors, unless it has Floats, which can't be factored."""
    expr = cancel(expr)
    return expr if expr.has(Float) else sp_factor(expr)


def terms_of(element: Expr) -> Sequence[Any]:
    """
    Returns the terms of a matrix element when it is multiplied out.

    Unlike ``element.expand()`` it leaves the denominators as they are, which would get the exponentials of the
    numerators multiplied in.

    Parameters
    ----------
    element : Expr
        The element, with symbols for number operators.

    Returns
    -------
    sequence of Expr
        Terms that add up to the element.
    """
    try:
        return current_shortener().terms(element)
    except NotShortened:
        return sp_Add.make_args(element.expand())


def is_hidden_zero(element: Expr) -> bool:
    """
    Whether a matrix element is 0 although it doesn't look like it, such as ``w/(w - W) - W/(w - W) - 1``.

    Slow: only for deciding whether a coupling between degenerate states is one.

    Parameters
    ----------
    element : Expr
        The element, a function of number operators.

    Returns
    -------
    bool
        True if it simplifies to 0.
    """
    occupations = {}
    for a in {op if op.is_annihilation else Dagger(op) for op in element.atoms(BosonOp)}:
        occupations[Dagger(a) * a] = Dummy("n", integer=True, nonnegative=True)
    return sp_simplify(at_occupation(element, occupations)) == 0


def get_Eta(W_delta: Callable[..., Any], P_: Expression, correct_denominator: bool = False) -> Expression:
    """
    Computes the anti-Hermitian part Eta of the transformation at one order.

    Eta is chosen so that its commutator with the zeroth-order Hamiltonian cancels the terms to eliminate,
    ``[H0, Eta] = P_``: each matrix element of each MulGroup of `P_` is divided by its energy denominator.

    Parameters
    ----------
    W_delta : callable
        The function returned by `get_w_delta`: maps a boson shift (tuple of int) and the elements that are needed to
        the array of energy denominators.
    P_ : Expression
        The terms of this order to eliminate (the "to remove" part of P).
    correct_denominator : bool, optional
        If True, the time dependence of each term exp(I*E*t/hbar) is taken into account by adding E to its
        energy denominator, so that [H0, Eta] - I*hbar*dEta/dt = P_. The solver uses this for drives whose
        frequency is of zeroth order (default is False).

    Returns
    -------
    Expression
        The generator Eta for this order (an empty Expression if `P_` is empty).

    Raises
    ------
    ValueError
        Without `correct_denominator`: if the energy denominators of all non-zero elements of a MulGroup vanish.
        With it: if a diagonal element without boson shift would have to be eliminated, or if a corrected
        denominator is zero (degenerate states).
    """
    if not np_any(P_.expr):
        return Expression()

    Eta = Expression()

    for mul_group in P_.expr:
        Delta = mul_group.delta
        P_mat = MutableDenseMatrix(mul_group.fn)
        P_mat_non_zeros = np_nonzero(P_mat)

        D = W_delta(tuple(Delta), zip(*P_mat_non_zeros))
        changes = tuple((n, int(d)) for n, d in zip(mul_group.Ns, Delta) if n in MODES)

        if not correct_denominator:
            # every element to eliminate needs a nonzero energy denominator: dividing it by 1 instead would give a
            # wrong result without any warning
            for i, j in zip(*P_mat_non_zeros):
                if D[i, j] == 0:
                    if not is_hidden_zero(P_mat[i, j]):
                        raise_degenerate(i, j, Delta)
                    P_mat[i, j] = S.Zero
                D[i, j] = for_existing_states(D[i, j], changes)

            D[D == 0] = 1  # only where nothing is eliminated
            Eta = Eta + mul_group.with_fn(sp_elementwise(sp_Matrix(1 / D), P_mat))
            continue

        Eta_mat = sp_zeros(*P_mat.shape)

        for i, j in zip(*P_mat_non_zeros):
            if i == j and not np_any(Delta):
                raise ValueError("It is not possible to eliminate diagonal elements.")
            # the terms with the same frequency have the same energy denominator
            frequencies: dict[Any, list[Any]] = {}
            for term in terms_of(P_mat[i, j]):
                frequencies.setdefault(extract_frequencies(term), []).append(term)
            eliminated = []
            degenerate = S.Zero  # the terms that can't be eliminated: they have to add up to 0
            for frequency, terms in frequencies.items():
                # We assume that the argument for the exponential is in the form of exp(i/hbar Energy t)
                denominator = D[i, j] + (frequency * (-I * hbar)).cancel() if frequency != 0 else D[i, j]
                if denominator == 0:
                    degenerate += sp_Add(*terms)
                    continue
                eliminated.append(sp_Add(*terms) / for_existing_states(denominator, changes))
            if degenerate != 0 and not is_hidden_zero(degenerate):
                raise_degenerate(i, j, Delta)
            Eta_mat[i, j] = sp_Add(*eliminated)

        Eta = Eta + mul_group.with_fn(Eta_mat)

    return Eta


def drives_as_exponentials(expr: Any) -> Any:
    """
    Writes the sines and cosines of the time t as exponentials, the form the solver works with.

    Parameters
    ----------
    expr : Expr or Matrix
        The expression.

    Returns
    -------
    Expr or Matrix
        The expression; functions that don't depend on t stay as they are.
    """
    exponentials = {}
    for function in expr.atoms(sin, cos):
        if function.has(t):
            plus, minus = exp(I * function.args[0]), exp(-I * function.args[0])
            exponentials[function] = (plus - minus) / (2 * I) if isinstance(function, sin) else (plus + minus) / 2
    return expr.subs(exponentials)


def mode_of(number_operator: Expr) -> BosonOp:
    """
    Returns the annihilation operator of a mode's number operator ``Dagger(a) * a``.

    Parameters
    ----------
    number_operator : Mul
        The number operator.

    Returns
    -------
    BosonOp
        The annihilation operator.
    """
    return next(op for op in number_operator.atoms(BosonOp) if op.is_annihilation)


def order_hint(expression: Expression) -> str:
    """
    Explains how to give a coupling its perturbative order, naming the zeroth-order symbols of the terms.

    Parameters
    ----------
    expression : Expression
        The terms that should not be of order 0.

    Returns
    -------
    str
        The hint, for the end of an error message.
    """
    symbols = {symbol for group in expression.expr for symbol in group.fn.free_symbols} - {t, hbar}
    names = sorted(str(symbol) for symbol in symbols)
    if not names:
        return "Multiply couplings by a symbol with a perturbative order, such as RDSymbol('g', order=1)."
    return (
        f"A coupling needs a symbol with a perturbative order, such as RDSymbol({names[0]!r}, order=1). "
        f"Symbols of order 0 in these terms: {', '.join(names)}."
    )


def number_state_value(operator: Expr, n: Expr) -> Expr:
    """
    Computes ``<n| operator |n>`` for a product of the bosonic operators of one mode.

    Parameters
    ----------
    operator : Expr
        A product of (powers of) ``a`` and ``Dagger(a)``, or 1.
    n : Expr
        The number of bosons.

    Returns
    -------
    Expr
        The diagonal matrix element: 0 if the product changes the number of bosons.
    """
    value, m = S.One, n
    for factor in reversed(sympify(operator).as_ordered_factors()):
        base, power = factor.as_base_exp()
        if not isinstance(base, BosonOp):
            value *= factor
            continue
        for _ in range(int(power)):
            # a |m> = sqrt(m) |m - 1>, a^dagger |m> = sqrt(m + 1) |m + 1>
            value *= sp_sqrt(m if base.is_annihilation else m + 1)
            m += -1 if base.is_annihilation else 1
    return value if m == n else S.Zero


def at_occupation(fn: Any, occupations: Mapping[Expr, Any]) -> Any:
    """
    Evaluates a function of number operators for given numbers of bosons.

    Parameters
    ----------
    fn : Expr or Matrix
        The function of the number operators ``Dagger(a) * a``.
    occupations : dict
        The number of bosons for each number operator.

    Returns
    -------
    Expr or Matrix
        The function with each number operator replaced by its number.
    """
    if any(isinstance(power.base, BosonOp) for power in fn.atoms(Pow)):
        return fn.subs(occupations)
    # a^dagger and a only occur as the pair a^dagger a: a^dagger -> n and a -> 1 replaces it in one pass, which is far
    # faster than subs looking for the product (seconds instead of a fraction of one for large results)
    pairs = {}
    for N, n in occupations.items():
        a = mode_of(N)
        pairs[a], pairs[Dagger(a)] = S.One, n
    return fn.xreplace(pairs)


def exact(expr: Expr | complex) -> Expr:
    """
    Replaces the Floats of an energy denominator by rationals, as ``nsimplify`` does, but faster.

    An expression without Floats is returned as it is. A single Float becomes the fraction with a denominator up to
    1000 that has the same digits (0.333... gives 1/3), or else its exact decimal. ``nsimplify`` would search for a
    closed form first: about 20 ms per number, and it sometimes finds a meaningless one, such as 6.143 as a product
    of fractional powers of 2, 3, 5 and 7.

    Parameters
    ----------
    expr : Expr
        The expression.

    Returns
    -------
    Expr
        The expression without Floats.
    """
    expr = sympify(expr)
    if isinstance(expr, Float):
        decimal = Rational(str(expr))
        fraction = decimal.limit_denominator(1000)
        return fraction if str(Float(fraction, precision=expr._prec)) == str(expr) else decimal
    if not expr.has(Float) and (expr.free_symbols or expr.is_Rational):
        return expr
    return sp_nsimplify(expr)


def w_uv_delta(H0_expr: Expression, uu: int, vv: int, Delta: np_ndarray) -> Expr:
    """
    Computes the energy denominator of one matrix element, used to eliminate it.

    Parameters
    ----------
    H0_expr : Expression
        The zeroth-order Hamiltonian: diagonal, with its bosonic parts written as powers of number operators.
    uu : int
        The row index of the matrix element.
    vv : int
        The column index of the matrix element.
    Delta : ndarray
        The boson shift of the matrix element: the change of each boson number (MulGroup.delta).

    Returns
    -------
    Expr
        E_uu(N) - E_vv(N - Delta): the energy of state uu minus that of state vv, with the number operators N of
        the second one shifted by Delta.
    """
    E = S.Zero
    H0 = to_number_form(H0_expr)
    for group in H0.expr:
        E += exact(group.fn[uu, uu] - group.shifted([-int(d) for d in Delta])[vv, vv])
    operators = {n: Dagger(MODES[n]) * MODES[n] for group in H0.expr for n in group.Ns}
    result = E.expand().simplify()
    return result if any(isinstance(group, NumberGroup) for group in H0_expr.expr) else result.xreplace(operators)


def get_w_delta(H0_expr: Expression) -> Callable[..., np_ndarray]:
    """
    Returns a function giving the matrix of energy denominators for a boson shift.

    Parameters
    ----------
    H0_expr : Expression
        The zeroth-order Hamiltonian (see `w_uv_delta`).

    Returns
    -------
    callable
        A function `w_delta(shift, elements=None)` that takes the boson shift as a tuple of int and returns an object
        ndarray of the shape of the finite part, whose element [uu, vv] is `w_uv_delta(H0_expr, uu, vv, shift)`. The
        diagonal is left 0 when the shift is zero. With `elements`, only these are worked out, and the others are 0:
        most states aren't coupled, and need no energy denominator. Each one is only worked out once.
    """
    shape = H0_expr.expr[0].fn.shape
    gap = memoized(lambda shift, i, j: w_uv_delta(H0_expr, i, j, np_array(shift)))

    def w_delta(shift: tuple[Any, ...], elements: Iterable[tuple[int, int]] | None = None) -> np_ndarray:
        gaps = np_zeros(shape, dtype=object)
        for i, j in np_ndindex(shape) if elements is None else elements:
            if i != j or any(shift):
                gaps[i, j] = gap(shift, int(i), int(j))
        return gaps

    return w_delta


type Parts = tuple[Expression, Expression]  # the part to remove and the part to keep


def merged(expression: Expression) -> Expression:
    """Adds up the groups of an expression that belong together, without shortening them."""
    return expression.simplify(shorten=False)


def multiply_parts(left: Parts, right: Parts) -> Parts:
    """
    Returns the product of two operators that are split in a part to remove and a part to keep.

    The product of two parts of the same kind is to keep, that of two different kinds is to remove.
    """
    (left_R, left_K), (right_R, right_K) = left, right
    return merged(left_K * right_R + left_R * right_K), merged(left_K * right_K + left_R * right_R)


def commute_parts(H: Parts, X: Parts, sign: int) -> Parts:
    """
    Returns the commutator [H, X] of a Hermitian operator with one that is Hermitian (sign 1) or anti-Hermitian (sign -1).

    It needs only one product: X H = (H X)^dagger, up to the sign.
    """
    remove, keep = (merged(part - sign * part.dagger()) for part in multiply_parts(H, X))
    return remove, keep


def get_P_generator(
    Hs_memory: Mapping[int, Expression],
    Vs_memory: Mapping[int, Expression],
    Ws_memory: Mapping[int, Sequence[Expression]],
    Etas_memory: Mapping[int, Expression],
    Ps_memory: Mapping[int, Sequence[Expression]],
) -> memoized:
    """
    Returns a cached function giving, for each order, the terms of the rotated Hamiltonian known from lower orders.

    With U = 1 + sum_n (W_n + Eta_n), the order-n part of U H U^dagger is P_n - [H0, Eta_n], where P_n is fixed
    by the Hamiltonian and by W and Eta of lower orders. Every term is kept split in a part to remove and a part
    to keep: a product of two parts of the same kind is to keep, a product of two different kinds is to remove.

    The dictionaries are read when an order is requested, so the solver fills them order by order and they must
    hold every lower order by then.

    Parameters
    ----------
    Hs_memory : dict
        For each order, the part of the Hamiltonian to keep (Expression).
    Vs_memory : dict
        For each order, the part of the Hamiltonian to remove (Expression).
    Ws_memory : dict
        For each order, the Hermitian part W of U as a pair (to remove, to keep) of Expressions.
    Etas_memory : dict
        For each order, the anti-Hermitian part Eta of U (Expression, all of it to remove).
    Ps_memory : dict
        For each order, P as a pair (to remove, to keep) of Expressions.

    Returns
    -------
    memoized
        A function `P(order)` returning the pair (P_to_remove, P_to_keep) of Expressions for that order.
    """
    nothing = Expression()

    def H(i: int) -> Parts:
        return Vs_memory.get(i, nothing), Hs_memory.get(i, nothing)

    def commutators(order: int, X_of: Callable[[int], Parts], sign: int) -> Parts:
        """The terms of [H, X] of an order without those of H_0."""
        remove, keep = nothing, nothing
        for i, j in T(order, 2):
            if i in Hs_memory or i in Vs_memory:
                part_to_remove, part_to_keep = commute_parts(H(i), X_of(j), sign)
                remove, keep = remove + part_to_remove, keep + part_to_keep
        return merged(remove), merged(keep)

    @memoized
    def H_Eta(order: int) -> Parts:
        """[H, Eta] of an order, without [H_0, Eta_n]."""
        return commutators(order, lambda j: (Etas_memory[j], nothing), -1)

    @memoized
    def H_W_Eta(order: int) -> Parts:
        """[H, W + Eta] of a lower order, with all terms: [H_0, Eta_n] is the part of P_n that is removed."""
        W_to_remove, W_to_keep = Ws_memory[order]
        parts = [
            H_Eta(order),
            commutators(order, lambda j: (Ws_memory[j][0], Ws_memory[j][1]), 1),
            commute_parts(H(0), (W_to_remove, W_to_keep), 1),
            (Ps_memory[order][0], nothing),
        ]
        remove, keep = (sum((part[kind] for part in parts), nothing).simplify() for kind in (0, 1))
        return remove, keep

    def P_uu_vv_delta(order: int) -> Parts:
        # P_n = H_n - [H, Eta]_n - 1/2 sum_k ([H, W + Eta]_(n-k) (W_k - Eta_k) + its Hermitian conjugate): all that is
        # multiplied by the same last factor is added up before, so there is only one product for each k
        remove, keep = H_Eta(order)
        remove_k, keep_k = nothing, nothing
        for k in range(1, order):
            W_to_remove, W_to_keep = Ws_memory[k]
            factor = merged(W_to_remove - Etas_memory[k]), W_to_keep
            part_to_remove, part_to_keep = multiply_parts(H_W_Eta(order - k), factor)
            remove_k, keep_k = remove_k + part_to_remove, keep_k + part_to_keep
        remove_k, keep_k = merged(remove_k), merged(keep_k)

        half = sp_Rational(1, 2)
        return (
            Vs_memory.get(order, nothing) - (remove + merged(remove_k + remove_k.dagger()) * half),
            Hs_memory.get(order, nothing) - (keep + merged(keep_k + keep_k.dagger()) * half),
        )

    return memoized(P_uu_vv_delta)


def get_W_generator(Ws_memory: Mapping[int, Sequence[Expression]], Eta_memory: Mapping[int, Expression]) -> memoized:
    """
    Returns a cached function giving the Hermitian part W of the transformation at each order.

    Unitarity of U = 1 + sum_n (W_n + Eta_n) fixes W_n = -1/2 sum_{i+j=n} (W_i W_j - Eta_i Eta_j), with i, j >= 1.

    Parameters
    ----------
    Ws_memory : dict
        For each lower order, W as a pair (to remove, to keep) of Expressions.
    Eta_memory : dict
        For each lower order, the anti-Hermitian part Eta (Expression, all of it to remove).

    Returns
    -------
    memoized
        A function `get_W(order)` returning the pair (W_to_remove, W_to_keep) of Expressions for that order.
    """

    def get_W(order: int) -> Parts:
        # W_i W_j + W_j W_i and Eta_i Eta_j + Eta_j Eta_i are a product and its Hermitian conjugate, so only i <= j is
        # multiplied. (The cross terms W Eta cancel between U U^dagger = 1 and U^dagger U = 1.)
        remove, keep = Expression(), Expression()
        for i in range(1, order // 2 + 1):
            j = order - i
            nothing = (Expression(), Expression())
            W_i, W_j = Ws_memory.get(i, nothing), Ws_memory.get(j, nothing)
            to_remove, to_keep = multiply_parts((W_i[0], W_i[1]), (W_j[0], W_j[1]))
            to_keep = merged(to_keep - Eta_memory.get(i, Expression()) * Eta_memory.get(j, Expression()))
            if i != j:
                to_remove, to_keep = merged(to_remove + to_remove.dagger()), merged(to_keep + to_keep.dagger())
            remove, keep = remove + to_remove, keep + to_keep
        return remove * (-sp_Rational(1, 2)), keep * (-sp_Rational(1, 2))

    return memoized(get_W)


class EffectiveFrame:
    """
    The effective frame of a Hamiltonian, obtained with the Schrieffer-Wolff transformation (SW), full
    diagonalization (FD) or arbitrary coupling elimination (ACE).

    The transformation U is computed order by order, with the perturbative orders given by the `order` of the
    RDSymbols in the Hamiltonian; the effective Hamiltonian is U H U^dagger, plus I*hbar * dU/dt * U^dagger if H is driven
    (depends on the time).

    Attributes
    ----------
    H_input : Expr or Matrix
        The Hamiltonian H as given, with sines and cosines of the time t written as exponentials.
    V_input : Expr or Matrix or None
        The perturbation V as given (same rewriting), or None.
    subspaces : list of RDBasis or None
        The finite subspaces of the Hamiltonian.
    symbol_values : dict or None
        Values substituted for symbols before solving.
    verbose : bool
        Whether progress bars and info messages are shown.
    commutation_relations : dict
        The bosonic commutation relations used to normal-order the results (see `get_commutation_relations`).
    H, U, S : Expr, Matrix or dict
        The results of `get_H`, `get_U` and `get_S`, in the form last requested.
    H_corrections, U_corrections, S_corrections : dict
        The term of each order ({order: term}), in the same form.

    Methods
    -------
    solve(max_order=2, method="SW", mask=None, extract_ns=False):
        Computes the transformation and the effective Hamiltonian up to `max_order`.

    get_H(return_form=None):
        Returns the effective Hamiltonian.

    check(values=None, bosons=10):
        Compares the energies with exact ones.

    plot.matrix(values=None, bosons=4, axes=None):
        Draws the matrices of the Hamiltonian and of the effective one.

    plot.energies(symbol, grid, values=None, states=None, shifts=False, bosons=6, ax=None):
        Draws energies against a parameter, compared with exact ones.

    plot.levels(values=None, states=None, bosons=6, axes=None):
        Draws the levels, their shifts and the eliminated couplings.

    energy(state=None, order=None):
        Returns the energy of a state.

    interaction(x, y, order=None):
        Returns how two excitations shift each other: ZZ, dispersive shift, anharmonicity.

    project_bosons(n=0, order=None, return_form=None):
        Returns the effective Hamiltonian in a state with n bosons.

    lambdify(args, bosons=10, operator=None, modules="numpy"):
        Returns a fast numerical function for the matrix of the effective Hamiltonian.

    get_U(return_form=None):
        Returns the transformation U.

    get_S(return_form=None, extract_ns=False):
        Returns the generator S of U = exp(-S).

    rotate(expr, max_order=None, return_form=None, extract_ns=False):
        Transforms an operator into the effective frame, U expr U^dagger. For the effective Hamiltonian use `get_H`: if
        H is driven, it has an additional term.
    """

    # the results are worked out when they are first read, and removed by `solve`

    @cached_property
    def H(self) -> Any:
        return self.get_H()

    @cached_property
    def U(self) -> Any:
        return self.get_U()

    @cached_property
    def S(self) -> Any:
        return self.get_S()

    @cached_property
    def H_corrections(self) -> dict[int, Any]:
        self.get_H()
        return vars(self)["H_corrections"]

    @cached_property
    def U_corrections(self) -> dict[int, Any]:
        self.get_U()
        return vars(self)["U_corrections"]

    @cached_property
    def S_corrections(self) -> dict[int, Any]:
        self.get_S()
        return vars(self)["S_corrections"]

    def __init__(
        self,
        H: Expr | Matrix,
        V: Expr | Matrix | None = None,
        subspaces: RDBasis | Sequence[RDBasis] | None = None,
        symbol_values: Mapping[Any, Any] | None = None,
        verbose: bool = True,
    ) -> None:
        """
        Initializes the EffectiveFrame object.

        Parameters
        ----------
        H : Expr or Matrix
            The Hamiltonian, written with RDOperators of `subspaces`, bosonic operators (BosonOp) and RDSymbols,
            or as a sympy Matrix. For "SW", the part that stays (block-)diagonal;
            for "FD" and "ACE", it can be the whole Hamiltonian. Its zeroth order doesn't have to be diagonal in the finite
            subspaces, if there is a formula for its eigenstates: always for two states, and for numbers.
        V : Expr or Matrix, optional
            The perturbation, of the same type (and shape) as `H`. For "SW", the couplings to eliminate: no
            zeroth-order and no diagonal terms. For "FD" and "ACE" it is added to `H` (default is None).
        subspaces : RDBasis or list of RDBasis, optional
            The finite subspaces, in the order of the tensor product. Required if `H` contains RDOperators; for a
            matrix Hamiltonian, their dimensions must multiply to its size (default is None).
        symbol_values : dict, optional
            Values for symbols ({symbol: value}), substituted into each order of `H` and `V` in `solve`, after the
            perturbative orders have been determined (default is None).
        verbose : bool, optional
            If True, shows a progress bar while something takes longer than a second, and says when an input is
            used differently than one might expect, such as a mask that is ignored. If False, shows neither;
            warnings and errors are always shown (default is True).

        Raises
        ------
        ValueError
            If `H` contains RDOperators but `subspaces` is not given, if `subspaces` contains something else than
            RDBasis objects, if `H` is a matrix and `V` is not a matrix or has a different shape, or if `H` or `V`
            contains operators that SymPT doesn't know, such as sympy's FermionOp or SigmaX.
        """
        if isinstance(H, ImmutableDenseMatrix):
            H = sp_Matrix(H)
        if isinstance(V, ImmutableDenseMatrix):
            V = sp_Matrix(V)

        for operator in (H, V):
            if operator is not None:
                refuse_unknown_operators(operator)

        self.H_input = drives_as_exponentials(H)
        self.V_input = drives_as_exponentials(V) if V is not None else None

        self.symbol_values = symbol_values

        self.subspaces = as_subspaces(subspaces)
        self.__solved: tuple[str, int] | None = None  # (method, max_order) of the last solve
        self.__return_form: Literal["operator", "matrix"] = "operator"
        self.__structure = count_bosonic_subspaces(self.H_input)
        self.commutation_relations = self.get_commutation_relations()

        self.verbose = verbose

        self.formatter()

    def __repr__(self) -> str:
        """A one-line summary: the subspaces, the bosonic modes, and what was solved."""
        finite = ", ".join(f"{s.name} (dim {s.dim})" for s in self.subspaces or []) or "none"
        bosons = ", ".join(str(mode_of(N).name) for N in self.__structure) or "none"
        solved = "not solved yet" if self.__solved is None else "solved with {} to order {}".format(*self.__solved)
        return f"<EffectiveFrame: subspaces {finite}; bosons {bosons}; {solved}>"

    def _repr_html_(self) -> str:
        """What a notebook shows: the system, the Hamiltonian and, once solved, the effective one, term by term."""
        modes = [mode_of(N) for N in self.__structure]
        rows = [[math(a), "bosonic mode", f"{math(a)}, {math(Dagger(a))}"] for a in modes]
        for subspace in self.subspaces or []:
            operators = ", ".join(math(op) for op in subspace.basis[1:4]) + (", …" if len(subspace.basis) > 4 else "")
            rows.append([math(Symbol(str(subspace.name))), f"{subspace.dim} states", operators])
        counts = [(len(modes), "mode"), (len(self.subspaces or []), "finite subspace")]
        system = ", ".join(f"{n} {name}{'s' if n > 1 else ''}" for n, name in counts if n)
        parts = [folded("System", table(["Name", "Kind", "Operators"], rows), system)] if rows else []

        given = {"H": self.H_input, "V": self.V_input}
        formulas = "".join(
            f"<p>{math(Symbol(k))} = {formula(readable(H))}</p>" for k, H in given.items() if H is not None
        )
        parts.append(folded("Hamiltonian", formulas, "as given", is_open=self.__solved is None))

        state, plain = "not solved yet", repr(self)
        if self.__solved is not None:
            state = f"solved with {self.__solved[0]} to order {self.__solved[1]}"
            if self.__eigenbasis is not None:
                energies = self.__Hs[0].expr[0].fn.xreplace(dict.fromkeys(MODES, S.Zero)).diagonal()
                dims = [subspace.dim for subspace in self.subspaces or []] or [len(energies)]
                rows = [["".join(map(str, n)), math(E)] for n, E in zip(np_ndindex(*dims), energies[:ROWS])]
                intro = '<p class="soft">The unperturbed Hamiltonian isn\'t diagonal. Energies and couplings are those of its eigenstates.</p>'
                parts.append(folded("Unperturbed states", intro + table(["State", "Energy"], rows), "eigenstates"))
            terms, too_long = self.__terms()
            if not too_long:
                plain += plain_formula(r"H_\mathrm{eff}", terms)
            content = whole_formula(r"H_{\mathrm{eff}}", terms, not too_long) + (
                terms_table(terms) if len(terms) > 1 else ""
            )
            if too_long:
                missing = ", ".join(map(str, too_long))
                content += f'<p class="soft">Too long to show here: order {missing}. <code>get_H</code> returns the result.</p>'
            used = {symbol for orders in terms.values() for part in orders.values() for symbol in part.free_symbols}
            for a in modes:
                if (number := Symbol(f"N_{{{a.name}}}", real=True)) in used:
                    content += f'<p class="soft">{math(number)} = {math(Dagger(a) * a)}</p>'
            count = f"{len(terms)} term{'s' if len(terms) != 1 else ''}"
            parts.append(folded("<b>Effective Hamiltonian</b>", content, count, is_open=True))
            couplings = [] if self.__do_time_dependent else self.__eliminated_couplings()
            if couplings:
                parts.append(folded("Eliminated couplings", couplings_table(couplings), "lowest order"))
        title = f'<div><b>EffectiveFrame</b> <span class="soft">· {state}</span></div>'
        return page(title + "".join(parts), plain)

    def __terms(self) -> tuple[dict[Term, dict[int, Any]], list[int]]:
        """
        Returns the terms of the effective Hamiltonian with their coefficient for each order, and the orders that are too
        long for it: showing a frame must not take long. A symbol N_a stands for the number operator of a mode a.
        """
        numbers = {N: Symbol(f"N_{{{mode_of(N).name}}}", real=True) for N in self.__structure}
        basis = RDCompositeBasis(self.subspaces) if self.subspaces else None
        matrices = zip(basis.basis, basis.basis_matrices, strict=True) if basis is not None else []
        diagonal = {S.One, *(operator for operator, matrix in matrices if sp_Matrix(matrix).is_diagonal())}
        terms: dict[Term, dict[int, Any]] = {}
        too_long: list[int] = []
        for order, expression in self.__Hs_final.items():
            if not is_quick(group.fn for group in expression.expr):
                too_long.append(order)
                continue
            groups = [
                (at_occupation(group.fn, numbers) if numbers else group.fn, Mul(*group.inf))
                for group in from_number_form(expression).expr
            ]
            if not is_quick(fn for fn, _ in groups):
                too_long.append(order)
                continue
            for fn, bosonic in groups:
                if basis is not None:
                    parts = coefficients(fn, basis, self.__eigenbasis)
                else:
                    fn = self.__eigenbasis.matrix_back(fn) if self.__eigenbasis is not None else fn
                    parts = [(S.One, fn[0] if fn.shape == (1, 1) else fn)]
                for operator, part in parts:
                    if part != 0:
                        term = Term(sympify(operator), bosonic, operator in diagonal)
                        terms.setdefault(term, {})[order] = (
                            part if isinstance(part, sp_Matrix) else readable(factored(part))
                        )
        return in_order(terms), too_long

    def __eliminated_couplings(self) -> list[tuple[str, Expr, Expr]]:
        """Returns the states, the coupling and the energy gap of each coupling of the lowest order that was eliminated."""
        order = min((k for k, V in self.__Vs.items() if k > 0 and len(V.expr)), default=None)
        if order is None:
            return []
        numbers = {N: Symbol(f"N_{{{mode_of(N).name}}}", real=True) for N in self.__structure}
        symbols = {number_symbol(N): symbol for N, symbol in numbers.items()}
        gaps = get_w_delta(self.__Hs[0])
        dims = [subspace.dim for subspace in self.subspaces or []]

        def name(index: int) -> str:
            # one number for each subspace, such as 01 for two spins
            return "".join(map(str, np_unravel_index(index, dims))) if len(dims) > 1 else str(index)

        result = []
        for group in merged(self.__Vs[order]).expr:
            change = [int(d) for d in group.delta]
            first = next((d for d in change if d), 0)
            for (i, j), element in group.fn.todok().items():
                if first < 0 or (first == 0 and i >= j):
                    continue  # the Hermitian conjugate of another one
                states = f"{name(j)} → {name(i)}" if group.fn.rows > 1 else ""
                bosons = Term(S.One, Mul(*group.inf), True).description() if first else ""
                gap = gaps(tuple(group.delta))[i, j].xreplace(symbols)
                result.append(
                    (", ".join(filter(None, [states, bosons])), element.xreplace(symbols) * Mul(*group.inf), gap)
                )
        return result

    def _info(self, message: str) -> None:
        """
        Logs an information message if this frame is verbose. (Each frame decides for itself: setting the shared
        logger's level for a quiet frame used to silence every later frame too.)

        Parameters
        ----------
        message : str
            The message.
        """
        if self.verbose:
            logger.info(message)

    def __orders_of(self, expr: Expr | Matrix) -> dict[int, Expression]:
        """
        Splits an operator into its perturbative orders, in the form the solver works with (see `number_form`).

        Parameters
        ----------
        expr : Expr or Matrix
            The operator, written like the Hamiltonian.

        Returns
        -------
        dict
            The orders, {order: Expression}.
        """
        orders = get_perturbative_expression(expr, self.__structure, self.subspaces)
        return {order: to_number_form(expression) for order, expression in orders.items()}

    def __check_solved(self) -> int:
        """
        Checks that there is a result to read.

        Returns
        -------
        int
            The order solved for.

        Raises
        ------
        AttributeError
            If `solve` has not been run, or stopped with an error.
        """
        if self.__solved is None:
            raise AttributeError("The Hamiltonian has not been solved yet. Please run the `solve` method first.")
        return self.__solved[1]

    def get_commutation_relations(self) -> dict[Expr, Expr]:
        """
        Returns the bosonic commutation relations of the Hamiltonian's bosonic modes.

        Returns
        -------
        dict
            {a*Dagger(a): Dagger(a)*a + 1} for each bosonic mode a in `H`, used to normal-order expressions; empty
            without bosons. Once computed, the stored `commutation_relations` attribute is returned.
        """
        if hasattr(self, "commutation_relations"):
            return self.commutation_relations
        Ns = np_array(list(self.__structure.keys()))
        if Ns.shape[0] == 0:
            return {}
        keys = np_vectorize(lambda x: Mul(*(x.as_ordered_factors()[::-1])))(Ns)  # a*ad

        # Compute the commutation relations for the bosonic subspaces (a*ad = ad * a + 1)
        commutation_relations = dict(zip(keys, Ns + 1)) if self.__structure != {} else {}
        return commutation_relations

    def formatter(self) -> None:
        """
        Checks that `H`, `V` and `subspaces` fit together and sets the default return form.

        The default return form is "matrix" for a matrix Hamiltonian without subspaces, "operator" otherwise.

        Raises
        ------
        ValueError
            If `H` contains RDOperators but `subspaces` is not given, or if `H` is a matrix and `V` is not a matrix
            or has a different shape.
        """
        if self.H_input.has(RDOperator) and self.subspaces is None:
            raise ValueError("Subspaces must be provided when the Hamiltonian contains RDOperator objects.")

        if isinstance(self.H_input, Matrix):
            if self.V_input is not None and not isinstance(self.V_input, Matrix):
                raise ValueError("The type of V and H must be the same.")

            if self.V_input is not None and self.H_input.shape != self.V_input.shape:
                raise ValueError("The shapes of V and H must be the same.")

            if self.subspaces is None:
                self.__return_form = "matrix"
                return

            total_dim = Mul(*[subspace.dim for subspace in self.subspaces])
            if total_dim != self.H_input.shape[0]:
                raise ValueError(
                    f"The dimension of the finite subspaces {total_dim} must be the same as the Hamiltonian's "
                    f"{self.H_input.shape[0]}."
                )

    def __checks_and_prepare_solver(
        self, method: str, mask: Block | Blocks | None, max_order: int = 2
    ) -> tuple[Expression, Callable[[int], Sequence[Expression]]]:
        """
        Checks the input for `method` and `mask`, and prepares the solver.

        Expands H (and V) in perturbative orders, splits each order into the parts to remove and to keep, checks
        the zeroth order and the time dependence, substitutes `symbol_values` and resets the per-order memories.

        Returns
        -------
        H0_expr : Expression
            The zeroth-order Hamiltonian, with its bosonic parts written with number operators.
        B_P : callable
            `B_P(order)` splits P of that order into (to remove, to keep) according to the method.
        """
        method = method.upper()
        if method not in ["SW", "FD", "ACE"]:
            raise ValueError("Invalid method. Please choose one of the following: SW, FD, ACE.")

        self.__H_old: Any = copy(self.H_input)
        self.__V_old: Any = copy(self.V_input)

        # Check if the perturbative interaction is provided
        if method == "SW":
            if self.V_input is None:
                # Raise an error if the perturbative interaction is not provided
                raise ValueError(
                    "The perturbative interaction must be provided for the regular Schrieffer-Wolff transformation"
                )

            def b_p(ps: Sequence[Expression]) -> Sequence[Expression]:
                return ps

        # Check if the mask is used in the full diagonalization mode
        if method == "FD":
            if mask is not None:
                mask = None
                # If the mask is used in the full diagonalization mode, it will be ignored
                self._info("The mask is not used in the full diagonalization mode and it will be ignored")

            def b_p(x: Sequence[Expression]) -> Sequence[Expression]:
                return separate_diagonal_off_diagonal(x[0] + x[1])

        # Check if the perturbative interaction will be added to the full Hamiltonian
        if self.V_input is not None and method != "SW":
            self._info("The perturbative interaction will be added to the full Hamiltonian")
            # Add the perturbative interaction to the Hamiltonian
            self.__H_old = (self.H_input + self.V_input).expand()
            # Set the perturbative interaction to zero
            self.__V_old = S.Zero

        if method != "FD" and method != "SW" and mask is not None:
            # Add the Hermitian conjugate of the mask, so that the mask is Hermitian
            mask = mask + mask.hermitian()
            if isinstance(mask, Block):
                mask = Blocks(np_array([mask]), subspaces=mask.subspaces)
            names = [subspace.name for subspace in self.subspaces or []]
            # Check if the order of the subspaces in the mask is the same as the order of the subspaces in the Hamiltonian
            if mask.subspaces is not None and mask.subspaces != names:
                raise ValueError(
                    "The mask must be defined on the Hamiltonian's subspaces, in the same order: pass subspaces= to its "
                    f"Blocks. Hamiltonian: {names}, mask: {mask.subspaces}."
                )

            # Add the structure of the bosonic subspaces to the mask
            mask.add_structure(self.__structure)

            def b_p(x: Sequence[Expression]) -> Sequence[Expression]:
                return mask.apply_mask(x[0] + x[1])

        elif method == "ACE" and mask is None:
            raise ValueError(f"The mask must be provided for the {method} method.")

        # Compute the perturbative expression for the Hamiltonian
        Hs_total = self.__orders_of(self.__H_old)
        self.__eigenbasis = self.__find_eigenbasis(Hs_total)

        # For each order, the parts of the Hamiltonian to remove (Vs) and to keep (Hs)
        self.__Vs = {}
        self.__Hs = {}

        # If the regular Schrieffer-Wolff transformation is used
        if method == "SW":
            # Set the Hamiltonians to the perturbative expressions
            self.__Hs = Hs_total
            # Compute the perturbative expression for the perturbative interaction
            self.__Vs = self.__orders_of(self.__V_old)
            if self.__eigenbasis is not None:
                for k, V in self.__Vs.items():
                    # in the eigenstates of H0, V can have diagonal terms, which stay
                    self.__Vs[k], kept = separate_diagonal_off_diagonal(self.__eigenbasis.into(V))
                    self.__Hs[k] = self.__Hs.get(k, Expression()) + kept
            tmp_H0_expr = self.__Hs.get(0)  # Expression of zeroth order hamiltonian
            if not tmp_H0_expr:  # check if Hamiltonian has zeroth order term
                raise ValueError("The provided Hamiltonian contains no diagonal zeroth order term.")
            for mulgroup in tmp_H0_expr.expr:
                if not mulgroup.is_diagonal():  # if mulgroup is not diagonal
                    raise ValueError(
                        "The provided Hamiltonian contains zeroth order terms outside the diagonal. Rotate your system to avoid this behaviour (note that by definition H0 must be solvable)"
                    )
            tmp_V0_expr = self.__Vs.get(0)
            if tmp_V0_expr is not None:
                # Check if the zeroth order of the perturbative interaction is zero
                raise ValueError(f"The perturbation V has terms of order 0: {tmp_V0_expr}. {order_hint(tmp_V0_expr)}")
            for key in list(self.__Vs.keys()):  # iterating through orders of Vs
                tmp_Vs = self.__Vs[key]
                for mulgroup in tmp_Vs.expr:
                    if mulgroup.is_diagonal():
                        raise ValueError("V cannot contain diagonal elements.")

        else:
            # Iterate over the perturbative expressions for the Hamiltonian
            for h_order, h_expr in Hs_total.items():
                # If the order is zero
                if h_order == 0:
                    # Separate the diagonal and off-diagonal terms of the Hamiltonian
                    new_vk, new_hk = separate_diagonal_off_diagonal(h_expr)
                    # If the off-diagonal terms are not zero
                    if new_vk.expr.shape[0] != 0:
                        # Check if the zeroth order of the Hamiltonian is diagonal
                        raise ValueError(
                            f"The zeroth order of the Hamiltonian should be diagonal, but it contains {new_vk}. "
                            f"{order_hint(new_vk)}"
                        )
                    # Keep the diagonal terms as the zeroth order
                    self.__Hs[h_order] = new_hk
                    continue

                new_vk, new_hk = b_p((h_expr, Expression()))

                self.__Hs[h_order] = new_hk
                self.__Vs[h_order] = new_vk

        if self.__Hs.get(0) is None:
            raise ValueError("The provided Hamiltonian contains no diagonal zeroth order term.")

        H0_expr = self.__Hs[0]
        if H0_expr.is_time_dependent:
            raise ValueError("The zeroth order of the Hamiltonian must be time-independent.")
        self.__do_time_dependent = any(
            v.is_time_dependent for terms in (self.__Hs, self.__Vs) for k, v in terms.items() if k != 0
        )

        if self.__do_time_dependent:
            #### checking that the time dependence is periodic ####
            for tmp_H_order in self.__Hs.values():
                if tmp_H_order.is_time_dependent:
                    mulgroups = tmp_H_order.expr
                    for mulgroup in mulgroups:
                        if mulgroup.is_time_dependent:
                            if not mulgroup.is_t_periodic():
                                raise ValueError("Non periodic time dependencies are not yet supported")

            for tmp_V_order in self.__Vs.values():
                if tmp_V_order.is_time_dependent:
                    mulgroups = tmp_V_order.expr
                    for mulgroup in mulgroups:
                        if mulgroup.is_time_dependent:
                            if not mulgroup.is_t_periodic():
                                raise ValueError("Non periodic time dependencies are not yet supported")
            ###################################################
            if method == "SW":
                freqs_orders = [
                    get_order(exponential.args[0])[0]
                    for exponential in (self.__H_old + self.__V_old).atoms(exp)
                    if exponential.has(t)
                ]
            else:
                freqs_orders = [
                    get_order(exponential.args[0])[0] for exponential in self.__H_old.atoms(exp) if exponential.has(t)
                ]

            if len(set(freqs_orders)) > 1:
                raise ValueError(
                    "The Hamiltonian contains multiple frequencies with different orders. This is not supported yet."
                )

            self.__frequency_order = freqs_orders[0]
            if int(self.__frequency_order) - self.__frequency_order != 0 or self.__frequency_order < 0:
                raise ValueError("The driving frequency order must be a positive integer or zero.")

            self.__frequency_order = int(self.__frequency_order)
            self.__is_frequency_perturbative = self.__frequency_order > 0

        if self.symbol_values is not None:
            self._info("Substituting the symbol values in the Hamiltonian and perturbative interactions.")
            self.__Hs = {k: v.subs(self.symbol_values) for k, v in self.__Hs.items()}
            self.__Vs = {k: v.subs(self.symbol_values) for k, v in self.__Vs.items()}

            H0_expr = self.__Hs[0]

        # with the values, because a symbol that isn't declared as real may have a real one
        check_hermitian(sum([*self.__Hs.values(), *self.__Vs.values()], Expression()))

        # Per-order memories: U and U^dagger terms, W and Eta (and their time derivatives), P and the result
        self.__Up: dict[int, Any] = {0: Expression()}
        self.__Upc: dict[int, Any] = {0: Expression()}
        self.__Ws: dict[int, Sequence[Expression]] = {0: (Expression(), Expression()), 1: (Expression(), Expression())}
        self.__dtWs: dict[int, Sequence[Expression]] = {
            0: (Expression(), Expression()),
            1: (Expression(), Expression()),
        }
        self.__Etas = {0: Expression()}
        self.__dtEtas = {0: Expression()}
        self.__Ps: dict[int, Sequence[Expression]] = {0: (Expression(), Expression())}
        self.__Hs_final = {0: H0_expr}

        def B_P(order: int) -> Sequence[Expression]:
            return b_p(self.__Ps[order])

        return H0_expr, B_P

    def __find_eigenbasis(self, Hs: dict[int, Expression]) -> Eigenbasis | None:
        """
        Returns the eigenstates of the unperturbed Hamiltonian if it isn't diagonal, and writes all orders with them.

        Raises
        ------
        ValueError
            If there is no formula for the eigenstates, or if they depend on the numbers of bosons.
        """
        H0 = Hs.get(0)
        if H0 is None or any(np_any(group.delta) for group in H0.expr) or H0.is_time_dependent:
            return None  # what is wrong with the last two is said later
        matrix = sum((group.fn for group in H0.expr), sp_zeros(*H0.expr[0].fn.shape)).subs(self.symbol_values or {})
        if matrix.is_diagonal():
            return None
        dims = [subspace.dim for subspace in self.subspaces or []] or [matrix.rows]
        Ns = [N for N in H0.expr[0].Ns if N in MODES]
        eigenbasis = Eigenbasis.of(matrix, dims, Ns)
        if eigenbasis is None:
            raise ValueError(
                "The unperturbed Hamiltonian isn't diagonal, and there is no short formula for its eigenstates. Give "
                f"numbers with symbol_values, or a perturbative order to some of these terms: {H0}. {order_hint(H0)}"
            )
        self._info("The unperturbed Hamiltonian isn't diagonal: solving with its eigenstates.")
        Hs.update({k: eigenbasis.into(H) for k, H in Hs.items()})
        Hs[0] = Expression([H0.expr[0].with_fn(eigenbasis.unperturbed(matrix, Ns))])
        return eigenbasis

    def solve(
        self,
        max_order: int = 2,
        method: Method = "SW",
        mask: Block | Blocks | None = None,
        extract_ns: bool = False,
    ) -> EffectiveFrame:
        """
        Computes the transformation and the effective Hamiltonian up to the specified order.

        The results are read with `get_H`, `get_U`, `get_S` and `rotate`. A time-dependent Hamiltonian is supported
        if its time dependence is periodic (sines, cosines or exponentials of I*omega*t), with all frequencies of
        the same perturbative order.

        Parameters
        ----------
        max_order : int, optional
            The maximum perturbative order to solve for (default is 2).
        method : str, optional
            The method, in upper or lower case (default is "SW"):

            - "SW"  : Schrieffer-Wolff transformation: eliminates `V`; `V` is required.
            - "FD"  : Full diagonalization: eliminates every off-diagonal term; `V`, if given, is added to `H`
              and `mask` is ignored.
            - "ACE" : Arbitrary coupling elimination (least action): eliminates the couplings selected by
              `mask`; `V`, if given, is added to `H`.
        mask : Block or Blocks, optional
            The couplings to eliminate, required for "ACE" and ignored otherwise. If the unperturbed Hamiltonian isn't
            diagonal, its rows and columns are the eigenstates, as for `energy`. Its Hermitian conjugate is
            added automatically, and its subspaces must be in the order of the frame's (default is None).
        extract_ns : bool, optional
            If True, the bosonic operators of the effective Hamiltonian and of U are rewritten with the number
            operators on the left: Dagger(a)**2*a becomes (Dagger(a)*a - 1)*Dagger(a) (default is False).

        Returns
        -------
        EffectiveFrame
            The frame itself, so that a result can be read directly: ``frame.solve(max_order=2).get_H()``.

        Raises
        ------
        ValueError
            If `method` is unknown, `V` is missing for "SW", `mask` is missing for "ACE", the zeroth order of
            the Hamiltonian is missing, not diagonal or time-dependent, `V` has a zeroth order or diagonal terms
            ("SW"), the time dependence is not periodic or its frequencies have different, negative or
            non-integer orders, the mask's subspaces are in a different order, a coupling can't be eliminated
            because its energy denominator vanishes, or the Hamiltonian (with `symbol_values`) is not Hermitian.

        Warns
        -----
        UserWarning
            If the Hamiltonian is Hermitian only for real values of symbols that are not declared as real; or if
            `symbol_values` has values for all symbols, and a coupling to eliminate is more than 0.1 times the energy
            gap between its states, for the lowest states of each mode. Perturbation theory may fail then.
        """

        # until this solve is complete there is no result, also none of an earlier one: after an error, get_H used to
        # return the orders computed so far
        self.__solved = None

        try:
            with shared_shortener():
                self.__solve(max_order, method, mask)
        finally:
            forget_parts()
        self.__extract_ns = extract_ns
        self.__solved = (method.upper(), max_order)
        self.__functions: tuple[Any, list[Callable]] | None = (
            None  # the last ones of `_matrices`, and what they are for
        )

        # results converted from an earlier solve (H, U and S, in every form) no longer apply
        for name in list(vars(self)):
            if CONVERTED_RESULT.match(name):
                delattr(self, name)

        return self

    def __solve(self, max_order: int, method: Method, mask: Block | Blocks | None) -> None:
        """Computes every order up to `max_order` (see `solve`)."""
        # Prepare the Hamiltonians and perturbative interactions
        H0_expr, B_P = self.__checks_and_prepare_solver(method, mask, max_order)

        Ps = get_P_generator(self.__Hs, self.__Vs, self.__Ws, self.__Etas, self.__Ps)
        W_delta = get_w_delta(H0_expr)
        get_W = get_W_generator(self.__Ws, self.__Etas)
        strongest = 0.0, ""

        for order in progress(
            range(1, max_order + 1), desc="Computing the effective Hamiltonian", disable=not self.verbose
        ):
            self.__Ps[order] = Ps(order)

            if self.__do_time_dependent:
                Q_order_to_remove, Q_order_to_keep = Expression(), Expression()

                # dtEta[order]
                self.__Ps[order] = (
                    self.__Ps[order][0] + I * hbar * self.__dtEtas.get(order, Expression()),
                    self.__Ps[order][1],
                )

                for i, j in T(order, 2):
                    dtWi_to_remove, dtWi_to_keep = self.__dtWs.get(i, (Expression(), Expression()))
                    Wj_to_remove, Wj_to_keep = self.__Ws.get(j, (Expression(), Expression()))

                    # (dtWi_k + dtWi_R) * (Wj_k + Wj_R)
                    Q_order_to_keep = Q_order_to_keep + dtWi_to_keep * Wj_to_keep + dtWi_to_remove * Wj_to_remove
                    Q_order_to_remove = Q_order_to_remove + dtWi_to_keep * Wj_to_remove + dtWi_to_remove * Wj_to_keep

                    # -(dtWi_k + dtWi_R) * Ej
                    Q_order_to_keep = Q_order_to_keep - dtWi_to_remove * self.__Etas[j]
                    Q_order_to_remove = Q_order_to_remove - dtWi_to_keep * self.__Etas[j]

                    # dtEi * (Wj_k + Wj_R)
                    Q_order_to_keep = Q_order_to_keep + self.__dtEtas.get(i, Expression()) * Wj_to_remove
                    Q_order_to_remove = Q_order_to_remove + self.__dtEtas.get(i, Expression()) * Wj_to_keep

                    # - dtEi * Ej
                    Q_order_to_keep = Q_order_to_keep - self.__dtEtas.get(i, Expression()) * self.__Etas[j]

                Q_order_to_keep = (Q_order_to_keep - Q_order_to_keep.dagger()) * I * hbar * sp_Rational(1, 2)
                Q_order_to_remove = (Q_order_to_remove - Q_order_to_remove.dagger()) * I * hbar * sp_Rational(1, 2)

                self.__Ps[order] = (self.__Ps[order][0] + Q_order_to_remove, self.__Ps[order][1] + Q_order_to_keep)

            self.__Ps[order] = [P_t.simplify() for P_t in self.__Ps[order]]

            P_to_remove, P_to_keep = B_P(order)
            self.__Ps[order] = [P_to_remove, P_to_keep]
            self.__Hs_final[order] = P_to_keep
            self.__Etas[order] = get_Eta(
                W_delta,
                P_to_remove,
                correct_denominator=self.__do_time_dependent and not self.__is_frequency_perturbative,
            )
            if self.symbol_values:
                strongest = max(strongest, strongest_coupling(self.__Etas[order]))
            self.__Ws[order] = [W_t.simplify() for W_t in get_W(order)]
            W_to_remove, W_to_keep = self.__Ws[order]
            self.__Up[order] = W_to_remove + W_to_keep + self.__Etas[order]
            self.__Upc[order] = W_to_remove + W_to_keep - self.__Etas[order]

            perturbative_order = order + self.__frequency_order if self.__do_time_dependent else order

            if self.__do_time_dependent and perturbative_order <= max_order:
                self.__dtWs[perturbative_order] = [W_t.diff(t) for W_t in self.__Ws[order]]
                self.__dtEtas[perturbative_order] = self.__Etas[order].diff(t)
                if perturbative_order == order:
                    self.__Ps[order] = (
                        self.__Ps[order][0] + I * hbar * self.__dtEtas.get(order, Expression()),
                        self.__Ps[order][1],
                    )

        if self.__eigenbasis is not None:
            for orders in (self.__Hs, self.__Vs, self.__Hs_final, self.__Up, self.__Upc, self.__Etas):
                orders.update({k: self.__eigenbasis.finish(expression) for k, expression in orders.items()})

        warn_of_strong_coupling(*strongest)

    def __prepare_result(self, O_final: Expression, return_form: str = "operator", disable: bool = True) -> Any:
        """
        Prepares the result for the effective Hamiltonian or an operator after solving or rotating.

        This method converts the final Expression into operator, matrix or dictionary form depending on the
        value of the `return_form` parameter. Without subspaces, the operator forms of a matrix with more than one
        row create a finite subspace "f" of its dimension and store it in `subspaces`.

        Parameters
        ----------
        O_final : Expression
            The final expression for the operator or Hamiltonian after solving or rotation.
        return_form : str, optional
            If 'operator', returns the result in operator form (default is 'operator').
            If 'matrix', returns the matrix form.
            If 'dict_operator', returns a dictionary {bosonic operators: finite part in operator form}.
            If 'dict_matrix', returns a dictionary {bosonic operators: finite part as a matrix}.
            A bare 'dict' isn't accepted here: the callers turn it into one of these two.
        disable : bool, optional
            If True, the progress bar of the conversion is hidden (default is True).

        Returns
        -------
        Expr, Matrix or dict
            The result in the chosen form. The matrix form is S.Zero for an empty Expression, and a scalar for a
            1x1 matrix without subspaces.

        Raises
        ------
        ValueError
            If `return_form` is not one of these forms.
        """

        if "operator" in return_form:
            if self.subspaces is None and O_final.expr[0].fn.shape[0] > 1:
                self._info(
                    "Subspaces were not provided. Creating a finite subspace with the same dimension as the Hamiltonian."
                )
                finite_subspace = RDBasis("f", self.H_input.shape[0])
                self.subspaces = [finite_subspace]
                self.__composite_basis = RDCompositeBasis(self.subspaces)

            if not hasattr(self, "_EffectiveFrame__composite_basis") and self.subspaces is not None:
                self.__composite_basis = RDCompositeBasis(self.subspaces)

        if return_form == "operator":
            if self.subspaces is not None:
                O_final_projected = np_sum(
                    [
                        in_operators(mul_group.fn, self.__composite_basis, self.__eigenbasis)
                        * Mul(*mul_group.inf).simplify()
                        for mul_group in progress(O_final.expr, desc="Converting to operator form", disable=disable)
                    ]
                )

                return O_final_projected
            O_final_projected = np_sum(
                [
                    mul_group.fn[0] * Mul(*mul_group.inf).simplify()
                    for mul_group in progress(O_final.expr, desc="Converting to operator form", disable=disable)
                ]
            )
            return O_final_projected

        if self.__eigenbasis is not None and "operator" not in return_form:
            O_final = self.__eigenbasis.back(O_final)

        if return_form == "matrix":
            if len(O_final.expr) == 0:
                return S.Zero
            O_matrix_form = sp_zeros(O_final.expr[0].fn.shape[0], O_final.expr[0].fn.shape[1])

            for mul_group in progress(O_final.expr, desc="Converting to matrix form", disable=disable):
                O_matrix_form += mul_group.fn * Mul(*mul_group.inf).simplify()

            if self.subspaces is None and O_final.expr[0].fn.shape[0] == 1:
                return O_matrix_form[0]

            return O_matrix_form

        elif "dict" in return_form:
            return_form, extra = return_form.split("_")
            O_dict_form = {}

            if extra == "operator":
                if self.subspaces is not None:
                    for mul_group in progress(
                        O_final.expr, desc="Converting to dictionary (operator) form", disable=disable
                    ):
                        O_dict_form[Mul(*mul_group.inf)] = in_operators(
                            mul_group.fn, self.__composite_basis, self.__eigenbasis
                        )
                else:
                    for mul_group in progress(
                        O_final.expr, desc="Converting to dictionary (operator) form", disable=disable
                    ):
                        O_dict_form[Mul(*mul_group.inf)] = mul_group.fn[0]

            elif extra == "matrix":
                for mul_group in progress(O_final.expr, desc="Converting to dictionary (matrix) form", disable=disable):
                    O_dict_form[Mul(*mul_group.inf)] = mul_group.fn.expand()

            else:
                raise ValueError(
                    f"Invalid return form {return_form}. Please choose either: "
                    + ", ".join(["operator", "matrix", "dict", "dict_operator", "dict_matrix"])
                )

            return O_dict_form

        raise ValueError(
            f"Invalid return form {return_form}. Please choose either: "
            + ", ".join(["operator", "matrix", "dict", "dict_operator", "dict_matrix"])
        )

    def _convert_form(
        self,
        collection: Mapping[int, Expression],
        ret_form: str,
        cache_attrs: Mapping[str, tuple[str, str]],
        result_attr: str,
        corrections_attr: str,
    ) -> Any:
        """
        Helper method that converts a dictionary of corrections into the desired form
        and stores the final result and corrections on the provided attributes.

        Parameters
        ----------
        collection : dict
            The dictionary {order: Expression} (e.g. self.__Hs_final or U) whose values will be converted.
        ret_form : str
            The desired output form. Valid values are 'operator', 'matrix', 'dict',
            'dict_operator', or 'dict_matrix'; 'dict' means 'dict_' followed by the default return form.
        cache_attrs : dict
            A dictionary mapping conversion types to a tuple of attribute names for caching.
            For example, for H one might have:
                {
                    'operator': ('_EffectiveFrame__H_operator_form', '_EffectiveFrame__H_operator_form_corrections'),
                    'matrix':   ('_EffectiveFrame__H_matrix_form',   '_EffectiveFrame__H_matrix_form_corrections'),
                    'dict':     ('_EffectiveFrame__H_dict_form',     '_EffectiveFrame__H_dict_form_corrections')
                }
        result_attr : str
            The attribute name on self to store the final result (e.g. "H" or "U").
        corrections_attr : str
            The attribute name on self to store the corrections (e.g. "H_corrections" or "U_corrections").

        Returns
        -------
        Expr, Matrix or dict
            The converted result in the requested form: the sum over all orders (for the dictionary forms, the
            dictionaries of all orders merged by key). Results are cached per form.

        Raises
        ------
        ValueError
            If `ret_form` is not one of the valid forms.
        """
        if ret_form in ["operator", "matrix"]:
            # Choose the summing function depending on the form.
            sum_func = np_sum if ret_form == "operator" else lambda x: sp_Add(*x)
            cache_attr, corr_cache_attr = cache_attrs[ret_form]
            # Return cached result if available.
            if hasattr(self, cache_attr):
                setattr(self, corrections_attr, getattr(self, corr_cache_attr))
                setattr(self, result_attr, getattr(self, cache_attr))
                return getattr(self, cache_attr)
            # Otherwise, convert each element.
            corrections = {
                k: self.__prepare_result(v, ret_form)
                for k, v in progress(
                    collection.items(), desc=f"Converting to {ret_form} form", disable=not self.verbose
                )
            }
            result = sum_func(list(corrections.values()))
            setattr(self, corr_cache_attr, corrections)
            setattr(self, cache_attr, result)
            setattr(self, corrections_attr, corrections)
            setattr(self, result_attr, result)
            return result

        elif "dict" in ret_form:
            # Determine the sub-type: e.g., "operator" or "matrix"
            extra = ret_form.split("_")[1] if "_" in ret_form else self.__return_form
            new_ret_form = "dict_" + extra
            cache_attr, corr_cache_attr = cache_attrs["dict"]
            # Return cached result if available.
            if hasattr(self, cache_attr) and getattr(self, cache_attr).get(extra) is not None:
                setattr(self, corrections_attr, getattr(self, corr_cache_attr)[extra])
                setattr(self, result_attr, getattr(self, cache_attr)[extra])
                return getattr(self, cache_attr)[extra]
            if not hasattr(self, cache_attr):
                setattr(self, cache_attr, {})
                setattr(self, corr_cache_attr, {})

            corrections = {
                k: self.__prepare_result(v, new_ret_form)
                for k, v in progress(
                    collection.items(), desc=f"Converting to dictionary of {extra} form", disable=not self.verbose
                )
            }
            # Merge the sub-dictionaries.
            result_dict = {}
            for subdict in corrections.values():
                for key, value in subdict.items():
                    # not result_dict.get(key, 0) + value: 0 + Matrix fails for 'dict_matrix'
                    result_dict[key] = result_dict[key] + value if key in result_dict else value
            getattr(self, corr_cache_attr)[extra] = corrections
            getattr(self, cache_attr)[extra] = result_dict
            setattr(self, corrections_attr, corrections)
            setattr(self, result_attr, result_dict)
            return result_dict

        else:
            raise ValueError(
                "Invalid return form. Please choose either: operator, matrix, dict, dict_operator, or dict_matrix."
            )

    @overload
    def get_H(self, return_form: None = None) -> Expr | ImmutableDenseMatrix: ...
    @overload
    def get_H(self, return_form: Literal["operator"]) -> Expr: ...
    @overload
    def get_H(self, return_form: Literal["matrix"]) -> ImmutableDenseMatrix | Any: ...
    @overload
    def get_H(self, return_form: DictForm) -> dict[Any, Any]: ...
    def get_H(self, return_form: ReturnForm | None = None) -> Any:
        """
        Returns the effective Hamiltonian, summed over all orders up to the order solved for.

        For a driven Hamiltonian this is not `rotate(H)`, which lacks the term that comes from the time dependence of U.
        The result is also stored in `H`, and the term of each order in `H_corrections` ({order: term}).

        Parameters
        ----------
        return_form : str, optional
            The form of the result. The default (None) is 'matrix' if `H` was given as a matrix without
            subspaces, 'operator' otherwise.

            - 'operator': a sympy expression in the finite operators (RDOperator) and bosonic operators. A
              matrix Hamiltonian larger than 1x1 without subspaces gets a finite subspace named "f" for this.
            - 'matrix': an immutable sympy matrix on the finite subspaces, whose elements can contain bosonic
              operators (a scalar for a 1x1 Hamiltonian without subspaces). `sympy.Matrix(H)` makes a copy that
              can be changed.
            - 'dict_operator': a dict {bosonic operators (1 if none): finite part in operator form}.
            - 'dict_matrix': a dict {bosonic operators (1 if none): finite part as a Matrix}.
            - 'dict': 'dict_operator' or 'dict_matrix', following the default form.

        Returns
        -------
        Expr, Matrix or dict
            The effective Hamiltonian in the specified form.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If `return_form` is not one of the forms above.
        """
        self.__check_solved()
        return_form = self.__return_form if return_form is None else return_form
        # Filter out entries with empty expressions.
        self.__Hs_final = {k: v for k, v in self.__Hs_final.items() if v.expr.shape[0] != 0}
        usual_form = Converted(self.__Hs_final, self.__extract_ns)

        cache_attrs = {
            "operator": ("_EffectiveFrame__H_operator_form", "_EffectiveFrame__H_operator_form_corrections"),
            "matrix": ("_EffectiveFrame__H_matrix_form", "_EffectiveFrame__H_matrix_form_corrections"),
            "dict": ("_EffectiveFrame__H_dict_form", "_EffectiveFrame__H_dict_form_corrections"),
        }
        # The helper stores the final result in self.H and the corrections in self.H_corrections.
        return self._convert_form(usual_form, return_form, cache_attrs, "H", "H_corrections")

    @overload
    def get_U(self, return_form: None = None) -> Expr | ImmutableDenseMatrix: ...
    @overload
    def get_U(self, return_form: Literal["operator"]) -> Expr: ...
    @overload
    def get_U(self, return_form: Literal["matrix"]) -> ImmutableDenseMatrix | Any: ...
    @overload
    def get_U(self, return_form: DictForm) -> dict[Any, Any]: ...
    def get_U(self, return_form: ReturnForm | None = None) -> Any:
        """
        Returns the unitary transformation U to the effective frame, up to the order solved for.

        U = 1 + sum_n (W_n + Eta_n), and the effective Hamiltonian is U H U^dagger, plus I*hbar * dU/dt * U^dagger if
        H is driven (depends on the time). The result is also stored in `U`, and the term of each order in
        `U_corrections` ({order: term}, with the identity at order 0).

        Parameters
        ----------
        return_form : str, optional
            The form of the result: 'operator', 'matrix', 'dict', 'dict_operator' or 'dict_matrix', as in `get_H`
            (default is None: the frame's default form).

        Returns
        -------
        Expr, Matrix or dict
            The transformation U in the specified form.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If `return_form` is not one of the forms above.
        """
        self.__check_solved()

        # Make a copy of U and replace U[0] with an identity operator.
        U = self.__Up.copy()
        idMulGroup = MulGroup(
            fn=sp_eye(self.__Hs_final[0].expr[0].fn.shape[0]),
            inf=[1] * len(self.__Hs_final[0].expr[0].inf),
            delta=[0] * len(self.__Hs_final[0].expr[0].delta),
        )
        U[0] = Expression(np_array([idMulGroup]))

        return_form = self.__return_form if return_form is None else return_form

        cache_attrs = {
            "operator": ("_EffectiveFrame__U_operator_form", "_EffectiveFrame__U_operator_form_corrections"),
            "matrix": ("_EffectiveFrame__U_matrix_form", "_EffectiveFrame__U_matrix_form_corrections"),
            "dict": ("_EffectiveFrame__U_dict_form", "_EffectiveFrame__U_dict_form_corrections"),
        }
        # The helper stores the final result in self.U and the corrections in self.U_corrections.
        return self._convert_form(Converted(U, self.__extract_ns), return_form, cache_attrs, "U", "U_corrections")

    @overload
    def get_S(self, return_form: None = None, extract_ns: bool = False) -> Expr | ImmutableDenseMatrix: ...
    @overload
    def get_S(self, return_form: Literal["operator"], extract_ns: bool = False) -> Expr: ...
    @overload
    def get_S(self, return_form: Literal["matrix"], extract_ns: bool = False) -> ImmutableDenseMatrix | Any: ...
    @overload
    def get_S(self, return_form: DictForm, extract_ns: bool = False) -> dict[Any, Any]: ...
    def get_S(self, return_form: ReturnForm | None = None, extract_ns: bool = False) -> Any:
        """
        Returns the anti-Hermitian generator S of the transformation, up to the order solved for.

        S is defined by U = exp(-S), so the effective Hamiltonian is exp(-S) H exp(S) (without a drive, see `get_U`); it
        is computed from the Eta of each order. The result is also stored in `S`, and the term of each order in `S_corrections`.

        Parameters
        ----------
        return_form : str, optional
            The form of the result: 'operator', 'matrix', 'dict', 'dict_operator' or 'dict_matrix', as in `get_H`
            (default is None: the frame's default form).
        extract_ns : bool, optional
            If True, the bosonic operators of S are rewritten with the number operators on the left, as in
            `solve` (default is False).

        Returns
        -------
        Expr, Matrix or dict
            The generator S in the specified form.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If `return_form` is not one of the forms above.
        """
        solved_order = self.__check_solved()

        self.__S = {0: Expression()}
        for order in range(1, solved_order + 1):
            self.__S[order] = -self.__Etas.get(order, Expression())
            for theta in P(order):
                if len(theta) % 2 == 0:
                    continue
                if len(theta) == 1:
                    continue
                self.__S[order] -= sp_Rational(1, sp_factorial(len(theta))) * np_prod([self.__S[k] for k in theta])

            self.__S[order] = self.__S[order].simplify()

        return_form = self.__return_form if return_form is None else return_form

        # S with and without extract_ns are different results: each has its own cached forms
        ns = "_ns" if extract_ns else ""
        cache_attrs = {
            "operator": (f"_EffectiveFrame__S_operator_form{ns}", f"_EffectiveFrame__S_operator_form{ns}_corrections"),
            "matrix": (f"_EffectiveFrame__S_matrix_form{ns}", f"_EffectiveFrame__S_matrix_form{ns}_corrections"),
            "dict": (f"_EffectiveFrame__S_dict_form{ns}", f"_EffectiveFrame__S_dict_form{ns}_corrections"),
        }
        # The helper stores the final result in self.S and the corrections in self.S_corrections.
        return self._convert_form(Converted(self.__S, extract_ns), return_form, cache_attrs, "S", "S_corrections")

    def check(
        self, values: Mapping[Any, Any] | None = None, bosons: int | Mapping[BosonOp, int] = 10
    ) -> dict[int, float]:
        """
        Compares the energies of the effective Hamiltonian with exact ones, from a numerical diagonalization.

        If perturbation theory works for these values, the errors fall from order to order.

        Parameters
        ----------
        values : dict, optional
            ``{omega: 5, g: 0.1}``: a value for each symbol that has none yet, or for its name. `hbar` is 1 unless it is
            one of them.
        bosons : int or dict, optional
            The number of states of every mode in the diagonalization, or ``{a: 10, b: 5}`` (default is 10). States with
            up to 1 boson in each mode are compared.

        Returns
        -------
        dict
            ``{order: error}``: the largest error of an energy, for the effective Hamiltonian up to this order.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If the Hamiltonian is driven, which isn't supported, if a symbol has no value, or if `bosons` lacks a mode.

        Warns
        -----
        UserWarning
            If the last two orders don't at least halve the error, or if `bosons` is too small for exact energies.

        Examples
        --------
        >>> frame.solve(max_order=4, method="FD").check({omega_1: 4.4, omega_2: 5, alpha: 0.25, g: 0.01})
        {0: 0.00034, 1: 0.00034, 2: 6.4e-07, 3: 6.4e-07, 4: 1.7e-09}  # rounded
        """
        solved_order = self.__check_solved()
        if self.__do_time_dependent:
            raise ValueError("`check` can't compare driven Hamiltonians yet.")
        full, orders, U, _, numbers = self._matrices(values, bosons)
        effective = [sum(orders[: k + 1]) for k in range(solved_order + 1)]
        errors, edge = largest_errors(full, effective, U, numbers)

        if edge > 1e-6:
            warn(f"The exact energies need more than {bosons} states for each mode: increase `bosons`.")
        elif solved_order > 1 and errors[-1] >= max(errors[-3] / 2, 1e-12 * abs(full).max()):
            warn(
                "Perturbation theory doesn't work well for these values: the largest error of an energy is "
                f"{errors[-3]:.2g} at order {solved_order - 2} and {errors[-1]:.2g} at order {solved_order}. The couplings "
                "are too strong or close to a resonance."
            )
        return dict(enumerate(errors))

    def design(
        self,
        targets: Mapping[Expr, float],
        vary: Mapping[Any, tuple[float, float]],
        fixed: Mapping[Any, Any] | None = None,
        bosons: int | Mapping[BosonOp, int] = 5,
    ) -> Design:
        """
        Finds the parameters that give the effective Hamiltonian its wanted properties.

        Parameters
        ----------
        targets : dict
            ``{formula: value}``: what the results should be. A formula is anything that can be calculated from the
            results, such as ``frame.interaction(a, b)`` or a derivative of it.
        vary : dict
            ``{omega_c: (5.5, 8)}``: the parameters to find, with the range of each.
        fixed : dict, optional
            ``{omega: 5, g: 0.1}``: a value for each of the other symbols.
        bosons : int or dict, optional
            The number of states of every mode for the comparison with exact energies, or ``{a: 10, b: 5}`` (default is
            5).

        Returns
        -------
        Design
            Up to six solutions, with the least sensitive one first: ``design[0].values`` are its parameters. Each says
            how much the targets change if a parameter is off by one percent, and how large the errors of the energies are.

            Solutions are left out if a coupling is more than 0.2 times the energy gap between its states. If there are more
            parameters than targets, the solutions are lines or areas, and some points of them are returned.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If the Hamiltonian is driven, which isn't supported, if a symbol has neither a value nor a range, or if a
            target contains operators.

        Examples
        --------
        >>> ZZ = frame.interaction(a, b)
        >>> frame.design({ZZ: 0}, vary={omega_c: (5.5, 8)}, fixed={omega_1: 5, omega_2: 5.1, alpha: 0.25, g: 0.1})
        """
        if self._is_driven:
            raise ValueError("`design` can't be used for driven Hamiltonians yet.")
        targets = {sympify(target): float(value) for target, value in targets.items()}
        ranges = {symbol: (float(low), float(high)) for symbol, (low, high) in self._values(vary).items()}
        known = {hbar: 1.0, **{symbol: float(value) for symbol, value in self._values(fixed).items()}}
        if any(not target.is_commutative for target in targets):
            raise ValueError("The targets must be formulas without operators, such as `frame.interaction(a, b)`.")
        used = self._symbols.union(*[target.free_symbols for target in targets])
        if missing := used - {*ranges, *known}:
            raise ValueError(f"These symbols need a value or a range: {', '.join(sorted(map(str, missing)))}.")
        known = {symbol: value for symbol, value in known.items() if symbol in used and symbol not in ranges}

        solutions, left_out = [], 0
        for values, sensitivity in solutions_of(targets, ranges, known):
            full, orders, U, _, numbers = self._matrices(values, bosons)
            effective = sum(orders)
            if strongest_mixing(full, effective, orders[0], numbers) > TOO_STRONG:
                left_out += 1
                continue
            errors, _ = largest_errors(full, [effective], U, numbers)
            solutions.append(Solution(values, sensitivity, errors[0]))
            if len(solutions) == MANY:
                break
        return Design(solutions, targets, list(ranges), left_out)

    @property
    def plot(self) -> FramePlots:
        """
        The plots of the frame, such as ``frame.plot.matrix(values)``. See `sympt.plots.FramePlots`.

        They need matplotlib: ``pip install sympt[plot]``.
        """
        return FramePlots(self)

    @property
    def _is_driven(self) -> bool:
        """Whether the Hamiltonian depends on the time."""
        self.__check_solved()
        return self.__do_time_dependent

    @property
    def _symbols(self) -> set[Any]:
        """The symbols that need a value for a numerical result."""
        self.__check_solved()
        parts = [*self.__Hs.values(), *self.__Vs.values()]
        return {x for part in parts for group in part.expr for x in group.fn.free_symbols} - {hbar, *MODES}

    def _symbol(self, name: Any, others: Iterable[Any] = ()) -> Any:
        """Returns the symbol of the Hamiltonian, or one of some others, with the name of a string or another symbol."""
        symbols = {*self._symbols, hbar, *others}
        if name in symbols or not isinstance(name, str | Symbol):
            return name
        found = [symbol for symbol in symbols if str(symbol) == str(name)]
        if len(found) != 1 and isinstance(name, str):
            problem = "No symbol" if not found else "More than one symbol"
            raise ValueError(f"{problem} is named {name!r}, only: {', '.join(sorted(map(str, symbols - {hbar})))}.")
        return found[0] if len(found) == 1 else name

    def _values(self, values: Mapping[Any, Any] | None) -> dict[Any, Any]:
        """Returns values for symbols, which can be given by their names."""
        return {self._symbol(name): value for name, value in (values or {}).items()}

    def _matrices(
        self, values: Mapping[Any, Any] | None, bosons: int | Mapping[BosonOp, int]
    ) -> tuple[Any, list[Any], Any, list[int], list[int]]:
        """
        Returns the numerical matrices of the Hamiltonian, of each order of the effective one, and of U to first order,
        which is enough to find the exact state that belongs to an effective one. And what their states are: the
        dimensions of the finite subspaces, and the number of states of each mode.

        One of the values may be an array: then each of them has a matrix, in the last two dimensions. Values that are
        arrays, also those without dimensions, can change without compiling the functions again.
        """
        self.__check_solved()
        numbers = self.__numbers_of_states(bosons)
        values = self._values(values)
        arrays = {symbol: value for symbol, value in values.items() if isinstance(value, np_ndarray)}
        fixed = {symbol: value for symbol, value in values.items() if symbol not in arrays}
        key = self.__solved, fixed, list(arrays), numbers
        if self.__functions is None or self.__functions[0] != key:
            H = sum([*self.__Hs.values(), *self.__Vs.values()], Expression())
            operators = [H, self.__Up.get(1, Expression()), *self.__Hs_final.values()]
            functions = [numerical_function(operator, fixed, list(arrays), numbers) for operator in operators]
            self.__functions = key, functions
        full, first_order, *orders = [function(*arrays.values()) for function in self.__functions[1]]
        dims = [subspace.dim for subspace in self.subspaces or []] or [self.__Hs_final[0].expr[0].fn.rows]
        U = np_eye(full.shape[-1]) + np_nan_to_num(first_order, posinf=0, neginf=0)
        return full, orders, U, dims, numbers

    def __numbers_of_states(self, bosons: int | Mapping[BosonOp, int]) -> list[int]:
        """Returns the number of states for each mode, from one for all or a dict."""
        modes = [mode_of(N) for N in self.__structure]
        numbers = bosons if isinstance(bosons, Mapping) else dict.fromkeys(modes, bosons)
        if set(numbers) != set(modes):
            raise ValueError(f"`bosons` must have a number for each mode: {modes}, not {list(numbers)}.")
        return [numbers[a] for a in modes]

    def energy(self, state: Mapping[BosonOp | RDBasis, int] | int | None = None, order: int | None = None) -> Expr:
        """
        Returns the energy of a state, if the effective Hamiltonian is diagonal in it.

        Parameters
        ----------
        state : dict or int, optional
            ``{a: 1, spin: 0}``: the number of bosons for modes, and the number of the state for subspaces, which is its
            row in the matrices of the basis. All others are 0 (default is None: all of them). If the unperturbed
            Hamiltonian isn't diagonal, the states are its eigenstates: for two states, 0 has the higher energy. For a Hamiltonian given
            as a matrix, it can also be the row of the state, without bosons.
        order : int, optional
            Only the term of this perturbative order (default is None: the sum of all orders).

        Returns
        -------
        Expr
            The energy, with one factored fraction for each order.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If the effective Hamiltonian couples the state to others, or `state` has something that isn't a mode or
            subspace of the Hamiltonian; and as `project_bosons`.

        Examples
        --------
        >>> frame.energy({spin: 0}) - frame.energy({spin: 1})  # the frequency of a spin, with the Lamb shift
        """
        orders = range(self.__check_solved() + 1) if order is None else [order]
        return sp_Add(*[factored(self.__energy(state, k)) for k in orders])

    def __energy(self, state: Mapping[BosonOp | RDBasis, int] | int | None, order: int) -> Expr:
        """Returns the energy of a state at an order, without simplifying it. It must not be coupled to others."""
        index, bosons = self._state(state)
        matrix = self.__at_numbers(bosons, order)
        leaves = any(
            np_any(group.delta)
            and all(bosons[MODES[N]] + d >= 0 for N, d in zip(group.Ns, group.delta))
            and any(group.fn[:, index])
            for group in self.__Hs_final.get(order, Expression()).expr
        )
        if leaves or any(matrix[i, index] != 0 for i in range(matrix.rows) if i != index):
            raise ValueError(
                "The effective Hamiltonian couples this state to others, so it has no energy of its own. "
                "method='FD' eliminates all couplings."
            )
        return matrix[index, index]

    def __at_numbers(self, numbers: Mapping[BosonOp, Any], order: int) -> Matrix:
        """Returns the finite part of an order of the effective Hamiltonian for these numbers of bosons."""
        solved_order = self.__check_solved()
        if order not in range(solved_order + 1):
            raise ValueError(f"The Hamiltonian was solved up to order {solved_order}, not for order {order}.")
        numbers = {a: sympify(number) for a, number in numbers.items()}
        if any(number.is_negative or number.is_integer is False for number in numbers.values()):
            raise ValueError(f"The number of bosons must be a non-negative integer, not {numbers}.")
        occupations = {number_symbol(N): numbers[mode_of(N)] for N in self.__structure}
        fn = sp_zeros(*self.__Hs_final[0].expr[0].fn.shape)
        for group in self.__Hs_final.get(order, Expression()).expr:
            if not np_any(group.delta):  # the others change the number of bosons
                fn += group.fn.applyfunc(lambda element: value_at(element, occupations))
        if fn.has(S.ComplexInfinity, S.NaN):
            raise ValueError(f"An energy denominator vanishes for {numbers}: the states are degenerate there.")
        return fn

    def _state(self, state: Mapping[BosonOp | RDBasis, int] | int | None) -> tuple[int, dict[BosonOp, int]]:
        """Returns the row in the finite part and the numbers of bosons of a state, given as for `energy`."""
        if isinstance(state, BosonOp | RDBasis):
            raise ValueError("A state is a dictionary such as {a: 1}, with the numbers of bosons and of the states.")
        index, dim = 0, self.__Hs_final[0].expr[0].fn.rows
        if isinstance(state, int):
            if state not in range(dim):
                raise ValueError(f"The Hamiltonian has the states 0 to {dim - 1}, not {state}.")
            index, state, subspaces = state, {}, []
        else:
            state, subspaces = dict(state or {}), self.subspaces or []
        bosons = {mode_of(N): state.pop(mode_of(N), 0) for N in self.__structure}
        for subspace in subspaces:
            number = state.pop(subspace, 0)
            if number not in range(subspace.dim):
                raise ValueError(f"{subspace.name} has the states 0 to {subspace.dim - 1}, not {number}.")
            index = index * subspace.dim + number
        if state:
            raise ValueError(f"Not a mode or subspace of the Hamiltonian: {', '.join(map(str, state))}.")
        return index, bosons

    def interaction(self, x: BosonOp | RDBasis, y: BosonOp | RDBasis, order: int | None = None) -> Expr:
        """
        Returns how much an excitation of x changes the energy of an excitation of y: E11 - E10 - E01 + E00.

        This is the ZZ interaction of two qubits, the cross-Kerr interaction of two modes, and the whole dispersive shift
        2 chi of a mode and a qubit. For ``x = y`` it is the anharmonicity of a mode, E2 - 2 E1 + E0. All other modes and
        subspaces are in their state 0.

        Parameters
        ----------
        x, y : BosonOp or RDBasis
            The modes or subspaces. For subspaces, 0 and 1 are the first two rows in the matrices of the basis: with
            ``W / 2 * sigma_z``, 0 is the state with the higher energy, which changes the sign.
        order : int, optional
            Only the term of this perturbative order (default is None: the sum of all orders).

        Returns
        -------
        Expr
            The interaction, with one factored fraction for each order: its denominator shows the resonances.

        Raises
        ------
        AttributeError, ValueError
            As `energy`.

        Examples
        --------
        >>> frame.interaction(a, b)  # ZZ
        >>> frame.interaction(a, a)  # the anharmonicity of a
        """
        solved_order = self.__check_solved()
        both = {x: 2} if x == y else {x: 1, y: 1}
        return sp_Add(
            *[
                factored(self.energy(both, k) - self.energy({x: 1}, k) - self.energy({y: 1}, k) + self.energy({}, k))
                for k in (range(solved_order + 1) if order is None else [order])
            ]
        )

    def explain(
        self,
        x: BosonOp | RDBasis | Mapping[BosonOp | RDBasis, int] | int,
        y: BosonOp | RDBasis | None = None,
        values: Mapping[Any, Any] | None = None,
        order: int | None = None,
    ) -> Any:
        """
        Shows where an energy or an interaction comes from: the virtual transitions that contribute to it.

        Each path leads along the couplings through other states and back. It contributes the product of the couplings
        divided by the energy gaps to the states on the way. From fourth order on (third order, if a coupling is diagonal),
        the energy also changes because its shift changes these gaps, which is a line of its own.

        Parameters
        ----------
        x, y : BosonOp or RDBasis
            Two modes or subspaces, for their `interaction`. For the energy of a state, only the state as for `energy`:
            ``frame.explain({a: 1})``.
        values : dict, optional
            ``{omega: 5, g: 0.1}``: with a value for each symbol, the contributions are numbers, sorted by size. `hbar`
            is 1 unless it is one of them. A range, such as ``g: (0, 0.1)``, gives a slider in a notebook.
        order : int, optional
            Only this perturbative order (default is None: all orders).

        Returns
        -------
        Explanation
            The contributions, which a notebook shows as a table; ``explain(...).contributions`` is the list of them. With
            sliders, a widget.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            As `energy`, if the Hamiltonian is driven, which isn't supported, or if there are too many paths.

        Examples
        --------
        >>> frame.explain(a, b, {omega_1: 5, omega_2: 5.3, alpha: 0.25, J: 0.005})  # ZZ of two transmons
        The states are |a b⟩. 2 paths cancel each other and are left out.
        Order  Path                Contribution  Mixing
        2      |11⟩ → |02⟩ → |11⟩  −0.001        ⚠ 0.14
        2      |11⟩ → |20⟩ → |11⟩  +9.09e-05     0.013
               Sum                 −0.000909
        """
        solved_order = self.__check_solved()
        if self.__do_time_dependent:
            raise ValueError("`explain` can't explain driven Hamiltonians yet.")
        values = self._values(values)
        if has_ranges(values):
            return with_sliders(lambda chosen: display(self.explain(x, y, chosen, order)), values)
        states: list[tuple[Any, int]]
        if y is None:
            if isinstance(x, (BosonOp, RDBasis)):
                raise ValueError("`explain` needs two modes or subspaces, or a state such as {a: 1}.")
            states = [(x, 1)]
        else:
            states = [({x: 2} if x == y else {x: 1, y: 1}, 1), ({x: 1}, -1), ({y: 1}, -1), ({}, 1)]
        orders = range(solved_order + 1) if order is None else range(order, order + 1)
        starts: dict[Any, int] = {}
        for state, factor in states:
            for k in orders:
                self.__energy(state, k)  # it must have one
            index, bosons = self._state(state)
            start = index, tuple(bosons.values())
            starts[start] = starts.get(start, 0) + factor

        dims = [subspace.dim for subspace in self.subspaces or []]
        labels = [str(subspace.name) for subspace in self.subspaces or []]
        if not dims and self.__Hs[0].expr[0].fn.rows > 1:
            dims, labels = [self.__Hs[0].expr[0].fn.rows], ["row"]
        labels += [str(mode_of(N).name) for N in self.__structure]

        def name(state: tuple[int, tuple[int, ...]]) -> str:
            numbers = [*map(int, np_unravel_index(state[0], dims) if dims else []), *state[1]]
            return f"|{(',' if max(numbers) > 9 else '').join(map(str, numbers))}⟩"

        couplings = {k: self.__Hs.get(k, Expression()) + self.__Vs.get(k, Expression()) for k in range(1, orders.stop)}
        numbers = {
            symbol: sympify(float(value)) if isinstance(value, np_ndarray) else sympify(value)
            for symbol, value in ({hbar: 1, **values} if values else {}).items()
        }
        return explanation(Paths(self.__Hs[0], couplings), starts, orders, numbers, name, labels)

    @overload
    def project_bosons(
        self, n: int | Expr | dict[BosonOp, Any] = 0, order: int | None = None, return_form: None = None
    ) -> Expr | Matrix: ...
    @overload
    def project_bosons(
        self, n: int | Expr | dict[BosonOp, Any] = 0, order: int | None = None, *, return_form: Literal["operator"]
    ) -> Expr: ...
    @overload
    def project_bosons(
        self, n: int | Expr | dict[BosonOp, Any] = 0, order: int | None = None, *, return_form: Literal["matrix"]
    ) -> Matrix | Any: ...
    @overload
    def project_bosons(
        self,
        n: int | Expr | dict[BosonOp, Any] = 0,
        order: int | None = None,
        return_form: Literal["operator", "matrix"] = ...,
    ) -> Any: ...
    def project_bosons(
        self,
        n: int | Expr | dict[BosonOp, Any] = 0,
        order: int | None = None,
        return_form: Literal["operator", "matrix"] | None = None,
    ) -> Any:
        """
        Returns the effective Hamiltonian in a state with a fixed number of bosons, ``<n| H_eff |n>``.

        What remains acts on the finite subspaces only: number operators become numbers, and terms that change the
        number of bosons drop out. Much faster than substituting into the result of `get_H`, which multiplies out
        all bosonic operators first.

        Parameters
        ----------
        n : int, Expr or dict, optional
            The number of bosons in every mode, or ``{a: n_a, b: n_b}`` with one for each mode. It may be a symbol
            (default is 0, the vacuum).
        order : int, optional
            Only the term of this perturbative order (default is None: the sum of all orders).
        return_form : str, optional
            'operator' or 'matrix' (default is None: 'matrix' for a matrix Hamiltonian without subspaces, else
            'operator').

        Returns
        -------
        Expr or Matrix
            The projected Hamiltonian.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If `return_form` is another form, `n` is negative or not an integer, `n` doesn't have exactly the modes
            of the Hamiltonian, `order` was not solved for, or an energy denominator vanishes in this state.

        Examples
        --------
        >>> frame.solve(max_order=2).project_bosons(0)  # the vacuum
        >>> frame.project_bosons({a: 1, b: 0}, order=2)
        """
        self.__check_solved()
        return_form = self.__return_form if return_form is None else return_form
        if return_form not in ("operator", "matrix"):
            raise ValueError("Invalid return form. Please choose either: operator or matrix.")

        modes = [mode_of(N) for N in self.__structure]
        numbers = (
            {a: sympify(value) for a, value in n.items()} if isinstance(n, dict) else dict.fromkeys(modes, sympify(n))
        )
        if set(numbers) != set(modes):
            raise ValueError(f"n must have a number for each mode of the Hamiltonian ({modes}), not {list(numbers)}.")
        shape = self.__Hs_final[0].expr[0].fn.shape
        result = sp_zeros(*shape) if return_form == "matrix" and shape[0] > 1 else S.Zero
        for k in self.__Hs_final if order is None else [order]:
            fn = self.__at_numbers(numbers, k)
            if not fn.is_zero_matrix:
                # each order on its own, as in get_H (added up first, they would end up in one large fraction)
                result += self.__prepare_result(Expression([MulGroup(fn)]), return_form)
        return result

    def lambdify(
        self,
        args: Sequence[Expr | str],
        bosons: int | Mapping[BosonOp, int] = 10,
        operator: Expr | Matrix | None = None,
        modules: Literal["numpy", "jax"] = "numpy",
    ) -> Callable[..., Any]:
        """
        Returns a fast numerical function for the matrix of the effective Hamiltonian.

        Parameters
        ----------
        args : list of Symbol
            The arguments of the function: all symbols without a value, or their names, and the time t if H is driven.
            `hbar` is 1 unless it is one of them.
        bosons : int or dict, optional
            The number of states of every mode, or ``{a: 10, b: 5}`` with one for each mode (default is 10: the states
            with 0 to 9 bosons).
        operator : Expr or Matrix, optional
            An operator to use instead of the Hamiltonian, such as an observable. It is transformed into the effective
            frame, as with `rotate` (default is None: the effective Hamiltonian).
        modules : str, optional
            'numpy', or 'jax' for a function that can be differentiated and compiled (default is 'numpy').

        Returns
        -------
        callable
            The function. For arrays as arguments it returns one matrix for each value, in the last two dimensions.
            The states are ordered as in a tensor product of the subspaces, then the modes sorted by name.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ValueError
            If `args` lacks a symbol, or `bosons` a mode.

        Notes
        -----
        Where an energy denominator vanishes, the result is infinite or nan. With 'jax' that can also happen if only the
        gap to a state with a negative number of bosons vanishes, which doesn't exist.

        Examples
        --------
        >>> H = frame.lambdify([omega, g])
        >>> np.linalg.eigvalsh(H(np.linspace(4, 6, 1000), 0.05))  # the energies for 1000 values of omega
        >>> qutip.Qobj(H(5, 0.05), dims=[[2, 10], [2, 10]])  # for a spin and one mode
        """
        solved_order = self.__check_solved()
        numbers = self.__numbers_of_states(bosons)
        args = [self._symbol(arg, operator.free_symbols if operator is not None else ()) for arg in args]
        if operator is None:
            expression = merged(sum(self.__Hs_final.values(), Expression()))
        else:
            expression = self.__rotated(operator, solved_order)
        if self.__eigenbasis is not None:
            expression = self.__eigenbasis.back(expression)
        return matrix_function(expression, args, numbers, modules)

    @overload
    def rotate(
        self, expr: Expr | Matrix, max_order: int | None = None, return_form: None = None, extract_ns: bool = False
    ) -> Expr | Matrix: ...
    @overload
    def rotate(
        self,
        expr: Expr | Matrix,
        max_order: int | None = None,
        *,
        return_form: Literal["operator"],
        extract_ns: bool = False,
    ) -> Expr: ...
    @overload
    def rotate(
        self,
        expr: Expr | Matrix,
        max_order: int | None = None,
        *,
        return_form: Literal["matrix"],
        extract_ns: bool = False,
    ) -> Matrix | Any: ...
    @overload
    def rotate(
        self, expr: Expr | Matrix, max_order: int | None = None, return_form: ReturnForm = ..., extract_ns: bool = False
    ) -> Any: ...
    def rotate(
        self,
        expr: Expr | Matrix,
        max_order: int | None = None,
        return_form: ReturnForm | None = None,
        extract_ns: bool = False,
    ) -> Any:
        """
        Transforms an operator into the effective frame: U expr U^dagger, up to `max_order`. The result is not stored.

        For observables, couplings and any other operator. The Hamiltonian is special if it is driven, that is, if it
        depends on the time: U then depends on the time too, and the effective Hamiltonian has a term that no other
        operator has::

            H_eff = U H U^dagger + I*hbar * dU/dt * U^dagger

        `get_H` includes it, `rotate` never does. For a driven Hamiltonian ``rotate(H)`` is therefore **not** the
        effective Hamiltonian: use `get_H`. Without a drive the two are the same.

        Parameters
        ----------
        expr : Expr or Matrix
            The operator to rotate, written like the Hamiltonian (with the same subspaces and bosonic operators, or
            as a matrix of the same size).
        max_order : int, optional
            The maximum order of the result; it can't exceed the order solved for (default is None: that order).
        return_form : str, optional
            The form of the result: 'operator', 'matrix', 'dict', 'dict_operator' or 'dict_matrix', as in `get_H`
            (default is None: the frame's default form).
        extract_ns : bool, optional
            If True, the bosonic operators of the orders above zero are rewritten with the number operators on the
            left, as in `solve` (default is False).

        Returns
        -------
        Expr, Matrix or dict
            The rotated operator in the specified form.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        KeyError
            If `max_order` is higher than the order solved for.
        ValueError
            If `return_form` is not one of the forms above, or `expr` contains operators that SymPT doesn't know.

        Examples
        --------
        >>> frame.solve(max_order=2).rotate(sx)  # what sx looks like in the effective frame
        >>> frame.get_H()  # the effective Hamiltonian: not frame.rotate(H) if H is driven
        """
        solved_order = self.__check_solved()
        if max_order is None:
            max_order = solved_order

        form: str = self.__return_form if return_form is None else return_form
        result = from_number_form(self.__rotated(expr, max_order), extract_ns)

        if "dict" in form:
            extra = form.split("_")[1] if "_" in form else self.__return_form
            form = f"dict_{extra}"

        return self.__prepare_result(result, form, disable=not self.verbose)

    def __rotated(self, expr: Expr | Matrix, max_order: int) -> Expression:
        """Returns U expr U^dagger in the number form (see `rotate`)."""
        refuse_unknown_operators(expr)
        if self.__do_time_dependent:
            expr = drives_as_exponentials(expr)  # like U, so that they can cancel
        Os = self.__orders_of(expr)
        if self.__eigenbasis is not None:
            Os = {k: self.__eigenbasis.finish(self.__eigenbasis.into(part)) for k, part in Os.items()}

        H_rotated = {0: Os.get(0, Expression())}

        for order in progress(range(1, max_order + 1), desc="Rotating the expression", disable=not self.verbose):
            H_rotated_order = [
                Os.get(order, Expression()),
                (self.__Up[order] * Os.get(0, Expression())),
                (Os.get(0, Expression()) * self.__Upc[order]),
            ]

            for i, j in list(T(order, 2)):
                H_rotated_order.append(
                    self.__Up.get(i, Expression()) * Os.get(0, Expression()) * self.__Upc.get(j, Expression())
                )
                H_rotated_order.append(self.__Up.get(i, Expression()) * Os.get(j, Expression()))
                H_rotated_order.append(Os.get(i, Expression()) * self.__Upc[j])

            for i, j, k in list(T(order, 3)):
                H_rotated_order.append(
                    self.__Up.get(i, Expression()) * Os.get(j, Expression()) * self.__Upc.get(k, Expression())
                )

            H_rotated[order] = sum(H_rotated_order, Expression())

        return sum(H_rotated.values(), Expression()).simplify()
