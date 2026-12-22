"""
Title: Utils for sympt package
Date: 24 December 2024
Authors:
- Giovanni Francesco Diotallevi
- Irving Leander Reascos Valencia

DOI: https://doi.org/10.48550/arXiv.2412.10240

Description:
------------
This module contains utility functions that support the SymPT package: finding the perturbative order of terms,
counting bosons, turning expressions into multiplicative groups (`MulGroup`), applying commutation relations,
and helpers for the solver and for displaying results.

Functions:
----------
1. `get_order`: Determines the perturbative order and the kind (finite, infinite, other) of a factor.
2. `group_by_order`: Groups the terms of an expression or matrix by their perturbative order.
3. `get_count_boson`: Returns how much a bosonic factor changes the boson number.
4. `count_bosons`: Counts the net change of the boson number of each bosonic mode in a term.
5. `count_bosonic_subspaces`: Gives each bosonic mode of a Hamiltonian an index.
6. `domain_expansion`: Turns a term grouped by `group_by_order` into a `MulGroup`.
7. `apply_substitutions`: Applies substitutions to the bosonic (infinite) part of an expression.
8. `apply_commutation_relations`: Applies commutation relations to the bosonic (infinite) part of an expression.
9. `extract_ns`: Rewrites bosonic operators so that number operators stand to the left.
10. `separate_diagonal_off_diagonal`: Separates diagonal and off-diagonal terms in an expression.
11. `get_block_mask`: Creates a mask selecting the couplings between different blocks.
12. `memoized`: A memoization decorator for caching function results.
13. `commutator`: Computes the commutator of two operators.
14. `create_nest_commute`: Creates a memoized function for nested commutators.
15. `display_dict`: Displays a dictionary of expressions in LaTeX.
16. `group_by_operators`: Groups terms in an expression by quantum operators.
17. `get_perturbative_expression`: Splits an expression into `Expression` objects by perturbative order.
18. `extract_frequencies`: Returns the factor multiplying t in the exponent of a time-dependent term.
19. `partitions`: Generates ordered tuples of integers that sum to n.
20. `T`: Generates the ordered tuples of a given length of positive integers that sum to a given order.
21. `P`: Generates the ordered tuples of positive integers of any length that sum to a given order.

Dependencies:
-------------
See `dependencies` in pyproject.toml.
"""

from __future__ import annotations

# Standard library imports
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from itertools import product
from math import comb, factorial
from typing import Any

# Third-party imports
from IPython.display import Math, display
from numpy import all as np_all
from numpy import array as np_array
from numpy import block as np_block
from numpy import logical_not as np_logical_not
from numpy import ndarray as np_ndarray
from numpy import nonzero as np_nonzero
from numpy import ones as np_ones
from numpy import zeros as np_zeros
from sympy import (
    Add,
    Basic,
    Dummy,
    Expr,
    ImmutableDenseMatrix,
    Matrix,
    Mul,
    Number,
    Pow,
    S,
    Symbol,
    conjugate,
    cos,
    exp,
    latex,
    sin,
    sympify,
)
from sympy import diag as sp_diag
from sympy import factor_terms as sp_factor_terms
from sympy.physics.quantum import Dagger, Operator
from sympy.physics.quantum.boson import BosonOp

# Local application/library imports
from sympt.classes import Expression, MulGroup, RDBasis, RDOperator, RDSymbol, get_matrix, t
from sympt.compat import warn_renamed

"""
---------------------------------------------------------------------------------------------------------------------------------------
                                                        GROUP BY ORDER
---------------------------------------------------------------------------------------------------------------------------------------
"""


def get_order(factor: Basic | complex) -> tuple[Any, tuple[str, Expr | None]]:
    """
    Determines the perturbative order of a factor, and which kind of factor it is.

    The order is carried by the symbols: numbers and operators have order 0. A power has the order of its base times
    the exponent, a product the sum of the orders of its factors, and a sum the order shared by all its terms.
    A sine has the order of its argument, the leading term of its Taylor expansion, while exponentials and cosines
    start at 1 and have order 0. Any other function (log, tan, ...) has order 0 if it only depends on unperturbed
    parameters.

    Parameters
    ----------
    factor : Expr, int, float or complex
        The factor to evaluate.

    Returns
    -------
    tuple
        The order and the kind of the factor: ``('finite', None)`` for a finite-dimensional operator,
        ``('infinite', key)`` for a bosonic operator, where ``key`` is the number operator ``Dagger(a) * a`` of its
        mode, and ``('other', None)`` for anything else. A power has the kind of its base.

    Raises
    ------
    TypeError
        If the factor is not a scalar expression or a number.
    ValueError
        If an exponential, sine, cosine, conjugate, sum or product contains operators (such as the base of
        1/(a + x)), if a sum has terms of different orders, or if the factor is another function of perturbative
        parameters (such as log(g)).
    """
    if isinstance(factor, (int, float, complex, Number)):
        return 0, ("other", None)
    if not isinstance(factor, Expr):
        raise TypeError(f"The order of {factor} is not defined: it is a {type(factor).__name__}, not an expression.")

    if isinstance(factor, RDSymbol):
        return factor.order, ("other", None)
    if isinstance(factor, Symbol):
        return 0, ("other", None)

    if isinstance(factor, RDOperator):
        return 0, ("finite", None)
    if isinstance(factor, BosonOp):
        return 0, ("infinite", Dagger(factor) * factor if factor.is_annihilation else factor * Dagger(factor))

    if isinstance(factor, (exp, cos, sin)):
        order, (kind, _) = get_order(factor.args[0])
        if kind != "other":
            raise ValueError("Functions of operators are not yet supported.")
        return order if isinstance(factor, sin) else 0, ("other", None)

    if isinstance(factor, Pow):
        order, kind = get_order(factor.base)
        return order * factor.exp, kind

    if isinstance(factor, conjugate):
        if factor.has(Operator):
            raise ValueError("Conjugates of operators are not yet supported.")
        return get_order(factor.args[0])

    # what remains is a sum or a product, such as the base of a power, or another function
    operators = list(factor.atoms(BosonOp) | factor.atoms(RDOperator))
    if operators:
        raise ValueError(f"The Hamiltonian contains non-integer or non-positive powers of the operators {operators}.")

    if isinstance(factor, Mul):
        return sum(get_order(arg)[0] for arg in factor.args), ("other", None)

    if isinstance(factor, Add):
        orders = {get_order(arg)[0] for arg in factor.args}
        if len(orders) > 1:
            raise ValueError(
                f"The Hamiltonian contains non-integer or non-positive powers of the sum of terms with different orders: {orders}. Thus, the order of {factor} is ambiguous."
            )
        return orders.pop(), ("other", None)

    # of a perturbative parameter, another function has no single order (log(g) is not a power of g)
    if all(get_order(symbol)[0] == 0 for symbol in factor.free_symbols):
        return 0, ("other", None)
    raise ValueError(
        f"The order of {factor} is not defined: it is a function of perturbative parameters. "
        "Expand it in powers of them first (for example with sympy's series)."
    )


def group_by_order(expr: Expr | Matrix) -> dict[Any, list[dict[str, Any]]]:
    """
    Groups the terms of an expression by their perturbative order, splitting each term's factors into
    scalar factors, finite operators and bosonic (infinite) operators.

    Parameters
    ----------
    expr : Expr or Matrix
        The expression to group. It is expanded first. The elements of a matrix are grouped one by one, and a
        projector (a matrix of the same shape with a single 1 at the element's position) is appended to the 'other'
        factors of their terms.

    Returns
    -------
    dict
        A dictionary mapping each order (the sum of the orders of a term's factors) to the list of its terms:

        {order: [{'other': [other_factors], 'finite': [finite_operators],
                  'infinite': {number_operator: [bosonic_factors]}}, ...]}

        The bosonic factors are grouped by the number operator of their mode, in the order they appear.

    Raises
    ------
    TypeError
        If `expr` is neither an expression nor a matrix.
    """
    # matrices first: an ImmutableDenseMatrix is also an Expr
    if isinstance(expr, (Matrix, ImmutableDenseMatrix)):
        return _group_matrix_by_order(Matrix(expr))
    if not isinstance(expr, Expr):
        raise TypeError(f"Only expressions and matrices can be grouped by order, not {type(expr).__name__}.")

    terms = expr.expand().as_ordered_terms()  # Expand and get ordered terms from the expression to group
    result = {}
    for term in terms:  # Iterate over the terms to group them by order
        order = 0  # Initialize the order for the current term
        factors = term.as_ordered_factors()  # Get the factors of the term
        # Initialize the result dictionary. Finite contains the finite operators, infinite the bosonic operators
        # (by the number operator of their mode) and other the rest of the factors.
        result_dict: dict[str, Any] = {"other": [], "finite": [], "infinite": {}}
        for factor in factors:
            factor_order, (factor_type, factor_key) = get_order(
                factor
            )  # Get the order and classification of the factor
            order += factor_order  # Add the factor order to the current term order
            if factor_type == "infinite":  # If the factor is infinite, add it to the infinite dictionary
                result_dict[factor_type][factor_key] = result_dict[factor_type].get(factor_key, []) + [
                    factor
                ]  # Add the factor to the corresponding key
                continue
            # Add the factor to the corresponding type
            result_dict[factor_type].append(factor)

        # Add the term to the corresponding order in the result dictionary
        result[order] = result.get(order, []) + [result_dict]
    return result


def _group_matrix_by_order(expr: Matrix) -> dict[Any, list[dict[str, Any]]]:
    """
    Groups the terms of the elements of a matrix by their perturbative order, for ``group_by_order``.

    Parameters
    ----------
    expr : Matrix
        The matrix to group.

    Returns
    -------
    dict
        A dictionary mapping each order to the list of its terms, as for an expression:

        {order: [{'other': [other_factors, projector], 'finite': [finite_operators],
                  'infinite': {number_operator: [bosonic_factors]}}, ...]}
    """
    result = {}
    expr_non_zeros = np_nonzero(expr)
    for i, j in zip(*expr_non_zeros):
        projector = Matrix.zeros(expr.rows, expr.cols)
        projector[i, j] = 1
        terms = group_by_order(expr[i, j])
        for order, term in terms.items():
            for factor in term:
                factor["other"].append(projector)
            result[order] = result.get(order, []) + term
    return result


"""
---------------------------------------------------------------------------------------------------------------------------------------
                                                        COUNT BOSONS
---------------------------------------------------------------------------------------------------------------------------------------
"""


def get_count_boson(factor: Expr | complex) -> int | Expr:
    """
    Returns how much a factor changes the boson number.

    Parameters
    ----------
    factor : Expr, int, float or complex
        A bosonic operator, a power of one, or a factor without operators.

    Returns
    -------
    int or Expr
        +1 for a creation operator, -1 for an annihilation operator, the count of the base times the exponent for a
        power, and 0 for a factor without operators.

    Raises
    ------
    TypeError
        If the factor is something else, such as a product of operators.
    ValueError
        If the factor is a conjugate that contains operators.
    """
    if isinstance(factor, BosonOp):
        return -1 if factor.is_annihilation else 1
    if isinstance(factor, Pow):
        return get_count_boson(factor.base) * factor.exp
    if isinstance(factor, conjugate) and factor.has(Operator):
        raise ValueError("Conjugates of operators are not yet supported.")
    if isinstance(factor, (int, float, complex)) or (isinstance(factor, Expr) and not factor.has(Operator)):
        return 0
    raise TypeError(f"Cannot count the bosons of {factor}: it is not a power of a bosonic operator.")


def count_bosons(factors: Mapping[Expr, Sequence[Expr]], structure: Mapping[Expr, int] = {}) -> np_ndarray:
    """
    Counts the net change of the boson number of each bosonic mode in a set of bosonic factors.

    Parameters
    ----------
    factors : dict
        The bosonic factors grouped by the number operator of their mode, as in the 'infinite' part of a term
        from ``group_by_order``.
    structure : dict, optional
        A dictionary mapping the number operator of each mode to its index, as from ``count_bosonic_subspaces``
        (default is an empty dictionary).

    Returns
    -------
    ndarray
        An array of floats with, for each mode, the number of creation minus the number of annihilation operators.
    """
    result = np_zeros(len(structure))
    for subspace, operators in factors.items():
        # factors = {number operator of the mode: [factor1, factor2, ...]}
        for operator in operators:
            result[structure[subspace]] += get_count_boson(operator)
    return result


def count_bosonic_subspaces(H: Expr | Matrix) -> dict[Expr, int]:
    """
    Finds the distinct bosonic modes (subspaces) of a Hamiltonian and gives each an index.

    Parameters
    ----------
    H : Expr or Matrix
        The Hamiltonian.

    Returns
    -------
    dict
        A dictionary mapping the number operator ``Dagger(a) * a`` of each mode to a unique index, from 0.
    """
    count = 0
    structure = {}
    # sorted by name: a set's order changes from run to run (hash randomization), and with it the order of the modes
    # and of every result built on them
    for a in sorted(H.atoms(BosonOp), key=lambda op: (str(op.name), not op.is_annihilation)):
        # a and its creation operator share the key: the number operator of their mode
        key = Dagger(a) * a if a.is_annihilation else a * Dagger(a)
        if key in structure:  # If the key is already in the structure, continue
            continue
        # Add the key to the structure with the current count
        structure[key] = count
        count += 1  # Increment the count

    # The keys are the number operators of the modes, the values the index of each mode.
    return structure


"""
---------------------------------------------------------------------------------------------------------------------------------------
                                                        CREATE MULGROUPS
---------------------------------------------------------------------------------------------------------------------------------------
"""


def domain_expansion(
    term: Mapping[str, Any], structure: Mapping[Expr, int] = {}, subspaces: Sequence[RDBasis] | None = None
) -> tuple[MulGroup, bool]:
    """
    Returns the MulGroup of a term grouped by ``group_by_order``.

    Parameters
    ----------
    term : dict
        ``{'other': [...], 'finite': [...], 'infinite': {number_operator: [...]}}``: the scalar factors, the finite
        operators and the bosonic factors (grouped by the number operator of their mode) of the term.
    structure : dict, optional
        A dictionary mapping the number operator of each bosonic mode to its index, as from
        ``count_bosonic_subspaces`` (default is an empty dictionary).
    subspaces : list of RDBasis, optional
        The finite subspaces. If not given (default is None), the finite operators of the term are left out and
        the MulGroup's function is the product of the scalar factors alone.

    Returns
    -------
    tuple
        The MulGroup (scalar factors times the matrix of the finite operators, the product of the bosonic factors of
        each mode, the boson count of each mode, and the number operators) and a boolean telling whether the term is
        diagonal: it changes no boson number and, with subspaces, its finite matrix is diagonal.
    """

    # Net change of each mode's boson number; without bosonic modes there is nothing to change (diagonal)
    delta = count_bosons(term["infinite"], structure) if structure != {} else np_array([0])
    # Check if the infinite part is diagonal
    is_infinite_diagonal = bool(np_all(delta == 0))
    # One entry per mode, 1 (the identity) where the term has no operator of that mode; [1] without bosonic modes
    infinite_operators_array = np_ones(len(structure), dtype=object) if structure != {} else np_array([1])

    # Iterate over the infinite operators
    for number_op, operators in term["infinite"].items():
        # Add the operator to the corresponding index in the infinite operators array
        infinite_operators_array[structure[number_op]] = Mul(*operators)

    # Get the keys of the structure as an array
    Ns = np_array(list(structure.keys()))

    if not subspaces:
        # Return the MulGroup with the other factors, infinite operators, boson count, and number operators
        return MulGroup(Mul(*term["other"]), infinite_operators_array, delta, Ns), is_infinite_diagonal

    finite_matrix = get_matrix(term["finite"], subspaces)  # Get the finite matrix
    # Check if the finite matrix is diagonal
    is_finite_diagonal = finite_matrix.is_diagonal()

    # Get the other factors of the term
    other_factors = Mul(*term["other"])

    return MulGroup(
        other_factors * finite_matrix, infinite_operators_array, delta, Ns
    ), is_infinite_diagonal and is_finite_diagonal


"""
---------------------------------------------------------------------------------------------------------------------------------------
                                                APPLY COMMUTATION RELATIONS
---------------------------------------------------------------------------------------------------------------------------------------
"""


def is_normal_ordering(rules: tuple[tuple[Expr, Expr], ...]) -> bool:
    """
    Checks whether substitutions are exactly the commutation relations ``a * Dagger(a) -> Dagger(a) * a + 1``.

    Parameters
    ----------
    rules : tuple
        The substitutions, as pairs ``(old, new)``.

    Returns
    -------
    bool
        True if they are.
    """
    for old, new in rules:
        factors = old.args if isinstance(old, Mul) else ()
        if len(factors) != 2 or not isinstance(factors[0], BosonOp) or not factors[0].is_annihilation:
            return False
        if factors[1] != Dagger(factors[0]) or new != Dagger(factors[0]) * factors[0] + 1:
            return False
    return True


def normal_ordered(operator: Expr) -> Expr | None:
    """
    Writes a product of the bosonic operators of one mode as a sum of ``Dagger(a)**p * a**q``.

    Uses ``a**m * Dagger(a)**n = sum_k k! C(m, k) C(n, k) Dagger(a)**(n - k) * a**(m - k)`` factor by factor.

    Parameters
    ----------
    operator : Expr
        A product of powers of ``a`` and ``Dagger(a)``.

    Returns
    -------
    Expr or None
        The sum, or None if the expression is anything else (a sum, or operators of several modes).
    """
    a = None
    terms = {(0, 0): 1}  # {(p, q): coefficient} of Dagger(a)**p * a**q
    prefactor = 1
    for factor in operator.as_ordered_factors():
        if not factor.has(BosonOp):
            prefactor *= factor
            continue
        base, n = factor.as_base_exp()
        if not isinstance(base, BosonOp) or not (n.is_Integer and n > 0) or (a is not None and base.name != a.name):
            return None
        a, n = BosonOp(base.name), int(n)
        ordered = {}
        for (p, q), coeff in terms.items():
            if base.is_annihilation:
                ordered[p, q + n] = ordered.get((p, q + n), 0) + coeff
                continue
            for k in range(min(q, n) + 1):
                key = (p + n - k, q - k)
                ordered[key] = ordered.get(key, 0) + coeff * factorial(k) * comb(q, k) * comb(n, k)
        terms = ordered
    if a is None:
        return operator
    return Add(*[prefactor * coeff * Dagger(a) ** p * a**q for (p, q), coeff in terms.items()])


@lru_cache(maxsize=2**14)
def substituted_terms(operator: Expr, rules: tuple[tuple[Expr, Expr], ...]) -> tuple[tuple[Expr, Expr], ...]:
    """
    Applies substitutions to one entry of an infinite part, until it no longer changes, and splits it into terms.

    The same few products of operators come up again and again, so the results are cached.

    Parameters
    ----------
    operator : Expr
        The bosonic operators of one mode.
    rules : tuple
        The substitutions, as pairs ``(old, new)``.

    Returns
    -------
    tuple
        The terms, as pairs of a numerical coefficient and the operators.
    """
    if not operator.has(BosonOp):
        return ((S.One, operator),)
    result = None
    if is_normal_ordering(rules):
        modes = {op.name for old, _ in rules for op in old.atoms(BosonOp)}
        if not {op.name for op in operator.atoms(BosonOp)} <= modes:
            return tuple(term.as_coeff_Mul() for term in operator.as_ordered_terms())
        result = normal_ordered(operator)
    if result is None:
        result = operator.subs(rules).expand()
        while result != operator:  # a substitution can create new matches for the others
            operator, result = result, result.subs(rules).expand()
    return tuple(term.as_coeff_Mul() for term in result.as_ordered_terms())


def apply_substitutions(expr: Expression, subs: Mapping[Expr, Expr]) -> Expression:
    """
    Applies substitutions to the infinite (bosonic) part of each MulGroup of an expression.

    The substitutions are applied, and the result expanded, until the infinite part no longer changes (so
    substitutions that keep changing it never return). Each entry of the infinite part is then split into its
    terms, and every combination of one term per entry becomes a MulGroup, with the numerical coefficients of
    the terms moved into its function. The boson counts and number operators are kept.

    Parameters
    ----------
    expr : Expression
        The expression to which the substitutions are applied.
    subs : dict
        The substitutions ``{old: new}``, such as commutation relations or the rules from ``extract_ns``.

    Returns
    -------
    Expression
        A new expression after applying the substitutions.
    """

    rules = tuple(subs.items())
    groups = []
    for group in expr.expr:
        # the terms of each entry of the infinite part, and every combination of one term per entry
        for combination in product(*[substituted_terms(sympify(x), rules) for x in group.inf]):
            coeff = Mul(*[coeff for coeff, _ in combination])
            inf = np_array([term for _, term in combination], dtype=object)
            fn = group.fn if coeff == 1 else group.fn * coeff
            groups.append(MulGroup(fn, inf, group.delta, group.Ns, group.is_time_dependent))

    return Expression(np_array(groups, dtype=object))


def apply_substituitions(expr: Expression, subs: Mapping[Expr, Expr]) -> Expression:
    """
    The old spelling of `apply_substitutions`, still accepted with a ``FutureWarning``.
    """
    warn_renamed("apply_substituitions", "apply_substitutions")
    return apply_substitutions(expr, subs)


def apply_commutation_relations(expr: Expression, commutation_relations: Mapping[Expr, Expr]) -> Expression:
    """
    Applies commutation relations to the infinite (bosonic) part of a given expression.

    The same as ``apply_substitutions`` with the commutation relations as substitutions.

    Parameters
    ----------
    expr : Expression
        The expression to which commutation relations are applied.
    commutation_relations : dict
        The commutation relations as substitutions ``{old: new}``.

    Returns
    -------
    Expression
        A new expression after applying the commutation relations.
    """
    return apply_substitutions(expr, commutation_relations)


def extract_ns(expr: Expression, structure: Mapping[Expr, int]) -> tuple[Expression, dict[Expr, Expr]]:
    """
    Rewrites the infinite part of an expression so that the number operators stand to the left.

    For each bosonic mode with number operator N = Dagger(a) * a, the rule
    ``Dagger(a)**2 * a -> (N - 1) * Dagger(a)`` (from Dagger(a) N = (N - 1) Dagger(a)) is applied with
    ``apply_substitutions``.

    Parameters
    ----------
    expr : Expression
        The expression to rewrite.
    structure : dict
        A dictionary mapping the number operator of each bosonic mode to its index, as from
        ``count_bosonic_subspaces``.

    Returns
    -------
    tuple
        The rewritten expression and the rules applied, ``{Dagger(a)**2 * a: (N - 1) * Dagger(a)}``. Without
        bosonic modes (an empty structure), the expression unchanged and an empty dictionary.
    """

    if structure == {}:
        return expr, {}

    Ns = np_array(list(structure.keys()))
    Ads, As = np_array([N.as_ordered_factors() for N in Ns]).T

    ns_comm = dict(zip(Ads**2 * As, (Ns - 1) * Ads))

    return apply_substitutions(expr, ns_comm), ns_comm


"""
---------------------------------------------------------------------------------------------------------------------------------------
                                                FULL DIAGONALIZATION
---------------------------------------------------------------------------------------------------------------------------------------
"""


def separate_diagonal_off_diagonal(expr: Expression) -> tuple[Expression, Expression]:
    """
    Separates diagonal and off-diagonal terms in the given expression.

    A MulGroup is diagonal where it changes no boson number and its function's matrix element is on the diagonal;
    MulGroups that change a boson number are off-diagonal as a whole.

    Parameters
    ----------
    expr : Expression
        The expression to analyze.

    Returns
    -------
    tuple
        Two Expression objects: the off-diagonal terms first, then the diagonal terms.
    """
    mul_groups = expr.expr
    if len(mul_groups) == 0:
        return Expression(), Expression()

    deltas = np_all(np_array([group.delta for group in mul_groups]) == 0, axis=1)

    diagonal_expr = Expression()
    not_diagonal_expr = Expression(mul_groups[np_logical_not(deltas)])

    for group in mul_groups[deltas]:
        diagonal_fn = sp_diag(*group.fn.diagonal())
        off_diagonal_fn = group.fn.copy()
        for i in range(group.fn.rows):
            off_diagonal_fn[i, i] = S.Zero

        diagonal_expr += group.with_fn(diagonal_fn, group.is_time_dependent)
        not_diagonal_expr += group.with_fn(off_diagonal_fn, group.is_time_dependent)

    return not_diagonal_expr, diagonal_expr


"""
---------------------------------------------------------------------------------------------------------------------------------------
                                                        EXTRA UTILS
---------------------------------------------------------------------------------------------------------------------------------------
"""


def get_block_mask(block_sizes: Sequence[int]) -> np_ndarray:
    """
    Creates a mask that selects the couplings between different blocks of a block-diagonal structure.

    The mask can be used as the finite part of a ``Block`` to eliminate every coupling between the blocks.

    Parameters
    ----------
    block_sizes : list of int
        The size of each diagonal block, in order.

    Returns
    -------
    numpy.ndarray
        A square matrix of floats with side ``sum(block_sizes)``: 1 where the row and column belong to different
        blocks, 0 inside the diagonal blocks.
    """

    # functions for generating blocks
    def block(i: int, j: int) -> np_ndarray:
        return np_ones((i, j))

    def zero(i: int, j: int) -> np_ndarray:
        return np_zeros((i, j))

    n = len(block_sizes)  # number of blocks
    structure = []

    for i in range(n):
        row = []
        for j in range(n):
            # Fill with zeros if i > j (lower triangle)
            if i > j:
                row.append(zero(block_sizes[i], block_sizes[j]))
            # Zeros on the diagonal blocks: couplings inside a block are kept
            elif i == j:
                row.append(zero(block_sizes[i], block_sizes[j]))
            # Fill with ones for upper triangle
            else:
                row.append(block(block_sizes[i], block_sizes[j]))
        structure.append(row)

    structure = np_block(structure)  # Convert to numpy block matrix

    structure = structure + structure.T  # Make symmetric: the lower triangle mirrors the upper one

    return structure


class memoized:
    """
    A decorator class for memoization of function results to improve performance by caching outputs.

    Results are cached by the positional arguments, which must be hashable; keyword arguments are not supported.
    A result of None is not cached, so the function is called again for those arguments.

    Parameters
    ----------
    func : callable
        The function to decorate.

    Attributes
    ----------
    func : callable
        The function being decorated.
    cache : dict
        A cache dictionary mapping the arguments to the computed results.
    """

    def __init__(self, func: Callable[..., Any]) -> None:
        self.func = func
        self.cache = {}

    def __call__(self, *args: Any) -> Any:
        """
        Calls the decorated function, returning cached results when available.

        Parameters
        ----------
        *args
            Positional arguments to pass to the function; they are the cache key.

        Returns
        -------
        object
            The return value of the function.
        """
        value = self.cache.get(args)
        if value is not None:
            return value
        else:
            value = self.func(*args)
            self.cache[args] = value
            return value


def commutator(A: MulGroup | Expression, B: MulGroup | Expression) -> Expression:
    """
    Computes the commutator [A, B] = A B - B A of two operators, simplified.

    Parameters
    ----------
    A : MulGroup or Expression
        The first operator.
    B : MulGroup or Expression
        The second operator.

    Returns
    -------
    Expression
        The resulting commutator.
    """
    return (A * B - B * A).simplify()


def create_nest_commute(Os_dicts: Any, Ss: Any) -> memoized:
    """
    Creates a memoized function for nested commutators of an operator with generators.

    Parameters
    ----------
    Os_dicts : sequence or dict of dict
        Operators by perturbative order: ``Os_dicts[Os_index][order]`` is the operator of that order. A missing
        order counts as 0.
    Ss : sequence or dict
        The generators by perturbative order: ``Ss[order]``.

    Returns
    -------
    memoized
        A function ``nest_commute(parts, Os_index)`` that returns
        ``[...[[O_{parts[0]}, S_{parts[1]}], S_{parts[2]}], ..., S_{parts[-1]}]`` with ``O = Os_dicts[Os_index]``.
        ``parts`` must be a tuple (it is a cache key) of at least two orders.
    """

    def nest_commute(parts: tuple[int, ...], Os_index: int) -> Expression:
        if len(parts) == 2:
            Os = Os_dicts[Os_index]
            return commutator(Os.get(parts[0], 0), Ss[parts[1]])
        return commutator(nest_commute(parts[:-1], Os_index), Ss[parts[-1]])

    return memoized(nest_commute)


def display_dict(dictionary: Mapping[Any, Any]) -> None:
    """
    Displays a dictionary in a notebook, such as the result of `group_by_operators`.

    Operators as keys give a table that also says what each of them does. For other keys, such as names, there is a line
    for each entry. The values are shown as they are.

    Parameters
    ----------
    dictionary : dict
        A dictionary with keys and values to be displayed. Keys that are Expression objects are simplified first.
    """
    from sympt.display import dict_html, plain_dict  # it needs this module

    if any(isinstance(key, (Expression, MulGroup)) for key in dictionary):  # the forms that the solver works with
        for key, value in dictionary.items():
            display(Math(f"{latex(key.simplify() if isinstance(key, Expression) else key)} : {latex(value)}"))
        return
    text = "\n".join(f"{key} : {value}" for key, value in dictionary.items())
    display({"text/html": dict_html(dictionary), "text/latex": plain_dict(dictionary), "text/plain": text}, raw=True)


def _add_boson_shift(shift: dict[Any, Any], operator: Expr, power: Any) -> None:
    """
    Adds how ``operator**power`` changes each boson number to ``shift`` (by mode name):
    a^dagger raises it by one, a lowers it by one.
    """
    if isinstance(operator, BosonOp):
        step = -1 if operator.is_annihilation else 1
        shift[operator.name] = shift.get(operator.name, 0) + step * power


def _move_left_of(function: Expr, shift: Mapping[Any, Any]) -> Expr:
    """
    Moves a function of number operators to the left of the operators that come before it in
    a term. An operator changing the boson number N_b by delta_b satisfies
    O f(N_b) = f(N_b - delta_b) O (for example a^dagger f(N) = f(N - 1) a^dagger), so each
    N_b in the function becomes N_b - delta_b: the same rule as ``MulGroup.__mul__``.

    Raises
    ------
    ValueError
        If the function contains ladder operators other than as number operators (such as
        1/(a + x)): it cannot be moved past operators of the same mode.
    """
    modes = {op.name for op in function.atoms(BosonOp)}
    if not any(shift.get(mode, 0) for mode in modes):
        return function
    numbers = {mode: Dummy(f"N_{mode}") for mode in modes}
    as_numbers = function
    for mode, n in numbers.items():
        a = BosonOp(mode)
        as_numbers = as_numbers.subs({Dagger(a) * a: n, a * Dagger(a): n + 1})
    if as_numbers.atoms(BosonOp):
        raise ValueError(
            f"group_by_operators cannot move {function} past the operators before it in its term: it is not a "
            "function of number operators. Write the term with such factors on the left."
        )
    return as_numbers.subs(
        {n: Dagger(BosonOp(mode)) * BosonOp(mode) - shift.get(mode, 0) for mode, n in numbers.items()}
    )


def group_by_operators(expr: Expr) -> dict[Any, Expr]:
    """
    Groups terms in the given expression by quantum operators.

    Functions of number operators (such as energy denominators 1/(a^dagger a + x)) go into
    the coefficient, in front of the operators: one standing after an operator is moved past
    it with N -> N - delta (a^dagger f(N) a = f(N - 1) a^dagger a).

    Parameters
    ----------
    expr : Expression
        The expression to analyze.

    Returns
    -------
    dict
        A dictionary mapping operator terms (1 for terms without operators) to their coefficients.
    """
    expr = expr.expand()
    result_dict = {}

    operators = list(expr.atoms(BosonOp)) + list(expr.atoms(RDOperator)) + list(expr.atoms(Operator))
    terms = expr.as_ordered_terms()
    factors_of_terms = [term.as_ordered_factors() for term in terms]

    def has_op(o: Expr) -> bool:
        return any([o.has(op) for op in operators])

    for term in factors_of_terms:
        # sympy's 1, not Python's: a term with nothing but operators has the coefficient 1, which must be an Expr too
        result_term = S.One
        result_coeff = S.One
        # how much the operators passed so far change each boson number (a^dagger +1, a -1)
        shift = {}
        for factor in term:
            if isinstance(factor, Pow):
                base, exp = factor.as_base_exp()
                if has_op(base) and exp > 0:
                    result_term *= base**exp
                    _add_boson_shift(shift, base, exp)
                    continue
                # a function of operators, such as an energy denominator 1/(a^dagger a + x):
                # it goes in front of the term, past the operators before it
                result_coeff *= _move_left_of(factor, shift)
                continue
            if has_op(factor):
                result_term *= factor
                _add_boson_shift(shift, factor, 1)
                continue
            result_coeff *= factor
        result_term = result_term.simplify() if isinstance(result_term, Mul) else result_term
        result_dict[result_term] = result_dict.get(result_term, S.Zero) + result_coeff

    return result_dict


def get_perturbative_expression(
    expr: Expr | Matrix, structure: Mapping[Expr, int], subspaces: Sequence[RDBasis] | None = None
) -> dict[int, Expression]:
    """
    Splits an expression into perturbative orders, each as a sum of multiplicative groups (MulGroup).

    Parameters
    ----------
    expr : Expr or Matrix
        The expression to expand perturbatively.
    structure : dict
        A dictionary mapping the number operator of each bosonic mode to its index, as from
        ``count_bosonic_subspaces``.
    subspaces : list of RDBasis, optional
        The finite subspaces (default is None). Ignored when ``expr`` is a matrix.

    Returns
    -------
    dict
        A dictionary mapping each order (int) to the simplified Expression of its terms.

    Raises
    ------
    ValueError
        If a term has a negative or a non-integer total order.
    """
    if isinstance(expr, Matrix) or isinstance(expr, ImmutableDenseMatrix):
        subspaces = None
    expr_ordered_dict = group_by_order(expr)
    orders = np_array(list(expr_ordered_dict.keys()))

    min_order = min(orders)
    if min_order < 0:
        term_negative = [Mul(*terms["other"]) for terms in expr_ordered_dict[min_order]]
        error_message = "The expression contains the terms ["
        error_message += ", ".join([f"{term}" for term in term_negative])
        error_message += f"] which have a total negative order {min_order}. Something in your definition may be wrong. Otherwise, consider redefining the unperturbed Hamiltonian."
        raise ValueError(error_message)

    is_integer_order = orders.astype(int) - orders

    if not np_all(is_integer_order == 0):
        error_message = "The Hamiltonian contains terms whose total perturbative order is not an integer: "
        non_integer_orders = orders[is_integer_order != 0]
        for order in non_integer_orders:
            term_non_integer = [Mul(*terms["other"]) for terms in expr_ordered_dict[order]]
            error_message += f"\nThe terms {term_non_integer} have a total order {order}."
        raise ValueError(error_message)

    result: dict[int, Expression] = {}
    for order, terms in expr_ordered_dict.items():
        # merged once at the end: doing it after every term took most of the time for a large matrix
        groups = [domain_expansion(term, structure, subspaces)[0] for term in terms]
        result[int(order)] = Expression(groups).simplify()

    return result


@lru_cache(maxsize=2**12)
def frequency_of(exponential: Any) -> Any:
    """Returns the factor multiplying the time in the exponent of an exponential (it contains t if there is none)."""
    return exponential.args[0].diff(t)


def extract_frequencies(term: Expr) -> Expr | int:
    """
    Returns the factor multiplying the time t in the exponent of a time-dependent term.

    For a term proportional to exp(I * omega * t) it returns I * omega (the solver multiplies it by -I * hbar to
    get the energy hbar * omega). With several exponentials, such as those of two drives, the factors add up.

    Parameters
    ----------
    term : Expr
        A single term (not a sum of terms).

    Returns
    -------
    Expr or int
        The coefficient of t in the exponent, or 0 if the term does not depend on t.

    Raises
    ------
    ValueError
        If the term depends on t in another way (such as t * x or t * exp(I * omega * t)).
    """
    frequency = 0
    factors = Mul.make_args(term)
    if any(factor.has(t) and not isinstance(factor, exp) for factor in factors):
        factors = Mul.make_args(sp_factor_terms(term))
    for factor in factors:
        if not factor.has(t):
            continue
        rate = frequency_of(factor) if isinstance(factor, exp) else t
        if rate.has(t):
            # not a periodic drive, and treating it as static would be wrong
            raise ValueError(f"The time dependence of {term} is not of the form exp(I*omega*t): not supported.")
        frequency += rate
    return frequency


"""
---------------------------------------------------------------------------------------------------------------------------------------
                                                        Generate Partitions
---------------------------------------------------------------------------------------------------------------------------------------
"""


def partitions(n: int) -> list[tuple[int, ...]]:
    """
    Generates every ordered tuple of positive integers that sums to n (the compositions of n), each once.

    The same tuples as ``P(n)``, in another order. (Before SymPT 1.3 every tuple appeared twice, once with a
    leading 0, and ``partitions(0)`` was ``[(0,)]``.)

    Parameters
    ----------
    n : int
        The integer to split.

    Returns
    -------
    list of tuple
        The tuples, for example ``[(3,), (1, 2), (2, 1), (1, 1, 1)]`` for n = 3; ``[()]`` for n = 0 (the empty
        tuple is the one way to sum to 0).
    """
    if n == 0:
        return [()]
    # the last part i, after every composition of what is left
    return [p + (i,) for i in range(n, 0, -1) for p in partitions(n - i)]


# Ordered tuples of perturbative orders: the solver uses them to collect the products of lower-order terms that
# contribute to a given order


def T(order: int, length: int | None = None, *, lenght: int | None = None) -> list[tuple[int, ...]]:
    """
    Generates the ordered tuples of ``length`` positive integers that sum to ``order``.

    Parameters
    ----------
    order : int
        The sum of each tuple.
    length : int
        The number of integers in each tuple.
    lenght : int, optional
        The old spelling of ``length``, still accepted with a ``FutureWarning``.

    Returns
    -------
    list of tuple
        The tuples, for example ``[(1, 2), (2, 1)]`` for ``T(3, 2)``.
    """
    if lenght is not None:
        warn_renamed("T(..., lenght=...)", "T(..., length=...)")
        length = lenght
    if length is None:
        raise TypeError("T() missing required argument: 'length'")
    orders = range(1, order + 1)
    tuples = product(orders, repeat=length)
    return [t for t in tuples if sum(t) == order]


def P(order: int) -> list[tuple[int, ...]]:
    """
    Generates the ordered tuples of positive integers of any length that sum to ``order``.

    Parameters
    ----------
    order : int
        The sum of each tuple.

    Returns
    -------
    list of tuple
        ``T(order, 1) + T(order, 2) + ... + T(order, order)``, for example
        ``[(3,), (1, 2), (2, 1), (1, 1, 1)]`` for ``P(3)``.
    """
    partitions = []
    for i in range(1, order + 1):
        partitions.extend(T(order, i))
    return partitions
