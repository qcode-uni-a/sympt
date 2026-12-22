"""
The form in which the solver works with bosons: a function of number operators times a power of one ladder operator.

Any product of ``a`` and ``Dagger(a)`` is such a term: ``Dagger(a)**2 * a**2`` is ``N * (N - 1)``, and ``Dagger(a) * a**2``
is ``N * a``. So an operator has one term ``f(N) * a**k`` or ``f(N) * Dagger(a)**k`` for each change of the number of bosons,
however high its order, while it has more and more products of ``a`` and ``Dagger(a)``: fewer terms, far fewer products of
terms. ``N`` is a commuting symbol here, which sympy handles much faster than ``Dagger(a) * a``.

`to_number_form` and `from_number_form` translate between this form and the usual one, with normal-ordered products.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import cache, lru_cache
from itertools import product
from typing import Any

import numpy as np
from numpy import array as np_array
from numpy import ndarray as np_ndarray
from sympy import Add, Dummy, Expr, Matrix, Mul, MutableDenseMatrix, Pow, S, lambdify, sqrt
from sympy.physics.quantum import Dagger
from sympy.physics.quantum.boson import BosonOp
from sympy.polys.matrices import DomainMatrix

from sympt.classes import Expression, MulGroup
from sympt.fractions import cancel
from sympt.shared_parts import adjoint, contains, replaced
from sympt.shorten import NotShortened, Shortener
from sympt.utils import normal_ordered

# From this size on, matrices of numbers and powers of symbols are multiplied as matrices of polynomials.
LARGE = 8

# The mode of each symbol that stands for a number operator.
MODES: dict[Any, BosonOp] = {}

# Added to energy denominators that are 0 for a transition to a negative number of bosons, see `for_existing_states`.
EPSILON = Dummy("epsilon", positive=True)

# Up to which number of bosons such transitions are looked for.
REACH = 10


@cache
def number_symbol(number_operator: Expr) -> Dummy:
    """Returns the symbol that stands for a number operator ``Dagger(a) * a``, always the same one."""
    a = next(op for op in number_operator.atoms(BosonOp) if op.is_annihilation)
    symbol = Dummy(f"N_{a.name}", integer=True)
    MODES[symbol] = a
    return symbol


@lru_cache(maxsize=2**12)
def ladder(a: BosonOp, change: int) -> Expr:
    """Returns the power of a ladder operator that changes the number of bosons by `change`."""
    return Dagger(a) ** change if change >= 0 else a**-change


@lru_cache(maxsize=2**12)
def ladder_product(n: Dummy, left: Any, right: Any) -> Expr:
    """
    Returns the function f(N) in ``ladder(left) * ladder(right) = f(N) * ladder(left + right)``.

    It is 1 if both change the number in the same direction; otherwise the pairs of ``a`` and ``Dagger(a)`` that meet give
    a product of numbers of bosons, such as ``a * Dagger(a) = N + 1``.
    """
    if left * right >= 0:
        return S.One
    pairs, rest = min(abs(left), abs(right)), left + right
    if left > 0:
        # Dagger(a)**p * a**q: N (N - 1) ..., moved past Dagger(a)**rest if some of them are left over
        return Mul(*[n - max(rest, 0) - i for i in range(pairs)])
    # a**q * Dagger(a)**p: (N + 1) (N + 2) ..., moved past a**(-rest) if some of them are left over
    return Mul(*[n + max(-rest, 0) + i for i in range(1, pairs + 1)])


class NumberGroup(MulGroup):
    """
    A `MulGroup` in the number form: `fn` contains symbols for the number operators, `Ns` are these symbols, and `inf` is
    the power of a ladder operator that belongs to `delta`.
    """

    @property
    def fn_has_bosons(self) -> bool:
        """Whether `fn` contains number operators, looked up once."""
        if self._fn_has_bosons is None:
            self._fn_has_bosons = contains(self.fn, frozenset(self.Ns))
        return self._fn_has_bosons

    def shifted(self, change: Any) -> Matrix:
        """Returns `fn` with every number operator N replaced by N + change; each change is worked out once."""
        if not self.fn_has_bosons:
            return self.fn
        key = tuple(int(d) for d in change)
        if not any(key):
            return self.fn
        shifts = self.__dict__.setdefault("_shifted", {})
        if key not in shifts:
            shifts[key] = replaced(self.fn, {n: n + d for n, d in zip(self.Ns, key) if d})
        return shifts[key]

    def __mul__(self, other: Any) -> Any:
        if not isinstance(other, NumberGroup):
            return super().__mul__(other)
        # f(N) L_k g(N) L_l = f(N) g(N - k) L_k L_l
        factor = Mul(*[ladder_product(n, k, l) for n, k, l in zip(self.Ns, self.delta, other.delta)])  # noqa: E741
        fn = matrix_product(self.fn, other.shifted(-self.delta))
        fn = fn if factor is S.One else fn * factor
        return group(fn, self.delta + other.delta, self.Ns, self.is_time_dependent or other.is_time_dependent)

    def dagger(self) -> Any:
        # (f(N) L_k)^dagger = L_-k f*(N) = f*(N + k) L_-k
        fn = adjoint(self.shifted(self.delta))
        return group(fn, -self.delta, self.Ns, self.is_time_dependent)


@cache
def for_existing_states(denominator: Expr, changes: tuple[tuple[Any, int], ...]) -> Expr:
    """
    Returns an energy denominator that gives 0 for transitions to a negative number of bosons, which don't exist.

    Such a state can have the same energy as one that exists: 1 and -1 for energies ``N**2``. Its contribution
    ``N * (N - 1) / (N - 1)`` is 0 for ``N = 1``, but sympy makes ``N`` of it. Adding `EPSILON` to the denominator prevents
    that. `changes` has the change of the number of bosons for each symbol N.
    """
    Ns = [n for n, _ in changes if n in denominator.free_symbols]
    if not Ns:
        return denominator
    others = {x: sqrt(k) for k, x in enumerate(sorted(denominator.free_symbols - set(Ns), key=str), 2)}
    after = np.indices([2 * REACH + 1] * len(Ns)).reshape(len(Ns), -1) - REACH
    before = after - np.array([[change] for n, change in changes if n in Ns])
    missing = ((after < 0) | (before < 0)).any(axis=0)
    values = lambdify(Ns, denominator.xreplace(others))(*after[:, missing])
    return denominator + EPSILON if (np.abs(values) < 1e-9).any() else denominator


def value_at(element: Expr, occupations: Mapping[Any, Any]) -> Expr:
    """
    Evaluates a function of number operators for given numbers of bosons.

    Parameters
    ----------
    element : Expr
        The function, with symbols for the number operators.
    occupations : dict
        The number of bosons for each symbol.

    Returns
    -------
    Expr
        The value, infinite if an energy denominator vanishes.
    """
    values: dict[Any, Any] = dict(occupations)

    def evaluate(part: Any) -> Any:
        if part not in values:
            args = [evaluate(arg) for arg in part.args]
            # a factor 0 removes a transition that doesn't exist, also if its energy gap is 0
            is_zero = part.is_Mul and any(arg == 0 for arg in args)
            values[part] = S.Zero if is_zero else part.func(*args) if args else part
        return values[part]

    value = evaluate(element)
    return cancel(value).xreplace({EPSILON: S.Zero}) if value.has(EPSILON) else value


def matrix_product(left: Matrix, right: Matrix) -> Matrix:
    """
    Returns the product of two matrices.

    Large ones whose elements are numbers times powers of a few symbols, as for a Hamiltonian with numbers, are multiplied
    as matrices of polynomials, which is faster and gives the same.
    """
    if left.rows < LARGE or not (is_simple(left) and is_simple(right)):
        return left * right
    factors = [DomainMatrix.from_Matrix(matrix) for matrix in (left, right)]
    if not all(factor.domain.is_Exact for factor in factors):
        return left * right
    a, b = factors[0].unify(factors[1])
    return (a * b).to_Matrix()


def is_simple(matrix: Matrix) -> bool:
    """Whether every element is a sum of rational numbers times positive powers of symbols."""
    return all(
        factor.is_Rational
        or factor.is_Symbol
        or (isinstance(factor, Pow) and factor.base.is_Symbol and factor.exp.is_Integer and factor.exp > 0)
        for element in matrix.todok().values()
        for term in Add.make_args(element)
        for factor in Mul.make_args(term)
    )


def group(fn: Matrix, delta: np_ndarray, Ns: np_ndarray, time_dependent: bool | None = None) -> Any:
    """Returns the `NumberGroup` of a function and a change of the numbers of bosons (0 if the function is 0)."""
    operators = [ladder(MODES[n], int(d)) for n, d in zip(Ns, delta)] or [S.One]
    return NumberGroup(fn, np_array(operators, dtype=object), delta, Ns, time_dependent)


def to_number_form(expression: Expression) -> Expression:
    """
    Writes an expression in the number form.

    Parameters
    ----------
    expression : Expression
        The expression, with products of ``a`` and ``Dagger(a)`` in any order.

    Returns
    -------
    Expression
        The same operator, with one `NumberGroup` for each change of the numbers of bosons.
    """
    groups = []
    for term in expression.expr:
        if isinstance(term, NumberGroup):
            groups.append(term)
            continue
        modes = [N for N in term.Ns if isinstance(N, Expr) and N.has(BosonOp)]
        Ns = np_array([number_symbol(N) for N in modes], dtype=object)
        fn = term.fn
        if term.fn_has_bosons:
            fn = fn.applyfunc(Shortener(dict(zip(modes, Ns, strict=True))).commuting)
        # each entry of inf is a product of ladder operators and numbers, or a sum of such products
        for combination in product(
            *[Add.make_args(entry.expand() if isinstance(entry, Expr) else S(entry)) for entry in term.inf]
        ):
            factor, delta = S.One, []
            for i, entry in enumerate(combination):
                function, change = ladder_form(entry, Ns[i] if i < len(Ns) else None)
                factor *= function
                delta.append(change)
            groups.append(group(fn if factor is S.One else fn * factor, np_array(delta), Ns, term.is_time_dependent))
    return Expression(groups).simplify()


def ladder_form(operator: Expr, n: Dummy | None) -> tuple[Expr, int]:
    """Returns the function f(N) and the change k of a product of ladder operators of one mode."""
    function, change = S.One, 0
    for factor in Mul.make_args(operator):
        base, power = factor.as_base_exp()
        if not isinstance(base, BosonOp):
            function *= factor
            continue
        step = -int(power) if base.is_annihilation else int(power)
        function *= ladder_product(n, change, step)
        change += step
    return function, change


def from_number_form(expression: Expression, extract_ns: bool = False) -> Expression:
    """
    Writes an expression in the number form with normal-ordered products of ``a`` and ``Dagger(a)`` again.

    Powers of N become part of these products, and other functions of N, such as energy denominators, stay in front.

    Parameters
    ----------
    expression : Expression
        The expression in the number form.
    extract_ns : bool, optional
        If True, all functions of N stay in front (default is False).

    Returns
    -------
    Expression
        The same operator in the usual form.
    """
    shortener = Shortener()
    groups = []
    for term in expression.expr:
        if not isinstance(term, NumberGroup):
            groups.append(term)
            continue
        Ns = np_array([Dagger(MODES[n]) * MODES[n] for n in term.Ns], dtype=object)
        operators = {**dict(zip(term.Ns, Ns, strict=True)), EPSILON: S.Zero}
        if extract_ns or not term.fn_has_bosons:
            fn = term.fn.xreplace(operators) if term.fn_has_bosons else term.fn
            groups.append(MulGroup(fn, term.inf, term.delta, Ns, term.is_time_dependent))
            continue
        for powers, fn in by_powers(term.fn, term.Ns, shortener).items():
            entries = [
                Add.make_args(normal_ordered(Mul(*[N] * power, entry)) or S.Zero)
                for N, power, entry in zip(Ns, powers, term.inf)
            ]
            fn = fn.xreplace(operators)
            for combination in product(*entries):
                coefficients, inf = zip(*[entry.as_coeff_Mul() for entry in combination])
                groups.append(
                    MulGroup(
                        fn * Mul(*coefficients), np_array(inf, dtype=object), term.delta, Ns, term.is_time_dependent
                    )
                )
    return Expression(groups).simplify()


def by_powers(fn: Matrix, Ns: Any, shortener: Shortener) -> dict[tuple[int, ...], Matrix]:
    """Splits a matrix into the coefficients of the powers of the number operators: {powers: coefficients}."""
    parts: dict[tuple[int, ...], Any] = {}
    symbols = set(Ns)
    for index, element in enumerate(fn.flat()):
        if not element.free_symbols & symbols:
            terms = [element]
        else:
            try:
                terms = shortener.terms(element)
            except NotShortened:  # too long, or with Floats
                terms = Add.make_args(element.expand())
        for term in terms:
            powers = dict.fromkeys(Ns, 0)
            rest = []
            for factor in Mul.make_args(term):
                base, power = factor.as_base_exp()
                if base in symbols and power.is_Integer and power > 0:
                    powers[base] += int(power)
                else:
                    rest.append(factor)
            elements = parts.setdefault(tuple(powers.values()), {})
            elements.setdefault(index, []).append(Mul(*rest))
    matrices = {}
    for powers, elements in parts.items():
        flat = [Add(*elements.get(index, [])) for index in range(fn.rows * fn.cols)]
        matrices[powers] = MutableDenseMatrix(fn.rows, fn.cols, flat)
    return matrices
