"""
Checks for input that would give a wrong result: operators SymPT doesn't know, a Hamiltonian that is not Hermitian, and
couplings that are too strong for perturbation theory.
"""

from __future__ import annotations

import os
import random
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from math import factorial, isfinite, prod, sqrt
from typing import Any

from sympy import Add, Expr, I, Integer, Matrix, S, Symbol, adjoint, conjugate, sympify, zeros
from sympy.core.function import AppliedUndef
from sympy.physics.quantum import Operator
from sympy.physics.quantum.boson import BosonOp
from sympy.physics.quantum.pauli import SigmaOpBase

from sympt.classes import Expression, RDOperator, hbar, t
from sympt.number_form import MODES, NumberGroup
from sympt.shared_parts import replaced
from sympt.shorten import NotShortened, current_shortener

# A coupling that mixes two states by more than this is reported: a common rule of thumb for "much smaller than 1".
STRONG = 0.1

# Relative differences below this are rounding errors.
ROUNDING = 1e-10

# With how many sets of values it is tested whether an expression is 0.
SAMPLES = 8


def warn(message: str) -> None:
    """Shows a warning that points at the user's code, however deep in SymPT it is raised."""
    warnings.warn(message, UserWarning, skip_file_prefixes=(os.path.dirname(__file__),))


# ---- Operators -------------------------------------------------------------------------------------------------------


def refuse_unknown_operators(expr: Any) -> None:
    """
    Checks that an expression only contains operators whose algebra SymPT knows.

    Any other one would be treated like a number that doesn't commute, which gives a wrong result.

    Parameters
    ----------
    expr : Expr or Matrix
        The expression.

    Raises
    ------
    ValueError
        If there are other operators than BosonOp and RDOperator, naming them.
    """
    expr = expr if isinstance(expr, Matrix) else sympify(expr)
    operators = {op for op in expr.atoms(Operator) if not isinstance(op, (BosonOp, RDOperator))}
    unknown = operators | {symbol for symbol in expr.atoms(Symbol) if not symbol.is_commutative}
    if not unknown:
        return
    names = ", ".join(sorted({str(op) if isinstance(op, Symbol) else type(op).__name__ for op in unknown}))
    hint = (
        " For Pauli matrices, use the operators of RDBasis('sigma', dim=2)."
        if any(isinstance(op, SigmaOpBase) for op in unknown)
        else ""
    )
    raise ValueError(
        f"SymPT doesn't know how to calculate with {names}. It supports bosons (BosonOp) and the operators of an "
        f"RDBasis, for spins and other systems with a finite number of states.{hint}"
    )


# ---- Hermitian -------------------------------------------------------------------------------------------------------


def check_hermitian(name: str, orders: Mapping[int, Expression], as_text: Callable[[Expression], str]) -> None:
    """
    Checks that an operator is Hermitian, which the solver relies on.

    Parameters
    ----------
    name : str
        What the operator is called in the messages.
    orders : dict
        The operator in the number form, {order: Expression}.
    as_text : callable
        Writes an Expression the way the user writes operators, for the error message.

    Raises
    ------
    ValueError
        If it is not Hermitian.

    Warns
    -----
    UserWarning
        If it is Hermitian only for real values of symbols that are not declared as real.
    """
    assumed_real: set[Expr] = set()
    for expression in orders.values():
        expression = expression.simplify(shorten=False)
        conjugated = {tuple(group.delta): group.fn for group in expression.dagger().simplify(shorten=False).expr}
        differences = []
        for group in expression.expr:
            difference, conditions = difference_of(group.fn, conjugated.get(tuple(group.delta), zeros(*group.fn.shape)))
            assumed_real |= conditions
            if difference.todok():
                differences.append(group.with_fn(difference))
        if differences:
            raise ValueError(
                f"{name} is not Hermitian: the difference to its Hermitian conjugate contains "
                f"{shortened(as_text(Expression(differences)))}. Each coupling needs its Hermitian conjugate, such as "
                "g*(a + Dagger(a)) instead of g*a."
            )
    if assumed_real:
        names = sorted(str(expr) for expr in assumed_real)
        warn(
            f"{name} is Hermitian only if {', '.join(names)} {'is' if len(names) == 1 else 'are'} real. If so, declare "
            "the symbols with real=True or positive=True, such as RDSymbol('g', order=1, real=True): the results get "
            "shorter, without conjugates."
        )


def difference_of(left: Matrix, right: Matrix) -> tuple[Matrix, set[Expr]]:
    """
    Compares two matrices.

    Elements that look different are compared for several values of their symbols, which is faster than simplifying them.

    Parameters
    ----------
    left, right : Matrix
        The matrices.

    Returns
    -------
    difference : Matrix
        Their difference, 0 where the elements are equal or may be equal.
    conditions : set of Expr
        What has to be real for them to be equal.
    """
    difference, conditions = zeros(*left.shape), set()
    if left == right:
        return difference, conditions
    samples = [Sample(seed) for seed in range(SAMPLES)]
    size: list[float] = []
    for (i, j), element in (left - right).todok().items():
        # sympy has two ways to write a complex conjugate, and which one it uses depends on its version
        element = element.xreplace({expr: conjugate(expr.args[0]) for expr in element.atoms(adjoint)}).expand()
        if element == 0:
            continue
        if not size:  # only needed if something looks different
            size = [max(abs(sample.value(e) or 0) for m in (left, right) for e in m.todok().values()) for sample in samples]
        values = [abs(value) for sample in samples if (value := sample.value(element)) is not None]
        if len(values) < SAMPLES:
            continue  # can't be decided
        is_zero = [value <= ROUNDING * scale for value, scale in zip(values, size, strict=True)]
        undecided = {expr.args[0] for expr in element.atoms(conjugate)}
        if undecided and any(is_zero):
            conditions |= undecided
        elif not all(is_zero):
            difference[i, j] = element
    return difference, conditions


class Sample:
    """A set of values for symbols: random, but the same ones every time. Symbols that may be positive are."""

    def __init__(self, seed: int) -> None:
        self.random = random.Random(seed)
        self.values: dict[Any, Any] = {}

    def value(self, expr: Expr) -> complex | None:
        """Returns the value of an expression, or None if it doesn't have a finite one."""
        for symbol in sorted(expr.atoms(AppliedUndef) | expr.free_symbols, key=str):
            if symbol not in self.values:
                number = self.random.uniform(1, 2)
                if symbol.is_integer:
                    number = self.random.randint(5, 9)
                self.values[symbol] = -number if symbol.is_negative else I * number if symbol.is_imaginary else number
        try:
            value = complex(expr.xreplace(self.values))
        except (TypeError, ValueError):
            return None
        return value if isfinite(abs(value)) else None


def shortened(text: str, length: int = 200) -> str:
    """Returns the beginning of a long text."""
    return text if len(text) <= length else text[:length] + " ..."


# ---- Resonances ------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Mixing:
    """How much a coupling mixes two states: its size divided by their energy gap."""

    strength: float
    order: int
    states: tuple[str, str]


def has_all_values(expressions: Iterable[Expression]) -> bool:
    """Whether the expressions contain no other symbols than the time, hbar and those for number operators."""
    known = {t, hbar, *MODES}
    return all(group.fn.free_symbols <= known for expression in expressions for group in expression.expr)


def strong_mixings(eta: Expression, order: int) -> list[Mixing]:
    """
    Finds the couplings that are too strong for perturbation theory, or whose states are too close in energy.

    Parameters
    ----------
    eta : Expression
        The generator of one order, in the number form: each coupling divided by its energy gap, with numbers for all
        symbols except the time.
    order : int
        The order.

    Returns
    -------
    list of Mixing
        Those above the limit `STRONG`, for the lowest states of each mode.
    """
    found = []
    for group in eta.expr:
        change = [int(d) for d in group.delta] if isinstance(group, NumberGroup) and len(group.Ns) else []
        first = next((d for d in change if d), 0)
        if first < 0:
            continue  # the Hermitian conjugate of another one
        for extra in product((0, 1), repeat=len(change)):
            after = [max(d, 0) + e for d, e in zip(change, extra, strict=True)]
            before = [n - d for n, d in zip(after, change, strict=True)]
            # <n| L_k |n - k> of the ladder operators
            factor = sqrt(prod(factorial(max(n, m)) / factorial(min(n, m)) for n, m in zip(after, before, strict=True)))
            numbers = {n: Integer(value) for n, value in zip(group.Ns, after)} if change else {}
            for (i, j), element in replaced(group.fn, {**numbers, hbar: S.One}).todok().items():
                if first == 0 and i >= j:
                    continue
                strength = factor * size_of(element)
                if isfinite(strength) and strength > STRONG * (1 + ROUNDING):
                    names = [state_name(k, group.fn.rows, group.Ns, n) for k, n in ((j, before), (i, after))]
                    found.append(Mixing(strength, order, (names[0], names[1])))
    return found


def size_of(element: Expr) -> float:
    """Returns the absolute value of a number; for terms that oscillate with the time, the sum of their sizes."""
    if not element.has(t):
        terms = [element]
    else:
        try:
            terms = current_shortener().terms(element)
        except NotShortened:
            terms = Add.make_args(element.expand())
    try:
        return sum(abs(complex(term.xreplace({t: S.Zero}))) for term in terms)
    except (TypeError, ValueError):  # not a number: infinite, or with a function that can't be evaluated
        return 0.0


def state_name(index: int, dimension: int, Ns: Any, numbers: list[int]) -> str:
    """Names a state by its index in the finite part and the number of bosons in each mode, such as (0; a: 1, b: 0)."""
    bosons = ", ".join(f"{MODES[N].name}: {n}" for N, n in zip(Ns, numbers))
    return "(" + "; ".join(part for part in (str(index) if dimension > 1 or not bosons else "", bosons) if part) + ")"


def warn_of_strong_mixings(mixings: list[Mixing], driven: bool) -> None:
    """
    Warns if couplings are too strong for perturbation theory.

    Parameters
    ----------
    mixings : list of Mixing
        What `strong_mixings` found, for all orders.
    driven : bool
        Whether the Hamiltonian depends on the time.

    Warns
    -----
    UserWarning
        If there are any, naming the two states with the largest mixing.
    """
    if not mixings:
        return
    worst = max(mixings, key=lambda mixing: mixing.strength)
    others = len(mixings) - 1
    more = f" {others} more {'is' if others == 1 else 'are'} above {STRONG}." if others else ""
    advice = (
        "If the drive is close to a resonance, write the Hamiltonian in the rotating frame first."
        if driven
        else "If the states are close to a resonance, keep their coupling: method='ACE' with a mask that leaves it out."
    )
    warn(
        f"Perturbation theory may fail for these values: the coupling of order {worst.order} between the states "
        f"{worst.states[0]} and {worst.states[1]} is {worst.strength:.2g} times their energy gap, and it should be much "
        f"smaller than 1.{more} {advice}"
    )
