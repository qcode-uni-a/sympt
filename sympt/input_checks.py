"""Checks for input that would give a wrong result."""

from __future__ import annotations

import os
import warnings
from itertools import product
from math import factorial, isfinite, prod, sqrt
from typing import Any

from sympy import Add, Dummy, Expr, Integer, Matrix, Mul, S, Symbol, adjoint, conjugate, sympify
from sympy import sqrt as sp_sqrt
from sympy.core.function import AppliedUndef
from sympy.physics.quantum import Operator
from sympy.physics.quantum.boson import BosonOp

from sympt.classes import Expression, RDOperator, hbar, t
from sympt.number_form import EPSILON, MODES
from sympt.shared_parts import part_replaced

# Couplings above this times their energy gap give a warning: a common rule of thumb for "much smaller than 1".
STRONG = 0.1

# Relative differences below this are rounding errors.
ROUNDING = 1e-10


def warn(message: str) -> None:
    """Shows a warning that points at the user's code, however deep in SymPT it is raised."""
    warnings.warn(message, UserWarning, skip_file_prefixes=(os.path.dirname(__file__),))


def refuse_unknown_operators(expr: Any) -> None:
    """Raises a ValueError for operators other than BosonOp and RDOperator: their algebra would be ignored."""
    expr = expr if isinstance(expr, Matrix) else sympify(expr)
    unknown = {type(op).__name__ for op in expr.atoms(Operator) if not isinstance(op, (BosonOp, RDOperator))}
    unknown |= {str(symbol) for symbol in expr.atoms(Symbol) if not symbol.is_commutative}
    if unknown:
        raise ValueError(
            f"SymPT doesn't know how to calculate with {', '.join(sorted(unknown))}. It supports bosons (BosonOp) and "
            "the operators of an RDBasis: RDBasis('sigma', dim=2) has the Pauli matrices."
        )


def check_hermitian(operator: Expression) -> None:
    """
    Raises a ValueError if a Hamiltonian, in the number form, is not Hermitian.

    Warns if it is Hermitian only for real values of symbols that aren't declared as real.
    """
    assumed_real: set[Expr] = set()
    for group in (operator - operator.dagger()).simplify(shorten=False).expr:
        if group.fn.is_zero_matrix:
            continue
        fn = group.fn.replace(adjoint, conjugate)  # sympy has both
        # compare for positive symbols, by value: that also covers rounding errors and what sympy doesn't simplify
        symbols = sorted({x for g in operator.expr for x in g.fn.atoms(Symbol, AppliedUndef)}, key=str)
        positive = {x: Dummy(positive=True) for x in symbols if x.is_positive is None}
        values = {positive.get(x, x): sp_sqrt(k) for k, x in enumerate(symbols, 2)}
        size = max(abs(complex(e.xreplace(positive).xreplace(values))) for g in operator.expr for e in g.fn)
        for (i, j), element in fn.todok().items():
            if_real = element.xreplace(positive).expand()
            if not if_real.has(conjugate) and abs(complex(if_real.xreplace(values))) > ROUNDING * size:
                raise ValueError(
                    f"The Hamiltonian is not Hermitian: row {i}, column {j} differs from the Hermitian conjugate by "
                    f"{element * Mul(*group.inf)}. Each coupling needs its conjugate: g*(a + Dagger(a)), not g*a."
                )
            assumed_real |= {x.args[0] for x in element.expand().atoms(conjugate)}
    if assumed_real:
        warn(
            f"The Hamiltonian is Hermitian only if these are real: {', '.join(sorted(map(str, assumed_real)))}. Declare the "
            "symbols with real=True or positive=True, such as RDSymbol('g', order=1, real=True)."
        )


def strongest_coupling(eta: Expression) -> tuple[float, str]:
    """
    Finds the coupling that mixes two states most, for the lowest states of each mode.

    `eta` is the generator of one order in the number form, so its elements are couplings divided by their energy gaps.
    Returns this ratio and a description of the two states; the ratio is 0 if there are symbols without a value.
    """
    strongest = 0.0, ""
    for group in eta.expr:
        modes = [n for n in group.Ns if n in MODES]
        change = [int(d) for d in group.delta][: len(modes)]
        for extra in product((0, 1), repeat=len(modes)):
            after = [max(d, 0) + e for d, e in zip(change, extra, strict=True)]
            before = [n - d for n, d in zip(after, change, strict=True)]
            factor = sqrt(prod(factorial(max(p)) / factorial(min(p)) for p in zip(after, before, strict=True)))
            values = (*zip(modes, map(Integer, after), strict=True), (hbar, S.One), (EPSILON, S.Zero))
            for (i, j), element in group.fn.todok().items():
                element = part_replaced(element, values)
                try:  # terms that oscillate with the time can add up
                    terms = Add.make_args(element.expand()) if element.has(t) else [element]
                    ratio = factor * sum(abs(complex(term.xreplace({t: S.Zero}))) for term in terms)
                except TypeError:
                    return 0.0, ""
                if isfinite(ratio) and ratio > strongest[0]:
                    bosons = [f"{MODES[n].name}: {m} -> {k}" for n, m, k in zip(modes, before, after, strict=True)]
                    strongest = ratio, ", ".join([f"state {j} -> {i}", *bosons])
    return strongest


def warn_of_strong_coupling(ratio: float, states: str) -> None:
    """Warns if a coupling is too strong, or two states are too close in energy, for perturbation theory."""
    if ratio > STRONG * (1 + ROUNDING):
        warn(
            f"Perturbation theory may fail for these values: a coupling ({states}) is {ratio:.2g} times the energy gap, "
            "and it should be much smaller than 1. Close to a resonance, keep the coupling (method='ACE', with a mask "
            "that leaves it out) or, for a drive, use the rotating frame."
        )
