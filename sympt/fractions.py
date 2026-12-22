"""
Reducing the sums of many fractions that the results consist of: one term for each energy denominator.

``expr.cancel()`` first brings everything to one common denominator, the product of all of them, and then divides out what
the numerator has in common with it. `cancel` here adds up one fraction after the other and reduces every sum, so that it
stays small. The result has the same form.
"""

from __future__ import annotations

from typing import Any

from sympy import QQ, Add, Dummy, Expr, I, Mul, Pow, exp, ilcm
from sympy.polys.polyutils import _sort_gens

# Below this number of terms, sympy is just as fast.
FEW_TERMS = 4


class ComplexDenominator(Exception):
    """A denominator contains I."""


def cancel(expr: Expr) -> Expr:
    """
    Returns the sum of fractions as one reduced fraction, in the form of ``expr.cancel()``.

    Parameters
    ----------
    expr : Expr
        The expression.

    Returns
    -------
    Expr
        The reduced fraction.
    """
    if len(Add.make_args(expr)) <= FEW_TERMS or not expr.is_commutative:
        return expr.cancel()
    symbols = exponentials(expr)
    rational = expr.xreplace(symbols)
    quantities = quantities_of(rational)
    if quantities is None:
        return expr.cancel()
    generators = _sort_gens(quantities - {I})
    if not generators:
        return expr.cancel()
    field = QQ.frac_field(*generators)
    known: dict[Any, Any] = {g: (value, field.zero) for g, value in zip(generators, field.gens, strict=True)}
    known[I] = (field.zero, field.one)
    try:
        real, imaginary = add_up(rational, field, known)
    except (ZeroDivisionError, ComplexDenominator):
        return expr.cancel()
    result = field.to_sympy(real)
    if imaginary:
        # with one denominator; a complex factor that it shares with the numerator is left, sympy takes very long for that
        denominator = real.denom.lcm(imaginary.denom)
        parts = [part.numer * (denominator // part.denom) for part in (real, imaginary)]
        numerator = Add(parts[0].as_expr(), *[I * term for term in Add.make_args(parts[1].as_expr())])
        result = numerator / denominator.as_expr()
    back = {}
    for exponential, power in symbols.items():
        z, k = power.as_base_exp()
        back[z] = exp(exponential.args[0] / k)
    return result.subs(back) if back else result


def exponentials(expr: Expr) -> dict[Expr, Expr]:
    """Returns a power of one symbol for all exponentials whose arguments are multiples of each other."""
    coefficients: dict[Expr, dict[Expr, Any]] = {}
    for exponential in expr.atoms(exp):
        argument: Any = exponential.args[0]
        coeff, rest = argument.as_coeff_Mul()
        coefficients.setdefault(rest, {})[exponential] = coeff
    symbols = {}
    for multiples in coefficients.values():
        z = Dummy("z")
        denominator = (
            ilcm(1, *[coeff.q for coeff in multiples.values()])
            if all(coeff.is_Rational for coeff in multiples.values())
            else None
        )
        for exponential, coeff in multiples.items():
            if denominator is not None:
                symbols[exponential] = z ** (coeff * denominator)
    return symbols


def quantities_of(expr: Expr) -> set[Any] | None:
    """Returns what the expression is a rational function of; None if it is not one with exact numbers."""
    quantities: set[Any] = set()
    seen = set()
    rest = [expr]
    while rest:
        e = rest.pop()
        if e in seen:
            continue
        seen.add(e)
        if isinstance(e, (Add, Mul)):
            rest.extend(e.args)
        elif isinstance(e, Pow):
            if not e.exp.is_Integer:
                return None
            rest.append(e.base)
        elif e.is_Symbol or e == I:
            quantities.add(e)
        elif not e.is_Rational:
            return None
    return quantities


def add_up(expr: Any, field: Any, known: dict[Any, Any]) -> tuple[Any, Any]:
    """
    Returns the real and the imaginary part of the expression, if all its symbols were real, as elements of a fraction
    field (reducing fractions of complex polynomials is much slower). Every part is worked out once.
    """
    result = known.get(expr)
    if result is not None:
        return result
    if isinstance(expr, Add):
        terms = [add_up(arg, field, known) for arg in expr.args]
        while len(terms) > 1:  # in pairs, so that the sums that are added have a similar size
            pairs = zip(terms[::2], terms[1::2])
            rest = [terms[-1]] if len(terms) % 2 else []
            terms = [(a + c, b + d) for (a, b), (c, d) in pairs] + rest
        result = terms[0]
    elif isinstance(expr, Mul):
        result = (field.one, field.zero)
        for arg in expr.args:
            result = times(result, add_up(arg, field, known))
    elif isinstance(expr, Pow):
        real, imaginary = add_up(expr.base, field, known)
        exponent = int(expr.exp)
        if not imaginary:
            result = (real**exponent, imaginary)
        elif exponent < 0:
            raise ComplexDenominator
        else:
            result = (field.one, field.zero)
            for _ in range(exponent):
                result = times(result, (real, imaginary))
    else:
        result = (field.from_sympy(expr), field.zero)
    known[expr] = result
    return result


def times(left: tuple[Any, Any], right: tuple[Any, Any]) -> tuple[Any, Any]:
    """Returns the product of two complex numbers, given by their real and imaginary parts."""
    (a, b), (c, d) = left, right
    if not b and not d:
        return a * c, b
    return a * c - b * d, a * d + b * c
