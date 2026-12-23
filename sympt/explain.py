"""Where an energy comes from: the virtual transitions that contribute to it, see `EffectiveFrame.explain`."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from math import inf
from typing import Any

from sympy import Add, Expr, Mul, S, Symbol, factorial, re, sqrt

from sympt.classes import Expression
from sympt.display import formula, is_long, math, page, table
from sympt.fractions import cancel
from sympt.input_checks import STRONG
from sympt.number_form import value_at

# A state: its row in the finite part, and the number of bosons of each mode.
type State = tuple[int, tuple[int, ...]]

# More paths than this are not looked for, and only the first ones are shown.
MANY, SHOWN = 5000, 20

ALONE, SHIFTED = "without couplings", "the shifts change the gaps"


@dataclass(frozen=True)
class Contribution:
    """
    A part of an energy or an interaction.

    Attributes
    ----------
    order : int
        The perturbative order.
    name : str
        The path, such as ``|11⟩ → |02⟩ → |11⟩``, or what else it is.
    value : Expr
        The product of the couplings divided by that of the energy gaps. A path and its reverse are together.
    mixing : float or None
        The largest amplitude with which a state on the path mixes in, if all symbols have values: for the first state,
        the coupling divided by the energy gap. Above 0.1 it is close to a resonance.
    """

    order: int
    name: str
    value: Expr
    mixing: float | None = None


@dataclass(frozen=True)
class Explanation:
    """
    The contributions to an energy or an interaction. A notebook shows them as a table.

    Attributes
    ----------
    contributions : list of Contribution
        The contributions by order. If all symbols have values, the largest one of each order is first.
    names : list of str
        What the numbers in the names of the states stand for: the subspaces and then the modes.
    cancelled : int
        How many paths are left out because they cancel each other. For the ZZ interaction of two qubits, these are the
        ones that shift one qubit no matter what the other one does.
    """

    contributions: list[Contribution]
    names: list[str]
    cancelled: int = 0

    @property
    def total(self) -> Expr:
        """The sum of all contributions."""
        return Add(*[part.value for part in self.contributions])

    @property
    def _has_numbers(self) -> bool:
        return all(part.value.is_number for part in self.contributions)

    def _caption(self, names: list[str]) -> str:
        cancelled = f" {self.cancelled} paths cancel each other and are left out." if self.cancelled else ""
        return f"The states are |{' '.join(names)}⟩.{cancelled}"

    def _rows(self) -> list[tuple[str, str, Any, str]]:
        """Returns the rows of the table, with the values as they are."""
        rows = []
        for part in self.contributions[:SHOWN]:
            mixing = "" if part.mixing is None else f"{'⚠ ' if part.mixing > STRONG else ''}{part.mixing:.2g}"
            rows.append((str(part.order), part.name, part.value, mixing))
        if rest := self.contributions[SHOWN:]:
            rows.append(("", f"{len(rest)} more", Add(*[part.value for part in rest]), ""))
        return rows

    def __repr__(self) -> str:
        rows = [["Order", "Path", "Contribution", "Mixing"]]
        rows += [[order, name, as_text(value), mixing] for order, name, value, mixing in self._rows()]
        if self._has_numbers:
            rows.append(["", "Sum", as_text(self.total, 6), ""])
        else:
            rows = [row[:3] for row in rows]
        widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
        lines = ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows]
        return "\n".join([self._caption(self.names), *lines])

    def _repr_html_(self) -> str:
        header = ["Order", "Path", "Contribution", "Mixing"]
        if self._has_numbers:
            rows = [[order, name, as_text(value), mixing] for order, name, value, mixing in self._rows()]
            rows.append(["", "<b>Sum</b>", f"<b>{as_text(self.total, 6)}</b>", ""])
        else:
            header = header[:3]
            rows = [[order, name, formula(value)] for order, name, value, _ in self._rows()]
        caption = self._caption([math(Symbol(name)) for name in self.names])
        return page(f'<div class="soft">{caption}</div>{table(header, rows)}', repr(self))


def as_text(value: Expr, digits: int = 3) -> str:
    """Returns a value as text, a number with a few digits."""
    if not value.is_number:
        return "long formula" if is_long(value) else str(value)
    return f"{float(value):+.{digits}g}".replace("-", "\N{MINUS SIGN}") if value.is_finite else "resonance"


class Paths:
    """
    The paths from a state through other ones back to it, along the couplings of a Hamiltonian.

    `H0` is the diagonal unperturbed Hamiltonian and `couplings` has the perturbation for each order, both in the number
    form.
    """

    def __init__(self, H0: Expression, couplings: Mapping[int, Expression]) -> None:
        self.H0, self.couplings = H0, couplings
        self.energy, self.steps, self.returns = cache(self._energy), cache(self._steps), cache(self._returns)

    def _energy(self, state: State) -> Expr:
        """Returns the unperturbed energy of a state."""
        row, numbers = state
        return Add(
            *[value_at(group.fn[row, row], dict(zip(group.Ns, numbers, strict=False))) for group in self.H0.expr]
        )

    def _steps(self, state: State) -> list[tuple[int, State, Expr]]:
        """Returns the couplings of a state: the order, the other state and the matrix element of each."""
        row, before = state
        steps = []
        for order, coupling in self.couplings.items():
            elements: dict[State, Expr] = {}
            for group in coupling.expr:
                after = tuple(n + int(d) for n, d in zip(before, group.delta, strict=False))
                if min(after, default=0) < 0:
                    continue
                factor = Mul(
                    *[sqrt(factorial(max(n, m)) / factorial(min(n, m))) for n, m in zip(before, after, strict=True)]
                )
                for i in range(group.fn.rows):
                    if group.fn[i, row] != 0:
                        element = value_at(group.fn[i, row], dict(zip(group.Ns, after, strict=False))) * factor
                        elements[i, after] = elements.get((i, after), S.Zero) + element
            steps += [(order, other, element) for other, element in elements.items() if element != 0]
        return steps

    def _returns(self, state: State, start: State, order: int) -> bool:
        """Whether couplings of altogether this order can lead from a state to the start."""
        return (state == start and order == 0) or any(
            k <= order and self.returns(other, start, order - k) for k, other, _ in self.steps(state)
        )

    def closed(self, start: State, order: int) -> Iterator[tuple[tuple[State, ...], Expr]]:
        """
        Yields the paths of an order that come back to the start only at the end: the states, and the product of the
        couplings. Each step along a coupling V_k counts as k orders.
        """
        ways: list[tuple[tuple[State, ...], Expr, int]] = [((start,), S.One, order)]
        while ways:
            states, product, left = ways.pop()
            for k, other, element in self.steps(states[-1]):
                if k > left or not self.returns(other, start, left - k):
                    continue
                if other != start:
                    # a state with the same energy only counts if it is coupled to the start, which then has no energy
                    if cancel(self.gap(start, other)) != 0:
                        ways.append(((*states, other), product * element, left - k))
                elif k == left:
                    yield (*states, start), product * element

    def gap(self, start: State, other: State) -> Expr:
        """Returns the energy of the start minus that of another state."""
        return (self.energy(start) - self.energy(other)).expand()

    def contributions(self, start: State, max_order: int) -> dict[tuple[int, tuple[State, ...]], Expr]:
        """
        Returns what each path adds to the energy of a state, by its order and states.

        The energy E solves E = E_0 + (sum over paths) couplings / gaps, with the gaps E - E_k. With E = E_0 in the gaps,
        this gives the paths. That E itself shifts changes the gaps at higher orders: these corrections are together in the
        entry without states.
        """
        result = {(0, (start,)): self.energy(start)}
        shifts = [S.Zero]  # the shift of the energy at each order
        paths: list[tuple[int, Expr, list[Expr]]] = []
        for order in range(1, max_order + 1):
            corrections = []
            for k, value, gaps in paths:
                # the product of 1 / (1 + shift / gap), as a series in the order
                series = [S.One] + [S.Zero] * (order - k)
                for gap in gaps:
                    for n in range(1, len(series)):
                        series[n] -= Add(*[shifts[m] * series[n - m] for m in range(1, n + 1)]) / gap
                corrections.append(value * series[-1])
            for states, product in self.closed(start, order):
                gaps = [self.gap(start, state) for state in states[1:-1]]
                # each gap with the same sign everywhere, so that equal values look the same
                signs = [-1 if gap.could_extract_minus_sign() else 1 for gap in gaps]
                value = product * Mul(*signs) / Mul(*[sign * gap for sign, gap in zip(signs, gaps, strict=True)])
                paths.append((order, value, gaps))
                if len(paths) > MANY:
                    raise ValueError(f"There are more than {MANY} paths: explain a lower `order`.")
                key = order, min(states, states[::-1])  # the same path in the other direction
                result[key] = result.get(key, S.Zero) + value
            result[order, ()] = Add(*corrections)
            shifts.append(Add(*[value for (k, _), value in result.items() if k == order]))
        return result

    def mixing(self, states: tuple[State, ...], values: Mapping[Any, Any]) -> float:
        """Returns the largest amplitude, in lowest order, with which a path in one of its directions leads to a state."""
        largest = 0.0
        for way in (states, states[::-1]):
            amplitude = 1.0
            for state, after in zip(way, way[1:-1], strict=False):
                gap = abs(float(self.gap(way[0], after).xreplace(values)))
                coupling = max(abs(complex(v.xreplace(values))) for _, other, v in self.steps(state) if other == after)
                amplitude *= coupling / gap if gap else inf
                largest = max(largest, amplitude)
        return largest


def explanation(
    paths: Paths,
    starts: Mapping[State, int],
    orders: range,
    values: Mapping[Any, Any],
    name: Callable[[State], str],
    names: list[str],
) -> Explanation:
    """
    Returns what contributes to a sum of energies.

    Parameters
    ----------
    paths : Paths
        The paths of the Hamiltonian.
    starts : dict
        The states, and how often the energy of each is added.
    orders : range
        The orders to show.
    values : dict
        The values of symbols, as sympy numbers.
    name : callable
        Returns the name of a state.
    names : list of str
        What the numbers in the names of the states stand for.
    """
    others: dict[tuple[int, str], Expr] = {}
    # the paths with each value; those of different states that cancel each other are taken out
    kept: dict[tuple[int, Expr], list[tuple[State, ...]]] = {}
    cancelled = 0
    for start, factor in starts.items():
        for (order, way), value in paths.contributions(start, orders.stop - 1).items():
            value = factor * value
            if order not in orders:
                continue
            if len(way) < 2:
                key = order, ALONE if way else SHIFTED
                others[key] = others.get(key, S.Zero) + value
            elif (opposite := kept.get((order, -value))) and opposite[-1][0] != start:
                opposite.pop()
                cancelled += 2
            else:
                kept.setdefault((order, value), []).append(way)

    parts: list[tuple[int, str, Expr, tuple[State, ...] | None]] = [
        (order, " → ".join(map(name, way)), value, way) for (order, value), ways in kept.items() for way in ways
    ]
    parts += [(order, title, value, None) for (order, title), value in others.items()]
    parts = [(order, title, value.xreplace(values), way) for order, title, value, way in parts if value != 0]
    has_numbers = all(value.is_number for _, _, value, _ in parts)
    result = []
    for order, title, value, way in parts:
        mixing = paths.mixing(way, values) if has_numbers and way and len(way) > 2 else None
        result.append(Contribution(order, title, re(value).evalf() if has_numbers else value, mixing))
    # in formulas all have the same place
    result.sort(
        key=lambda part: (part.order, -abs(part.value) if has_numbers and part.value.is_finite else -S.Infinity)
    )
    return Explanation(result, names, cancelled)
