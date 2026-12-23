"""Find the parameters that give an effective Hamiltonian its wanted properties, see `EffectiveFrame.design`."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from sympy import Expr, lambdify

from sympt.display import folded, formula, math, page, table
from sympt.input_checks import STRONG

# The search starts from this many points at once, and makes this many steps.
STARTS, STEPS = 400, 60

# How close a solution must come to its targets, compared with how much these change in the ranges.
CLOSE = 1e-6

# At most this number of solutions is returned. If they are lines or areas, points that are this part of a range apart.
MANY, APART = 6, 0.1

# Solutions are left out if a coupling is more than this part of its energy gap: twice what SymPT warns of.
TOO_STRONG = 2 * STRONG


@dataclass(frozen=True)
class Solution:
    """
    Parameters that reach the targets.

    Attributes
    ----------
    values : dict
        ``{omega_c: 6.4, ...}``: a value for each symbol, also for the fixed ones. All functions of a frame take them.
    sensitivity : list of dict
        For each target, ``{symbol: change}``: how much it changes if this symbol is larger by one percent.
    error : float
        The largest error of an energy, compared with a numerical diagonalization (see `EffectiveFrame.check`).
    """

    values: dict[Any, float]
    sensitivity: list[dict[Any, float]]
    error: float

    @property
    def spread(self) -> list[float]:
        """How much each target changes if every symbol is off by one percent, independently of the others."""
        return [float(np.sqrt(sum(change**2 for change in changes.values()))) for changes in self.sensitivity]


@dataclass(frozen=True)
class Design(Sequence[Solution]):
    """
    The solutions of a design, with the least sensitive one first. A notebook shows them as a table.

    Attributes
    ----------
    solutions : list of Solution
        The solutions: ``design[0].values`` are the parameters of the first one.
    targets : dict
        The formulas and the values they should have.
    varied : list of Symbol
        The parameters that were searched for.
    left_out : int
        How many solutions of the formulas are left out because they are too close to a resonance.
    """

    solutions: list[Solution]
    targets: dict[Expr, float]
    varied: list[Any]
    left_out: int = 0

    def __len__(self) -> int:
        return len(self.solutions)

    def __getitem__(self, index: Any) -> Any:
        return self.solutions[index]

    def _caption(self) -> str:
        found = {0: "No solution", 1: "One solution"}.get(len(self), f"{len(self)} solutions")
        left_out = f", and {self.left_out} left out because of a resonance nearby" if self.left_out else ""
        return f"{found}{left_out}."

    def _table(self, name: Callable[[Any], str]) -> tuple[list[str], list[list[str]]]:
        """Returns the header and the rows of the table; `name` writes a symbol."""
        header = [*map(name, self.varied)]
        numbers = [f" {k + 1}" for k in range(len(self.targets))] if len(self.targets) > 1 else [""]
        header += [f"Target{number}, if all are 1 % off" for number in numbers]
        rows = []
        for solution in self:
            row = [f"{solution.values[symbol]:.5g}" for symbol in self.varied]
            for target, spread, changes in zip(
                self.targets.values(), solution.spread, solution.sensitivity, strict=True
            ):
                most = max(changes, key=lambda symbol: abs(changes[symbol]))
                row.append(f"{target:.4g} ± {spread:.2g}, mostly {name(most)}")
            rows.append([*row, f"{solution.error:.1g}"])
        return [*header, "Error of the energies"], rows

    def __repr__(self) -> str:
        if not len(self):
            return self._caption()
        header, rows = self._table(str)
        widths = [max(map(len, column)) for column in zip(header, *rows, strict=True)]
        lines = [
            "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip()
            for row in [header, *rows]
        ]
        return "\n".join([self._caption(), *lines])

    def _repr_html_(self) -> str:
        content = f'<div class="soft">{self._caption()}</div>' + (table(*self._table(math)) if len(self) else "")
        wanted = "".join(f"<p>{formula(target)} = {value:.4g}</p>" for target, value in self.targets.items())
        return page(content + folded("Targets", wanted), repr(self))


def solutions_of(
    targets: Mapping[Expr, float], ranges: Mapping[Any, tuple[float, float]], fixed: Mapping[Any, float]
) -> list[tuple[dict[Any, float], list[dict[Any, float]]]]:
    """
    Returns the parameters in some ranges at which formulas have the wanted values, and how much these change if a
    parameter is one percent larger. The least sensitive solution is first.

    It is a least-squares search (Levenberg-Marquardt) with the derivatives of the formulas, from many starting points at
    once. If there are more parameters than targets, the solutions are lines or areas, and some points of them are found.
    """
    symbols = [*ranges, *fixed]
    formulas = lambdify(symbols, list(targets), modules="numpy", cse=True)
    slopes = lambdify(symbols, [[target.diff(x) for x in symbols] for target in targets], modules="numpy", cse=True)
    low, high = np.array(list(ranges.values()), dtype=float).T
    wanted, known, n = np.array(list(targets.values()), dtype=float), [float(x) for x in fixed.values()], len(ranges)

    def at(parts: Any) -> tuple[Any, Any]:
        """The values of the targets and their derivatives, where the parameters are given as parts of their range."""
        args = [*(low + parts * (high - low)).T, *known]
        with np.errstate(all="ignore"):
            values = np.stack([np.broadcast_to(v, len(parts)) for v in formulas(*args)], axis=-1)
            jacobian = np.stack(
                [np.stack([np.broadcast_to(v, len(parts)) for v in row], axis=-1) for row in slopes(*args)], axis=1
            )
        return values.astype(float), jacobian.astype(float)

    x = np.random.default_rng(1).random((STARTS, n))
    if n == 1:
        x = np.linspace(0, 1, STARTS)[:, None]
    values, jacobian = at(x)
    # what counts as a small difference for each target
    scale = np.nanmedian(abs(values - wanted), axis=0)
    scale[scale == 0] = 1
    damping = np.full(STARTS, 1e-2)
    cost = np.sum(((values - wanted) / scale) ** 2, axis=1)
    for _ in range(STEPS):
        J = np.nan_to_num(jacobian[:, :, :n] * (high - low) / scale[:, None])
        r = np.nan_to_num((values - wanted) / scale)
        square = np.einsum("smi,smj->sij", J, J)
        strength = np.trace(square, axis1=1, axis2=2) + 1e-30
        step = np.linalg.solve(
            square + (damping * strength)[:, None, None] * np.eye(n), -np.einsum("smi,sm->si", J, r)[..., None]
        )[..., 0]
        tried = np.clip(x + step, 0, 1)
        new_values, new_jacobian = at(tried)
        new_cost = np.sum(((new_values - wanted) / scale) ** 2, axis=1)
        better = new_cost < cost
        x, values, jacobian, cost = (
            np.where(better.reshape(-1, *[1] * (old.ndim - 1)), new, old)
            for new, old in ((tried, x), (new_values, values), (new_jacobian, jacobian), (new_cost, cost))
        )
        damping = np.where(better, damping / 5, damping * 4).clip(1e-14, 1e6)

    amounts = 0.01 * np.concatenate([low + x * (high - low), np.tile(known, (STARTS, 1))], axis=1)
    with np.errstate(all="ignore"):
        sensitivity = np.sum((jacobian * amounts[:, None] / scale[:, None]) ** 2, axis=(1, 2))
    found: list[int] = []
    for s in np.argsort(sensitivity):
        distance = APART if n > len(targets) else 1e-3
        if cost[s] < CLOSE**2 and all(np.max(abs(x[s] - x[other])) > distance for other in found):
            found.append(int(s))
    results = []
    for s in found:
        point = dict(zip(symbols, [*(low + x[s] * (high - low)).tolist(), *known], strict=True))
        changes = [
            {symbol: 0.01 * point[symbol] * float(slope) for symbol, slope in zip(symbols, row, strict=True)}
            for row in jacobian[s]
        ]
        results.append((point, changes))
    return results
