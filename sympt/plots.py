"""Plots of a frame, with matplotlib, which is an optional dependency: ``pip install sympt[plot]``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from IPython.display import display
from sympy import latex
from sympy.physics.quantum.boson import BosonOp

from sympt.input_checks import STRONG
from sympt.sliders import default_range, has_ranges, with_ranges, with_sliders

if TYPE_CHECKING:
    from sympt.solver import EffectiveFrame

# Elements that are smaller than this, compared with the largest one, count as 0.
NOTHING = 1e-6

# Up to this number of states, each one has its name at the axes.
NAMED = 16

# About how many dots show the exact energies of a state, so that the lines stay visible.
DOTS = 40

# The color of a resonance.
RESONANT = "#d9482b"

# Colors that can be told apart, also by those who are color-blind.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def pyplot() -> Any:
    """Returns matplotlib's pyplot, or explains how to install it."""
    try:
        from matplotlib import pyplot
    except ImportError as error:
        raise ImportError("Plots need matplotlib: pip install sympt[plot]") from error
    return pyplot


def show(figure: Any) -> None:
    """Shows a figure below sliders."""
    display(figure)
    pyplot().close(figure)  # a notebook would show it again


class FramePlots:
    """
    The plots of a frame: ``frame.plot.matrix(...)``. Each returns the matplotlib axes, to change them or to save them.

    If one of the values is a range, such as ``g: (0, 0.1)``, a notebook shows a slider for it, and also for symbols
    without a value. Then the plot returns a widget, and always draws in a figure of its own.
    """

    def __init__(self, frame: EffectiveFrame) -> None:
        self._frame = frame

    def matrix(
        self,
        values: Mapping[Any, Any] | None = None,
        bosons: int | Mapping[BosonOp, int] = 4,
        axes: Sequence[Any] | None = None,
    ) -> Any:
        """
        Draws the matrices of the Hamiltonian and of the effective one next to each other.

        What was eliminated is empty in the second one, and at a resonance its elements are infinite, in red. The colors show the sizes of the elements on the same logarithmic
        scale.

        Parameters
        ----------
        values : dict, optional
            ``{omega: 5, g: 0.1}``: a value for each symbol that has none yet, and for the time t if H is driven. `hbar`
            is 1 unless it is one of them. A range, such as ``g: (0, 0.1)``, gives a slider in a notebook.
        bosons : int or dict, optional
            The number of states of every mode, or ``{a: 10, b: 5}`` (default is 4).
        axes : sequence of two matplotlib Axes, optional
            Where to draw (default is None: in a new figure).

        Returns
        -------
        sequence of two matplotlib Axes
            The axes: ``axes[0].figure.savefig("matrix.pdf")`` saves the figure.

        Raises
        ------
        AttributeError
            If `solve` has not been run.
        ImportError
            If matplotlib is not installed.
        ValueError
            If a symbol has no value, or `bosons` lacks a mode.
        """
        values, starts = with_ranges(self._frame, values, bosons)
        if has_ranges(values):
            return with_sliders(lambda chosen: show(self.matrix(chosen, bosons)[0].figure), values, starts)
        full, orders, _, dims, numbers = self._frame._matrices(values, bosons)
        return before_and_after(full, sum(orders), names_of_states(dims, numbers), axes)

    def energies(
        self,
        symbol: Any,
        grid: Any = None,
        values: Mapping[Any, Any] | None = None,
        states: Sequence[Mapping[Any, int] | int] | None = None,
        shifts: bool = False,
        bosons: int | Mapping[BosonOp, int] = 6,
        ax: Any = None,
    ) -> Any:
        """
        Draws energies against a parameter: lines for the effective Hamiltonian, and dots for the exact energies.

        Where the lines leave the dots, perturbation theory fails, usually close to a resonance.

        Parameters
        ----------
        symbol : Symbol
            The parameter.
        grid : array_like, optional
            Its values (default is None: a range that fits to the other values).
        values : dict, optional
            ``{omega: 5, g: 0.1}``: a value for each other symbol that has none yet, or a range for a slider.
        states : list, optional
            The states, each as for `EffectiveFrame.energy`: ``[{a: 1}, {a: 1, spin: 1}]`` (default is None: up to eight
            states with at most one boson in each mode).
        shifts : bool, optional
            If True, draws how far the coupling shifts each energy. That is easier to see if the shifts are small
            (default is False).
        bosons : int or dict, optional
            The number of states of every mode, or ``{a: 10, b: 5}`` (default is 6).
        ax : matplotlib Axes, optional
            Where to draw (default is None: in a new figure).

        Returns
        -------
        matplotlib Axes
            The axes.

        Raises
        ------
        AttributeError, ImportError
            As `matrix`.
        ValueError
            If the Hamiltonian is driven, if a symbol has no value, if `bosons` lacks a mode, or if there are more than
            eight states.
        """
        frame, plt = self._frame, pyplot()
        if frame._is_driven:
            raise ValueError("`energies` can't draw driven Hamiltonians yet.")
        symbol, values = frame._symbol(symbol), frame._values(values)
        if grid is None:
            grid = np.linspace(*default_range(symbol, {**(frame.symbol_values or {}), **values}), 200)
        grid = np.asarray(grid, dtype=float)
        values, starts = with_ranges(frame, values, bosons, {symbol: grid})
        if has_ranges(values):
            return with_sliders(
                lambda chosen: show(self.energies(symbol, grid, chosen, states, shifts, bosons).figure), values, starts
            )
        full, orders, U, dims, numbers = frame._matrices({**values, symbol: grid}, bosons)
        shape = (len(grid), full.shape[-1], full.shape[-1])
        full, effective, U, H0 = (np.broadcast_to(matrix, shape) for matrix in (full, sum(orders), U, orders[0]))
        if states is None:
            size = int(np.prod(numbers))
            few = [n for n, state in enumerate(np.ndindex(*numbers)) if max(state, default=0) <= 1]
            rows = [i * size + n for i in range(shape[1] // size) for n in few][: len(COLORS)]
        else:
            rows = self._rows(states, numbers)
        if len(rows) > len(COLORS):
            raise ValueError(f"At most {len(COLORS)} states can be told apart, not {len(rows)}.")

        formula, exact = energies_of_states(full, effective, U, rows)
        start = np.real(H0[:, rows, rows]) if shifts else 0
        names = names_of_states(dims, numbers)
        ax = plt.subplots(figsize=(6.5, 4.2), layout="constrained")[1] if ax is None else ax
        lines, dots = formula - start, exact - start
        # the lines go to infinity at a resonance, so the exact energies decide what is shown, without single outliers
        low, high = np.nanpercentile(dots, [1, 99])
        margin = 0.15 * (high - low) or 1.0
        lines[(lines < low - margin) | (lines > high + margin)] = np.nan
        every = max(1, len(grid) // DOTS)
        for column, row in enumerate(rows):
            ax.plot(grid, lines[:, column], color=COLORS[column], lw=2, label=rf"$|{names[row]}\rangle$")
            label = "exact" if row == rows[-1] else None
            ax.plot(grid[::every], dots[::every, column], ".", color="0.15", ms=4.5, zorder=3, label=label)
        ax.set_ylim(low - margin, high + margin)
        ax.set_xlim(grid.min(), grid.max())
        ax.set_xlabel(f"${latex(symbol)}$")
        ax.set_ylabel("Shift of the energy" if shifts else "Energy")
        ax.legend(frameon=False)
        return ax

    def _rows(self, states: Sequence[Mapping[Any, int] | int], numbers: Sequence[int]) -> list[int]:
        """Returns the rows of states in the numerical matrices."""
        rows = []
        for state in states:
            index, bosons = self._frame._state(state)
            place = int(np.ravel_multi_index(tuple(bosons.values()), numbers)) if numbers else 0
            rows.append(index * int(np.prod(numbers)) + place)
        return rows

    def levels(
        self,
        values: Mapping[Any, Any] | None = None,
        states: Sequence[Mapping[Any, int] | int] | None = None,
        bosons: int | Mapping[BosonOp, int] = 6,
        axes: Sequence[Any] | None = None,
    ) -> Any:
        """
        Draws the energy levels, how far each is shifted, and the couplings that were eliminated.

        There is a panel for each group of levels that are coupled with each other. A dashed line is an eliminated
        coupling, with its size divided by the energy gap. It is red and solid if that is above 0.1, where perturbation
        theory may fail. A gray solid line is a coupling that is kept.

        Parameters
        ----------
        values : dict, optional
            ``{omega: 5, g: 0.1}``: a value for each symbol that has none yet, or a range for a slider.
        states : list, optional
            The states, each as for `EffectiveFrame.energy` (default is None: those with up to two bosons altogether).
        bosons : int or dict, optional
            The number of states of every mode in the calculation, or ``{a: 10, b: 5}`` (default is 6).
        axes : sequence of matplotlib Axes, optional
            Where to draw, one for each group (default is None: in a new figure).

        Returns
        -------
        sequence of matplotlib Axes
            The axes.

        Raises
        ------
        AttributeError, ImportError
            As `matrix`.
        ValueError
            If the Hamiltonian is driven, if a symbol has no value, if `bosons` lacks a mode, or if there are more than 16
            states.
        """
        frame, plt = self._frame, pyplot()
        if frame._is_driven:
            raise ValueError("`levels` can't draw driven Hamiltonians yet.")
        values, starts = with_ranges(frame, values, bosons)
        if has_ranges(values):
            return with_sliders(lambda chosen: show(self.levels(chosen, states, bosons)[0].figure), values, starts)
        full, orders, U, dims, numbers = frame._matrices(values, bosons)
        effective, energies = sum(orders), np.diag(orders[0]).real
        if states is None:
            size = int(np.prod(numbers))
            few = [n for n, state in enumerate(np.ndindex(*numbers)) if sum(state) <= 2]
            rows = [i * size + n for i in range(len(full) // size) for n in few]
        else:
            rows = self._rows(states, numbers)
        if len(rows) > NAMED:
            raise ValueError(f"{len(rows)} levels are too many for a diagram: choose up to {NAMED} with `states`.")

        names = names_of_states(dims, numbers)
        shifted = energies_of_states(full[None], effective[None], U[None], rows)[0][0]
        shifts = dict(zip(rows, shifted - energies[rows], strict=True))
        groups = [group for group in coupled_groups(full, rows) if len(group) > 1] or [rows]
        if axes is None:
            size = (min(14, 1 + 1.15 * sum(map(len, groups))), 3.8)
            widths = [len(group) for group in groups]
            axes = plt.subplots(1, len(groups), figsize=size, width_ratios=widths, squeeze=False, layout="constrained")[
                1
            ][0]
        for ax, group in zip(axes, groups, strict=True):
            draw_levels(ax, sorted(group, key=lambda row: energies[row]), full, effective, energies, shifts, names)
        axes[0].set_ylabel("Energy")
        return axes


def coupled_groups(matrix: Any, rows: Sequence[int]) -> list[list[int]]:
    """Returns the groups of states that are coupled with each other, directly or through other ones of these states."""
    groups: list[list[int]] = []
    for row in rows:
        linked = [group for group in groups if any(matrix[row, other] != 0 for other in group)]
        groups = [group for group in groups if group not in linked] + [
            [row, *(other for group in linked for other in group)]
        ]
    return sorted(groups, key=min)


def draw_levels(
    ax: Any,
    rows: Sequence[int],
    full: Any,
    effective: Any,
    energies: Any,
    shifts: Mapping[int, float],
    names: Sequence[str],
) -> None:
    """Draws a group of levels from left to right, with the lowest one first."""
    half, place = 0.33, {row: x for x, row in enumerate(rows)}
    for x, row in enumerate(rows):
        for other in rows[x + 1 :]:
            coupling, gap = abs(full[row, other]), abs(energies[other] - energies[row])
            if coupling == 0:
                continue
            is_kept = abs(effective[row, other]) > coupling / 2
            ratio = coupling / gap if gap else np.inf
            is_strong = not is_kept and ratio > STRONG
            style = "-" if is_kept or is_strong else (0, (3, 3))
            color = RESONANT if is_strong else "0.7"
            ends = (x + half, place[other] - half), (energies[row], energies[other])
            ax.plot(*ends, ls=style, color=color, lw=1.8 if is_strong else 1.2, zorder=1)
            if not is_kept:
                # further down on longer lines, which cross the others in the middle
                part = 0.5 - 0.12 * (place[other] - x - 1)
                middle = [start + part * (end - start) for start, end in ends]
                box = {"facecolor": "white", "edgecolor": "none", "pad": 1}
                ax.annotate(
                    f"{ratio:.2g}",
                    middle,
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="0.15" if is_strong else "0.45",
                    bbox=box,
                )
        ax.plot([x - half, x + half], [energies[row]] * 2, color="0.1", lw=2.2, solid_capstyle="round", zorder=2)
        above = {"xytext": (0, 4), "textcoords": "offset points", "ha": "center", "va": "bottom"}
        shift = "resonance" if np.isnan(shifts[row]) else f"{shifts[row]:+.2g}".replace("-", "\N{MINUS SIGN}")
        ax.annotate(shift, (x, energies[row]), fontsize=8, color=COLORS[0], **above)
        ax.annotate(rf"$|{names[row]}\rangle$", (x, energies[row]), **{**above, "xytext": (0, 15)})
    ax.set_xticks([])
    ax.margins(x=0.08, y=0.05)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.17 * (high - low))
    ax.spines[["top", "right", "bottom"]].set_visible(False)


def energies_of_states(full: Any, effective: Any, U: Any, rows: Sequence[int]) -> tuple[Any, Any]:
    """
    Returns the energies that belong to the unperturbed states in some rows: of effective Hamiltonians, and the exact ones.

    Each is that of the state with the largest overlap. There is one matrix for each value of a parameter; the results
    have a row for each value and a column for each state, with nan where the effective Hamiltonian is infinite.
    """
    exact, states = np.linalg.eigh(full)
    formula, partners = np.full((len(full), len(rows)), np.nan), np.full((len(full), len(rows)), np.nan)
    for k, matrix in enumerate(effective):
        finite = np.flatnonzero(np.isfinite(matrix).all(axis=1))
        energies, vectors = np.linalg.eigh(matrix[np.ix_(finite, finite)])
        for column, row in enumerate(rows):
            if row in finite:
                own = abs(vectors[np.searchsorted(finite, row)]).argmax()
                formula[k, column] = energies[own]
                partner = abs(states[k].conj().T @ U[k].conj().T[:, finite] @ vectors[:, own]).argmax()
                partners[k, column] = exact[k, partner]
    return formula, partners


def names_of_states(dims: Sequence[int], numbers: Sequence[int]) -> list[str]:
    """Returns a name for each state: the state of each finite subspace, if there are any, and the numbers of bosons."""
    dims = [*(dims if max(dims) > 1 or not numbers else []), *numbers]
    return ["".join(map(str, state)) for state in np.ndindex(*dims)]


def before_and_after(full: Any, effective: Any, names: Sequence[str], axes: Sequence[Any] | None) -> Any:
    """
    Draws the sizes of the elements of two matrices next to each other, on the same logarithmic scale.

    Elements that are 0 stay empty, so what was eliminated can be seen at a glance. Infinite ones, at a resonance, are red.
    """
    plt = pyplot()
    sizes = [np.abs(matrix) for matrix in (full, effective)]
    largest = max(size[np.isfinite(size)].max(initial=0) for size in sizes) or 1.0
    sizes = [np.where(np.isfinite(size), size, 10 * largest) for size in sizes]
    shown = [np.where(size > NOTHING * largest, size, np.nan) for size in sizes]
    smallest = min((np.nanmin(size) for size in shown if np.isfinite(size).any()), default=largest / 10)
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    colors = plt.matplotlib.colors
    norm = colors.LogNorm(min(smallest, largest / 10), largest)
    # not from white on: the smallest elements would look like empty ones
    blues = colors.ListedColormap(plt.get_cmap("Blues")(np.linspace(0.2, 1, 256))).with_extremes(over=RESONANT)
    for ax, size, title in zip(axes, shown, ("Hamiltonian", "Effective Hamiltonian"), strict=True):
        image = ax.imshow(size, cmap=blues, norm=norm)
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)
        if len(names) <= NAMED:
            ax.set_xticks(range(len(names)), names, rotation=90 if max(map(len, names)) > 2 else 0)
            ax.set_yticks(range(len(names)), names)
    axes[0].figure.colorbar(image, ax=list(axes), label="Size of the element", shrink=0.85)
    return axes
