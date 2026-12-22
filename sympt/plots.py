"""Plots of a frame, with matplotlib, which is an optional dependency: ``pip install sympt[plot]``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from sympy import latex
from sympy.physics.quantum.boson import BosonOp

if TYPE_CHECKING:
    from sympt.solver import EffectiveFrame

# Elements that are smaller than this, compared with the largest one, count as 0.
NOTHING = 1e-6

# Up to this number of states, each one has its name at the axes.
NAMED = 16

# About how many dots show the exact energies of a state, so that the lines stay visible.
DOTS = 40

# Colors that can be told apart, also by those who are color-blind.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")


def pyplot() -> Any:
    """Returns matplotlib's pyplot, or explains how to install it."""
    try:
        from matplotlib import pyplot
    except ImportError as error:
        raise ImportError("Plots need matplotlib: pip install sympt[plot]") from error
    return pyplot


class FramePlots:
    """The plots of a frame: ``frame.plot.matrix(...)``. Each returns the matplotlib axes, to change them or to save them."""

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

        What was eliminated is empty in the second one. The colors show the sizes of the elements on the same logarithmic
        scale.

        Parameters
        ----------
        values : dict, optional
            ``{omega: 5, g: 0.1}``: a value for each symbol that has none yet, and for the time t if H is driven. `hbar`
            is 1 unless it is one of them.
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
        full, orders, _, dims, numbers = self._frame._matrices(values, bosons)
        return before_and_after(full, sum(orders), names_of_states(dims, numbers), axes)

    def energies(
        self,
        symbol: Any,
        grid: Any,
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
        grid : array_like
            Its values.
        values : dict, optional
            ``{omega: 5, g: 0.1}``: a value for each other symbol that has none yet.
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
        grid = np.asarray(grid, dtype=float)
        full, orders, U, dims, numbers = frame._matrices({**(values or {}), symbol: grid}, bosons)
        shape = (len(grid), full.shape[-1], full.shape[-1])
        full, effective, U, H0 = (np.broadcast_to(matrix, shape) for matrix in (full, sum(orders), U, orders[0]))
        size = int(np.prod(numbers))
        if states is None:
            few = [n for n, state in enumerate(np.ndindex(*numbers)) if max(state, default=0) <= 1]
            rows = [i * size + n for i in range(shape[1] // size) for n in few][: len(COLORS)]
        else:
            rows = []
            for state in states:
                index, occupations = frame._state(state)
                rows.append(
                    index * size + int(np.ravel_multi_index(tuple(occupations.values()), numbers) if numbers else 0)
                )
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

    Elements that are 0 stay empty, so what was eliminated can be seen at a glance.
    """
    plt = pyplot()
    sizes = [np.abs(matrix) for matrix in (full, effective)]
    largest = max(np.nanmax(size) for size in sizes) or 1.0
    shown = [np.where(size > NOTHING * largest, size, np.nan) for size in sizes]
    smallest = min((np.nanmin(size) for size in shown if np.isfinite(size).any()), default=largest / 10)
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    colors = plt.matplotlib.colors
    norm = colors.LogNorm(min(smallest, largest / 10), largest)
    # not from white on: the smallest elements would look like empty ones
    blues = colors.ListedColormap(plt.get_cmap("Blues")(np.linspace(0.2, 1, 256)))
    for ax, size, title in zip(axes, shown, ("Hamiltonian", "Effective Hamiltonian"), strict=True):
        image = ax.imshow(size, cmap=blues, norm=norm)
        ax.set_title(title, loc="left")
        ax.tick_params(length=0)
        if len(names) <= NAMED:
            ax.set_xticks(range(len(names)), names, rotation=90 if max(map(len, names)) > 2 else 0)
            ax.set_yticks(range(len(names)), names)
    axes[0].figure.colorbar(image, ax=list(axes), label="Size of the element", shrink=0.85)
    return axes
