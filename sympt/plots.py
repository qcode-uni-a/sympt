"""Plots of a frame, with matplotlib, which is an optional dependency: ``pip install sympt[plot]``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from sympy.physics.quantum.boson import BosonOp

if TYPE_CHECKING:
    from sympt.solver import EffectiveFrame

# Elements that are smaller than this, compared with the largest one, count as 0.
NOTHING = 1e-6

# Up to this number of states, each one has its name at the axes.
NAMED = 16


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
        full, orders, dims, numbers = self._frame._matrices(values, bosons)
        return before_and_after(full, sum(orders), names_of_states(dims, numbers), axes)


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
