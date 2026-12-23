"""Sliders in a notebook, with ipywidgets, which is an optional dependency: ``pip install sympt[plot]``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any

import numpy as np
from IPython.core.getipython import get_ipython
from sympy import latex

from sympt.classes import t

if TYPE_CHECKING:
    from sympt.solver import EffectiveFrame

# From how many combinations of values the first ones of the sliders are chosen.
TRIES = 50


def has_ranges(values: Mapping[Any, Any] | None) -> bool:
    """Whether a value is a range such as ``(0, 0.1)``, which asks for a slider."""
    return any(isinstance(value, tuple) for value in (values or {}).values())


def order_of(symbol: Any) -> float:
    """Returns the perturbative order of a symbol, 0 for an ordinary one."""
    return float(getattr(symbol, "order", 0))


def default_range(symbol: Any, values: Mapping[Any, Any]) -> tuple[float, float]:
    """
    Returns a range for a symbol: up to twice the largest of the other unperturbed values, or 2 if there are none. For
    perturbative ones it is a tenth of this value for each order. A range counts with its middle.
    """
    known = [abs(np.mean(value)) for other, value in values.items() if other != t and order_of(other) == 0]
    scale, order = float(max(known, default=0)) or 1.0, order_of(symbol)
    return 0.0, 10 / scale if symbol == t else scale * (0.1**order if order else 2)


def with_ranges(
    frame: EffectiveFrame, values: Mapping[Any, Any] | None, bosons: Any, axis: Mapping[Any, Any] | None = None
) -> tuple[dict[Any, Any], dict[Any, float]]:
    """
    Returns the values with a range for each symbol that has none, and where the sliders of these symbols start.

    They start away from resonances: of some combinations, the one with the smallest effect of the couplings. `axis` has
    the symbol and the values of a horizontal axis. Without a notebook or ipywidgets, no ranges are added.
    """
    values, axis = frame._values(values), axis or {}
    given = {**(frame.symbol_values or {}), **values, **axis}
    missing = sorted(frame._symbols - set(given), key=lambda symbol: (order_of(symbol), str(symbol)))
    if not missing or not hasattr(get_ipython(), "kernel") or find_spec("ipywidgets") is None:
        return values, {}
    values.update({symbol: default_range(symbol, given) for symbol in missing})

    ranges = {symbol: value for symbol, value in values.items() if isinstance(value, tuple)}
    random, tried = np.random.default_rng(1), {}
    for symbol, (low, high) in ranges.items():
        part = np.full(TRIES, 0.5)
        if symbol in missing and order_of(symbol) == 0:
            part[1:] = random.integers(6, 19, TRIES - 1) / 20
        tried[symbol] = low + part * (high - low)
    middle = {symbol: np.full(TRIES, np.mean(grid)) for symbol, grid in axis.items()}
    # not exactly at the round values: a resonance is slow to calculate, and this close to it the effect is large, too
    shifted = {symbol: tries * (1 + 1e-7 * random.random()) for symbol, tries in tried.items()}
    full, orders, _, _, numbers = frame._matrices({**values, **shifted, **middle}, bosons)
    few = np.tile([sum(state) <= 2 for state in np.ndindex(*numbers)], full.shape[-1] // int(np.prod(numbers)))
    full, *orders = [np.broadcast_to(order, full.shape)[:, few][:, :, few] for order in (full, *orders)]
    energies = np.diagonal(orders[0], axis1=1, axis2=2).real
    with np.errstate(divide="ignore", invalid="ignore"):
        mixing = np.nan_to_num(abs(full - orders[0]) / abs(energies[:, :, None] - energies[:, None]), nan=0)
        mixing[:, np.eye(few.sum(), dtype=bool)] = 0
        shifts = np.nan_to_num(abs(sum(orders[2:], np.zeros_like(full))) / abs(energies).max(), nan=np.inf)
    best = int((mixing + shifts).max(axis=(1, 2)).argmin())
    return values, {symbol: float(tried[symbol][best]) for symbol in missing}


def with_sliders(
    show: Callable[[dict[Any, Any]], None], values: Mapping[Any, Any], starts: Mapping[Any, float] | None = None
) -> Any:
    """
    Returns a widget with a slider for each range in `values`, and below them what `show` shows for the chosen values.

    A slider starts at its value in `starts`, or in the middle.

    `show` gets the values of the sliders as arrays without dimensions, which `EffectiveFrame._matrices` keeps as
    arguments of its functions: they are compiled once and not for each position.
    """
    try:
        import ipywidgets
    except ImportError as error:
        raise ImportError("Sliders need ipywidgets: pip install sympt[plot]") from error
    sliders = {}
    for symbol, value in values.items():
        if isinstance(value, tuple):
            low, high = map(float, value)
            sliders[symbol] = ipywidgets.FloatSlider(
                min=low,
                max=high,
                value=(starts or {}).get(symbol, (low + high) / 2),
                step=(high - low) / 200,
                description=f"${latex(symbol)}$",
                readout_format=".4g",
            )

    def update(**positions: float) -> None:
        chosen = {symbol: np.array(position) for symbol, position in zip(sliders, positions.values(), strict=True)}
        show({**values, **chosen})

    controls = {f"slider_{k}": slider for k, slider in enumerate(sliders.values())}
    return ipywidgets.VBox([*sliders.values(), ipywidgets.interactive_output(update, controls)])
