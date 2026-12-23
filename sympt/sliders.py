"""Sliders in a notebook, with ipywidgets, which is an optional dependency: ``pip install sympt[plot]``."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from sympy import latex


def has_ranges(values: Mapping[Any, Any] | None) -> bool:
    """Whether a value is a range such as ``(0, 0.1)``, which asks for a slider."""
    return any(isinstance(value, tuple) for value in (values or {}).values())


def with_sliders(show: Callable[[dict[Any, Any]], None], values: Mapping[Any, Any]) -> Any:
    """
    Returns a widget with a slider for each range in `values`, and below them what `show` shows for the chosen values.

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
                value=(low + high) / 2,
                step=(high - low) / 200,
                description=f"${latex(symbol)}$",
                readout_format=".4g",
            )

    def update(**positions: float) -> None:
        chosen = {symbol: np.array(position) for symbol, position in zip(sliders, positions.values(), strict=True)}
        show({**values, **chosen})

    controls = {f"slider_{k}": slider for k, slider in enumerate(sliders.values())}
    return ipywidgets.VBox([*sliders.values(), ipywidgets.interactive_output(update, controls)])
