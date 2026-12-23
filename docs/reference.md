# Reference

## Frame

```{eval-rst}
.. currentmodule:: sympt
.. autoclass:: EffectiveFrame
   :members: solve, get_H, check, plot, energy, interaction, explain, design, project_bosons, lambdify, rotate, get_U, get_S
```

## Plots

```{eval-rst}
.. autoclass:: sympt.plots.FramePlots
   :members:
```

## Explanations and designs

```{eval-rst}
.. autoclass:: sympt.explain.Explanation
   :members: total
.. autoclass:: sympt.explain.Contribution
.. autoclass:: sympt.design.Design
.. autoclass:: sympt.design.Solution
   :members: spread
```

## Symbols, operators and masks

```{eval-rst}
.. autoclass:: RDSymbol
.. autoclass:: RDBasis
   :members:
.. autoclass:: RDOperator
.. autoclass:: Block
   :members:
.. autofunction:: get_block_mask
```

## Tools

```{eval-rst}
.. autofunction:: display_dict
.. autofunction:: group_by_operators
```

## Inside SymPT

What an operator looks like inside the solver, for those who work on SymPT:

```{eval-rst}
.. autoclass:: Expression
.. autoclass:: MulGroup
.. autoclass:: Blocks
.. autoclass:: RDCompositeBasis
```
