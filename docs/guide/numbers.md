---
file_format: mystnb
kernelspec:
  name: python3
---

# Energies, interactions and numerical functions

An effective Hamiltonian is often only the first step. This page shows how to get from it to

- the [energy of a state](#energies),
- the [ZZ interaction, dispersive shift, cross-Kerr interaction and anharmonicity](#interactions),
- [where a number comes from](#where-it-comes-from),
- [numbers for many parameters](#numerical-functions), for sweeps, fits and plots,
- [how accurate the result is](#how-accurate-is-it),
- plots: [what was eliminated](#before-and-after), [the levels and their shifts](#levels), and [energies against a parameter](#where-it-holds), also with [sliders](#sliders),
- [the parameters for a wanted result](#design),
- [observables](#observables) and [simulations with QuTiP](#qutip), and [derivatives with JAX](#jax).

The example is a pair of coupled transmons:

```{code-cell} ipython3
import numpy as np

from sympt import BosonOp, Dagger, EffectiveFrame, RDSymbol

omega_1 = RDSymbol("omega_1", order=0, positive=True)
omega_2 = RDSymbol("omega_2", order=0, positive=True)
alpha = RDSymbol("alpha", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)
a, b = BosonOp("a"), BosonOp("b")


def transmon(omega, a):
    return omega * Dagger(a) * a - alpha / 2 * Dagger(a) ** 2 * a**2


H = transmon(omega_1, a) + transmon(omega_2, b)
V = g * (Dagger(a) * b + Dagger(b) * a)
frame = EffectiveFrame(H, V, verbose=False).solve(max_order=2, method="FD")
```

Use `method="FD"` if you want energies: a state only has one if the effective Hamiltonian doesn't couple it to others. If it still does, there is an error.

## Energies

`energy` takes the number of bosons in each mode. Modes that are left out have none:

```{code-cell} ipython3
frame.energy({a: 1})
```

For a finite subspace, give the number of the state, which is its row in the matrices: `frame.energy({a: 1, spin: 0})`. With `order=2` you get a single order.

(interactions)=
## ZZ, dispersive shift, cross-Kerr and anharmonicity

`interaction(x, y)` is $E_{11} - E_{10} - E_{01} + E_{00}$: how much an excitation of x changes the energy of an excitation of y.

| x and y | Result |
|---|---|
| two qubits | ZZ interaction |
| two modes | cross-Kerr interaction |
| a mode and a qubit | dispersive shift, the whole 2χ |
| twice the same mode | anharmonicity, $E_2 - 2 E_1 + E_0$ |

```{code-cell} ipython3
frame.interaction(a, b)
```

```{code-cell} ipython3
frame.interaction(a, a, order=0)
```

:::{note}
The states 0 and 1 of a finite subspace are the first two rows of its matrices. With `omega_z / 2 * sz`, 0 is the state with the *higher* energy, so the dispersive shift gets the opposite sign.
:::

(where-it-comes-from)=
## Where does it come from?

`explain` takes the same as `interaction`, and lists the virtual transitions behind the result. Each path leads along the couplings to other states and back. It contributes the product of its couplings, divided by the energy gaps to the states on the way:

```{code-cell} ipython3
frame.explain(a, b)
```

With values, the contributions are numbers, with the largest one first. Here, almost the whole ZZ interaction comes from $|02\rangle$:

```{code-cell} ipython3
frame.explain(a, b, {omega_1: 5.0, omega_2: 5.3, alpha: 0.25, g: 0.005})
```

*Mixing* is the largest amplitude with which a state on the path mixes in; for a single step it is the coupling divided by the gap. Above 0.1 there is a warning sign: the path is close to a resonance.

For the energy of a state, give the state as for `energy`: `frame.explain({a: 1})`. At higher orders there is also the line *the shifts change the gaps*: the energy of the state itself moves, and with it all its gaps. Driven systems aren't supported yet.

(how-accurate-is-it)=
## How accurate is it?

`check` compares the energies with exact ones, from a numerical diagonalization, for the values you are interested in. It returns the largest error for each order, here in GHz:

```{code-cell} ipython3
frame.solve(max_order=4, method="FD")
frame.check({omega_1: 4.4, omega_2: 5.0, alpha: 0.25, g: 0.01})
```

The names of the symbols work too: `frame.check({"omega_1": 4.4, ...})`, also for the plots, `explain` and `lambdify`.

If perturbation theory works, the errors fall from order to order. If they don't, there is a warning: the couplings are too strong, or two states are close to a resonance. The states with up to one boson in each mode are compared. Driven systems aren't supported yet.

(before-and-after)=
## Before and after

`plot.matrix` draws the matrix of the Hamiltonian next to that of the effective one. Eliminated couplings are empty on the right:

```{code-cell} ipython3
frame.plot.matrix({omega_1: 4.4, omega_2: 5.0, alpha: 0.25, g: 0.05}, bosons=3);
```

The states are named by their numbers of bosons, here $|n_a n_b\rangle$, with the state of a finite subspace in front. Plots need matplotlib, which `pip install sympt[plot]` installs too.

(levels)=
## Levels and shifts

`plot.levels` draws the energy levels and how far each of them is shifted (blue). A dashed line is an eliminated coupling, with its size divided by the energy gap. It is red if that is above 0.1, close to a resonance:

```{code-cell} ipython3
frame.plot.levels({omega_1: 4.68, omega_2: 5.0, alpha: 0.25, g: 0.01});
```

(where-it-holds)=
## Energies against a parameter

`plot.energies` shows for which values the formula holds: where the lines leave the dots, it fails. Here, $|11\rangle$ and $|02\rangle$ have the same energy at $\omega_1 = 4.75$. With `shifts=True` it draws how far the coupling shifts each level, which is easier to see than the energies themselves:

```{code-cell} ipython3
values = {omega_2: 5.0, alpha: 0.25, g: 0.02}
frame.plot.energies(omega_1, np.linspace(4.5, 4.9, 200), values, shifts=True);
```

By default it shows the states with up to one boson in each mode. Others are given as for `energy`: `states=[{a: 1}, {a: 1, b: 1}]`.

(sliders)=
## Sliders

In a notebook, the plots have a slider for each symbol without a value. So you can look around before you have any numbers:

```python
frame.plot.levels()
```

The ranges fit to the values that you do give, and the sliders start away from resonances. With `{omega_2: 5.0}`, the other frequencies go up to 10 and `g` up to 0.5.

Choose a range yourself by giving it instead of a value, also for `explain`:

```python
values = {omega_2: 5.0, alpha: (0.15, 0.35), g: (0, 0.05)}
frame.plot.energies(omega_1, np.linspace(4.4, 4.9, 200), values, shifts=True)
```

```{image} ../images/sliders.gif
:alt: Two sliders above a plot. With a larger coupling, the lines leave the dots further away from the resonance.
:width: 520px
```

Sliders need ipywidgets, which `pip install sympt[plot]` installs too. They only move while the notebook is running, not in the preview on GitHub.

(numerical-functions)=
## Numerical functions: `lambdify`

`lambdify` returns a fast function for the matrix of the effective Hamiltonian, like the function of the same name in sympy. For arrays it returns one matrix for each value:

```{code-cell} ipython3
H_eff = frame.lambdify([omega_1, omega_2, alpha, g], bosons=3)

frequencies = np.linspace(4.0, 4.6, 1000)
matrices = H_eff(frequencies, 5.0, 0.25, 0.01)
matrices.shape
```

`bosons=3` keeps the states with 0, 1 and 2 bosons of each mode, and `bosons={a: 3, b: 5}` sets the modes one by one. The states are ordered as in a tensor product: the subspaces first, then the modes by name. Here, $|n_a n_b\rangle$ is number $3 n_a + n_b$, so these are the first ZZ interactions, in MHz:

```{code-cell} ipython3
E = np.diagonal(matrices, axis1=-2, axis2=-1)
zz = E[:, 4] - E[:, 3] - E[:, 1] + E[:, 0]
1e3 * zz[:3]
```

All symbols without a value have to be arguments, and for a driven system the time `t` too. `hbar` is 1 unless it is an argument.

(design)=
## Backwards: which parameters do I need?

`design` finds the parameters for a wanted result. The targets are formulas, `vary` has the parameters to find with their ranges, and `fixed` the others. Which coupling gives a ZZ interaction of 1 MHz?

```{code-cell} ipython3
ZZ = frame.interaction(a, b)
frame.design({ZZ: -0.001}, vary={g: (0, 0.05)}, fixed={omega_1: 4.4, omega_2: 5.0, alpha: 0.25})
```

The least sensitive solution is first. *If all are 1 % off* says how much the target changes with small errors of all parameters, and which one matters most. The last column has the largest error of an energy, compared with a numerical diagonalization. Solutions close to a resonance are left out.

- `design[0].values` can be used in all other functions, such as `frame.explain(a, b, design[0].values)`.
- With several targets, all of them are reached at the same time.
- A derivative can be a target too: with `ZZ.diff(omega_1)` it finds where ZZ doesn't depend on $\omega_1$.

**See also:** [](../examples/D1_Tunable_coupler.ipynb) designs a chip without ZZ interaction, and tunes it when it comes back from fabrication with other parameters.

## Observables

`operator` transforms another operator into the effective frame and returns its matrix. In the state called $|10\rangle$, a small part of the excitation is in the other transmon:

```{code-cell} ipython3
n_b = frame.lambdify([omega_1, omega_2, alpha, g], bosons=3, operator=Dagger(b) * b)
n_b(4.4, 5.0, 0.25, 0.01)[3, 3]
```

(qutip)=
## Simulations with QuTiP

The matrices become QuTiP objects with the dimensions of the subspaces and modes:

```python
import qutip

dims = [[3, 3], [3, 3]]
H = qutip.Qobj(H_eff(4.4, 5.0, 0.25, 0.01), dims=dims)
observable = qutip.Qobj(n_b(4.4, 5.0, 0.25, 0.01), dims=dims)
result = qutip.sesolve(H, qutip.basis([3, 3], [1, 0]), np.linspace(0, 100, 201), e_ops=[observable])
```

(jax)=
## Derivatives with JAX

With `modules="jax"` the function can be differentiated and compiled, for example for fits. This is how the energy of $|10\rangle$ changes with $\omega_1$:

```python
import jax

H_jax = frame.lambdify([omega_1, omega_2, alpha, g], bosons=3, modules="jax")
slope = jax.grad(lambda omega: H_jax(omega, 5.0, 0.25, 0.01)[3, 3])(4.4)
```

**See also:** [](../examples/I3_ZZ_interaction_from_formula_to_numbers.ipynb) compares these results with exact numerics.
