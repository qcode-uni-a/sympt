---
file_format: mystnb
kernelspec:
  name: python3
---

# Getting started

A calculation has four steps: define the symbols and operators, set up the frame with the Hamiltonian, solve, and read the result.

## Symbols and operators

Every symbol is an `RDSymbol` with a **perturbative order**: 0 for the energies of the unperturbed system, 1 for a small coupling. Declare real symbols with `real=True` or `positive=True`, which keeps the results short.

Finite systems, such as a spin, have an `RDBasis`. For two states, its operators are the identity and the Pauli matrices. Modes have a `BosonOp`.

```{code-cell} ipython3
from sympt import BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol

omega = RDSymbol("omega", order=0, positive=True)
omega_z = RDSymbol("omega_z", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)

spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
a = BosonOp("a")
```

## Hamiltonian and solution

This is the quantum Rabi model, a spin coupled to a mode. `H` is the part that stays, and `V` the coupling to eliminate:

```{code-cell} ipython3
H = omega * Dagger(a) * a + omega_z / 2 * sz
V = g * sx * (a + Dagger(a))

frame = EffectiveFrame(H, V, subspaces=[spin], verbose=False)
frame.solve(max_order=2, method="SW")
```

In a notebook, a frame shows its result: the whole formula, and what each term does. The other parts open with a click, such as the couplings that were eliminated and their energy gaps.

`get_H` returns the effective Hamiltonian as a sympy expression, to calculate with:

```{code-cell} ipython3
frame.get_H()
```

It also returns matrices (`"matrix"`) and dictionaries with one entry for each product of bosonic operators (`"dict"`). `frame.H_corrections` has each order on its own.

## If the unperturbed part isn't diagonal

An electron in a double quantum dot is on the left or on the right, and it tunnels between them. In the operators for "left" and "right", the energies aren't diagonal. Write the Hamiltonian like this anyway:

```{code-cell} ipython3
epsilon = RDSymbol("epsilon", order=0, positive=True)  # energy difference of the dots
t_c = RDSymbol("t_c", order=0, positive=True)  # tunneling
g_c = RDSymbol("g_c", order=1, positive=True)  # coupling to a resonator

position = RDBasis("tau", dim=2)
_, tx, ty, tz = position.basis

dot = epsilon / 2 * tz + t_c * tx
coupling = g_c * tz * (a + Dagger(a))
double_dot = EffectiveFrame(dot + omega * Dagger(a) * a, coupling, position, verbose=False).solve(max_order=2)
double_dot.get_H("dict")[Dagger(a) * a]  # the frequency of the resonator, which depends on the electron
```

SymPT solves the problem with the eigenstates of the unperturbed part, and writes the result with your operators again: `tz` is still "left or right".

Energies belong to the eigenstates. So for `energy`, `explain`, the plots and masks, the states 0, 1, … are the eigenstates, and 0 has the higher energy of two:

```{code-cell} ipython3
double_dot.energy({position: 0}, order=0)
```

This always works for two states, also for each of several subspaces, and for more states if their energies are numbers or at most square roots.

**See also:** [](../examples/C6_Flopping_mode_spin_qubit.ipynb) derives the coupling of a spin in a double quantum dot to a resonator, and of two spins with each other.

## Methods

| `method` | What it eliminates |
|---|---|
| `"SW"` | the couplings in `V`: Schrieffer–Wolff transformation |
| `"FD"` | everything that isn't diagonal: full diagonalization. `V` may be part of `H` |
| `"ACE"` | the couplings selected by `mask`: arbitrary coupling elimination |

The result above still has terms with $a^2$, because the Schrieffer–Wolff transformation only eliminates the coupling itself. Full diagonalization removes them too:

```{code-cell} ipython3
frame.solve(max_order=2, method="FD").get_H()
```

For `"ACE"`, a `Block` says which couplings to eliminate, by their finite part and their bosonic part. The Hermitian conjugate is added automatically. With several finite subspaces, list them in the same order as for the frame:

```{code-cell} ipython3
from sympt import Block

mask = Block(fin=sx, inf=a, subspaces=[spin])
frame.solve(max_order=2, method="ACE", mask=mask).get_H()
```

A Hamiltonian can also be a sympy matrix. Then `subspaces` isn't needed.

**Next:** [](numbers.md)
