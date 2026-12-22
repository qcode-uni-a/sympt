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

It also returns matrices (`"matrix"`) and dictionaries with one entry for each product of bosonic operators (`"dict"`). After it, `frame.H_corrections` has each order on its own.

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
