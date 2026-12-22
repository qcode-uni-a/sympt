---
file_format: mystnb
kernelspec:
  name: python3
---

# Drives, and operators in the effective frame

A drive is a sine, cosine or exponential of the time `t`. All frequencies must have the same perturbative order.

```{code-cell} ipython3
from sympy import cos

from sympt import EffectiveFrame, RDBasis, RDSymbol, hbar, t

omega_z = RDSymbol("omega_z", order=0, positive=True)
omega_d = RDSymbol("omega_d", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)

spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
H = hbar * omega_z / 2 * sz
V = hbar * g * cos(omega_d * t) * sx
frame = EffectiveFrame(H, V, subspaces=[spin], verbose=False).solve(max_order=2)
frame.get_H()
```

The effective Hamiltonian of a driven system can still depend on the time, as here.

## `get_H` for the Hamiltonian, `rotate` for everything else

`rotate` shows what another operator looks like in the effective frame:

```{code-cell} ipython3
frame.rotate(sx, max_order=1)
```

With a drive, the effective frame itself moves, and this adds a term to the Hamiltonian that no other operator has:

- effective Hamiltonian (`get_H`): $H_\mathrm{eff} = U H U^\dagger + i \hbar\, (\partial U / \partial t)\, U^\dagger$
- any other operator (`rotate`): $O_\mathrm{eff} = U O U^\dagger$

So `rotate(H)` is not the effective Hamiltonian of a driven system. Without a drive, the two are the same.
