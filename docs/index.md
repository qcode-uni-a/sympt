# SymPT

SymPT (Symbolic Perturbation Theory) is a Python package that derives effective Hamiltonians of quantum systems as formulas. It uses the Schrieffer–Wolff transformation and related methods, for spins and other finite systems, bosonic modes, and periodic drives.

```shell
pip install sympt
```

For two transmons with a coupling $g$, for example, it finds how the excitation of one shifts the frequency of the other:

$$ZZ = \frac{4 \alpha g^2}{\alpha^2 - (\omega_1 - \omega_2)^2}$$

**Where to find what:**

| | |
|---|---|
| Derive an effective Hamiltonian | [](guide/getting_started.md) |
| Energies, ZZ, dispersive shifts, anharmonicity; numerical functions for sweeps, fits and simulations | [](guide/numbers.md) |
| Find the parameters for a wanted result | [](guide/numbers.md#design) |
| Where a result comes from | [](guide/numbers.md#where-it-comes-from) |
| How accurate a result is | [](guide/numbers.md#how-accurate-is-it) |
| Drives, and operators in the effective frame | [](guide/driven.md) |
| What an error or warning means | [](guide/checks.md) |
| Complete calculations, many of them from papers | [](examples.md) |
| Classes and functions | [](reference.md) |
| What is new | [](changelog.md) |

```{toctree}
:hidden:
:caption: Guide

guide/getting_started
guide/numbers
guide/driven
guide/checks
```

```{toctree}
:hidden:
:caption: More

examples
reference
changelog
about
```
