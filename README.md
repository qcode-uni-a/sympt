# SymPT: Symbolic Perturbation Theory

[![PyPI](https://img.shields.io/pypi/v/sympt)](https://pypi.org/project/sympt/)
[![Python](https://img.shields.io/pypi/pyversions/sympt)](https://pypi.org/project/sympt/)
[![Tests](https://github.com/qcode-uni-a/sympt/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/qcode-uni-a/sympt/actions/workflows/tests.yml?query=branch%3Amain)
[![Documentation](https://img.shields.io/badge/docs-online-blue)](https://qcode-uni-a.github.io/sympt/)
[![Paper](https://img.shields.io/badge/arXiv-2412.10240-b31b1b)](https://arxiv.org/abs/2412.10240)
[![License](https://img.shields.io/pypi/l/sympt)](https://github.com/qcode-uni-a/sympt/blob/main/LICENSE)

**SymPT** is a Python package that derives effective Hamiltonians of quantum systems as formulas. It uses the Schrieffer–Wolff transformation and related methods, for spins and other finite systems, bosonic modes, and periodic drives.

**[Documentation](https://qcode-uni-a.github.io/sympt/)** · [Getting started](https://qcode-uni-a.github.io/sympt/guide/getting_started.html) · [Examples](https://qcode-uni-a.github.io/sympt/examples.html) · [Reference](https://qcode-uni-a.github.io/sympt/reference.html) · [Paper](https://arxiv.org/abs/2412.10240)

## Installation

```bash
pip install sympt          # or sympt[plot], for plots with matplotlib
```

SymPT needs Python 3.12 or newer.

## Example

Two transmons with a coupling `g`. How does the excitation of one shift the frequency of the other?

```python
from sympt import BosonOp, Dagger, EffectiveFrame, RDSymbol

omega_1 = RDSymbol("omega_1", order=0, positive=True)
omega_2 = RDSymbol("omega_2", order=0, positive=True)
alpha = RDSymbol("alpha", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)  # the small parameter
a, b = BosonOp("a"), BosonOp("b")


def transmon(omega, a):
    return omega * Dagger(a) * a - alpha / 2 * Dagger(a) ** 2 * a**2


H = transmon(omega_1, a) + transmon(omega_2, b)
V = g * (Dagger(a) * b + Dagger(b) * a)

frame = EffectiveFrame(H, V).solve(max_order=2, method="FD")
frame.get_H()  # the effective Hamiltonian
frame.interaction(a, b)  # the ZZ interaction
```

The last line gives 4αg² / ((α − ω₁ + ω₂)(α + ω₁ − ω₂)).

## Features

- **Methods:** Schrieffer–Wolff transformation, full diagonalization, and the elimination of any couplings you choose (ACE), to any order.
- **Systems:** spins and other finite systems, bosonic modes without a cutoff, matrices, unperturbed parts that aren't diagonal, and [periodic drives](https://qcode-uni-a.github.io/sympt/guide/driven.html).
- **Formulas:** effective Hamiltonians, operators in the effective frame, energies, ZZ interactions, dispersive shifts and anharmonicities.
- **Understanding:** [where a result comes from](https://qcode-uni-a.github.io/sympt/guide/numbers.html#where-it-comes-from), how accurate it is, and plots with sliders in notebooks.
- **Design:** [the parameters for a wanted result](https://qcode-uni-a.github.io/sympt/examples/D1_Tunable_coupler.html), such as a chip without ZZ interaction.
- **Numbers:** [fast functions](https://qcode-uni-a.github.io/sympt/guide/numbers.html) with numpy or JAX for sweeps, fits and simulations.

## Contributing

We welcome contributions! Please:
1. Fork the repository.
2. Create a feature branch.
3. Submit a pull request with detailed descriptions.

To run the tests (CI runs them on every supported Python, with the newest and the oldest
supported dependencies, and runs every example notebook):

```bash
pip install -e . --group test        # or: uv pip install -e . --group test
pytest
pip install --group examples         # the example notebooks
pytest --nbmake examples
pip install --group docs             # the documentation
sphinx-build docs docs/_build
```

`tests/test_published_results.py` compares SymPT with published formulas and exactly solvable models. It is also the
benchmark for the solver: `pytest tests/test_published_results.py --durations=0` lists the time of each model.

Code style is checked before every commit by [pre-commit](https://pre-commit.com) (ruff for
lint and format, with explicit absolute imports only: `from sympt.classes import RDSymbol`,
never `from .classes import ...` or `import *`). Set it up once:

```bash
pip install pre-commit               # or: uv tool install pre-commit
pre-commit install
pre-commit run --all-files           # what CI checks
```

## Citation

If you use SymPT in your research, please cite:

> G. F. Diotallevi, L. Reascos, and M. Benito, "SymPT: a comprehensive tool for automating effective Hamiltonian derivations", [arXiv:2412.10240](https://arxiv.org/abs/2412.10240) (2024).

## License

SymPT is licensed under the MIT License. See `LICENSE` for details.
