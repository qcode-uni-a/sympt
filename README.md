# SymPT: Symbolic Perturbation Theory Toolbox

Welcome to **SymPT**, a Python package designed for performing symbolic perturbative transformations on quantum systems. SymPT leverages the **Schrieffer-Wolff Transformation (SWT)** and other related techniques to compute effective Hamiltonians in a systematic and efficient manner. The library offers a suite of tools for block-diagonalization, full-diagonalization, and custom transformations, supporting both time-independent and time-dependent systems.

This document provides comprehensive guidance on using SymPT, detailing its key features, algorithms, and implementation. Detailed documentation can be found [here](https://qcode-uni-a.github.io/sympt/).

---

## Table of Contents

1. [Overview](#overview)
2. [Key Features](#key-features)
3. [Installation](#installation)
4. [Usage](#usage)
   - [Basic Workflow](#basic-workflow)
   - [Examples](#examples)
   - [Checks](#checks)
5. [Core Classes](#core-classes)
   - [RDSymbol](#rdsymbol)
   - [RDBasis](#rdbasis)
   - [EffectiveFrame](#effectiveframe)
   - [Block](#block)
6. [Algorithms](#algorithms)
   - [Schrieffer-Wolff Transformation (SWT)](#schrieffer-wolff-transformation-swt)
   - [Full-Diagonalization (FD)](#full-diagonalization-fd)
   - [Arbitrary Coupling Elimination (ACE)](#arbitrary-coupling-elimination-ace)
7. [Advanced Tools](#advanced-tools)
8. [Contributing](#contributing)
9. [License](#license)

---

## Overview

SymPT is a symbolic perturbative transformation tool built to help researchers and engineers study quantum systems experiencing perturbative interactions. It computes effective Hamiltonians and performs other transformations using techniques based on SWT, FD, and ACE. The package also supports multi-block diagonalizations, with special emphasis on least-action methods.

---

## Key Features

- **Multiple Transformation Methods**: Includes routines for SWT, FD, ACE.
- **Symbolic Computation**: Powered by `sympy`, enabling exact symbolic results for quantum systems.
- **Customizable Input**: Define Hamiltonians and operators with ease using symbolic expressions.
- **Flexible Output**: Obtain results in operator, matrix, or dictionary forms.
- **Efficient Algorithms**: Leverages caching and optimized partitioning for nested commutator calculations.

---

## Installation

### From PyPI
Make sure to install SymPT in a new Python environment. To do so, you can use the Anaconda distribution platform:
```bash
conda create -n sympt python
```

SymPT is available on PyPI for easy installation:

```bash
conda activate sympt
pip install sympt
```

### From Source
To install SymPT from the source code, clone the repository and install dependencies:

```bash
git clone https://github.com/qcode-uni-a/sympt.git
cd sympt
conda activate sympt
pip install .
```

SymPT depends on Python 3.12+ and the following libraries:
- `sympy`: For symbolic computations.
- `numpy`: For matrix operations.
- `tqdm`, `colorama`, `ipython`: For progress bars, colored messages and display.
- (Optional) `matplotlib`: For visualizing results.

---

## Usage

### Basic Workflow

1. **Define Symbols and Basis**: Use `RDSymbol` and `RDBasis` to construct system components.
2. **Set Up EffectiveFrame**: Initialize the transformation frame with the Hamiltonian.
3. **Solve the Transformation**: Specify the perturbation order and method (`"SW"`, `"FD"`, or `"ACE"`).
4. **Extract Results**: Retrieve the effective Hamiltonian with `get_H`, and transform other operators into the new frame with `rotate`.

---

### Examples
Here we include two example cases of how to use SymPT. Find more in the `examples` folder of this project.
#### Example 1: Schrieffer-Wolff Transformation (SWT)

```python
from sympt import RDSymbol, RDBasis, EffectiveFrame

# Define symbols
omega = RDSymbol("omega", real=True, positive=True)
g = RDSymbol("g", order=1, real=True)

# Define basis and Hamiltonian
spin = RDBasis(name="sigma", dim=2)
s0, sx, sy, sz = spin.basis

H = omega * sz
V = g * sx

# Set up EffectiveFrame
eff_frame = EffectiveFrame(H, V, subspaces=[spin])
eff_frame.solve(max_order=2, method="SW")
H_eff = eff_frame.get_H(return_form="operator")
display(H_eff)
```

#### Example 2: Arbitrary Coupling Elimination (ACE)

```python
from sympy import Rational
from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol

# Define symbols
omega = RDSymbol("omega", order=0, real=True)
omega_z = RDSymbol("omega_z", order=0, real=True)
g = RDSymbol("g", order=1, real=True)

# Define basis and operators
spin = RDBasis(name="sigma", dim=2)
s0, sx, sy, sz = spin.basis
a = BosonOp("a")
ad = Dagger(a)

# Define Hamiltonian
H = omega * ad * a + Rational(1, 2) * omega_z * sz + g * sx * (a + ad)
mask = Block(fin=sx, inf=a, subspaces=[spin])  # this mask is equivalent to "SW" up to second order

# Solve ACE transformation
eff_frame = EffectiveFrame(H, subspaces=[spin])
eff_frame.solve(max_order=2, method="ACE", mask=mask)
H_eff = eff_frame.get_H(return_form="operator")
display(H_eff)
```

#### Example 3: Driven System, and Operators in the Effective Frame

```python
from sympy import cos
from sympt import EffectiveFrame, RDBasis, RDSymbol, hbar, t

# Define symbols
omega_z = RDSymbol("omega_z", order=0, positive=True)
omega_d = RDSymbol("omega_d", order=0, positive=True)
g = RDSymbol("g", order=1, real=True)

# A spin with an oscillating drive
spin = RDBasis(name="sigma", dim=2)
s0, sx, sy, sz = spin.basis
eff_frame = EffectiveFrame(hbar * omega_z / 2 * sz, hbar * g * cos(omega_d * t) * sx, subspaces=[spin])
eff_frame.solve(max_order=2)

H_eff = eff_frame.get_H()  # the effective Hamiltonian
sx_eff = eff_frame.rotate(sx, max_order=1)  # what sigma_x looks like in the effective frame
display(H_eff, sx_eff)
```

**Use `get_H` for the Hamiltonian and `rotate` for everything else.** With a drive, the effective frame itself moves, and this adds a term to the Hamiltonian that no other operator has:

- effective Hamiltonian (`get_H`): H_eff = U H U† + iħ (∂U/∂t) U†
- any other operator (`rotate`): O_eff = U O U†

So `rotate(H)` is not the effective Hamiltonian of a driven system. Without a drive, the two are the same.

### Checks

SymPT stops, or warns, if the input would give a wrong result:

- **Unknown operators:** only `BosonOp` and the operators of an `RDBasis` are supported. Others, such as sympy's `FermionOp` or `SigmaX`, raise an error.
- **Not Hermitian:** a coupling without its Hermitian conjugate raises an error. If only `real=True` is missing for a symbol, there is a warning.
- **Too strong couplings:** if all symbols have a value in `symbol_values`, a coupling of more than 0.1 times the energy gap between its states gives a warning, also in higher orders, such as a resonance of three photons. Only states with few bosons are checked: couplings grow with the number of bosons.

---

## Core Classes

### RDSymbol

- Represents scalar, commutative quantities with perturbative orders.
- Example: `omega = RDSymbol('omega', order=0, real=True)`

### RDBasis

- Encodes finite-dimensional subspaces and generates basis operators (e.g., Pauli or Gell-Mann matrices).
- Example: `spin = RDBasis(name='sigma', dim=2)`

### EffectiveFrame

- Central class for setting up and solving perturbative transformations.
- Methods:
  - `.solve()`: Perform the transformation. Returns the frame: `frame.solve(max_order=2).get_H()`.
  - `.get_H()`: Retrieve the effective Hamiltonian (`return_form`: `"operator"`, `"matrix"`, `"dict"`, `"dict_operator"` or `"dict_matrix"`).
  - `.get_U()`, `.get_S()`: Retrieve the transformation U and its generator S (U = exp(-S)).
  - `.project_bosons(n)`: The effective Hamiltonian with `n` bosons, ⟨n|H_eff|n⟩ (`0`, a symbol, or `{a: 1, b: 0}` for several modes).
  - `.rotate(O)`: What an operator looks like in the effective frame, U O U†. For the effective Hamiltonian use `.get_H()`: if the Hamiltonian is driven, it has an additional term (see Example 3).

### Block

- Used in ACE transformations to specify couplings to eliminate.
- Example: `mask = Block(fin=sx, inf=a)`. With several finite subspaces, pass them in the Hamiltonian's order: `subspaces=[spin, charge]`.

---

## Algorithms

### Schrieffer-Wolff Transformation (SWT)

Systematically block-diagonalizes the Hamiltonian, focusing on separating diagonal and off-diagonal terms.

### Full-Diagonalization (FD)

Fully diagonalizes the Hamiltonian, eliminating all off-diagonal elements.

### Arbitrary Coupling Elimination (ACE)

Targets specific off-diagonal couplings for elimination, allowing flexible transformations.

---

## Advanced Tools

- **`display_dict`**: Enhanced dictionary printing for Hamiltonians.
- **`group_by_operators`**: Groups terms by their operator components.
- **`get_block_mask`**: Simplifies block-off-diagonal mask creation.

---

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

---

## License

SymPT is licensed under the MIT License. See `LICENSE` for details.
