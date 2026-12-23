"""
How long typical problems take: `pytest benchmarks` (with the dependency group `benchmark`).

One problem for each kind of work the solver does. CI runs them for main and for the pull request on the same machine and
shows both in the summary of the job. To compare two versions yourself:

    pytest benchmarks --benchmark-save=before
    pytest benchmarks --benchmark-compare --benchmark-columns=min,median

Every solve starts with empty caches, as in a new session.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import sympy as sp
from sympy.core.cache import clear_cache

from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, hbar, t
from sympt.utils import substituted_terms

type Benchmark = Any  # the fixture of pytest-benchmark

a, b, c = BosonOp("a"), BosonOp("b"), BosonOp("c")
spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
w, W, nu = (RDSymbol(name, order=0, positive=True) for name in ("w", "W", "nu"))
g, h = RDSymbol("g", order=1, positive=True), RDSymbol("h", order=1, positive=True)


def number(mode: BosonOp) -> sp.Expr:
    return Dagger(mode) * mode


def run(benchmark: Benchmark, solve: Callable[[], EffectiveFrame], rounds: int = 3) -> None:
    """Times solving a problem and reading its effective Hamiltonian."""

    def empty_caches() -> None:
        clear_cache()
        substituted_terms.cache_clear()

    benchmark.pedantic(lambda: solve().get_H(), setup=empty_caches, rounds=rounds, warmup_rounds=1)


# ---- Bosons ------------------------------------------------------------------------------------------------------------


def test_quartic_oscillator(benchmark: Benchmark) -> None:
    H, V = number(a), g * (((a + Dagger(a)) / sp.sqrt(2)) ** 4).expand()
    run(benchmark, lambda: EffectiveFrame(H, V, verbose=False).solve(max_order=3, method="FD"))


def test_coupled_oscillators(benchmark: Benchmark) -> None:
    H, V = w * number(a) + W * number(b), g * (a + Dagger(a)) * (b + Dagger(b))
    run(benchmark, lambda: EffectiveFrame(H, V, verbose=False).solve(max_order=4, method="FD"))


def test_transmons_with_a_coupler(benchmark: Benchmark) -> None:
    # three modes, anharmonic: every energy denominator depends on the numbers of bosons
    alpha = RDSymbol("alpha", order=0, positive=True)
    kerr = [-alpha / 2 * Dagger(mode) ** 2 * mode**2 for mode in (a, b)]
    H = w * number(a) + W * number(b) + nu * number(c) + kerr[0] + kerr[1]
    V = g * (Dagger(a) * c + Dagger(c) * a) + h * (Dagger(b) * c + Dagger(c) * b)
    run(benchmark, lambda: EffectiveFrame(H, V, verbose=False).solve(max_order=3, method="FD"), rounds=1)


def test_jaynes_cummings(benchmark: Benchmark) -> None:
    H = w * number(a) + W / 2 * sz
    V = g * (Dagger(a) * (sx - sp.I * sy) + a * (sx + sp.I * sy)) / 2
    run(benchmark, lambda: EffectiveFrame(H, V, subspaces=spin, verbose=False).solve(max_order=6))


# ---- Several finite subspaces ------------------------------------------------------------------------------------------


def test_chain_of_spins(benchmark: Benchmark) -> None:
    # the result is written with 64 operators
    spins = [RDBasis(f"s_{i}", dim=2) for i in range(3)]
    H = sum(((w + i * nu) * s.basis[3] for i, s in enumerate(spins)), W * spins[0].basis[3] * spins[1].basis[3])
    V = g * sum((s.basis[1] for s in spins), sp.S.Zero) + h * spins[1].basis[1] * spins[2].basis[1]
    run(benchmark, lambda: EffectiveFrame(H, V, subspaces=spins, verbose=False).solve(max_order=2), rounds=1)


# ---- Matrices ----------------------------------------------------------------------------------------------------------


def test_many_states_with_few_couplings(benchmark: Benchmark) -> None:
    # 32 states, each one coupled to 5 others, as for a chain of spins
    H = sp.diag(*[w * i.bit_count() + W * i / 100 for i in range(32)])
    V = sp.Matrix(32, 32, lambda i, j: g if (int(i) ^ int(j)).bit_count() == 1 else 0)
    run(benchmark, lambda: EffectiveFrame(H, V, verbose=False).solve(max_order=2, method="FD"), rounds=1)


@pytest.mark.parametrize(("size", "order", "symbolic"), [(4, 4, True), (6, 3, True), (10, 4, False), (20, 3, False)])
def test_two_blocks(benchmark: Benchmark, size: int, order: int, symbolic: bool) -> None:
    half = size // 2
    energies = [sp.Rational(1 + i + 40 * (i >= half), 7) for i in range(size)]
    if symbolic:
        energies = [RDSymbol(f"E_{i}", order=0, positive=True) for i in range(size)]
    numbers = np.random.default_rng(0).integers(-9, 10, (size, size))
    V = g * sp.Matrix(size, size, lambda i, j: sp.Rational(int(numbers[i, j] + numbers[j, i]), 10))
    mask = Block(fin=np.array([[int(i < half <= j) for j in range(size)] for i in range(size)]))
    H = sp.diag(*energies) + V
    run(benchmark, lambda: EffectiveFrame(H, verbose=False).solve(max_order=order, method="ACE", mask=mask))


# ---- Drives ------------------------------------------------------------------------------------------------------------


def test_driven_spin(benchmark: Benchmark) -> None:
    H, V = hbar * W / 2 * sz, hbar * g * sp.cos(nu * t) * sx
    run(benchmark, lambda: EffectiveFrame(H, V, subspaces=spin, verbose=False).solve(max_order=4, method="FD"))


def test_electric_dipole_spin_resonance(benchmark: Benchmark) -> None:
    # notebook C3
    omega, E, B, alpha = (RDSymbol(name, order=1, positive=True) for name in ("omega", "E", "B", "alpha"))
    theta = RDSymbol("theta", order=0, real=True)
    H = hbar * w * number(a) - B / 2 * sz
    V = E * sp.sin(omega * t) * (a + Dagger(a))
    V += sp.I * alpha * (Dagger(a) - a) * (sp.cos(theta) * sy + sp.sin(theta) * sz)
    run(benchmark, lambda: EffectiveFrame(H, V, subspaces=spin, verbose=False).solve(max_order=5))
