"""
Effective Hamiltonians against published formulas and exactly solvable models.

The expected results are written down from the cited equations (with hbar = 1 where it doesn't matter), not computed with
SymPT. Models from the example notebooks are marked with the notebook's name.
"""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pytest
import sympy as sp
from sympy import I, Rational, cos, exp, sin, sqrt

from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, hbar, t

a, b = BosonOp("a"), BosonOp("b")
ad, bd = Dagger(a), Dagger(b)
spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
splus, sminus = (sx + I * sy) / 2, (sx - I * sy) / 2
n = sp.Symbol("n", integer=True, nonnegative=True)

omega_r = RDSymbol("omega_r", order=0, positive=True)
omega_q = RDSymbol("omega_q", order=0, positive=True)
g = RDSymbol("g", order=1, positive=True)
Delta = omega_q - omega_r


def is_zero(expression: sp.Expr) -> bool:
    return sp.simplify(sp.expand(expression)) == 0


def series(expression: sp.Expr, order: int) -> sp.Expr:
    """The expansion in g up to the given order, for a function of g^2."""
    x = sp.Symbol("x")
    return expression.subs(g**2, x).series(x, 0, order // 2 + 1).removeO().subs(x, g**2)


def numeric(expression: sp.Expr | sp.MatrixBase, values: Mapping[Any, float]) -> np.ndarray:
    """The value of an expression or matrix as complex numbers."""
    return np.array(sp.Matrix([expression]).subs(values).evalf(30), dtype=complex)


# ---- Jaynes-Cummings model -------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def jaynes_cummings() -> EffectiveFrame:
    H0 = omega_r * ad * a + omega_q / 2 * sz
    frame = EffectiveFrame(H0, g * (ad * sminus + a * splus), subspaces=spin, verbose=False)
    return frame.solve(max_order=6, method="SW")


def test_jaynes_cummings_dispersive_hamiltonian(jaynes_cummings: EffectiveFrame) -> None:
    # Boissonneault, Gambetta, Blais, Phys. Rev. A 79, 013819 (2009), arXiv:0810.1336, Eq. for H_s^D to third order
    # in lambda = g / Delta: chi is corrected, and a Kerr term with zeta = -g^4 / Delta^3 appears. The paper leaves out
    # the constant chi / 2 (compare with its exact form in the next test)
    chi, zeta = g**2 * (1 - g**2 / Delta**2) / Delta, -(g**4) / Delta**3
    expected = (omega_r + zeta) * n + (omega_q + 2 * chi * (n + Rational(1, 2))) * sz / 2 + zeta * n**2 * sz
    result = sum(jaynes_cummings.project_bosons(n, order=k) for k in range(5))
    assert is_zero(result - expected - chi / 2)


def test_jaynes_cummings_exact_energies(jaynes_cummings: EffectiveFrame) -> None:
    # the same paper, H_s^D exactly: omega_r a^dagger a + omega_q sz / 2 - Delta (1 - sqrt(1 + 4 lambda^2 N_q)) sz / 2,
    # with N_q = a^dagger a + |e><e|; here to sixth order
    result = jaynes_cummings.project_bosons(n, return_form="matrix")
    for i, (sign, excitations) in enumerate(((1, n + 1), (-1, n))):
        exact = omega_r * n + sign * (omega_q - Delta * (1 - sqrt(1 + 4 * g**2 * excitations / Delta**2))) / 2
        assert is_zero(result[i, i] - series(exact, 6))
    assert result[0, 1] == result[1, 0] == 0


# ---- Transmon and resonator ------------------------------------------------------------------------------------------


def test_transmon_dispersive_shifts() -> None:
    # Blais, Grimsmo, Girvin, Wallraff, Rev. Mod. Phys. 93, 025005 (2021), arXiv:2005.12667: for each transmon level j the
    # Lamb shift Lambda_j = chi_{j-1,j} and the dispersive shift chi_j = chi_{j-1,j} - chi_{j,j+1}, with
    # chi_{j-1,j} = j g^2 / (Delta - (j - 1) E_C)
    E_C = RDSymbol("E_C", order=0, positive=True)
    H0 = omega_r * ad * a + omega_q * bd * b - E_C / 2 * bd**2 * b**2
    frame = EffectiveFrame(H0, g * (bd * a + b * ad), verbose=False).solve(max_order=2)

    def chi(j: int) -> sp.Expr:
        return j * g**2 / (Delta - (j - 1) * E_C)

    for j in range(4):
        expected = omega_r * n + omega_q * j - E_C / 2 * j * (j - 1) + chi(j) + (chi(j) - chi(j + 1)) * n
        assert is_zero(frame.project_bosons({a: n, b: j}) - expected)

    # the qubit's shift of the resonator, chi = -g^2 E_C / (Delta (Delta - E_C)), not the two-level g^2 / Delta
    energy = {(i, j): frame.project_bosons({a: i, b: j}) for i in (0, 1) for j in (0, 1)}
    shift = (energy[1, 1] - energy[0, 1] - energy[1, 0] + energy[0, 0]) / 2
    assert is_zero(shift + g**2 * E_C / (Delta * (Delta - E_C)))


def test_transmon_shift_with_counter_rotating_terms() -> None:
    # notebook I1; Pymablock, SciPost Phys. Codebases 50 (2025), arXiv:2404.03728, Section "Dispersive shift of a transmon"
    omega_t = RDSymbol("omega_t", order=0, positive=True)
    alpha = RDSymbol("alpha", order=0, positive=True)
    H0 = -omega_t * bd * b + omega_r * ad * a + alpha / 2 * bd**2 * b**2  # with the paper's sign of omega_t
    frame = EffectiveFrame(H0, -g * (bd - b) * (ad - a), verbose=False).solve(max_order=2)
    E = {(i, j): frame.project_bosons({a: i, b: j}, order=2) for i in (0, 1) for j in (0, 1)}
    chi = (
        -2 * g**2 / (alpha + omega_r - omega_t)
        + 2 * g**2 / (-alpha + omega_r + omega_t)
        - 2 * g**2 / (omega_r + omega_t)
        + 2 * g**2 / (omega_r - omega_t)
    )
    shift = (E[1, 1] - E[0, 1]) - (E[1, 0] - E[0, 0])
    assert is_zero(shift - chi)


def test_multilevel_atom() -> None:
    # Blais et al. (above), H = sum_j omega_j |j><j| + omega_r a^dagger a + i sum_ij g_ij |i><j| (a^dagger - a):
    # Lambda_j = sum_i g_ij^2 / (omega_j - omega_i - omega_r) and
    # chi_j = sum_i g_ij^2 (1 / (omega_j - omega_i - omega_r) - 1 / (omega_i - omega_j - omega_r))
    levels = [RDSymbol(f"w{j}", order=0, real=True) for j in range(3)]
    couplings = {(i, j): RDSymbol(f"g{i}{j}", order=1, real=True) for i, j in ((0, 1), (0, 2), (1, 2))}
    G = sp.Matrix(3, 3, lambda i, j: 0 if i == j else couplings[min(i, j), max(i, j)])
    H0 = sp.diag(*levels) + omega_r * ad * a * sp.eye(3)
    frame = EffectiveFrame(H0, I * G * (ad - a), verbose=False).solve(max_order=2)
    result = frame.project_bosons(n, return_form="matrix")
    for j, w in enumerate(levels):
        up = [G[i, j] ** 2 / (w - levels[i] - omega_r) for i in range(3) if i != j]
        down = [G[i, j] ** 2 / (levels[i] - w - omega_r) for i in range(3) if i != j]
        assert is_zero(result[j, j] - (w + omega_r * n + sum(up) + (sum(up) - sum(down)) * n))


# ---- Oscillators -----------------------------------------------------------------------------------------------------


def test_quartic_oscillator() -> None:
    # Bender and Wu, Phys. Rev. 184, 1231 (1969): H = p^2/2 + x^2/2 + lambda x^4. The ground state energy is
    # 1/2 + 3/4 lambda - 21/8 lambda^2 + 333/16 lambda^3 - 30885/128 lambda^4 + ...
    x = (a + ad) / sqrt(2)
    frame = EffectiveFrame(ad * a + Rational(1, 2), verbose=False, V=g * (x**4).expand())
    frame.solve(max_order=4, method="FD")
    coefficients = (Rational(1, 2), Rational(3, 4), -Rational(21, 8), Rational(333, 16), -Rational(30885, 128))
    for order, coefficient in enumerate(coefficients):
        assert is_zero(frame.project_bosons(0, order=order) - coefficient * g**order)


def test_displaced_oscillator() -> None:
    # exactly solvable: a constant force shifts every level by -g^2 / omega, at all orders
    frame = EffectiveFrame(omega_r * ad * a, g * (a + ad), verbose=False).solve(max_order=6, method="SW")
    assert is_zero(frame.get_H() - omega_r * ad * a + g**2 / omega_r)


def test_coupled_oscillators() -> None:
    # exactly solvable: beam-splitter coupled modes have frequencies (w1 + w2)/2 +- sqrt(((w1 - w2)/2)^2 + g^2)
    H0 = omega_q * ad * a + omega_r * bd * b
    frame = EffectiveFrame(H0, g * (ad * b + bd * a), verbose=False).solve(max_order=6)
    m = sp.Symbol("m", integer=True, nonnegative=True)
    shift = Delta / 2 * (sqrt(1 + 4 * g**2 / Delta**2) - 1)
    expected = (omega_q + series(shift, 6)) * n + (omega_r - series(shift, 6)) * m
    # (exact rational frequencies: comparing with both as symbols takes far longer than solving)
    frequencies = {omega_q: Rational(17, 5), omega_r: Rational(9, 7)}
    assert is_zero((frame.project_bosons({a: n, b: m}) - expected).subs(frequencies))


# ---- Electrons -------------------------------------------------------------------------------------------------------


def test_hubbard_dimer_exchange() -> None:
    # two electrons on two dots, singlet states (1,1), (2,0), (0,2) with detuning epsilon: exchange 4 t^2 U / (U^2 - eps^2).
    # Without detuning the singlet energy is exactly (U - sqrt(U^2 + 16 t^2)) / 2
    U, epsilon = RDSymbol("U", order=0, positive=True), RDSymbol("epsilon", order=0, positive=True)
    V = sqrt(2) * g * sp.Matrix([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    low = Block(fin=np.array([[0, 1, 1], [0, 0, 0], [0, 0, 0]]))
    detuned = EffectiveFrame(sp.diag(0, U - epsilon, U + epsilon) + V, verbose=False)
    singlet = detuned.solve(max_order=2, method="ACE", mask=low).get_H("matrix")[0, 0]
    assert is_zero(singlet + 4 * g**2 * U / (U**2 - epsilon**2))
    symmetric = EffectiveFrame(sp.diag(0, U, U) + V, verbose=False).solve(max_order=6, method="ACE", mask=low)
    assert is_zero(symmetric.get_H("matrix")[0, 0] - series((U - sqrt(U**2 + 16 * g**2)) / 2, 6))


# ---- General formulas ------------------------------------------------------------------------------------------------


def bravyi_effective_hamiltonian(E: Sequence[sp.Expr], V: sp.Matrix, low: Sequence[int]) -> list[sp.Matrix]:
    """
    Bravyi, DiVincenzo, Loss, Ann. Phys. 326, 2793 (2011), arXiv:1105.0675: the terms of H_eff in the low-energy
    subspace to fourth order, for H0 = diag(E), from their formulas with S_1 only.
    """
    size = len(E)

    def inside(i: int, j: int) -> bool:
        return (i in low) == (j in low)

    def L(X: sp.Matrix) -> sp.Matrix:
        return sp.Matrix(size, size, lambda i, j: 0 if inside(i, j) else X[i, j] / (E[i] - E[j]))

    def ad_(X: sp.Matrix, Y: sp.Matrix) -> sp.Matrix:
        return X * Y - Y * X

    Vd = sp.Matrix(size, size, lambda i, j: V[i, j] if inside(i, j) else 0)
    Vod = V - Vd
    S1 = L(Vod)
    second = ad_(S1, Vod) / 2
    third = ad_(Vod, L(ad_(Vd, S1))) / 2
    twice, thrice = ad_(S1, ad_(S1, Vod)), ad_(S1, ad_(S1, ad_(S1, Vod)))
    fourth = -(ad_(Vod, L(ad_(Vd, L(ad_(Vd, S1))))) / 2 + ad_(Vod, L(twice)) / 6 + thrice / 24)
    return [term[: len(low), : len(low)] for term in (sp.diag(*E), Vd, second, third, fourth)]


@pytest.mark.parametrize("seed", range(3))
def test_general_formulas_for_two_blocks(seed: int) -> None:
    rng = np.random.default_rng(seed)
    E = [Rational(int(k), 7) for k in (1, 2, 30, 37, 41)]
    values = rng.integers(-9, 10, size=(5, 5))
    V = sp.Matrix(5, 5, lambda i, j: Rational(int(values[min(i, j), max(i, j)]), 10))
    low = (0, 1)
    mask = Block(fin=np.array([[int(i in low and j not in low) for j in range(5)] for i in range(5)]))
    frame = EffectiveFrame(sp.diag(*E) + g * V, verbose=False).solve(max_order=4, method="ACE", mask=mask)
    frame.get_H()
    for order, expected in enumerate(bravyi_effective_hamiltonian(E, V, low)):
        result = sp.Matrix(frame.H_corrections[order])[:2, :2]
        assert (result - g**order * expected).expand() == sp.zeros(2), order


def test_error_decreases_with_the_order_solved() -> None:
    # like the notebooks F1 and F2, a full matrix with ACE blocks: the eigenvalues of the truncated H_eff differ from the
    # exact ones by a power of the coupling above the order solved
    rng = np.random.default_rng(5)
    E = np.array([0.0, 1.3, 4.0, 5.1, 9.0, 9.7])
    noise = rng.uniform(-1, 1, size=(6, 6))
    V = noise + noise.T
    mask = Block(fin=np.array([[int(i // 2 < j // 2) for j in range(6)] for i in range(6)]))
    H = sp.diag(*[sp.nsimplify(e) for e in E]) + g * sp.Matrix(6, 6, lambda i, j: sp.Float(V[i, j]))
    for order in (2, 3, 4):
        H_eff = EffectiveFrame(H, verbose=False).solve(max_order=order, method="ACE", mask=mask).get_H("matrix")
        for i in range(6):
            for j in range(6):
                assert i // 2 == j // 2 or H_eff[i, j] == 0
        errors = []
        for value in (0.04, 0.02):
            approximate = np.linalg.eigvalsh(np.array(H_eff.subs(g, value).evalf(), dtype=float))
            errors.append(np.abs(approximate - np.linalg.eigvalsh(np.diag(E) + value * V)).max())
        assert errors[1] < errors[0] / 2 ** (order + 0.5)


# ---- Driven systems --------------------------------------------------------------------------------------------------


def test_circularly_driven_spin() -> None:
    # exactly solvable in the rotating frame: the drive g (sigma^+ exp(-i w t) + h.c.) shifts the splitting by
    # sqrt(D^2 + 4 g^2) - D with the detuning D (Rabi 1937), without any time dependence left
    V = hbar * g * (splus * exp(-I * omega_r * t) + sminus * exp(I * omega_r * t))
    frame = EffectiveFrame(hbar * omega_q / 2 * sz, V, subspaces=spin, verbose=False).solve(max_order=4)
    expected = hbar * sz / 2 * (omega_q + series(Delta * (sqrt(1 + 4 * g**2 / Delta**2) - 1), 4))
    assert is_zero(frame.get_H() - expected)


def test_driven_oscillator() -> None:
    # exactly solvable by a time-dependent displacement: omega_r a^dagger a + g sin(w t) (a + a^dagger) becomes
    # omega_r a^dagger a - g^2 omega_r sin(w t)^2 / (omega_r^2 - w^2)
    w = RDSymbol("w", order=1, positive=True)
    H0, V = hbar * omega_r * ad * a, hbar * g * sin(w * t) * (a + ad)
    frame = EffectiveFrame(H0, V, verbose=False).solve(max_order=6)
    shift = -(g**2) * sin(w * t) ** 2 / omega_r * (1 + w**2 / omega_r**2 + w**4 / omega_r**4)
    assert is_zero((frame.get_H() - H0 - hbar * shift).rewrite(exp))


def test_parametric_light_interaction() -> None:
    # notebook C4; "Perturbative diagonalization for time-dependent strong interactions", Phys. Rev. Applied 18, 024009
    # (2022), arXiv:2103.09260: the terms 1, sigma_z a^dagger a and sigma_z a^2 of the second order
    omega_a = RDSymbol("omega_a", order=0, positive=True)
    omega_p = RDSymbol("omega_p", order=0, positive=True)
    phi = RDSymbol("phi", order=0, real=True)
    gp = g * exp(-I * phi)
    gt = gp * exp(-I * omega_p * t) + sp.conjugate(gp) * exp(I * omega_p * t)
    H0 = hbar * (-omega_q * sz / 2 + omega_a * ad * a)
    frame = EffectiveFrame(H0, hbar * gt * (a + ad) * sx, subspaces=spin, verbose=False).solve(max_order=2)
    frame.get_H(return_form="dict_matrix")
    second = frame.H_corrections[2]

    def xi(sign: int) -> sp.Expr:
        return gp * exp(-I * omega_p * t) / (omega_q + sign * omega_a - sign * omega_p) + sp.conjugate(gp) * exp(
            I * omega_p * t
        ) / (omega_q + sign * omega_a + sign * omega_p)

    values = {omega_q: 5.1, omega_a: 1.7, omega_p: 0.6, g: 0.3, phi: 0.4, t: 0.83, hbar: 1}
    plus, minus, drive = (numeric(e, values)[0, 0] for e in (xi(1), xi(-1), gt))
    vacuum = numeric(frame.project_bosons(0, order=2, return_form="matrix"), values)
    one = numeric(frame.project_bosons(1, order=2, return_form="matrix"), values)
    pauli_z = np.diag([1, -1])
    identity_term = drive * (minus.real - plus.real) / 2
    number_term = -drive * (minus.real + plus.real)
    assert np.allclose(one - vacuum, number_term * pauli_z)
    assert np.allclose(vacuum, identity_term * np.eye(2) + number_term / 2 * pauli_z)
    assert np.allclose(numeric(second[a**2], values), -drive * (np.conj(minus) + np.conj(plus)) / 2 * pauli_z)


# the solved frame, and the symbols omega_0, omega, E_ac, B, alpha and theta
type Edsr = tuple[EffectiveFrame, tuple[RDSymbol, ...]]


@pytest.fixture(scope="module")
def edsr() -> Edsr:
    """Notebook C3: an electron spin with spin-orbit coupling in a driven oscillator, solved to fifth order."""
    omega_0 = RDSymbol("omega_0", order=0, positive=True)
    omega = RDSymbol("omega", order=1, positive=True)
    E_ac, B, alpha = (RDSymbol(name, order=1, real=True) for name in ("E_ac", "B", "alpha"))
    theta = RDSymbol("theta", order=0, real=True)
    H0 = hbar * omega_0 * (ad * a + Rational(1, 2)) - B / 2 * sz
    V = E_ac * sin(omega * t) * (ad + a) + I * alpha * (ad - a) * (cos(theta) * sy + sin(theta) * sz)
    frame = EffectiveFrame(H0, V, subspaces=spin, verbose=False).solve(max_order=5, method="SW")
    return frame, (omega_0, omega, E_ac, B, alpha, theta)


def test_electric_dipole_spin_resonance(edsr: Edsr) -> None:
    # Romhanyi, Burkard, Palyi, Phys. Rev. B 92, 054422 (2015), arXiv:1504.06081v2: the driven spin's effective
    # Hamiltonian in the orbital ground state to fifth order (Eqs. "qubitH" and "Heff5defs"). Two terms of the fifth order
    # have the opposite sign there, marked below; the exact quasi-energies in the next test confirm the signs used here
    frame, (omega_0, omega, E_ac, B, alpha, theta) = edsr
    h, w0, sine, cosine = hbar, omega_0, sin(omega * t), cos(omega * t)
    fifth = (
        -B * alpha * E_ac * cos(theta) / (h**4 * w0**4) * (2 * alpha**2 - B**2) * sine,  # paper: +
        E_ac * alpha * omega**3 * cos(theta) / (h * w0**4) * cosine
        + B * alpha**2 * sin(2 * theta) / (2 * h**4 * w0**4) * (B**2 - alpha**2 + E_ac**2 * sine**2),
        E_ac * alpha * omega**3 * sin(theta) / (h * w0**4) * cosine
        - B * alpha**2 * cos(theta) ** 2 / (h**4 * w0**4) * (B**2 - alpha**2 + E_ac**2 * sine**2),  # paper: +
    )
    expected = [
        (h * w0 / 2, 0, 0, 0),
        (0, 0, 0, -B / 2),
        (-(alpha**2 + E_ac**2 * sine**2) / (h * w0), 0, 0, 0),
        (
            0,
            -B * E_ac * alpha * cos(theta) / (h * w0) ** 2 * sine,
            -alpha * cos(theta) / (h * w0) ** 2 * (E_ac * h * omega * cosine + B * alpha * sin(theta)),
            alpha / (h * w0) ** 2 * (B * alpha * cos(theta) ** 2 - E_ac * h * omega * sin(theta) * cosine),
        ),
        # the paper's fourth order, which it disregards as it doesn't act on the spin, lacks the shift of a driven
        # oscillator without a spin (see test_driven_oscillator)
        (-((B * alpha * cos(theta)) ** 2) / (h * w0) ** 3 - (E_ac * omega * sine) ** 2 / (h * w0**3), 0, 0, 0),
        (0, *(-component for component in fifth)),
    ]
    values = {omega_0: 3.1, omega: 0.7, E_ac: 0.9, B: 0.8, alpha: 0.6, theta: 0.5, hbar: 1.0, t: 1.3}
    paulis = [np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]
    for order, components in enumerate(expected):
        result = numeric(frame.project_bosons(0, order=order, return_form="matrix"), values)
        numbers = numeric(sp.Matrix(components), values).flatten()
        found = [np.trace(result @ np.array(p)) / 2 for p in paulis]
        assert np.allclose(found, numbers, atol=1e-12), (order, found, numbers)


def one_period(H: Callable[[float], np.ndarray], period: float, steps: int) -> np.ndarray:
    """The time evolution over one period (fourth-order Magnus integration)."""
    dt = period / steps
    U = np.eye(H(0.0).shape[0], dtype=complex)
    for k in range(steps):
        early, late = (H((k + 0.5 + sign * np.sqrt(3) / 6) * dt) for sign in (-1, 1))
        average = (early + late) / 2 - 1j * np.sqrt(3) / 12 * dt * (late @ early - early @ late)
        energies, states = np.linalg.eigh(average)
        U = (states * np.exp(-1j * energies * dt)) @ states.conj().T @ U
    return U


def test_electric_dipole_spin_resonance_exact_quasi_energies(edsr: Edsr) -> None:
    # the full driven oscillator with its spin, integrated numerically: the splitting of the two quasi-energies of the
    # orbital ground state must agree with the effective Hamiltonian's up to terms above the fifth order
    frame, (omega_0, omega, E_ac, B, alpha, theta) = edsr
    size = 10
    lower = np.diag(np.sqrt(np.arange(1, size)), 1)
    pauli_y, pauli_z = np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
    projected = frame.project_bosons(0, return_form="matrix")
    errors = []
    for scale in (0.12, 0.06):
        w, e, field, soc, angle = 0.9 * scale, 1.1 * scale, 0.55 * scale, 0.8 * scale, 0.6
        values = {omega_0: 1, omega: w, E_ac: e, B: field, alpha: soc, theta: angle, hbar: 1}
        elements = [[sp.lambdify(t, projected[i, j].subs(values), "numpy") for j in range(2)] for i in range(2)]
        direction = np.cos(angle) * pauli_y + np.sin(angle) * pauli_z
        static = np.kron(np.diag(np.arange(size)), np.eye(2)) - field / 2 * np.kron(np.eye(size), pauli_z)
        static = static + 1j * soc * np.kron(lower.T - lower, direction)
        drive = e * np.kron(lower + lower.T, np.eye(2))
        period = 2 * np.pi / w
        full = one_period(lambda time: static + np.sin(w * time) * drive, period, 1500)
        effective = one_period(lambda time: np.array([[f(time) for f in row] for row in elements]), period, 400)
        phases, states = np.linalg.eig(full)
        ground = np.argsort(-(np.abs(states[:2]) ** 2).sum(axis=0))[:2]
        exact = abs(np.angle(phases[ground[0]] / phases[ground[1]])) / period
        phases = np.linalg.eigvals(effective)
        errors.append(abs(abs(np.angle(phases[0] / phases[1])) / period - exact) / scale**5)
    assert errors[1] < errors[0] / 3 and errors[1] < 0.003  # with the paper's signs it stays at 0.25
