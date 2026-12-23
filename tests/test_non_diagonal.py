"""Unperturbed Hamiltonians that aren't diagonal: the results are compared with numerics in the original states."""

from typing import Any

import numpy as np
import pytest
import sympy as sp

from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDSymbol, group_by_operators, hbar, t
from sympt.eigenbasis import Eigenbasis

eps, tc, Bz, wc, J, D = (RDSymbol(n, order=0, positive=True) for n in ("epsilon", "t_c", "B_z", "omega_c", "J", "D"))
phi = RDSymbol("phi", order=0, real=True)
bx, gc = RDSymbol("b_x", order=1, positive=True), RDSymbol("g_c", order=1, positive=True)
tau, sigma, three = RDBasis("tau", 2), RDBasis("sigma", 2), RDBasis("lambda", 3)
(_, tx, ty, tz), (_, sx, sy, sz) = tau.basis, sigma.basis
a = BosonOp("a")
X, Z, one = sp.Matrix([[0, 1], [1, 0]]), sp.diag(1, -1), sp.eye(2)
VALUES: dict[Any, Any] = {eps: 1.3, tc: 1.0, Bz: 1.55, wc: 3.7, J: 0.6, D: 0.45, phi: 0.7, bx: 0.02, gc: 0.015}
dot = eps / 2 * tz + tc * tx
levels = sp.Matrix([[1.0, 0.3, 0], [0.3, 0, 0.2], [0, 0.2, -1.5]])

SYSTEMS: dict[str, Any] = {
    "double dot": (dot, bx * tz, tau),
    "spin": (dot + Bz / 2 * sz, bx / 2 * sx * tz, [tau, sigma]),
    "cavity": (dot + Bz / 2 * sz + wc * Dagger(a) * a, bx / 2 * sx * tz + gc * (a + Dagger(a)) * tz, [tau, sigma]),
    "sweet spot": (tc * tx + wc * Dagger(a) * a, gc * (a + Dagger(a)) * tz, tau),
    "two dots": (dot + D * sz + J * sx, bx * tz * sz + gc * tx, [tau, sigma]),
    "complex": (eps * tz + tc * (sp.cos(phi) * tx + sp.sin(phi) * ty), bx * tz, tau),
    # singlet and triplet, which aren't products of states of the two spins
    "exchange": (J * (tx * sx + ty * sy + tz * sz) + Bz * (tz + sz) + D * (tz - sz), bx * tx, [tau, sigma]),
    "matrix": (sp.Matrix([[eps, tc], [tc, -eps]]), bx * Z, None),
    "three states": (levels, gc * sp.Matrix(3, 3, lambda i, j: sp.Rational(i + j, 3)), None),
    "anharmonic": (dot + wc * (Dagger(a) * a + Dagger(a) ** 2 * a**2 / 5), gc * (a + Dagger(a)) * tz, tau),
}


def numbers(operator: Any, subspaces: list[RDBasis], bosons: int) -> Any:
    """The matrix of an operator in the original states, with numpy only."""
    if isinstance(operator, sp.MatrixBase):
        if operator.has(BosonOp):  # each element with its bosons
            return np.block([[numbers(element, [], bosons) for element in row] for row in operator.tolist()])
        return np.kron(np.array(operator.subs(VALUES).evalf(), dtype=complex), np.eye(bosons))
    dims = [subspace.dim for subspace in subspaces]
    matrices: dict[Any, Any] = {}
    for k, subspace in enumerate(subspaces):
        for op in subspace.basis[1:]:
            parts = [
                np.array(op.matrix.evalf(), dtype=complex) if i == k else np.eye(dim) for i, dim in enumerate(dims)
            ]
            matrices[op] = np.eye(1)
            for part in [*parts, np.eye(bosons)]:
                matrices[op] = np.kron(matrices[op], part)
    lower = np.kron(np.eye(int(np.prod(dims))), np.diag(np.sqrt(np.arange(1.0, bosons)), 1))
    matrices |= {a: lower, Dagger(a): lower.T}
    total = 0
    for term in sp.Add.make_args(sp.expand(operator)):
        product, factor = np.eye(len(lower), dtype=complex), 1.0 + 0j
        for part in sp.Mul.make_args(term):
            base, power = part.as_base_exp()
            if base in matrices:
                product = product @ np.linalg.matrix_power(matrices[base], int(power))
            else:
                factor *= complex(part.subs(VALUES))
        total = total + factor * product
    return total


@pytest.mark.parametrize("method", ["SW", "FD"])
@pytest.mark.parametrize("name", SYSTEMS)
def test_against_numerics(name: str, method: Any) -> None:
    H, V, subspaces = SYSTEMS[name]
    frame = EffectiveFrame(H, V, subspaces, verbose=False).solve(2, method)
    bosons = 8 if H.has(a) else 1
    subspaces = frame.subspaces or []
    full, start = numbers(H + V, subspaces, bosons), numbers(H, subspaces, bosons)
    args = sorted(frame._symbols, key=str)
    effective = frame.lambdify(args, bosons)(*[VALUES[symbol] for symbol in args])
    # the lowest energies, far from where the bosons are cut off
    low = len(full) // bosons
    energies = [np.linalg.eigvalsh(matrix)[:low] for matrix in (full, effective, start)]
    # the third order is missing: 2 % cubed; and the second one is needed
    assert abs(energies[0] - energies[1]).max() < 1e-5 < 5e-5 < abs(energies[0] - energies[2]).max()
    if name != "anharmonic":  # its coefficients have numbers of bosons in their denominators
        form = "operator" if subspaces else "matrix"
        assert np.allclose(numbers(frame.get_H(form), subspaces, bosons), effective, atol=1e-12)
        if subspaces:
            parts = [numbers(part * ladder, subspaces, bosons) for ladder, part in frame.get_H("dict_operator").items()]
            assert np.allclose(sum(parts), effective, atol=1e-12)
        parts = [numbers(part * ladder, subspaces, bosons) for ladder, part in frame.get_H("dict_matrix").items()]
        assert np.allclose(sum(parts), effective, atol=1e-12)
        # the transformation in the original states, too: U H U^dagger = H_eff, up to the third order
        U = numbers(frame.get_U(form), subspaces, bosons)
        assert abs((U @ full @ U.conj().T - effective)[:low, :low]).max() < 1e-4


@pytest.fixture(scope="module")
def cavity() -> EffectiveFrame:
    H, V, subspaces = SYSTEMS["cavity"]
    return EffectiveFrame(H, V, subspaces, verbose=False).solve(2, "FD")


def test_functions_with_eigenstates(cavity: EffectiveFrame) -> None:
    Omega = sp.sqrt(eps**2 + 4 * tc**2)
    assert sp.simplify(cavity.energy({tau: 1, sigma: 0, a: 2}, order=0) - (-Omega + Bz) / 2 - 2 * wc) == 0
    explained = cavity.explain({tau: 1, sigma: 1}, values=VALUES).total
    assert float(explained) == pytest.approx(float(cavity.energy({tau: 1, sigma: 1}).subs(VALUES)))
    errors = cavity.check({k: v for k, v in VALUES.items() if k in cavity._symbols}, bosons=6)
    assert errors[2] < 1e-6 < 1e-4 < errors[0]
    html = cavity._repr_html_()
    assert "Unperturbed states" in html and "isn't diagonal" in html and "_Omega" not in html
    assert not any(isinstance(x, sp.Dummy) for x in cavity.get_H().free_symbols)


def test_spin_photon_coupling() -> None:
    # a flopping-mode spin qubit without detuning, https://arxiv.org/abs/1902.07649: g_c sin(phi), which is
    # 2 t_c b_x g_c / (4 t_c**2 - B_z**2) for a small gradient b_x, if the resonator has the frequency of the spin
    H = tc * tx + Bz / 2 * sz + wc * Dagger(a) * a
    V = bx / 2 * sx * tz + gc * (a + Dagger(a)) * tz
    H_eff = EffectiveFrame(H, V, [tau, sigma], verbose=False).solve(2).get_H("dict")
    coupling = group_by_operators(H_eff[a])[tx * sx]
    assert sp.simplify(coupling.subs(wc, Bz) - 2 * tc * bx * gc / (4 * tc**2 - Bz**2)) == 0


def test_rotate_and_observables() -> None:
    # the position of the electron, in the original states
    H, V, subspaces = SYSTEMS["cavity"]
    frame = EffectiveFrame(H, V, subspaces, verbose=False).solve(1, "FD")
    args = sorted(frame._symbols, key=str)
    position = frame.lambdify(args, 8, operator=tz)(*[VALUES[symbol] for symbol in args])
    rotated = numbers(frame.rotate(tz, max_order=1, return_form="operator"), subspaces, 8)
    assert np.allclose(position, rotated, atol=1e-12)
    U, plain = numbers(frame.get_U("operator"), subspaces, 8), numbers(tz, subspaces, 8)
    few = np.arange(32) % 8 < 4  # bosons
    errors = [abs(matrix - position)[np.ix_(few, few)].max() for matrix in (U @ plain @ U.conj().T, plain)]
    assert errors[0] < 2e-3 < 1e-2 < errors[1]


def test_a_mask_counts_eigenstates() -> None:
    # tunneling mixes the first two states, and the coupling to the third one is eliminated
    H, V = sp.Matrix([[eps, tc, 0], [tc, -eps, 0], [0, 0, 9 * D]]), bx * (sp.ones(3) - sp.eye(3))
    frame = EffectiveFrame(H, V, verbose=False).solve(2, "ACE", Block(np.array([[0, 0, 1], [0, 0, 1], [0, 0, 0]])))
    H_eff = frame.get_H().subs(VALUES).evalf()
    assert abs(H_eff[0, 2]) + abs(H_eff[1, 2]) < 1e-12
    full = np.array((H + V).subs(VALUES).evalf(), dtype=float)
    assert np.linalg.eigvalsh(np.array(H_eff, dtype=float)) == pytest.approx(np.linalg.eigvalsh(full), abs=1e-5)


def test_driven() -> None:
    # U H U^dagger + i hbar dU/dt U^dagger, at one time
    H, V = hbar * (eps * tz + tc * tx), hbar * bx * sp.cos(wc * t) * tz
    frame = EffectiveFrame(H, V, tau, verbose=False).solve(2, "FD")
    values = {hbar: 1, t: 0.4}
    U, H_eff = frame.get_U("matrix"), frame.get_H("matrix")
    matrices = [sp.Matrix(M).subs(values) for M in (U, U.diff(t), H_eff)]
    U_t, dU, effective = (numbers(M, [tau], 1) for M in matrices)
    full = numbers((H + V).subs(values), [tau], 1)
    assert abs(U_t @ full @ U_t.conj().T + 1j * dU @ U_t.conj().T - effective).max() < 1e-4


def test_values_of_symbols() -> None:
    H, V, subspaces = SYSTEMS["spin"]
    values = {eps: 1.3, tc: 1.0, Bz: 1.55, bx: 0.02}
    plain = EffectiveFrame(H, V, subspaces, verbose=False).solve(2, "FD").get_H("matrix")
    given = EffectiveFrame(H, V, subspaces, symbol_values=values, verbose=False).solve(2, "FD").get_H("matrix")
    assert np.allclose(numbers(sp.Matrix(plain), [], 1), numbers(sp.Matrix(given), [], 1))


def test_without_a_formula() -> None:
    general = sp.Matrix([[eps, tc, 0], [tc, 0, J], [0, J, D]])
    assert Eigenbasis.of(general, [3]) is None
    with pytest.raises(ValueError, match="no short formula for its eigenstates. Give numbers with symbol_values"):
        EffectiveFrame(general, bx * sp.ones(3), verbose=False).solve(2, "FD")
    values = {eps: 1.3, tc: 0.3, J: 0.2, D: -0.7}
    frame = EffectiveFrame(general, bx * sp.ones(3), symbol_values=values, verbose=False).solve(2, "FD")
    full = np.array((general + bx * sp.ones(3)).subs(values).subs(VALUES), dtype=float)
    energies = [float(frame.energy(row).subs(VALUES)) for row in range(3)]
    assert sorted(energies) == pytest.approx(np.linalg.eigvalsh(full), abs=1e-4)
    # eigenstates that depend on the number of bosons
    with pytest.raises(ValueError, match="no short formula"):
        EffectiveFrame(dot + wc * Dagger(a) * a * tz, gc * tx, tau, verbose=False).solve(2, "FD")
