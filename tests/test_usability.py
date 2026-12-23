"""Conveniences of the interface: projecting onto boson numbers, chaining, readable objects, and helpful errors."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pytest
import sympy as sp

import sympt
from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDCompositeBasis, RDSymbol
from sympt.solver import Method, at_occupation

omega = RDSymbol("omega", order=0, positive=True)
Omega = RDSymbol("Omega", order=0, positive=True)
nu = RDSymbol("nu", order=0, positive=True)
g = RDSymbol("g", order=1, positive=True)
spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
a, b = BosonOp("a"), BosonOp("b")
ad, bd = Dagger(a), Dagger(b)
H_rabi, V_rabi = omega * ad * a + Omega / 2 * sz, g * (ad + a) * sx


def rabi(**kwargs: Any) -> EffectiveFrame:
    return EffectiveFrame(H_rabi, V_rabi, subspaces=[spin], verbose=False, **kwargs)


def as_numbers(
    H: sp.MatrixBase, modes: Sequence[BosonOp], values: Mapping[Any, float], size: int = 12
) -> list[list[np.ndarray]]:
    """H (matrix form) as a numerical array: finite part x one truncated space for each mode."""
    lower = np.diag(np.sqrt(np.arange(1, size)), 1)
    ops = {}
    for i, mode in enumerate(modes):
        factors = [lower if j == i else np.eye(size) for j in range(len(modes))]
        full = factors[0]
        for factor in factors[1:]:
            full = np.kron(full, factor)
        ops[mode], ops[Dagger(mode)] = full, full.T
    dim = size ** len(modes)

    def evaluate(e: Any) -> np.ndarray:
        if e.is_Add:
            return sum((evaluate(x) for x in e.args), np.zeros((dim, dim)))
        if e.is_Mul:
            result = np.eye(dim)
            for x in e.args:
                result = result @ evaluate(x)
            return result
        if e in ops:
            return ops[e]
        if e.is_Pow and e.atoms(BosonOp):
            return np.linalg.matrix_power(evaluate(e.base), int(e.exp))
        return float(e.subs(values)) * np.eye(dim)

    return [[evaluate(H[i, j]) for j in range(H.cols)] for i in range(H.rows)]


@pytest.mark.parametrize("method", ["SW", "FD"])
def test_project_bosons_matches_explicit_matrices(method: Method) -> None:
    frame = rabi().solve(max_order=4, method=method)
    values = {omega: 1.0, Omega: 1.7, g: 0.05}
    full = as_numbers(frame.get_H("matrix"), [a], values)
    for n in (0, 1, 3):
        projected = frame.project_bosons(n, return_form="matrix")
        for i in range(2):
            for j in range(2):
                assert abs(float(projected[i, j].subs(values)) - full[i][j][n, n]) < 1e-12


def test_project_bosons_two_modes() -> None:
    H = omega * ad * a + nu * bd * b + Omega / 2 * sz
    frame = EffectiveFrame(H, g * (ad + a + bd + b) * sx, subspaces=[spin], verbose=False).solve(max_order=2)
    values = {omega: 1.0, nu: 2.3, Omega: 1.7, g: 0.05}
    size = 6
    full = as_numbers(frame.get_H("matrix"), [a, b], values, size=size)
    projected = frame.project_bosons({b: 0, a: 2}, return_form="matrix")
    for i in range(2):
        assert abs(float(projected[i, i].subs(values)) - full[i][i][2 * size, 2 * size]) < 1e-12


def test_project_bosons_symbolic_number_and_orders() -> None:
    frame = rabi().solve(max_order=2)
    n = sp.Symbol("n", integer=True, nonnegative=True)
    # the dispersive Hamiltonian with a^dagger a -> n
    chi = g**2 / (Omega**2 - omega**2)
    expected = omega * n + Omega / 2 * sz + chi * Omega * sz * (2 * n + 1) + chi * omega
    assert sp.simplify(sp.expand(frame.project_bosons(n) - expected)) == 0
    assert frame.project_bosons(0, order=1) == 0
    assert sp.expand(frame.project_bosons(1) - sum(frame.project_bosons(1, order=k) for k in range(3))) == 0


def test_project_bosons_without_finite_subspace() -> None:
    alpha = RDSymbol("alpha", order=1, positive=True)
    frame = EffectiveFrame(omega * ad * a + alpha * (ad + a) ** 4, verbose=False).solve(max_order=1, method="FD")
    # first order: <n|(a + a^dagger)^4|n> = 6 n^2 + 6 n + 3
    for n in (0, 1, 2):
        assert sp.expand(frame.project_bosons(n) - (omega * n + alpha * (6 * n**2 + 6 * n + 3))) == 0


def test_project_bosons_without_bosons() -> None:
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[spin], verbose=False).solve(max_order=2)
    assert sp.expand(frame.project_bosons() - frame.get_H()) == 0


def test_project_bosons_errors() -> None:
    frame = rabi()
    with pytest.raises(AttributeError, match="run the `solve` method first"):
        frame.project_bosons()
    frame.solve(max_order=2)
    wrong: list[tuple[dict[str, Any], str]] = [
        ({"n": -1}, "non-negative integer"),
        ({"n": 0.5}, "non-negative integer"),
        ({"n": {b: 1}}, "for each mode"),
        ({"order": 3}, "up to order 2"),
        ({"return_form": "dict"}, "operator or matrix"),
    ]
    for arguments, message in wrong:
        with pytest.raises(ValueError, match=message):
            frame.project_bosons(**arguments)


def test_solve_returns_the_frame() -> None:
    frame = rabi()
    assert frame.solve(max_order=2) is frame


def test_readable_objects() -> None:
    assert repr(spin) == "RDBasis('sigma', dim=2)"
    assert repr(RDCompositeBasis([spin])) == "RDCompositeBasis([RDBasis('sigma', dim=2)])"
    frame = rabi()
    assert repr(frame) == "<EffectiveFrame: subspaces sigma (dim 2); bosons a; not solved yet>"
    frame.solve(max_order=2, method="fd")
    assert repr(frame) == "<EffectiveFrame: subspaces sigma (dim 2); bosons a; solved with FD to order 2>"


def test_a_single_subspace_needs_no_list() -> None:
    H = rabi().solve().get_H()
    for subspaces in (spin, (spin,)):
        assert EffectiveFrame(H_rabi, V_rabi, subspaces=subspaces, verbose=False).solve().get_H() == H
    with pytest.raises(ValueError, match="must be an RDBasis"):
        EffectiveFrame(H_rabi, V_rabi, subspaces=[2], verbose=False)  # ty: ignore[invalid-argument-type]


def test_mask_finds_its_subspace() -> None:
    masks = [Block(fin=sx, inf=a), Block(fin=sx, inf=a, subspaces=spin), Block(fin=sx, inf=a, subspaces=[spin])]
    results = [rabi().solve(max_order=2, method="ACE", mask=mask).get_H() for mask in masks]
    assert results[0] == results[1] == results[2]
    # with several subspaces their order matters: it can't be guessed
    tau = RDBasis("tau", dim=2)
    with pytest.raises(ValueError, match="fin acts on: sigma, tau"):
        Block(fin=sx * tau.basis[1], inf=a)
    frame = EffectiveFrame(H_rabi + nu * tau.basis[3], V_rabi, subspaces=[spin, tau], verbose=False)
    with pytest.raises(ValueError, match="same order: pass subspaces="):
        frame.solve(max_order=2, method="ACE", mask=Block(fin=sx, inf=a))


def test_coupling_without_order_is_explained() -> None:
    k = sp.Symbol("k", positive=True)
    V = k * (ad + a) * sx
    with pytest.raises(ValueError, match=r"RDSymbol\('k', order=1\).*order 0 in these terms: k\."):
        EffectiveFrame(H_rabi, V, subspaces=[spin], verbose=False).solve()
    with pytest.raises(ValueError, match=r"should be diagonal.*RDSymbol\('k', order=1\)"):
        EffectiveFrame(H_rabi, V, subspaces=[spin], verbose=False).solve(method="FD")
    with pytest.raises(ValueError, match="Multiply couplings by a symbol"):
        EffectiveFrame(H_rabi, (ad + a) * sx, subspaces=[spin], verbose=False).solve()


def test_star_import_leaves_out_T_and_P() -> None:
    names = {}
    exec("from sympt import *", names)
    assert "T" not in names and "P" not in names and "EffectiveFrame" in names
    assert sympt.T(3, 2) == [(1, 2), (2, 1)] and sympt.P(1) == [(1,)]


def test_at_occupation_is_subs() -> None:
    n = sp.Symbol("n", integer=True, nonnegative=True)
    Na, Nb = ad * a, bd * b
    fn = sp.Matrix([[1 / (omega + nu * (Na - 1)) + 3 * Na**2 * Nb, (Na * Na * Nb + g).expand()]])
    assert at_occupation(fn, {Na: n, Nb: 2}).expand() == fn.subs({Na: n, Nb: 2}).expand()
    # not only pairs a^dagger a: left to subs
    assert at_occupation(sp.Matrix([[ad**2 * a**2]]), {Na: n}) == sp.Matrix([[ad**2 * a**2]]).subs({Na: n})


def test_results_as_attributes() -> None:
    frame = rabi()
    with pytest.raises(AttributeError, match="run the `solve` method first"):
        frame.H_corrections  # noqa: B018
    frame.solve(2)
    assert set(frame.H_corrections) == {0, 2} and set(frame.U_corrections) >= {0, 1} and set(frame.S_corrections) >= {1}
    assert frame.solve(4).H_corrections.keys() == {0, 2, 4}  # not those of the earlier solve
    assert frame.H == frame.get_H() and frame.U == frame.get_U() and frame.S == frame.get_S()
    # in the form requested last, also if it isn't worked out again
    matrix, operator = frame.get_H("matrix"), frame.get_H("operator")
    assert frame.H == operator and frame.get_H("matrix") == matrix == frame.H
    assert isinstance(frame.H_corrections[2], sp.MatrixBase)
    frame.get_H("operator")
    assert isinstance(frame.H_corrections[2], sp.Expr)


def test_values_by_name() -> None:
    frame = rabi().solve(2, "FD")
    values, names = {omega: 1, Omega: 1.6, g: 0.05}, {"omega": 1, "Omega": 1.6, sp.Symbol("g"): 0.05}
    assert frame.check(names) == frame.check(values)
    assert frame.explain(a, spin, names).total == frame.explain(a, spin, values).total
    assert np.allclose(
        frame.lambdify(["omega", "Omega", "g"], 3)(1, 1.6, 0.05), frame.lambdify([*values], 3)(1, 1.6, 0.05)
    )
    number = frame.lambdify(["omega", "Omega", "g", "nu"], 3, operator=nu * ad * a)
    assert number(1, 1.6, 0.05, 2).shape == (6, 6)
    with pytest.raises(ValueError, match="No symbol is named 'w', only: Omega, g, omega"):
        frame.check({"w": 1})


def test_names_of_two_symbols() -> None:
    other = RDSymbol("omega", order=1, positive=True)
    frame = EffectiveFrame(H_rabi, V_rabi + other * (ad + a) * sx, subspaces=[spin], verbose=False).solve(2)
    with pytest.raises(ValueError, match="More than one symbol is named 'omega'"):
        frame.check({"omega": 1})
    with pytest.raises(ValueError, match="need a value"):
        frame.check({sp.Symbol("omega"): 1})


def test_state_that_is_a_mode() -> None:
    with pytest.raises(ValueError, match="such as {a: 1}"):
        rabi().solve(2, "FD").energy(a)  # ty: ignore[invalid-argument-type]
