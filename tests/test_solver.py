"""The solver against results known in closed form: a two-level system (exact
eigenvalues and rotation) and the quantum Rabi model in the dispersive regime."""

import numpy as np
import pytest
import sympy as sp

from sympt import Block, BosonOp, Dagger, EffectiveFrame, RDBasis, RDOperator, RDSymbol, hbar, t
from sympt.solver import Method, exact, is_hidden_zero

# what the fixtures of the same names return
type TwoLevel = tuple[RDSymbol, RDSymbol, RDBasis, RDOperator, RDOperator]
type Rabi = tuple[EffectiveFrame, RDSymbol, RDSymbol, RDSymbol, BosonOp, sp.Expr, RDOperator, RDOperator]


def truncate(M: sp.MatrixBase, g: RDSymbol, order: int) -> sp.MatrixBase:
    """Drops every power of g above `order` from each matrix element."""
    return M.applyfunc(lambda e: sp.series(sp.expand(e), g, 0, order + 1).removeO())


@pytest.fixture
def two_level() -> TwoLevel:
    """H = Omega/2 sigma_z + g sigma_x, with g the perturbation."""
    Omega = RDSymbol("Omega", order=0, positive=True, real=True)
    g = RDSymbol("g", order=1, positive=True, real=True)
    Spin = RDBasis("sigma", dim=2)
    s0, sx, sy, sz = Spin.basis
    return Omega, g, Spin, sx, sz


@pytest.fixture
def rabi() -> Rabi:
    """The quantum Rabi model, H = omega a^dagger a + Omega/2 sigma_z + g (a^dagger + a) sigma_x."""
    omega = RDSymbol("omega", order=0, positive=True, real=True)
    Omega = RDSymbol("Omega", order=0, positive=True, real=True)
    g = RDSymbol("g", order=1, positive=True, real=True)
    Spin = RDBasis("sigma", dim=2)
    s0, sx, sy, sz = Spin.basis
    a = BosonOp("a")
    ad = Dagger(a)
    frame = EffectiveFrame(omega * ad * a + Omega / 2 * sz, g * (ad + a) * sx, subspaces=[Spin], verbose=False)
    return frame, omega, Omega, g, a, ad, sx, sz


@pytest.mark.parametrize("method", ["SW", "FD"])
def test_two_level_energies_are_the_exact_series(two_level: TwoLevel, method: Method) -> None:
    # the eigenvalues are +-sqrt(Omega^2/4 + g^2): its series in g, to fourth order
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    frame.solve(max_order=4, method=method)

    exact = sp.sqrt(Omega**2 / 4 + g**2).series(g, 0, 5).removeO()
    assert sp.simplify(frame.get_H(return_form="matrix") - sp.diag(exact, -exact)) == sp.zeros(2)
    assert sp.simplify(frame.get_H(return_form="operator") - exact * sz) == 0
    assert set(frame.H_corrections) == {0, 2, 4}  # odd orders vanish


def test_operators_with_coefficient_one(two_level: TwoLevel) -> None:
    # H = sz: the coefficient was Python's 1, not sympy's, and converting the result failed ('int' has no 'cancel')
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(sz, g * sx, subspaces=[Spin], verbose=False).solve(max_order=2)
    assert sp.expand(frame.get_H() - (1 + g**2 / 2) * sz) == 0
    assert frame.get_H(return_form="dict_operator").keys() == {1}


def test_two_level_rotation(two_level: TwoLevel) -> None:
    # U is unitary and takes H to H_eff = U H U^dagger, to the order solved
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    frame.solve(max_order=4, method="SW")
    U = frame.get_U(return_form="matrix")
    H = Omega / 2 * sz.matrix + g * sx.matrix

    assert truncate(U.H * U, g, 4) == sp.eye(2)
    assert sp.simplify(truncate(U * H * U.H, g, 4) - frame.get_H(return_form="matrix")) == sp.zeros(2)
    # the exact rotation has angle theta / 2, tan(theta) = 2 g / Omega
    half = sp.atan(2 * g / Omega) / 2
    assert sp.simplify(U[0, 1] - sp.sin(half).series(g, 0, 5).removeO()) == 0
    assert sp.simplify(U[0, 0] - sp.cos(half).series(g, 0, 5).removeO()) == 0
    # rotating H with the frame gives H_eff again
    rotated = frame.rotate(H, max_order=4, return_form="matrix")
    assert sp.simplify(rotated - frame.get_H(return_form="matrix")) == sp.zeros(2)


def dispersive(
    omega: RDSymbol, Omega: RDSymbol, g: RDSymbol, ad: sp.Expr, a: BosonOp, sz: RDOperator, squeezing: bool
) -> sp.Expr:
    """The Rabi model to second order (Zueco et al., 10.1103/PhysRevA.80.033846;
    10.1038/srep45587): Bloch-Siegert shifts, and with SW the two-photon terms."""
    chi = g**2 / (Omega**2 - omega**2)
    H = omega * ad * a + Omega / 2 * sz + chi * Omega * sz * (2 * ad * a + 1) + chi * omega
    if squeezing:
        H += chi * Omega * sz * (ad**2 + a**2)
    return H


def test_rabi_schrieffer_wolff(rabi: Rabi) -> None:
    frame, omega, Omega, g, a, ad, sx, sz = rabi
    frame.solve(max_order=2, method="SW")
    expected = dispersive(omega, Omega, g, ad, a, sz, squeezing=True)
    assert sp.simplify(sp.expand(frame.get_H(return_form="operator") - expected)) == 0


def test_rabi_full_diagonalization(rabi: Rabi) -> None:
    # FD also removes the two-photon terms: only a^dagger a and sigma_z remain
    frame, omega, Omega, g, a, ad, sx, sz = rabi
    frame.solve(max_order=2, method="FD")
    expected = dispersive(omega, Omega, g, ad, a, sz, squeezing=False)
    assert sp.simplify(sp.expand(frame.get_H(return_form="operator") - expected)) == 0


def test_rabi_ace_mask_matches_schrieffer_wolff(rabi: Rabi) -> None:
    # a mask removing exactly the sigma_x a coupling gives the SW result
    frame, omega, Omega, g, a, ad, sx, sz = rabi
    frame.solve(max_order=2, method="ACE", mask=Block(fin=sx.matrix, inf=a))
    expected = dispersive(omega, Omega, g, ad, a, sz, squeezing=True)
    assert sp.simplify(sp.expand(frame.get_H(return_form="operator") - expected)) == 0


def test_solving_again_replaces_every_result(two_level: TwoLevel) -> None:
    # get_U and get_S used to return the results of the previous solve (only H's were cleared)
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    frame.solve(max_order=4, method="SW")
    for get in (frame.get_H, frame.get_U, frame.get_S):
        get(return_form="matrix")
    frame.get_H(return_form="dict")
    frame.solve(max_order=2, method="SW")

    fresh = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    fresh.solve(max_order=2, method="SW")
    for name in ("get_H", "get_U", "get_S"):
        again, expected = getattr(frame, name)(return_form="matrix"), getattr(fresh, name)(return_form="matrix")
        assert sp.simplify(again - expected) == sp.zeros(2), name
    assert set(frame.H_corrections) == {0, 2}
    assert frame.get_H(return_form="dict") == fresh.get_H(return_form="dict")


def test_get_S_with_and_without_extract_ns(rabi: Rabi) -> None:
    # at third order extract_ns rewrites S; each variant must give its own result, not the other's cached one
    frame, omega, Omega, g, a, ad, sx, sz = rabi
    frame.solve(max_order=3, method="SW")
    plain = frame.get_S(return_form="operator")
    with_ns = frame.get_S(return_form="operator", extract_ns=True)
    assert sp.expand(plain - with_ns) != 0
    assert sp.expand(frame.get_S(return_form="operator") - plain) == 0


def test_degenerate_coupling_raises() -> None:
    # levels 0 and 1 have the same energy: their coupling has a zero energy denominator and cannot be eliminated.
    # It used to be divided by 1 instead (a wrong result without any warning) when other couplings could be.
    E = RDSymbol("E", order=0, positive=True, real=True)
    g = RDSymbol("g", order=1, positive=True, real=True)
    V = g * sp.Matrix([[0, 1, 1], [1, 0, 0], [1, 0, 0]])
    frame = EffectiveFrame(sp.diag(0, 0, E), V, verbose=False)
    with pytest.raises(ValueError, match="index 0 from the state with index 1.*degenerate"):
        frame.solve(max_order=2, method="SW")
    # the same couplings without the degeneracy are fine
    Omega = RDSymbol("Omega", order=0, positive=True, real=True)
    frame = EffectiveFrame(sp.diag(0, Omega, E), V, verbose=False)
    frame.solve(max_order=2, method="SW")
    assert sp.simplify(frame.get_H(return_form="matrix")[0, 0] - (-(g**2) / Omega - g**2 / E)) == 0


def test_couplings_that_cancel_are_no_couplings() -> None:
    # states 0 and 1 are degenerate, but their second-order coupling through the other states is 0. The solver didn't see
    # that and refused to solve: "degenerate"
    x, y, z = (RDSymbol(name, order=1, real=True) for name in "xyz")
    w, u, v = (RDSymbol(name, order=0, positive=True) for name in "wuv")
    for couplings, energies in (
        ([[x, x, -x], [y, z, y + z]], [w, w, w]),  # x y + x z - x (y + z), over w
        ([[x * (w + u), -x * (w + v)], [y, y]], [w + u, w + v]),  # 0 once the fractions are combined
    ):
        size = 2 + len(energies)
        H = sp.zeros(size)
        H[:2, 2:] = sp.Matrix(couplings)
        H = H + H.T + sp.diag(0, 0, *energies)
        mask = Block(fin=np.array([[int(i < 2 and j > i) for j in range(size)] for i in range(size)]))
        H_eff = EffectiveFrame(H, verbose=False).solve(max_order=2, method="ACE", mask=mask).get_H("matrix")
        shifts = [-sum(c**2 / E for c, E in zip(row, energies)) for row in couplings]
        assert sp.simplify(sp.Matrix(H_eff)[:2, :2] - sp.diag(*shifts)) == sp.zeros(2)


def test_couplings_that_cancel_in_a_driven_system() -> None:
    # the same with a drive of zeroth-order frequency, where the frequencies are part of the energy denominators: the static
    # part of the second-order coupling between states 0 and 1 is 0
    x, y, z = (RDSymbol(name, order=1, real=True) for name in "xyz")
    w, nu = RDSymbol("w", order=0, positive=True), RDSymbol("nu", order=0, positive=True)
    H = sp.zeros(5)
    H[:2, 2:] = sp.cos(nu * t) * sp.Matrix([[x, x, -x], [y, z, y + z]])
    H = H + H.T + sp.diag(0, 0, w, w, w)
    mask = Block(fin=np.array([[int(i < 2 and j > i) for j in range(5)] for i in range(5)]))
    H_eff = EffectiveFrame(H, verbose=False).solve(max_order=2, method="ACE", mask=mask).get_H("matrix")
    assert sp.simplify(H_eff[0, 1]) == sp.simplify(H_eff[1, 0]) == 0
    # with couplings that don't cancel, the states are degenerate
    H[0, 4] = H[4, 0] = x * sp.cos(nu * t)
    with pytest.raises(ValueError, match="index 0 from the state with index 1.*degenerate"):
        EffectiveFrame(H, verbose=False).solve(max_order=2, method="ACE", mask=mask)


def test_hidden_zeros() -> None:
    w, u, g = (RDSymbol(name, order=0, positive=True) for name in ("w", "u", "g"))
    N = Dagger(BosonOp("a")) * BosonOp("a")
    assert is_hidden_zero(w / (w - u) - u / (w - u) - 1)
    assert is_hidden_zero((w + N) * (g / (w + N) + 1) - g - w - N)
    assert is_hidden_zero(sp.exp(w + u) * sp.exp(-w - u) - 1)
    assert not is_hidden_zero(w / (w - u) - u / (w - u))
    assert not is_hidden_zero(g * N)


def test_results_are_short() -> None:
    # a time-dependent fourth order used to have thousands of operations, for a few terms that don't cancel
    w0, w = RDSymbol("w0", order=0, positive=True), RDSymbol("w", order=1, positive=True)
    E, B, s = (RDSymbol(name, order=1, real=True) for name in ("E", "B", "s"))
    spin, a = RDBasis("sigma", dim=2), BosonOp("a")
    _, sx, _, sz = spin.basis
    V = E * sp.sin(w * t) * (a + Dagger(a)) + sp.I * s * (Dagger(a) - a) * sx
    frame = EffectiveFrame(hbar * w0 * Dagger(a) * a - B / 2 * sz, V, subspaces=spin, verbose=False).solve(max_order=5)
    fifth = frame.project_bosons(0, order=5, return_form="matrix")
    assert fifth == fifth.expand()
    assert sum(element.count_ops() for element in fifth) < 400


def test_dict_forms(two_level: TwoLevel) -> None:
    # 'dict_matrix' used to fail (0 + Matrix), and the Hermitian conjugate's terms got a key of their own, Dagger(1)
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    frame.solve(max_order=2, method="SW")
    H_matrix, H_operator = frame.get_H(return_form="matrix"), frame.get_H(return_form="operator")
    as_matrices, as_operators = frame.get_H(return_form="dict_matrix"), frame.get_H(return_form="dict_operator")
    assert list(as_matrices) == [1] and list(as_operators) == [1]
    assert sp.simplify(as_matrices[1] - H_matrix) == sp.zeros(2)
    assert sp.simplify(as_operators[1] - H_operator) == 0


def test_verbose_is_per_frame(two_level: TwoLevel, caplog: pytest.LogCaptureFixture) -> None:
    # a quiet frame used to set the shared logger to ERROR, silencing every later verbose frame. caplog records what
    # the logger lets through, without changing its level (that would hide the bug).
    Omega, g, Spin, sx, sz = two_level
    EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    caplog.clear()
    EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=True).solve(method="FD")
    assert "will be added to the full Hamiltonian" in caplog.text
    caplog.clear()
    EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False).solve(method="FD")
    assert caplog.text == ""


def test_quick_work_prints_nothing(
    two_level: TwoLevel, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    # no progress bars for work that is done at once, and no messages without news, also for a verbose frame
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin]).solve(max_order=2)
    for return_form in ("operator", "matrix", "dict"):
        frame.get_H(return_form)
    frame.rotate(sx)
    captured = capsys.readouterr()
    assert captured.out == captured.err == caplog.text == ""


def test_rotate_follows_verbose(two_level: TwoLevel, capsys: pytest.CaptureFixture[str]) -> None:
    # rotate's conversion showed its progress bar even for a quiet frame
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    frame.solve(max_order=2, method="SW")
    capsys.readouterr()
    frame.rotate(g * sx, max_order=2, return_form="matrix")
    assert capsys.readouterr().err == ""


def test_get_H_before_solve(two_level: TwoLevel) -> None:
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False)
    with pytest.raises(AttributeError, match="run the `solve` method first"):
        frame.get_H()


def test_no_result_after_a_failed_solve(two_level: TwoLevel) -> None:
    # get_H returned the orders computed before the error, here only H0
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega * Spin.basis[0], g * sx, subspaces=[Spin], verbose=False)
    with pytest.raises(ValueError, match="degenerate"):
        frame.solve(max_order=2)
    for read in (frame.get_H, frame.get_U, frame.get_S, frame.project_bosons, lambda: frame.rotate(sz)):
        with pytest.raises(AttributeError, match="has not been solved"):
            read()

    # nor the result of an earlier solve
    frame = EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], verbose=False).solve(max_order=2)
    with pytest.raises(ValueError, match="mask must be provided"):
        frame.solve(max_order=2, method="ACE")
    with pytest.raises(AttributeError, match="has not been solved"):
        frame.get_H()


def test_mask_with_subspaces_for_a_hamiltonian_without(two_level: TwoLevel) -> None:
    # failed with "'NoneType' object is not iterable"
    Omega, g, Spin, sx, sz = two_level
    frame = EffectiveFrame(Omega / 2 * sz.matrix + g * sx.matrix, verbose=False)
    with pytest.raises(ValueError, match="must be defined on the Hamiltonian's subspaces"):
        frame.solve(max_order=2, method="ACE", mask=Block(fin=sx))


def test_ace_with_a_mask_built_from_a_matrix(rabi: Rabi) -> None:
    # the mask's subspaces used to be stored as RDBasis objects, so the solver's check always failed
    frame, omega, Omega, g, a, ad, sx, sz = rabi
    frame.solve(max_order=2, method="ACE", mask=Block(fin=sx.matrix, inf=a, subspaces=frame.subspaces))
    expected = dispersive(omega, Omega, g, ad, a, sz, squeezing=True)
    assert sp.simplify(sp.expand(frame.get_H(return_form="operator") - expected)) == 0


def test_hamiltonian_and_subspaces_of_different_size(two_level: TwoLevel) -> None:
    # the intended message, not an AttributeError from building it
    Omega, g, Spin, sx, sz = two_level
    with pytest.raises(ValueError, match="dimension of the finite subspaces 2 must be the same as the Hamiltonian's 3"):
        EffectiveFrame(sp.diag(1, 2, 3), g * sp.ones(3, 3), subspaces=[Spin], verbose=False)


def test_exact_replaces_floats_by_rationals() -> None:
    x = sp.Symbol("x")
    assert exact(sp.Float(1 / 3)) == sp.Rational(1, 3)
    assert exact(sp.Float(-0.5)) == -sp.Rational(1, 2)
    assert exact(sp.Float(0)) == 0  # a degeneracy must stay an exact zero
    # nsimplify gives a product of fractional powers of 2, 3, 5 and 7 for this one
    assert exact(sp.Float(6.143)) == sp.Rational(6143, 1000)
    value = sp.Float(-14.2613898564966)
    assert exact(value).is_Rational and abs(sp.Float(exact(value)) - value) < 1e-13
    assert exact(1.0 * x + 0.25) == x + sp.Rational(1, 4)
    assert exact(x - sp.sqrt(2)) == x - sp.sqrt(2)


def test_symbol_values_give_the_same_as_substituting_afterwards(two_level: TwoLevel) -> None:
    Omega, g, Spin, sx, sz = two_level
    values = {Omega: 2.5, g: 0.1}
    frames = [
        EffectiveFrame(Omega / 2 * sz, g * sx, subspaces=[Spin], symbol_values=v, verbose=False) for v in (values, None)
    ]
    for frame in frames:
        frame.solve(max_order=4, method="SW")
    before, after = (frame.get_H(return_form="matrix") for frame in frames)
    difference = before - after.subs(values)
    assert all(abs(element) < 1e-12 for element in difference)
