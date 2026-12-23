"""The functions the solver is made of, each on its own, and the errors for input that can't be solved."""

from typing import Any

import numpy as np
import pytest
import sympy as sp
from sympy.physics.quantum import Operator

from sympt import (
    Block,
    BosonOp,
    Dagger,
    EffectiveFrame,
    Expression,
    MulGroup,
    RDBasis,
    RDCompositeBasis,
    RDOperator,
    RDSymbol,
    commutator,
    get_perturbative_expression,
    hbar,
    t,
)
from sympt.solver import (
    Method,
    at_occupation,
    get_Eta,
    get_P_generator,
    get_w_delta,
    get_W_generator,
    in_operators,
    mode_of,
    number_state_value,
    order_hint,
    progress,
    raise_degenerate,
    w_uv_delta,
)

w = RDSymbol("w", order=0, positive=True)
W = RDSymbol("W", order=0, positive=True)
g = RDSymbol("g", order=1, positive=True)
spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
a = BosonOp("a")
ad = Dagger(a)
N = ad * a


def expression(expr: sp.Expr, order: int = 0) -> Expression:
    """The solver's form of one order of an expression with one mode and a spin."""
    return get_perturbative_expression(expr, {N: 0}, [spin])[order]


H0 = expression(w * N + W / 2 * sz)
nothing = Expression()


def matrix_of(expr: Expression) -> sp.Matrix:
    """An expression without bosonic operators, as one matrix."""
    return sum((group.fn for group in expr.expr), sp.zeros(2))


def test_energy_denominator() -> None:
    # E_uu(N) - E_vv(N - delta), for energies w N +- W / 2
    assert sp.expand(w_uv_delta(H0, 0, 1, np.array([0])) - W) == 0
    assert sp.expand(w_uv_delta(H0, 1, 0, np.array([1])) - (w - W)) == 0
    # it depends on N for an anharmonic mode: N^2 - (N - 1)^2 = 2 N - 1
    anharmonic = expression(w * ad**2 * a**2 + W / 2 * sz)
    number = Expression([MulGroup(sp.diag(w, w), np.array([N**2]), np.array([0]), np.array([N]))])
    assert sp.expand(w_uv_delta(number, 0, 0, np.array([1])) - w * (2 * N - 1)) == 0
    assert anharmonic.expr[0].delta[0] == 0


def test_matrix_of_energy_denominators() -> None:
    denominators = get_w_delta(H0)
    static = denominators((0,))
    assert static[0, 0] == static[1, 1] == 0
    assert sp.expand(static[0, 1] + static[1, 0]) == 0
    assert sp.expand(denominators((1,))[0, 0] - w) == 0
    assert denominators((0,))[0, 1] is static[0, 1]  # computed once
    # only the elements that are needed
    needed = denominators((0,), [(1, 0)])
    assert needed[1, 0] == static[1, 0] and needed[0, 1] == 0


@pytest.mark.parametrize("coupling", [g * sx, g * sy, g * sx * (a + ad), g * sz * (a**2 + ad**2)])
def test_eta_eliminates_the_coupling(coupling: sp.Expr) -> None:
    # [H0, Eta] = P, with an anti-Hermitian Eta
    P = expression(coupling, order=1)
    Eta = get_Eta(get_w_delta(H0), P)
    ordering = {a * ad: N + 1, ad**2 * a: (N - 1) * ad}
    left = EffectiveFrame(w * N + W / 2 * sz, coupling, subspaces=spin, verbose=False).commutation_relations
    assert set(left) == {a * ad} and ordering[a * ad] == left[a * ad]
    for group, eliminated in zip(P.expr, Eta.expr):
        # each group: energy denominator times Eta gives the group back
        D = get_w_delta(H0)(tuple(group.delta))
        assert np.all(group.delta == eliminated.delta) and np.all(group.inf == eliminated.inf)
        for i in range(2):
            for j in range(2):
                assert sp.simplify(D[i, j] * eliminated.fn[i, j] - group.fn[i, j]) == 0


def test_eta_of_a_driven_coupling() -> None:
    # [H0, Eta] - i hbar dEta/dt = P: the frequency of each term is part of its energy denominator
    static = Expression([MulGroup(sp.diag(W / 2, -W / 2), [1], [0], np.array([1]))])
    nu = RDSymbol("nu", order=0, positive=True)
    P = Expression([MulGroup(g * sp.exp(sp.I * nu * t) * sp.Matrix([[0, 1], [0, 0]]), [1], [0], np.array([1]))])
    Eta = get_Eta(get_w_delta(static), P, correct_denominator=True)
    left = commutator(static, Eta) - sp.I * hbar * Eta.diff(t)
    assert sp.simplify(matrix_of(left) - matrix_of(P)) == sp.zeros(2)


def test_eta_without_anything_to_eliminate() -> None:
    assert len(get_Eta(get_w_delta(H0), nothing).expr) == 0


def test_eta_refuses_diagonal_elements() -> None:
    P = Expression([MulGroup(g * sp.eye(2), [1], [0], np.array([N]))])
    with pytest.raises(ValueError, match="not possible to eliminate diagonal"):
        get_Eta(get_w_delta(H0), P, correct_denominator=True)


def test_raise_degenerate_names_the_states() -> None:
    with pytest.raises(ValueError, match=r"index 2 from the state with index 0 \(Delta \[1\]\)"):
        raise_degenerate(2, 0, np.array([1]))


def test_W_makes_U_unitary() -> None:
    # W_2 = -(W_1 W_1 - Eta_1 Eta_1) / 2, and there is nothing to add at first order
    Eta = Expression([MulGroup(g * sp.Matrix([[0, 1], [-1, 0]]), [1], [0], np.array([1]))])
    W_of = get_W_generator({1: (nothing, nothing)}, {1: Eta})
    assert [len(part.expr) for part in W_of(1)] == [0, 0]
    to_remove, to_keep = W_of(2)
    assert len(to_remove.simplify().expr) == 0
    assert matrix_of(to_keep) == matrix_of(Eta * Eta) / 2 == -(g**2) / 2 * sp.eye(2)


def test_P_collects_the_lower_orders() -> None:
    # first order: the Hamiltonian's own terms; second order: also -[V, Eta_1] + [P_1, Eta_1] / 2 = -[V, Eta_1] / 2
    static = Expression([MulGroup(sp.diag(W / 2, -W / 2), [1], [0], np.array([1]))])
    V = Expression([MulGroup(g * sp.Matrix([[0, 1], [1, 0]]), [1], [0], np.array([1]))])
    Eta = get_Eta(get_w_delta(static), V)
    empty = (nothing, nothing)
    P = get_P_generator({0: static}, {1: V}, {0: empty, 1: empty}, {0: nothing, 1: Eta}, {0: empty, 1: (V, nothing)})
    assert [matrix_of(part) for part in P(1)] == [matrix_of(V), sp.zeros(2)]
    to_remove, to_keep = P(2)
    assert matrix_of(to_remove).applyfunc(sp.simplify) == sp.zeros(2)
    assert sp.simplify(matrix_of(to_keep) - g**2 / W * sp.diag(1, -1)) == sp.zeros(2)


def test_mode_of() -> None:
    assert mode_of(N) == a


@pytest.mark.parametrize(
    ("operator", "value"),
    [
        (sp.S.One, 1),
        (N, 3),
        (a * ad, 4),
        (ad**2 * a**2, 6),
        (a**2 * ad**2, 20),
        (a, 0),
        (ad * a**2, 0),
        (2 * N, 6),
    ],
    ids=str,
)
def test_number_state_value(operator: sp.Expr, value: int) -> None:
    # <3| operator |3>
    assert number_state_value(operator, sp.Integer(3)) == value


def test_order_hint() -> None:
    assert "RDSymbol('W', order=1)" in order_hint(expression(W * w * sx))
    assert "RDSymbol('g', order=1)" in order_hint(expression(2 * sx))  # no symbol to name


def test_progress_passes_everything_on() -> None:
    assert list(progress(range(3), desc="work", disable=True)) == [0, 1, 2]


# ---- Input that can't be solved ----------------------------------------------------------------------------------------

two_levels = W / 2 * sz
nu0, nu1 = RDSymbol("nu0", order=0, positive=True), RDSymbol("nu1", order=1, positive=True)


@pytest.mark.parametrize(
    ("H", "V", "method", "message"),
    [
        (two_levels, None, "SW", "perturbative interaction must be provided"),
        (two_levels, g * sx, "XX", "Invalid method"),
        (two_levels, g * sx, "ACE", "mask must be provided"),
        (g * sz, g * sx, "SW", "no diagonal zeroth order"),
        (g * sz, g * sx, "FD", "no diagonal zeroth order"),
        (two_levels + W * (a + ad), g * sx, "SW", "zeroth order terms outside the diagonal"),
        (two_levels + W * (a + ad), None, "FD", "should be diagonal"),
        (two_levels, g * sz, "SW", "V cannot contain diagonal"),
        (two_levels + sz * sp.cos(nu0 * t), g * sx, "SW", "must be time-independent"),
        (two_levels, g * t * sx, "SW", "Non periodic"),
        (two_levels + g * t * sz, None, "FD", "Non periodic"),
        (two_levels, g * (sp.cos(nu0 * t) + sp.cos(nu1 * t)) * sx, "FD", "frequencies with different orders"),
        (two_levels, g * sp.cos(nu1 * t / g**2) * sx, "SW", "frequency order must be a positive integer or zero"),
    ],
)
def test_unsolvable_input(H: sp.Expr, V: sp.Expr | None, method: Method, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EffectiveFrame(H, V, subspaces=spin, verbose=False).solve(max_order=2, method=method)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"H": two_levels}, "Subspaces must be provided"),
        ({"H": sp.diag(W, -W), "V": g}, "type of V and H must be the same"),
        ({"H": sp.diag(W, -W), "V": sp.zeros(3)}, "shapes of V and H must be the same"),
    ],
)
def test_input_that_does_not_fit_together(arguments: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        EffectiveFrame(**arguments, verbose=False)


def test_commutation_relations_of_each_mode() -> None:
    b = BosonOp("b")
    frame = EffectiveFrame(w * N + W * Dagger(b) * b, verbose=False)
    assert frame.get_commutation_relations() == {a * ad: N + 1, b * Dagger(b): Dagger(b) * b + 1}
    assert EffectiveFrame(two_levels, subspaces=spin, verbose=False).commutation_relations == {}


def test_immutable_matrices_are_accepted() -> None:
    H, V = sp.diag(W / 2, -W / 2), g * sp.Matrix([[0, 1], [1, 0]])
    results = [
        EffectiveFrame(form(H), form(V), verbose=False).solve().get_H() for form in (sp.Matrix, sp.ImmutableMatrix)
    ]
    assert results[0] == results[1]


def test_forms_without_a_subspace() -> None:
    # only bosons: the matrix form is a scalar, and the dict forms have the coefficients
    frame = EffectiveFrame(w * N, g * (a + ad), verbose=False).solve(max_order=2)
    shift = -(g**2) / w
    assert sp.simplify(frame.get_H("operator") - w * N - shift) == 0
    assert sp.simplify(frame.get_H("matrix") - w * N - shift) == 0
    assert frame.get_H("dict_operator") == {N: w, 1: shift}
    # a matrix without subspaces gets one, named f, for the operator form
    matrix_frame = EffectiveFrame(sp.diag(W, 0), g * sp.Matrix([[0, 1], [1, 0]]), verbose=False).solve(max_order=2)
    assert {str(op) for op in matrix_frame.get_H("operator").atoms(Operator)} <= {"f_0", "f_3"}


def test_unknown_forms() -> None:
    frame = EffectiveFrame(two_levels, g * sx, subspaces=spin, verbose=False).solve()
    for form in ("list", "dict_list"):
        with pytest.raises(ValueError, match="Invalid return form"):
            frame.get_H(form)  # ty: ignore[no-matching-overload]
        with pytest.raises(ValueError, match="Invalid return form"):
            frame.rotate(sz, return_form=form)  # ty: ignore[no-matching-overload]


def test_extract_ns_only_rewrites() -> None:
    H, V = w * N + W / 2 * sz, g * sx * (a + ad)
    plain, rewritten = (
        EffectiveFrame(H, V, subspaces=spin, verbose=False).solve(max_order=2, extract_ns=extract)
        for extract in (False, True)
    )
    for n in (0, 1, 4):
        difference = plain.project_bosons(n, return_form="matrix") - rewritten.project_bosons(n, return_form="matrix")
        assert sp.simplify(difference) == sp.zeros(2)


def test_coefficients_of_the_operators() -> None:
    # tr(B^dagger M) / tr(B^dagger B) for each operator of a basis, as when the matrix is projected
    tau = RDBasis("tau", dim=2)
    x, y = RDSymbol("x", order=0, real=True), RDSymbol("y", order=0, real=True)
    for basis in (RDCompositeBasis([spin]), RDCompositeBasis([spin, tau]), RDCompositeBasis([RDBasis("one", dim=1)])):
        size = basis.dim
        matrix = sp.Matrix(size, size, lambda i, j: x**i / (y + j) + sp.I * (i - j) * y)
        assert sp.simplify(in_operators(matrix, basis) - basis.project(matrix)) == 0
    # with functions of number operators, too
    matrix = sp.Matrix([[1 / (x + N), 0], [N, x]])
    basis = RDCompositeBasis([spin])
    assert sp.expand(in_operators(matrix, basis) - basis.project(matrix)) == 0


def test_results_are_converted_once() -> None:
    frame = EffectiveFrame(two_levels, g * sx, subspaces=spin, verbose=False).solve()
    for form in ("operator", "matrix", "dict_operator", "dict_matrix"):
        assert frame.get_H(form) is frame.get_H(form)
        assert frame.H is frame.get_H(form)


def test_rotate_extract_ns_only_rewrites() -> None:
    frame = EffectiveFrame(w * N + W / 2 * sz, g * sx * (a + ad), subspaces=spin, verbose=False).solve(max_order=2)
    plain, rewritten = (frame.rotate(N, return_form="dict_matrix", extract_ns=extract) for extract in (False, True))
    for n in (0, 3):
        diagonal = [
            sum(
                (number_state_value(op, sp.Integer(n)) * at_occupation(fn, {N: n}) for op, fn in form.items()),
                sp.zeros(2),
            )
            for form in (plain, rewritten)
        ]
        assert sp.simplify(diagonal[0] - diagonal[1]) == sp.zeros(2)


def test_projection_on_a_degenerate_state() -> None:
    # 1 / (N - 2) in the third order's denominators: fine in general, but not for 2 bosons
    anharmonic = w * N - w / 4 * ad**2 * a**2
    frame = EffectiveFrame(anharmonic, g * (a + ad), verbose=False).solve(max_order=2)
    assert frame.project_bosons(0) != 0
    with pytest.raises(ValueError, match="energy denominator vanishes"):
        frame.project_bosons(2)


def test_mask_is_ignored_for_full_diagonalization(caplog: pytest.LogCaptureFixture) -> None:
    frame = EffectiveFrame(two_levels + g * sx, subspaces=spin)
    with caplog.at_level("INFO"):
        masked = frame.solve(max_order=2, method="FD", mask=Block(fin=sx, inf=a)).get_H()
    assert "mask is not used" in caplog.text
    assert masked == EffectiveFrame(two_levels + g * sx, subspaces=spin, verbose=False).solve(2, "FD").get_H()


type Driven = tuple[EffectiveFrame, sp.Expr, RDSymbol]


@pytest.fixture(params=[0, 1], ids=["frequency of order 0", "frequency of order 1"])
def driven(request: pytest.FixtureRequest) -> Driven:
    """A driven spin, solved to second order, its Hamiltonian, and the frequency of the drive."""
    nu = RDSymbol("nu", order=request.param, positive=True)
    H, V = hbar * W / 2 * sz, hbar * g * sp.cos(nu * t) * sx
    return EffectiveFrame(H, V, subspaces=spin, verbose=False).solve(max_order=2), H + V, nu


def up_to_second_order(matrix: sp.MatrixBase, nu: RDSymbol) -> sp.MatrixBase:
    """Drops higher orders of the drive, and of its frequency if that is of first order (but not in its phase nu t)."""
    scale = sp.Symbol("scale", positive=True)
    scaled = {g: scale * g} | ({nu: scale * nu, nu0: scale * nu0, t: t / scale} if nu.order == 1 else {})
    matrix = matrix.applyfunc(lambda e: sp.expand(e.rewrite(sp.exp).subs(scaled, simultaneous=True)))
    return matrix.applyfunc(lambda e: sp.series(e, scale, 0, 3).removeO().subs(scale, 1))


def dagger(matrix: sp.Matrix) -> sp.Matrix:
    return matrix.applyfunc(sp.conjugate).T


def test_rotate_leaves_a_constant_alone(driven: Driven) -> None:
    # issue #27: U c U^dagger = c, but rotate added a term from the time dependence of U to every operator
    frame, _, _ = driven
    assert sp.simplify(frame.rotate(W * s0, return_form="matrix") - W * sp.eye(2)) == sp.zeros(2)


@pytest.mark.parametrize("operator", [sx, sy, sz, sx * sp.sin(nu0 * t)], ids=str)
def test_rotate_is_a_change_of_basis(driven: Driven, operator: sp.Expr) -> None:
    # U O U^dagger
    frame, _, nu = driven
    U = sp.Matrix(frame.get_U("matrix"))
    (pauli,) = operator.atoms(RDOperator)
    expected = U * operator.subs(pauli, 1) * pauli.matrix * dagger(U)
    rotated = frame.rotate(operator, return_form="matrix")
    assert up_to_second_order(rotated - expected, nu).applyfunc(sp.simplify) == sp.zeros(2)


def test_the_hamiltonian_has_an_additional_term(driven: Driven) -> None:
    # H_eff = U H U^dagger + i hbar dU/dt U^dagger: get_H has the last term, rotate(H) doesn't
    frame, H, nu = driven
    U = sp.Matrix(frame.get_U("matrix"))
    additional = frame.get_H("matrix") - frame.rotate(H, return_form="matrix")
    assert sp.simplify(additional) != sp.zeros(2)
    difference = up_to_second_order(additional - sp.I * hbar * U.diff(t) * dagger(U), nu)
    assert difference.applyfunc(sp.simplify) == sp.zeros(2)


@pytest.mark.parametrize("drives", [1, 2])
@pytest.mark.parametrize("method", ["SW", "FD"])
def test_driven_frame_solves_its_equation(drives: int, method: Method) -> None:
    # H_eff = U H U^dagger + i hbar (dU/dt) U^dagger, up to the order after the last one: halving the drive divides what is
    # left by 2^4 at third order. Two drives used to stop with "please report it to the developers"
    nu2, h = RDSymbol("nu2", order=0, positive=True), RDSymbol("h", order=1, positive=True)
    drive = g * sp.cos(nu0 * t) + (h * sp.cos(nu2 * t) if drives == 2 else 0)
    frame = EffectiveFrame(two_levels, drive * sx, subspaces=spin, verbose=False).solve(max_order=3, method=method)
    H = two_levels.subs(sz, 1) * sz.matrix + drive * sx.matrix
    symbols = (t, g, h, W, nu0, nu2, hbar)
    U, H_eff, H_full = (sp.lambdify(symbols, M) for M in (frame.get_U("matrix"), frame.get_H("matrix"), H))
    left = []
    for strength in (0.02, 0.01):
        values = (strength, 0.7 * strength, 1.0, 0.37, 0.61, 1.0)
        time, step = 1.234, 1e-4
        u = U(time, *values)
        rate = (U(time + step, *values) - U(time - step, *values)) / (2 * step)
        full = u @ H_full(time, *values) @ u.conj().T + 1j * rate @ u.conj().T
        left.append(abs(full - H_eff(time, *values)).max())
    assert left[0] / left[1] == pytest.approx(16, rel=0.05)
