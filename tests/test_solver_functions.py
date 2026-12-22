"""The solution of a driven system, checked against the equation that defines it."""

import pytest
import sympy as sp

from sympt import EffectiveFrame, RDBasis, RDSymbol, hbar, t
from sympt.solver import Method

W = RDSymbol("W", order=0, positive=True)
g = RDSymbol("g", order=1, positive=True)
spin = RDBasis("sigma", dim=2)
s0, sx, sy, sz = spin.basis
two_levels = W / 2 * sz
nu0 = RDSymbol("nu0", order=0, positive=True)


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
