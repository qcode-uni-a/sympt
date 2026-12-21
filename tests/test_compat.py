"""Renamed names: the new spelling works without a warning, the old one still works and warns (FutureWarning)."""

import warnings

import pytest

from sympt import (
    BosonOp,
    Dagger,
    RDBasis,
    RDCompositeBasis,
    RDSymbol,
    apply_substituitions,
    apply_substitutions,
    get_perturbative_expression,
)
from sympt.utils import T


def no_warning(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return func(*args, **kwargs)


def renamed(func, *args, **kwargs):
    # the warning names the new spelling and points at the caller (this file), not at SymPT
    with pytest.warns(FutureWarning, match="is renamed to") as record:
        result = func(*args, **kwargs)
    assert record[0].filename == __file__
    return result


def test_apply_substitutions():
    a = BosonOp("a")
    ad = Dagger(a)
    w = RDSymbol("w", order=0, positive=True)
    expr = get_perturbative_expression(w * ad**2 * a + w * ad * a, {ad * a: 0})[0]
    rule = {ad**2 * a: (ad * a - 1) * ad}
    new = no_warning(apply_substitutions, expr, rule)
    old = renamed(apply_substituitions, expr, rule)
    assert str(old) == str(new)
    assert "Dagger(a)**2" not in str(new)


def test_T_length():
    assert no_warning(T, 3, 2) == no_warning(T, 3, length=2) == [(1, 2), (2, 1)]
    assert renamed(T, 3, lenght=2) == [(1, 2), (2, 1)]
    with pytest.raises(TypeError, match="length"):
        T(3)


def test_basis_lin_alg_norm():
    spin = RDBasis("sigma_compat", dim=2)
    composite = RDCompositeBasis([spin, RDBasis("tau_compat", dim=2)])
    for basis in (spin, composite):
        new = no_warning(lambda b: b.basis_lin_alg_norm, basis)
        old = renamed(lambda b: b.basis_ling_alg_norm, basis)
        assert (old == new).all() if hasattr(new, "all") else old == new
