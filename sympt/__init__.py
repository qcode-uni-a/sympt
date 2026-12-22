# sympt/__init__.py
"""SymPT: symbolic perturbation theory for quantum systems.

The public API: sympt's classes, functions and symbols, and the sympy bosonic operators
(``BosonOp``, ``Dagger``) every Hamiltonian with bosons is written with.
"""

from sympy.physics.quantum import Dagger
from sympy.physics.quantum.boson import BosonOp

from sympt.classes import (
    Block,
    Blocks,
    Expression,
    MulGroup,
    RDBasis,
    RDCompositeBasis,
    RDOperator,
    RDSymbol,
    get_matrix,
    hbar,
    t,
)
from sympt.solver import (
    EffectiveFrame,
    get_Eta,
    get_P_generator,
    get_w_delta,
    get_W_generator,
    w_uv_delta,
)
from sympt.utils import (  # P and T: importable by name, but not part of `import *`
    P,  # noqa: F401
    T,  # noqa: F401
    apply_commutation_relations,
    apply_substituitions,
    apply_substitutions,
    commutator,
    count_bosonic_subspaces,
    count_bosons,
    create_nest_commute,
    display_dict,
    domain_expansion,
    extract_frequencies,
    extract_ns,
    get_block_mask,
    get_count_boson,
    get_order,
    get_perturbative_expression,
    group_by_operators,
    group_by_order,
    memoized,
    partitions,
    separate_diagonal_off_diagonal,
)

__version__ = "1.6.0"

__all__ = [
    "BosonOp",
    "Dagger",
    "Block",
    "Blocks",
    "Expression",
    "MulGroup",
    "RDBasis",
    "RDCompositeBasis",
    "RDOperator",
    "RDSymbol",
    "get_matrix",
    "hbar",
    "t",
    "EffectiveFrame",
    "get_Eta",
    "get_P_generator",
    "get_W_generator",
    "get_w_delta",
    "w_uv_delta",
    "apply_commutation_relations",
    "apply_substitutions",
    "apply_substituitions",  # the old spelling, with a FutureWarning
    "commutator",
    "count_bosonic_subspaces",
    "count_bosons",
    "create_nest_commute",
    "display_dict",
    "domain_expansion",
    "extract_frequencies",
    "extract_ns",
    "get_block_mask",
    "get_count_boson",
    "get_order",
    "get_perturbative_expression",
    "group_by_operators",
    "group_by_order",
    "memoized",
    "partitions",
    "separate_diagonal_off_diagonal",
]
