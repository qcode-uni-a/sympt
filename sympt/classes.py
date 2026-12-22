"""
Title: Classes for sympt package
Date: 24 December 2024
Authors:
- Giovanni Francesco Diotallevi
- Irving Leander Reascos Valencia

DOI: https://doi.org/10.48550/arXiv.2412.10240

Description:

This module defines various mathematical and quantum operator classes for use within the SymPT package.
The core classes provide functionality to manipulate symbolic expressions, matrix operators, and basis
representations used in quantum mechanics or related fields. The module leverages SymPy and NumPy to
handle symbolic mathematics and numerical operations, offering a foundation for more complex operations
like tensor products, projections, and algebraic manipulation of operators.

Classes
-------
- `Blocks`: Represents a collection of `Block` objects with methods to simplify, add, and apply masks.
- `Block`: Represents a block of matrix elements, the mask of the ACE method.
- `Expression`: Represents a sum of `MulGroup` terms, stored in a NumPy array.
- `MulGroup`: Represents a multiplicative group: a matrix of functions of number operators times bosonic operators.
- `RDOperator`: Represents a quantum operator with a matrix and associated subspace.
- `RDBasis`: Represents a basis of operators on a finite subspace (Gell-Mann matrices or matrix units).
- `RDCompositeBasis`: Represents a composite basis formed from multiple `RDBasis` objects.
- `RDSymbol`: Represents a custom symbol with an associated order for specific algebraic contexts.

Functions
---------
- `get_matrix`: Builds the matrix of a product of finite operators on the full finite space.

The module also defines the symbols `hbar` and `t` (time) that SymPT uses.

Dependencies
------------
See `dependencies` in pyproject.toml.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import product
from math import prod
from types import SimpleNamespace
from typing import Any, Literal, NoReturn, overload

from numpy import all as np_all
from numpy import any as np_any
from numpy import append as np_append
from numpy import array as np_array
from numpy import concatenate as np_concatenate
from numpy import empty as np_empty
from numpy import isin as np_isin
from numpy import logical_not as np_logical_not
from numpy import ndarray as np_ndarray
from numpy import sum as np_sum
from numpy import trace as np_trace
from numpy import vectorize as np_vectorize
from numpy import zeros as np_zeros
from sympy import (
    Add,
    Basic,
    Expr,
    I,
    Matrix,
    MatrixBase,
    Mul,
    MutableDenseMatrix,
    Pow,
    Rational,
    Symbol,
    cancel,
    eye,
    kronecker_product,
    nsimplify,
    sqrt,
    sympify,
)
from sympy import Function as sp_Function
from sympy import cos as sp_cos
from sympy import diag as sp_diag
from sympy import exp as sp_exp
from sympy import latex as sp_latex
from sympy import simplify as sp_simplify
from sympy import sin as sp_sin
from sympy import sqrt as sp_sqrt
from sympy import zeros as sp_zeros
from sympy.core.cache import cacheit
from sympy.core.singleton import S
from sympy.matrices.dense import matrix_multiply_elementwise as sp_elementwise
from sympy.physics.quantum import Dagger, Operator
from sympy.physics.quantum.boson import BosonOp

from sympt.compat import warn_renamed
from sympt.shared_parts import contains
from sympt.shorten import current_shortener

# Names of the symbols defined at the end of this module: an `RDSymbol` with one of them would be a different
# symbol with the same name, so it is refused unless `overwrite=True`.
global_variables = ["hbar", "t"]


@overload
def as_subspaces(subspaces: None) -> None: ...
@overload
def as_subspaces[Subspace: RDBasis | str](subspaces: Subspace | Sequence[Subspace]) -> list[Subspace]: ...
def as_subspaces(subspaces: Any) -> list[Any] | None:
    """
    Returns the subspaces as a list: a single one doesn't need to be put in a list.

    Parameters
    ----------
    subspaces : RDBasis, list or tuple of RDBasis, or None
        The finite subspaces (or their names, for a `Block` built from a matrix).

    Returns
    -------
    list or None
        The subspaces.

    Raises
    ------
    ValueError
        If one of them is neither an `RDBasis` nor a name.
    """
    if subspaces is None:
        return None
    subspaces = list(subspaces) if isinstance(subspaces, (list, tuple)) else [subspaces]
    for subspace in subspaces:
        if not isinstance(subspace, (RDBasis, str)):
            raise ValueError(
                f"subspaces must be an RDBasis or a list of them, such as [RDBasis('sigma', dim=2)], not {subspace!r}."
            )
    return subspaces


class Blocks:
    """
    Handles a sum of blocks (`Block`), the mask of the ACE method. Supports addition.

    Attributes
    ----------
    expr : ndarray
        A NumPy object array of the `Block` objects.

    subspaces : list or None
        The finite subspaces the blocks are defined on (their names, as in `Block.subspaces`), or None.

    Methods
    -------
    simplify_blocks():
        Merges the blocks that have the same infinite part and deltas.

    hermitian():
        Returns the Hermitian conjugate of the blocks.

    __add__(self, other):
        Adds another `Block` or `Blocks` object to the current `Blocks` object.

    add_structure(structure):
        Adds the structure of the bosonic subspaces to each block in the `Blocks`.

    apply_mask(expr):
        Splits an expression (`MulGroup` or `Expression`) into the parts inside and outside the blocks (self).
    """

    def __init__(self, expr: np_ndarray | None = None, subspaces: list[str] | None = None) -> None:
        """
        Initializes the `Blocks` object.

        Parameters
        ----------
        expr : ndarray, optional
            A NumPy object array of `Block` objects. Zeros are dropped, and blocks with the same infinite part and
            deltas are merged (`simplify_blocks`). Default is an empty array.

        subspaces : list, optional
            The finite subspaces the blocks are defined on (their names, as in `Block.subspaces`). Default is None.
        """
        self.subspaces = subspaces
        self.expr: np_ndarray = np_empty(0, dtype=object) if expr is None else expr
        self.expr = self.expr[self.expr != 0]

        if len(self.expr) > 1:
            self.expr = self.simplify_blocks()

    def simplify_blocks(self) -> np_ndarray:
        """
        Simplifies the block collection by merging the blocks that have the same infinite part (`inf`) and
        deltas: their finite parts are combined with a logical OR.

        Returns
        -------
        ndarray
            A NumPy array of the merged `Block` objects.
        """
        blocks = self.expr

        if not np_any(blocks):
            return blocks

        # Extract the 'infinite' part (`inf`) of each block using vectorization.
        inf_part = np_vectorize(lambda x: x.inf)(blocks)
        # Extract the 'finite' part (`fin`) of each block, also using vectorization.
        fin_part = np_vectorize(lambda x: x.fin, otypes=[np_ndarray])(blocks)
        # Extract the delta values (shifts/offsets in bosonic subspaces) for each block, stored in a dictionary.
        deltas = np_vectorize(lambda x: x.deltas, otypes=[dict])(blocks)

        result_dict = {}
        # Iterate through the `fin`, `inf`, and `delta` parts of each block.
        for fin, inf, delta in zip(fin_part, inf_part, deltas):
            # Create a unique key based on the `inf` (infinite part) and the `delta` (offsets).
            key = (inf, tuple(delta.items()))
            # If this key already exists in the result dictionary, add the `fin` (finite part) to the existing entry.
            if key in result_dict:
                result_dict[key] = result_dict[key] + fin
            # Otherwise, create a new entry in the dictionary with the current `fin` part.
            else:
                result_dict[key] = fin

        # Convert the result dictionary back into an array of `Block` objects.
        # The key provides the `inf` and `delta`, and the value is the combined `fin`.
        return np_array([Block(fn, inf, dict(delta)) for (inf, delta), fn in result_dict.items()])

    def hermitian(self) -> Blocks:
        """
        Returns the Hermitian conjugate of the current block collection.

        Returns
        -------
        Blocks
            The Hermitian conjugate of the block collection.
        """
        return Blocks(np_array([block.hermitian() for block in self.expr]), subspaces=self.subspaces)

    def __add__(self, other: Block | Blocks | Literal[0]) -> Blocks:
        """
        Adds a `Block` or `Blocks` object to the current block collection.

        Parameters
        ----------
        other : Block, Blocks or 0
            The object to add. Adding 0 returns the collection unchanged.

        Returns
        -------
        Blocks
            The resulting collection of blocks after addition, with the subspaces of both.

        Raises
        ------
        ValueError
            If `other` is not a `Block`, `Blocks` or 0, or has different subspaces.
        """
        if other == 0:
            return self
        if not isinstance(other, (Block, Blocks)):
            raise ValueError(f"Invalid type {type(other)} for addition. Must be Block or Blocks.")
        # the sum keeps the subspaces, so that the solver can still check them against the Hamiltonian's
        if self.subspaces is not None and other.subspaces is not None and self.subspaces != other.subspaces:
            raise ValueError("Subspaces are different")
        subspaces = self.subspaces if self.subspaces is not None else other.subspaces
        if isinstance(other, Block):
            return Blocks(np_append(self.expr, np_array([other], dtype=object)), subspaces=subspaces)
        return Blocks(np_concatenate([self.expr, other.expr]), subspaces=subspaces)

    def add_structure(self, structure: Mapping[Expr, int]) -> None:
        """
        Adds the structure of the bosonic subspaces to each block (see `Block.add_structure`), so that their
        deltas can be compared with those of `MulGroup` objects. Must be called before `apply_mask`.

        Parameters
        ----------
        structure : dict
            Maps the number operator of each bosonic subspace (``Dagger(a) * a``) to its position in the delta
            arrays, as returned by `count_bosonic_subspaces`.
        """
        for block in self.expr:
            block.add_structure(structure)

    def apply_mask(self, expr: MulGroup | Expression) -> tuple[Expression, Expression]:
        """
        Applies a mask based on `self` to the given expression: splits it into the parts inside and outside the
        blocks.

        Each `MulGroup` is compared with the block that has the same deltas: the elements of its finite part
        where the block is True are inside, the others outside. A `MulGroup` whose deltas match no block is
        entirely outside. `add_structure` must have been called first.

        Parameters
        ----------
        expr : MulGroup or Expression
            The expression to which the mask will be applied.

        Returns
        -------
        tuple of Expression
            Two `Expression` objects:
                - One containing the parts of the expression that matched the mask.
                - One containing the parts that did not match.

        Raises
        ------
        ValueError
            If more than one block has the same deltas as a `MulGroup` (`simplify_blocks` should prevent this).
        """
        # The `new_deltas` of all blocks, to compare with the deltas of the input expression.
        blocks_deltas = np_array([x.new_deltas for x in self.expr])

        # If the input expression is a single MulGroup (multiplicative group):
        if isinstance(expr, MulGroup):
            # Boolean array (`truth_array`): True where a block's delta matches the MulGroup's delta.
            truth_array = np_all(blocks_deltas == expr.delta, axis=1)
            # Sum the number of True values (i.e., the number of blocks that match the MulGroup's delta).
            total_trues = np_sum(truth_array)

            # If no block matches the MulGroup's delta, return an empty expression and one with the original MulGroup.
            if total_trues == 0:
                return Expression(), Expression(np_array([expr], dtype=object))

            # More than one matching block means that the simplification routine (`simplify_blocks`) went wrong.
            if total_trues > 1:
                raise ValueError(
                    f"Multiple blocks: {self.expr[truth_array]} have the same deltas as the MulGroup. If you saw this message, please report it to the developers."
                )

            # Otherwise, take the only block that matches and apply its mask to the MulGroup.
            block: Block = self.expr[truth_array][0]
            return block.apply_mask(expr)

        # If the input is an `Expression` (which contains multiple MulGroups):
        if isinstance(expr, Expression):
            # If the expression is empty (contains no MulGroups), return two empty expressions.
            if len(expr.expr) == 0:
                return Expression(), Expression()
            # If the expression has only one MulGroup, directly apply the mask to that single MulGroup.
            if len(expr.expr) == 1:
                return self.apply_mask(expr.expr[0])

            # Otherwise, compare the deltas of every MulGroup with those of every block: the matrix has a row for
            # each MulGroup, with True where its delta matches a block's delta.
            mul_groups_deltas = np_array([x.delta for x in expr.expr])
            truth_matrix = np_all(mul_groups_deltas[:, None, :] == blocks_deltas, axis=2)

            # Initialize two empty `Expression` objects to store the matching and non-matching parts of the input.
            true_expr = Expression()
            false_expr = Expression()

            # Iterate over the truth matrix, checking for matching blocks for each MulGroup in the expression.
            for n_mul_group, truth_array in enumerate(truth_matrix):
                # Get the current MulGroup from the expression
                mul_group = expr.expr[n_mul_group]
                # Count how many blocks match this MulGroup's delta
                total_trues = np_sum(truth_array)

                # If no blocks match, add the MulGroup to the `false_expr` (i.e., non-matching parts).
                if total_trues == 0:
                    false_expr += mul_group
                    continue

                # If more than one block matches, raise an error because this is ambiguous.
                elif total_trues > 1:
                    raise ValueError(
                        f"Multiple blocks: {self.expr[truth_array]} have the same deltas as the MulGroup. If you saw this message, please report it to the developers."
                    )

                # Otherwise, take the only matching block and apply its mask to this MulGroup.
                block: Block = self.expr[truth_array][0]
                true_Expr, false_Expr = block.apply_mask(mul_group)

                # Add the results of the mask application to the appropriate expression.
                true_expr += true_Expr
                false_expr += false_Expr

            return true_expr, false_expr

    def _repr_latex_(self) -> str:

        if len(self.expr) == 0:
            return "$0$"
        return "$" + " + ".join([expr._latex_() for expr in self.expr]) + "$"


class Block:
    """
    Represents an individual block: a set of matrix elements, given by a boolean matrix on the finite subspaces
    (`fin`) and a product of bosonic operators (`inf`). Blocks are the mask of the ACE method: the parts of the
    Hamiltonian inside them are the ones the transformation removes. A block must not contain elements that are
    diagonal in both parts. Blocks are added with `+`.

    Attributes
    ----------
    fin : ndarray
        The finite part of the block, represented as a boolean matrix. `add_structure` turns it into a SymPy
        `Matrix` of 0 and 1.

    fin_not : ndarray
        The negation of `fin`: the elements outside the block.

    inf : Expr or None
        The infinite part of the block, a product of bosonic operators, or None.

    deltas : dict
        Maps the number operator of each bosonic subspace in `inf` (``Dagger(a) * a``) to the number of bosons
        that `inf` creates in it (creation minus annihilation operators).

    subspaces : list or None
        The names of the finite subspaces if `fin` was given as an operator expression, otherwise as given.

    new_deltas : ndarray
        The deltas as an array, in the order of the bosonic subspaces of the Hamiltonian. Set by `add_structure`.

    Methods
    -------
    hermitian():
        Returns the Hermitian conjugate of the block.

    add_structure(structure):
        Adds the structure of the bosonic subspaces to the block, to compare its deltas with those of `MulGroup`.

    apply_mask(expr):
        Applies a mask to the given expression based on the block (self).
    """

    def __init__(
        self,
        fin: MutableDenseMatrix | np_ndarray | Expr | None = None,
        inf: Expr | None = None,
        deltas: dict[Expr, Any] | None = None,
        subspaces: RDBasis | str | Sequence[RDBasis | str] | None = None,
    ) -> None:
        """
        Initializes a block with a finite and an infinite part, as well as deltas.

        Parameters
        ----------
        fin : MutableDenseMatrix, ndarray, Expr or RDOperator, optional
            The finite part of the block: a matrix of 0 and 1 (or booleans) marking its elements, or an expression
            of `RDOperator` objects whose non-zero matrix elements are the block. Default is
            None: a 1x1 block, for a block with only an infinite part.

        inf : Expr, optional
            The infinite part of the block: a product of bosonic operators, such as ``a`` or
            ``Dagger(a) * b**2`` (default is None).

        deltas : dict, optional
            Maps number operators to the number of bosons the block creates, as in the `deltas` attribute
            (default is None: computed from `inf`). Ignored if `inf` is None.

        subspaces : RDBasis or list of RDBasis, optional
            The finite subspaces, in the order of the Hamiltonian's (default is None: the one the operators of `fin`
            act on). Needed if the Hamiltonian has several. Only their names are kept.

        Raises
        ------
        ValueError
            If `fin` and `inf` are both None; if `fin` has another type, acts on several subspaces without
            `subspaces` or contains bosonic operators; if the matrix has elements other than 0 and 1; if `inf` is a sum or
            has factors without bosonic operators; if the block has an element that is diagonal in both parts.
        """
        # stored as names, whether given as RDBasis objects or names: the solver compares them with its subspaces'
        # names (a matrix-built block used to keep the objects, so the comparison always failed)
        finite: list[Any] | None = as_subspaces(subspaces)
        self.subspaces: list[str] | None = (
            None if finite is None else [getattr(subspace, "name", subspace) for subspace in finite]
        )

        if fin is None and inf is None:
            raise ValueError("fin and inf cannot be both None")

        if (
            fin is not None
            and not isinstance(fin, MutableDenseMatrix)
            and not isinstance(fin, np_ndarray)
            and not isinstance(fin, Expr)
            and not isinstance(fin, RDOperator)
        ):
            raise ValueError("fin must be a MutableDenseMatrix (NumPy array) or Expr")

        if isinstance(fin, Expr) or isinstance(fin, RDOperator):
            if finite is None:
                # the operators know their subspace and its dimension; only the order of several is ambiguous
                dims = {op.subspace: op.matrix.shape[0] for op in fin.atoms(RDOperator)}
                if len(dims) != 1:
                    raise ValueError(
                        "subspaces must be provided when fin does not act on exactly one subspace: pass the Hamiltonian's, "
                        f"in the same order. fin acts on: {', '.join(sorted(dims)) or 'none'}."
                    )
                finite = [SimpleNamespace(name=name, dim=dim) for name, dim in dims.items()]
                self.subspaces = list(dims)

            terms = fin.expand().as_ordered_terms()  # Expand and get ordered terms from the expression to group
            expanded_terms = []

            for term in terms:  # Iterate over the terms to split their factors by type
                factors = term.as_ordered_factors()  # Get the factors of the term
                # Finite contains the finite operators (RDOperator) and other contains the rest of the factors.
                result_dict = {"other": [], "finite": []}
                for factor in factors:
                    if factor.has(BosonOp):
                        raise ValueError("The expression must not contain infinite parts")
                    if factor.has(RDOperator):
                        # Add the factor to the corresponding type
                        result_dict["finite"].append(factor)
                        continue
                    # Add the factor to the corresponding type
                    result_dict["other"].append(factor)

                # Keep the split factors of this term
                expanded_terms.append(result_dict)

            matrices = [get_matrix(term["finite"], finite) * Mul(*term["other"]) for term in expanded_terms]
            fin = np_array(sp_simplify(sum(matrices[1:], matrices[0]))) != 0

        if fin is None:
            fin = np_array([[1]])

        if not np_all(np_isin(fin, [0, 1, True, False])):
            raise ValueError("fin must be a MutableDenseMatrix (NumPy array) of only 0 (False) or 1 (True)")

        if inf is not None:
            inf = inf.expand()
            if isinstance(inf, Add):
                raise ValueError("inf must be a Mul")

            if not np_all(np_vectorize(lambda x: x.expand().has(BosonOp))(inf.as_ordered_factors())):
                raise ValueError("inf must be a Mul of only BosonOp")

        self.fin = np_array(fin, dtype=bool)
        self.fin_not = np_logical_not(self.fin)
        self.inf = inf

        self.deltas: dict[Any, Any] = {}
        # Without an infinite part there are no bosonic shifts; otherwise use the given `deltas`, or compute them.
        if inf is not None and deltas is not None:
            self.deltas = deltas
        elif inf is not None:
            # Iterate over the factors in the infinite part (`inf`), which are bosonic operators.
            for i, n in enumerate(inf.as_ordered_factors()):
                # Assume the factor is a bosonic operator.
                a_op: Any = n
                # Initialize the exponent to 1.
                a_exp = 1
                # If the factor is a power, extract the base and exponent.
                if isinstance(n, Pow):
                    # Update the operator.
                    a_op = n.base
                    # Update the exponent.
                    a_exp = n.exp
                # Compute the number operator based on the bosonic operator.
                n_op = Dagger(a_op) * a_op if a_op.is_annihilation else a_op * Dagger(a_op)
                # Update the delta value based on the number operator and exponent.
                self.deltas[n_op] = self.deltas.get(n_op, 0) + (-1) ** a_op.is_annihilation * a_exp

        # Check if the block contains a fully diagonal component.
        if self.has_diagonal():
            raise ValueError(
                "This block contains a fully diagonal component. It should be a Block with only off-diagonal elements."
            )

    def hermitian(self) -> Block:
        """
        Returns the Hermitian conjugate of the block.

        Returns
        -------
        Block
            A new `Block` object representing the Hermitian conjugate.
        """
        if self.inf is None:
            return Block(self.fin.T, subspaces=self.subspaces)
        return Block(self.fin.T, Dagger(self.inf), subspaces=self.subspaces)

    def has_diagonal(self) -> bool:
        """
        Checks whether the block contains a fully diagonal component: a True element on the diagonal of `fin`,
        with no net change of bosons in any subspace (all deltas zero, or no infinite part).

        Returns
        -------
        bool
            True if the block contains a fully diagonal component, otherwise False.
        """
        inf_diagonal = np_all(list(self.deltas.values()) == np_zeros(len(self.deltas.values())))
        fin_diagonal = np_sum(self.fin.diagonal()) != 0

        return bool(inf_diagonal and fin_diagonal)

    def add_structure(self, structure: Mapping[Expr, int]) -> None:
        """
        Adds the structure of the bosonic subspaces to the block, so that its deltas can be compared with those
        of `MulGroup` objects. Sets `new_deltas`, and turns `fin` and `fin_not` into SymPy matrices of 0 and 1.

        Parameters
        ----------
        structure : dict
            A dictionary mapping number operators to their positions within the delta array,
            ``{Dagger(a) * a: position}``, as returned by `count_bosonic_subspaces`.
        """
        # One delta per bosonic subspace; without bosonic subspaces a single 0, like the delta of a `MulGroup`.
        self.new_deltas = np_zeros(len(structure)) if structure != {} else np_array([0])

        # Iterate over the current deltas.
        for n_op, delta in self.deltas.items():
            # Update the new deltas based on the structure.
            self.new_deltas[structure[n_op]] = delta

        # SymPy matrices of 0 and 1, for the element-wise products in `apply_mask`.
        self.fin = Matrix(self.fin * 1)
        self.fin_not = Matrix(self.fin_not * 1)

    def apply_mask(self, expr: MulGroup) -> tuple[Expression, Expression]:
        """
        Applies a mask to the given term based on the block (self): splits it, element by element of its finite
        part, into the part inside the block and the part outside. `add_structure` must have been called first.

        Parameters
        ----------
        expr : MulGroup
            The term to apply the mask to. Its deltas must match the block's (see `Blocks.apply_mask`).

        Returns
        -------
        tuple of Expression
            Two new `Expression` objects: the part of `expr` inside the block, and the part outside.
        """
        # Only called for a MulGroup whose deltas match the block's (see `Blocks.apply_mask`).
        if isinstance(expr, MulGroup):
            fin = expr.fn
            # Apply the mask to the finite part of the expression.
            fin_true = sp_elementwise(fin, self.fin)
            # Apply the mask to the negation of the finite part.
            fin_false = sp_elementwise(fin, self.fin_not)
            time_dependent = expr.is_time_dependent
            inside, outside = expr.with_fn(fin_true, time_dependent), expr.with_fn(fin_false, time_dependent)
            return Expression([inside]), Expression([outside])

    def __add__(self, other: Block | Blocks | Literal[0]) -> Block | Blocks:
        """
        Adds another block to the current block.

        Parameters
        ----------
        other : Block, Blocks or 0
            The object to add. Adding 0 returns the block unchanged.

        Returns
        -------
        Block or Blocks
            The result of the addition: a `Block` with both finite parts if the infinite parts are the same,
            otherwise a `Blocks`.

        Raises
        ------
        ValueError
            If the blocks have different subspaces, or `other` is not a `Block`, `Blocks` or 0.
        """
        if other == 0:
            return self
        if isinstance(other, Block):
            if self.subspaces != other.subspaces:
                raise ValueError("Subspaces are different")
            if other.inf == self.inf:
                return Block(self.fin + other.fin, self.inf, self.deltas, self.subspaces)
            return Blocks(np_array([self, other]), self.subspaces)
        if isinstance(other, Blocks):
            return other + self
        raise ValueError(f"Invalid type {type(other)} for addition. Must be Block or Blocks.")

    def __radd__(self, other: Block | Blocks | Literal[0]) -> Block | Blocks:
        return self.__add__(other)

    def _latex_(self) -> str:
        if self.inf is None:
            return f"{sp_latex(MutableDenseMatrix(self.fin * 1))}"
        return f"{sp_latex(MutableDenseMatrix(self.fin * 1))}  \\cdot {sp_latex(self.inf)}"

    def _repr_latex_(self) -> str:
        return f"${self._latex_()}$"

    def __mul__(self, other: object) -> NoReturn:
        raise ValueError("Block objects cannot be multiplied")


class Expression:
    """
    Represents a sum of multiplicative groups (`MulGroup`), stored in a NumPy array.

    Attributes
    ----------
    expr : ndarray
        The terms of the expression: a NumPy object array of `MulGroup` objects.

    is_time_dependent : bool
        True if any term depends on the time `t`.

    Methods
    -------
    __add__(self, other):
        Defines addition with another `Expression` or `MulGroup`.

    __sub__(self, other):
        Defines subtraction.

    __neg__(self):
        Returns the negation of the current expression.

    __mul__(self, other):
        Defines multiplication with another `Expression` or a scalar.

    __rmul__(self, other):
        Defines reverse multiplication for cases like scalar * `Expression`.

    simplify(self, return_dict=False):
        Merges the terms with the same infinite part and deltas.

    subs(self, substitutions), diff(self, theta), dagger(self):
        Apply substitutions, the time derivative and the Hermitian conjugate to every term.

    _repr_latex_(self):
        Generates a LaTeX string representation of the expression.
    """

    def __init__(self, expr: Iterable[Any] | None = None) -> None:
        """
        Parameters
        ----------
        expr : ndarray, optional
            The terms, as a NumPy object array of `MulGroup` objects; zeros are dropped. Default is an empty array.
        """
        # everything that is not a MulGroup is a zero (comparing each term with 0 took up to half of the solving time)
        groups = [] if expr is None else [group for group in expr if isinstance(group, MulGroup)]
        self.expr = np_empty(len(groups), dtype=object)
        self.expr[:] = groups
        self.is_time_dependent = any(group.is_time_dependent for group in groups)

    def __add__(self, other: Expression | Expr | float) -> Expression:
        """
        Adds another `Expression` or `MulGroup` to this one.

        Parameters
        ----------
        other : Expression, MulGroup or 0
            The object to add. Adding 0 returns the expression unchanged.

        Returns
        -------
        Expression
            A new `Expression` representing the sum. Its terms are not merged (see `simplify`).

        Raises
        ------
        ValueError
            If `other` is not an `Expression`, a `MulGroup` or 0.
        """
        if isinstance(other, Expression):
            return Expression(np_concatenate([self.expr, other.expr]))
        if isinstance(other, MulGroup):
            return Expression([*self.expr, other])
        if not other:
            return self
        raise ValueError("Invalid type for addition.")

    @overload
    def simplify(self, return_dict: Literal[False] = False, shorten: bool = True) -> Expression: ...
    @overload
    def simplify(self, return_dict: bool, shorten: bool = True) -> Expression | dict[tuple[tuple, tuple], Matrix]: ...
    def simplify(
        self, return_dict: bool = False, shorten: bool = True
    ) -> Expression | dict[tuple[tuple, tuple], Matrix]:
        """
        Simplifies the expression: merges the multiplicative groups that have the same infinite part and deltas,
        adding their `fn` matrices, and multiplies matrix elements out where that makes them shorter.

        Parameters
        ----------
        return_dict : bool, optional
            If True, returns a dictionary of simplified groups instead of an Expression object. Default is False.
        shorten : bool, optional
            If False, the groups are only merged. Default is True.

        Returns
        -------
        Expression or dict
            A simplified Expression object, or a dictionary mapping ``(tuple(inf), tuple(delta))`` to the summed
            `fn` matrix if `return_dict` is True. An empty expression always gives an empty Expression.
        """
        if len(self.expr) == 0:
            return Expression()

        # The groups with the same infinite part and deltas, to be added up.
        merged = {}
        for group in self.expr:
            merged.setdefault((tuple(group.inf), tuple(group.delta)), []).append(group)

        # Each element is added up once: adding the matrices one by one rebuilt the growing sums every time
        # (quadratic in the number of terms). The result is the same.
        result_dict = {}
        shortener = current_shortener()
        for key, groups in merged.items():
            fn = groups[0].fn
            if len(groups) > 1:
                elements = zip(*[group.fn.flat() for group in groups])
                fn = Matrix(fn.rows, fn.cols, [Add(*[e for e in element if e is not S.Zero]) for element in elements])
            result_dict[key] = fn.applyfunc(shortener.shorten) if shorten else fn

        if return_dict:
            # Return the dictionary of simplified groups.
            return result_dict

        Ns, kind = self.expr[0].Ns, type(self.expr[0])
        return Expression(
            [
                kind(fn, np_array(inf), np_array(delta), Ns, any(g.is_time_dependent for g in merged[inf, delta]))
                for (inf, delta), fn in result_dict.items()
            ]
        )

    def subs(self, substitutions: Mapping[Any, Any]) -> Expression:
        """
        Substitutes variables in the expression with given values.

        Parameters
        ----------
        substitutions : dict
            A dictionary of substitutions to apply to the expression.

        Returns
        -------
        Expression
            A new `Expression` object with the substitutions applied.
        """
        return Expression(np_vectorize(lambda x: x.subs(substitutions), otypes=[object])(self.expr))

    def __sub__(self, other: Expression | Expr | float) -> Expression:
        return self + (-other)

    def __neg__(self) -> Expression:
        return Expression(-self.expr)

    def __mul__(self, other: Expression | Expr | complex) -> Expression:
        """
        Multiplies this expression with another `Expression` or a scalar.

        Parameters
        ----------
        other : Expression or scalar
            The object to multiply with.

        Returns
        -------
        Expression
            A new `Expression` representing the product.

        Notes
        -----
        The product of two expressions has a term for each pair of terms, not merged (see `simplify`). If `other`
        is not an `Expression`, every term is multiplied by it.
        """
        if isinstance(other, Expression):
            result_expression = (self.expr[None, :] * other.expr[:, None]).flatten()
            return Expression(result_expression)
        return Expression(self.expr * other)

    def __rmul__(self, other: Expr | complex) -> Expression:
        return self.__mul__(other)

    def diff(self, theta: Symbol) -> Expression:
        """
        Differentiates the expression with respect to the given variable.

        Meant for the time `t`: an expression that does not depend on `t` gives an empty `Expression`, whatever
        `theta` is.

        Parameters
        ----------
        theta : Symbol
            The variable to differentiate with respect to.

        Returns
        -------
        Expression
            A new `Expression` representing the derivative of the current expression.
        """
        if not self.is_time_dependent:
            return Expression()
        return Expression(np_vectorize(lambda x: x.diff(theta), otypes=[object])(self.expr))

    def dagger(self) -> Expression:
        """
        Returns the Hermitian conjugate of the expression.

        Returns
        -------
        Expression
            A new `Expression` representing the Hermitian conjugate.
        """
        return Expression(np_vectorize(lambda x: x.dagger(), otypes=[object])(self.expr))

    def __str__(self) -> str:
        if len(self.expr) == 0:
            return "0"
        return " + ".join([str(expr) for expr in self.expr])

    def _repr_latex_(self) -> str:
        if len(self.expr) == 0:
            return "$0$"
        return "$" + " + ".join([sp_latex(expr) for expr in self.expr]) + "$"


class MulGroup(Expr):
    """
    Represents a multiplicative group: one term of an `Expression`, a matrix of functions of number operators (the
    finite part) times a product of bosonic operators for each bosonic subspace (the infinite part).

    Attributes
    ----------
    fn : Matrix
        The matrix of functions of number operators associated with the group.

    inf : ndarray[Mul[BosonOp]]
        The multiplicative bosonic operator for each bosonic subspace (1 where there is none).

    delta : ndarray[int]
        The shift or offset from the diagonal of each bosonic subspace: the number of bosons the group creates.

    Ns : ndarray
        The number operators of the bosonic subspaces, in the same order.

    is_time_dependent : bool
        True if `fn` depends on the time `t`.

    Methods
    -------
    __neg__(self):
        Returns the negation of the group.

    __add__(self, other):
        Adds another `MulGroup` or `Expression` to the current group.

    __sub__(self, other):
        Subtracts another `MulGroup` or `Expression`.

    __mul__(self, other):
        Defines multiplication with another `MulGroup` or `Expression`.

    __rmul__(self, other):
        Defines reverse multiplication for the group.

    diff(self, theta), dagger(self), subs(self, substitutions):
        Return the time derivative, the Hermitian conjugate and substitutions of the group.

    is_diagonal(self), is_t_periodic(self):
        Check whether the group is diagonal, and whether its time dependence is periodic.

    _sympystr(self, printer):
        Returns a string representation of the group.

    _latex(self, printer):
        Returns a LaTeX representation of the group.
    """

    args: tuple[Any, ...]
    is_number = False  # sympy would ask the matrix, which doesn't know (it broke f-strings)
    is_time_dependent: bool
    _fn_has_bosons: bool | None

    @property
    def fn(self) -> Matrix:
        """
        Returns the matrix of functions of number operators associated with the group.

        Returns
        -------
        Matrix
            The matrix of functions of number operators associated with the group.
        """
        return self.args[0]

    @property
    def inf(self) -> np_ndarray:
        """
        Returns the multiplicative bosonic operator for each bosonic subspace of the group.

        Returns
        -------
        ndarray[Mul[BosonOp]]
            The multiplicative bosonic operator for each bosonic subspace (1 where there is none).
        """
        return self.args[1]

    @property
    def delta(self) -> np_ndarray:
        """
        Returns the shift or offset from the diagonal of each bosonic subspace.

        Returns
        -------
        ndarray[int]
            The delta values representing the shift or offset from the diagonal (bosons created).
        """
        return self.args[2]

    @property
    def Ns(self) -> np_ndarray:
        """
        Returns the array representing the number operators for each bosonic subspace.

        Returns
        -------
        ndarray
            The number operator (``Dagger(a) * a``) of each bosonic subspace.
        """
        return self.args[3]

    def __new__(
        cls,
        fn: Matrix | Expr | complex,
        inf: np_ndarray | list[Any] = [1],
        delta: np_ndarray | list[Any] = [0],
        Ns: np_ndarray | None = None,
        time_dependent: bool | None = None,
    ) -> Any:
        """
        Parameters
        ----------
        fn : Matrix or Expr
            The matrix of functions of number operators associated with the group. Anything other than a
            `MutableDenseMatrix` is wrapped in a 1x1 matrix.
        inf : ndarray, optional
            The multiplicative bosonic operator for each bosonic subspace (1 where there is none). Default is [1].
        delta : ndarray, optional
            The shift or offset from the diagonal of each bosonic subspace. Default is [0].
        Ns : ndarray, optional
            A NumPy array representing the number operators for each bosonic subspace. Default is an empty one.
        time_dependent : bool, optional
            False if `fn` is known not to contain the time `t`, such as a product of groups without it. Default is
            None: `fn` is searched for it (which took up to half of the solving time when done for every group).

        Returns
        -------
        MulGroup or Zero
            A new `MulGroup` object, or ``S.Zero`` if `fn` or `inf` is zero or empty.
        """
        # (looping is faster than np_any, which first turns the matrix into an array)
        elements: Any = fn if isinstance(fn, MutableDenseMatrix) else [fn]
        if not any(map(bool, elements)) or not any(map(bool, inf)):
            return S.Zero
        if not isinstance(fn, MutableDenseMatrix):
            fn = MutableDenseMatrix([fn])
        inf = np_array(inf, dtype=object) if isinstance(inf, list) else inf
        delta = np_array(delta) if isinstance(delta, list) else delta
        Ns = np_empty(0, dtype=object) if Ns is None else Ns
        obj = Expr.__new__(cls, fn, inf, delta, Ns)  # ty: ignore[invalid-argument-type]  (arrays as arguments)
        obj.is_time_dependent = time_dependent is not False and contains(fn, frozenset([t]))
        obj._fn_has_bosons = None

        return obj

    @property
    def fn_has_bosons(self) -> bool:
        """Whether `fn` contains number operators, looked up once."""
        if self._fn_has_bosons is None:
            self._fn_has_bosons = self.fn.has(BosonOp)
        return self._fn_has_bosons

    def with_fn(self, fn: Matrix, time_dependent: bool | None = None) -> Any:
        """Returns the same operators with another matrix (0 if it is zero)."""
        return type(self)(fn, self.inf, self.delta, self.Ns, time_dependent)

    def __neg__(self) -> Any:
        return self.with_fn(-self.fn, self.is_time_dependent)

    def __add__(self, other: Any) -> Any:
        """
        Adds another `MulGroup` or `Expression` to the current group.

        Parameters
        ----------
        other : MulGroup or Expression
            The object to add.

        Returns
        -------
        MulGroup or Expression
            A new `MulGroup` with both `fn` matrices added if `other` is a `MulGroup` with the same infinite part,
            otherwise an `Expression` with both terms.
        """
        if isinstance(other, MulGroup) and np_all(other.inf == self.inf):
            return self.with_fn(self.fn + other.fn, self.is_time_dependent or other.is_time_dependent)
        if isinstance(other, Expression):
            # Other is a numpy array of MulGroups -> Expression
            return other + self
        return Expression(np_array([self, other], dtype=object))

    def __sub__(self, other: Any) -> Any:
        return self + (-other)

    def __mul__(self, other: Any) -> Any:
        """
        Multiplies this group with another `MulGroup`, an `Expression` or a scalar.

        Parameters
        ----------
        other : MulGroup, Expression, or scalar
            The object to multiply with.

        Returns
        -------
        MulGroup or Expression
            A new `MulGroup` or `Expression` representing the product.

        Notes
        -----
        For two groups, the bosonic operators of this group move past the functions of number operators of
        `other`, which shifts their number operators by this group's `delta` (``N -> N - delta``). If `other`
        is neither a `MulGroup` nor an `Expression`, it is treated as a scalar and multiplied accordingly.
        """
        if isinstance(other, MulGroup):
            # Multiply the infinite parts of the groups.
            mul_inf = self.inf * other.inf
            # Create a dictionary for replacing the number operators with the shifted values.
            if other.fn_has_bosons:
                subs_dict = dict(zip(self.Ns, nsimplify(self.Ns - self.delta)))
                mul_fn = self.fn * other.fn.subs(subs_dict)
            else:
                mul_fn = self.fn * other.fn
            time_dependent = self.is_time_dependent or other.is_time_dependent
            return MulGroup(mul_fn, mul_inf, self.delta + other.delta, self.Ns, time_dependent)
        if isinstance(other, Expression):
            # term by term: `self * other.expr` would take the whole array for a scalar factor
            return Expression(np_array([self * term for term in other.expr], dtype=object))
        time_dependent = self.is_time_dependent or None if has_time(other) else self.is_time_dependent
        return self.with_fn(self.fn * other, time_dependent)

    def __rmul__(self, other: Any) -> Any:
        return self.__mul__(other)

    def diff(self, theta: Symbol) -> Any:
        """
        Differentiates the group with respect to the given variable.

        Meant for the time `t`: a group that does not depend on `t` gives zero, whatever `theta` is.

        Parameters
        ----------
        theta : Symbol
            The variable to differentiate with respect to.

        Returns
        -------
        MulGroup or Zero
            A new `MulGroup` representing the derivative of the current group, or ``S.Zero``.
        """
        if not self.is_time_dependent:
            return S.Zero
        return self.with_fn(derivative(self.fn, theta))

    def dagger(self) -> Any:
        """
        Returns the Hermitian conjugate of the group.

        The bosonic operators end up on the left of `fn`, so moving them back shifts its number operators.

        Returns
        -------
        MulGroup
            A new `MulGroup` representing the Hermitian conjugate.
        """
        # sympify: Dagger leaves a Python int unevaluated (Dagger(1)), which then counts as an operator of its own
        new_inf = np_vectorize(lambda x: Dagger(sympify(x)), otypes=[object])(self.inf)
        new_delta = -self.delta
        if self.fn_has_bosons:
            subs_dict = dict(zip(self.Ns, nsimplify(self.Ns - new_delta)))
            new_fn = self.fn.T.applyfunc(Dagger).subs(subs_dict)
        else:
            new_fn = self.fn.T.applyfunc(Dagger)

        return MulGroup(new_fn, new_inf, new_delta, self.Ns, self.is_time_dependent)

    def subs(self, substitutions: Mapping[Any, Any]) -> Any:  # ty: ignore[incompatible-method-override]
        """
        Substitutes variables in the group with given values.

        Parameters
        ----------
        substitutions : dict
            A dictionary of substitutions to apply to the group.

        Returns
        -------
        MulGroup
            A new `MulGroup` object with the substitutions applied.
        """
        return self.with_fn(substitute(self.fn, substitutions))

    def is_diagonal(self) -> bool:
        """
        Checks whether the group is diagonal: it creates no bosons in any subspace (all deltas are zero) and `fn`
        has no off-diagonal elements.

        Returns
        -------
        bool
            True if the group is diagonal: no boson shift and no off-diagonal elements in `fn`.
        """
        if np_any(self.delta):
            return False
        m, n = self.fn.shape
        diag_part_of_fn = sp_diag(*self.fn.diagonal())  # diagonal part of fn
        if cancel(diag_part_of_fn - self.fn) == sp_zeros(m, n):  # if fn contains nothing else but diagonal
            return True
        return False

    def is_t_periodic(self) -> bool:
        """
        Checks if the MulGroup contains the symbol `t` inside a ``cos``, ``sin`` or ``exp(I * ...)`` function,
        that is, whether its time dependence is periodic.

        The functions in the elements of `fn` that contain `t` are checked in turn, and the first that decides
        gives the result: a ``cos`` or ``sin`` whose argument contains `t` gives True; an ``exp`` gives False if a
        term of its argument contains `t` without the factor ``I``, otherwise True. Other occurrences of `t`
        (such as ``t * cos(t)``) are not checked.

        Returns
        -------
        bool
            True if the group does not depend on `t` or such an occurrence exists, False otherwise.
        """
        if not self.is_time_dependent:  # if not time dependent
            return True  # then time constant

        for element in self.fn:  # Iterate over all elements in the matrix
            if not element.has(t):  # if t was not found in this element
                continue  # go to next element
            # Extract all function calls from the expression
            funcs = element.atoms(sp_Function)
            for func in funcs:
                if isinstance(func, (sp_cos, sp_sin)):  # if the function is one of sp.cos, sp.sin
                    args_factors_of_terms = [
                        term.as_ordered_factors() for term in func.args[0].as_ordered_terms() if term.has(t)
                    ]
                    if len(args_factors_of_terms) != 0:  #  if "t" is present as an argument
                        return True
                if isinstance(func, sp_exp):
                    args_factors_of_terms = [
                        term.as_ordered_factors() for term in func.args[0].as_ordered_terms() if term.has(t)
                    ]
                    for term_decomposed_in_factors in args_factors_of_terms:
                        if I not in term_decomposed_in_factors:
                            return False
                    return True

        return False

    def _sympystr(self, printer: Any) -> str:
        return f"{self.fn} * {Mul(*self.inf)}"

    def _latex(self, printer: Any) -> str:
        return f"{printer._print(self.fn)}  \\cdot {printer._print(Mul(*self.inf))}"


class RDOperator(Operator):
    """
    Represents a quantum operator on a finite subspace, with a matrix and associated subspace.

    Attributes
    ----------
    name : Symbol
        The name of the operator.

    matrix : Matrix
        The matrix representation of the operator.

    subspace : str
        The name of the subspace in which the operator acts.

    is_identity : bool
        True if the matrix is the identity. Only set once `matrix` has been read.

    Methods
    -------
    _sympystr(self, printer):
        Returns a string representation of the operator.

    _latex(self, printer):
        Returns a LaTeX representation of the operator.
    """

    args: tuple[Any, ...]
    is_identity: bool

    @property
    def name(self) -> Symbol:
        """
        Returns the name of the operator.

        Returns
        -------
        Symbol
            The name of the operator.
        """
        return self.args[0]

    @property
    def matrix(self) -> Matrix:
        """
        Returns the matrix representation of the operator, and sets `is_identity`.

        Returns
        -------
        Matrix
            The square matrix of the operator.
        """
        # The matrix is stored flattened in the arguments; reshape it to a square matrix.
        M = Matrix(self.args[1])
        dim = int(sp_sqrt(M.shape[0]))
        M = M.reshape(dim, dim)
        self.is_identity = M == eye(dim)
        return M

    @property
    def subspace(self) -> str:
        """
        Returns the name of the subspace in which the operator acts.

        Returns
        -------
        str
            The name of the subspace.
        """
        return str(self.args[2])

    def __new__(cls, name: str | Symbol, matrix: MatrixBase | Basic, subspace: str | Basic) -> RDOperator:
        """
        Creates a new instance of the `RDOperator` class.

        Parameters
        ----------
        name : str or Symbol
            The name of the operator.
        matrix : Matrix
            The matrix representation of the operator (square).
        subspace : str
            The name of the subspace in which the operator acts (converted with `str`).

        Returns
        -------
        RDOperator
            A new `RDOperator` instance.
        """
        return Operator.__new__(cls, name, sympify(matrix), str(subspace))

    def _sympystr(self, printer: Any, *args: Any) -> str:
        return printer._print(self.name)

    def _latex(self, printer: Any, *args: Any) -> str:
        return printer._print(self.name)


class RDBasis:
    """
    Represents a basis of quantum operators on a finite subspace: the identity and the generalized Gell-Mann
    matrices, or, in projector form, the matrix units ``|i><j|``.

    Attributes
    ----------
    name : str
        The name of the basis (and of its subspace).

    dim : int
        The dimension of the subspace. The basis has ``dim**2`` elements.

    basis : ndarray
        The array of `RDOperator` objects representing the basis.

    basis_matrices : ndarray
        The array of matrix representations of the basis elements.

    basis_lin_alg_norm : ndarray or int
        The normalization factor of each basis element B, ``tr(B^dagger B)``, used to project onto the basis
        (`dim` if the basis has a single element).

    Methods
    -------
    get_projector_matrices(self):
        Returns the matrix units ``|i><j|`` of the subspace.

    get_gell_mann(self):
        Generates Gell-Mann matrices to form the basis.

    project(self, to_be_projected):
        Projects a given matrix onto the basis.
    """

    def __init__(self, name: str, dim: int | None = None, projector_form: bool = False) -> None:
        """
        Parameters
        ----------
        name : str
            The name of the basis. Its elements are named ``{name}_0`` to ``{name}_{dim**2 - 1}``.
        dim : int
            The dimension of the subspace. Must be given.
        projector_form : bool, optional
            If True, the basis elements are the matrix units ``|i><j|`` (element ``i * dim + j``) instead of the
            identity and the generalized Gell-Mann matrices. Default is False.

        Raises
        ------
        ValueError
            If `dim` is not given.
        """
        self.name = name
        self.__projector_form = projector_form
        names = None

        if dim is None:
            raise ValueError("Dimension must be provided.")

        self.dim = dim
        projector_matrices = self.get_projector_matrices()
        matrix_basis = self.get_gell_mann() if not projector_form else projector_matrices

        names = [f"{name}_{i}" for i in range(dim**2)] if names is None else names

        self.basis = np_array(
            [RDOperator(names[i], mat, subspace=name) for i, mat in enumerate(matrix_basis)], dtype=object
        )
        self.basis_matrices = np_array([basis.matrix for basis in self.basis], dtype=object)
        if len(self.basis) == 1:
            self.basis_lin_alg_norm = dim
        else:
            self.basis_lin_alg_norm = np_vectorize(lambda op: nsimplify((op.matrix.T.conjugate() @ op.matrix).trace()))(
                self.basis
            )

        self.__elements_projected = np_array(
            [[self._project(projector_matrices[i * self.dim + j]) for j in range(self.dim)] for i in range(self.dim)],
            dtype=object,
        )

    @property
    def basis_ling_alg_norm(self) -> Any:
        """The old spelling of `basis_lin_alg_norm`, still accepted with a ``FutureWarning``."""
        warn_renamed("basis_ling_alg_norm", "basis_lin_alg_norm")
        return self.basis_lin_alg_norm

    def __repr__(self) -> str:
        return f"RDBasis({self.name!r}, dim={self.dim})"

    def _repr_html_(self) -> str:
        """What a notebook shows: the operators and their matrices."""
        from sympt.display import basis_html  # it needs this module

        return basis_html(self)

    def get_projector_matrices(self) -> list[Matrix]:
        """
        Returns the projector matrices for the basis: the matrix units ``|i><j|``, with a single 1 in row i and
        column j.

        Returns
        -------
        list[Matrix]
            The ``dim**2`` matrix units, in the order (0, 0), (0, 1), ..., (dim - 1, dim - 1).
        """
        matrices = []
        for i in range(self.dim):
            for j in range(self.dim):
                mat = sp_zeros(self.dim, self.dim)
                mat[i, j] = 1
                matrices.append(mat)
        return matrices

    def get_gell_mann(self) -> list[Matrix]:
        """
        Generates the Gell-Mann matrices used in the basis.

        Returns
        -------
        list[Matrix]
            The identity, then a symmetric and an antisymmetric matrix for each pair i < j, then the ``dim - 1``
            diagonal matrices. For ``dim = 2``, the identity and the Pauli matrices.
        """
        matrices = [eye(self.dim)]

        # The off-diagonal Gell-Mann matrices
        for i in range(self.dim):
            for j in range(i + 1, self.dim):
                # Symmetric Gell-Mann matrices
                symm = sp_zeros(self.dim, self.dim)
                symm[i, j] = 1
                symm[j, i] = 1
                matrices.append(symm)

                # Anti-symmetric Gell-Mann matrices
                asymm = sp_zeros(self.dim, self.dim)
                asymm[i, j] = -I
                asymm[j, i] = I
                matrices.append(asymm)

        # Diagonal Gell-Mann matrices, normalized like the others: tr(lambda^2) = 2
        for k in range(1, self.dim):
            diag = sp_zeros(self.dim, self.dim)
            for i in range(k):
                diag[i, i] = 1
            diag[k, k] = -k
            diag = diag * sqrt(Rational(2, (k * (k + 1))))
            matrices.append(diag)

        return matrices

    def _project(self, to_be_projected: MatrixBase) -> Expr | int:
        """
        Projects a given matrix onto the basis.

        Parameters
        ----------
        to_be_projected : Matrix
            The ``dim x dim`` matrix to be projected onto the basis.

        Returns
        -------
        Expr or int
            A symbolic expression representing the projection: the basis elements weighted by their
            coefficients. Outside projector form, the identity matrix gives 1.

        Raises
        ------
        ValueError
            If the matrix to be projected has incorrect dimensions.
        """
        if to_be_projected.shape != (self.dim, self.dim):
            raise ValueError("Matrix to be projected has wrong shape.")

        # Compute the coefficients of the input matrix in terms of the basis elements.
        basis_coeffs = np_vectorize(cancel)(
            np_trace([matrix.T.conjugate() @ to_be_projected for matrix in self.basis_matrices], axis1=1, axis2=2)
        )
        # Normalize the coefficients using the `basis_lin_alg_norm`.
        basis_coeffs /= self.basis_lin_alg_norm

        # If the first coefficient equals 1 and all other coefficients are zero, the matrix is the identity:
        # return 1, so that it doesn't show up as an operator in products.
        if not self.__projector_form and basis_coeffs[0] == 1 and all(basis_coeffs[1:] == 0):
            return 1
        return basis_coeffs.dot(self.basis)

    def project(self, to_be_projected: MatrixBase) -> Expr:
        """
        Projects a given matrix onto the basis.

        Parameters
        ----------
        to_be_projected : Matrix
            The ``dim x dim`` matrix to be projected onto the basis.

        Returns
        -------
        Expr
            A symbolic expression representing the projection: the sum of the matrix elements times the
            projections of the matrix units, computed when the basis was created.

        Raises
        ------
        ValueError
            If the matrix is not ``dim x dim``.
        """
        coeffs = np_array(to_be_projected, dtype=object)
        if coeffs.shape != (self.dim, self.dim):
            raise ValueError(f"Matrix to be projected has wrong shape {coeffs.shape}: expected {(self.dim, self.dim)}.")
        return np_sum(coeffs * self.__elements_projected)


class RDCompositeBasis:
    """
    Represents a composite basis formed from multiple `RDBasis` objects.

    Attributes
    ----------
    bases : list of RDBasis
        A list of `RDBasis` objects forming the composite basis.

    dim : int
        The total dimension of the composite space: the product of the dimensions of the bases.

    basis : ndarray
        The array of symbolic composite basis elements: products of elements of the bases, without the
        identities (1 if all are identities).

    basis_matrices : ndarray
        The array of matrix representations for the composite basis elements.

    basis_lin_alg_norm : ndarray or int
        The normalization factor of each composite basis element B, ``tr(B^dagger B)`` (`dim` if there is a
        single element).

    Methods
    -------
    project(self, to_be_projected):
        Projects a given matrix onto the composite basis.

    Notes
    -----
    The composite basis is formed by taking the Kronecker product of the
    individual basis matrices and creating symbolic basis elements as
    products of the basis elements of the constituent `RDBasis` objects.

    The normalization factor for the composite basis is computed based on
    the trace of the matrix representation of the basis elements.
    """

    def __init__(self, bases: Sequence[RDBasis]) -> None:
        """
        Initializes the RDCompositeBasis with a list of RDBasis objects.

        Parameters
        ----------
        bases : list[RDBasis]
            A list of `RDBasis` objects to form the composite basis. The total
            dimension is calculated as the product of the dimensions of each
            `RDBasis` object in the list.
        """
        self.bases = bases
        self.dim = prod(basis.dim for basis in bases)
        self.basis = []

        self.basis_matrices = []
        # Iterate over the Cartesian product of the basis elements.
        for p in product(*[basis.basis for basis in bases]):
            # Create the symbolic composite basis elements, leaving out the identities so that they don't show up
            # in the results. `is_identity` is set when the element's matrix is read (in `RDBasis.__init__`).
            self.basis.append(Mul(*[1 if p_.is_identity else p_ for p_ in p]))
            # Create the matrix representations of the composite basis elements.
            self.basis_matrices.append(kronecker_product(*[basis.matrix for basis in p]))

        # Convert the basis to a NumPy array.
        self.basis = np_array(self.basis)
        # Convert the basis matrices to a NumPy array.
        self.basis_matrices = np_array(self.basis_matrices, dtype=object)

        if len(self.basis) == 1:
            self.basis_lin_alg_norm = self.dim
        else:
            # Compute the normalization factor based on the trace of the matrix representation of the basis elements.
            self.basis_lin_alg_norm = np_array(
                [nsimplify((matrix.T.conjugate() @ matrix).trace()) for matrix in self.basis_matrices]
            )

        self.__elements_projected = []
        for i in range(self.dim):
            for j in range(self.dim):
                mat = sp_zeros(self.dim, self.dim)
                mat[i, j] = 1
                self.__elements_projected.append(self._project(mat))
        self.__elements_projected = np_array(self.__elements_projected, dtype=object).reshape(self.dim, self.dim)

    def __repr__(self) -> str:
        return f"RDCompositeBasis({self.bases!r})"

    @property
    def basis_ling_alg_norm(self) -> Any:
        """The old spelling of `basis_lin_alg_norm`, still accepted with a ``FutureWarning``."""
        warn_renamed("basis_ling_alg_norm", "basis_lin_alg_norm")
        return self.basis_lin_alg_norm

    def _project(self, to_be_projected: MatrixBase) -> Expr:
        """
        Projects a given matrix onto the composite basis.

        Parameters
        ----------
        to_be_projected : Matrix
            The matrix to be projected onto the composite basis. It should be compatible
            with the dimensions of the composite basis.

        Returns
        -------
        Expr
            The projected representation of the input matrix in the composite basis: the expanded result of the
            basis coefficients dot product with the composite basis.

        Notes
        -----
        The projection is performed by computing the coefficients of the input matrix
        in terms of the composite basis elements, normalizing the coefficients using
        the `basis_lin_alg_norm`.
        """
        # Compute the coefficients of the input matrix in terms of the composite basis elements.
        basis_coeffs = np_vectorize(cancel)(
            np_trace(
                [matrix.T.conjugate() @ to_be_projected for matrix in self.basis_matrices],
                axis1=1,
                axis2=2,
            )
        )

        # Normalize the coefficients using the `basis_lin_alg_norm`.
        basis_coeffs /= self.basis_lin_alg_norm

        return basis_coeffs.dot(self.basis).expand()

    def project(self, to_be_projected: MatrixBase) -> Expr:
        """
        Projects a given matrix onto the composite basis.

        Parameters
        ----------
        to_be_projected : Matrix
            The ``dim x dim`` matrix to be projected onto the composite basis.

        Returns
        -------
        Expr
            A symbolic expression representing the projection (expanded).

        Raises
        ------
        ValueError
            If the matrix is not ``dim x dim``.
        """
        coeffs = np_array(to_be_projected, dtype=object)
        if coeffs.shape != (self.dim, self.dim):
            raise ValueError(f"Matrix to be projected has wrong shape {coeffs.shape}: expected {(self.dim, self.dim)}.")
        return np_sum(coeffs * self.__elements_projected).expand()


class RDSymbol(Symbol):
    """
    A SymPy symbol with a perturbative order.

    The order is part of the symbol, like its assumptions: symbols with the same name but
    different orders (or assumptions) are different symbols, and the same name, assumptions
    and order always give the same symbol.

    Parameters
    ----------
    name : str
        The symbol's name. ``t`` and ``hbar`` are reserved: import them from SymPT.
    order : int, float or Rational, optional
        The perturbative order of the symbol (default 0, unperturbed). Must be real.
    overwrite : bool, optional
        Allows a reserved name (default False); SymPT uses it to create ``t`` and ``hbar``.
    **assumptions
        SymPy assumptions, such as ``real=True`` or ``positive=True``.

    Attributes
    ----------
    order : int, float or Rational
        The perturbative order of the symbol.

    Raises
    ------
    ValueError
        If the name is reserved, or the order is complex.
    """

    # The order is part of the symbol, like its assumptions: RDSymbol("g", order=1) and
    # RDSymbol("g", order=2) are two different symbols. (SymPy keeps one object per name and
    # assumptions; with the order only set on that object, a second RDSymbol("g", ...) changed
    # the order of the first one and of every expression already using it.)
    __slots__ = ("_order",)

    @property
    def order(self) -> int | float | Rational:
        return self._order

    def __new__(
        cls, name: str, order: int | float | Rational = 0, overwrite: bool = False, **assumptions: bool | None
    ) -> RDSymbol:
        if name in global_variables and not overwrite:
            raise ValueError(f'{name} is a reserved name. Import "{name}" from SymPT instead.')
        if isinstance(order, complex):
            raise ValueError("Order must be real.")
        cls._sanitize(assumptions, cls)
        return RDSymbol._new_cached(cls, name, order, **assumptions)

    @staticmethod
    @cacheit
    def _new_cached(
        cls: type[RDSymbol], name: str, order: int | float | Rational, **assumptions: bool | None
    ) -> RDSymbol:
        # one object per name, assumptions and order, as SymPy does for name and assumptions
        obj = Symbol.__xnew__(cls, name, **assumptions)
        obj._order = order
        return obj

    def __getnewargs_ex__(self) -> tuple[tuple, dict[str, Any]]:
        # copies and pickles keep the order (overwrite: t and hbar are reserved names)
        return ((self.name, self._order, True), self._assumptions_orig)

    def _hashable_content(self) -> tuple:
        return super()._hashable_content() + (self._order,)


def has_time(factor: Any) -> bool:
    """Whether a scalar factor contains the time `t`."""
    return isinstance(factor, Basic) and factor.has(t)


def derivative(fn: Matrix, x: Symbol) -> Matrix:
    """
    ``fn.diff(x)``, about 20 times faster for the solver's nested sums and products.

    The same parts occur many times in them: each is differentiated once. The rules for sums, products, powers
    and exponentials are written out, in the form that sympy gives them; anything else is left to sympy.

    Parameters
    ----------
    fn : Matrix
        The matrix.
    x : Symbol
        The variable to differentiate with respect to.

    Returns
    -------
    Matrix
        The derivative of each element.
    """
    known: dict[Any, Any] = {x: S.One}

    def diff(e: Any) -> Any:
        if e in known:
            return known[e]
        if not e.args:
            result = S.Zero
        elif isinstance(e, Add):
            result = Add(*[diff(arg) for arg in e.args])
        elif isinstance(e, Mul):
            parts = [(i, diff(arg)) for i, arg in enumerate(e.args)]
            result = Add(*[Mul(*e.args[:i], part, *e.args[i + 1 :]) for i, part in parts if part != 0])
        elif isinstance(e, sp_exp):
            result = diff(e.args[0]) * e
        elif isinstance(e, Pow) and not e.exp.has(x):
            result = e * (diff(e.base) * e.exp / e.base)
        else:
            result = e.diff(x) if e.has(x) else S.Zero
        known[e] = result
        return result

    return fn.applyfunc(diff)


def substitute(expr: Any, substitutions: Mapping[Any, Any]) -> Any:
    """
    ``expr.subs(substitutions)``, in one pass where that gives the same result: when every key is a symbol and every
    value a number (such as `EffectiveFrame`'s `symbol_values`), ``xreplace`` replaces them all at once, while
    ``subs`` goes over the whole expression once per key.

    Parameters
    ----------
    expr : Expr or Matrix
        The expression.
    substitutions : dict
        The substitutions.

    Returns
    -------
    Expr or Matrix
        The expression with the substitutions applied.
    """
    substitutions = {sympify(k): sympify(v) for k, v in substitutions.items()}
    if all(isinstance(k, Symbol) for k in substitutions) and all(v.is_number for v in substitutions.values()):
        return expr.xreplace(substitutions)
    return expr.subs(substitutions)


def get_matrix(term_finite: Iterable[Any], subspaces: Iterable[RDBasis]) -> Matrix:
    """
    Builds the matrix of a product of finite operators on the full finite space.

    Parameters
    ----------
    term_finite : list
        The `RDOperator` factors of a term (or powers of them), in the order of the product.
    subspaces : list of RDBasis
        The finite subspaces, in the order of the Kronecker product.

    Returns
    -------
    Matrix
        The Kronecker product, over the subspaces, of the product of the term's operators acting in each subspace
        (the identity for a subspace without any).

    Raises
    ------
    KeyError
        If an operator acts in a subspace that is not in `subspaces`.
    """
    # Create a dictionary with the subspaces as keys and the identity matrix as values
    finite_operators = {subspace.name: eye(subspace.dim) for subspace in subspaces}

    for operator in term_finite:
        exponent = 1
        if isinstance(operator, Pow):
            exponent = operator.exp
            operator = operator.base
        # Get the subspace of the operator
        subspace = operator.subspace
        # Multiply the operator matrix into the corresponding subspace, keeping the order of the product
        finite_operators[subspace] *= operator.matrix**exponent

    # Create the finite matrix by taking the kronecker product of the finite operators
    return Matrix(kronecker_product(*finite_operators.values()))


hbar = RDSymbol("hbar", order=0, positive=True, real=True, overwrite=True)
t = RDSymbol("t", order=0, real=True, overwrite=True)
