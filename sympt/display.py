"""What a frame looks like in a notebook: HTML that can be folded, with formulas in MathML. It works without JavaScript."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from html import escape
from operator import add
from typing import Any

from latex2mathml.converter import convert
from sympy import (
    Expr,
    Float,
    Integer,
    Matrix,
    Mul,
    Rational,
    S,
    Symbol,
    cos,
    factor,
    latex,
    simplify,
    sympify,
)
from sympy.physics.quantum.boson import BosonOp

from sympt.classes import RDBasis, RDOperator, t
from sympt.input_checks import STRONG
from sympt.shorten import Shortener

# Formulas with more parts than this are folded, and larger matrices are not shown.
LONG, LARGE = 120, 8
ROWS = 12

# A formula with more terms than this is folded: the table below it says the same.
TERMS = 8

NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}

STYLE = """<style>
.sympt{--line:rgba(128,128,128,.3);--soft:var(--jp-content-font-color2,#808080);--accent:#2f86e6;font-size:13px;
line-height:1.5;max-width:960px;color:inherit;display:block!important}
.sympt-plain{display:none}
.sympt table{border-collapse:collapse;margin:4px 0;font-size:13px;width:100%;table-layout:auto}
.sympt tr,.sympt tr:nth-child(n),.sympt tr:hover{background:none!important}
.sympt th,.sympt td{text-align:left!important;border:0;border-bottom:1px solid var(--line);padding:6px 14px 6px 0;
vertical-align:middle;background:none;max-width:none;white-space:normal}
.sympt th{font-weight:600;color:var(--soft);white-space:nowrap}
.sympt td .soft{display:block;min-width:11em}
.sympt math{font-size:1.15em}
.sympt mtable{border-left:1px solid;border-right:1px solid;border-radius:9px;padding:0 5px}
.sympt .soft{color:var(--soft);font-weight:400}
.sympt .sum{line-height:2.8;padding:2px 0 6px}
.sympt .wide{overflow-x:auto}
.sympt>details{border-top:1px solid var(--line);padding:5px 0}
.sympt>details:last-of-type{border-bottom:1px solid var(--line)}
.sympt summary{cursor:pointer;padding:2px 0}
.sympt summary:hover{color:var(--accent)}
.sympt .note{float:right;color:var(--soft)}
.sympt .body{padding:4px 0 6px 18px}
</style>"""


def page(content: str, plain: str) -> str:
    """
    Returns HTML with its style, and a plain version that only appears where the style is removed.

    JupyterLab removes styles and MathML from the outputs of notebooks that it doesn't trust, such as those of others.
    What is left of the formulas would be wrong: a fraction becomes a product.
    """
    return (
        f'{STYLE}<div class="sympt-plain">{escape(plain)}</div><div class="sympt" style="display:none">{content}</div>'
    )


def math(expr: Any) -> str:
    """Returns a formula as MathML, with four digits for floats."""
    expr = sympify(expr)
    numbers = {number: Integer(number) if number == int(number) else Float(number, 4) for number in expr.atoms(Float)}
    formula = convert(latex(expr.xreplace(numbers), mat_delim=""))
    # large fractions, also in matrices, whose brackets are lines from the style
    return formula.replace("<math ", '<math displaystyle="true" ').replace("<mtable>", '<mtable displaystyle="true">')


@dataclass(frozen=True)
class Term:
    """An operator of a Hamiltonian: of the finite subspaces, and a normal-ordered product of ladder operators."""

    finite: Expr
    bosonic: Expr
    is_diagonal: bool  # the finite part

    @property
    def operator(self) -> Expr:
        return self.finite * self.bosonic

    def description(self) -> str:
        """Says in words what the operator does, as HTML."""
        ladders: dict[BosonOp, list[int]] = {}
        for part in Mul.make_args(self.bosonic):
            base, power = part.as_base_exp()
            if isinstance(base, BosonOp):
                mode = base if base.is_annihilation else base.adjoint()
                ladders.setdefault(mode, [0, 0])[base.is_annihilation] += int(power)
        changes = {mode: up - down for mode, (up, down) in ladders.items() if up != down}
        counted = [mode for mode, (up, down) in ladders.items() if up and down]
        subspaces = [math(Symbol(op.subspace)) for op in Mul.make_args(self.finite) if isinstance(op, RDOperator)]
        spins = " and ".join(subspaces)

        if changes:
            adds = [(NUMBERS.get(n, str(n)), math(mode)) for mode, n in changes.items() if n > 0]
            removes = [(NUMBERS.get(-n, str(-n)), math(mode)) for mode, n in changes.items() if n < 0]
            if len(adds) == len(removes) == 1 and adds[0][0] == removes[0][0]:
                text = f"moves {adds[0][0]} from {removes[0][1]} to {adds[0][1]}"
            else:
                text = " and ".join(
                    [f"adds {n} to {m}" for n, m in adds] + [f"removes {n} from {m}" for n, m in removes]
                )
        elif len(counted) > 1:
            text = "interaction of " + " and ".join(map(math, counted))
        elif counted:
            text = f"{'energy' if ladders[counted[0]] == [1, 1] else 'anharmonicity'} of {math(counted[0])}"
        elif not subspaces:
            return "constant"
        elif self.is_diagonal:
            return f"{'energy' if len(subspaces) == 1 else 'interaction'} of {spins}"
        else:
            return f"changes {spins}"
        if subspaces:
            text += f", depending on {spins}" if self.is_diagonal else f", changes {spins}"
        return text + (
            f", depending on the number in {' and '.join(map(math, counted))}" if changes and counted else ""
        )


def is_quick(matrices: Iterable[Matrix]) -> bool:
    """
    Whether formulas can be simplified in a fraction of a second.

    That depends most on the number of symbols: with energy gaps that depend on the numbers of bosons, factoring one
    coefficient can take minutes, and nobody could read it.
    """
    shortener = Shortener()
    costs = [(shortener.cost(e), len(e.free_symbols)) for matrix in matrices for e in matrix.todok().values()]
    return sum(cost for cost, _ in costs) < 5000 and all(cost < 100 or symbols < 5 for cost, symbols in costs)


def readable(expr: Any) -> Any:
    """Returns a short formula with fractions instead of floats inside, and sines and cosines instead of exponentials."""
    if isinstance(expr, Matrix) or is_long(expr):
        return expr
    floats = {number: Rational(str(number)) for number in expr.atoms(Float)}
    if floats:
        expr = factor(expr.xreplace(floats)).evalf(4)
    return simplify(expr.rewrite(cos)) if expr.has(t) else expr


def is_long(expr: Any) -> bool:
    """Whether a formula needs too much space to be shown right away."""
    return Shortener().cost(sympify(expr).as_immutable() if isinstance(expr, Matrix) else sympify(expr)) > LONG


def folded(title: str, content: str, note: str = "", is_open: bool = False) -> str:
    """Returns a part that can be opened and closed."""
    note = f'<span class="note">{note}</span>' if note else ""
    return f"<details{' open' if is_open else ''}><summary>{title}{note}</summary><div class='body'>{content}</div></details>"


def foldable(title: str, content: str, is_open: bool = True) -> str:
    """Returns a formula or table with a small title that folds it."""
    return f'<details{" open" if is_open else ""}><summary class="soft">{title}</summary>{content}</details>'


def table(header: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Returns a table; its cells are HTML."""
    head = "".join(f"<th>{cell}</th>" for cell in header)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f'<div class="wide"><table><tr>{head}</tr>{body}</table></div>'


def formula(expr: Any) -> str:
    """Returns a formula or matrix, folded if it is long."""
    if isinstance(expr, Matrix) and expr.rows > LARGE:
        return f"{expr.rows} × {expr.cols} matrix"
    if is_long(expr):
        return f"<details><summary class='soft'>long formula</summary>{math(expr)}</details>"
    return math(expr)


def whole_formula(name: str, terms: Mapping[Term, Mapping[int, Any]], is_complete: bool) -> str:
    """Returns the sum of all terms as a formula that is broken between the terms, with dots if some are missing."""
    text = ""
    for term, orders in terms.items():
        total: Any = reduce(add, orders.values())
        negative = not isinstance(total, Matrix) and not total.is_Add and total.could_extract_minus_sign()
        sign = "−" if negative else "+" if text else ""
        total = -total if negative else total
        product = total * term.operator if term.operator != 1 else total
        text += f" {sign} {formula(product)}"
    dots = "" if is_complete else " + …"
    result = f'<div class="sum">{math(Symbol(name))} = {text or math(S.Zero)}{dots}</div>'
    return foldable("Whole formula", result, is_open=len(terms) <= TERMS)


def plain_formula(name: str, terms: Mapping[Term, Mapping[int, Any]]) -> str:
    """Returns the sum of all terms in LaTeX, which JupyterLab shows as a formula even in an untrusted notebook."""
    total = [reduce(add, orders.values()) * term.operator for term, orders in terms.items()]
    return f"$${name} = {latex(reduce(add, total) if total else S.Zero)}$$"


def terms_table(terms: Mapping[Term, Mapping[int, Any]]) -> str:
    """Returns the table of all terms, with a column for each order."""
    orders = sorted({order for parts in terms.values() for order in parts})
    rows = []
    for term, parts in terms.items():
        moves = any(part.has(t) for part in parts.values())
        description = term.description() + (", oscillates in time" if moves else "")
        cells = [formula(parts[order]) if order in parts else "" for order in orders]
        rows.append([math(term.operator), f'<span class="soft">{description}</span>', *cells])
    return foldable("Term by term", table(["Term", "What it does", *(f"Order {order}" for order in orders)], rows))


def couplings_table(couplings: Sequence[tuple[str, Expr, Expr]]) -> str:
    """Returns the table of the eliminated couplings: the states, the coupling and the energy gap of each."""
    rows = []
    for states, coupling, gap in couplings[:ROWS]:
        ratio = (coupling.xreplace({op: S.One for op in coupling.atoms(BosonOp)}) / gap).cancel()
        strong = ratio.is_number and abs(complex(ratio)) > STRONG
        rows.append([states, formula(coupling), formula(gap), ("⚠ " if strong else "") + formula(ratio)])
    more = f'<p class="soft">and {len(couplings) - ROWS} more</p>' if len(couplings) > ROWS else ""
    return table(["States", "Coupling", "Energy gap", "Coupling / gap"], rows) + more


def in_order(terms: dict[Term, dict[int, Any]]) -> dict[Term, dict[int, Any]]:
    """Sorts terms: the unperturbed ones first, then those that keep the numbers of bosons, then the others."""

    def key(term: Term) -> tuple[Any, ...]:
        words = term.description()
        kind = 1 if words == "constant" else 2 if words.startswith(("adds", "removes", "moves")) else 0
        return 0 not in terms[term], kind, not term.is_diagonal, len(str(term.operator)), str(term.operator)

    return {term: terms[term] for term in sorted(terms, key=key)}


def dict_html(dictionary: Mapping[Any, Any]) -> str:
    """Returns what `display_dict` shows: a table of operators and their coefficients, or a formula for each name."""
    terms = {key: term_of(key) for key in dictionary}
    if any(term is None for term in terms.values()):
        content = "".join(f"<p>{math(key)} = {math(value)}</p>" for key, value in dictionary.items())
        return page(f'<div class="wide">{content}</div>', plain_dict(dictionary))
    rows = [
        [math(key), f'<span class="soft">{term.description()}</span>', math(dictionary[key])]
        for key, term in terms.items()
        if term is not None
    ]
    title = f"{len(rows)} term{'s' if len(rows) != 1 else ''}"
    return page(foldable(title, table(["Term", "What it does", "Coefficient"], rows)), plain_dict(dictionary))


def plain_dict(dictionary: Mapping[Any, Any]) -> str:
    """Returns the entries of a dictionary in LaTeX, one formula for each."""
    return "\n".join(f"$${latex(key)} : {latex(value)}$$" for key, value in dictionary.items())


def term_of(operator: Any) -> Term | None:
    """Returns the term for a product of operators, or None for something else, such as a name."""
    factors = Mul.make_args(sympify(operator))
    finite = [factor for factor in factors if isinstance(factor, RDOperator)]
    bosonic = [factor for factor in factors if isinstance(factor.as_base_exp()[0], BosonOp)]
    if len(finite) + len(bosonic) < len(factors) and operator != 1:
        return None
    return Term(Mul(*finite), Mul(*bosonic), all(op.matrix.is_diagonal() for op in finite))


def basis_html(basis: RDBasis) -> str:
    """Returns what a notebook shows for a finite subspace: its operators, with their matrices unless they are large."""
    small = basis.dim <= LARGE // 2
    operators = [f"{math(op)} = {math(op.matrix)}" if small else math(op) for op in basis.basis[1:]]
    shown, more = operators[:ROWS], len(operators) - ROWS
    content = " &emsp; ".join(shown) + (f' <span class="soft">and {more} more</span>' if more > 0 else "")
    title = f'<b>RDBasis</b> {math(Symbol(str(basis.name)))} <span class="soft">· {basis.dim} states</span>'
    return page(f'<div>{title}</div><div class="sum">{content}</div>', repr(basis))
