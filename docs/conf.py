"""Builds the documentation: `sphinx-build docs docs/_build`. The code in the guides is run each time."""

import json
import re
from pathlib import Path
from typing import Any

import sympt

project = "SymPT"
author = "Giovanni Francesco Diotallevi, Leander Reascos and Mónica Benito"
project_copyright = f"2025, {author}"
version = release = sympt.__version__

extensions = [
    "myst_nb",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_llm.txt",  # llms.txt and a Markdown version of each page, for AI assistants
]
html_theme = "furo"
html_title = f"SymPT {version}"
html_theme_options = {
    "source_repository": "https://github.com/qcode-uni-a/sympt/",
    "source_branch": "main",
    "source_directory": "docs/",
}
exclude_patterns = ["_build", "jupyter_execute"]
default_role = "literal"
suppress_warnings = ["myst.header"]  # some notebooks skip a level
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "sympy": ("https://docs.sympy.org/latest", None),
}

autodoc_typehints = "none"  # the docstrings have the types
autodoc_member_order = "bysource"
napoleon_use_ivar = True

myst_enable_extensions = ["amsmath", "colon_fence", "dollarmath"]
nb_execution_mode = "force"  # the outputs saved in the example notebooks can be older
nb_output_stderr = "remove"  # progress bars and messages
# the results in the Markdown pages of sphinx_llm
nb_mime_priority_overrides = [("llms-markdown", "text/latex", 1), ("llms-markdown", "text/plain", 2)]
nb_execution_raise_on_error = True
nb_execution_timeout = 300

# The example notebooks, copied here with a title, which most of them don't have. The other headings move down a level.
EXAMPLES = {
    "I1_Transmon_resonator": "Transmon and resonator",
    "I2_HO_with_quartic_perturbation": "Oscillator with a quartic perturbation",
    "I3_ZZ_interaction_from_formula_to_numbers": "ZZ interaction of two transmons: from the formula to numbers",
    "D1_Tunable_coupler": "Tunable coupler: from the design to a tuned chip",
    "C1_Quantum_rabi_model": "Quantum Rabi model",
    "C2_Quantum_rabi_TD": "Driven quantum Rabi model",
    "C3_EDSR": "Electric dipole spin resonance",
    "C4_ParametricLightInteraction": "Parametric light–matter interaction",
    "C5_EDSR Crosstalk": "Crosstalk in electric dipole spin resonance",
    "C6_Flopping_mode_spin_qubit": "Spin–photon coupling in a double quantum dot",
    "F1_Stochastic_Matrix_ACE_SymPT": "Eliminating arbitrary couplings of a matrix",
    "F2_Stochastic_Matrix_ACE_Blocks": "Block diagonalization of a matrix",
}
source, target = Path(__file__).parent.parent / "examples", Path(__file__).parent / "examples"
missing = {path.stem for path in source.glob("*.ipynb")} ^ set(EXAMPLES)
if missing:
    raise ValueError(f"EXAMPLES in docs/conf.py doesn't fit the notebooks in examples/: {missing}")
target.mkdir(exist_ok=True)
for name, title in EXAMPLES.items():
    notebook = json.loads((source / f"{name}.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "markdown":
            cell["source"] = re.sub(r"^#", "##", "".join(cell["source"]), flags=re.MULTILINE)
    heading = {"cell_type": "markdown", "metadata": {}, "source": f"# {title}"}
    if "id" in notebook["cells"][0]:  # older notebooks don't have ids
        heading["id"] = "title"
    notebook["cells"].insert(0, heading)
    (target / f"{name.replace(' ', '_')}.ipynb").write_text(json.dumps(notebook))


def without_list_of_methods(app: Any, what: str, name: str, obj: Any, options: Any, lines: list[str]) -> None:
    """Removes the section "Methods" of a class: the reference shows the methods themselves."""
    if what == "class" and "Methods" in lines:
        start = lines.index("Methods")
        ends = [i - 1 for i, line in enumerate(lines) if i > start + 1 and line and set(line) == {"-"}]
        del lines[start : ends[0] if ends else len(lines)]


def setup(app: Any) -> None:
    app.connect("autodoc-process-docstring", without_list_of_methods, priority=400)  # before napoleon
