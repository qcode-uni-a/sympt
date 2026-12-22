# Errors and warnings

## "SymPT doesn't know how to calculate with ..."

Only `BosonOp` and the operators of an `RDBasis` are supported. For sympy's Pauli operators, use `RDBasis("sigma", dim=2)`, whose operators are the identity and the Pauli matrices.

## "The Hamiltonian is not Hermitian"

A coupling is missing its Hermitian conjugate: `g * (a + Dagger(a))`, not `g * a`.

## "The Hamiltonian is Hermitian only if these are real"

Declare the symbols with `real=True` or `positive=True`. The result is right if they are real, but it contains their complex conjugates.

## "Perturbation theory may fail for these values"

A coupling is more than 0.1 times the energy gap between its two states. This is only checked if `symbol_values` has a value for every symbol, and for states with few bosons. If the states are close to a resonance, keep their coupling: use `method="ACE"` with a mask that leaves it out. For a drive close to a resonance, write the Hamiltonian in the rotating frame first.

## "Perturbation theory doesn't work well for these values"

`check` found that higher orders don't bring the energies closer to the exact ones. The advice is the same.

## "It is impossible to decouple the state ..."

Two states with the same energy are coupled. Perturbation theory can't eliminate this coupling; keep it with a mask.

## "The effective Hamiltonian couples this state to others"

`energy` and `interaction` need a state that isn't coupled to others. Solve with `method="FD"`.
