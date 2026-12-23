# Changelog

The most important changes of each version. The title of a version links to its full release notes.

## [1.7.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.7.0) – 2026-12-23

- `design` finds the parameters for a wanted effective Hamiltonian. ([#84](https://github.com/qcode-uni-a/sympt/pull/84))
- `explain` shows the virtual transitions behind an energy or an interaction. ([#80](https://github.com/qcode-uni-a/sympt/pull/80))
- The unperturbed Hamiltonian doesn't have to be diagonal. ([#87](https://github.com/qcode-uni-a/sympt/pull/87))
- Sliders for the plots and `explain` in notebooks. ([#81](https://github.com/qcode-uni-a/sympt/pull/81))
- Names work as well as symbols for values, and results can be read right after `solve`. ([#83](https://github.com/qcode-uni-a/sympt/pull/83))
- Faster with several finite subspaces ([#85](https://github.com/qcode-uni-a/sympt/pull/85)) and with many states ([#86](https://github.com/qcode-uni-a/sympt/pull/86)).
- **Fixed:** `plot.matrix` stopped with an error at a resonance. ([#81](https://github.com/qcode-uni-a/sympt/pull/81))
- New examples: a tunable coupler ([#84](https://github.com/qcode-uni-a/sympt/pull/84)), and the spin–photon coupling in a double quantum dot ([#88](https://github.com/qcode-uni-a/sympt/pull/88)).

## [1.6.1](https://github.com/qcode-uni-a/sympt/releases/tag/v1.6.1) – 2026-12-22

- Notebooks show a frame as a formula and a table that says what each term does. ([#73](https://github.com/qcode-uni-a/sympt/pull/73), [#74](https://github.com/qcode-uni-a/sympt/pull/74))
- Plots of the matrices, energies and levels: `frame.plot`. ([#75](https://github.com/qcode-uni-a/sympt/pull/75), [#77](https://github.com/qcode-uni-a/sympt/pull/77), [#78](https://github.com/qcode-uni-a/sympt/pull/78))
- `check` compares the energies with exact ones. ([#72](https://github.com/qcode-uni-a/sympt/pull/72))

## [1.6.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.6.0) – 2026-12-22

- `energy` and `interaction`: energies, ZZ interactions, dispersive shifts and anharmonicities. ([#64](https://github.com/qcode-uni-a/sympt/pull/64), [#68](https://github.com/qcode-uni-a/sympt/pull/68))
- `lambdify` turns a result into a fast numerical function, with numpy or JAX. ([#63](https://github.com/qcode-uni-a/sympt/pull/63), [#65](https://github.com/qcode-uni-a/sympt/pull/65))
- This documentation. ([#66](https://github.com/qcode-uni-a/sympt/pull/66))

## [1.5.2](https://github.com/qcode-uni-a/sympt/releases/tag/v1.5.2) – 2026-12-22

- **Fixed:** wrong results in 1.5.1 if a state has exactly the energy of one with a negative number of bosons, which doesn't exist. ([#61](https://github.com/qcode-uni-a/sympt/pull/61))
- Unknown operators and Hamiltonians that aren't Hermitian raise an error, and couplings that are too strong give a warning. ([#60](https://github.com/qcode-uni-a/sympt/pull/60))

## [1.5.1](https://github.com/qcode-uni-a/sympt/releases/tag/v1.5.1) – 2026-12-22

- About 4 times faster on average, and 10 times or more for many driven systems and coupled modes. ([#45](https://github.com/qcode-uni-a/sympt/pull/45), [#46](https://github.com/qcode-uni-a/sympt/pull/46))

Please use 1.5.2 instead, because of the wrong results that it fixes.

## [1.5.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.5.0) – 2026-12-22

- **Fixed:** `rotate` was wrong for driven Hamiltonians. ([#41](https://github.com/qcode-uni-a/sympt/pull/41))
- **Fixed:** a `solve` that stopped with an error left a partial result behind. ([#35](https://github.com/qcode-uni-a/sympt/pull/35))
- Several drives with different frequencies. ([#39](https://github.com/qcode-uni-a/sympt/pull/39))
- Shorter and faster results at higher orders. ([#37](https://github.com/qcode-uni-a/sympt/pull/37), [#38](https://github.com/qcode-uni-a/sympt/pull/38))
- Type hints, and Python 3.12 or newer. ([#35](https://github.com/qcode-uni-a/sympt/pull/35))

## [1.4.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.4.0) – 2026-12-22

- `project_bosons` returns the effective Hamiltonian for a fixed number of bosons. ([#30](https://github.com/qcode-uni-a/sympt/pull/30))
- `solve` returns the frame, and errors say what to change. ([#30](https://github.com/qcode-uni-a/sympt/pull/30))
- About 3 times faster for the example notebooks. ([#29](https://github.com/qcode-uni-a/sympt/pull/29), [#31](https://github.com/qcode-uni-a/sympt/pull/31))
- Tested against published results. ([#31](https://github.com/qcode-uni-a/sympt/pull/31))

## [1.3.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.3.0) – 2026-12-21

- Works with current versions of its dependencies, and with Python 3.11 to 3.15. ([#14](https://github.com/qcode-uni-a/sympt/pull/14), [#15](https://github.com/qcode-uni-a/sympt/pull/15))
- **Fixed:** several results that were wrong without a warning, such as couplings between degenerate states ([#21](https://github.com/qcode-uni-a/sympt/pull/21)) and energy denominators in `group_by_operators`. ([#18](https://github.com/qcode-uni-a/sympt/pull/18))
- The order of an `RDSymbol` is part of the symbol. ([#19](https://github.com/qcode-uni-a/sympt/pull/19))
- Correct spellings of some public names; the old ones still work. ([#20](https://github.com/qcode-uni-a/sympt/pull/20))

## [1.2.1](https://github.com/qcode-uni-a/sympt/releases/tag/v1.2.1) – 2025-03-03

- The first documentation, and fixes in `get_U`, `get_S` and `rotate`.

## [1.2.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.2.0) – 2025-02-12

- `get_U` and `get_S` return the transformation and its generator, and results come in more forms.

## [1.1.3](https://github.com/qcode-uni-a/sympt/releases/tag/v1.1.3) – 2025-02-05

- **Fixed:** the full diagonalization of matrices.

## [1.1.2](https://github.com/qcode-uni-a/sympt/releases/tag/v1.1.2) – 2025-01-21

- **Fixed:** `rotate`.

## [1.1.1](https://github.com/qcode-uni-a/sympt/releases/tag/v1.1.1) – 2025-01-08

- Faster where operators commute.

## [1.1.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.1.0) – 2025-01-01

- Fewer commutators for each order, which makes higher orders faster.
- The method "LA" (least action) is part of "ACE".
- Simpler results.

## [1.0.1](https://github.com/qcode-uni-a/sympt/releases/tag/v1.0.1) – 2024-12-16

- `get_structure` is now called `get_block_mask`.

## [1.0.0](https://github.com/qcode-uni-a/sympt/releases/tag/v1.0.0) – 2024-12-14

- The first release: Schrieffer–Wolff transformation, full diagonalization and arbitrary coupling elimination, for static and driven systems.
