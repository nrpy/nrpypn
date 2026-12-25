# Calculation Overview

> Locate symbolic expressions and follow their numerical evaluation. · Status: confirmed
> Up: [Architecture](index.md)

## Summary

NRPyPN constructs symbolic post-Newtonian expressions and evaluates tangential
and radial momenta for binary-black-hole initial data. The numerical function
substitutes masses, separation, and spins; the command-line module prints the
result. The README describes reduced eccentricity as a goal, rather than a
guaranteed property of an evolution.

## Detail

### Purpose and Calculation Boundary

The README identifies high-order momenta for initial data with minimal
eccentricity as the project's immediate goal. Its suggested application is
supplying momenta to an initial-data solver such as TwoPunctures. The
command-line implementation evaluates momenta and prints text; it does not
invoke TwoPunctures or evolve a binary. These sources establish purpose and
implemented operations, not a measured eccentricity guarantee.

Evidence (descriptive behavior): `README.md::Purpose`; `nrpypn/quasicirc.py::main`; corroboration: `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`.

### Symbolic Expressions

The equation classes construct expressions on their instances. The following
names identify the stored expressions.

| Defining module or class | Expressions used in the calculation |
| --- | --- |
| `NRPyPN_shortcuts` | Shared masses, separation symbols, spin and momentum vectors, vector operations, and `num_eval` substitutions. (Ev: `nrpypn/NRPyPN_shortcuts.py::num_eval`) |
| `PN_Hamiltonian_NS` | `H_Newt`, `H_NS_1PN`, `H_NS_2PN`, `H_NS_3PN`. (Ev: `nrpypn/PN_Hamiltonian_NS.py`) |
| `PN_Hamiltonian_SO` | `H_SO_1p5PN`, `H_SO_2p5PN`, `H_SO_3p5PN`. (Ev: `nrpypn/PN_Hamiltonian_SO.py`) |
| `PN_Hamiltonian_SS` | `H_SS_2PN`, `H_SS_S1S2_3PN`, `H_SS_S1sq_S2sq_3PN`. (Ev: `nrpypn/PN_Hamiltonian_SS.py`) |
| `PN_Hamiltonian_SSS` | `H_SSS_3PN`; retain the identifier when looking up the expression. (Ev: `nrpypn/PN_Hamiltonian_SSS.py`) |
| `PN_p_t` | `p_t` and its coefficient attributes `a_2` through `a_7`. (Ev: `nrpypn/PN_p_t.py`) |
| `PN_MOmega` | `MOmega` and its coefficient attributes `a_2` through `a_7`. (Ev: `nrpypn/PN_MOmega.py`) |
| `PN_dE_GW_dt_and_dM_dt` | `dE_GW_dt`, `dM_dt`, and `dE_GW_dt_plus_dM_dt`. (Ev: `nrpypn/PN_dE_GW_dt_and_dM_dt.py`) |
| `PN_p_r` | `Htot_xyplane_binary`, `dr_dt`, and `p_r`. (Ev: `nrpypn/PN_p_r.py::PN_p_r.f_Htot_xyplane_binary`) |

### Numerical Call Sequence

`eval__P_t__and__P_r` builds and caches the symbolic expressions once through
`_momentum_expressions` (`@lru_cache(maxsize=1)`), then evaluates them on each
call via `num_eval` and returns `(float(nPt), float(nPr))`; see
[Numerical Evaluation](../usage/numerical-evaluation.md#tangential-evaluation-and-the-radial-method)
for the cached build sequence and per-call local positivity checks.

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::_momentum_expressions`, `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`; corroboration: `nrpypn/quasicirc.py::main`.

The radial expression depends on the Hamiltonian modules as well as the
frequency and flux modules. `f_Htot_xyplane_binary` calls `_plane_hamiltonian`,
which sums Hamiltonian terms after imposing the instantaneous orbital geometry.
`f_dr_dt` calls `_circular_balance`, which constructs a `PN_p_t`, differentiates the circular Hamiltonian along that expression,
constructs `PN_MOmega`, and passes its `MOmega` into
`PN_dE_GW_dt_and_dM_dt`. `f_dr_dt` assigns the ratio of the combined flux expression
to that Hamiltonian derivative to `self.dr_dt`.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::_plane_hamiltonian`, `nrpypn/PN_p_r.py::_circular_balance`, `nrpypn/PN_p_r.py::PN_p_r.f_dr_dt`; corroboration: `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.__init__`.

### Evaluation and Validation Are Different Entry Points

`python3 -m nrpypn.quasicirc` enters `quasicirc.main`. By contrast, the
`__main__` blocks of `PN_p_t.py` and `PN_p_r.py` run doctests and call
`ve.process_dictionary_of_expressions` followed by
`ve.compare_or_generate_trusted_results`. Their latter calls pass
`os.getcwd()` as a path argument. Treat these as expression-validation
programs with output-related calls, rather than interchangeable momentum
printing commands.

Evidence (descriptive behavior): `nrpypn/quasicirc.py`; `nrpypn/PN_p_t.py`; `nrpypn/PN_p_r.py`; corroboration: `README.md::Quick Install from the Command Line (Bash Shell)`.

[Scientific Evidence](../validation/scientific-evidence.md) states what agreement
with a printed reference or stored values can establish.

## Sources

- [README.md](../../README.md) — `## Purpose`, `## Validation`, and `### Quick Install from the Command Line (Bash Shell)`.
- [NRPyPN_shortcuts.py](../../nrpypn/NRPyPN_shortcuts.py) — shared declarations and `num_eval`.
- [PN_Hamiltonian_NS.py](../../nrpypn/PN_Hamiltonian_NS.py) — `PN_Hamiltonian_NS.__init__`, `f_H_Newt__H_NS_1PN__H_NS_2PN`, and `f_H_NS_3PN`.
- [PN_Hamiltonian_SO.py](../../nrpypn/PN_Hamiltonian_SO.py) — `PN_Hamiltonian_SO.__init__` and `f_H_SO_1p5PN`, `f_H_SO_2p5PN`, `f_H_SO_3p5PN`.
- [PN_Hamiltonian_SS.py](../../nrpypn/PN_Hamiltonian_SS.py) — `PN_Hamiltonian_SS.__init__` and `f_H_SS_2PN`, `f_H_SS_S1S2_3PN`, `f_H_SS_S1sq_S2sq_3PN`.
- [PN_Hamiltonian_SSS.py](../../nrpypn/PN_Hamiltonian_SSS.py) — `PN_Hamiltonian_SSS.__init__` and `f_H_SSS_3PN`.
- [PN_p_t.py](../../nrpypn/PN_p_t.py) — `PN_p_t.__init__`, `f_p_t`, and the `__main__` block.
- [PN_MOmega.py](../../nrpypn/PN_MOmega.py) — `PN_MOmega.__init__` and `f_MOmega`.
- [PN_dE_GW_dt_and_dM_dt.py](../../nrpypn/PN_dE_GW_dt_and_dM_dt.py) — `PN_dE_GW_dt_and_dM_dt.__init__` and `f_dE_GW_dt_and_dM_dt`.
- [PN_p_r.py](../../nrpypn/PN_p_r.py) — `_plane_hamiltonian`, `_circular_balance`, `PN_p_r.__init__`, `f_Htot_xyplane_binary`, `f_dr_dt`, and the `__main__` block.
- [eval_p_t_and_p_r.py](../../nrpypn/eval_p_t_and_p_r.py) — `_momentum_expressions`, `eval__P_t__and__P_r`, and `test_results_against_trusted`.
- [quasicirc.py](../../nrpypn/quasicirc.py) — `main` and the `__main__` block.

## See Also

- Depends on: [Installation and Packaging](installation-and-packaging.md)
- Example: [Numerical Evaluation](../usage/numerical-evaluation.md)
- See also: [Command Line and TwoPunctures](../usage/command-line-and-twopunctures.md)
- Depends on: [Symbols and Conventions](../equations/symbols-and-conventions.md)
- Validated by: [Expression Regressions](../validation/expression-regressions.md)
- See also: [Scientific Evidence](../validation/scientific-evidence.md)
