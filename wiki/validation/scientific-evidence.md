# Scientific Evidence

> Distinguish transcription agreement, stored-result regression, and evidence for an equation. · Status: confirmed
> Up: [Validation](index.md)

## Summary

A match to a printed expression establishes transcription agreement. A match to
stored values establishes agreement with that numerical reference. Neither
alone establishes scientific correctness. NRPyPN's README and affected module
docstrings document corrections that earlier comparisons missed; scientific
changes need evidence capable of detecting the particular error.

## Detail

### What A Comparison Establishes

The README distinguishes comparison with the cited expressions from proof that
those expressions are correct. Two transcriptions of the same printed formula
can share its error. Regenerated trusted values likewise preserve the selected
implementation rather than independently derive it.

Evidence (scientific/interface requirement): `README.md::Validation`; corroboration: `.agents/README.md::Scientific Standards`, `nrpypn/PN_Hamiltonian_SSS.py::PN_Hamiltonian_SSS`.

| Evidence | Supports | Limit |
| --- | --- | --- |
| Agreement with a named printed equation | Transcription agreement under the stated conventions | A printed error can survive unchanged. |
| Agreement with stored expression dictionaries | Stability of the expressions' numerical evaluations | Shared derivation errors and untested substitutions remain possible. |
| Agreement with evaluator cases | Numerical momentum behavior at the specified masses, spins, and separations | Restricted cases can hide terms that vanish for those inputs. |
| Independent derivation, symbolic identity, Hamilton's equations, exchange symmetry, or a physical limit | The specific mathematical relation or physical requirement examined | Its assumptions and PN order determine what it can decide. |
| Workflow configuration | Which checks CI is configured to execute | Configuration does not establish a successful execution. |

Evidence (scientific/interface requirement): `.agents/README.md::Scientific Standards`; corroboration: `README.md::Validation`, `.github/workflows/main.yml::build`.

The comparison routes are detailed in [Expression
Regressions](expression-regressions.md). The correction examples belong in
[Scientific Corrections](scientific-corrections.md), rather than being treated
as unresolved disagreements between the corrected implementation and its
stored values.

### Evidence Required For Equation Changes

For a formula change, identify the publication and equation, normalization,
units, spin convention, and PN truncation. Keep coefficients and exponents
exact with `div(...)` or `sp.Rational`. Choose mathematical evidence that can
detect the suspected error: an independent derivation, symbolic identity,
Hamilton's equations, exchange symmetry, or a known physical limit. Numerical
sampling supports that reasoning; it does not replace it.

Evidence (normative rule): `.agents/README.md::Scientific Standards`; corroboration: `README.md::Validation`.

Check a general Hamiltonian with independent `p1U` and `p2U` before imposing
center-of-mass or circular-orbit substitutions. Include unequal masses and
in-plane spins where the changed term needs them. A term proportional to
`p1U` cross `p2U` disappears when `p2U = -p1U`; a circular-orbit restriction
can likewise remove terms whose radial-momentum derivatives still matter.

Evidence (normative rule): `.agents/README.md::Scientific Standards`; corroboration: `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO.HS2011_Omega_SO_3p5PN_pt3`, `nrpypn/PN_Hamiltonian_SS.py::PN_Hamiltonian_SS.f_H_SS_S1S2_3PN`.

### Follow The Changed Quantity

Trace a Hamiltonian correction through the quantities that use it: tangential
momentum, orbital frequency, fluxes, radial velocity, radial momentum,
numerical evaluation, and their stored references. Check both radial-momentum
approaches when affected. Compare them at matching PN order: the
full-Hamiltonian route retains higher-order terms, so exact numerical equality
with the truncated closed form is not a general requirement.

Evidence (normative rule): `.agents/README.md::Scientific Standards`; corroboration: `nrpypn/PN_p_r.py::PN_p_r`.

Stored results may be updated only with independent scientific justification
and an explanation of the affected expressions and physical cases. Do not
delete reference values, relax tolerances, remove assertions, or add
suppressions merely to obtain a passing check.

Evidence (normative rule): `AGENTS.md::Agent Working Rules`; corroboration: `.agents/README.md::Scientific Standards`.

## Sources

- [README.md](../../README.md) — `## Validation`.
- [Agent guide](../../.agents/README.md) — `## Scientific Standards`, `## Validation`.
- [AGENTS.md](../../AGENTS.md) — `## Agent Working Rules`.
- [Cubic-in-spin Hamiltonian](../../nrpypn/PN_Hamiltonian_SSS.py) — `PN_Hamiltonian_SSS` docstring.
- [Spin-orbit Hamiltonian](../../nrpypn/PN_Hamiltonian_SO.py) — `PN_Hamiltonian_SO.HS2011_Omega_SO_3p5PN_pt3`.
- [Spin-spin Hamiltonian](../../nrpypn/PN_Hamiltonian_SS.py) — `PN_Hamiltonian_SS.f_H_SS_S1S2_3PN`.
- [Radial momentum](../../nrpypn/PN_p_r.py) — `PN_p_r`, `f_dr_dt`, `f_p_r_alternative__use_fullHam`, `f_p_r`.
- [CI workflow](../../.github/workflows/main.yml) — `jobs.build`, configured checks.

## See Also

- Contrasts with: [Expression Regressions](expression-regressions.md)
- See also: [Scientific Corrections](scientific-corrections.md)
- Depends on: [Symbols And Conventions](../equations/symbols-and-conventions.md)
- See also: [Radial Momentum](../equations/orbital-quantities/radial-momentum.md)
