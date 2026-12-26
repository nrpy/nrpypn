# Numerical Evaluation

> Evaluate momenta, circular frequency and chirp, and the 1PN momentum response with the Python API. · Status: confirmed
> Up: [Usage](index.md)

## Summary

Import `eval__P_t__and__P_r` from `nrpypn.eval_p_t_and_p_r` and supply the
mass ratio, coordinate separation, and dimensionless spin components. It
returns `(P_t, P_r)` as finite Python floats. The evaluator normalizes the
total mass to one, uses the default closed-form radial calculation, and
checks the mass ratio (`qmassratio >= 1`), spins (`|chi_A| <= 1`),
and positive circular-branch quantities (`M Omega > 0`, `dH_circ/dr > 0`, and
total flux `> 0`), raising `ValueError` on failure.
`eval_quasicircular_orbit` returns the circular frequency, chirp, and inward
speed. `eval_small_eccentricity_response` and `small_eccentricity_correction`
return the nonspinning 1PN momentum response and additive momentum changes.
All four numerical evaluators check their inputs and numerical results and
raise `ValueError` on failure.

## Detail

### Calling the Numerical Function

The function takes the following arguments, in this order, with no defaults:

| Argument | Meaning |
| --- | --- |
| `qmassratio` | Mass ratio `m2/m1`, enforced `>= 1`. (Ev: `nrpypn/NRPyPN_shortcuts.py::_normalized_masses`, `nrpypn/NRPyPN_shortcuts.py::num_eval`) |
| `nr` | Dimensionless coordinate separation `r/M` with `M = m1 + m2 = 1`. (Ev: `nrpypn/NRPyPN_shortcuts.py::num_eval`) |
| `nchi1x`, `nchi1y`, `nchi1z` | Dimensionless spin components of black hole 1, enforced finite with spin norm at most one. (Ev: `nrpypn/NRPyPN_shortcuts.py::_checked_spin`, `nrpypn/NRPyPN_shortcuts.py::num_eval`) |
| `nchi2x`, `nchi2y`, `nchi2z` | Dimensionless spin components of black hole 2, enforced finite with spin norm at most one. (Ev: `nrpypn/NRPyPN_shortcuts.py::_checked_spin`, `nrpypn/NRPyPN_shortcuts.py::num_eval`) |

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`; `nrpypn/NRPyPN_shortcuts.py::num_eval`; corroboration: `nrpypn/quasicirc.py::main`.

For example, this call requests equal masses, separation `12`, and zero
spins. The return statement explicitly converts both computed values to
Python `float` objects and orders the tangential result before the radial
result.

```python
from nrpypn.eval_p_t_and_p_r import eval__P_t__and__P_r

p_t, p_r = eval__P_t__and__P_r(
    qmassratio=1.0,
    nr=12.0,
    nchi1x=0.0,
    nchi1y=0.0,
    nchi1z=0.0,
    nchi2x=0.0,
    nchi2y=0.0,
    nchi2z=0.0,
)
```

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`; corroboration: `nrpypn/quasicirc.py::main`.

### Mass, Spin, and Separation Substitutions

For `Q = qmassratio`, `num_eval` sets

\[
m_1=\frac{1}{1+Q},\qquad m_2=\frac{Q}{1+Q},\qquad m_1+m_2=1,
\]

and substitutes spin angular momentum components as
`S1U[0] = nchi1x * m1**2` and `S2U[0] = nchi2x * m2**2`, with the
corresponding y and z inputs used for components 1 and 2. It also
substitutes the dimensionless `chi1U` and `chi2U` components directly.
Thus black hole 2 has the larger mass when `Q > 1`; the input spins must
retain their object labels.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; corroboration: `nrpypn/quasicirc.py::main`.

The module-level symbol `q` in `NRPyPN_shortcuts` can represent a
separation, whereas `qmassratio` is the numerical mass ratio. `num_eval`
substitutes `nr` for both shared separation symbols `r` and `q`. It also
replaces `pi` and the Euler–Mascheroni constant with SymPy numerical values.
The mass ratio is supplied through `nm1` and `nm2`, not by substituting the
shared symbol `q` with `qmassratio`.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; corroboration: `nrpypn/PN_p_t.py::PN_p_t.f_p_t`.

### Tangential Evaluation and the Radial Method

`_momentum_expressions` builds and caches (`@lru_cache(maxsize=1)`) the
symbolic expressions for `p_t`, `p_r`, `M Omega`, `dH_circ/dr`, and total
flux from one `_plane_hamiltonian` call, one `_circular_balance` call, and
`_closed_form_p_r`. `eval__P_t__and__P_r` evaluates `p_t`, requires the three
local positivity inequalities `M Omega > 0`, `dH_circ/dr > 0`, and
`dE_GW/dt + dM/dt > 0`, and then evaluates `p_r` with that tangential value
passed as `nPt`. If the total flux converts to `0.0`, the evaluator checks its
sign in SymPy to distinguish a positive flux that rounded to zero from
a zero or negative flux. It raises `ValueError` if an input check or local
positivity inequality fails. The derivative test checks the denominator
of the drift expression and cannot establish global orbital stability.
The numerical evaluator has no radial-method argument. `PN_p_r.__init__`
defaults `use_alternative_approach_for_p_r` to `False`, which selects `f_p_r`.
Constructing `PN_p_r(m1, m2, chi1U, chi2U, S1U, S2U, r, use_alternative_approach_for_p_r=True)`
selects `f_p_r_alternative__use_fullHam`. The alternative uses Hamiltonian
derivatives without the same self-consistent truncation of higher-order
terms; the two methods should not be treated as exactly equal expressions.

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::_momentum_expressions`, `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`; `nrpypn/PN_p_r.py::_plane_hamiltonian`, `nrpypn/PN_p_r.py::_circular_balance`, `nrpypn/PN_p_r.py::_closed_form_p_r`, `nrpypn/PN_p_r.py::PN_p_r.__init__`.

See [Scientific Evidence](../validation/scientific-evidence.md) for the
distinction between implementation comparisons and scientific support.

### Circular frequency and signed momentum updates

Call `eval_quasicircular_orbit(qmassratio, r_over_m, chi1=(0.,0.,0.), chi2=(0.,0.,0.))`
for `QuasicircularOrbit(m_omega, m2_domega_dt, inward_dr_dt)`. The spin
vectors have three components and norm at most one. With fixed $M=m_1+m_2$,
the outputs are $M\Omega_\phi$, $M^2\dot\Omega_\phi$, and $-dr/dt$.
They use the circular Hamiltonian derivative and signed total energy flux,
with the spin components held fixed in the orbital frame. [Radial Momentum](../equations/orbital-quantities/radial-momentum.md#numerical-chirp)
states how this limits the chirp for in-plane spins.
The evaluator checks the frequency before evaluating the flux and checks the
slope and energy derivative against their numerical resolution. It raises
`ValueError` when an output would be a subnormal float, which would lose
relative precision. [Circular evaluator](../../nrpypn/eval_quasicircular_orbit.py)

Evidence (descriptive behavior): `nrpypn/eval_quasicircular_orbit.py::eval_quasicircular_orbit`, `nrpypn/NRPyPN_shortcuts.py::_checked_spin`; corroboration: `nrpypn/PN_p_r.py::_circular_balance`.

Call `eval_small_eccentricity_response(qmassratio, r_over_m)` for
`SmallEccentricityResponse`. The fields `m_omega_phi` and `m_kappa` give
$M\Omega_\phi$ and $M\Omega_r$. The fields `d_omega_cos_d_pt` and
`d_omega_sin_d_pr_in` give the forward gains for the raw frequency
quadratures. The fields `d_pt_d_omega_cos` and `d_pr_in_d_omega_sin`
give their separately expanded 1PN inverses. Pass the response and the
observed-minus-secular coefficients to
`small_eccentricity_correction(response, omega_cos, omega_sin)`. Use
raw amplitudes in $M\Omega$ and phase zero at the initial momenta.
The function returns signed additive increments in $(P_t/M,P_{\mathrm{in}}/M)$,
with positive radial momentum inward. For example, coefficients
`(1e-5, -2e-5)` decrease tangential momentum and increase inward momentum.
A vanishing initial radial momentum permits the same additive correction.
[Conservative response](../../nrpypn/PN_small_eccentricity.py)

Evidence (descriptive behavior): `nrpypn/PN_small_eccentricity.py::SmallEccentricityResponse`, `nrpypn/PN_small_eccentricity.py::small_eccentricity_correction`.

Both evaluators require a finite mass ratio `qmassratio` $\geq1$, a positive finite
$r/M$, and resolved numerical quantities on their respective circular
branches. Invalid inputs or calculations raise `ValueError`. Physical use
of the response assumes a nonspinning weak-field orbit and perturbations
much smaller than the circular tangential momentum. [Circular evaluator](../../nrpypn/eval_quasicircular_orbit.py) · [Conservative response](../../nrpypn/PN_small_eccentricity.py)

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::_normalized_orbit`, `nrpypn/eval_quasicircular_orbit.py::eval_quasicircular_orbit`, `nrpypn/PN_small_eccentricity.py::eval_small_eccentricity_response`.

### Lower-Level Substitution Behavior

`num_eval` defaults to mass ratio `1.0`, separation `12.0`, zero spins,
and `nPt=None`, `ndrdt=None`. It substitutes `nr` for `r` and `q` without
checking the separation. It checks `qmassratio >= 1` through
`_normalized_masses` and validates both dimensionless
spin vectors (`|chi_A| <= 1`, finite components) through `_checked_spin`.
Its optional substitutions test `nPt is not None` and `ndrdt is not None`
and validate supplied values with `_finite_float`. When either optional
value is zero, SymPy substitutes all values simultaneously so that a
vanishing denominator in a quotient such as `Pt/drdt` remains detectable.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`, `nrpypn/NRPyPN_shortcuts.py::_normalized_masses`, `nrpypn/NRPyPN_shortcuts.py::_checked_spin`.

`num_eval` wraps `expr` with `sp.sympify`, substitutes `sp.pi` and
`gamma_EulerMascheroni` at 32 digits, rejects any remaining `free_symbols`
with `ValueError`, evaluates the result with `sp.N(..., 32)`, converts to a
Python `float`, and checks `isfinite(result)` after conversion so non-real
values, infinities, `NaN`, and binary64 overflow all raise `ValueError`.
`eval__P_t__and__P_r` retains explicit `float(...)` conversions on its
returned tuple. Neither `num_eval` nor `eval__P_t__and__P_r` exposes a
precision or error-tolerance argument; passing the input and circular-branch
checks does not establish a PN truncation-error bound.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`.

## Sources

- [eval_p_t_and_p_r.py](../../nrpypn/eval_p_t_and_p_r.py) — `_momentum_expressions`, `eval__P_t__and__P_r`, and `test_results_against_trusted`.
- [NRPyPN_shortcuts.py](../../nrpypn/NRPyPN_shortcuts.py) — shared symbols, `num_eval`, `_normalized_masses`, `_normalized_orbit`, and `_checked_spin`.
- [PN_p_t.py](../../nrpypn/PN_p_t.py) — `PN_p_t.__init__` and `f_p_t`.
- [PN_p_r.py](../../nrpypn/PN_p_r.py) — `_plane_hamiltonian`, `_circular_balance`, `_closed_form_p_r`, `PN_p_r.__init__`, class docstring, `f_p_r`, `f_p_r_alternative__use_fullHam`, and the `__main__` block.
- [quasicirc.py](../../nrpypn/quasicirc.py) — `main` argument definitions, evaluator call, and missing-input guidance.
- [eval_quasicircular_orbit.py](../../nrpypn/eval_quasicircular_orbit.py) — `eval_quasicircular_orbit`: frequency, chirp and drift evaluation.
- [PN_small_eccentricity.py](../../nrpypn/PN_small_eccentricity.py) — `SmallEccentricityResponse`, `eval_small_eccentricity_response`, and `small_eccentricity_correction`: nonspinning 1PN response and additive correction.

## See Also

- Depends on: [Installation and Packaging](../architecture/installation-and-packaging.md)
- Depends on: [Symbols and Conventions](../equations/symbols-and-conventions.md)
- See also: [Calculation Overview](../architecture/overview.md)
- Example: [Command Line and TwoPunctures](command-line-and-twopunctures.md)
- Validated by: [Expression Regressions](../validation/expression-regressions.md)
- See also: [Scientific Evidence](../validation/scientific-evidence.md)
