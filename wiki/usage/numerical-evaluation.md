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
| `qmassratio` | Mass ratio `m2/m1`, enforced `>= 1`. (Ev: `nrpypn/NRPyPN_shortcuts.py::_normalized_masses`) |
| `nr` | Dimensionless coordinate separation `r/M` with `M = m1 + m2 = 1`. (Ev: `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`) |
| `nchi1x`, `nchi1y`, `nchi1z` | Dimensionless spin components of black hole 1, enforced finite with spin norm at most one. (Ev: `nrpypn/NRPyPN_shortcuts.py::_checked_spin`) |
| `nchi2x`, `nchi2y`, `nchi2z` | Dimensionless spin components of black hole 2, enforced finite with spin norm at most one. (Ev: `nrpypn/NRPyPN_shortcuts.py::_checked_spin`) |

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`; corroboration: `nrpypn/quasicirc.py::main`.

For equal masses, separation `12`, and zero spins, the following call
returns the tangential and radial momenta in that order. `_finite_float`
converts each result to a finite Python `float`.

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

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`, `nrpypn/NRPyPN_shortcuts.py::_finite_float`.

### Mass, Spin, and Separation Substitutions

For `Q = qmassratio`, `_normalized_masses` sets

\[
m_1=\frac{1}{1+Q},\qquad m_2=\frac{Q}{1+Q},\qquad m_1+m_2=1.
\]

Black hole 2 has the larger mass when `Q > 1`. Keep each dimensionless
spin vector with its object. The cached circular expressions substitute
\(\mathbf S_A=m_A^2\boldsymbol\chi_A\) symbolically. The lower-level
`num_eval` applies the same relation to the numerical components.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::_normalized_masses`, `nrpypn/PN_p_r.py::_circular_expressions`, `nrpypn/NRPyPN_shortcuts.py::num_eval`; corroboration: `nrpypn/PN_p_t.py::PN_p_t.f_p_t`.

`eval__P_t__and__P_r` uses `nr` for the separation `r`. In `num_eval`,
both `r` and the shared symbol `q` denote separation and take the value
`nr`. The numerical mass ratio enters through the two masses.

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`, `nrpypn/NRPyPN_shortcuts.py::num_eval`.

### Tangential Evaluation and the Radial Method

`eval__P_t__and__P_r` and `eval_quasicircular_orbit` share the symbolic
expressions cached by `_circular_expressions`. The momentum evaluator
computes `p_t` and `M Omega` once. It substitutes `p_t` into the two
terms of `dH_circ/dr` and `M Omega` into the total flux. It requires
`M Omega > 0`, `dH_circ/dr > 0`, and `dE_GW/dt + dM/dt > 0`.
Failure of any of these local checks raises `ValueError`. The derivative
test alone cannot establish global orbital stability.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::_circular_expressions`, `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`, `nrpypn/eval_quasicircular_orbit.py::eval_quasicircular_orbit`.

The momentum evaluator uses 32-digit SymPy arithmetic through the division
`drdt = (dE_GW/dt + dM/dt) / (dH_circ/dr)`. This preserves the inward speed
when the flux alone would round to zero in binary64. It substitutes this
speed into the closed expression for `p_r` before converting the momenta
to Python floats.

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`, `nrpypn/PN_p_r.py::_closed_form_p_r`.

The numerical evaluator has no radial-method argument. `PN_p_r.__init__`
defaults `use_alternative_approach_for_p_r` to `False`, which selects `f_p_r`.
Constructing `PN_p_r(m1, m2, chi1U, chi2U, S1U, S2U, r, use_alternative_approach_for_p_r=True)`
selects `f_p_r_alternative__use_fullHam`. The alternative uses Hamiltonian
derivatives without the same self-consistent truncation of higher-order
terms; the two methods should not be treated as exactly equal expressions.

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`, `nrpypn/PN_p_r.py::PN_p_r.__init__`, `nrpypn/PN_p_r.py::PN_p_r.f_p_r_alternative__use_fullHam`.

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
It checks each supplied `nPt` and `ndrdt` with `_finite_float` and
substitutes it even when it is zero.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`, `nrpypn/NRPyPN_shortcuts.py::_normalized_masses`, `nrpypn/NRPyPN_shortcuts.py::_checked_spin`.

`num_eval` substitutes all values simultaneously so that a zero numerator
cannot hide a zero denominator in expressions such as `chi1U[0]/chi2U[0]`.
This includes numerical points in SymPy `Subs`. For example, at `Pr = 0`
and `ndrdt = 0`, the relative difference `(drdt - 4*Pr)/(4*Pr)` is
undefined. The same rule applies when comparing a derivative to a reference
value. If both the spin-orbit derivative and its reference vanish at zero
spin, their ratio is undefined even if symbolic simplification would give
one. `num_eval` raises `ValueError` for these undefined ratios.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`.

**WONTFIX — reusing a free spin component as an integration variable.**
If an integral in the same expression binds `S1U[2]`, SymPy can cancel
the free `S1U[2]` in the derivative ratio before `num_eval` substitutes
zero spin. The undefined ratio can then appear to equal one. Use a
distinct integration variable.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`.

In `Subs(Subs(H, Pt, p(r)), r, 16)`, the second substitution sets the
separation to 16 in both the Hamiltonian and the circular momentum.
Reversing the order leaves the separation in the momentum free, so it
takes the value of `nr`. When a point such as `L = r*Pt` appears under a
derivative with respect to `r`, the separation in the point stays free
even if an integral or sum in the Hamiltonian also uses `r` as its bound
variable.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`.

With all inputs supplied, `num_eval` evaluates nested derivatives from the
inside out. For $d(r\,dp_t/dr)/dr$, it computes $dp_t/dr$ symbolically before
differentiating the product and substituting the separation. If the inner
derivative uses $u=1/r$, it computes $dp_t/du$, substitutes $1/r$ for $u$,
then differentiates $-(dp_t/du)/r$ with respect to $r$. If SymPy
cannot resolve a substitution such as $f'(r)$ at `r = nr` with $f$
undefined, `num_eval` raises `ValueError`.
`sp.pi` and `gamma_EulerMascheroni` remain symbolic until `sp.N(..., 32)`.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; corroboration: `nrpypn/PN_p_t.py::PN_p_t.f_p_t`.

`num_eval` normally uses `xreplace` to substitute numerical values in one pass.
It uses `subs(..., simultaneous=True)` when a derivative remains unevaluated
or when it detects that a symbol to replace is also bound. For example,
`num_eval(Pt + sp.Integral(Pt, (Pt, 0, 1)), nPt=2.0)` gives `2.5` because
only the free `Pt` takes the value `2.0`.
An unevaluated `Limit` can lose its symbolic variable when SymPy substitutes
the separation. Take the limit first. For `scaled = sp.sqrt(r) * p_t`,
evaluate the difference from its large-separation limit with
`num_eval(scaled - sp.limit(scaled, r, sp.oo))`.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`.

Boolean results, unresolved symbols, non-real values, infinities, `NaN`,
and overflow on conversion to a Python `float` raise `ValueError`.
Neither `num_eval` nor `eval__P_t__and__P_r` exposes a precision or
error-tolerance argument. Passing the numerical checks does not establish
a PN truncation-error bound.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`, `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`.

## Sources

- [eval_p_t_and_p_r.py](../../nrpypn/eval_p_t_and_p_r.py) — `eval__P_t__and__P_r` and `test_results_against_trusted`.
- [NRPyPN_shortcuts.py](../../nrpypn/NRPyPN_shortcuts.py) — shared symbols, `num_eval`, `_finite_float`, `_normalized_masses`, `_normalized_orbit`, and `_checked_spin`.
- [PN_p_t.py](../../nrpypn/PN_p_t.py) — `PN_p_t.__init__` and `f_p_t`.
- [PN_p_r.py](../../nrpypn/PN_p_r.py) — `_plane_hamiltonian`, `_circular_balance`, `_circular_expressions`, `_closed_form_p_r`, `PN_p_r.__init__`, class docstring, `f_p_r`, `f_p_r_alternative__use_fullHam`, and the `__main__` block.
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
