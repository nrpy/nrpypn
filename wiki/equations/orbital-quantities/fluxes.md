# Energy Flux and Mass Change

> Identify the implemented frequency expansion and the flux combination used for radial drift. · Status: confirmed
> Up: [Orbital quantities](index.md)

## Summary

`PN_dE_GW_dt_and_dM_dt` constructs gravitational-wave energy flux, mass
change, and their sum as separate expressions. The radial calculation uses
the sum. The defining expressions specify which frequency powers and spin
terms are included; a general “highest known order” description does not
define that content.

## Detail

### Frequency variable and expansion

The input `mOmega` is used as the dimensionless frequency \(M\Omega\),
with \(x=(M\Omega)^{2/3}\) and
\(\nu=m_1m_2/(m_1+m_2)^2\). The energy-flux expression is

\[
\dot E_{\rm GW}=\frac{32}{5}\nu^2x^5
\left[1+\sum_{k=2}^{8}b_kx^{k/2}\right].
\]

The implemented `b[8]` contains only terms linear in the spin projections
`s_l` and `delta*sigma_l`. Its presence is not evidence that every physical
effect through the relative \(x^4\) power is included. `b[6]` includes
`sp.log(16*x)` and `gamma_EulerMascheroni`.

Evidence (descriptive behavior): `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.f_dE_GW_dt_and_dM_dt.f_compute_quantities`; corroboration: `nrpypn/PN_p_r.py::PN_p_r.f_dr_dt`.

### Spin projections and fixed orbital normal

`dE_GW_dt_OBKPSS2015_consts` defines
\(\mathbf l=(0,0,1)\),
\(\boldsymbol\chi_s=(\boldsymbol\chi_1+\boldsymbol\chi_2)/2\),
\(\boldsymbol\chi_a=(\boldsymbol\chi_1-\boldsymbol\chi_2)/2\), and
\(\delta=(m_1-m_2)/(m_1+m_2)\), reconstructing
\(\boldsymbol\chi_A=\mathbf S_A/m_A^2\). It also defines

\[
\mathbf\Sigma=\frac{m_1+m_2}{m_2}\mathbf S_2
-\frac{m_1+m_2}{m_1}\mathbf S_1,\qquad
s_l=\frac{(\mathbf S_1+\mathbf S_2)\cdot\mathbf l}{(m_1+m_2)^2},\qquad
\sigma_l=\frac{\mathbf\Sigma\cdot\mathbf l}{(m_1+m_2)^2}.
\]

Its `_n12U` parameter is unused. The orbital normal is set internally;
passing a differently oriented separation vector does not rotate this flux
formula. Spin dot products in `b[4]` also retain dependence beyond the
z projections.

Evidence (descriptive behavior): `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.dE_GW_dt_OBKPSS2015_consts`; corroboration: `nrpypn/PN_p_r.py::PN_p_r.f_Htot_xyplane_binary`.

### Mass change and the summed flux

Writing `b_5_Mdot` as \(b_5^{(M)}\), the implementation defines

\[
\dot M=\frac{32}{5}\nu^2x^5b_5^{(M)}x^{5/2}.
\]

The summed expression adds `b_5_Mdot` to `b[5]`, so its construction gives
`dE_GW_dt_plus_dM_dt = dE_GW_dt + dM_dt`. `b_5_Mdot` has an overall
negative factor and spin-dependent terms; it is not a positive magnitude
by definition and vanishes for zero spins. `PN_p_r.f_dr_dt` uses this
sum directly as the numerator of its inward drift ratio, without an
additional minus sign.

Evidence (descriptive behavior): `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.f_dE_GW_dt_and_dM_dt.f_compute_quantities`; `nrpypn/PN_p_r.py::PN_p_r.f_dr_dt`; corroboration: `nrpypn/tests/PN_dE_GW_dt_and_dM_dt.py::trusted_dict`.

### Bibliographic scope

The class and method docstrings attribute the flux formulas and a `b[7]`
correction to external references. The coefficient assignments, not the
module's “highest known” wording, decide which terms the code constructs.

Evidence (descriptive behavior): `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt`.

## Sources

- [PN_dE_GW_dt_and_dM_dt.py](../../../nrpypn/PN_dE_GW_dt_and_dM_dt.py) — `PN_dE_GW_dt_and_dM_dt.__init__`, `dE_GW_dt_OBKPSS2015_consts`, `f_dE_GW_dt_and_dM_dt`, and its nested `f_compute_quantities`.
- [PN_p_r.py](../../../nrpypn/PN_p_r.py) — `PN_p_r.f_Htot_xyplane_binary` and `f_dr_dt`.
- [tests/PN_dE_GW_dt_and_dM_dt.py](../../../nrpypn/tests/PN_dE_GW_dt_and_dM_dt.py) — `trusted_dict`.

## See Also

- Depends on: [Symbols and conventions](../symbols-and-conventions.md)
- See also: [Tangential momentum and frequency](tangential-momentum-and-frequency.md)
- See also: [Radial momentum](radial-momentum.md)
- Contrasts with: [Scientific evidence](../../validation/scientific-evidence.md)
- Validated by: [Expression regressions](../../validation/expression-regressions.md)
