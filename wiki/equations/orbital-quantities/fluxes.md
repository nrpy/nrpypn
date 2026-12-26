# Energy Flux and Mass Change

> Identify the implemented frequency expansion and the flux combination used for radial drift. · Status: confirmed
> Up: [Orbital quantities](index.md)

## Summary

`PN_dE_GW_dt_and_dM_dt` constructs gravitational-wave energy flux, black-hole
horizon mass flux, and their sum as separate expressions. The radial
calculation uses the sum. The quasicircular energy flux includes
nonspinning terms through 3.5PN, spin-orbit terms through 4PN, and
spin-spin terms through 2PN. The 3PN and 4PN spin-orbit tails enter
`b[6]` and `b[8]`, and the 3.5PN spin-orbit terms enter `b[7]`.
The energy flux omits higher spin-spin terms, 3.5PN cubic-in-spin terms,
and 4PN nonspinning terms. The separate horizon flux includes leading
2.5PN Kerr absorption for arbitrary spin orientations.

Evidence (descriptive behavior): `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.f_dE_GW_dt_and_dM_dt`, `nrpypn/PN_p_r.py::PN_p_r.f_dr_dt`.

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

The method returns `nu`, `delta`, `l`, `chi_a`, `chi_s`, `s_l`, `sigma_l`,
the total mass `m`, and the individual dimensionless spins `chi1U` and
`chi2U` in that order. Its `_n12U` parameter is unused.
The orbital normal is set internally.
Passing a differently oriented separation vector does not rotate this flux
formula. Spin dot products in `b[4]` also retain dependence beyond the
z projections.

Evidence (descriptive behavior): `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.dE_GW_dt_OBKPSS2015_consts`; corroboration: `nrpypn/PN_p_r.py::PN_p_r.f_Htot_xyplane_binary`.

### Mass change and the summed flux

Writing `b_5_Mdot` as \(b_5^{(M)}\), the implementation defines

\[
\dot M=\frac{32}{5}\nu^2x^5b_5^{(M)}x^{5/2},\qquad
b_5^{(M)}=-\frac{1}{4}\sum_{A=1}^{2}\left(\frac{m_A}{M}\right)^3
(\boldsymbol\chi_A\cdot\mathbf l)\left[
1+\frac{9}{8}|\boldsymbol\chi_A|^2
+\frac{15}{8}(\boldsymbol\chi_A\cdot\mathbf l)^2
\right],
\]

where \(M=m_1+m_2\) and \(\boldsymbol\chi_A=\mathbf S_A/m_A^2\). This
formula gives the orbit-averaged circular Newtonian-tide leading 2.5PN
spinning Kerr horizon absorption for arbitrary spin orientations from
Chatziioannou, Poisson, and Yunes (2013, `arXiv:1211.1686`, Eqs. 101, 102,
and 106a, dropping higher-order magnetic terms at leading 2.5PN spinning
order). For spins aligned or antialigned with \(\mathbf l\)
(\(\chi_{Ax}=\chi_{Ay}=0\)), the bracket reduces to
\(1+3(\boldsymbol\chi_A\cdot\mathbf l)^2\), matching Poisson (2004,
`arXiv:gr-qc/0407050`, Eq. 9.48) and Ajith et al. (2011, `arXiv:0709.0093v3`,
Eq. A.14); for purely in-plane spins (\(\boldsymbol\chi_A\cdot\mathbf l=0\))
or zero spins, \(b_5^{(M)}\) vanishes identically. The summed expression adds
`b_5_Mdot` to `b[5]`, so its construction gives
`dE_GW_dt_plus_dM_dt = dE_GW_dt + dM_dt`. `b_5_Mdot` has an overall negative
factor and is not a positive magnitude by definition (prograde spins give
negative \(\dot M\) and retrograde spins give positive \(\dot M\)).
`PN_p_r.f_dr_dt` uses this sum directly as the numerator of its inward drift
ratio, without an additional minus sign.

Evidence (descriptive behavior): `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.f_dE_GW_dt_and_dM_dt`; `nrpypn/PN_p_r.py::PN_p_r.f_dr_dt`; corroboration: `nrpypn/tests/PN_dE_GW_dt_and_dM_dt.py::trusted_dict`.

### Bibliographic scope

The module, class, and method docstrings attribute `dE_GW_dt` (with its
`b[7]` correction) to `arXiv:1502.01747` and Blanchet (2014), distinguish
the original tutorial notebook's aligned-spin `dM_dt` restriction from this
module's arbitrary-orientation extension, and cite Chatziioannou, Poisson,
and Yunes (2013, `arXiv:1211.1686`, Eqs. 101, 102, and 106a), Poisson (2004,
`arXiv:gr-qc/0407050`, Eq. 9.48), and Ajith et al. (2011, `arXiv:0709.0093v3`,
Eq. A.14). `f_dE_GW_dt_and_dM_dt` computes the horizon coefficient once
and `f_compute_quantities` uses it for the mass flux and the sum.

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
