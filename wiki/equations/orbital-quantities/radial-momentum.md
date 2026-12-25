# Radial Momentum

> Follow inward drift and distinguish the closed radial expression from the full-Hamiltonian approximation. · Status: confirmed
> Up: [Orbital quantities](index.md)

## Summary

`PN_p_r` builds an instantaneous orbital-plane Hamiltonian and obtains
inward radial drift from energy balance. It provides a default closed
expression and an alternative based on Hamiltonian momentum derivatives.
Comparisons need the same frame, normalization, and expansion order;
pointwise equality of the unexpanded expressions is not promised.

## Detail

### Hamiltonian assembly and inward sign

`f_Htot_xyplane_binary` adds the nonspinning, spin-orbit, spin-spin, and
cubic-spin contributions and assumes unit total mass \(M=m_1+m_2=1\) with
dimensionless separation \(r=r_{\rm phys}/M\). `_plane_hamiltonian` passes the
exact canonical plane vectors \(\mathbf n_{12}=(1,0,0)\),
\(\mathbf n_{21}=(-1,0,0)\), \(\mathbf p_1=(-P_r,P_t,0)\), and
\(\mathbf p_2=(P_r,-P_t,0)\) directly to each Hamiltonian constructor,
avoiding pattern-substitution collisions on numeric direction or momentum
inputs. It stores the result as
`Htot_xyplane_binary`, denoted \(H\) below. Positive `Pr` is inward for
body 1 at positive x, and `dr_dt` means \(v_{\rm in}=-dr/dt\).

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::_plane_hamiltonian`, `nrpypn/PN_p_r.py::PN_p_r.f_Htot_xyplane_binary`; `nrpypn/NRPyPN_shortcuts.py`; corroboration: `nrpypn/quasicirc.py::main`.

### Circular derivative and flux balance

Writing \(H_0(r,P_t)=H|_{P_r=0}\), the drift calculation constructs

\[
D=\left.\frac{\partial H_0}{\partial r}\right|_{P_t}
+\frac{\partial H_0}{\partial P_t}\frac{dp_t(r)}{dr},\qquad
v_{\rm in}=\frac{\dot E_{\rm GW}+\dot M}{D}.
\]

`f_dr_dt` obtains `p_t(r)` and `MOmega(r)` from their expression classes,
then uses `dE_GW_dt_plus_dM_dt` for the numerator. The returned symbolic
drift can still contain `Pt`: the numerical evaluator supplies its value
after evaluating the tangential series. This differentiation holds supplied
masses and spins fixed; it does not include spin evolution along an orbit.
The inward-positive interpretation applies when the evaluated ratio is
positive; the symbolic `f_dr_dt` method does not enforce positivity, whereas
the numerical evaluators `eval__P_t__and__P_r` and `eval_quasicircular_orbit`
require positive frequency, circular energy derivative, and total flux.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::_circular_balance`, `nrpypn/PN_p_r.py::PN_p_r.f_dr_dt`; corroboration: `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`, `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.f_dE_GW_dt_and_dM_dt`.

### Numerical chirp

Let $R=r/M$, $T=t/M$, and $W=M\Omega_\phi$ with fixed $M=m_1+m_2$.
At zero radial momentum let $D=H_R+H_{P_t}p_t'(R)$, evaluated on the
circular sequence. The combined signed flux is $F=\dot E_{\mathrm{GW}}+
\dot M$ in units of $d(E/M)/dT$. The circular evaluator returns the inward
speed $F/D$ and chirp $dW/dT=-W'(R)F/D$. As in `f_dr_dt`, both
derivatives hold the spin components in the instantaneous orbital frame fixed.
It uses the 3.5PN circular momentum and frequency, the assembled plane
Hamiltonian, and the implemented flux including the mass term. It evaluates
the composed ratio without re-expansion. In the Newtonian limit the chirp is
$(96/5)\eta W^{11/3}$. Formally re-expanding the nonspinning result in
$x=W^{2/3}$ gives the relative 1PN term $-(743/336+11\eta/4)x$, as
follows from the energy, flux, and energy balance in Blanchet's
Eqs. (380), (486), and (450).
[Evaluator](../../../nrpypn/eval_quasicircular_orbit.py) · [Radial drift](../../../nrpypn/PN_p_r.py) · [Blanchet, Eq. (450)](https://arxiv.org/html/1310.1528v6#S3.E450)

Evidence (descriptive behavior): `nrpypn/eval_quasicircular_orbit.py::_circular_expressions`, `nrpypn/eval_quasicircular_orbit.py::eval_quasicircular_orbit`, `nrpypn/PN_p_r.py::_circular_balance`; corroboration: Blanchet, arXiv:1310.1528v6, Eqs. (380), (450), and (486).

For nonspinning and aligned spins the chirp is a weak-field slow-inspiral
estimate.
Spins with in-plane components fixed in an inertial frame rotate relative to
the orbital frame, so for them the chirp is neither the orbit-averaged nor the
instantaneous $dW/dT$. With $X_A=m_A/M$, its relative 2PN spin-spin term
differs from the orbit average by
$-\tfrac{9}{2}[(X_1\chi_{1x}+X_2\chi_{2x})^2-(X_1\chi_{1y}+X_2\chi_{2y})^2]x^2$,
which changes sign when the in-plane spins turn by $90^\circ$.

Evidence (descriptive behavior): `nrpypn/eval_quasicircular_orbit.py::_circular_expressions`; corroboration: `nrpypn/PN_MOmega.py::PN_MOmega.f_MOmega`, `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.f_dE_GW_dt_and_dM_dt`.

The chirp also omits the conservative change of $W$ caused by the torque of
the 2PN spin-spin Hamiltonian as the orbit turns relative to these spins. At
zero radial momentum its leading rate is
$dW/dT=-3R^{-5}(X_1\chi_{1x}+X_2\chi_{2x})(X_1\chi_{1y}+X_2\chi_{2y})$,
whose magnitude exceeds the Newtonian chirp $(96/5)\eta R^{-11/2}$ at large
$R$ when it is nonzero. It oscillates at twice the orbital frequency and
averages to zero over an orbit.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SS.py::PN_Hamiltonian_SS.f_H_SS_2PN`; corroboration: `nrpypn/PN_Hamiltonian_NS.py::PN_Hamiltonian_NS.f_H_Newt__H_NS_1PN__H_NS_2PN`.

### Alternative based on Hamiltonian derivatives

Setting `use_alternative_approach_for_p_r=True` selects
`f_p_r_alternative__use_fullHam`, which constructs

\[
p_r\approx\frac{v_{\rm in}-A}{B},\qquad
A=\left.\frac{\partial H}{\partial P_r}\right|_{P_r=0},\qquad
B=\left.\frac{\partial^2 H}{\partial P_r^2}\right|_{P_r=0}.
\]

This uses the linear-in-\(P_r\) expansion of the Hamiltonian velocity
relation. “Full” refers to the assembled, finite-order Hamiltonian and the
unexpanded derivative ratio; it is not an exact solution of the nonlinear
Hamilton equation, nor an all-order Hamiltonian. The class docstring
explicitly says this route does not consistently truncate higher-order terms.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::PN_p_r.f_p_r_alternative__use_fullHam`; `nrpypn/PN_p_r.py::PN_p_r.__init__`; corroboration: `nrpypn/tests/PN_p_r_AlternativeTrue.py::trusted_dict`.

### Closed expression and comparison order

The default `f_p_r` delegates to `_closed_form_p_r` to compute
`p_r_num / p_r_den`. Its numerator starts
with `-self.dr_dt`, followed by in-plane-spin groups multiplying
\(r^{-7/2}\) and \(r^{-4}\). Its denominator starts with
\(-(1+Q)^2/Q\), where \(Q=m_2/m_1\). These leading signs give the
Newtonian reduction \(p_r\approx Qv_{\rm in}/(1+Q)^2\) when the spin
groups and inverse-separation corrections are omitted.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::_closed_form_p_r`, `nrpypn/PN_p_r.py::PN_p_r.f_p_r`; corroboration: `nrpypn/PN_Hamiltonian_NS.py::PN_Hamiltonian_NS.f_H_Newt__H_NS_1PN__H_NS_2PN`.

The `f_p_r` docstring reports that its in-plane-spin signs and cubic-spin
factors agree with the alternative route through the orders retained.
It uses `(5*q+3)` and `(3*q+5)` in the cubic-spin numerator group and
relates them to the SSS coefficient. This is a repository claim about
matching-order expressions, not a promise that the unexpanded ratios are
identical. To examine that claim, impose the same shortcut frame,
\(m_1+m_2=1\), \(\mathbf S_A=m_A^2\boldsymbol\chi_A\), and tangential
series in both routes, then expand to a common inverse-separation order.
Their separate numerical reference dictionaries do not perform that symbolic
matching or independently establish a scientific derivation.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::PN_p_r.f_p_r`; corroboration: `nrpypn/tests/PN_p_r_AlternativeFalse.py`, `nrpypn/tests/PN_p_r_AlternativeTrue.py::trusted_dict`, `nrpypn/PN_Hamiltonian_SSS.py::PN_Hamiltonian_SSS.f_H_SSS_3PN`.

This page does not independently verify the cited paper's sign convention.

## Sources

- [PN_p_r.py](../../../nrpypn/PN_p_r.py) — `_plane_hamiltonian`, `_circular_balance`, `_closed_form_p_r`, `PN_p_r.__init__`, `f_Htot_xyplane_binary`, `f_dr_dt`, `f_p_r_alternative__use_fullHam`, `f_p_r`, and module `__main__` comparisons.
- [NRPyPN_shortcuts.py](../../../nrpypn/NRPyPN_shortcuts.py) — derived vectors and `num_eval`.
- [quasicirc.py](../../../nrpypn/quasicirc.py) — `main`, frame and momentum instructions.
- [eval_p_t_and_p_r.py](../../../nrpypn/eval_p_t_and_p_r.py) — `eval__P_t__and__P_r`.
- [eval_quasicircular_orbit.py](../../../nrpypn/eval_quasicircular_orbit.py) — `_circular_expressions`, `eval_quasicircular_orbit`.
- [PN_dE_GW_dt_and_dM_dt.py](../../../nrpypn/PN_dE_GW_dt_and_dM_dt.py) — `PN_dE_GW_dt_and_dM_dt.f_dE_GW_dt_and_dM_dt`.
- [PN_MOmega.py](../../../nrpypn/PN_MOmega.py) — `PN_MOmega.f_MOmega`.
- [PN_Hamiltonian_NS.py](../../../nrpypn/PN_Hamiltonian_NS.py) — `PN_Hamiltonian_NS.f_H_Newt__H_NS_1PN__H_NS_2PN`.
- [PN_Hamiltonian_SS.py](../../../nrpypn/PN_Hamiltonian_SS.py) — `PN_Hamiltonian_SS.f_H_SS_2PN`.
- [PN_Hamiltonian_SSS.py](../../../nrpypn/PN_Hamiltonian_SSS.py) — `PN_Hamiltonian_SSS.f_H_SSS_3PN`.
- [tests/PN_p_r_AlternativeFalse.py](../../../nrpypn/tests/PN_p_r_AlternativeFalse.py) — `trusted_dict`.
- [tests/PN_p_r_AlternativeTrue.py](../../../nrpypn/tests/PN_p_r_AlternativeTrue.py) — `trusted_dict`.
- [Blanchet, arXiv:1310.1528v6](https://arxiv.org/html/1310.1528v6) — Eqs. (380), (450), and (486): energy, energy balance, and flux.

## See Also

- Depends on: [Symbols and conventions](../symbols-and-conventions.md)
- Depends on: [Tangential momentum and frequency](tangential-momentum-and-frequency.md)
- Depends on: [Fluxes](fluxes.md)
- Example: [Numerical evaluation](../../usage/numerical-evaluation.md)
- See also: [Spin-spin](../hamiltonians/spin-spin.md)
- Validated by: [Expression regressions](../../validation/expression-regressions.md)
