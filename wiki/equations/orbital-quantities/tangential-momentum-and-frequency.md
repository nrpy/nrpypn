# Tangential Momentum and Orbital Frequency

> Read the separation series and identify the coefficients used by the radial calculation. · Status: confirmed
> Up: [Orbital quantities](index.md)

## Summary

`PN_p_t` and `PN_MOmega` construct separate quasicircular separation series
using mass ratio and dimensionless spin components. Their coefficient
attributes share names, but belong to different expressions. The source
documents sign and cubic-spin choices that matter when comparing references.

## Detail

### Series and coefficient names

Writing \(Q=m_2/m_1\), the implemented series are

\[
p_t=\frac{Q}{(1+Q)^2\sqrt r}
\left(1+\sum_{k=2}^{7}\frac{a_k^{(t)}}{r^{k/2}}\right),\qquad
M\Omega=\frac{1}{r^{3/2}}
\left(1+\sum_{k=2}^{7}\frac{a_k^{(\Omega)}}{r^{k/2}}\right).
\]

The constructors take `(m1, m2, chi1U, chi2U, r)` and store `.p_t` or
`.MOmega`, together with their own `a_2` through `a_7`. For example,
\(a_2^{(t)}=2\), whereas
\(a_2^{(\Omega)}=-(3Q^2+5Q+3)/(2(1+Q)^2)\).
The defining module docstrings describe the series as including terms
through 3.5PN. Their leading factors use the unit-total-mass numerical
normalization described in [Symbols and conventions](../symbols-and-conventions.md).

Evidence (descriptive behavior): `nrpypn/PN_p_t.py::PN_p_t.f_p_t`; `nrpypn/PN_MOmega.py::PN_MOmega.f_MOmega`; `nrpypn/NRPyPN_shortcuts.py::num_eval`; corroboration: `nrpypn/tests/PN_p_t.py`, `nrpypn/tests/PN_MOmega.py::trusted_dict`.

### Tangential sign choice

`PN_p_t.p_t__a_5_thru_a_6` defaults `FixSignError=True`, giving
`SignFix = -1` for the first body's linear-spin term in `a_5`:

\[
-\frac{(13Q^3+60Q^2+116Q+72)\chi_{1z}}{16(1+Q)^4}.
\]

`f_p_t` calls this method with its default. The class constructor has no
`FixSignError` parameter. A later direct call to the coefficient method
changes coefficient attributes, but does not itself rebuild the stored
`.p_t` expression. The method docstring attributes the sign choice to a
comparison between bibliographic references; that attribution is not an
independent derivation of the sign.

Evidence (descriptive behavior): `nrpypn/PN_p_t.py::PN_p_t.p_t__a_5_thru_a_6`.

### Cubic-spin coefficients and radial use

`p_t__a_7` and `MOmega__a_7` contain cubic-spin terms and explicitly
relate their coefficients to the `-9/4` block in `PN_Hamiltonian_SSS`.
These are separately written formulas; neither class derives its expression
by differentiating that Hamiltonian at construction time. Their docstrings
report differences from cited printed expressions.

Evidence (descriptive behavior): `nrpypn/PN_p_t.py::PN_p_t.p_t__a_7`; `nrpypn/PN_MOmega.py::PN_MOmega.MOmega__a_7`; corroboration: `nrpypn/PN_Hamiltonian_SSS.py::PN_Hamiltonian_SSS.f_H_SSS_3PN.f_H_SSS_3PN_pt`.

In `PN_p_r.f_dr_dt`, the tangential series supplies \(dp_t/dr\) in the
circular-Hamiltonian derivative, and `.MOmega` supplies the flux input.
[Numerical Evaluation](../../usage/numerical-evaluation.md#tangential-evaluation-and-the-radial-method)
explains how the momentum evaluator uses the numerical `p_t` and `M Omega`.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::PN_p_r.f_dr_dt`, `nrpypn/PN_p_r.py::_circular_balance`, `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`.

### Nonspinning radial frequency and momentum response

At fixed initial separation $R=r/M$, the conservative response uses
$h=H/\mu$, $j=RP_t/\eta$, $w=-P_{\mathrm{in}}/\eta$, and $\eta=\mu/M$.
Here both momenta are divided by $M$, $P_{\mathrm{in}}>0$ points
inward, and the canonical time variable is $T=t/M$. On the circular
solution $w=0$, $h_R=0$, the radial derivatives hold $j$ fixed. With
$A=h_{RR}$, $G=h_{ww}$, and $L=h_{Rj}$, the radial frequency is
$\kappa=\sqrt{AG}$. Expand all terms consistently through 1PN. This gives
$M\Omega_\phi=R^{-3/2}[1+(\eta-3)/(2R)]$ and
$M\Omega_r=R^{-3/2}[1+(\eta-9)/(2R)]$. Also check the separately
expanded $AG=R^{-3}[1+(\eta-9)/R]$ for positive, resolved stiffness.
[Nonspinning Hamiltonian](../../../nrpypn/PN_Hamiltonian_NS.py) · [Response derivation in Python](../../../nrpypn/PN_small_eccentricity.py)

Evidence (descriptive behavior): `nrpypn/PN_small_eccentricity.py::_response_function`, `nrpypn/PN_small_eccentricity.py::eval_small_eccentricity_response`; corroboration: Ramos-Buades et al., arXiv:1810.00036v2, Eqs. (25)–(26) and (34)–(35).

For raw $M\Omega$ residual coefficients at the initial epoch, the forward
cosine and sine gains are $R L^2/(\eta A)$ and $-LG/(\eta\kappa)$.
Their strict 1PN values are $4[1+3(\eta-1)/(2R)]/(\eta R)$ and
$2[1+(\eta-5)/(2R)]/(\eta R)$. The additive correction multiplies
each observed-minus-secular coefficient by the negative of the separately
expanded inverse. In this raw frequency convention the canonical radial
gain differs at 1PN from the direct reading of Eq. (70) with its Newtonian
reference frequency. Applying Eqs. (32)–(33) and (41)–(42) and converting
the coordinate speed with $\delta(dR/dT)=G\delta w$ gives the canonical
gain. The derivation assumes small perturbations in the nonspinning weak
field. [Response derivation in Python](../../../nrpypn/PN_small_eccentricity.py) · [Ramos-Buades et al., Sec. III](https://arxiv.org/html/1810.00036v2#S3)

Evidence (descriptive behavior): `nrpypn/PN_small_eccentricity.py::_response_function`, `nrpypn/PN_small_eccentricity.py::small_eccentricity_correction`; corroboration: Ramos-Buades et al., arXiv:1810.00036v2, Eqs. (32)–(33) and (41)–(42).

## Sources

- [PN_p_t.py](../../../nrpypn/PN_p_t.py) — `PN_p_t.__init__`, `p_t__a_2_thru_a_4`, `p_t__a_5_thru_a_6`, `p_t__a_7`, and `f_p_t`.
- [PN_MOmega.py](../../../nrpypn/PN_MOmega.py) — `PN_MOmega.__init__`, `MOmega__a_2_thru_a_4`, `MOmega__a_7`, and `f_MOmega`.
- [PN_Hamiltonian_SSS.py](../../../nrpypn/PN_Hamiltonian_SSS.py) — `PN_Hamiltonian_SSS.f_H_SSS_3PN`.
- [PN_p_r.py](../../../nrpypn/PN_p_r.py) — `PN_p_r.f_dr_dt` and `_circular_balance`.
- [PN_Hamiltonian_NS.py](../../../nrpypn/PN_Hamiltonian_NS.py) — nonspinning ADM Hamiltonian through 1PN.
- [PN_small_eccentricity.py](../../../nrpypn/PN_small_eccentricity.py) — `_response_function`, `eval_small_eccentricity_response`, `small_eccentricity_correction`.
- [eval_p_t_and_p_r.py](../../../nrpypn/eval_p_t_and_p_r.py) — `eval__P_t__and__P_r`.
- [NRPyPN_shortcuts.py](../../../nrpypn/NRPyPN_shortcuts.py) — `num_eval`.
- [tests/PN_p_t.py](../../../nrpypn/tests/PN_p_t.py) — `trusted_dict`.
- [tests/PN_MOmega.py](../../../nrpypn/tests/PN_MOmega.py) — `trusted_dict`.
- [Ramos-Buades et al., arXiv:1810.00036v2](https://arxiv.org/html/1810.00036v2) — Sec. III, conservative 1PN frequency response.

## See Also

- Depends on: [Symbols and conventions](../symbols-and-conventions.md)
- See also: [Cubic in spin](../hamiltonians/cubic-in-spin.md)
- See also: [Radial momentum](radial-momentum.md)
- Example: [Numerical evaluation](../../usage/numerical-evaluation.md)
- Validated by: [Expression regressions](../../validation/expression-regressions.md)
