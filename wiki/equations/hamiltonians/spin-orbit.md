# Spin-Orbit Hamiltonian

> Locate spin-linear terms and distinguish general momenta from center-of-mass restrictions. · Status: confirmed
> Up: [Hamiltonians](index.md)

## Summary

`PN_Hamiltonian_SO` stores spin-orbit contributions separately. Each combines
an angular-velocity vector with each body's spin. A term that vanishes for
opposite momenta still belongs to the general Hamiltonian expression.

## Detail

### Contributions and exchange of body labels

The constructor accepts masses, both separation directions, both spin vectors,
both momentum vectors, and `r12`. It constructs `H_SO_1p5PN`, `H_SO_2p5PN`,
and `H_SO_3p5PN`. Each has the form

\[
H_{\rm SO}=\boldsymbol\Omega_1\cdot\mathbf S_1
+\boldsymbol\Omega_2\cdot\mathbf S_2,
\]

where the second angular-velocity expression is built by exchanging body
labels, including `n12U` with `n21U` and `p1U` with `p2U`. The routines
do not replace the independently supplied momenta by opposite vectors.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO.__init__`; corroboration: `nrpypn/NRPyPN_shortcuts.py::p1U`.

### Leading expression

The leading angular-velocity vector is implemented as

\[
\boldsymbol\Omega_1^{1.5\rm PN}
=\frac{\frac{3m_2}{2m_1}(\mathbf n_{12}\times\mathbf p_1)
-2(\mathbf n_{12}\times\mathbf p_2)}{r_{12}^2}.
\]

The method docstrings attribute the leading and next terms to Damour,
Jaranowski, and Schäfer, and the 3.5PN method to Hartung and Steinhoff.
The broader class docstring is not sufficient to attribute every term to
the leading-order reference.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO.f_H_SO_1p5PN.f_Omega1`.

Claim status: contested; contradiction: CONTR-0005.
See [CONTR-0005](../../contradictions.md#contr-0005) for deciding evidence and resolution.

### A term hidden by the center-of-mass restriction

`HS2011_Omega_SO_3p5PN_pt3` contains the contribution

\[
\Delta\boldsymbol\Omega_1=
\frac{(\mathbf n_{12}\cdot\mathbf p_2)(\mathbf p_2\cdot\mathbf p_2)}
{m_1m_2^3r_{12}^2}(\mathbf p_1\times\mathbf p_2).
\]

Its cross product vanishes when \(\mathbf p_2=-\mathbf p_1\), including
the shortcut-based quasicircular calculation. A comparison restricted to that
frame cannot detect omission of this term. The method docstring reports such
an omission in earlier transcriptions; the expression here establishes its
presence in this implementation, not correctness against the cited paper.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO.HS2011_Omega_SO_3p5PN_pt3`; corroboration: `nrpypn/NRPyPN_shortcuts.py::p1U`, `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`.

The registered `trusted_dict` provides references for the named SO expressions.
For the distinction between numerical comparison and scientific evidence, see
[Scientific evidence](../../validation/scientific-evidence.md).

## Sources

- [PN_Hamiltonian_SO.py](../../../nrpypn/PN_Hamiltonian_SO.py) — `PN_Hamiltonian_SO.__init__`, `f_H_SO_1p5PN`, `f_H_SO_2p5PN`, `HS2011_Omega_SO_3p5PN_pt3`, and `f_H_SO_3p5PN`.
- [NRPyPN_shortcuts.py](../../../nrpypn/NRPyPN_shortcuts.py) — derived momentum vectors.
- [eval_p_t_and_p_r.py](../../../nrpypn/eval_p_t_and_p_r.py) — `eval__P_t__and__P_r`.
- [tests/PN_Hamiltonian_SO.py](../../../nrpypn/tests/PN_Hamiltonian_SO.py) — `trusted_dict`.

## See Also

- Depends on: [Symbols and conventions](../symbols-and-conventions.md)
- See also: [Spin-spin](spin-spin.md)
- Validated by: [Expression regressions](../../validation/expression-regressions.md)
- Contrasts with: [Scientific evidence](../../validation/scientific-evidence.md)
