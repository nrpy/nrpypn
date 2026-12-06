# Cubic-in-Spin Hamiltonian

> Interpret the SSS name and trace the implemented coefficient into orbital quantities. · Status: confirmed
> Up: [Hamiltonians](index.md)

## Summary

`PN_Hamiltonian_SSS` implements the leading cubic-spin expression under
the retained attribute name `H_SSS_3PN`. Its docstrings distinguish that name
from the rapidly rotating-body PN classification and explain a coefficient
change shared by related orbital expressions.

## Detail

### Identifier versus PN classification

The constructor calls `f_H_SSS_3PN` and stores `H_SSS_3PN`. The module,
class, and method docstrings describe this as the leading cubic-in-spin term,
3.5PN for rapidly rotating bodies, while retaining the tutorial's `3PN`
label in identifiers. The suffix alone should not determine PN ordering.
This classification is the repository's stated interpretation; references
in its docstrings are bibliographic attributions rather than independent
verification of the derivation.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SSS.py::PN_Hamiltonian_SSS`.

### Coefficient and body exchange

The nested `f_H_SSS_3PN_pt` builds one contribution; `f_H_SSS_3PN` adds
the contribution with body labels exchanged. In the first contribution, the
block with an explicit `m1/m2` factor is

\[
-\frac{9m_1}{4m_2}\frac{1}{m_1^2r^4}
\left[\mathbf S_1^2\,\mathbf S_2\cdot(\mathbf n\times\mathbf p_2)
+2(\mathbf S_1\cdot\mathbf n)\,
\mathbf S_2\cdot(\mathbf S_1\times\mathbf p_2)
-5(\mathbf S_1\cdot\mathbf n)^2\,
\mathbf S_2\cdot(\mathbf n\times\mathbf p_2)\right].
\]

Thus its coefficient before the common denominator is `-9*m1/(4*m2)`.
The class docstring reports `-3/2` instead of `-9/4` in earlier
transcriptions of that factor. Code establishes which expression is used
here; the docstring's account of the cited equations does not itself
establish which printed derivation is correct.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SSS.py::PN_Hamiltonian_SSS.f_H_SSS_3PN.f_H_SSS_3PN_pt`; corroboration: `README.md::Validation`.

The class docstring separately reports that Hergt and Schaefer,
arXiv:0809.2208, Eq. 2.13 prints prefactor `3*m2/(4*m1)` where
`3*m1/(4*m2)` is needed to reproduce Levi and Steinhoff, Eq. 3.12. This
reciprocal mass-prefactor warning is distinct from the `-3/2` to `-9/4`
grouping history above. Equal-mass comparisons cannot distinguish those
reciprocal ratios. The publications have not been independently checked here;
this page preserves the module's account rather than confirming a printed error.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SSS.py::PN_Hamiltonian_SSS`.

### Related orbital expressions

`PN_p_t.p_t__a_7`, `PN_MOmega.MOmega__a_7`, and `PN_p_r.f_p_r`
explicitly attribute their cubic-spin changes to this Hamiltonian coefficient.
Their closed expressions are written separately; changing the Hamiltonian
alone does not regenerate those formulas. In contrast, the radial module
constructs `Htot_xyplane_binary` by adding `H_SSS_3PN` and its other
Hamiltonian contributions directly.

Evidence (descriptive behavior): `nrpypn/PN_p_t.py::PN_p_t.p_t__a_7`; `nrpypn/PN_MOmega.py::PN_MOmega.MOmega__a_7`; `nrpypn/PN_p_r.py::PN_p_r.f_p_r`; corroboration: `README.md::Validation`.

The numerical `trusted_dict` contains a reference for `H_SSS_3PN`.
Regression agreement with that value checks the stored expression, not the
coefficient's scientific derivation.

## Sources

- [PN_Hamiltonian_SSS.py](../../../nrpypn/PN_Hamiltonian_SSS.py) — module and class docstrings, `PN_Hamiltonian_SSS.__init__`, and `f_H_SSS_3PN`.
- [PN_p_t.py](../../../nrpypn/PN_p_t.py) — `PN_p_t.p_t__a_7`.
- [PN_MOmega.py](../../../nrpypn/PN_MOmega.py) — `PN_MOmega.MOmega__a_7`.
- [PN_p_r.py](../../../nrpypn/PN_p_r.py) — `PN_p_r.f_Htot_xyplane_binary` and `f_p_r`.
- [README.md](../../../README.md) — `Validation`.
- [tests/PN_Hamiltonian_SSS.py](../../../nrpypn/tests/PN_Hamiltonian_SSS.py) — `trusted_dict`.

## See Also

- See also: [Spin-spin](spin-spin.md)
- See also: [Tangential momentum and frequency](../orbital-quantities/tangential-momentum-and-frequency.md)
- See also: [Radial momentum](../orbital-quantities/radial-momentum.md)
- Contrasts with: [Scientific evidence](../../validation/scientific-evidence.md)
