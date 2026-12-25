# Symbols and Conventions

> Resolve notation before substituting into the symbolic expressions. · Status: confirmed
> Up: [Equations](index.md)

## Summary

Read `q` in its defining module: it can denote separation or the mass ratio.
The numerical evaluator normalizes total mass and converts dimensionless spins
to spin angular momenta. Hamiltonian classes can accept independent body
momenta; the quasicircular evaluation path supplies additional frame and sign
choices.

## Detail

### Separation and mass ratio

The global `r` and `q` in `NRPyPN_shortcuts` are separation symbols: `num_eval`
substitutes `nr` for both. By contrast, local `q = m2 / m1` in `PN_p_t`,
`PN_MOmega`, and the closed radial expression denotes mass ratio. In this KB,
\(Q=m_2/m_1\) denotes that ratio when separation and mass ratio occur together.
The numerical input is named `qmassratio`; see
[Numerical Evaluation](../usage/numerical-evaluation.md#lower-level-substitution-behavior)
for the enforced domain and spin-norm checks in `num_eval`.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; `nrpypn/PN_p_t.py::PN_p_t.f_p_t`; `nrpypn/PN_MOmega.py::PN_MOmega.MOmega__a_2_thru_a_4`; `nrpypn/PN_p_r.py::PN_p_r.f_p_r`.

### Mass and spin normalization

For numerical evaluation, the substitutions are

\[
m_1=\frac{1}{1+Q},\qquad m_2=\frac{Q}{1+Q},\qquad
m_1+m_2=1,\qquad \mathbf S_A=m_A^2\boldsymbol\chi_A.
\]

`S1U` and `S2U` represent spin angular momenta in the Hamiltonians, whereas
`chi1U` and `chi2U` supply dimensionless spin components to the orbital series.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO.__init__`; corroboration: `nrpypn/PN_dE_GW_dt_and_dM_dt.py::PN_dE_GW_dt_and_dM_dt.dE_GW_dt_OBKPSS2015_consts`.

The numerical entry points enforce \(M=m_1+m_2=1\) with dimensionless
separation \(r=r_{\rm phys}/M\), and `PN_Hamiltonian_NS`, `PN_p_t`,
`PN_MOmega`, and `PN_p_r` document this unit-total-mass convention explicitly.
The symbolic class constructors themselves do not enforce numerical bounds on
their symbolic arguments.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; `nrpypn/PN_Hamiltonian_NS.py::PN_Hamiltonian_NS`; `nrpypn/PN_p_t.py::PN_p_t`; `nrpypn/PN_MOmega.py::PN_MOmega`; `nrpypn/PN_p_r.py::PN_p_r.f_p_r`.

### Direction vectors and momentum restrictions

The spin Hamiltonian docstrings define
\(\mathbf n_{12}=(\mathbf x_1-\mathbf x_2)/r_{12}\) and
\(\mathbf n_{21}=-\mathbf n_{12}\). The shortcuts set
`n12U = nU`, `n21U = -nU`, `p1U = pU`, and `p2U = -pU` componentwise.
The spin Hamiltonian constructors themselves receive `p1U` and `p2U`
independently; supplying the shortcuts is what restricts those expressions to
opposite momenta.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::n12U`; `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO`; corroboration: `nrpypn/PN_Hamiltonian_SS.py::PN_Hamiltonian_SS.__init__`, `nrpypn/PN_Hamiltonian_SSS.py::PN_Hamiltonian_SSS.__init__`.

In `PN_p_r.f_Htot_xyplane_binary`, `_plane_hamiltonian` passes the exact
canonical plane vectors \(\mathbf n_{12}=(1,0,0)\),
\(\mathbf n_{21}=(-1,0,0)\), \(\mathbf p_1=(-P_r,P_t,0)\), and
\(\mathbf p_2=(P_r,-P_t,0)\) directly to the Hamiltonian constructors. Thus
positive `Pr` points inward for body 1 on the positive x-axis, and `dr_dt`
denotes \(-dr/dt\), not the outward separation velocity. Supplying shortcut
aliases, independent direction symbols, or exact numeric vectors produces
this same fixed-frame orientation.

Evidence (descriptive behavior): `nrpypn/PN_p_r.py::_plane_hamiltonian`; corroboration: `nrpypn/quasicirc.py::main`.

### Vector operations

`dot` sums component products, `cross` uses the three-dimensional Levi-Civita
symbol, and `div(a, b)` constructs an exact SymPy rational. These helpers do
not normalize vectors or insert a curved-space metric.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::dot`; `nrpypn/NRPyPN_shortcuts.py::cross`; `nrpypn/NRPyPN_shortcuts.py::div`.

## Sources

- [NRPyPN_shortcuts.py](../../nrpypn/NRPyPN_shortcuts.py) — global symbol declarations, derived vectors, `dot`, `cross`, `div`, and `num_eval`.
- [PN_Hamiltonian_NS.py](../../nrpypn/PN_Hamiltonian_NS.py) — `PN_Hamiltonian_NS` unit-total-mass `q = r/(m1+m2)` docstring.
- [PN_p_t.py](../../nrpypn/PN_p_t.py) — `PN_p_t` class docstring and `f_p_t`.
- [PN_MOmega.py](../../nrpypn/PN_MOmega.py) — `PN_MOmega` class docstring and `MOmega__a_2_thru_a_4`.
- [PN_p_r.py](../../nrpypn/PN_p_r.py) — `_plane_hamiltonian`, `PN_p_r.f_Htot_xyplane_binary`, `f_dr_dt`, and `f_p_r`.
- [PN_Hamiltonian_SO.py](../../nrpypn/PN_Hamiltonian_SO.py) — `PN_Hamiltonian_SO` parameter docstring and `__init__`.
- [PN_Hamiltonian_SS.py](../../nrpypn/PN_Hamiltonian_SS.py) — `PN_Hamiltonian_SS.__init__`.
- [PN_Hamiltonian_SSS.py](../../nrpypn/PN_Hamiltonian_SSS.py) — `PN_Hamiltonian_SSS.__init__`.
- [PN_dE_GW_dt_and_dM_dt.py](../../nrpypn/PN_dE_GW_dt_and_dM_dt.py) — `PN_dE_GW_dt_and_dM_dt.dE_GW_dt_OBKPSS2015_consts`.
- [eval_p_t_and_p_r.py](../../nrpypn/eval_p_t_and_p_r.py) — `eval__P_t__and__P_r`.
- [quasicirc.py](../../nrpypn/quasicirc.py) — `main`, frame and momentum instructions.

## See Also

- Depends on: [Numerical evaluation](../usage/numerical-evaluation.md)
- See also: [Radial momentum](orbital-quantities/radial-momentum.md)
- Contrasts with: [Scientific evidence](../validation/scientific-evidence.md)
