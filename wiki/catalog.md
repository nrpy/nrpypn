# Catalog

> Keyword and scope index for normal leaves across `wiki/`. · Status: confirmed

Search this table with `rg -n -i -F '<term>' wiki/catalog.md` when router titles do not resolve a topic; never read the full table.

| Page | Scope | Query terms |
| --- | --- | --- |
| [Installation and Packaging](architecture/installation-and-packaging.md) | Distinguish installation instructions from declared package requirements. | pip, setup.py, requirements, Python compatibility, py.typed |
| [Calculation Overview](architecture/overview.md) | Trace symbolic expressions through numerical momentum evaluation. | module map, call sequence, package purpose, low eccentricity |
| [Cubic-in-Spin Hamiltonian](equations/hamiltonians/cubic-in-spin.md) | Distinguish the cubic-spin expression and corrected coefficient from its historical name. | H_SSS_3PN, 3.5PN, Levi, Steinhoff, Hergt, Schaefer, mass prefactor, -9/4 |
| [Nonspinning Hamiltonian](equations/hamiltonians/nonspinning.md) | Locate nonspinning Hamiltonian terms and their reduced-variable convention. | H_Newt, H_NS_1PN, H_NS_2PN, H_NS_3PN, reduced mass |
| [Spin-Orbit Hamiltonian](equations/hamiltonians/spin-orbit.md) | Locate spin-orbit terms that general momenta can expose. | H_SO, Omega, HS2011, p1 cross p2, center of mass, centre of mass |
| [Spin-Spin Hamiltonian](equations/hamiltonians/spin-spin.md) | Locate mixed-spin and self-spin Hamiltonian contributions. | H_SS_2PN, H_SS_S1S2_3PN, H_SS_S1sq_S2sq_3PN, S1 dot p2 |
| [Energy Flux and Mass Change](equations/orbital-quantities/fluxes.md) | Follow energy and mass fluxes into the radial-drift calculation. | PN_dE_GW_dt_and_dM_dt, x, balance, absorption |
| [Radial Momentum](equations/orbital-quantities/radial-momentum.md) | Follow inward radial drift and the closed and full-Hamiltonian momentum routes. | PN_p_r, dr_dt, alternative, matching PN order, in-plane spin |
| [Tangential Momentum and Orbital Frequency](equations/orbital-quantities/tangential-momentum-and-frequency.md) | Locate the quasicircular tangential-momentum and frequency series. | PN_p_t, PN_MOmega, a_2, a_7, truncation |
| [Symbols and Conventions](equations/symbols-and-conventions.md) | Separate mass ratio from separation and follow spin and momentum signs. | q, r, chi1U, S1U, n21U, p2U, inward drift, exact rational |
| [Command Line and TwoPunctures](usage/command-line-and-twopunctures.md) | Use the positional CLI and interpret its TwoPunctures sign mapping. | quasicirc, --help, par_b, par_P_plus, par_S_plus, no arguments |
| [Numerical Evaluation](usage/numerical-evaluation.md) | Evaluate momenta, circular frequency and chirp, and 1PN momentum response. | eval__P_t__and__P_r, eval_quasicircular_orbit, eval_small_eccentricity_response, num_eval, qmassratio |
| [Expression Regressions](validation/expression-regressions.md) | Compare stored reference values; generating values is not comparing them. | trusted_dict, compare_or_generate_trusted_results, DOCTEST_MODE, tolerance, NaN, fixed samples |
| [Scientific Corrections](validation/scientific-corrections.md) | Follow documented corrections and the downstream quantities they affect. | SS, SO, SSS, in-plane spin, corrected coefficients |
| [Scientific Evidence](validation/scientific-evidence.md) | Select evidence that can detect scientific errors missed by transcriptions. | independent derivation, symmetry, physical limits, publication agreement |
| [Static Analysis And CI](validation/static-analysis-and-ci.md) | Apply scoped checks; separate required scores from CI floors. | mypy, Pylint, 10.00, 9.5, Python 3.7.13, single_file_static_analysis.sh, full_nrpy_local_ci.sh, 9.91 |
