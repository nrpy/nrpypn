# Contradictions

> Register of active contested and stale NRPyPN KB claims. · Status: confirmed

Active source discrepancies and unreconciled drift are tracked below. An entry records a discrepancy between sources; it does not by itself establish a scientific error or request a source patch.

## Rules

- Follow [KB Rules](SCHEMA.md#contradiction-rules): keep only `contested` and `stale` claims in `## Register`, each paired with a `### CONTR-XXXX` subsection and an inline marker on every affected leaf.
- Look up one entry with `rg -n -F '| CONTR-0001 |' wiki/contradictions.md` and read its subsection.
- Retire resolved entries in the resolving commit after the affected leaves are reconciled and their `#contr-*` links removed. Retired IDs: none.

## Register

| ID | Claim status | Affected pages | Summary |
| --- | --- | --- | --- |
| CONTR-0001 | contested | [Static Analysis](validation/static-analysis-and-ci.md) | Pylint floors `9.5` (CI) and `9.91` (local scripts) do not enforce new-file `10.00` or no-regression. |
| CONTR-0002 | contested | [Numerical Evaluation](usage/numerical-evaluation.md) | `num_eval` is annotated `float` but returns a SymPy expression through `cast`. |
| CONTR-0003 | contested | [Nonspinning](equations/hamiltonians/nonspinning.md) | NS docstring says `nU` points from body 1 to 2; the shared caller passes `nU = n12U` (2 to 1). |
| CONTR-0004 | contested | [Spin-Spin](equations/hamiltonians/spin-spin.md) | `f_H_SS_S1sq_S2sq_3PN` docstring says spin-orbit; its expression is quadratic in spin. |
| CONTR-0005 | contested | [Spin-Orbit](equations/hamiltonians/spin-orbit.md) | SO class credits DJS through 3.5PN; `f_H_SO_3p5PN` credits Hartung and Steinhoff. |
| CONTR-0006 | contested | [Static Analysis](validation/static-analysis-and-ci.md) | CI step calls references "original implementation"; spinning cases were regenerated after corrections. |

### CONTR-0001

- Competing sources & authority: `AGENTS.md` and `coding_style.md` (`## Static Analysis Configuration`: new handwritten files `10.00/10.00`, existing files no regression) versus `.pylintrc`/`.pylintrc_python36` (`fail-under=10`), `.github/single_file_static_analysis.sh` and `.github/full_nrpy_local_ci.sh` (`9.91`), and `.github/workflows/main.yml` (`9.5`). Governance decides the requirement; the floors describe enforcement only. The page is `contested` because this gap decides which checks suffice.
- Recheck trigger: edits to the score rule, either `.pylintrc*`, either local script, or the `main.yml` Pylint step (exact-file authorization required).
- Resolution check: inspect all enforcement points for base-revision new-versus-existing classification, `10.00` for new files, no regression for existing files, and rejection of unparseable scores.

Evidence (normative rule): `AGENTS.md::Agent Working Rules`, `coding_style.md::Static Analysis Configuration`; corroboration: `.github/workflows/main.yml::pylint_score`, `.github/single_file_static_analysis.sh::pylint_score`.

### CONTR-0002

- Competing sources & authority: the `num_eval` return annotation (`float`) versus its substituted SymPy expression returned through `typing.cast`, which can keep unregistered free symbols. The return expression decides behavior; no Python-float guarantee holds at this level, and `eval__P_t__and__P_r` converts both outputs with `float` itself.
- Recheck trigger: edits to the `num_eval` annotation, substitutions, or return conversion.
- Resolution check: call `num_eval` on a SymPy integer and on an unregistered free symbol; require an accurate declared return type, or explicit conversion with a defined rejection of unresolved symbols, and keep the outer evaluator's `float` conversion.

Evidence (descriptive behavior): `nrpypn/NRPyPN_shortcuts.py::num_eval`; corroboration: `nrpypn/eval_p_t_and_p_r.py::eval__P_t__and__P_r`.

### CONTR-0003

- Competing sources & authority: the `PN_Hamiltonian_NS` parameter docstring (`nU` from body 1 to body 2) versus the shared caller, which passes `nU = n12U`, with `n12U` pointing from body 2 to body 1 in `NRPyPN_shortcuts.py` and `PN_Hamiltonian_SO.py`. The shared substitutions decide the assembled calculation's direction; the wording difference alone establishes no nonspinning sign error, and no equation changes merely to align the wording.
- Recheck trigger: edits to direction docstrings, `make_replacements`, or any direction-dependent expression.
- Resolution check: trace `nU` through `f_Htot_xyplane_binary`, state the class convention explicitly, and evaluate each stored nonspinning Hamiltonian with `nU` replaced by `-nU` before extending the convention to signed terms.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_NS.py::PN_Hamiltonian_NS`; `nrpypn/NRPyPN_shortcuts.py::n12U`; `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO`; corroboration: `nrpypn/PN_p_r.py::PN_p_r.f_Htot_xyplane_binary`.

### CONTR-0004

- Competing sources & authority: the `f_H_SS_S1sq_S2sq_3PN` docstring, which calls its term spin-orbit, versus its nested `f_H_SS_particle` expression and the `H_SS_S1sq_S2sq_3PN` assignment, which are quadratic in spin and added separately from the spin-orbit terms. The spin degree of the expression decides the classification; the label does not change the equation.
- Recheck trigger: edits to that method's docstring or expression.
- Resolution check: scale both spins by a common factor lambda and confirm the expression scales as lambda squared, then require the method description to name self-spin terms. This check does not verify the cited publication.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SS.py::f_H_SS_S1sq_S2sq_3PN.f_H_SS_particle`; corroboration: `nrpypn/PN_p_r.py::PN_p_r.f_Htot_xyplane_binary`.

### CONTR-0005

- Competing sources & authority: the `PN_Hamiltonian_SO` class docstring, which attributes the terms through 3.5PN to DJS, versus the `f_H_SO_3p5PN` docstring, which names Hartung and Steinhoff. The per-method references decide the repository's attribution; external bibliographic verification lies outside this evidence and is distinct from checking coefficients.
- Recheck trigger: edits to the class or method reference text.
- Resolution check: compare the class attribution with each defining method, make the class description match the explicit method references, and consult a stable publication before calling the attribution verified.

Evidence (descriptive behavior): `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO`; `nrpypn/PN_Hamiltonian_SO.py::PN_Hamiltonian_SO.f_H_SO_3p5PN`.

### CONTR-0006

- Competing sources & authority: the final step name in `.github/workflows/main.yml`, which calls the references values from the original implementation, versus the comments preceding `case_dict` in `test_results_against_trusted`, which document spinning references regenerated after coefficient and sign corrections. The evaluator comments decide provenance; read the workflow label as historical wording, not a guarantee of unchanged or independent references.
- Recheck trigger: edits to the step name, the reference values, or their comments.
- Resolution check: compare the workflow label with the evaluator comments and the documented corrections; require wording that identifies the current regression values without implying an independent original reference (the workflow edit needs exact-file authorization).

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::test_results_against_trusted`; corroboration: `.github/workflows/main.yml`, `README.md::Validation`.
