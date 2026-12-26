# Contradictions

> Register of active contested and stale NRPyPN KB claims. · Status: confirmed

Active source discrepancies and unreconciled drift are tracked below. An entry records a discrepancy between sources; it does not by itself establish a scientific error or request a source patch.

## Rules

- Follow [KB Rules](SCHEMA.md#contradiction-rules): keep only `contested` and `stale` claims in `## Register`, each paired with a `### CONTR-XXXX` subsection and an inline marker on every affected leaf.
- Look up one entry with `rg -n -F '| CONTR-0001 |' wiki/contradictions.md` and read its subsection.
- Retire resolved entries in the resolving commit after the affected leaves are reconciled and their `#contr-*` links removed. Retired IDs: CONTR-0002, CONTR-0003, CONTR-0004, CONTR-0005, CONTR-0006.

## Register

| ID | Claim status | Affected pages | Summary |
| --- | --- | --- | --- |
| CONTR-0001 | contested | [Static Analysis](validation/static-analysis-and-ci.md) | Pylint floors `9.5` (CI) and `9.91` (local scripts) do not enforce new-file `10.00` or no-regression. |

### CONTR-0001

- Competing sources & authority: `AGENTS.md` and `coding_style.md` (`## Static Analysis Configuration`: new handwritten files `10.00/10.00`, existing files no regression) versus `.pylintrc`/`.pylintrc_python36` (`fail-under=10`), `.github/single_file_static_analysis.sh` and `.github/full_nrpy_local_ci.sh` (`9.91`), and `.github/workflows/main.yml` (`9.5`). Governance decides the requirement; the floors describe enforcement only. The page is `contested` because this gap decides which checks suffice.
- Recheck trigger: edits to the score rule, either `.pylintrc*`, either local script, or the `main.yml` Pylint step (exact-file authorization required).
- Resolution check: inspect all enforcement points for base-revision new-versus-existing classification, `10.00` for new files, no regression for existing files, and rejection of unparseable scores.

Evidence (normative rule): `AGENTS.md::Agent Working Rules`, `coding_style.md::Static Analysis Configuration`; corroboration: `.github/workflows/main.yml::pylint_score`, `.github/single_file_static_analysis.sh::pylint_score`.
