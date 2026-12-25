# Static Analysis And CI

> Apply Python quality rules and distinguish configured checks from execution evidence. · Status: contested
> Up: [Validation](index.md)

## Summary

New handwritten Python files require Pylint `10.00/10.00`; existing handwritten
files must not regress from their pre-change score. The configured workflow
compares a parsed Pylint score with `9.5`, and the two local scripts compare
it with `9.91`; none of them classifies new and existing files. Configuration
describes intended checks, not successful runs. Run the scoped commands and
`.github/single_file_static_analysis.sh` in an isolated copy. Run
`.github/full_nrpy_local_ci.sh` only in an isolated copy and Python
environment, because it installs packages and executes every PN module.

## Detail

### Adopted Python Quality Requirements

The root contributor rule requires Pylint `10.00/10.00` for newly added
handwritten Python. Existing handwritten files retain their pre-change score
without regression, including a grandfathered score at or below `9.5`.
Compare the existing and proposed files with the same Pylint configuration and
tool version. Generated trusted dictionaries are exempt from per-file
analysis; their handwritten calculation and comparison code is not. Do not
add suppressions or weaken scientific checks to obtain a passing result.

Evidence (normative rule): `AGENTS.md::Agent Working Rules`; `coding_style.md::Static Analysis Configuration`; corroboration: `.agents/README.md::Validation`.

### Configured Workflow

The workflow follows the static-analysis job of NRPy's workflow. It runs on
pushes and pull requests to `main` and on a twice-monthly schedule. Its
`jobs.build` matrix pairs `ubuntu-22.04` and `ubuntu-24.04` with Python
`3.7.13` (`ubuntu-22.04` only), `3.8.12`, `3.9.19`, and `3.x`; on `3.x` it
replaces the released SymPy with SymPy's development branch, and on `3.8.12`
it pins Pylint `3.2.0`. The job selects the same files as the full local
driver: root Python scripts and the Python files under `nrpypn/` and `tools/`,
excluding `__init__.py`, hidden directories, and `nrpypn/tests/`. It executes
each selected module not in the root directory with `DOCTEST_MODE=1`, runs
Black on Python `3.10` and newer, runs isort and strict mypy except on
`3.7.13` and `3.8.12`, then Pylint (`.pylintrc_python36` on `3.7.13` and
`3.8.12`), pydocstyle, and `darglint -v 2`. Failed steps are collected, and
the step fails after the file loop if any failed. The executed modules include
`tools/kb_lint.py`, whose `__main__` runs its doctests and then the KB checks,
so a KB check failure fails the job, and the checker must run on Python
`3.7.13`. A final step runs the physical-case momentum regression with the
finite-momentum check, then `python -m nrpypn.quasicirc 1 12 0 0 0 0 0 0`.
No matrix entry uses Python `3.6`, because the hosted Ubuntu runners do not
provide it, so CI does not test the declared Python `3.6` compatibility.
These configured commands do not establish that a run passed or that a formula
is scientifically valid.

Evidence (CI behavior): `.github/workflows/main.yml::push`, `.github/workflows/main.yml::run_test_step`; `tools/kb_lint.py::_main`; corroboration: `nrpypn/eval_p_t_and_p_r.py::test_results_against_trusted`.

Both Pylint configuration files set `[MASTER]` `fail-under=10`. The workflow
captures Pylint's output with `|| true`, extracts the score from the
`rated at` line, and tests whether it is below `9.5`. The local
scripts `.github/single_file_static_analysis.sh` and
`.github/full_nrpy_local_ci.sh` test the parsed score against `9.91`. None of
these checks distinguishes new handwritten files from existing ones or
compares an existing file's score before and after a change, so a reviewer
must apply the contributor rule separately. A new file can pass either floor
without reaching `10.00`, and an existing file can regress while staying
above the floor. Conversely, a floor can reject a grandfathered existing score
below it even when that score has not regressed.

Evidence (CI behavior): `.github/workflows/main.yml::build`; `.github/single_file_static_analysis.sh::pylint_score`; `.github/full_nrpy_local_ci.sh::pylint_score`; corroboration: `.pylintrc`, `.pylintrc_python36`, `coding_style.md::Static Analysis Configuration`.

Claim status: contested; contradiction: CONTR-0001.
See [CONTR-0001](../contradictions.md#contr-0001) for the unresolved difference
between contributor requirements and configured score enforcement.

The final workflow step compares the momenta with the stored physical-case
regression values. The comments preceding `case_dict` state that the spinning
cases were regenerated after scientific corrections, so these values are
regression values for the current code, not values from the original
implementation or an independent reference.

Evidence (descriptive behavior): `nrpypn/eval_p_t_and_p_r.py::test_results_against_trusted`; corroboration: `README.md::Validation`, `.github/workflows/main.yml`.

### Scoped Local Checks

Run checks from the root of an isolated intended-change copy of the NRPyPN
tree, with owned output and cache directories and `PYTHONPATH` set to that
root. Inspect the selected module's `__main__` effects and require its expected
trusted files before execution. The following example selects a handwritten
equation module:

```bash
changed_file=nrpypn/PN_p_t.py
DOCTEST_MODE=1 PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python "$changed_file"
python -m black --check "$changed_file"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m mypy --strict --pretty --allow-untyped-calls "$changed_file"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -m pylint --rcfile=.pylintrc "$changed_file"
```

Also run `.github/single_file_static_analysis.sh "$changed_file"` from the
same root, as `coding_style.md` requires for each modified handwritten Python
file. Besides Black, strict mypy, and Pylint with `.pylintrc` and its `9.91`
floor, it runs `isort --check-only`, `pydocstyle`, `darglint -v 2`, and
`python3 "$changed_file"`, which executes the module without `DOCTEST_MODE` and
can write missing reference data, as described in
[Expression Regressions](expression-regressions.md#missing-data-and-radial-momentum-branches).
It runs every step and exits nonzero if any step failed. The tools read
NRPyPN's configuration files: `.isort.cfg` selects isort's Black-compatible
profile, `.mypy.ini` ignores missing SymPy and setuptools type information,
`.pydocstyle` lists the ignored pydocstyle codes, and `.darglint` selects
Sphinx-style docstrings. `.mypy.ini` matches NRPy's file except for its
setuptools section: NRPy installs `types-setuptools`, which neither the CI
workflow nor the local driver installs. Compare each step's output with the
pre-change file and report pre-existing failures instead of reformatting
unrelated code.

Evidence (normative rule): `AGENTS.md::Agent Working Rules`; `coding_style.md::Static Analysis Configuration`; corroboration: `.github/single_file_static_analysis.sh::run_test_step`, `.agents/README.md::Validation`, `.isort.cfg`, `.mypy.ini`, `.pydocstyle`, `.darglint`.

Use `.pylintrc_python36` for legacy interpreters; the workflow uses it on
Python `3.7.13` and `3.8.12`, where it skips isort and mypy, and runs Black
only on Python `3.10` and newer. The two Pylint configuration files
match NRPy's, except that `.pylintrc_python36` keeps `no-self-use` disabled:
that check is on by default in the Pylint releases that Python `3.6` can
install. Preserve declared compatibility and
report unavailable checks as missing checks. Pylint's direct exit status can
reflect `fail-under=10`, so judge a grandfathered existing file using the
required score comparison and its diagnostics rather than treating the
workflow's `9.5` threshold as permission to regress. When momenta or numerical substitutions change, also run the
[physical-case momentum regression](expression-regressions.md#physical-case-momentum-regression):
`test_results_against_trusted()` checks `isfinite(p_t) and isfinite(p_r)`
before computing relative errors and rejects non-finite or `NaN` momenta
directly, while `.github/full_nrpy_local_ci.sh` keeps its `evaluate_finite`
wrapper as an independent check.

Evidence (normative rule): `.agents/README.md::Validation`; corroboration: `.github/workflows/main.yml::matrix.python-version`, `.pylintrc_python36`.

### Full Local CI Script Effects

`.github/full_nrpy_local_ci.sh` is NRPy's full local check driver adapted to
NRPyPN; run it from the NRPyPN root. It upgrades pip and installs
`requirements.txt` and the static-analysis tools into the active Python
environment, then writes `python_files.txt` in the current directory. It
selects root Python scripts and the Python files under `nrpypn/` and `tools/`,
excluding `__init__.py`, hidden directories, and `nrpypn/tests/`. It searches
only those directories, so a nested `nrpy/` reference checkout is not checked.
It executes each selected module not in the root directory,
including the PN expression comparisons and `tools/kb_lint.py`. It runs Black,
isort, and strict mypy except on Python `3.6.7`, `3.7.13`, and `3.8.18`, then
Pylint with the `9.91` floor (`.pylintrc_python36` on `3.6.7` and `3.7.13`),
pydocstyle, and darglint. Failed steps are collected, and the script exits
nonzero after the file loop if any step failed. Only if every per-file step
passed does it run the physical-case momentum regression with a
finite-momentum check, then `python -m nrpypn.quasicirc 1 12 0 0 0 0 0 0`. A
failing step for any selected file, including a root script such as
`setup.py`, makes the script exit before the physical-case regression and the
command-line example; run those directly when they are needed as evidence. It
does not delete `~/.cache/nrpy`.

Evidence (descriptive behavior): `.github/full_nrpy_local_ci.sh::find`; corroboration: `.agents/README.md::Validation`.

Executing a PN module writes its reference results when the file is missing,
as described in
[Expression Regressions](expression-regressions.md#missing-data-and-radial-momentum-branches).
Never run this script in the shared tree or environment, and never delete a
shared cache.
Workflow edits require explicit authorization naming
`.github/workflows/main.yml`.

Evidence (normative rule): `AGENTS.md::Agent Working Rules`; `AGENTS.md::Protected Workflow File`; corroboration: `.agents/README.md::Validation`.

## Sources

- [AGENTS.md](../../AGENTS.md) — `## Agent Working Rules`, `## Protected Workflow File`.
- [Agent guide](../../.agents/README.md) — `## Validation`, `## Scientific Standards`.
- [CI workflow](../../.github/workflows/main.yml) — triggers, `build` job matrix, installation, per-file loop, `pylint_score` comparison, final regression step.
- [Single-file static analysis](../../.github/single_file_static_analysis.sh) — `run_test_step` calls, `pylint_score` comparison.
- [Full local CI script](../../.github/full_nrpy_local_ci.sh) — installation, `find` file selection, `pylint_score` comparison, physical-case regression, command-line example.
- [Coding style](../../coding_style.md) — `## Static Analysis Configuration`.
- [darglint configuration](../../.darglint) — `docstring_style`.
- [isort configuration](../../.isort.cfg) — `profile`.
- [mypy configuration](../../.mypy.ini) — `[mypy-sympy.*]` and `[mypy-setuptools.*]` `ignore_missing_imports`.
- [pydocstyle configuration](../../.pydocstyle) — `ignore`.
- [KB checker](../../tools/kb_lint.py) — `__main__` doctests and `_main`.
- [Pylint configuration](../../.pylintrc) — `[MASTER]` `fail-under`.
- [Legacy Pylint configuration](../../.pylintrc_python36) — `[MASTER]` `fail-under`.
- [Numerical evaluator](../../nrpypn/eval_p_t_and_p_r.py) — `test_results_against_trusted`, comments preceding `case_dict`.
- [README.md](../../README.md) — `## Validation`.

## See Also

- Depends on: [Expression Regressions](expression-regressions.md)
- Contrasts with: [Scientific Evidence](scientific-evidence.md)
- See also: [Scientific Corrections](scientific-corrections.md)
- See also: [Architecture Overview](../architecture/overview.md)
