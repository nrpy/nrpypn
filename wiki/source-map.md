# Source Map

> Aggregate ingest coverage and remaining scope for NRPyPN source trees. · Status: confirmed
> Up: [NRPyPN Knowledge Base](../AGENTS.md)

## Scope

This table tracks ingest coverage across the multi-file aggregates registered in [raw/SOURCES.md](../raw/SOURCES.md), following the authority tiers in [KB Rules](SCHEMA.md#citation-rules). Compute reverse file-to-page dependencies with `rg -l -F '<path>' wiki/`; exact single-file rows live only in `raw/SOURCES.md`.

## Aggregate Rows

| Source or aggregate | Glob pattern | Authority tier | Status | Ingest | Uncovered scope |
| --- | --- | --- | --- | --- | --- |
| `nrpypn-package-modules` | `nrpypn/*.py`, `nrpypn/release.txt`, `nrpypn/py.typed` | primary-code | living | ingested | None; exact coefficients and external derivations are not independently verified by the compiled pages. |
| `nrpypn-trusted-results` | `nrpypn/tests/*.py` | primary-test | living | ingested | None; stored values are regression data, not independent derivations. |
| `ci-and-local-automation` | `.github/**` | primary-code; primary-test | living | partial | NRPy example runs and project builds in `.github/full_nrpy_local_ci.sh`, which NRPyPN cannot reach. |
| `agent-instructions` | `.agents/**` | primary-doc | living | partial | Review-protocol and skill procedures beyond their activation rules. |
