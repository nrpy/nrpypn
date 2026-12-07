# Source Manifest

> Pointer manifest for NRPyPN KB sources. Code, configuration, trusted results, and project documentation stay in place; imported KB conventions live under `raw/source-docs/`. Status is `living` for mutable sources, `frozen` for preserved dependency evidence, and `frozen-historical` for superseded documents preserved verbatim.

## Aggregate Sources

| Source | Provenance | Status | Ingest |
| --- | --- | --- | --- |
| `nrpypn-package-modules` | Package modules and data files matching `nrpypn/*.py`, `nrpypn/release.txt`, and `nrpypn/py.typed`. | living | ingested |
| `nrpypn-trusted-results` | Stored `trusted_dict` reference modules matching `nrpypn/tests/*.py`. | living | ingested |
| `ci-and-local-automation` | GitHub workflow and local check scripts under `.github/`. | living | ingested |
| `agent-instructions` | Agent guide, review protocol, and review skills under `.agents/`. | living | partial |

## Preserved Source Documents

| Source | Provenance | Status | Ingest |
| --- | --- | --- | --- |
| `raw/source-docs/nrpy-expression-validation.md` | Verbatim `compare_or_generate_trusted_results` and `output_trusted` from NRPy `nrpy/validate_expressions/validate_expressions.py`; not every unpinned release. | frozen | ingested |
| `raw/source-docs/nrpy-expression-sampling.md` | Verbatim `convert_free_symbols_set_to_mpf_dict` from the same NRPy module; not every unpinned release. | frozen | ingested |
| `raw/source-docs/kb-instructions.md` | Bootstrap KB template imported from NRPy; `wiki/SCHEMA.md` and `wiki/workflows.md` govern current rules. | frozen-historical | ingested |
| `raw/source-docs/nrpy-kb-schema.md` | Superseded NRPy `wiki/SCHEMA.md` text; `wiki/SCHEMA.md` governs current rules. | frozen-historical | ingested |
| `raw/source-docs/nrpy-kb-workflows.md` | Superseded NRPy `wiki/workflows.md` text; `wiki/workflows.md` governs current rules. | frozen-historical | ingested |
| `raw/source-docs/nrpy-kb-checks.md` | Superseded NRPy `wiki/lint/CHECKS.md` text; `wiki/SCHEMA.md` and `wiki/workflows.md` govern current rules. | frozen-historical | ingested |
| `raw/source-docs/nrpy-computational-physics-language.md` | Superseded NRPy language page; `wiki/computational-physics-language.md` governs current rules. | frozen-historical | ingested |

## External Sources

| Source | Provenance | Authority tier | Status | Ingest | Notes |
| --- | --- | --- | --- | --- | --- |
| `https://arxiv.org/html/1310.1528v6` | Blanchet, Living Rev. Relativ. review; energy balance and nonspinning chirp. | background | frozen | ingested | Eqs. (380), (450), (486) give the re-expanded chirp. |
| `https://arxiv.org/html/1810.00036v2` | Ramos-Buades, Husa and Pratten; conservative 1PN frequency response. | background | frozen | ingested | Sec. III signs and normalization for the momentum gains. |

## Cited Repository Files

Add an exact local path here only when no aggregate row above covers it.

| Source | Status |
| --- | --- |
| `AGENTS.md` | living |
| `README.md` | living |
| `LICENSE` | living |
| `coding_style.md` | living |
| `setup.py` | living |
| `requirements.txt` | living |
| `MANIFEST.in` | living |
| `.pylintrc` | living |
| `.pylintrc_python36` | living |
| `.darglint` | living |
| `.isort.cfg` | living |
| `.mypy.ini` | living |
| `.pydocstyle` | living |
| `tools/kb_lint.py` | living |

## Exclusions

A nested NRPy checkout such as `nrpy/` or `nrpy-main/` is reference material, not an NRPyPN source. Build outputs, caches, bytecode, images, scratch reports, and maintenance logs stay outside the KB. New generated values in `nrpypn/tests/` need justified scientific review before they count as evidence.
