# Knowledge Base Layout And Rules

> Page layout, source provenance, router bounds, and checker rules for the NRPyPN Markdown KB. · Status: confirmed

## Summary

The NRPyPN knowledge base separates authoritative sources (`nrpypn/`, `setup.py`, `requirements.txt`, `README.md`, `coding_style.md`, `.agents/`, `.github/`, `raw/`), compiled `wiki/` pages, and governance rules (`AGENTS.md`, `SCHEMA.md`, `workflows.md`). Navigation starts at `AGENTS.md`, branches through `index.md` routers where fan-out warrants a directory (`2` to `14` children), and stores each durable technical fact once in its defining leaf. A nested NRPy checkout is reference material: this file states the adopted rules, and NRPy implementation facts are never NRPyPN facts.

## Volatile Information Policy

Source-manifest rows in [raw/SOURCES.md](../raw/SOURCES.md) record source identity, provenance, status (`living`, `frozen`, or `frozen-historical`), ingest state (`registered`, `partial`, or `ingested`), and—for external URLs—authority tier (`external-spec` or `background`) plus concise notes (`<= 80` B). Add an exact local file row only when no aggregate row in that file covers the path.

Authored KB files (`AGENTS.md`, `wiki/**/*.md`, and `raw/SOURCES.md`) forbid maintenance or runtime snapshots: no dates, times, timestamps, `mtime` values, commit or file hashes/digests, inventory/file/page/source/job counts, audit/reconciliation/resolution fields, environment tuples, recorded run results, or separate maintenance logs (Git history records changes). Stable values remain valid: PN orders, exact rational coefficients, comparison tolerances such as `1e-13`, interface version labels, publication identifiers such as arXiv numbers, versioned specification URLs, opaque components of complete stable source locators, and code identifiers. Preserved files under `raw/source-docs/` remain untouched verbatim snapshots, while their `raw/SOURCES.md` rows obey this policy. Source drift is resolved by dependency-aware review of changed paths, not stored fingerprints.

Universal comparison-scope rule: agreement with a printed equation, a doctest, or stored `trusted_dict` or physical-case values establishes agreement with that reference only; scientific correctness needs the independent evidence described in [Scientific Evidence](validation/scientific-evidence.md). References in source docstrings are bibliographic attributions: a leaf describes the implementation and does not independently verify the cited derivation. Do not repeat these generic limits across leaves; state only module-specific gaps.

## Support Pages

Every table row across `catalog.md`, `glossary.md`, `source-map.md`, `contradictions.md`, and `raw/SOURCES.md` must stay `<= 450` B:

- `wiki/catalog.md`: `<= 240` B/row; the 3-column leaf index (`Page | Scope | Query terms`) lists each normal leaf once with non-duplicate symbol and topic search terms; update it only when adding, moving, renaming, or deleting a leaf.
- `wiki/source-map.md`: aggregate ingest table (`Source or aggregate | Glob pattern | Authority tier | Status | Ingest | Uncovered scope`) covering only the multi-file aggregates from `raw/SOURCES.md`. Single-file rows and manual `Dependent pages` lists are prohibited; compute reverse citations with `rg -l -F '<path>' wiki/`.
- `wiki/contradictions.md`: active conflict register (`ID | Claim status | Affected pages | Summary`, `<= 220` B/row) paired with self-contained `### CONTR-XXXX` subsections.
- `wiki/glossary.md`: canonical `Term | Meaning` table (`Meaning <= 180` B) where every `Meaning` cell links its defining leaf or marks `external`/`background`; it carries no `## Sources` section and uses typed `See Also` bullets.
- `wiki/workflows.md` and `wiki/computational-physics-language.md`: procedures, deterministic and review checks, and computational-physics prose rules.

## Page Layout

Normal leaves stay `<= 20,000` B and use this exact structure: `# Title`, two-line blockquote (`> One-line scope. · Status: <confirmed|provisional|contested|stale>` and `> Up: [Parent](...)`), `## Summary`, `## Detail`, `## Sources`, and `## See Also`.

- **Subsection partitioning and line bounds**: Whenever `## Detail` exceeds `4,000` B, partition it with `###` headings naming concrete expressions, functions, or inputs so no contiguous chunk exceeds `6,000` B. Keep every `wiki/` line `<= 1,000` B, avoid double blank lines outside code blocks, and never restate table cells in adjacent prose.
- **Parent and neighbor links**: Header `> Up:` is the sole parent-router link (`../AGENTS.md` for leaves directly in `wiki/`, otherwise `index.md`). `## See Also` holds `1` to `6` non-parent neighbor bullets (target `<= 3`), one link per bullet, no self-links, never duplicating `> Up:`, each starting with `Depends on:`, `Implements:`, `Validated by:`, `Example:`, `Contrasts with:`, or `See also:`.
- **Page status**: `contested` when an unresolved source conflict alters the `Summary`, a public interface, or multiple core `Detail` claims; `stale` when living-source drift leaves principal claims unreconciled; `provisional` when synthesis is incomplete without known conflict; `confirmed` when registered sources directly support the page (allowing at most one bounded, noncentral `Detail` defect marked inline with its `CONTR-XXXX` link).

## Citation Rules

Source authority precedence is `primary-code` > `primary-test` > `generated-evidence` > `primary-doc` > `external-spec` > `background`; exceptions require explicit justification in the defining leaf or [contradictions.md](contradictions.md).

- **Unique `## Sources` entries**: List each cited repository file or external URL at most once as a Markdown link in `## Sources`, grouping its functions, classes, or headings on that bullet. `confirmed` pages must not cite `frozen-historical` sources unless the bullet notes historical provenance.
- **Single defining page**: State and evidence each repository fact in one defining leaf. Neighboring leaves link to it in one sentence rather than copying claims or `Evidence` lines.
- **Inline links only**: Write local links as inline `[label](target)` links; the checker parses only inline links, so a reference-style link would escape the link check.

### Claim And Evidence Rules

Multi-line `Claim evidence:` blocks are retired. Add a single-line evidence tag (`<= 300` B) immediately after each new or materially revised high-risk claim (public functions, PN expressions and coefficients, numerical tolerances, CLI arguments and printed mappings, reference-data boundaries, CI job behavior, authority or contradiction decisions, and easily misread source passages):

```text
Evidence (<role>): `<subpath.py::symbol>`; corroboration: `<source>`
```

Allowed roles are `descriptive behavior`, `normative rule`, `scientific/interface requirement`, `CI behavior`, and `generated evidence`. Use shortest-unambiguous `` `subpath.py::symbol` `` tags matching `## Sources`; omit `corroboration:` when none exists. Inside tables, attach ``(Ev: `module.py::symbol`)`` in the cell.

## Router Rules

Routers (`AGENTS.md` and `wiki/**/index.md`) contain only a title, one-line blockquote, `Page | Go here when...` table, and parent/root links—never `## Detail`, `## Sources`, or standalone implementation facts. `AGENTS.md` stays `<= 4,800` B. Every `wiki/**/index.md` router links `2` to `14` immediate children; single-child padding directories are prohibited. Every normal leaf and sub-router is linked from its immediate parent router.

## Contradiction Rules

Active rows in [contradictions.md](contradictions.md) `## Register` use `ID | Claim status | Affected pages | Summary`, with `ID` in `CONTR-0001` form and `Claim status` in `{contested, stale}`. Each active ID has a `### CONTR-XXXX` subsection recording competing sources and authority decision, an `Evidence (<role>): ...` line, a recheck trigger, and `Resolution check:`. Every active affected leaf carries `Claim status: contested; contradiction: CONTR-0001.` (or `stale`) outside code fences with a link to `contradictions.md#contr-0001`. When the resolution check passes, reconcile the leaves, remove their `#contr-*` links, delete the row and subsection in the same commit, and append the ID to `Retired IDs:` (never reused).

## Checker And Frozen Scope

`PYTHONDONTWRITEBYTECODE=1 python3 -B tools/kb_lint.py` checks only that local links and heading anchors resolve in `AGENTS.md`, `wiki/**/*.md`, and `raw/SOURCES.md` (no wikilinks), that every wiki page is reachable from `AGENTS.md`, and that each backticked source file in an `Evidence (...)` line or `(Ev: ...)` span names exactly one git-tracked file present on disk (the page's `## Sources` links break ties) whose cited `::` symbols appear in it; stage new source files with `git add` before citing them. Every other rule here and in [Language For Computational Physicists](computational-physics-language.md) is checked in review. Files under `raw/source-docs/**/*.md` remain immutable verbatim snapshots.

### Root Planning And Task Files

At repository root only, commissioned planning or task Markdown files whose lowercase basename starts with `plan`, `task`, or `tasks` (optionally followed by digits and hyphen/underscore lowercase alphanumeric tags, with no segment matching `audit`, `scan`, `report`, `log`, `latest`, `token`, `rank`, or `ranking` in singular, plural, or numbered form) are exempt from KB routing checks and must never be filed, staged, moved, or deleted as KB content unless the user directs. Other root Markdown files outside `AGENTS.md`, `README.md`, and `coding_style.md` are not KB content.

## Not In The KB

Build outputs (`build/`, `dist/`, `*.egg-info/`), caches, binaries, images, archives, scratch logs, token/audit/scan/latest reports, uncommissioned planning or ranking files, and newly generated expression-reference values remain excluded from `wiki/` and `raw/`. Existing `nrpypn/tests/*.py` trusted dictionaries are living regression sources, not compiled prose.

## Sources

- [AGENTS.md](../AGENTS.md) - root router, computational-physics prose mandate, and protected-file scope
- [tools/kb_lint.py](../tools/kb_lint.py) - link, reachability, and Evidence-citation checks

## See Also

- Depends on: [Language For Computational Physicists](computational-physics-language.md)
- See also: [Workflows](workflows.md)
- See also: [Glossary](glossary.md)
