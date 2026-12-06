# Workflows

> Procedures for querying, ingesting, reconciling, and checking the NRPyPN KB. · Status: confirmed

## Summary

Start at [AGENTS.md](../AGENTS.md), follow the branch `index.md` router to the defining leaf, and read only the needed `###` subsection. State each repository fact in one defining leaf, compute reverse dependencies with `rg -l -F`, and verify changes with `tools/kb_lint.py` and [Language For Computational Physicists](computational-physics-language.md).

## Search Order

1. Read [AGENTS.md](../AGENTS.md) and follow the branch router to the target leaf.
2. For ambiguous or cross-branch topics, run `rg -n -i -F '<term>' wiki/catalog.md` and read only matching rows.
3. On leaves `>= 8,000` B, run `rg -n '^### ' <page>` first and read only the needed subsection. Follow a `## See Also` link only when its prefix names a missing prerequisite or check.
4. Search support tables selectively: `rg -l -F '<path>' wiki/` for reverse citations; ``rg -n -F '| `<key>` |' raw/SOURCES.md`` or ``rg -n -F '| `<aggregate>` |' wiki/source-map.md`` for coverage; `rg -n -F '| <CONTR-ID> |' wiki/contradictions.md` plus its `### CONTR-XXXX` subsection; `rg -n -i -F '<term>' wiki/glossary.md` for spellings.
5. Search `nrpypn/` and the other registered sources directly only to verify or update sourced claims. Never search a nested NRPy checkout for NRPyPN facts.

## Ingest

1. Confirm the source is covered in [raw/SOURCES.md](../raw/SOURCES.md) by an aggregate row, an exact local row (`Source | Status`), or an external row with tier, provenance, status, ingest, and notes (`<= 80` B). Never store hashes, dates, timestamps, `mtime` values, file/page/job counts, or run results.
2. Select the single defining leaf under the appropriate branch router.
3. Write durable facts in direct computational-physics prose, add `Evidence (<role>):` lines for high-risk claims, and list each cited file or URL once in `## Sources`.
4. Keep the size and `## See Also` limits in [KB Rules](SCHEMA.md#page-layout).
5. Update the parent `index.md` and [catalog.md](catalog.md) only when adding, moving, renaming, or deleting a leaf; when moving or deleting, also update `> Up:` headers, `## See Also` links, and glossary links in the same change. Update [source-map.md](source-map.md) only when an aggregate's scope changes.

## Query Filing

Do not file one-off answers. File durable syntheses only when they resolve recurring questions, record non-obvious numerical or reference-data constraints, or fix a missing router path:

1. Single-topic updates go into the existing defining leaf.
2. Narrow new topics add a leaf under the branch router.
3. A cross-branch synthesis with no clean branch sits directly under `wiki/` with `> Up: [NRPyPN Knowledge Base](../AGENTS.md)`; create `wiki/syntheses/index.md` only when a second such leaf exists.

## Living-Source Change

1. Inspect the changed diff and confirm its [raw/SOURCES.md](../raw/SOURCES.md) coverage.
2. Locate citing pages with `rg -l -F '<changed_path>' wiki/`.
3. Search for a changed symbol with `rg -l -F '<symbol>' wiki/` only when a public function signature, stored expression attribute, CLI argument, or PN convention changed.
4. Reconcile the defining leaf and replace duplicated neighbor prose with a one-sentence link. Mark a leaf `stale` with a `CONTR-XXXX` entry only when immediate reconciliation is blocked.

## External Source And Contradiction Updates

Classify external URLs as `background` unless a durable KB claim depends on a version-pinned paper, tag, or frozen excerpt (`external-spec`). Repository code, tests, and docs still take precedence per [KB Rules](SCHEMA.md#citation-rules). Record conflicts and their retirement as described in [KB Rules](SCHEMA.md#contradiction-rules).

## Safe Reproduction

In the shared checkout, run only side-effect-free scoped checks (`PYTHONDONTWRITEBYTECODE=1 python3 -B tools/kb_lint.py`, `git diff --check`). Run PN module execution, reference-data comparison or generation, packaging, Black, isort, mypy, Pylint, pydocstyle, darglint, and `.github/single_file_static_analysis.sh` inside an isolated copy with redirected cache and output directories (`HOME`, `XDG_CACHE_HOME`, `PYLINTHOME`, `MYPY_CACHE_DIR`). Inspect scripts for hardcoded paths, deletions, network calls, and package installs first. Executing a PN module can create a missing `trusted_dict` file even with `DOCTEST_MODE=1`, as described in [Expression Regressions](validation/expression-regressions.md#missing-data-and-radial-momentum-branches). Never run `.github/full_nrpy_local_ci.sh` in the shared tree, never clear the ambient `~/.cache/nrpy`, and never modify `.github/workflows/main.yml` without explicit authorization for that exact file.

## Evidence-First Debugging

Do not propose a root cause or patch for a runtime failure until it is reproduced or explicitly marked unreproduced; compare runtime-visible quantities before relying on cached or generated helpers. Record only the durable mathematical or implementation lesson in `wiki/`.

## Deterministic And Review Checks

Run before completing KB or Python edits:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/kb_lint.py
git diff --check
```

`tools/kb_lint.py` runs its doctests, then must exit `0` and print `KB lint passed.` Inspect new untracked files for whitespace, because `git diff --check` covers only tracked changes. For modified handwritten Python files, including `tools/kb_lint.py`, run the checks in [Static Analysis And CI](validation/static-analysis-and-ci.md) in an isolated copy; generated `nrpypn/tests/*.py` dictionaries are exempt, but their handwritten callers are not.

Semantic review checklist:
- `git status --short` shows only intended changes, with `raw/source-docs/*.md` untouched and no generated output, cache, or scratch report added.
- Every added or revised passage satisfies [KB Rules](SCHEMA.md) and [Language For Computational Physicists](computational-physics-language.md), with no restated table cells and no template or to-do markers.
- Cited symbols, headings, and equations exist in the cited files, and each fact lives in one defining leaf.

## Sources

- [AGENTS.md](../AGENTS.md) - root navigation, command conventions, and protected workflow scope
- [tools/kb_lint.py](../tools/kb_lint.py) - KB link, reachability, and Evidence-citation checks
- [Agent guide](../.agents/README.md) - `## Validation`

## See Also

- Depends on: [KB Rules](SCHEMA.md)
- Depends on: [Language For Computational Physicists](computational-physics-language.md)
- Validated by: [Static Analysis And CI](validation/static-analysis-and-ci.md)
- See also: [Expression Regressions](validation/expression-regressions.md)
