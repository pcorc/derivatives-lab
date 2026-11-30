# M01 — Specification integration (v0.1.0 → v0.9.0)

| | |
|---|---|
| Status | complete |
| Branches | `spec-integration/phase-0` … `phase-5`, then `spec-integration/auto` |
| Commit range | `f0202ab` (2026-07-15) → `3e1c815` (2026-11-30), 23 commits, linear |
| Release commit | `dc42681` — Phase 8: reference replications & research labs (v0.9.0) |
| Suite at close | 22,077 passed / 7 skipped / 0 failed on numpy 2.5.5; 21,573 / 70 / 0 on the numpy 1.26.4 floor |
| Suggested tags | `v0.9.0` on `dc42681`; `m01-spec-integration` on `3e1c815` (not yet created) |

## What shipped

Twelve research specifications integrated under `IMPLEMENTATION_PLAN.md` in nine stages (Phase 0 to Phase 8).
The full account, written at close-out, is `PROJECT_SUMMARY_2026-11-30.md` at the repository root
(about 34,000 words: architecture, process, phase-by-phase detail, the visualization brief, open owner items).

| Stage | Version | Scope | Suite passed |
|---|---|---|---|
| Baseline | 0.1.0 | Seven pricing families, implied vol, bounds checker, P-vs-Q, hedge-ratio ladder | 43 |
| Phase 0 | — | Governance and hygiene | 53 |
| Phase 1 | 0.2.0 | Foundation correctness | 1,115 |
| Phase 2 | 0.3.0 | Greeks and data substrate | 4,494 |
| Phase 3 | 0.4.0 | Exposure and attribution engine | 6,140 |
| Phase 4 | 0.5.0 | Defined-outcome structures engine | 7,345 |
| Phase 5 | 0.6.0 | Model-free variance, Merton-73, BS-73 corporate | 10,293 |
| Phase 6 | 0.7.0 | P-measure volatility | 15,465 |
| Phase 7 | 0.8.0 | Q calibration and rates | 18,618 |
| Phase 8 | 0.9.0 | Reference replications and research labs | 22,077 |

## Snapshot at `3e1c815`

Parsed by the story extractor (`tools/quant_story/`) from the tree at `3e1c815`; the same numbers are in `audit.json`,
which also records the tool commit that built it. The snapshot was regenerated once during M02 (WP2) with the
corrected tool: the hand-off copy embedded private chat links and a plotly.js link that does not exist. The audit
figures are unchanged except `packages`, which the old tool reported as 26 by counting two modules.

| Source | Value |
|---|---|
| `specs/` | 12 SPEC files in 11 errata registers, 229 catalogued components |
| `specs/ERRATA.md` | 321 numbered entries; 305 cited in source, 312 wired |
| `docs/TRACEABILITY.md` | 271 rows: 246 implemented, 6 partial, 17 deferred, 1 moved, 1 owner-gated |
| `src/dlab` (excluding tests) | 174 files, 87,392 non-blank lines, 24 packages |
| `src/dlab/tests` | 677 files, 149,247 non-blank lines, 7,562 test functions |

Open `story_standalone.html` in a browser for the interactive version (charts load d3, plotly.js and KaTeX from cdnjs).
Rebuild check: `python tools/quant_story/build_story_data.py --rev 3e1c815 --check`.

## Carried forward

Open owner decisions and the post-plan backlog are listed in Part E of the project summary and in `CHANGELOG.md`
under "Open owner decisions". Data-gated work is in `docs/runbooks/`.
