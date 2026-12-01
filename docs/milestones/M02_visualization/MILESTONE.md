# M02 — Visualization (v0.9.0 → v0.10.0)

| | |
|---|---|
| Status | built; awaiting owner review before merge to `master` |
| Branch | `viz/m02-visualization`, from `master` at `3e1c815` |
| Commit range | `e90c273` → the close-out commit (local tag `m02-visualization`) |
| Version | 0.10.0 |
| Plan | `PLAN.md` (approved 2026-11-30); inputs `START_HERE.md`, `BRIEF.md`, Part D of `PROJECT_SUMMARY_2026-11-30.md` |
| Suite | pending: the final runs of both suites on the close-out tree were in progress at commit time. On the WP4-5 commit the numpy 2 suite gave 22,274 passed, 8 skipped, 3 failed (two fixed in WP7, one timing guard). |

## Goal

Make the library visible and explorable, on two tracks: **Track A**, what the library does (the dynamic dashboard,
a tested statistics layer, `docs/visualization.md`); **Track B**, how it was built (the build story,
`tools/quant_story/`).

## What shipped

| Work package | Content |
|---|---|
| WP1 scaffold and baseline | Milestone folder and governance amendments; the Python 3.11 import fix (294 dataclass fields in 55 modules: dlab 0.9.0 did not import on 3.11) with a failing-first regression test; `tools/hygiene_scan.py`; the byte-identity manifest of the 102 figures, 19 static scripts and the tour notebook; `trace_check` for `tools/` functions |
| WP2 build-story hardening | `--rev` reads the whole tree at the revision, so both brief anchors reproduce from any checkout; exit 2 on an errata-count mismatch; reproducible LF output; plotly.js 2.35.3 (2.35.2 does not exist on cdnjs) with integrity hashes on all scripts; chat links removed; M01 snapshot regenerated |
| WP3 statistics layer | `dlab.analytics` (performance, risk, model quality), defined first in `docs/conventions.md` §14 |
| WP4 dashboard, Must tier | `notebooks/dlab_dashboard.ipynb` and the panel registry `dlab.viz.dashboard`; `[notebook]` extra; CI leg `notebooks-and-tools`; headless nbclient tests |
| WP5 Should tier and docs | `dlab.viz.explore` (six Should-tier charts and the statistics panel); styled tables; `docs/visualization.md` |
| WP6 build-story content | Milestone stages, runbook stages, component ranges, links from each package to its viz modules, figures, scripts, tour sections and dashboard tabs |
| WP7 close-out | Version 0.10.0, CHANGELOG, TRACEABILITY (TR-M02-01 … TR-M02-17), README, ROADMAP, this card, the snapshot |

The dashboard has 68 panels in 7 tabs. Six of the ten Should-tier charts were built (items 1, 4, 6, 7, 8, 9).

## Snapshot

`story_standalone.html` and `audit.json` in this folder show the build story at the last work commit; `audit.json`
records that revision and the tool commit. Rebuild check:
`python tools/quant_story/build_story_data.py --rev <audit.json rev> --check`.

## Deferred or not built

- Should-tier charts 2 (dollar-Greek bars), 3 (spot × vol P&L grid), 5 (Diebold-Mariano matrix) and 10
  (Mincer-Zarnowitz scatter); the Could tier; the optional static HTML export. `docs/visualization.md` lists each.
- Benchmarks chart (G5): `performance-durations.txt` in this folder holds the raw `pytest -m performance` timings of
  the close-out, for a later chart. Timing on the development laptop varies 2-3x with core placement.
- Picasso overlay (G10): dropped from M02.
- Traceability backfill (G9): 39 catalog components have no row citing them; about 27 are implemented under rows
  that cite another id. Left for a governance pass.

## Open items for the owner

- Merge `viz/m02-visualization` to `master`, and push the tags `v0.9.0`, `m01-spec-integration` and
  `m02-visualization`: not done, awaiting the owner.
- CI results of the pushed branch (no `gh` CLI on the development machine), including whether the Python 3.11 legs
  were red at `3e1c815`.
- Timing guards: the Heston five-slice joint fit took 68 s against its 30 s guard under parallel load (numpy 2, WP4-5 commit); on the 3.11 floor in WP1 the E2 low-vol, rolling-H and m_q_delta guards failed on time only. No guard was weakened (CHANGELOG O-2).
- Chat mapping C06 → `SPEC_black_scholes_1973.md`, C07 → `_v2.md` is labelled inferred, not confirmed.
