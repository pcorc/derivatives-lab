# M03 — Complete the visualization (v0.10.0 → v0.11.0)

| | |
|---|---|
| Status | complete; merged to `master` |
| Branch | `viz/m03-visualization-complete`, from `master` at `5fd2f04` |
| Commit range | `b0274ea` → the close-out commit (local tag `m03-visualization-complete`) |
| Version | 0.11.0 |
| Plan | `PLAN.md` (approved 2026-12-01) |
| Suite | numpy 2.x (Python 3.12): 22,775 passed, 8 skipped, 0 failed; numpy 1.26 floor (Python 3.11): 22,087 passed, 102 skipped, 0 failed. Both at the close-out code (`1f3574f` plus the version bump), run on 2026-12-01. |

## Goal

Build every chart M02 deferred and give every library package at least one dashboard panel.

## What shipped

| Work package | Content |
|---|---|
| WP1 scaffold | This folder, the approved plan, the index row |
| WP2 charts | `dlab.viz.gallery`: 21 charts (M02 Should items 2, 3, 5, 10; P&L waterfalls, VaR fan, VRP history; the whole Could tier; rational bounds; structural credit), each with tests against closed forms or independent computations |
| WP3 integration | 89 dashboard panels; a book-builder cell; `tools/export_dashboard_html.py` (static HTML); a test that every `src/dlab` package is used by some panel |
| WP3b library map | `tools/library_map/`: a plain-language page with one card per part, the arrows between parts taken from the code, and pictures of each part's charts (owner request) |
| CI fix | Linux tolerances for goldens pinned on Windows (`cad3541`, on `master` before the merge) |
| WP4 close-out | Version 0.11.0, CHANGELOG, TRACEABILITY (TR-M03-01 … TR-M03-22), README, ROADMAP, this card, the snapshot |

## How to look at it

- Dashboard: open `notebooks/dlab_dashboard.ipynb` (extra `[notebook]`).
- Static copy of every panel: `python tools/export_dashboard_html.py` → `build/dashboard/index.html`.
- Library map: `python tools/library_map/build_library_map.py` → `build/library_map/index.html`.

## Snapshot

`story_standalone.html` and `audit.json` in this folder show the build story at the last work commit.

## Known limitations

- `volforecast.garch.ParamForecaster` labels forecasts with `spec.model_id`, so two GARCH forecasters with one spec
  share a measure label (noted in `gl_dm_matrix`; library unchanged).
- The 3-D surface is a static matplotlib view (no rotation; ipympl stays out of the extra).
