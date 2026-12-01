# M03 — Complete the visualization (v0.10.0 → v0.11.0) — plan

| | |
|---|---|
| Status | approved by the owner 2026-12-01 ("yes, that is what I want, please proceed") |
| Branch | `viz/m03-visualization-complete`, from `master` at `5fd2f04` |
| Inputs | M02 card ("Deferred or not built"), `docs/visualization.md` ("Not covered yet"), M02 `PLAN.md` §2.4 |
| Owner direction | work back to back without approval stops; finish today if possible |

## Goal

Every chart M02 deferred is built, tested and on the dashboard, and every library package has at least one panel.

## Scope

| # | Chart | Source tier | Library inputs (reused, never re-implemented) |
|---|---|---|---|
| 1 | Dollar-Greek bars by underlying, structure, fund | M02 Should 2 | `exposure` |
| 2 | Spot × vol P&L grid | M02 Should 3 | `exposure` revaluation grid |
| 3 | P&L attribution waterfalls: Taylor, step-wise, Shapley | M02 not covered | `attribution`, `viz.attribution.waterfall_data` |
| 4 | Diebold-Mariano matrix and QLIKE / MSE table | M02 Should 5 | `volforecast.evaluation`, `analytics` |
| 5 | Mincer-Zarnowitz scatter | M02 Should 10 | `volforecast.evaluation` |
| 6 | Rolling-origin loss paths | M02 Could | `volforecast.evaluation` |
| 7 | VaR fan with the P-scenario sample | M02 not covered | `exposure.p_scenarios`, `viz.risk` |
| 8 | VRP history | M02 not covered | `viz.risk` template |
| 9 | 3-D implied-vol surface | M02 Could | `vol.surface` |
| 10 | LHS multistart spread | M02 Could | `calibration` |
| 11 | Variance-swap MTM path | M02 Could | `varswaps` |
| 12 | Fair strike vs realized variance | M02 Could | `varswaps` |
| 13 | Jump bias | M02 Could | `varswaps` / `distributions` |
| 14 | Eigenportfolio weights | M02 Could | `statarb` |
| 15 | FDR and size panels | M02 Could | `statarb` / `econometrics` |
| 16 | GARCH fit diagnostics | M02 Could | `volforecast` |
| 17 | SABR risk bars | M02 Could | `models` SABR |
| 18 | SABR smile from raw parameters (live sliders) | M02 Could | `models` SABR |
| 19 | No-arbitrage bounds check of a chain | coverage: `diagnostics` had no panel | `diagnostics.rational_bounds` |
| 20 | Structural credit spread and warrant value | coverage: `structural` had no panel | `structural` |
| 21 | Book-builder widget (pick legs, see Greeks and P&L) | M02 Could | the dashboard registry, `exposure` |
| 22 | Static HTML export of the dashboard | M02 deferred (D.5 item 3, optional) | `nbconvert` on an executed copy, never committed |

If an existing builder already draws a chart, it is registered instead of rebuilt.

## Design

- **One file per chart** in the private package `src/dlab/viz/_gallery/`, each with a frozen labelled `*Data`
  dataclass, a `gl_*_data` builder and a `plot_gl_*` function, following `dlab.viz.explore`. The public module
  `dlab.viz.gallery` (prefix `gl_` / `Gl`) re-exports them, so pinned Phase 3–8 and M02 export lists stay unchanged.
- **Tests per chart** in `src/dlab/tests/viz/gallery/`: values against an independent computation or closed form,
  labels and units, measure label, seed reproducibility, input policy. The registry tests then cover the panels.
- **Dashboard:** panels registered in `dlab.viz.dashboard`, on the existing tabs; a `structural` and `diagnostics`
  panel go in tab 3 (Phase 5). The book builder is a notebook cell over a registry helper.
- **Rules:** AGENTS.md hard rules; builders under 1 s at their defaults, otherwise `live=False` with reduced sizes;
  matplotlib only through `require_extra` inside plot functions; no edits to existing `plot_*` functions (manifest).

## Work packages

| WP | Content |
|---|---|
| WP1 | This plan, the card, the index row |
| WP2 | Charts 1–20, built in parallel, one file and one test file each |
| WP3 | Integration: `gallery.py`, registry panels, import pins, notebook (book builder), HTML export script, `docs/visualization.md`, coverage test (every package has a panel) |
| WP3b | **Library map** (owner request 2026-12-01): a plain-language page of the architecture and data flow. Click any part of the library (e.g. `dlab.calibration`) to see what it does in everyday words, what goes in and comes out, which parts it uses and which use it, and pictures of its dashboard charts. No governance content (no test counts, stages, traceability, errata, specs, chat history or "first shipped"). Published as a private claude.ai page with a link; the generator lives in `tools/library_map/` and rebuilds from the code |
| WP4 | Close-out: both suites, scans, snapshot, version 0.11.0, CHANGELOG, TRACEABILITY, card; merge only on the owner's yes |

## Verification

Both full suites green (numpy 2.x and the 1.26 floor); `trace_check`, hygiene scan and figure manifest green;
dashboard runs headless; a coverage test proves every `src/dlab` package is named by at least one panel; the
library map opens from its link and every package on it has a plain-language description and its charts.
