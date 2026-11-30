# M02 Visualization — plan

Status: **approved by the owner on 2026-11-30**, saved as approved. Planning was read-only; the two audit
anchors were reproduced in a throwaway clone outside the repository. The draft was attacked by three independent
reviewers and revised before approval. Progress is recorded in `MILESTONE.md` and `CHANGELOG.md`, not here.

## Context

M01 (specification integration, v0.9.0) is complete. M02 makes the library visible on two tracks. Track A shows what
the library does: a dynamic notebook, a tested statistics layer and `docs/visualization.md` (binding brief: project
summary Part D). Track B shows how it was built: the `quant_story` dashboard, which arrived as an untracked
prototype. The hand-off asked for a plan after two checks (the extractor on Windows, the CDN links). Both were made.
They, and the reading, found several things the brief does not know; these change the first steps.

## Owner decisions already given (2026-11-30, in this session)

| # | Decision |
|---|---|
| O1 | The 57 uncommitted Python 3.11 edits land as the **second commit on the M02 branch**, with a failing-first regression test. |
| O2 | plotly.js in the standalone page is an **accepted exception**; libraries load from the **CDN with integrity hashes**. |
| O3 | **Chat links stay out** of the repository. The **M01 snapshot is regenerated once** with the fixed tool. |
| O4 | **New `notebooks/dlab_dashboard.ipynb`**, committed with outputs cleared; the tour stays unchanged. |
| O5 | Chart scope is **tiered**: Must, then Should in a fixed order, Could out of M02. |
| O6 | **Run the work packages back to back without stopping for approval**, committing locally at each package end, using best judgement on pushes and on the governance amendments. |

Limits I keep under O6: `master` is never pushed or merged, and no tag is pushed, without a separate yes (D.4). Only
the M02 branch is pushed, and only to run CI. If a full suite fails for a reason outside the package in hand, or the
3.11 suite fails beyond the 57 files, I stop and report.

---

## 1. Findings

### 1.1 Repository state versus START_HERE §2

| Check | Expected | Found |
|---|---|---|
| HEAD | — | `spec-integration/auto` at `3e1c815` |
| `master` | at `3e1c815` | **Local `master` is at `70101d3`**, 21 commits behind. `origin/master` is at `3e1c815`. |
| Tags | none | none |
| Working tree | clean apart from `docs/milestones/` | **57 tracked files modified and uncommitted** (362 insertions, 357 deletions) |
| Floor venv | exists | **None on this machine.** Only `.venv` exists (Python 3.12.7, numpy 2.5.5). |

### 1.2 The 57 uncommitted files are an unrecorded Python 3.11 fix

- 55 library files: 294 dataclass fields in 161 classes changed from a mapping default (`= EMPTY`,
  `= MappingProxyType(...)`) to `field(default_factory=lambda: ...)`.
- 2 hygiene tests: one f-string assertion now runs only on Python 3.12+ (PEP 701). This loosens those tests on 3.11.
- Cause, reproduced: Python 3.11.9 raises `ValueError: mutable default <class 'mappingproxy'>`; 3.12 accepts it.
- `pyproject.toml` declares `requires-python = ">=3.11"` and two CI legs use 3.11, so **the committed 0.9.0 tree
  very likely does not import on 3.11**. CI status could not be checked (no `gh` CLI).
- The fix is complete (0 remaining cases by a static and a runtime check) and nothing reads these fields from the
  class. It has no regression test and no CHANGELOG entry.
- The M01 floor count (21,573) cannot have come from Python 3.11. A 3.11 floor run is a new baseline.

### 1.3 Extractor audit on Windows

| Run (in memory, no file written) | Result versus BRIEF §5 |
|---|---|
| Clean clone at `3e1c815` | Identical on every figure |
| Clean clone at `f2f2233` | Identical on every figure |
| Live working tree | Identical except test lines, 149,252 vs 149,247 (the uncommitted edits) |

The extractor runs on Windows unchanged. A build takes about 78 s at `3e1c815`.

### 1.4 CDN links

| URL in `index.html` | Result |
|---|---|
| cdnjs `d3/7.9.0/d3.min.js` | 200 |
| cdnjs `plotly.js/2.35.2/plotly.min.js` | **404. cdnjs has no 2.35.2**; it has 2.35.0 and 2.35.3. |
| cdnjs `KaTeX/0.16.11/katex.min.js` | 200 |
| Google Fonts CSS | 200. A fourth external dependency the brief does not list. |

Opened live, the timeline shows "Charts need plotly.js" and five more panels are silently blank, in `index.html`
and in both copies of `story_standalone.html`, the frozen M01 snapshot included.

### 1.5 Other errors in the hand-off or the prototype

| # | Finding |
|---|---|
| F1 | "Committed figures stay byte-identical, and tests assert this" (D.2) is false. No test compares against `docs/figures/`. |
| F2 | The tour notebook calls no `dlab.viz` function; all 12 figures are drawn inline. |
| F3 | The tour pins kernel `dlab`, which exists only in this `.venv`; `nbclient` in CI would fail without `kernel_name="python3"`. |
| F4 | "No committed file contains a user name or absolute path" is already false at `3e1c815`: the owner's first name in 3 `specs/` files (17 lines, immutable under D8) and one `automation/scratch` file; `C:\ProgramData\anaconda3\python.exe` in `docs/contracts/phase6_contract.md` (2 lines) and `docs/runbooks/phase6_data_gated.md`. |
| F5 | The M01 snapshot embeds the 12 private chat URLs. |
| F6 | M01 card says 24 packages; `audit.json` says 26 (the extractor counts `__init__` and `_version`). |
| F7 | The timeline counts all source lines (98,530); the KPI counts non-blank lines (87,392). |
| F8 | G9's "41 components with no row" is partly a parser artefact: en-dash ranges are not expanded (true count 39). About 27 of them are implemented but uncited. |
| F9 | A commit subject containing "Phase N" is staged into phase N; one containing `@@` corrupts the parse. |
| F10 | An errata count mismatch prints a warning and exits 0; BRIEF §10 requires a failure. |
| F11 | Builds are not reproducible: wall-clock `generated`, CRLF on Windows, `meta.repo` is the local folder name. |
| F12 | `ticket_b_reconciliation.md` (G8) belongs to Phase 4 (added in `b47adc6`, cites TR-P4-11/12). |
| F13 | q20 (matplotlib) is a lead default, not a recorded owner decision. |
| F14 | `trace_check.py` resolves only functions importable from `src/`; a row for code under `tools/` fails as written. |
| F15 | CI checks out at depth 1, so history-based tests see one commit. |
| F16 | Sharpe, Sortino, Calmar, drawdown, hit rate, turnover and parametric VaR exist nowhere in `src/dlab`. Historical VaR/ES, forecast losses, calibration RMSE and the SE ladder exist and must be reused. |
| F17 | Six existing builders exceed the 1 s callback budget at defaults (`bs73_hedging_convergence_data` 24 s, `vs_gamma_pnl_data` 7 s, `me73_figure3_data` 3 s, `dg_dashboard_data` 2 s, `law_greek_profile_data` and `cap_curve_panels` about 1.1 s). |
| F18 | 64 of 90 `plot_*` functions take no `ax=` and never close figures; 21 renders in one process trip matplotlib's "more than 20 figures" `RuntimeWarning`, which the mandated test command turns into an error. |
| F19 | D.3 says "DO-2 corrected bounds"; the erratum is DO-04. D.4's "DO-1" is DO-01. |

### 1.6 Conflicts with AGENTS.md and how they are resolved (under O6)

| # | Rule | Resolution, and where it lands |
|---|---|---|
| C1 | "Branch per phase (`spec-integration/phase-N`)"; reading list omits milestones | AGENTS.md: milestones after the plan use `<area>/mNN-<slug>`; reading list gains `docs/milestones/README.md` and the active `PLAN.md`; "current phase" gains "or current milestone work package". WP1. |
| C2 | Tracker is complete and has no M02 row | A `## Milestones after the plan` pointer section placed after the tracker in IMPLEMENTATION_PLAN.md. No digit row (the extractor would read it as a phase). WP1. |
| C3 | "pandas only in `dlab/data/io.py`" vs D.3.3 styled tables | Wording: library rule unchanged; notebooks may use pandas for display tables. WP4. |
| C4 | No `[notebook]` extra in D2 | D2 / §2.5 amended in place; AGENTS.md extras line. WP4. |
| C5 | plotly "Not adopted" | Owner exception O2 recorded in CHANGELOG; applies to browser JavaScript in `tools/quant_story` only. WP1. |
| C6 | No analytics package in the DESIGN.md layout | DESIGN.md "Amendment 2" (dated, following Amendment 1). WP3. |
| C7 | Stop for review each phase; commit when asked | Superseded for M02 by O6, recorded in the plan and CHANGELOG. |

---

## 2. Design decisions

### 2.1 Mechanics

- **Branch:** update local `master` with `git fetch origin master:master` (fast-forward only, no checkout), then
  `git switch -c viz/m02-visualization` from `3e1c815`. The 57 edits ride along; nothing is stashed.
- **Commit 1:** `PLAN.md` and the milestone documents. **Commit 2:** the 3.11 fix with its tests.
- **Tags, local:** `v0.9.0` on `dc42681`, `m01-spec-integration` on `3e1c815`.
- **Project summary stays at the repository root** (the M01 card and README link to it there).
- **Version:** 0.10.0 at close. The 3.11 fix is recorded in the same CHANGELOG release as a behaviour change.
- **Commit subjects** start `M02 WPn:`; they never contain "Phase <digit>" or `@@` (F9).
- **Floor venv:** `.venv126` on Python 3.11, numpy 1.26.4, scipy 1.11.4, as the CI floor leg.
- **Line endings:** a `.gitattributes` (`*.html`, `*.json`, `*.js`, `*.sha256`, `docs/figures/**/*.txt` as
  `text eol=lf`; `*.png` binary), because `core.autocrlf=true` here and three figure `.txt` files already differ.
- **Pushes:** the M02 branch is pushed to origin at package ends so CI runs on Linux. Without `gh` I cannot read the
  result; I will ask the owner to relay it or install `gh`.

### 2.2 Track B

- **Home:** `tools/quant_story/` (extractor, `index.html`, `app.js`, `curated.json`, `chat_corpus.json`, README).
  Tests in `src/dlab/tests/tools/`, skipped with a reason when `tools/` is absent.
- **Generated files:** working copies of `data.js` and `story_standalone.html` are git-ignored. Only snapshots under
  `docs/milestones/MNN_*/` are committed.
- **CDN (O2):** plotly.js 2.35.3 on cdnjs; `integrity` (sha384) and `crossorigin` on all three scripts; Google Fonts
  removed. Every plotly panel shows a "did not load" message instead of staying blank.
- **`--rev` made complete (G14):** read the tree with `git -c core.autocrlf=false archive <rev>` into a temporary
  folder (`tarfile`, `filter="data"`, whole tree, no pathspecs). Git calls stay on the real repository. Both anchors
  then reproduce from any checkout. `curated.json` and `chat_corpus.json` always come from beside the script.
- **"Frozen" redefined:** a snapshot is data at `--rev X` built by the tool at commit Y; `audit.json` records both.
  A slow test rebuilds each committed `audit.json` from its recorded revision.
- **M01 snapshot (O3):** not committed in WP1. Regenerated once at the end of WP2 and committed there.
- **Chat links (O3):** URLs removed from `chat_corpus.json`; a git-ignored `chat_links.local.json` may add them
  locally. The hygiene scan gains a `claude.ai/chat/` pattern. The C06/C07 Black-Scholes mapping is labelled
  "inferred" in the data.
- **TRACEABILITY:** `trace_check.py` learns to resolve `tools/<path>.py::<name>` statically, as it does for tests
  (F14). The extractor's traceability parser learns `## M02` sections before the first `TR-M02` row exists.

### 2.3 Track A

- **Notebook (O4):** new `notebooks/dlab_dashboard.ipynb`, six tabs, one per phase group. Committed with outputs
  cleared, kernel `python3`, no timestamps; a test enforces it. The tour is not edited.
- **Panel registry:** a widget-free module `src/dlab/viz/dashboard.py` holds, per panel: id, tab, builder, plot
  function, default parameters, measure label, live controls. One `render(panel_id, **params)` closes the previous
  figure (F18). Notebook cells only bind widgets to it. Tests iterate the registry, so every panel is testable
  without a browser.
- **`[notebook]` extra:** `ipywidgets>=8`, `ipykernel>=6`, `nbclient>=0.8`, `nbformat>=5.7`, `notebook>=7`,
  `matplotlib>=3.7`, `pandas>=2.0`. ipympl is left out; charts re-render inline and sliders use
  `continuous_update=False`. Cost: no rotatable 3-D view.
- **Statistics layer:** new package `src/dlab/analytics/`, numpy and scipy only, **outside `dlab.__all__`** (as
  `viz` is). It has its own result sealing and never imports `dlab.viz` or `dlab.tests` (an existing test bans
  both). Oracle values are passed in as arguments.
- **Previews:** because outputs are cleared, a git-ignored export writes one PNG contact sheet per tab at each
  package end. A committed static HTML export (D.5 item 3, optional) is deferred.
- **Speed (D.3.5):** tested by mechanism, not by stopwatch. A call-count test proves that changing a cheap control
  triggers no refit and no new simulation. The six slow builders (F17) are computed once per tab with reduced
  defaults and cached; their expensive parameters are not live sliders. Measured times are reported, not asserted.
- **Leak scan (G15):** `tools/hygiene_scan.py`, standard library, run in the suite over `git ls-files` plus a story
  built to a temp folder and notebook JSON (decoded sources, outputs, metadata). Patterns: home and drive paths
  (uppercase drive letter), `AppData`, `site-packages`, e-mail shapes, `claude.ai/chat/`. The local git identity is
  checked only in a local mode, not in the suite, so results do not differ by machine. A documented allow-list
  covers F4, `noreply@anthropic.com` and two false e-mail shapes. BRIEF §10 bullet 5 is therefore met as "no new
  hit; pre-existing hits listed".
- **D.4 byte-identity (F1):** a manifest outside `docs/figures/` records hashes of the 102 figures, the 19 static
  scripts and the tour notebook, taken from the `3e1c815` blobs (text files hashed after CRLF→LF). A test compares.
  This detects any change; it does not prove regeneration is identical, and says so.
- **ERRATA (D.4):** every sanity value shown in the dashboard comes from an oracle or an ERRATA entry (for example
  DO-01 13.8086%, DO-04 bounds), never from spec print.

### 2.4 Chart tiers (O5)

| Tier | Content | New library code |
|---|---|---|
| **Must** | All six tabs from existing builders: Greeks atlas, regime maps, shadow Greeks, value curve, sign table; Heston/Merton/law smiles and densities; attribution waterfalls and Taylor-error heat-map; defined-outcome payoff, cap curves, engine comparison, NAV walk, Jacobian as a table; MFIV strip, replication error, gamma P&L, convexity; conditional-vol paths, term structure, news impact, rough-vol scaling, VRP history; smile fit, identifiability, SABR density and deltas, box curve; frontier, scree and Marchenko-Pastur, s-score, OU recovery, Bachelier comparison and first passage, Heston-93, identification power, relationship graph, VaR fan, SE ladder. Plus the statistics panel. | registry and wrappers only |
| **Should**, in this order | 1 model-vs-model price and error table · 2 dollar-Greek bars by underlying, structure, fund · 3 spot×vol P&L grid · 4 leg-bump Jacobian heat-map · 5 Diebold-Mariano heat-map and QLIKE/MSE table · 6 implied-vol surface slices with arbitrage findings · 7 calibration residual heat-map · 8 frontier weights stack and effective N · 9 Heston four-way vega bars · 10 Mincer-Zarnowitz scatter | one tested `*_data` builder each |
| **Could** (out of M02) | 3-D IV surface, multistart spread, rolling-origin loss paths, variance-swap MTM path, fair strike vs realized, jump bias, eigenportfolio weights, FDR and size panels, GARCH fit diagnostics, SABR risk bars, SABR smile from raw parameters, book-builder widget, static HTML export | listed in `docs/visualization.md` as not covered |

### 2.5 Gaps G1 to G16

| Gap | Verdict | Reason |
|---|---|---|
| G1 home and governance | Do now (WP1) | Everything else depends on where the code lives. |
| G2 extractor tests | Do now (WP2) | The parser depends on five markdown shapes and has no test. |
| G3 generated files | Do now (WP1) | Ignore working copies, commit snapshots only. |
| G4 CDN | Do now (WP2) | One link is dead today. |
| G5 benchmarks | Defer | Timing guards vary 2-3x on this laptop (CHANGELOG O-2). Close-out stores `pytest -m performance` durations as raw data for a later chart. |
| G6 chat links | Do now (WP1) | Decided: links stay out. |
| G7 milestone-aware stepper | Do now (WP6) | Otherwise every M02 commit lands in "post". |
| G8 runbook mapping | Do now (WP6) | One entry: ticket_b belongs to Phase 4. |
| G9 uncited components | Do now: parser and chart label (WP6). Defer: citing the 27 ids in TRACEABILITY | The backfill is M01 governance; the list goes on the M02 card. |
| G10 Picasso overlay | Drop from M02 | Needs another repository and a duplication rule. |
| G11 editorial `curated.json` | Do now: consistency test (WP2). Drop: deriving formulas from docstrings | Formulas are editorial; the test stops drift. |
| G12 rebuild at close | Do now (WP1 text, WP7 use) | Checklist line in the milestone README and AGENTS.md. |
| G13 plotting policy | Do now (WP1) | Decided: exception recorded. |
| G14 `--rev` | Do now (WP2) | Needed to test the anchors from any checkout. |
| G15 hygiene scan | Do now (WP1) | Shared by both tracks; nothing guards it today. |
| G16 cross-links | Do now (WP6) | Needs the dashboard tab names from WP5. |

### 2.6 How the two tracks meet

- **Linked.** In the build story's package inspector each package shows its viz module, figures folder, static
  script, tour section and dashboard tab. The map is a hand-written `links` block in `curated.json`, labelled as
  such; a test checks every path and heading exists. Targets are written relative to the output file.
- **Linked back.** `docs/visualization.md` and the dashboard's last cell point to the build story.
- **Kept separate.** The build story never imports `dlab`. The dashboard never reads `data.js`. `dlab.analytics`
  knows nothing about either. No number is copied between them.

---

## 3. Work packages

Run serially, back to back (O6): `WP1 → WP2 → WP3 → WP4 → WP5 → WP6 → WP7`. Each follows AGENTS.md: tests first,
then code, then CHANGELOG and TRACEABILITY under that package's own sub-heading, then a local commit and a short
written report. Gate for packages touching `src/`: both full suites, `trace_check`, hygiene scan, manifest.

Shared files have one owner: `tests.yml`, `pyproject.toml`, `_util/compat.py` → WP4. `viz/__init__.py` and the
`test_p*_imports.py` pins → WP4 then WP5. `docs/conventions.md` §14 → WP3, §15 → WP5. `curated.json` → WP2, WP6.

### WP1 — Scaffold and baseline

- **Commit 1 (docs):** `docs/milestones/` README, M01 card (no snapshot), M02 card, START_HERE, BRIEF, PLAN;
  amendments C1, C2, C5, C7; G12 checklist line.
- **Commit 2 (3.11 fix):** the 57 files; `src/dlab/tests/infra/test_dataclass_defaults.py`; CHANGELOG.
  - Tests first. Static rule: in every dataclass, an annotated field whose annotation matches
    `\b(Mapping|MutableMapping|dict|Dict|MappingProxyType)\b` (not `ClassVar`) may have no default, `None`, or
    `field(...)` without `default=`. Runtime rule: no `dataclasses.fields` default is an unhashable object. The
    static rule is shown failing on `3e1c815` content (294 hits) without touching the working tree, then passing.
  - Create `.venv126`; run both suites; record the 3.11 floor counts as a new baseline with the difference explained.
- **Commit 3 (tooling):** move the prototype to `tools/quant_story/` with chat URLs removed; `.gitignore`;
  `.gitattributes`; `tools/hygiene_scan.py`; the byte-identity manifest; `tools/trace_check.py` extension;
  `## M02 — Visualization` section in TRACEABILITY and an "M02 (unreleased)" section in CHANGELOG.
- **Tests first:** hygiene scan (planted leaks caught, allow-list respected, scanner excludes its own fixtures);
  manifest test; `tools/` function case and a broken case for `trace_check`.
- **Acceptance:** `import dlab` works on Python 3.11; both suites green; the extractor runs from
  `tools/quant_story/` and its errata count matches; nothing generated is tracked; scan green; local tags exist.
- **Report:** suite counts on both venvs, the governance diffs, the scan report.

### WP2 — Track B hardening

- **Files:** `tools/quant_story/**`; `src/dlab/tests/tools/test_quant_story_*.py`; `curated.json`.
- **Tests first:**
  - both BRIEF §5 anchors through `--rev` (slow; one cached build per revision; skipped with a reason on a shallow
    clone);
  - HEAD invariants: parsed errata count equals the stated count; every traceability package exists; every layer
    entry exists and every package has a layer; every stage has a spotlight; every cited errata id exists;
  - errata mismatch exits non-zero (F10); two builds of one revision are byte-identical with LF (F11);
  - parser unit tests on small fixtures for each governance shape, including a `## M02` traceability section;
  - the standalone file has no `src=` or `href=` beyond the three pinned URLs with their hashes, and its inlined
    data parses; an opt-in network test checks the hashes live.
- **Code:** `--rev` via archive; `--repo`, `--out`, `--check` (writes nothing); lazy repository lookup; UTF-8
  stdout; clear errors for missing git or unknown revision; packages counted without `__init__` and `_version`
  (F6); non-blank per-commit line counts (F7); fixed `meta.repo`; `generated` taken from the commit date.
- **Then:** regenerate and commit the M01 snapshot and `audit.json`; correct the M01 card.
- **Acceptance:** BRIEF §10 bullets 2 to 4 on Windows; Linux through CI. A manual browser check with no console
  errors, recorded as manual.
- **Report:** audits at both anchors; every derived number that changed and why (packages 26→24, timeline lines).

### WP3 — Statistics layer

- **First artefact, before tests:** a one-page convention table in `docs/conventions.md` §14 fixing each definition.
  Defaults I will propose: per-period risk-free rate as a required argument; Sortino with a required target and
  full-sample denominator; drawdown on a wealth curve from simple returns, and a separate dollar drawdown for
  additive P&L (Calmar undefined without a capital base returns NaN with a diagnostic); excess kurtosis and
  skewness with the estimator named in the field; annualisation always explicit (ERRATA MK-10, GV-15); two-way
  turnover; hit rate excluding zeros; VaR and ES with tail probability alpha in (0, 0.5) and losses positive, as
  `var_es` (conventions §13 VR1-VR8). Measure label `P` for realised-series statistics.
- **Files:** `src/dlab/analytics/{__init__,_result,performance,risk,quality}.py`; `src/dlab/tests/analytics/**`;
  `src/dlab/tests/_m02_oracle/**`; `src/dlab/tests/infra/test_m02_imports.py`; DESIGN.md Amendment 2.
- **Scope:** `performance` (mean, volatility, Sharpe, Sortino, Calmar, drawdown and duration, skewness, kurtosis,
  hit rate, turnover); `risk` (historical and P-scenario VaR/ES delegated to `var_es`; parametric normal and
  Cornish-Fisher; confidence bands; Greek exposures and stress P&L as thin wrappers over `exposure`); `quality`
  (pricing-error table, convergence order checked against `tests._helpers.loglog_slope`, SE-ladder, calibration
  RMSE and forecast-loss tables as wrappers).
- **Tests first:** hand-computed goldens on a short series; closed-form VaR/ES for normal and Student-t; shift and
  scale invariants (hypothesis); input-policy and NaN cases; label, units and `to_record()` checks; a unit-literal
  scan; import direction (no `viz`, no `tests`; `import dlab` does not load it).
- **Acceptance:** D.5 item 2; no existing public signature changes.

### WP4 — Dashboard infrastructure and the Must tier

- **Spike first:** a two-cell in-memory notebook under the exact suite command on Windows. Known risks to settle:
  the zmq "Proactor event loop" `RuntimeWarning` under `-W error`; kernel working directory and `PYTHONPATH`; a
  first-cell assertion that the kernel's interpreter and `dlab.__file__` match the test process.
- **Files:** `pyproject.toml`; `src/dlab/_util/compat.py`; `src/dlab/viz/dashboard.py`; `src/dlab/viz/__init__.py`;
  `notebooks/dlab_dashboard.ipynb`; `src/dlab/tests/notebooks/test_notebooks_headless.py`;
  `src/dlab/tests/viz/test_dashboard_registry.py`; `.github/workflows/tests.yml` (notebook leg; `fetch-depth: 0`);
  amendments C3, C4.
- **Tests first:**
  - per panel, from the registry: `render` with defaults succeeds outside any widget (this is the pass/fail gate,
    because a widget `Output` swallows exceptions); every visible axis has x and y labels with a unit, or the panel
    is on an explicit exemption list; the figure carries the panel's measure label; the builder is one of
    `dlab.viz`'s;
  - call-count test for caching;
  - headless run of the dashboard and of the tour: no error output, no traceback text in widget output, under 2
    minutes; skipped with a reason where the extra is absent (including `.venv126` unless installed);
  - the committed dashboard has no outputs, kernel `python3`.
- **Acceptance:** all six tabs work from existing builders; the display-unit toggle goes through `ConventionSet`.
  Existing `plot_*` functions are not edited (the manifest guards them); missing labels are fixed in wrappers.
- **Report:** PNG contact sheets per tab; measured callback times; the local launch command.

### WP5 — Should tier, statistics panel, tables, documentation

- **Files:** new builders, each in a **new** M02 viz module with a fixed prefix (`px_` pricing, `ex_` exposure, and
  one per further domain) rather than appended to Phase 4/5 modules whose export lists are pinned by exact
  equality; `viz/__init__.py`; `test_m02_imports.py`; the registry; the notebook; `docs/visualization.md`;
  `docs/conventions.md` §15; README.
- **Tests first:** each builder against independent values; labels and units; lazy import; unique prefixes; the
  registry tests then cover the new panels automatically.
- **Scope:** the ten Should items in order; the statistics panel fed by `dlab.analytics`; styled pandas tables in
  which each tab's sanity checks show as pass or fail, using only diagnostics the builders return.
- **Rule:** if a Should item cannot be finished to the test standard, it moves to "not covered" and is named in the
  report. Nothing is drawn from notebook-side computation.
- **Acceptance:** D.5 items 1, 4 and 5, with the tiering of §2.4 as the agreed scope.

### WP6 — Track B content

- **Files:** `tools/quant_story/**` and its tests.
- **Scope:** stages read from `docs/milestones/README.md`, so the stepper shows M01 and M02 and phase matching is
  limited to M01's commit range (G7, F9); runbook map (G8); component ranges and the "no row" label (G9, F8);
  cross-links (G16); `dlab/analytics` assigned a layer.
- **Tests first:** staging on a synthetic commit list; range expansion; link targets exist.
- **Acceptance:** at HEAD the story shows M02 as a stage with its commits; the M01 audit still reproduces.

### WP7 — Close-out

- Version 0.10.0; CHANGELOG release entry; TRACEABILITY rows complete; README and ROADMAP.
- Both suites, `trace_check`, scan, manifest; `pytest -m performance` durations stored in the milestone folder.
- Snapshot with `--snapshot docs/milestones/M02_visualization` at the last work commit; the card, index row and
  snapshot go in the close-out commit, which gets the local tag `m02-visualization`.
- **Acceptance:** §5 below. **Then stop and ask** before any merge to `master` or any tag push.

---

## 4. Test runs

- No full suite was run during planning.
- Expected: about 27 minutes per suite, serial (CHANGELOG records 27.4 and 26.0 minutes at v0.9.0), so about 55
  minutes for both.
- Full runs at the end of WP1, WP3, WP4, WP5 and WP7 (about 5 hours in total). WP2 and WP6 touch no library code
  and run `infra/`, `tools/` and the fast suite. Targeted tests run continuously.
- Command: `python -m pytest -q -p no:cacheprovider -W error::RuntimeWarning --strict-markers`, in `.venv` and in
  `.venv126`.

## 5. Verification at the end

1. Both suites green; `trace_check` passes; hygiene scan green; byte-identity manifest unchanged.
2. `python tools/quant_story/build_story_data.py --rev 3e1c815 --check` and `--rev f2f2233 --check` print BRIEF §5,
   on Windows here and on Linux in CI.
3. Each committed `audit.json` rebuilds from its recorded revision.
4. The M02 `story_standalone.html` opens from disk with no console errors (manual).
5. `dlab_dashboard.ipynb` and `dlab_tour.ipynb` run headless in under 2 minutes; every registry panel renders.
6. `docs/milestones/M02_visualization/` holds the card, plan, snapshot and audit.

## 6. Risks

- **Pinned tests.** Export lists, prefixes and `__init__` order are pinned by `test_p3..p8_imports`. New names go in
  new modules and a new `test_m02_imports.py`; no existing pin is loosened.
- **Windows kernel behaviour** under `-W error`. Settled by the WP4 spike before any notebook work.
- **Widgets are tested only at default state.** Interaction is checked by hand and shown in the contact sheets.
- **CI visibility.** Without `gh`, Linux results depend on the owner relaying them.
- **Existing figures lacking unit labels** may fail the new axis test; fixed in wrappers, never in old `plot_*`.

## 7. Critical files

- `tools/quant_story/build_story_data.py`, `index.html`, `app.js`, `curated.json`, `chat_corpus.json`
- `src/dlab/analytics/` (new); `src/dlab/viz/dashboard.py` (new); `src/dlab/viz/__init__.py`
- `notebooks/dlab_dashboard.ipynb` (new); `notebooks/dlab_tour.ipynb` (unchanged)
- `tools/trace_check.py`; `tools/hygiene_scan.py` (new)
- `pyproject.toml`, `.github/workflows/tests.yml`, `.gitignore`, `.gitattributes` (new)
- `AGENTS.md`, `DESIGN.md`, `IMPLEMENTATION_PLAN.md`, `CHANGELOG.md`, `docs/TRACEABILITY.md`, `docs/conventions.md`
- Reused: `dlab.tests._helpers` (`assert_close`, `assert_mc_within`, `loglog_slope`, `independent_seeds`);
  `dlab.exposure.p_scenarios.var_es`; `dlab.volforecast.evaluation`; `dlab.models.paths.se_ladder`;
  `dlab.core.result.validate_measure`; `dlab._util.compat.require_extra`; `dlab.core.daycount.SESSIONS_PER_YEAR`;
  `dlab.greeks.units.ConventionSet`; the 94 existing `dlab.viz` builders.

## 8. Questions for the owner

Answered in this session: BRIEF Q3, Q4, Q5 (links), Q6 (order, now serial), and my questions on the 3.11 edits, the
notebook, chart scope, cadence, pushes and amendments.

Assumed unless you say otherwise; none blocks the start:

1. Branch `viz/m02-visualization` and the two local tags, as the brief proposes (BRIEF Q1).
2. The project summary stays at the repository root (BRIEF Q2).
3. C06 → `SPEC_black_scholes_1973.md` and C07 → `_v2.md`. The spec contents are consistent with this but cannot
   prove it; it is labelled "inferred" until you confirm (BRIEF Q5).
4. The Picasso overlay is dropped from M02 (BRIEF Q7).
5. The Part E defaults stand; none blocks this milestone (BRIEF Q8).
6. The floor venv uses Python 3.11, as CI does.
7. Version 0.10.0 at close.
8. Pre-existing name and path hits (F4) are allow-listed, not edited.
9. The 27 implemented-but-uncited component ids are left for a later governance pass and listed on the M02 card.

Still needed from you, when convenient:

10. Is CI red on the two Python 3.11 legs at `3e1c815`? I could not check.
11. After I push the M02 branch, please relay the CI result or install the `gh` CLI.
