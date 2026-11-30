# M02 Visualization: hand-off brief for the planning session

Repository derivatives-lab, package dlab 0.9.0. Written 2026-11-30 against commit 3e1c815 on master. This brief travels with the hand-off archive that unpacks to docs/milestones/. It asks for a plan, not code.

The specification-integration plan is complete (milestone M01). The next milestone, M02, makes the library visible. It has two tracks. Track A shows what the library does: the dynamic tour notebook and a statistics layer, specified in Part D of PROJECT_SUMMARY_2026-11-30.md. Track B shows how the library was built: the quant_story dashboard, for which a working prototype is included here. This brief sets up the branch and the milestone folder, points to Part D for Track A, and documents Track B in full.


## 1. What is in the hand-off archive

| Path under docs/milestones/ | Content |
|---|---|
| README.md | Milestone index and the convention for every future branch |
| M01_spec-integration/MILESTONE.md | Card for the completed milestone: range, versions, suite counts per stage |
| M01_spec-integration/story_standalone.html, audit.json | Build story and extractor audit frozen at 3e1c815 |
| M02_visualization/START_HERE.md | Instructions for the planning session |
| M02_visualization/BRIEF.md | This document |
| M02_visualization/MILESTONE.md | Card for M02, status planning |
| M02_visualization/prototype/quant_story/ | The Track B prototype: extractor, dashboard, two hand-written inputs, generated data |

Nothing in the archive is tracked by git yet. The plan decides what is committed and where it finally lives.


## 2. Where the repository stands

| Item | State at 3e1c815 |
|---|---|
| Branches | master and spec-integration/auto point at the same commit; no tags |
| History | 23 commits, linear, f0202ab to 3e1c815; release commit for 0.9.0 is dc42681 |
| Suite | 22,077 passed, 7 skipped, 0 failed on numpy 2.5.5; 21,573 / 70 / 0 on the numpy 1.26.4 floor |
| Governance | 321 errata, 229 catalogued components, 271 traceability rows (246 implemented, 6 partial) |
| Automation | automation/STATE.md reads STATUS: COMPLETE |
| Visual assets today | dlab/viz with one module per domain, 19 static notebook scripts, 102 files under docs/figures in 17 folders, the executed notebooks/dlab_tour.ipynb (112 cells) |


## 3. Branch and milestone mechanics

Proposed defaults. The planning session confirms or amends them; nothing is run until the owner approves.

1. **Tag the finished milestone.** git tag v0.9.0 dc42681 and git tag m01-spec-integration 3e1c815. Push tags only on the owner's word.
2. **Create the branch.** git switch master, git pull, git switch -c viz/m02-visualization. One milestone, one branch, named area/mNN-slug.
3. **First commit on the branch.** The docs/milestones/ scaffold: README.md, the M01 card with its snapshot, the M02 card, START_HERE.md, BRIEF.md and the approved PLAN.md. Whether the prototype is committed where it sits or moved first is gap G1.
4. **Work.** Under AGENTS.md: tests first, CHANGELOG, TRACEABILITY, both suites green, tools/trace_check.py passing.
5. **Close.** Run the extractor with --snapshot docs/milestones/M02_visualization, complete the M02 card, add its row to the index, tag m02-visualization, then ask the owner before merging to master.

The project summary currently sits at the repository root. The plan should say whether it stays there or moves into M01_spec-integration/ with a pointer left behind; the M01 card links to it either way.


## 4. Track A: the library, made explorable

Part D of the project summary is the binding brief and is not repeated here. In outline: make notebooks/dlab_tour.ipynb dynamic with ipywidgets, reuse the viz *_data functions as the only source of chart data, add a tested statistics layer (return, risk and model-quality statistics, each with a measure label), use styled tables in notebooks only, keep callbacks under about one second, and write docs/visualization.md. Its constraints (D.4) apply to the whole milestone, Track B included.

Decisions Part D leaves to the plan: the [notebook] extra and whether ipympl is in it; where the statistics module lives (dlab/viz or a new analytics package); upgrade the tour notebook in place or add dlab_dashboard.ipynb; how the notebook is executed headless in CI; how saved outputs are scanned for leaked paths.


## 5. Track B: the build story prototype

| File | Role | Origin |
|---|---|---|
| build_story_data.py | Extractor, standard library only. Parses git, the plan tracker, ERRATA, COMPONENT_CATALOG, TRACEABILITY, runbooks, automation state and the AST of src/dlab. Finds the repository root by walking up to .git. Flags: --rev, --standalone, --snapshot DIR. | hand-written |
| data.js | window.DLAB_STORY = {...}, about 725 kB. | generated |
| index.html, app.js | The dashboard. Plain CSS, no build step. Loads d3 7.9.0, plotly.js 2.35.2 and KaTeX 0.16.11 from cdnjs. | hand-written |
| story_standalone.html | index.html with data.js and app.js inlined, about 800 kB. | generated |
| chat_corpus.json | The 12 research chats and the spec each produced. The chats are not in the repository. | hand-curated |
| curated.json | Layer taxonomy (8 layers), KaTeX formulas per package, one formula spotlight per stage. | hand-curated |

Panels: KPI ribbon with sparklines; stage stepper with a formula spotlight, which filters every other panel; package dependency graph in 8 layers with a package inspector; commit timeline with test growth and a spec-to-phase track; Sankey from spec to verdict to package to validation tag, with a searchable errata register; code treemap and test code by area; verdict heatmap, component status and data-gated runbooks.

**Verified audits.** Two anchors, each printed by the extractor with that commit checked out. Use them as regression values for the extractor's tests.

| Source | At f2f2233 (Phase 8 work in progress) | At 3e1c815 (final) |
|---|---|---|
| Commits | 20 | 23 |
| Package version | 0.8.0 | 0.9.0 |
| Last recorded suite | 18,618 | 22,077 |
| Suite by stage | 43, 53, 1115, 4494, 6140, 7345, 10293, 15465, 18618 | the same, then 22077 |
| ERRATA entries (file's own count) | 320 (320) | 321 (321) |
| Errata cited in source / wired | 304 / 311 | 305 / 312 |
| Catalogued components | 229 | 229 |
| Traceability rows | 225: 200 implemented, 6 partial, 15 deferred, 3 planned, 1 moved | 271: 246 implemented, 6 partial, 17 deferred, 1 moved, 1 owner-gated |
| src/dlab files / non-blank lines | 174 / 87,061 | 174 / 87,392 |
| Test files / lines / test functions | 665 / 148,311 / 7,501 | 677 / 149,247 / 7,562 |

The final column agrees with the project summary on every figure the two share: 22,077 passed, 321 errata, and 252 implemented-or-partial traceability rows.


## 6. How the extractor derives things

- **Stage of a commit.** Commits before the 'Phase 0' commit are 'pre'. A subject containing 'Phase N' takes N. An unnumbered commit takes the stage of the next numbered commit. Unnumbered commits after the last numbered phase form a 'post' stage; 3e1c815 is the first.
- **Stage state.** 'complete' comes from the plan tracker. A stage with commits that the tracker does not mark complete is 'in progress'.
- **Suite counts.** First 'N passed' in the tracker row is the numpy 2.x run, the second the 1.26 floor. Baseline, Phase 0 and Phase 1 fall back to the matching CHANGELOG section.
- **Per-commit size.** git grep -c at each commit: lines in src, lines in tests, and 'def test_' definitions. Parametrized tests count once, so this line sits below the suite count.
- **Errata entry.** A line starting with a bold XX-NN id followed by verdict, section and claim id, then labelled bullets. Origin is 'review' inside a spec section and 'Pn' inside a 'Phase n additions' section. Clarifications without a new id are not counted.
- **Wired.** An errata id is wired if it is cited in a source file or listed on a traceability row whose status is implemented or partial.
- **Package edges.** Every import of another dlab package anywhere in a module, including lazy imports inside functions. Direction is dependency to dependent.
- **Sankey.** One unit per errata entry, split equally across its linked packages, then across those packages' traceability tags in proportion to their row counts.
- **Component status today.** Best status among traceability rows that cite the component id: 182 implemented, 6 deferred, 41 with no row citing them.
- **--rev.** Narrows the git history only. Governance files and the source tree are always read from the working tree, so an old audit needs that commit checked out.


## 7. What was and was not tested

- Tested: the page rendered in headless Chromium against the real data at both anchors, with clicks on stages, a package, the treemap toggle, the errata search and row expansion. No console or page errors.
- Tested: the extractor run from docs/milestones/M02_visualization/prototype/quant_story/ inside a clean clone. It left only docs/milestones/ untracked.
- Tested: the archive scanned for user names and absolute paths. None found. The chat links are the one open item (G6).
- Not tested: the live cdnjs URLs. The render used local npm copies of the same three library versions.
- Not tested: the extractor on Windows. It uses pathlib, subprocess without a shell and explicit UTF-8, but has only run on Linux.
- Not tested: any interaction with the repository's own test suite. No test in src/dlab/tests knows about these files.


## 8. Gaps and decisions for the plan

| # | Gap | Options to weigh |
|---|---|---|
| G1 | Home and governance. The prototype was written outside the phase workflow and sits in a hand-off folder. | Final home (tools/quant_story/ for code with snapshots under docs/milestones/, or elsewhere); TRACEABILITY INFRA row; CHANGELOG entry. |
| G2 | No tests for the extractor. It depends on the exact markdown shapes of five governance files. | pytest module asserting the section 5 anchors, plus invariants at HEAD: parsed errata count equals the count ERRATA.md states; every traceability package exists. |
| G3 | Generated files are large and change with every commit. | Commit only milestone snapshots and ignore working copies; or build in CI as an artifact. |
| G4 | CDN dependency, unverified live. | Verify the three URLs, add SRI hashes, or vendor the libraries. |
| G5 | Benchmarks have no machine-readable source; timings live in CHANGELOG prose. | docs/benchmarks.json maintained at close-out, or parse the timing-guard tests; then add the chart. |
| G6 | chat_corpus.json is hand-curated, holds 12 links to the owner's private chat sessions, and infers which Black-Scholes chat produced which draft. | Owner confirms the mapping and whether links are committed or replaced by titles only. |
| G7 | The 'post' stage lumps everything after Phase 8 together. | Teach the extractor to read docs/milestones/README.md so the stepper shows milestones after the plan. |
| G8 | ticket_b_reconciliation.md has no phase number and appears only in the whole-build view. | Map runbooks to stages in curated.json. |
| G9 | 41 catalogued components have no traceability row citing them. | Confirm deferred, renamed or untracked; separate them on the chart. |
| G10 | A Picasso overlap overlay was requested and dropped. | Needs read access to that repository and a rule for what counts as duplication. |
| G11 | curated.json formulas and layers are editorial. | Owner review; or derive from docstring 'Sources:' lines where feasible. |
| G12 | Nothing rebuilds the story when a milestone closes. | Add the --snapshot step to the close-out checklist in AGENTS.md or the milestone README. |
| G13 | Plotting policy. matplotlib is the house standard (q20) and plotly was 'not adopted, revisit on request'. The build story uses plotly.js and d3 in the browser, with no Python dependency. | Owner records an explicit exception for the standalone HTML page, or the charts are rebuilt another way. |
| G14 | --rev is partial (section 6). | Read governance files with git show at the revision, or document the worktree recipe and drop the flag. |
| G15 | Hygiene. Generated HTML, data.js and saved notebook outputs can carry names or local paths. | One scan, shared by both tracks, run in the suite. |
| G16 | The two tracks do not reference each other. | Link each package in the build story to its viz module, its figures folder and its tour-notebook section. |


## 9. Candidate work packages

1. **Scaffold.** Branch, tags, docs/milestones/ committed, PLAN.md saved. G1, G3.
2. **Track A step 1.** [notebook] extra, dynamic tour notebook for the first phase group, headless execution test, output scan. G15.
3. **Statistics layer.** Tested module with oracle-checked goldens, per Part D.3.2.
4. **Track A step 2.** Remaining phase groups, tables, docs/visualization.md.
5. **Track B hardening.** Windows run, extractor tests, CDN decision, --rev. G2, G4, G14.
6. **Track B content.** Milestone-aware stepper, runbook mapping, links into Track A, benchmarks. G5, G7, G8, G16.
7. **Close-out.** Snapshot, card, CHANGELOG, TRACEABILITY, tag, merge request. G12.
8. **Optional.** Second research track from session logs (G6), Picasso overlay (G10).


## 10. Acceptance for the milestone

- Everything in project summary D.5.
- The extractor runs on Windows and Linux with only the standard library and git on PATH, and reproduces both section 5 anchors with the matching commit checked out.
- The parsed errata count equals the count ERRATA.md states at HEAD; the build fails loudly otherwise.
- The build story opens from disk with no server and no console errors.
- No committed file contains a user name, an e-mail address or an absolute local path.
- docs/milestones/ holds a complete M02 folder: card, plan, snapshot, audit.


## 11. Questions for the owner

1. Branch name viz/m02-visualization and the two tags: approved as proposed?
2. Does PROJECT_SUMMARY_2026-11-30.md stay at the root or move into the M01 folder?
3. Where does quant_story live, and are only milestone snapshots committed?
4. Is plotly.js in a standalone HTML page an accepted exception to the matplotlib standard?
5. Are the chat links committed, and which Black-Scholes chat produced which draft?
6. Track order: Track A first as the project summary says, with Track B hardening in parallel?
7. Is the Picasso overlay still wanted?
8. Do any Part E items (q22, q24, bool inputs, SABR, timing guards) need settling before this milestone, or do the documented defaults stand?
