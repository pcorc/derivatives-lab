# Milestones

One folder per milestone. A milestone is one branch of work that ends in a reviewed merge to `master`.
Each folder holds what a newcomer (human or AI) needs to understand that branch without replaying it.

| Id | Branch | Range | Version | Suite (numpy 2.x / 1.26 floor) | Status | Folder |
|---|---|---|---|---|---|---|
| M01 | `spec-integration/phase-0` … `spec-integration/auto` | `f0202ab` → `3e1c815` (23 commits) | 0.9.0 | 22,077 / 21,573 passed, 0 failed | complete | [M01_spec-integration](M01_spec-integration/MILESTONE.md) |
| M02 | `viz/m02-visualization` (from `master` at `3e1c815`) | `e90c273` → `a908968` (8 work commits, then the close-out commit, tag `m02-visualization`) | 0.10.0 | 22,284 / 21,666 passed, 0 failed | complete | [M02_visualization](M02_visualization/MILESTONE.md) |
| M03 | `viz/m03-visualization-complete` (from `master` at `5fd2f04`) | `b0274ea` → `1f3574f` (4 work commits and a merge of the CI fix, then the close-out commit, tag `m03-visualization-complete`) | 0.11.0 | 22,775 / 22,087 passed, 0 failed | complete | [M03_visualization-complete](M03_visualization-complete/MILESTONE.md) |
| M04 | `models/m04-engines` (from the M03 head `1f3574f`) | `cb17642` → close-out (3 work commits and a merge of master, then the close-out commit, tag `m04-engines`) | 0.12.0 | 23,171 / 22,477 passed, 0 failed | complete | [M04_engines](M04_engines/MILESTONE.md) |

## What every milestone folder contains

| File | Written | Content |
|---|---|---|
| `MILESTONE.md` | at start, updated at close | The card: goal, branch, commit range, version, suite counts, what shipped, what was deferred, links |
| `BRIEF.md` | at start | The hand-off brief the planning session worked from (if there was one) |
| `START_HERE.md` | at start | The instructions given to the planning session (if there was one) |
| `PLAN.md` | after planning | The approved plan, as approved |
| `story_standalone.html` | at close | Build-story dashboard frozen at the milestone's last commit |
| `audit.json` | at close | The extractor's audit at that commit: counts for commits, errata, traceability, source, tests |

## Convention

1. **Open.** Create `docs/milestones/MNN_<slug>/` with `MILESTONE.md` (status `planning`). Branch from `master`:
   `<area>/mNN-<slug>`. One milestone, one branch.
2. **Plan.** Planning session reads `START_HERE.md` and `BRIEF.md`, the owner approves, the plan is saved as `PLAN.md`.
3. **Build.** Under `AGENTS.md`: tests first, CHANGELOG, TRACEABILITY, both suites green.
4. **Close.** Run the story extractor with `--snapshot docs/milestones/MNN_<slug>`, fill in the card, add the row
   above, and tag the last commit `mNN-<slug>`. Merge to `master` only when the owner says so.

Files here follow the repository rule: no user names, no e-mail addresses, no absolute local paths.
