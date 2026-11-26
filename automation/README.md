# Unattended continuation of the spec integration (cloud routine protocol)

This folder lets a scheduled cloud Claude Code session (a "routine") continue the plan without the owner's PC.
Every run starts with no memory. **This file and `STATE.md` are the whole hand-off.** Read both in full, then
read `AGENTS.md` (repo root) before doing anything.

## What is being built
`IMPLEMENTATION_PLAN.md` phases 6–8 of `dlab` (Phase 0–5 are committed: Phase 5 = `2cc035c`, v0.6.0).
- Phase 6, P-measure volatility: binding contract `automation/contracts/p6_contract.md`.
- Phase 7, Q calibration & rates: contract `automation/contracts/p7_contract.md`, revised version if `STATE.md` says
  so.
- Phase 8, reference replications & research labs: no contract yet. Design it with the same pattern; the template is
  `automation/workflows/design_template.js`.

## Owner authorizations and rules (binding)
- **Run everything back to back.** Do not stop for owner review at phase boundaries; the owner authorized this. Raise
  genuine owner decisions in the CHANGELOG "Open owner decisions" list. Pick the documented default and keep going.
- **Git.**
  - Work only on branch `spec-integration/auto`. Push only that branch, and never force-push.
  - Never touch `master` and never open a PR. Never rewrite history.
  - Commit after every completed unit, so a run that dies loses little.
  - Every commit message ends with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- **Specs.** `specs/SPEC_*.md` are immutable (D8). `specs/ERRATA.md` is append-only, and every entry needs numeric
  evidence.
- **Owner decisions** D1–D8 (`IMPLEMENTATION_PLAN.md`), plus:
  - R1: scalar in → float; any array in → ndarray with the broadcast shape, and (1,) stays (1,).
  - R2: Dirac gamma → NaN plus a diagnostic warning.
  - R3: `seed=DEFAULT_SEED=0` is recorded; `seed=None` uses fresh entropy, which is recorded and replayable.
- **Dependencies.** Core deps are numpy + scipy only. pandas is allowed only in `dlab/data/io.py`, matplotlib only in
  `dlab/viz/` and `notebooks/`. statsmodels and arch are test oracles only. Keep the numpy ≥ 1.26 floor: never use
  `np.trapezoid`, `np.trapz` or `np.math`.
- **Testing.** Tests come first, with a failing regression test before every fix. Goldens come from independent
  oracles, never from the code under test. Never weaken tolerances.
- **Privacy.** No user names, emails or absolute local paths in any committed file. Placeholders: `<repo>` is the repo
  root; `<scratch>` is `automation/scratch/` (the design scripts the contracts cite live under
  `automation/scratch/p6_design/` and `p7_design/`).
- **Path translation for the contracts.** They were written on Windows. Read them with these substitutions:
  - `.venv\Scripts\python` → `.venv/bin/python`.
  - The numpy-1.26 floor venv `<scratch>\venv126\Scripts\python` → `.venv126/bin/python`, with `PYTHONPATH=src`.
  - `scratchpad\p6_oracle_proposals` → not used. A builder that needs an extra independent reference writes it in
    its own test helper module `_oracle_<builder>.py`.

## Every run, in order
1. **Sync.**
   - `git fetch origin`, then `git checkout spec-integration/auto`, then `git reset --hard origin/spec-integration/auto`.
     This is a fresh clone, so the reset is safe.
   - If `STATE.md` says `STATUS: COMPLETE`, print "complete" and stop without committing.
2. **Lock.**
   - If `automation/LOCK` exists, stop with "previous run active" in either of two cases:
     - it has an `expires_utc` that is still in the future. The owner's PC writes this kind of lock while it is working
       and refreshes it as it goes;
     - it has no `expires_utc`, and its `started_utc` is less than 150 minutes old.
     An expired or stale lock means the previous worker stopped. Take over from the last pushed commit, and check
     `STATE.md` → "In progress" for partly finished units.
   - Otherwise write `automation/LOCK` with `started_utc: <now>`, commit it as `automation: lock`, and push. If the push
     is rejected, another run won: stop.
3. **Environment** (about 5 min; Linux paths):
   - `python3 --version`. numpy 1.26.4 needs Python ≤ 3.12 for wheels.
   - `python3 -m venv .venv && .venv/bin/pip install -q -e ".[test,plot]" numpy==2.5.5 scipy==1.18.1
     matplotlib==3.11.2 statsmodels==0.15.0 arch==9.0.0 pandas==2.3.3`. These are the owner's pinned versions; if a
     pin is unavailable for this Python, install the nearest version and record the substitution in `STATE.md`.
   - Floor venv:
     `python3.12 -m venv .venv126 && .venv126/bin/pip install -q numpy==1.26.4 scipy==1.11.4 pytest`.
     Use `python3` if it is 3.12. If no 3.12 interpreter exists, try `uv`:
     `uv venv -p 3.12 .venv126 && uv pip install -p .venv126 ...`. If that also fails, record "floor venv unavailable"
     in `STATE.md` and the CHANGELOG. Never silently claim floor results.
   - Both venvs are git-ignored.
4. **Work.**
   - Take the next unit(s) from `STATE.md` → "Next". Work for at most about **100 minutes of wall clock**, then go to
     step 5 even if the unit is unfinished.
   - Commit a `WIP:` checkpoint and push after each completed unit.
   - **Parallelism.**
     - If the `Workflow` tool exists, run a whole wave as one workflow. Adapt `automation/workflows/*_template.js`:
       set `SP` to `<repo>/automation/scratch`, set `REPO` to the checkout path, and use Linux venv paths.
     - Otherwise use the `Agent` tool: several subagents in parallel, each on the disjoint files of its contract §13.1
       row.
     - Otherwise work sequentially.
   - **Test scope.**
     - Builders run only their own test folders plus `src/dlab/tests/infra` on both venvs, with
       `-p no:cacheprovider -W error::RuntimeWarning --strict-markers`.
     - Full suites run only at integration (G10) and at close-out.
     - Run the two full suites one after the other, never concurrently.
5. **Hand back.**
   - Update `STATE.md`: what was done, test results with counts, next units, and any blocker.
   - Delete `automation/LOCK`, then commit and push.
   - If a push fails because the remote moved, run `git pull --rebase` (only your own commits are local) and push
     again.

## Phase cycle (what "units" are)
For each phase:
1. **Design** (Phase 8 only; Phases 6–7 already have contracts): readers, then architect, then completeness and
   feasibility critics, then revision. The contract goes to `automation/contracts/pN_contract.md`.
2. **Build, in the contract's gate order.**
   - Lead G0: re-verify upstream APIs against HEAD, ERRATA id map, package inits, hygiene scans.
   - The `_pN_oracle` package, one module per domain.
   - Builder waves per §13.2.
   - Lead switches such as G9.
   - G10 integration: exports; the lead tests `test_pN_imports`, `_labels`, `_contract` and `_test_hygiene`; regenerated
     figures; both full suites.
3. **Review and fix.**
   - Five independent area reviewers, read-only, see `review_fix_template.js`.
   - A fresh fixer per area writes a failing test first.
   - An integrator handles cross-area items and runs both full suites.
4. **Close-out**, per `closeout_template.js`:
   - CHANGELOG entry `vX.Y.0`: Phase 6 → 0.7.0, Phase 7 → 0.8.0, Phase 8 → 0.9.0.
   - `src/dlab/_version.py`.
   - IMPLEMENTATION_PLAN tracker row and Phase deviations.
   - `docs/TRACEABILITY.md` TR-PN rows, which must pass `tools/trace_check.py`.
   - `docs/conventions.md` section, README, ROADMAP.
   - Archive the contract to `docs/contracts/phaseN_contract.md`, with amendments after review.
   - An independent docs verifier, then a fixer.
5. **Phase commit:** `Phase N: <title> (vX.Y.0)`, with both suite counts in the body.

When Phase 8's commit is pushed with both suites green, set `STATUS: COMPLETE` in `STATE.md`, delete the LOCK, commit
and push. The owner then disables the routine and reviews `spec-integration/auto`.

## Environment notes
- Full suites took 8–10 min each on the owner's PC (about 10.3k tests at Phase 5).
- The numpy-1.26 venv has no matplotlib, pandas, hypothesis, statsmodels or arch, so those tests skip there.
- `.venv` includes `[plot]` and `[stats]`.
