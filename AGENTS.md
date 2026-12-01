# AGENTS.md — instructions for coding agents working on derivatives-lab

Read this first in every session. It is short on purpose; the documents it points to carry the detail.

## Read before changing anything

1. `IMPLEMENTATION_PLAN.md` — the approved plan, phase tracker and owner decisions D1–D8.
2. `DESIGN.md` (including Amendment 1) — architecture principles.
3. `docs/conventions.md` — units, signs, measure labels, input and numerical policy.
4. `specs/ERRATA.md` — verified errors in the specs. **Read the section for any spec you implement before writing
   code.** The specs in `specs/` are requirements written from research conversations, not ground truth.
5. `specs/COMPONENT_CATALOG.md` — per-component purpose, inputs, outputs, equations and acceptance criteria.
6. `docs/TRACEABILITY.md` — what is implemented, where, and how it is tested.
7. After the plan (milestones M02 onward): `docs/milestones/README.md` and the active milestone's `PLAN.md`.

## Workflow

- **One phase at a time.** Work only on the current phase in the tracker. At the end of a phase: update the
  tracker, CHANGELOG.md and TRACEABILITY.md, then **stop for owner review**. Do not start the next phase unasked.
- **Branch per phase** (`spec-integration/phase-N`). Commit when the owner has asked for it; never push unasked.
- **After the plan, work is organised in milestones** (`docs/milestones/`). One milestone, one branch, named
  `<area>/mNN-<slug>`; "the current phase" then means the current work package of the milestone's approved
  `PLAN.md`. Review stops and commit permission follow that plan's recorded owner decisions. At close, run
  `tools/quant_story/build_story_data.py --snapshot docs/milestones/MNN_<slug>` and complete the milestone card.
- **Tests before algorithms.** For every component: write the validation tests (from the tiers in
  IMPLEMENTATION_PLAN §5), implement, run, fix, produce the representative output or figure, compare with the
  expected behaviour, and document limitations in the module docstring.
- **Bug fixes:** add a failing regression test that reproduces the defect first, then fix it, then record the
  behaviour change in CHANGELOG.md.
- **Never silently "correct" a spec.** If the math in a spec is wrong, implement the corrected math, cite the
  ERRATA id in the docstring `Sources:` line and in TRACEABILITY.md. If the error is new, add an entry to
  `specs/ERRATA.md` with numeric evidence. Do not edit the spec files themselves (decision D8).
- **Replication before innovation.** Implement what the paper specifies first, in its own function or flag;
  project extensions go in separate, tagged functions.

## Environment and commands

```
python -m venv .venv                          # once
.venv\Scripts\pip install -e .[test]          # add extras as needed: [plot] [data] [stats] [opt] [dev] [notebook]
.venv\Scripts\python -m pytest -q             # full suite (mark tests > 5 s with @pytest.mark.slow)
.venv\Scripts\python tools\trace_check.py     # traceability consistency (also runs in the suite)
```
The `.venv` tracks current numpy 2.x. The declared floor is numpy 1.26: CI runs both, and code must too (use
`dlab._util.compat.trapezoid`, never `np.trapezoid` / `np.trapz` / `np.math`).

## Hard rules (enforced by tests where possible)

- Core dependencies are numpy + scipy only. Optional packages load lazily through
  `dlab._util.compat.require_extra`. pandas only in `dlab/data/io.py` (notebooks may also use it for display tables); matplotlib only in `dlab/viz/` and
  `notebooks/`.
- Greeks are raw calculus, opt-in (`greeks=False` default); θ = ∂V/∂t per calendar year; vega per 1.00 σ. Display
  scaling happens only in `dlab.greeks.units`.
- Frozen functional signature `(S, K, T, r, sigma, q=0.0, right="call", [style], <kwargs>, greeks=False)`; never
  reorder existing arguments. Randomness via `seed=` (int or Generator), always reproducible.
- Every new result carries a measure label (`Q`, `Q-model:<id>`, `Q-model-free`, `P`, `P-forecast:<model>`,
  `traded`) and every sensitivity states its kind/unit.
- No silent failure: invalid input raises `ValueError`; unreachable numerics return NaN plus a diagnostic,
  never a plausible-looking wrong number.
- Tests never use exact float equality. Use `dlab.tests._helpers` (`assert_close`, `assert_mc_within` with
  Bonferroni bands, `loglog_slope`, `independent_seeds`). Golden values come from closed forms or independent
  implementations, never from the code under test.
- Anything that simulates, forecasts or backtests is point-in-time by default (no look-ahead, explicit drift,
  financing and transaction-cost inputs). See `docs/conventions.md` §7.

## Definition of done (per component)

Tests green on numpy 2.x (and the 1.26 floor in CI) · docstring with purpose, equations, units and a `Sources:`
line (spec §, paper equation, ERRATA ids) · TRACEABILITY.md row set to `implemented` · output or figure produced
where the spec asks for one · limitations documented · CHANGELOG entry.
