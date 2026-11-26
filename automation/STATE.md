# Automation state

STATUS: READY
CURRENT: Phase 6 build, wave 2/3 and G10 integration (owner's PC, 2026-11-26)

## Done
- Phases 0–5 are committed. Phase 5 = `2cc035c` (v0.6.0). Its full suite: 10293 passed / 25 skipped on numpy 2.x, and
  10161 / 35 on numpy 1.26.
- **Phase 6, design:** complete. The binding contract is `automation/contracts/p6_contract.md`, with the G0 id map
  applied.
- **Phase 6, G0:** complete. The full report is `automation/state/p6_build_reports.json` → `lead-G0`.
  - ERRATA "## Phase 6 additions (2026-11-24)" is appended: GV-23…30, RV-23…27, MS-32, DO-28, with evidence.
  - `[stats]` is installed: statsmodels 0.15.0, arch 9.0.0, pandas 2.3.3.
  - `.venv` baseline: 10325 passed / 13 skipped.
  - Done: package inits, the `structures/ladder.py` stub, hygiene scans, the runbook `docs/runbooks/phase6_data_gated.md`,
    the CI leg, and the marker.
- **Phase 6, oracle sub-gates:** all six are complete (econ, dist, garch, eval, rough, greeks) in
  `src/dlab/tests/_p6_oracle/`, each with its self-test `tests/infra/test_p6_oracle_*.py`.
- **Phase 6, wave-1a gates complete:** G1a (B1a), G2a (B2a), G4a (B4a). Their API notes are in
  `automation/state/p6_build_reports.json`.

## In progress
- **Phase 6, wave 1b:** complete (checkpoint `90a63aa`). Builders B1–B9 reached gates G1–G9, and the lead G9 switch
  is applied. B5b (G5 real-model integration, `test_volforecast_pit.py`) is also done. Reports are in
  `automation/state/p6_build_reports.json`.
- **Still to run** (an org spend limit stopped them; their files may be partly on disk): B1b `garch_spec` (G1b),
  B7b (G7), B3c / B7c figures, the B5c notebook, and G10 integration. Before redoing any of them, check what is on
  disk and run its tests.

## Next (in order; parallelize where gates allow, see contract §13.2)
1. **(Done 2026-11-26) Finish wave 1b:** B3a/B3 (G3a then G3), B1 (G1), B2 (G2), B4 (G4: innovations, recursions, GARCH / GJR / EWMA,
   QMLE, SEs, simulate, `stats_oracles/test_arch_garch.py`), B5a, B6 (G6), B7a, B8 (G8), B9 (G9).
2. **Wave 2:**
   - B1b `garch_spec` (G1b, after G4).
   - B5b real-model integration + `test_volforecast_pit.py` (G5, after G4).
   - B7b longmemory / benchmarks / trailing-H / backtest / horse race / rolling-H (G7, after G2, G5, G6).
   - Lead G9 switch (§10.6).
3. **Wave 3:**
   - B3 figures: `viz/distributions.py`, `notebooks/distributions_lab.py`.
   - B7 figures: `viz/roughvol.py`, `notebooks/rough_volatility.py`.
   - B5 `notebooks/volforecast_lab.py`.
4. **G10 integration** (§11, §12 exports):
   - lead tests `test_p6_imports` / `_labels` / `_contract` / `_test_hygiene`;
   - delete the five G10 vacuity skips;
   - append the facade list in `test_repo_hygiene`;
   - regenerate the figures;
   - both full suites, plus `.venv -m stats_oracle`, plus `trace_check`.
5. **Phase 6 review and fix:**
   - five areas: econometrics, distributions, volforecast, roughvol, surfaces / shadow / ladder + test quality;
   - fixers, then an integrator.
6. **Phase 6 close-out** (v0.7.0):
   - CHANGELOG, plan tracker and deviations, TRACEABILITY TR-P6, conventions §11, README / ROADMAP;
   - `docs/papers/2014-gjr-volatility-is-rough.md` cross-links;
   - ERRATA summary counts (283 → 298 entries) and the IMPLEMENTATION_PLAN header / §1.4 counts;
   - archive the contract to `docs/contracts/phase6_contract.md`.

   Then the commit `Phase 6: P-measure volatility (v0.7.0)`.
7. **Phase 7.**
   - The contract `automation/contracts/p7_contract.md` is the architect's FIRST DRAFT.
   - The completeness and feasibility critics and the revision were NOT done. Run them first (template
     `design_template.js`, Critique + Revise phases; reader outputs are in `automation/state/p7_design_reports.json`).
   - Then do the Phase 7 G0 (re-verify APIs against the Phase 6 commit; ERRATA id map), build, review, close-out
     (v0.8.0), and commit.
8. **Phase 8.** Design (no contract yet; plan §4 Phase 8 bullets), then build, review, close-out (v0.9.0), commit. Then
   set STATUS: COMPLETE.

## Notes for every run
- Pin `.venv` to the versions the owner's runs used, for comparable goldens: `numpy==2.5.5 scipy==1.18.1
  matplotlib==3.11.2 statsmodels==0.15.0 arch==9.0.0 pandas==2.3.3`. The floor venv uses `numpy==1.26.4
  scipy==1.11.4` plus pytest.
- Open owner questions are collected in the contracts (§15 in P6). Use the defaults and record them in the CHANGELOG.

## Log
- 2026-11-25 ~11:00 CST: hand-off from the owner's PC. WIP commit of the Phase 6 wave-1b partial work.
- 2026-11-26: wave 1b complete, WIP `90a63aa`. Waves 2/3 and G10 resumed on the owner's PC.
