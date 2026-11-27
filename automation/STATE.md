# Automation state

STATUS: READY
CURRENT: Phase 7 build (G0 next). Phase 6 committed as v0.7.0.

## Done
- Phases 0–5 are committed. Phase 5 = `2cc035c` (v0.6.0).
- **Phase 6 (v0.7.0)** is committed on this branch with the message "Phase 6: P-measure volatility (v0.7.0)". It went
  through build, review/fix (24 findings, 4 major, all fixed) and a verified close-out.
  - numpy 2.x: 15466 passed / 7 skipped.
  - numpy 1.26: 15116 / 43, after excluding two timing-guard flakes that pass when re-run.
- **Phase 7 design** is complete. `automation/contracts/p7_contract.md` is now the FINAL Revision 3, with the critics'
  and revision's changes applied. Its G0 still has to apply the ERRATA id map.

## In progress
- Nothing is half-done in the repo. The owner's PC is starting the Phase 7 build. Check `automation/LOCK`.

## Next (in order)
1. **Phase 7 build** per contract §13.2. Do NOT re-run the design critics; Revision 3 is final.
   - The contract names branch `spec-integration/phase-7`. Ignore that and work on `spec-integration/auto`.
   - The steps are: G0 (re-verify §0.6 on HEAD, ERRATA id map, stubs, hygiene, runbook, baselines), the seven oracle
     sub-gates, wave 1a (G1a, G2a, G3a, G5a), wave 1b (B1, B2, B3 → G3/G3b, B7, B8, B9a), wave 2 (B4, B5, B6),
     wave 3 (B9 figures, then the lead G9 edit), and G10.
   - The owner's PC workflow is `automation/workflows/` (adapt `build_template.js` to the Phase 7 gates).
2. **Phase 7 review/fix.** Five areas:
   - surface + SABR;
   - calibration harness + fits;
   - Heston engine + control variates;
   - recalibration + adapter + box rates;
   - convexity, figures and test quality.

   Then fixers, then an integrator.
3. **Phase 7 close-out (v0.8.0)**, then commit `Phase 7: Q calibration & rates (v0.8.0)`.
4. **Phase 8.** Design (no contract yet; plan §4 Phase 8 bullets), then build, review, close-out (v0.9.0) and commit.
   Then set STATUS: COMPLETE.

## Notes for every run
- Pin `.venv` to the versions the owner's runs used, for comparable goldens: `numpy==2.5.5 scipy==1.18.1
  matplotlib==3.11.2 statsmodels==0.15.0 arch==9.0.0 pandas==2.3.3`. The floor venv uses `numpy==1.26.4
  scipy==1.11.4` plus pytest.
- Timing guards are machine-sensitive. A `performance`/timing test that fails in the full suite but passes alone is a
  flake. Record it; do not weaken it.
- Open owner questions are recorded in the CHANGELOG "Open owner decisions". Use the defaults.

## Log
- 2026-11-25 ~11:00 CST: hand-off from the owner's PC. WIP commit of the Phase 6 wave-1b partial work.
- 2026-11-26: Phase 6 built, reviewed, closed out and committed (v0.7.0) on the owner's PC.
