# Automation state

STATUS: READY
CURRENT: Phase 8 build (G0 next). Phase 7 committed as v0.8.0.

## Done
- Phases 0–5 are committed. Phase 5 = `2cc035c` (v0.6.0).
- **Phase 6 (v0.7.0)** is committed on this branch with the message "Phase 6: P-measure volatility (v0.7.0)". It went
  through build, review/fix (24 findings, 4 major, all fixed) and a verified close-out.
  - numpy 2.x: 15466 passed / 7 skipped.
  - numpy 1.26: 15116 / 43, after excluding two timing-guard flakes that pass when re-run.
- **Phase 7 design** is complete. `automation/contracts/p7_contract.md` is now the FINAL Revision 3, with the critics'
  and revision's changes applied. Its G0 still has to apply the ERRATA id map.

- **Phase 7 (v0.8.0)** is committed on this branch with the message "Phase 7: Q calibration & rates (v0.8.0)". It went
  through review/fix (26 findings, 3 major, all fixed) and a verified close-out.
  - numpy 2.x: 18618 passed / 6 skipped / 0 failed.
  - numpy 1.26: 18237 / 45 / 0.
- **Phase 8 design** is complete. The binding contract is `automation/contracts/p8_contract.md` (Revision 2, critiqued).

## In progress
- Nothing is half-done in the repo. The owner's PC is starting the Phase 8 build. Check `automation/LOCK`.

## Next (in order)
1. **Phase 8 build** per contract §13.2:
   - G0;
   - the eight oracle sub-gates: bachelier, statarb, meanvar, heston93, greeks, ident, dgraph, risk;
   - B1a (G1a), then B1 (G1);
   - B3, B4, B5, B6, B7, B8, B9, each with its own figures and notebook;
   - B2 after G1a;
   - G10.

   Owner questions q22 and q24 take their defaults. Do not wait for answers.
2. **Phase 8 review/fix.** Five areas:
   - Bachelier;
   - meanvar + statarb;
   - Heston-93 + VaR;
   - identification + Greeks labs;
   - graph / Track V and test quality.
3. **Phase 8 close-out (v0.9.0)**, then commit `Phase 8: reference replications & research labs (v0.9.0)`. Then set
   STATUS: COMPLETE.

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
- 2026-11-30: Phase 7 built, reviewed, closed out and committed (v0.8.0); Phase 8 contract designed.
