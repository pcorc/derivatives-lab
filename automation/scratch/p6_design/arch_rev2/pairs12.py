PAIRS = [
("""| G-YW | AR(2) recovery, fixtures, iterated forecasts, HAR windows | Derived | §3.2, §8.2 |""",
 """| G-YW | AR(2) recovery, fixtures, iterated forecasts, HAR spec-literal regressors 31.8 / 19.95 (Corsi 27.0 / 18.5; means 26.5 / 19.0 give identical forecasts) | Derived (Rev 2: G28 aligned with RF8) | §3.2, §8.2 |"""),
("""| G-RECOV | coverage 0.967 / 0.950 / 0.950; z_B 60/60 | MC (GV-27) | §5.4 |""",
 """| G-RECOV | planted GARCH (1e-6, .08, .90), t ν 6, GJR (1e-6, .03, .09, .90); non-slow z_B(33, .01) = 3.6127; slow joint ≥ 57/60, per-parameter 2-SE coverage ≥ binomial lower quantile (0.85 at m 11); measured 0.967 / 0.950 / 0.950, joint 59–60/60 | MC (GV-27; Rev 2 Bonferroni over all cells) | §5.4 |"""),
("""| G08–G14 | kernel identity, weights, masses (arch-checked W(50)), c(H) (arch-checked), E12 constant history, MSEs, correction bias | R-exact (MC1, RV-05, RV-15) / Derived (RV-01) | §8.2 |""",
 """| G08–G14 | kernel identity, weights, masses (arch-checked W(50)), c(H) (arch-checked), E12 constant history, MSEs, correction bias | R-exact (MC1, RV-05, RV-15) / Derived (RV-01) | §8.2 |
| G14b | total-variance bias of the `"paper"` correction 1.017503 / 1.012313 / 1.007600 (Δ 1 / 5 / 20; `"discrete"` exactly 1) | Derived (architect Rev 2, `arch_rev2/tv_bias.py` on venv126) | §8.2 |
| G30, backtest wiring | RFSV through `volforecast.evaluate` on integrated-variance targets; `backtest` P vs an independent per-origin refit loop | Derived (wiring vs `_p6_oracle.evaluation.horse_race_P`) | §8.2 |"""),
("""| G11–G18 | ladder plug / cap, T4, IVs, parity puts, injections, interpolant and slope refusals, deep bounds | Derived (DO-20 clarification, DO-28) | §10.4 |""",
 """| G11–G18 | ladder plug / cap, T4, IVs, parity puts, injections, interpolant and slope refusals, deep bounds; G15 magnitudes are **Measured** (Phase 5 `check_chain`), the check ids and signs are asserted | Derived (DO-20 clarification, DO-28) / Measured (G15) | §10.4 |
| G17b | constructed convex ladder [100, 200, 300] / [300, 205, 175]: m₀ −1.275, min f'' +2.4e-4, slope excess −0.316130; mock co-breach scan 43 / 43 | Derived (architect Rev 2, `arch_rev2/ladder_precedence.py`) | §0.4 DO-28, §10.4 |"""),
("""- Architect: `p6_design\\arch_spot.py` (cross-section re-run listed in Revision 1).""",
 """- Architect: `p6_design\\arch_spot.py` (cross-section re-run listed in Revision 1); Revision 2:
  `p6_design\\arch_rev2\\ladder_precedence.py`, `ladder_g16.py` (slope / convexity co-breach scan, G16 / G17 / G17b),
  `zb_check.py` (Bonferroni and binomial bounds, HAR regressors), `tv_bias.py` (G14b), and the substitution helpers
  `sub.py` / `subpy.py` with their `pairs*.json` / `pairs*.py` edit records.
- Critics (Revision 1 review): `p6_design\\critic\\c1_econ_sm.py` (statsmodels 0.14.2 oracle via
  `<anaconda-python>`), `c2_dist.py`, `c3_vf.py`, `c4_rv.py`, `fa1_qmle.py` … `fa9_euler_ratio.py`
  (both venvs; `fa2b_warn_seeds.py` re-run by the architect: 36/40 and 17/40 fits warn on scipy 1.11.4)."""),
]
