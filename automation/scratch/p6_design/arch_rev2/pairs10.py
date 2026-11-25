PAIRS = [
("""- **Model extensions (plan Deferred):** EGARCH, APARCH (GV.C19; the GV-10 EGARCH additive ω shift and the APARCH""",
 """- **Model extensions (deferred).** Only EGARCH / APARCH / DCC and Duan / Heston-Nandi are on the plan's Deferred list
  today. The other items below get a phase of record at close-out (§12 deviation (25)). Rev 1 labelled them all
  "(plan Deferred)", which was a mis-citation. EGARCH, APARCH (GV.C19; the GV-10 EGARCH additive ω shift and the APARCH"""),
("""  under smiles; `vol.implied_vol` R1 / D-inf conversion (open owner item).""",
 """  under smiles; `vol.implied_vol` R1 / D-inf conversion (open owner item); mixed price / Greek labels at the structures
  PackagePricer seam (widening Phase 4's single-`measure` `RollResult` / `MarkResult` / `StructurePricing`, so a ladder's
  quote-state prices can carry "Q-model-free" next to sticky-strike Greeks; QL5)."""),
("""- **Optional [X] not required in P6:** OTM-price ladder interpolation, convexity-preserving interpolants, the model-free
  cap interval (reader 4's G19: 5% ladder [15.5418863%, 15.8071288%]), `ex_post_vrp`, `fit_ewma_lambda`, N ≤ 6 MacKinnon
  tables.""",
 """- **Optional [X] not required in P6 and not in the binding API blocks:** OTM-price ladder interpolation,
  convexity-preserving interpolants, the model-free cap interval (reader 4's G19: 5% ladder [15.5418863%,
  15.8071288%]), `ex_post_vrp`, `fit_ewma_lambda`, N ≤ 6 MacKinnon tables, a statistical (MC) band on RFSV
  realized / forecast ratios (the exact G14b check replaces it), a sample-covariance shrinkage choice (P8 meanvar)."""),
]
