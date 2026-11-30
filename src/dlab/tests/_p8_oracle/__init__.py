"""Independent golden source for the Phase 8 tests (Phase 8 interface contract §1.4).

A package with one module per domain, each landing at its own sub-gate after G0:

    bachelier  (G0-bachelier)  numpy Bachelier (naive and erfcx forms), FD Greeks, a scalar Brent normal IV,
                               first-passage / absorbed / truncated-mean forms, h(m), the 1900 tables.
    meanvar    (G0-meanvar)    the exact parametric active-set enumeration, the Cholesky A/B/C/D frontier,
                               two- and three-asset geometry, the U4 / Fig-2 / Fig-3 / tie universes, the KKT
                               residual calculator, the S1 panel.
    heston93   (G0-heston93)   the paper-form CF, Lewis prices, contour-FFT cumulants, the GL density.
    statarb    (G0-statarb)    corr-PCA, MP edges / density, planted factors, the OU map, the frozen legacy OLS.
    ident      (G0-ident)      Track A world generators, lstsq / HAC, multiple-testing references.
    greeks     (G0-greeks)     own generalized BSM to third order, Helvia grids, flip ratio, shadow cells.
    dgraph     (G0-dgraph)     the distribution graph in closed form, CRR / LR, GARCH / EWMA / GJR forms.
    risk       (G0-risk)       conditional-normal VaR / ES, a toy-book revaluation loop, GARCH references.

Rules: numpy, scipy and the standard library only. Nothing here imports ``dlab`` beyond
``dlab.tests._helpers``, ``dlab.tests._p5_oracle``, ``_p6_oracle``, ``_p7_oracle`` and
``dlab.tests.oracles``; each domain module has an AST no-dlab scan in its self-test file
``tests/infra/test_p8_oracle_<domain>.py``. Builders never edit this package: a builder that needs an
additional independent reference writes it in its own test folder (``_oracle_<builder>.py``). Tests compare
against values these modules compute inside the test, never against the printed digits of the contract.

Sources: Phase 8 interface contract §1.4, Appendix A, Appendix B.
"""
