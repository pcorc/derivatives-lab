"""Independent golden source for the Phase 7 tests (Phase 7 interface contract §1.4).

A package with one module per domain, each landing at its own sub-gate after G0, in this order:

    heston   (G0-heston)   closed-form CF with the ODE self-check, the original-paper CF (negative control),
                           a composite-GL Lewis pricer, Forde-Jacquier, xi = 0 closed forms, the four-way vega
                           set, CIR moments of the integrated variance, the recalibration goldens, Eq. 27,
                           the conditional MC reference loop.
    calib    (G0-calib)    the hand LHS (CH4), a reference IV-space least-squares fit, classical / sandwich
                           SEs, column-normalized Jacobian diagnostics, oracle-priced quote sets, bug #15.
    surface  (G0-surface)  Black-76 / BS, a vectorized bisection IV, parity fits, chain generators, raw SVI
                           and Durrleman g, interpolants of w(k), calendar and Lee checks, the GV-30 rules.
    sabr     (G0-sabr)     numpy Hagan with the stable z/x, a 60-digit Decimal Hagan, the cubic and branch
                           rule, complex-step Greeks through the series branch, the BL density, fits.
    rates    (G0-rates)    box payoff and rates, conventions, leg assembly, the HP-10 / HP-29 tables,
                           log-linear curves, the theo basis, a reference waterfall, CRR American legs.
    mc       (G0-mc)       the per-path loop delta / gamma control variates, the MS-05 table, regression
                           betas with their OLS standard errors, the SE ladder.
    varswap  (G0-volswap)  the cancellation-free CIR transform, moments, exact K_vol and Brockhaus-Long, the
                           chi floor, the Bromwich capped expectation, an exact-CIR simulation.

Rules: numpy, scipy and the standard library only. Nothing here imports ``dlab`` beyond
``dlab.tests.oracles.heston_lewis``, ``dlab.tests._p5_oracle`` and ``dlab.tests._helpers``; each domain
module has an AST no-dlab scan in its self-test file ``tests/infra/test_p7_oracle_<domain>.py``. Builders
never edit this package: a builder that needs an additional independent reference writes it in its own test
folder (``_oracle_<builder>.py``). Tests compare against values these modules compute inside the test, never
against the printed digits of the contract.

Sources: Phase 7 interface contract §1.4, Appendix A, Appendix B.
"""
