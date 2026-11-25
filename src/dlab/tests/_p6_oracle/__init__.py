"""Independent golden source for the Phase 6 tests (Phase 6 interface contract §1.4).

A package with one module per domain, each landing at its own sub-gate after G0, in this order:

    econ           (G0-econ)    loop-form OLS / HC / HAC / cluster, long-run variance, lag rules, ADF with
                                common-sample autolag, the oracle's own MacKinnon (1994) p-value and (2010)
                                critical-value transcription, KPSS (HFO lags), Ljung-Box, ARCH-LM, sample /
                                EWMA covariance and the PSD clip, the ME-11 λ-form node violation.
    distributions  (G0-dist)    law moments (κ⁻), truncation readings A and B, an adaptive-quadrature law
                                pricer in payoff form, a composite-GL truncated-t pricer, compact Laplace
                                forms, an accurate deep-OTM BS oracle, an own Merton series.
    garch          (G0-garch)   the arch-style backcast, loop recursions, Gaussian / std-t log-likelihoods,
                                closed-form forecasts, NIC, half-life, an SLSQP QMLE, seeded simulation.
    evaluation     (G0-eval)    QLIKE, MSE, Diebold-Mariano, Mincer-Zarnowitz, the bridge σ, the VRP
                                arithmetic, the Parkinson MC helper, the independent horse-race P loop.
    roughvol       (G0-rough)   K_q, fGn autocovariance, Davies-Harte and Toeplitz-Cholesky, kernel weights,
                                c(H), exact Toeplitz MSE, the E10 spectral split quadrature, f(θ),
                                Table C.1, RV-noise, fracdiff, Yule-Walker / HAR fixtures.
    greeks_ladder  (G0-greeks)  own BSM to third order, own Fritsch-Butland PCHIP with exact interval
                                extrema, the ladder plug solve, deep-put bounds, shadow Greeks, trailing β.

Rules: numpy, scipy and the standard library only. Nothing here imports ``dlab`` beyond the repository's
earlier test oracles (``dlab.tests._p3_oracle``, ``_p4_oracle``, ``_p5_oracle``,
``dlab.tests.oracles.heston_lewis``); each domain module has an AST no-dlab scan in its self-test file
``tests/infra/test_p6_oracle_<domain>.py``. Builders never edit this package: a builder that needs an
additional independent reference writes it in its own test folder (``_oracle_<builder>.py``).
Tests compare against values these modules compute inside the test, never against the printed digits of
the contract.

Sources: Phase 6 interface contract §1.4, Appendix A, Appendix B.
"""
