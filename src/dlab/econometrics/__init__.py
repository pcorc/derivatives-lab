"""dlab.econometrics — regression, covariance and time-series tests for the P-measure side.

Phase 6 subpackage (IMPLEMENTATION_PLAN.md §1.5, §2.2, §4 Phase 6; Phase 6 interface contract §2–§3).
Gate G0 lands this package file only; the submodules arrive with builders B1 / B2 and the exports with the
lead at G10.

Submodules (contract EC1):
    regression        — OLS with classical / HC0 / HC1 / HAC / cluster covariances, regression
                        diagnostics (VIF, condition numbers, partial R², Wald), trailing rolling OLS.
    covariance        — the one long-run covariance kernel (HAC, KPSS, Diebold-Mariano), lag rules,
                        sample / EWMA covariance, PSD repair, the backcast weight rule.
    timeseries_tests  — ADF with the embedded MacKinnon (1994) p-value and (2010) critical-value tables,
                        Engle-Granger, KPSS, Ljung-Box, ARCH-LM, ACF / Yule-Walker, the pre-fit ladder.
    garch_spec        — the BIC GARCH(p, o, q) specification search (`arch` index convention, ERRATA
                        MS-32).
    _result           — the frozen ``StatTestResult`` returned by every test.

Exports (contract §12, gate G10): the public functions and result types above. Submodule names never
appear in ``__all__``.

Units: regression outputs carry the units of y and X; test statistics are dimensionless; covariances in
the squared units of the input. Every result carries a measure label (default "P"; a "traded" series gives
"P").

Import rule: this package never imports ``dlab.volforecast``, ``dlab.distributions`` or ``dlab.roughvol``
at module level (``garch_spec`` imports ``dlab.volforecast`` inside its function only). statsmodels and
the `arch` package are test oracles only (owner decision D2) and are never imported here, not even lazily.

Sources: IMPLEMENTATION_PLAN.md §1.5, §2.2, §4 Phase 6; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.7;
SPEC_DERIVATIVES_LAB §3.10, §3.11, §6.10; specs/COMPONENT_CATALOG.md GV.C09, GV.C22, MS.C29, MS.C30,
MK.C02, MK.C03; ERRATA GV-10, GV-12, GV-25, GV-26, MS-32.
"""

__all__: list[str] = []
