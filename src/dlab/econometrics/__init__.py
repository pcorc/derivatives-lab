"""dlab.econometrics — regression, covariance and time-series tests for the P-measure side.

Phase 6 subpackage (IMPLEMENTATION_PLAN.md §1.5, §2.2, §4 Phase 6; Phase 6 interface contract §2–§3).
Submodules landed with builders B1 / B2; the exports below were added by the lead at gate G10.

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

from . import _result, covariance, regression  # noqa: I001  (contract EC1 order)
from . import timeseries_tests, garch_spec  # noqa: E402,I001
from ._result import StatTestResult
from .covariance import (
    EWMACov,
    LongRunCov,
    PSDRepair,
    cov_to_corr,
    ewma_cov,
    long_run_cov,
    nw_lags,
    psd_repair,
    sample_cov,
)
from .garch_spec import SpecSearchResult, spec_search
from .regression import (
    MultiOLS,
    OLSResult,
    RollingOLS,
    condition_number,
    ols,
    ols_multi,
    partial_r2,
    rolling_ols,
    vif,
    wald_test,
)
from .timeseries_tests import (
    acf,
    acovf,
    adf,
    arch_lm,
    engle_granger,
    kpss,
    levinson_durbin,
    ljung_box,
    mackinnon_crit,
    mackinnon_pvalue,
    prefit_ladder,
    yule_walker,
)

__all__ = [
    "ols", "OLSResult", "vif", "condition_number", "partial_r2", "wald_test", "rolling_ols",
    "RollingOLS", "long_run_cov", "LongRunCov", "nw_lags", "sample_cov", "cov_to_corr", "ewma_cov",
    "EWMACov", "psd_repair", "PSDRepair", "StatTestResult", "adf", "kpss", "ljung_box", "arch_lm",
    "engle_granger", "mackinnon_pvalue", "mackinnon_crit", "acf", "acovf", "yule_walker",
    "levinson_durbin", "prefit_ladder", "spec_search", "SpecSearchResult",
    "ols_multi", "MultiOLS",  # Phase 8 §12.1 (SA2, appended)
]
