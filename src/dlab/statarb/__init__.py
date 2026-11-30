from .hedge_ratios import (
    KalmanHedgeRatio,
    half_life,
    hedge_ratio_report,
    iv_2sls,
    ols_hedge_ratio,
    quantile_hedge_ratio,
    rolling_ols,
    tls_hedge_ratio,
)

from . import factors, cointegration  # noqa: E402,I001  (Phase 8 §12.1: after hedge_ratios)
from .factors import (  # noqa: E402,I001
    Alignment,
    CorrPCA,
    Eigenportfolios,
    FactorCount,
    FactorResiduals,
    align_eigenvectors,
    corr_pca,
    eigenportfolios,
    factor_residuals,
    factor_returns,
    marchenko_pastur_atom,
    marchenko_pastur_edges,
    marchenko_pastur_pdf,
    n_factors,
)
from .cointegration import (  # noqa: E402,I001
    BandSignals,
    GateResult,
    OUFit,
    RollingSScore,
    band_signals,
    cointegration_gate,
    ou_from_ar1,
    rolling_eigenportfolio_returns,
    rolling_s_score,
)

__all__ = [
    "ols_hedge_ratio", "rolling_ols", "KalmanHedgeRatio",
    "quantile_hedge_ratio", "tls_hedge_ratio", "iv_2sls",
    "half_life", "hedge_ratio_report",
    # Phase 8 (contract §6, §12.1): factors and cointegration
    "corr_pca", "CorrPCA", "marchenko_pastur_edges", "marchenko_pastur_pdf", "n_factors", "FactorCount",
    "eigenportfolios", "Eigenportfolios", "factor_returns", "align_eigenvectors", "Alignment",
    "factor_residuals", "FactorResiduals", "ou_from_ar1", "OUFit", "rolling_s_score", "RollingSScore",
    "rolling_eigenportfolio_returns", "band_signals", "BandSignals", "cointegration_gate", "GateResult",
    "marchenko_pastur_atom",
]
