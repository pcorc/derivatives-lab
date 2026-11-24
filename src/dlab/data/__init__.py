"""Data substrate shared by every data-consuming module (IMPLEMENTATION_PLAN §2.4, Phase 2).

schemas    — OptionChainSnapshot (+ parity_forward, filter_quotes), PriceSeries, ReturnSeries,
             RVSeries, BookRow: frozen, validated containers of read-only numpy arrays.
synthetic  — bs_chain (Black-Scholes quotes with known F and DF) and gbm_paths (exact GBM with an
             explicit physical drift mu).
io         — optional DataFrame / Series adapters (the [data] extra), imported lazily; not
             imported here: use ``from dlab.data import io``.
"""
from . import synthetic
from .schemas import (
    FILTER_RULES,
    PARITY_STATUS,
    BookRow,
    OptionChainSnapshot,
    ParityForwardFit,
    PriceSeries,
    QuoteFilterResult,
    ReturnSeries,
    RVSeries,
    filter_quotes,
    to_utc_dates,
    to_utc_instant,
)
from .synthetic import GBMPaths, bs_chain, gbm_paths

__all__ = [
    "OptionChainSnapshot", "ParityForwardFit", "QuoteFilterResult", "filter_quotes",
    "PriceSeries", "ReturnSeries", "RVSeries", "BookRow", "FILTER_RULES", "PARITY_STATUS",
    "to_utc_instant", "to_utc_dates", "synthetic", "bs_chain", "gbm_paths", "GBMPaths",
]
