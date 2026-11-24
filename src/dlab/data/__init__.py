"""Data substrate shared by every data-consuming module (IMPLEMENTATION_PLAN §2.4, Phase 2).

schemas    — OptionChainSnapshot (+ parity_forward, filter_quotes, matched_pairs), PriceSeries,
             ReturnSeries, RVSeries, BookRow (Phase 3: Option / Equity / shares, position ids),
             TradeRow (Phase 3): frozen, validated containers of read-only numpy arrays.
synthetic  — bs_chain (Black-Scholes quotes with known F and DF) and gbm_paths (exact GBM with an
             explicit physical drift mu).
io         — optional DataFrame / Series adapters (the [data] extra), imported lazily; not
             imported here: use ``from dlab.data import io``.

``to_utc_instant`` is ``dlab.core.daycount.to_utc_instant`` (one implementation, Phase 3 §1.1).
"""
from . import synthetic
from .schemas import (
    FILTER_RULES,
    PARITY_STATUS,
    TRADE_KINDS,
    BookRow,
    OptionChainSnapshot,
    ParityForwardFit,
    PriceSeries,
    QuoteFilterResult,
    ReturnSeries,
    RVSeries,
    TradeRow,
    filter_quotes,
    to_utc_dates,
    to_utc_instant,
)
from .synthetic import GBMPaths, bs_chain, gbm_paths

__all__ = [
    "OptionChainSnapshot", "ParityForwardFit", "QuoteFilterResult", "filter_quotes",
    "PriceSeries", "ReturnSeries", "RVSeries", "BookRow", "TradeRow", "FILTER_RULES",
    "PARITY_STATUS", "TRADE_KINDS", "to_utc_instant", "to_utc_dates", "synthetic", "bs_chain",
    "gbm_paths", "GBMPaths",
]
