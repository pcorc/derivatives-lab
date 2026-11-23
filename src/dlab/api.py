"""Top-level dispatcher: dlab.price(option, market, model=..., greeks=False).

Purpose
    Object layer over the functional model APIs. Every pricer honors the opt-in Greeks flag
    (sign-off decision 4): ``PricingResult.greeks`` is None unless ``greeks=True``.

Validation (plan Phase 1; no silent defaults, no plausible-looking wrong numbers)
    * an unknown ``model`` raises ValueError before anything else;
    * exercise style must match the model: American style on a European-only model
      (black_scholes, monte_carlo, merton, heston) raises ValueError, and so does European style on
      an American-only model (baw, bjs; previously a European Option silently received the
      American price there, e.g. put S = K = 100, r = 8%, sigma = 20%, T = 1: baw 5.2913 vs
      European 4.4175);
    * models that need a Black-Scholes volatility (black_scholes, binomial, monte_carlo,
      finite_difference, baw, bjs, merton) raise ValueError naming the model when
      ``market.sigma is None`` (previously: silent NaN for black_scholes, TypeError elsewhere);
    * model parameters with no market-implied value must be passed explicitly: Heston needs
      kappa, theta, xi, rho, v0 and Merton needs lam, mu_j, delta. A missing one raises ValueError
      listing every missing name; the textbook defaults in the functional APIs are never used here;
    * array inputs: black_scholes, binomial and finite_difference broadcast over every input.
      monte_carlo, merton, heston, baw and bjs vectorize over the strike only; a non-scalar spot,
      expiry, rate, div_yield or (except heston, which ignores it) sigma raises ValueError naming
      the model, the field and the broadcasting models (previously a raw numpy TypeError, or a
      numpy-version-dependent DeprecationWarning for one-element arrays).
    Inputs themselves are validated by ``Option`` / ``Market`` and by each pricer.

Randomness
    ``model="monte_carlo"`` forwards ``seed=`` (int or numpy Generator) to
    ``monte_carlo.price``. The result is reproducible ONLY when seed= is passed: the functional
    default ``seed=None`` (unchanged) draws fresh OS entropy, so two identical calls without a seed
    return different prices.

Sources: IMPLEMENTATION_PLAN §1.2 (row ``api.py, market.py``: "Market.sigma=None gives a silent NaN
    (BS) or TypeError; Heston silently uses default params"); docs/conventions.md §5 (input policy,
    randomness via seed=); Phase 1 review findings r1[0] (European on an American-only model),
    r1[5] (Monte Carlo seed), r7[9] (array inputs on strike-only models).

Limitations
    * Heston ignores ``market.sigma`` (its volatility state is v0); a sigma set on the Market is
      not cross-checked against sqrt(v0).
    * Model-specific keyword arguments other than the required ones are passed through unchecked;
      a misspelled keyword surfaces as the model's TypeError.
    * The array-capability check uses ``np.ndim``: a one-element array counts as non-scalar on the
      strike-only models (pass a Python float or a 0-d array instead).
"""
from __future__ import annotations

import numpy as np

from .core.instruments import Option
from .core.market import Market
from .core.result import PricingResult
from .models import (
    approximations,
    binomial,
    black_scholes,
    finite_difference,
    heston,
    merton,
    monte_carlo,
)

_MODELS = ("black_scholes", "binomial", "monte_carlo", "finite_difference", "baw", "bjs",
           "merton", "heston")
_EUROPEAN_ONLY = {"black_scholes", "monte_carlo", "merton", "heston"}
_AMERICAN_ONLY = {"baw", "bjs"}
_BROADCASTING = ("black_scholes", "binomial", "finite_difference")  # array S, T, r, q, sigma
_NEEDS_SIGMA = {"black_scholes", "binomial", "monte_carlo", "finite_difference", "baw", "bjs",
                "merton"}
_REQUIRED_PARAMS = {
    "heston": ("kappa", "theta", "xi", "rho", "v0"),
    "merton": ("lam", "mu_j", "delta"),
}


def _check_array_capability(model: str, option: Option, market: Market) -> None:
    """Strike-only models need scalar spot / expiry / rate / div_yield / sigma (else ValueError)."""
    if model in _BROADCASTING:
        return
    fields = [("market.spot", market.spot), ("option.expiry", option.expiry),
              ("market.rate", market.rate), ("market.div_yield", market.div_yield)]
    if model in _NEEDS_SIGMA:
        fields.append(("market.sigma", market.sigma))
    for name, x in fields:
        if np.ndim(x) > 0:
            allowed = ", ".join(f"'{m}'" for m in _BROADCASTING)
            raise ValueError(
                f"model '{model}' vectorizes over strike only; got a non-scalar {name} "
                f"(shape {np.shape(x)}). Use {allowed} for array spot, expiry, rate, div_yield or "
                "sigma, or call this model once per scalar value"
            )


def price(
    option: Option,
    market: Market,
    model: str = "black_scholes",
    greeks: bool = False,
    **params,
) -> PricingResult:
    """Price an Option against a Market with the chosen model family.

    model in {'black_scholes', 'binomial', 'monte_carlo',
              'finite_difference', 'baw', 'bjs', 'merton', 'heston'}.
    Extra **params flow to the model (e.g. steps=, n_paths=, seed=). Heston requires
    kappa, theta, xi, rho, v0 and Merton requires lam, mu_j, delta explicitly.
    American style needs 'binomial', 'finite_difference', 'baw' or 'bjs'; 'baw' and 'bjs' price
    American style only. Monte Carlo is reproducible only when seed= is passed.
    Raises ValueError for an unknown model, a style the model cannot price, a missing
    market.sigma where the model needs one, missing required model parameters, or array
    spot / expiry / rate / div_yield / sigma on a model that vectorizes over strike only.
    """
    if model not in _MODELS:
        raise ValueError(f"unknown model '{model}'; choose one of {', '.join(_MODELS)}")
    S, r, q = market.spot, market.rate, market.div_yield
    K, T, right, style = option.strike, option.expiry, option.right, option.style
    if style == "american" and model in _EUROPEAN_ONLY:
        raise ValueError(
            f"model '{model}' prices European exercise only; use 'binomial', "
            "'finite_difference', 'baw', or 'bjs' for American style"
        )
    if style == "european" and model in _AMERICAN_ONLY:
        raise ValueError(
            f"model '{model}' prices American exercise only; use 'black_scholes' (or 'binomial' / "
            "'finite_difference', which honour style='european') for European style"
        )
    if model in _NEEDS_SIGMA and market.sigma is None:
        raise ValueError(f"model '{model}' needs a volatility: market.sigma is None")
    missing = [p for p in _REQUIRED_PARAMS.get(model, ()) if p not in params]
    if missing:
        raise ValueError(
            f"model '{model}' requires explicit parameters (no silent defaults); "
            f"missing: {', '.join(missing)}"
        )
    _check_array_capability(model, option, market)

    if model == "black_scholes":
        return black_scholes.price(S, K, T, r, market.sigma, q, right=right,
                                   greeks=greeks, **params)
    if model == "binomial":
        return binomial.price(S, K, T, r, market.sigma, q, right=right,
                              style=style, greeks=greeks, **params)
    if model == "monte_carlo":
        return monte_carlo.price(S, K, T, r, market.sigma, q, right=right,
                                 greeks=greeks, **params)
    if model == "finite_difference":
        return finite_difference.price(S, K, T, r, market.sigma, q, right=right,
                                       style=style, greeks=greeks, **params)
    if model in _AMERICAN_ONLY:
        return approximations.price(S, K, T, r, market.sigma, q, right=right,
                                    method=model, greeks=greeks, **params)
    if model == "merton":
        return merton.price(S, K, T, r, market.sigma, q, right=right,
                            greeks=greeks, **params)
    return heston.price(S, K, T, r, q, right=right, greeks=greeks, **params)
