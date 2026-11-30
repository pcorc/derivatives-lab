"""Top-level dispatcher: dlab.price(option, market, model=..., greeks=False).

Purpose
    Object layer over the functional model APIs. Every pricer honors the opt-in Greeks flag
    (sign-off decision 4): ``PricingResult.greeks`` is None unless ``greeks=True``.

Validation (plan Phase 1; no silent defaults, no plausible-looking wrong numbers)
    * an unknown ``model`` raises ValueError before anything else;
    * exercise style must match the model: American style on a European-only model
      (black_scholes, monte_carlo, merton, heston, bachelier) raises ValueError, and so does
      European style on an American-only model (baw, bjs; previously a European Option
      silently received the American price there, e.g. put S = K = 100, r = 8%, sigma = 20%,
      T = 1: baw 5.2913 vs European 4.4175);
    * models that need a Black-Scholes volatility (black_scholes, binomial, monte_carlo,
      finite_difference, baw, bjs, merton) raise ValueError naming the model when
      ``market.sigma is None`` (previously: silent NaN for black_scholes, TypeError elsewhere);
    * model parameters with no market-implied value must be passed explicitly: Heston needs
      kappa, theta, xi, rho, v0, Merton needs lam, mu_j, delta and Bachelier needs sigma_n. A
      missing one raises ValueError listing every missing name; the textbook defaults in the
      functional APIs are never used here;
    * array inputs: black_scholes, binomial, finite_difference and bachelier broadcast over every
      input. monte_carlo, merton, heston, baw and bjs vectorize over the strike only; a
      non-scalar spot, expiry, rate, div_yield or (except heston, which ignores it) sigma raises
      ValueError naming the model, the field and the broadcasting models (previously a raw numpy TypeError, or a
      numpy-version-dependent DeprecationWarning for one-element arrays).
    Inputs themselves are validated by ``Option`` / ``Market`` and by each pricer.

Bachelier route (Phase 8 contract BA9)
    ``model="bachelier"`` prices with ``dlab.models.bachelier.price`` in discounted spot space
    (F = S e^{(r - q)T}, V = e^{-rT} c(F)); European only. Its volatility is the NORMAL vol
    ``sigma_n`` (price units per sqrt(year)), a required keyword: ``dlab.price(option, market,
    model="bachelier", sigma_n=...)``; a missing ``sigma_n`` raises naming it, and a Market with
    ``sigma`` set raises naming ``market.sigma`` (a lognormal decimal vol is never reinterpreted as
    a normal vol). It broadcasts like black_scholes (array spot, expiry, rate, div_yield and
    ``sigma_n``); the R1 rule uses ``sigma_n`` in place of ``market.sigma``. Option refuses K <= 0
    and Market refuses S < 0, so this route is K > 0, S >= 0; negative strikes or levels use the
    functional (``bachelier.price(..., allow_nonpositive_strike=True)``) or research
    (``bachelier.price_forward``) API. Greeks: ``vega_kind="normal_sigma"``; measure
    "Q-model:bachelier", model_id "bachelier". The keywords ``higher_order`` and
    ``allow_nonpositive_strike`` pass through to the pricer; any other keyword (e.g. ``sigma``)
    raises ValueError naming it.

Randomness (owner decision R3, Phase 2)
    ``model="monte_carlo"`` forwards ``seed=`` to ``monte_carlo.price``, whose default is
    ``dlab._util.rng.DEFAULT_SEED`` (= 0): two identical calls without a seed are reproducible and
    return the same price. ``seed=None`` passed explicitly draws fresh OS entropy and records it in
    ``diagnostics["seed"]`` (``diagnostics["seed_drawn"] = True``), so the run can be replayed with
    ``seed=diagnostics["seed"]``; a numpy Generator is used in place (recorded as "generator").
    (Phase 1: the default was fresh, unrecorded entropy.)

Return shapes (owner decision R1, Phase 2)
    If every numeric input the model uses (spot, strike, expiry, rate, div_yield, and sigma for
    every model except heston, which ignores it) is 0-d, price, stderr and every Greek field are
    Python floats; otherwise they are float64 arrays of the broadcast shape (a shape-(1,) strike
    stays shape (1,)). Applied here with ``dlab._util.arrays.finalize`` on top of the pricers' own
    R1, so the dispatcher's contract does not depend on any one engine. Measure labels and
    model_id come from the pricer (e.g. "Q-model:heston" / "heston").

Sources: IMPLEMENTATION_PLAN §1.2 (row ``api.py, market.py``: "Market.sigma=None gives a silent NaN
    (BS) or TypeError; Heston silently uses default params"); docs/conventions.md §5 (input policy,
    randomness via seed=); Phase 1 review findings r1[0] (European on an American-only model),
    r1[5] (Monte Carlo seed), r7[9] (array inputs on strike-only models); Phase 2 interface
    contract §0 (R1, R3), §1 (D-measure), §9; Phase 8 interface contract §0.3 BA9 (the Bachelier
    route), §2.1.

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

from ._util.arrays import all_scalar, finalize
from .core.instruments import Option
from .core.market import Market
from .core.result import PricingResult
from .models import (
    approximations,
    bachelier,
    binomial,
    black_scholes,
    finite_difference,
    heston,
    merton,
    monte_carlo,
)

_MODELS = ("black_scholes", "binomial", "monte_carlo", "finite_difference", "baw", "bjs",
           "merton", "heston", "bachelier")
_EUROPEAN_ONLY = {"black_scholes", "monte_carlo", "merton", "heston", "bachelier"}
_AMERICAN_ONLY = {"baw", "bjs"}
_BROADCASTING = ("black_scholes", "binomial", "finite_difference",
                 "bachelier")  # array S, T, r, q, sigma (bachelier: sigma_n)
_NEEDS_SIGMA = {"black_scholes", "binomial", "monte_carlo", "finite_difference", "baw", "bjs",
                "merton"}
_REQUIRED_PARAMS = {
    "heston": ("kappa", "theta", "xi", "rho", "v0"),
    "merton": ("lam", "mu_j", "delta"),
    "bachelier": ("sigma_n",),
}
# keywords the bachelier route passes to ``bachelier.price`` besides sigma_n (any other raises, R1-BA-04)
_BACHELIER_PASS_THROUGH = frozenset({"higher_order", "allow_nonpositive_strike"})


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
              'finite_difference', 'baw', 'bjs', 'merton', 'heston', 'bachelier'}.
    Extra **params flow to the model (e.g. steps=, n_paths=, seed=). Heston requires
    kappa, theta, xi, rho, v0, Merton requires lam, mu_j, delta and Bachelier requires sigma_n
    (normal vol, price units per sqrt(year); market.sigma must be None) explicitly.
    American style needs 'binomial', 'finite_difference', 'baw' or 'bjs'; 'baw' and 'bjs' price
    American style only. Monte Carlo is reproducible by default (seed=DEFAULT_SEED = 0);
    seed=None draws fresh entropy recorded in diagnostics["seed"].
    Raises ValueError for an unknown model, a style the model cannot price, a missing
    market.sigma where the model needs one, missing required model parameters, or array
    spot / expiry / rate / div_yield / sigma on a model that vectorizes over strike only.
    Returns R1 shapes (floats for all-scalar inputs, else arrays of the broadcast shape).
    """
    res = _dispatch(option, market, model, greeks, params)
    used = [market.spot, option.strike, option.expiry, market.rate, market.div_yield]
    if model == "bachelier":    # its vol is params["sigma_n"] (market.sigma is refused, BA9)
        used.append(params["sigma_n"])
    elif model != "heston":     # heston ignores market.sigma
        used.append(market.sigma)
    scalar = all_scalar(*used)
    shape = None if scalar else np.broadcast_shapes(*(np.shape(x) for x in used if x is not None))
    return finalize(res, scalar, shape=shape)


def _dispatch(option: Option, market: Market, model: str, greeks: bool,
              params: dict) -> PricingResult:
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
    if model == "bachelier" and market.sigma is not None:
        raise ValueError(
            "model 'bachelier' takes its normal vol from sigma_n= (price units per sqrt(year)); "
            "market.sigma must be None (it is a lognormal decimal vol, never reinterpreted as a "
            "normal vol)"
        )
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
    if model == "bachelier":
        rest = {k: v for k, v in params.items() if k != "sigma_n"}
        unknown = sorted(set(rest) - _BACHELIER_PASS_THROUGH)
        if unknown:     # review fix R1-BA-04: ValueError naming the keyword, not a raw TypeError
            hint = (" (model 'bachelier' takes its normal vol as sigma_n=, in price units per sqrt(year))"
                    if "sigma" in unknown else "")
            raise ValueError(f"model 'bachelier' does not accept the keyword(s) {', '.join(map(repr, unknown))}; "
                             f"it takes sigma_n= and the pass-through keywords "
                             f"{sorted(_BACHELIER_PASS_THROUGH)}{hint}")
        return bachelier.price(S, K, T, r, params["sigma_n"], q, right=right, greeks=greeks,
                               **rest)
    return heston.price(S, K, T, r, q, right=right, greeks=greeks, **params)
