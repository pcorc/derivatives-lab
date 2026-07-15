"""Top-level dispatcher: dlab.price(option, market, model=..., greeks=False).

Object layer over the functional model APIs. Every pricer honors the opt-in
Greeks flag (sign-off decision 4): PricingResult.greeks is None unless
greeks=True.
"""
from __future__ import annotations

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

_EUROPEAN_ONLY = {"black_scholes", "monte_carlo", "merton", "heston"}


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
    Extra **params flow to the model (e.g. steps=, n_paths=, kappa=...).
    American style routes require a lattice/PDE/approximation model.
    """
    S, r, q = market.spot, market.rate, market.div_yield
    K, T, right, style = option.strike, option.expiry, option.right, option.style
    if style == "american" and model in _EUROPEAN_ONLY:
        raise ValueError(
            f"model '{model}' prices European exercise only; use 'binomial', "
            "'finite_difference', 'baw', or 'bjs' for American style"
        )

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
    if model in ("baw", "bjs"):
        return approximations.price(S, K, T, r, market.sigma, q, right=right,
                                    method=model, greeks=greeks, **params)
    if model == "merton":
        return merton.price(S, K, T, r, market.sigma, q, right=right,
                            greeks=greeks, **params)
    if model == "heston":
        return heston.price(S, K, T, r, q, right=right, greeks=greeks, **params)
    raise ValueError(f"unknown model '{model}'")
