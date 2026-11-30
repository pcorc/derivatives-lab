"""Toy closed-form models and quote designs for the B2 harness tests (contract §3.2 "toy model" rows).

numpy / scipy / stdlib and the Phase 7 oracle package only; never imports the dlab code under test.

* The linear smile σ(k) = a + b·k, k = ln(K/F), once as an ``iv_slice`` callable and once as a Black-76
  ``price_slice`` callable (``_p7_oracle.calib.black``; NaN for σ ≤ 0).
* ``toy_quotes``: the CH-G1 design (τ .25 / .5 / 1 × 13 k ∈ [−.3, .2], OTM; S 100, r 3%, q 1%) with
  market IV = a0 + b0·k exactly (a closed form, not the code under test).

Sources: Phase 7 interface contract §3.2 (toy model row), §13.4 (golden values).
"""
from __future__ import annotations

import numpy as np

from dlab.tests._p7_oracle import calib as oc

TOY_TRUTH = {"a": 0.20, "b": -0.10}
#: σ = a + b k stays > 0 on k ∈ [−.3, .2] over the whole box (min 0.1 − 0.25·0.3 = 0.025)
TOY_BOUNDS = {"a": (0.10, 0.40), "b": (-0.25, 0.25)}


def toy_iv(params, *, tau, K, F, DF, S):
    k = np.log(np.asarray(K, float) / F)
    return params["a"] + params["b"] * k


def toy_price(params, *, tau, K, F, DF, right, S):
    K = np.asarray(K, float)
    sig = params["a"] + params["b"] * np.log(K / F)
    with np.errstate(all="ignore"):
        px = oc.black(F, K, tau, np.where(sig > 0.0, sig, np.nan), DF, np.asarray(right) == "call")
    return np.where(sig > 0.0, px, np.nan)


def toy_quotes(a=TOY_TRUTH["a"], b=TOY_TRUTH["b"], taus=(0.25, 0.5, 1.0)):
    """(design, market iv) with iv = a + b·k on the CH-G1 design."""
    d = oc.design_merton_chg1(taus)
    return d, a + b * np.asarray(d.k)


def counting(fn, counter: dict, key: str = "calls"):
    def wrapped(*args, **kw):
        counter[key] = counter.get(key, 0) + 1
        return fn(*args, **kw)
    return wrapped
