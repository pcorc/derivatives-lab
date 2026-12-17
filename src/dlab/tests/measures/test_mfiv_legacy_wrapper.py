"""Legacy ``model_free_implied_variance`` wrapper: discount-factor consistency of the parity puts
and pre-Phase-5 input shapes (review R1-PM-02, R1-PM-04; contract §3.1, V5).

R1-PM-02: with the new keyword ``DF`` passed and ``F`` left to its default, the pre-fix wrapper
synthesized the parity puts with e^{-rT} (P = C - S e^{-qT} + K e^{-rT}) but divided the strip by
the supplied DF: a silently biased variance (0.038920 instead of 0.0400081 at DF 0.9745; -0.0148 at
DF 0.97 on arange(20, 400, .5)). The verbatim pre-P5 parity arithmetic now applies only when F and
DF are both None; otherwise P = C - DF (F - K) with F defaulting to S e^{-qT}/e^{-rT}.

R1-PM-04: the pre-P5 function ravelled K, call_prices and put_prices, so column vectors (n, 1)
worked (0.040008090589262 on arange(20, 400, .5), the pinned pre-P5 float); the wrapper keeps that.

Goldens: ``_p5_oracle.black`` prices at (F, DF) and ``_p5_oracle.strip_parts`` (puts priced
directly, never by parity); the pinned pre-P5 float of contract §3.4 (Measured regression pin).
"""
import math

import numpy as np
import pytest

from dlab import measures
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S, T, R, Q, SIG = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F_CARRY = S * math.exp(-Q * T) / math.exp(-R * T)
PRE_P5_DEFAULT = 0.04000809058926204          # contract §3.4 pin, arange(20, 400, .5) on G11


@pytest.mark.parametrize("K, DF", [
    (np.arange(50.0, 200.0, 0.5), 0.9745),
    (np.arange(20.0, 400.0, 0.5), 0.97),
])
def test_df_without_f_uses_the_supplied_df_for_parity_puts(K, DF):
    """Calls priced at (F carry, DF != e^{-rT}); the legacy call passes DF only."""
    assert abs(DF - math.exp(-R * T)) > 5e-4                  # premise: a DF other than e^{-rT}
    C = np.asarray(O.black(F_CARRY, K, T, DF, SIG, "call"), float)
    P = np.asarray(O.black(F_CARRY, K, T, DF, SIG, "put"), float)
    expected = O.strip_parts(K, C, P, F_CARRY, T, DF=DF)["var"]
    out = measures.model_free_implied_variance(K, C, S, T, R, Q, DF=DF)
    assert_close(out["implied_variance"], expected, rtol=1e-12, label="DF only")
    assert out["result"].DF == DF and "puts_from_parity" in out["result"].diagnostics["flags"]
    # no negative put beyond parity round-off: puts worth ~0 at K 20 come out at +-1 ulp of F (1.26 eps F seen)
    # when np.exp and math.exp differ; the pre-fix mix of e^{-rT} and DF put them at -0.43 (-0.04 at K 50)
    assert out["result"].otm_price.min() > -8.0 * np.finfo(float).eps * F_CARRY
    # default F = carry forward to a few ulps (2 seen); passing its bits keeps the puts identical, since
    # 1 ulp of F moves every parity put (5.9e-14 relative on the variance)
    assert_close(out["forward"], F_CARRY, rtol=2e-15)
    both = measures.model_free_implied_variance(K, C, S, T, R, Q, F=out["forward"], DF=DF)
    assert_close(out["implied_variance"], both["implied_variance"], rtol=1e-14, label="F and DF")


def test_both_none_keeps_the_verbatim_pre_p5_arithmetic():
    K = np.arange(20.0, 400.0, 0.5)
    C = np.asarray(O.bs(S, K, T, R, SIG, Q, "call"), float)
    out = measures.model_free_implied_variance(K, C, S, T, R, Q)
    assert_close(out["implied_variance"], PRE_P5_DEFAULT, rtol=1e-13)


@pytest.mark.parametrize("which", ["K", "call_prices", "put_prices", "all"])
def test_column_vectors_are_ravelled_as_before(which):
    """Pre-P5: np.asarray(x).ravel() on K, call_prices, put_prices. Pre-fix: ValueError "strike K
    must be a 1-D array, got shape (760, 1)"."""
    K = np.arange(20.0, 400.0, 0.5)
    C = np.asarray(O.bs(S, K, T, R, SIG, Q, "call"), float)
    P = C - S * np.exp(-Q * T) + K * np.exp(-R * T)   # the pre-P5 parity puts (np.exp: same bits as in C)
    args = {"K": K, "call_prices": C, "put_prices": P}
    for name in (("K", "call_prices", "put_prices") if which == "all" else (which,)):
        args[name] = args[name].reshape(-1, 1)
    out = measures.model_free_implied_variance(args["K"], args["call_prices"], S, T, R, Q,
                                               put_prices=args["put_prices"])
    assert_close(out["implied_variance"], PRE_P5_DEFAULT, rtol=1e-13)
    assert out["n_strikes"] == K.size
    row = measures.model_free_implied_variance(K.reshape(1, -1), C.reshape(1, -1), S, T, R, Q)
    assert_close(row["implied_variance"], PRE_P5_DEFAULT, rtol=1e-13)


def test_ravel_keeps_validation_naming_the_argument():
    K = np.arange(20.0, 400.0, 0.5)
    C = np.asarray(O.bs(S, K, T, R, SIG, Q, "call"), float)
    with pytest.raises(ValueError, match=r"call_prices"):
        measures.model_free_implied_variance(K, C[:-1].reshape(-1, 1), S, T, R, Q)
    with pytest.raises(ValueError, match=r"\bK\b"):
        measures.model_free_implied_variance(K[::-1].reshape(-1, 1), C, S, T, R, Q)
    with pytest.raises(ValueError, match=r"\bK\b"):
        measures.model_free_implied_variance("abc", C, S, T, R, Q)
    # the strict array API is unchanged: mfiv_from_prices still refuses a column vector
    with pytest.raises(ValueError, match=r"\bK\b"):
        measures.mfiv_from_prices(K.reshape(-1, 1), C, T=T, F=F_CARRY, DF=math.exp(-R * T))
