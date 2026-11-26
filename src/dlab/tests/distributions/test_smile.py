"""Law smiles (contract DL8, §4.3, §4.4 rows "smiles" and "smile shape (T1)"; ERRATA GV-28, GV-29, BS-10).

* Normal law: flat |IV − σ| ≤ 1e-10 on 41 strikes K ∈ [60, 160] and on every OTM price ≥ 1e-14·F of a wide
  ladder (the deep-OTM accuracy of GV-28); below the floor NaN with code ``below_price_floor``.
* IV goldens at k ∈ {−.3, …, .3} for Laplace, truncated t ν 4 and ν 3, and the mixture at σ_total
  0.229128784747792 (the Merton-consistent smile): against the oracle's smiles computed in the test
  (``law_smile`` of ``_p6_oracle`` with its own pricers and log-price IV inversion, atol 1e-9) and the stored
  full-precision goldens (atol 1e-9; the contract's 8-dp strings at 5e-9).
* Shape (T1, qualitative, GV-29): Laplace and truncated-t IV(0) < σ < IV(±0.3); mixture IV(−.1) > IV(0) >
  IV(.1); no symmetry in k (Laplace IV(+.1) − IV(−.1) = +8.557e-3).
* R1: scalar inputs give floats and strings; a shape-(1,) K stays (1,) (``vol.implied_vol`` is not R1:
  the smile unpacks and reshapes); a truncated-t strike beyond the support → NaN ``below_price_floor``;
  ``low_vega`` stays finite and flagged.

Sources: Phase 6 interface contract §0.3 DL8, §0.5 (an IV inherits its price's label), §4.3, §4.4, Appendix A
"smiles, D2"; SPEC_GREEKS §3.8 (implied vol), §4.5 D3; ERRATA GV-28, GV-29, BS-10.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest

from dlab.distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT
from dlab.distributions.pricing import law_price
from dlab.distributions.smile import BELOW_PRICE_FLOOR, LawSmile, law_smile, smile_from_prices
from dlab.greeks import bsm
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

M0 = OD.M0
S0, T0, R0, Q0, SIG0 = M0["S"], M0["T"], M0["r"], M0["q"], M0["sigma"]
F0 = S0 * math.exp((R0 - Q0) * T0)
KS = np.array(OD.SMILE_K)
SM = OD.GOLDENS["smiles, D2"]
MIX = PoissonNormalMixture.from_merton(1.0, -0.05, 0.1, 0.2, 0.5)
PRINTED = {"laplace": [0.2316496, 0.21045909, 0.18913321, 0.17822626, 0.19769056, 0.22184539, 0.24472896],
           "t_trunc_nu4": [0.23047769, 0.2048784, 0.18563858, 0.18042693, 0.193531, 0.21896903, 0.24944516],
           "t_trunc_nu3": [0.23721032, 0.20537258, 0.17912132, 0.17124225, 0.19080214, 0.22500572, 0.26264067],
           "mixture_sigma_total": [0.24310646, 0.23539282, 0.22933334, 0.22507201, 0.22244561, 0.22126888,
                                   0.22148611]}


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _cases():
    return [("laplace", Laplace(), SIG0, lambda: OD.law_smile(None, S0, T0, R0, SIG0, Q0, pricer=OD.laplace_price)),
            ("t_trunc_nu4", TruncatedStudentT(nu=4.0), SIG0, lambda: OD.law_smile(OD.TruncTZ(4.0), S0, T0, R0, SIG0, Q0)),
            ("t_trunc_nu3", TruncatedStudentT(nu=3.0), SIG0, lambda: OD.law_smile(OD.TruncTZ(3.0), S0, T0, R0, SIG0, Q0)),
            ("mixture_sigma_total", MIX, MIX.sigma_total,
             lambda: OD.law_smile(OD.MixtureZ(1.0, -0.05, 0.1, 0.2, 0.5), S0, T0, R0, MIX.sigma_total, Q0))]


@pytest.mark.replication
@pytest.mark.parametrize("case", _cases(), ids=lambda c: c[0])
def test_iv_goldens_against_the_oracle_smiles(case):
    key, law, sig, oracle = case
    sm = law_smile(law, S0, F0 * np.exp(KS), T0, R0, sig, Q0)
    assert_close(sm.iv, oracle(), atol=1e-9, label=f"{key} vs oracle smile")
    assert_close(sm.iv, SM.values["iv"][key], atol=1e-9, label=f"{key} stored golden")
    # the contract's 8-dp strings are documentation; one is truncated, not rounded (t ν 4 at k .3:
    # 0.2494451650… printed 0.24944516), so they are checked at 1e-8
    assert_close(sm.iv, PRINTED[key], atol=1e-8, label=f"{key} contract 8-dp strings")
    assert_close(sm.k, KS, atol=1e-14, label="k = ln(K/F)")
    assert list(sm.codes) == ["ok"] * 7
    assert list(sm.otm_right) == ["put"] * 3 + ["call"] * 4
    assert sm.measure == f"Q-model:law:{law.name}"


@pytest.mark.replication
def test_atm_goldens_and_the_gv29_first_order_rule():
    """ATM-forward IVs (Laplace 0.17822626119333593, t ν 4 0.18042693) are below σ: ATM IV ≈ σ·E|Z|/√(2/π) to
    first order (ERRATA GV-29), wings higher."""
    lap = law_smile(Laplace(), S0, F0, T0, R0, SIG0, Q0)
    tt = law_smile(TruncatedStudentT(nu=4.0), S0, F0, T0, R0, SIG0, Q0)
    assert_close(lap.iv, SM.values["laplace_atm_forward_iv"], atol=1e-12)
    assert_close(tt.iv, SM.values["t_trunc_nu4_atm_forward_iv"], atol=1e-12)
    first = SIG0 * Laplace().mean_abs() / math.sqrt(2.0 / math.pi)
    assert_close(first, SM.values["atm_iv_first_order_laplace"], rtol=1e-14)
    assert abs(lap.iv - first) < 2e-3 and lap.iv < SIG0


def test_smile_shapes_t1():
    """Qualitative (T1): Normal flat; Laplace and truncated t IV(0) < σ and IV(±0.3) > σ; mixture
    IV(−.1) > IV(0) > IV(.1); no symmetry in k (Laplace IV(+.1) − IV(−.1) = +8.557e-3, GV-29)."""
    K = F0 * np.exp(KS)
    for law in (Laplace(), TruncatedStudentT(nu=4.0), TruncatedStudentT(nu=3.0)):
        iv = law_smile(law, S0, K, T0, R0, SIG0, Q0).iv
        assert iv[3] < SIG0 < min(iv[0], iv[-1]), law.name
    lap = law_smile(Laplace(), S0, K, T0, R0, SIG0, Q0).iv
    assert_close(lap[4] - lap[2], SM.values["laplace_asymmetry_0.1"], atol=1e-9, label="asymmetry")
    mix = law_smile(MIX, S0, K, T0, R0, MIX.sigma_total, Q0).iv
    assert mix[2] > mix[3] > mix[4]


def test_normal_law_smile_is_flat_on_41_strikes_and_every_otm_above_the_floor():
    flat = law_smile(Normal(), S0, np.linspace(60.0, 160.0, 41), T0, R0, SIG0, Q0)
    assert_close(flat.iv, SIG0, atol=1e-10, label="41 strikes")
    K = F0 * np.exp(np.linspace(-1.5, 1.5, 151))
    wide = law_smile(Normal(), S0, K, T0, R0, SIG0, Q0)
    above = wide.otm_price > 1e-14 * F0
    assert above.sum() > 60
    assert_close(wide.iv[above], SIG0, atol=1e-10, label="every OTM >= 1e-14 F")
    assert np.isnan(wide.iv[~above]).all() and set(wide.codes[~above]) == {BELOW_PRICE_FLOOR}
    assert wide.diagnostics["n_below_price_floor"] == int((~above).sum())


def test_low_vega_stays_finite_and_flagged():
    """A deep-OTM strike with vega ≤ 1e-6·S but a price above the floor (K = F·e): finite IV, code
    ``low_vega`` (ERRATA BS-10)."""
    sm = law_smile(Normal(), S0, [F0 * math.e], T0, R0, SIG0, Q0)
    assert sm.otm_price[0] > 1e-14 * F0 and sm.diagnostics["vega"][0] <= 1e-6 * S0
    assert sm.codes[0] == "low_vega"
    assert_close(sm.iv, SIG0, atol=1e-8)


def test_truncated_t_strike_beyond_the_support_is_below_the_floor():
    sm = law_smile(TruncatedStudentT(nu=4.0), S0, [20.0, 110.0, 500.0], T0, R0, SIG0, Q0)
    assert np.isnan(sm.iv[[0, 2]]).all() and math.isfinite(sm.iv[1])
    assert list(sm.codes) == [BELOW_PRICE_FLOOR, "ok", BELOW_PRICE_FLOOR]
    assert_close(sm.otm_price[[0, 2]], [0.0, 0.0], atol=1e-300)


def test_r1_shapes_and_read_only_fields():
    one = law_smile(Laplace(), S0, [110.0], T0, R0, SIG0, Q0)
    for f in ("strikes", "k", "otm_price", "iv", "codes", "otm_right"):
        v = getattr(one, f)
        assert isinstance(v, np.ndarray) and v.shape == (1,), f
        with pytest.raises(ValueError):
            v[0] = v[0]                                 # read-only
    sc = law_smile(Laplace(), S0, 110.0, T0, R0, SIG0, Q0)
    assert type(sc.iv) is float and type(sc.k) is float and type(sc.codes) is str and sc.otm_right == "call"
    grid = law_smile(Laplace(), S0, np.array([[90.0], [110.0]]), np.array([0.25, 1.0]), R0, SIG0, Q0)
    assert grid.iv.shape == (2, 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        sc.iv = 0.3
    with pytest.raises(TypeError):
        sc.diagnostics["x"] = 1
    assert sc != law_smile(Laplace(), S0, 110.0, T0, R0, SIG0, Q0)     # eq=False: identity
    assert set(sc.units) >= {"strikes", "k", "otm_price", "otm_right", "iv", "codes"}


def test_smile_from_prices_carries_the_given_label():
    K = np.array([80.0, 100.0, 125.0])
    rights = np.where(K >= F0, "call", "put")
    px = bsm.price(S0, K, T0, R0, 0.25, Q0, rights).price
    sm = smile_from_prices(px, S0, K, T0, R0, Q0, otm_right=rights, measure="traded")
    assert isinstance(sm, LawSmile) and sm.measure == "traded"
    assert_close(sm.iv, 0.25, atol=1e-12)
    lp = law_price(S0, K, T0, R0, SIG0, Q0, rights, law=Laplace())
    wiring = smile_from_prices(lp.price, S0, K, T0, R0, Q0, otm_right=rights, measure=lp.measure)
    assert_close(wiring.iv, law_smile(Laplace(), S0, K, T0, R0, SIG0, Q0).iv, rtol=1e-15, label="wiring")
    nan = smile_from_prices([np.nan, 1.0], S0, [80.0, 125.0], T0, R0, Q0, otm_right=["put", "call"],
                            measure="Q")
    assert math.isnan(nan.iv[0]) and nan.codes[0] == "nan_input"
