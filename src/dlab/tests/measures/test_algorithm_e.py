"""Algorithm E glue on one expiry (contract §3.1, §3.4 G33; SPEC_DEFINED_OUTCOME §6.5; catalog
DO.C19). Synthetic pipeline only; the fund-chain run is data-gated (runbook §2).

Goldens: ``_p5_oracle`` G33 (P4 mock market S0 745.38, r .042, q .0118, T 1,
K = arange(.05 S0, 3 S0, 1); flat 16% and the mock log-moneyness skew (.16, .55, .09) with F frozen),
call prices from the oracle's own BSM.
"""
import math
from pathlib import Path

import numpy as np
import pytest

from dlab import measures
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

S0, R, QY, T = 745.38, 0.042, 0.0118, 1.0
G33 = O.GOLDENS["G33"].values
F33 = G33["F"]
K33 = np.arange(0.05 * S0, 3.0 * S0, 1.0)


def _skew(K):
    return np.maximum(0.16 - 0.55 * np.log(K / F33) * 0.16, 0.09)


def _calls(sigma):
    s = sigma(K33) if callable(sigma) else sigma
    return O.bs(S0, K33, T, R, s, QY, "call"), O.bs(S0, K33, T, R, s, QY, "put")


@pytest.mark.replication
def test_algorithm_e_flat_g33():
    """Replication (exact, Derived G33): BL mass 1.00000000 (atol 1e-6), mean 768.233832 (within
    1e-6 F), MFIV 0.02560028 (rtol 1e-8), forward 768.2338319210."""
    C, _ = _calls(0.16)
    res = measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, mu_p=0.08, sigma_p=0.16)
    assert isinstance(res, measures.AlgorithmEResult)
    assert_close(res.forward, F33, rtol=1e-13)
    assert_close(res.bl_mass, G33["bl_mass"], atol=1e-6)
    assert_close(res.bl_mean, G33["bl_mean"], atol=1e-6 * F33)
    assert_close(res.mfiv.implied_variance, G33["mfiv_flat"], rtol=1e-8)
    assert "puts_from_parity" in res.mfiv.diagnostics["flags"]
    assert_close(res.strikes, K33[1:-1], rtol=1e-15)
    assert_close(res.x, res.strikes, rtol=1e-15)
    assert res.q_density.shape == res.p_density.shape == res.fear_ratio.shape == res.sdf.shape
    assert np.all(res.p_density >= 0.0)
    finite = np.isfinite(res.fear_ratio)
    assert_close(res.sdf[finite], math.exp(-R * T) * res.fear_ratio[finite], rtol=1e-15)
    for name in ("bl_mass", "bl_mean", "forward"):
        assert type(getattr(res, name)) is float


@pytest.mark.replication
def test_algorithm_e_mock_skew_g33():
    """Replication (exact, Derived G33): the mock skew gives MFIV 0.02661798 (vol 0.163150); puts
    priced directly give the same strip (rtol 1e-8)."""
    C, P = _calls(_skew)
    res = measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, mu_p=0.08, sigma_p=0.16)
    assert_close(res.mfiv.implied_variance, G33["mfiv_skew"], rtol=1e-8)
    assert_close(res.mfiv.implied_vol, 0.163150, atol=5e-7)
    direct = measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, mu_p=0.08, sigma_p=0.16, put_prices=P)
    assert_close(direct.mfiv.implied_variance, G33["mfiv_skew"], rtol=1e-8)
    assert "puts_from_parity" not in direct.mfiv.diagnostics["flags"]
    assert_close(res.bl_mass, 1.0, atol=1e-6)


def test_fear_ratio_is_one_when_p_equals_q():
    """Girsanov sanity: with mu_p = r - q and sigma_p = sigma the P density is the Q density, so
    the fear ratio is 1 where the BL density is resolved (body of the distribution; the BL second
    difference at dK 1 has a relative O(dK^2 / (S sigma)^2) error, ~1e-4 at two sd)."""
    C, _ = _calls(0.16)
    res = measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, mu_p=R - QY, sigma_p=0.16)
    body = (res.x > 0.7 * F33) & (res.x < 1.4 * F33)
    assert_close(res.fear_ratio[body], 1.0, atol=2e-4)
    assert abs(res.diagnostics["ep_expectation_check"] - 1.0) < 1e-4


def test_supplied_forward_is_used():
    C, P = _calls(0.16)
    res = measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, mu_p=0.08, sigma_p=0.16,
                               put_prices=P, F=F33)
    assert_close(res.forward, F33, rtol=1e-15)
    assert_close(res.mfiv.F, F33, rtol=1e-15)
    assert res.mfiv.forward_source == "supplied"


def test_algorithm_e_labels():
    """p_density is a user P forecast: "P-forecast:lognormal"; the fear ratio and SDF are ratios
    of Q to that forecast, never sums (§0.5)."""
    C, _ = _calls(0.16)
    res = measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, mu_p=0.08, sigma_p=0.16)
    m = res.measures
    assert m["q_density"] == ("Q",) and m["bl_mass"] == ("Q",) and m["bl_mean"] == ("Q",)
    assert m["p_density"] == ("P-forecast:lognormal",)
    assert m["fear_ratio"] == ("Q", "P-forecast:lognormal")
    assert m["sdf"] == ("Q", "P-forecast:lognormal")
    assert set(m["mfiv"]) == {"Q-model-free", "Q-model:bs_flat_edge"}
    assert not hasattr(res, "measure")
    import dataclasses

    for f in dataclasses.fields(res):
        if f.name not in ("measures", "units", "diagnostics"):
            assert f.name in res.units, f.name
    for name in ("strikes", "q_density", "x", "p_density", "fear_ratio", "sdf"):
        assert not getattr(res, name).flags.writeable


def test_algorithm_e_input_policy():
    C, _ = _calls(0.16)
    with pytest.raises(TypeError):
        measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, sigma_p=0.16)          # mu_p required
    with pytest.raises(TypeError):
        measures.algorithm_e(K33, C, S=S0, T=T, r=R, q=QY, mu_p=0.08)            # sigma_p required
    for kwargs, match in ((dict(sigma_p=0.0), "sigma_p"), (dict(sigma_p=np.inf), "sigma_p"),
                          (dict(mu_p=np.nan), "mu_p"), (dict(S=0.0), "spot S"), (dict(T=-1.0), "T"),
                          (dict(r=np.inf), "rate r"), (dict(F=-1.0), "forward F")):
        args = dict(S=S0, T=T, r=R, q=QY, mu_p=0.08, sigma_p=0.16)
        args.update(kwargs)
        with pytest.raises(ValueError, match=match):
            measures.algorithm_e(K33, C, **args)


_FUND_CHAIN = Path(__file__).with_name("fixtures") / "algorithm_e_fund_chain.json"


def test_algorithm_e_on_fund_chain():
    """Data-gated (docs/runbooks/phase5_data_gated.md §2; DO.C19 real run): Algorithm E on one
    expiry of the fund's own chain. Becomes live when the fixture exists (layout as the runbook's
    §1 provenance block plus "S", "T", "r", "q", "mu_p", "sigma_p", "strikes", "call_mid" and
    optionally "put_mid" / "F"); asserts the runbook's proposed reading tolerances."""
    if not _FUND_CHAIN.exists():
        pytest.skip("data-gated: Algorithm E on a fund's own chain needs a chain fixture; see "
                    "docs/runbooks/phase5_data_gated.md §2 (contract §1.5, §13)")
    import json

    fx = json.loads(_FUND_CHAIN.read_text())
    puts = fx.get("put_mid")
    res = measures.algorithm_e(np.asarray(fx["strikes"], float), np.asarray(fx["call_mid"], float),
                               S=float(fx["S"]), T=float(fx["T"]), r=float(fx["r"]), q=float(fx["q"]),
                               mu_p=float(fx["mu_p"]), sigma_p=float(fx["sigma_p"]),
                               put_prices=None if puts is None else np.asarray(puts, float),
                               F=fx.get("F"))
    assert abs(res.bl_mass - 1.0) <= 1e-3
    assert abs(res.bl_mean - res.forward) <= 1e-3 * res.forward
    assert math.isfinite(res.mfiv.implied_variance)
