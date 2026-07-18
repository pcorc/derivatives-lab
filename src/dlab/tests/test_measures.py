"""Cross-validation battery, part 3: the P-vs-Q bridges (dlab.measures).

Every function is checked against an independent closed form:
- Breeden-Litzenberger density vs the analytic lognormal Q-density
- the fear ratio vs the exact lognormal likelihood ratio
- model-free implied variance vs sigma^2 in a Black-Scholes world
- Heston Eq. 27 vs its algebraic inverse and invariants
"""
import numpy as np
import pytest

from dlab import measures
from dlab.models import black_scholes as bs, heston

S, R, Q, SIG = 100.0, 0.05, 0.02, 0.20
T = 0.5


def _call_strip(K, sigma=SIG, T_=T):
    return np.asarray(bs.price(S, K, T_, R, sigma, Q, right="call").price)


def test_bl_density_recovers_lognormal():
    K = np.arange(40.0, 250.0, 0.25)
    out = measures.q_density_from_calls(K, _call_strip(K), T, R, S=S, q=Q)
    # analytic Q-density = lognormal with the risk-neutral price drift r - q
    analytic = measures.p_density_lognormal(out["strikes"], S, T, R - Q, SIG)
    assert np.max(np.abs(out["density"] - analytic)) < 1e-6
    assert abs(out["mass"] - 1.0) < 1e-3
    assert abs(out["mean"] - out["forward"]) < 0.05
    assert out["min_density"] > -1e-10


def test_bl_flags_butterfly_arbitrage():
    K = np.arange(60.0, 140.0, 1.0)
    C = _call_strip(K)
    C[40] += 0.5  # butterfly violation
    out = measures.q_density_from_calls(K, C, T, R, S=S, q=Q)
    assert out["min_density"] < -1e-3  # negative density = the arb, visible


def test_fear_ratio_matches_closed_form_likelihood_ratio():
    # P: mu_price = 8% (real-world drift); Q: drift r - q. Same sigma, so the
    # exact dQ/dP on S_T is exp((mQ - mP)(2 ln x - mP - mQ) / (2 s^2)).
    mu_p = 0.08
    x = np.linspace(50.0, 200.0, 601)
    qd = measures.p_density_lognormal(x, S, T, R - Q, SIG)   # Q leg
    pd = measures.p_density_lognormal(x, S, T, mu_p, SIG)    # P leg
    out = measures.fear_ratio(x, qd, pd, T=T, r=R)
    s2 = SIG**2 * T
    mQ = np.log(S) + (R - Q - 0.5 * SIG**2) * T
    mP = np.log(S) + (mu_p - 0.5 * SIG**2) * T
    exact = np.exp((mQ - mP) * (2.0 * np.log(x) - mP - mQ) / (2.0 * s2))
    assert np.max(np.abs(out["radon_nikodym"] - exact)) < 1e-10
    # mu_p > r - q  =>  Q down-weights good states: fear decreasing in x,
    # above 1 in the left tail, below 1 in the right
    rn = out["radon_nikodym"]
    assert np.all(np.diff(rn) < 0)
    assert rn[0] > 1.0 > rn[-1]
    assert abs(out["ep_expectation_check"] - 1.0) < 5e-3
    assert np.allclose(out["sdf"], np.exp(-R * T) * rn, equal_nan=True)


def test_mfiv_recovers_sigma_squared_in_bs_world():
    K = np.arange(20.0, 400.0, 0.5)
    out = measures.model_free_implied_variance(K, _call_strip(K), S, T, R, Q)
    assert abs(out["implied_variance"] - SIG**2) < 5e-5
    assert out["coverage_lo"] < 0.3 and out["coverage_hi"] > 3.0
    # truncating the wings biases the estimate LOW, as documented
    Kt = np.arange(85.0, 116.0, 0.5)
    trunc = measures.model_free_implied_variance(Kt, _call_strip(Kt), S, T, R, Q)
    assert trunc["implied_variance"] < out["implied_variance"]


def test_vrp_arithmetic_and_provenance():
    rep = measures.variance_risk_premium(0.05, 0.04)  # 22.4 vs 20 vol
    assert abs(rep["vrp_variance"] - 0.01) < 1e-12
    assert abs(rep["vrp_vol_points"] - (100 * (np.sqrt(0.05) - 0.2))) < 1e-9
    assert rep["provenance"]["implied_variance"].startswith("Q")
    assert rep["provenance"]["forecast_variance"].startswith("P")
    with pytest.raises(ValueError):
        measures.variance_risk_premium(-0.01, 0.04)


def test_heston_eq27_transforms():
    kappa, theta, lam = 2.0, 0.04, -0.5
    q_ = measures.heston_p_to_q(kappa, theta, lam)
    assert abs(q_["kappa_star"] - 1.5) < 1e-12
    assert abs(q_["theta_star"] - 2.0 * 0.04 / 1.5) < 1e-12
    # lambda < 0: slower reversion to a higher level under Q — the fear
    assert q_["kappa_star"] < kappa and q_["theta_star"] > theta
    # invariant: kappa* theta* = kappa theta
    assert abs(q_["kappa_star"] * q_["theta_star"] - kappa * theta) < 1e-12
    back = measures.heston_q_to_p(q_["kappa_star"], q_["theta_star"], lam)
    assert abs(back["kappa"] - kappa) < 1e-12
    assert abs(back["theta"] - theta) < 1e-12
    with pytest.raises(ValueError):
        measures.heston_p_to_q(1.0, 0.04, -1.0)


def test_bl_on_heston_prices_is_a_proper_density():
    # cross-model: the CF pricer's calls must imply a clean Q-density too
    K = np.arange(40.0, 260.0, 0.5)
    C = np.asarray(heston.price(S, K, T, R, Q, "call", kappa=2.0, theta=0.05,
                                xi=0.5, rho=-0.7, v0=0.04).price)
    out = measures.q_density_from_calls(K, C, T, R, S=S, q=Q)
    assert abs(out["mass"] - 1.0) < 2e-3
    assert abs(out["mean"] - out["forward"]) < 0.1
    assert out["min_density"] > -1e-8
