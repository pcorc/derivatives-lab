"""``law_price``: tiers T1 / T2 replications, labels, diagnostics, degenerate cells, shapes and the [X] wrappers
(contract DL4–DL7, §4.2, §4.4 rows "Normal ≡ BS", "mixture ≡ Merton", "Laplace closed form vs quad",
"GV-22 regression", "labels and diagnostics", "law_pricer_spec", "price_european").

Goldens are computed in the test by ``_p6_oracle.distributions`` (``bs`` closed form, ``merton_price`` own
series, ``laplace_price`` compact / two-term forms, ``gv22_demo``) or by independent library engines
(``dlab.greeks.bsm``, ``dlab.models.merton``); the stored Appendix A values are re-asserted at the §4.4
tolerances. The Normal law always goes through quadrature (``method="auto"`` = quadrature for Normal), so
Normal ≡ BS is a real test of the quadrature (DL4).

Tolerances (§4.4): Normal ≡ BS 1e-12·max(S, K) (measured 5.7e-14 by the readers); mixture ≡ Merton
1e-11·max(S, K); Laplace closed form vs quadrature 1e-11·S (compact OTM forms rel 1e-12); GV-22 1e-11·S.

Sources: Phase 6 interface contract §0.3 DL4–DL7, §0.5 (labels), §4.2, §4.4, Appendix A; SPEC_GREEKS §3.8,
§5.3, §6 A9; ERRATA GV-06, GV-11, GV-22, MS-03, MS-26.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.core.instruments import Option
from dlab.core.market import Market
from dlab.core.result import validate_measure
from dlab.distributions.laws import Laplace, Normal, PoissonNormalMixture, TruncatedStudentT
from dlab.distributions.pricing import METHODS, VEGA_DEFINITION, law_price, law_pricer_spec, price_european
from dlab.greeks import bsm
from dlab.models import merton
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as OD

M0 = OD.M0
S0, T0, R0, Q0, SIG0 = M0["S"], M0["T"], M0["r"], M0["q"], M0["sigma"]
NBS = OD.GOLDENS["Normal ≡ BS, mixture ≡ Merton"]
LAP = OD.GOLDENS["Laplace"]
MERTON = (1.0, -0.05, 0.1, 0.2, 0.5)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _close_scaled(actual, expected, scale, tol, label=""):
    """|actual − expected| ≤ tol·scale elementwise (the §4.4 "1e-12·max(S, K)" form)."""
    scale = np.asarray(scale, dtype=float)
    assert_close(np.asarray(actual, dtype=float) / scale, np.asarray(expected, dtype=float) / scale, atol=tol,
                 label=label)


def _close_nan(actual, expected, label):
    """Equal NaN pattern (R2 cells), then the finite values at rtol / atol 1e-15."""
    a, e = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
    assert np.array_equal(np.isnan(a), np.isnan(e)), label
    ok = ~np.isnan(e)
    assert_close(a[ok], e[ok], rtol=1e-15, atol=1e-15, label=label)


# --------------------------------------------------------------------------------------------------- #
# T1: Normal law ≡ Black-Scholes (through quadrature)
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("right", ("call", "put"))
@pytest.mark.parametrize("rq", ((0.03, 0.01), (-0.01, 0.04), (0.0, 0.0)), ids=("r>q", "r<q", "zero"))
def test_normal_law_is_black_scholes_on_the_t1_grid(right, rq):
    """[R-exact] K ∈ {50, …, 200} × T × σ, both rights, three carry settings; method "quad" (and "auto",
    which is quadrature for the Normal law) against ``greeks.bsm`` and the oracle closed form."""
    r, q = rq
    K = np.array([50.0, 70.0, 90.0, 100.0, 110.0, 130.0, 160.0, 200.0])
    for T in (0.05, 0.5, 2.0):
        for sig in (0.1, 0.2, 0.6):
            got = law_price(S0, K, T, r, sig, q, right, law=Normal(), method="quad")
            ref = bsm.price(S0, K, T, r, sig, q, right).price
            scale = np.maximum(S0, K)
            _close_scaled(got.price, ref, scale, 1e-12, label=f"T {T} sigma {sig}")
            _close_scaled(got.price, OD.bs(S0, K, T, r, sig, q, right), scale, 1e-12, label="oracle bs")
            auto = law_price(S0, K, T, r, sig, q, right, law=Normal())
            assert_close(auto.price, got.price, rtol=1e-15, atol=1e-300, label="auto = quad for Normal")
            assert auto.diagnostics["method"] == "quad"


@pytest.mark.replication
def test_normal_law_m0_goldens():
    call = law_price(S0, 110.0, T0, R0, SIG0, Q0, "call", law=Normal())
    put = law_price(S0, 110.0, T0, R0, SIG0, Q0, "put", law=Normal())
    assert_close(call.price, OD.bs(S0, 110.0, T0, R0, SIG0, Q0, "call"), atol=1e-12 * 110.0)
    assert_close(put.price, OD.bs(S0, 110.0, T0, R0, SIG0, Q0, "put"), atol=1e-12 * 110.0)
    assert_close(call.price, NBS.values["normal_call_K110"], atol=1e-12 * 110.0, label="stored golden")
    assert_close(put.price, NBS.values["normal_put_K110"], atol=1e-12 * 110.0, label="stored golden")
    assert_close(call.diagnostics["log_mgf_excess"], 0.0, atol=1e-16)


# --------------------------------------------------------------------------------------------------- #
# T2: mixture ≡ Merton (GV-11), Laplace closed form vs quadrature (GV-06)
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("right", ("call", "put"))
def test_mixture_at_sigma_total_is_merton(right):
    """[R-exact] ``from_merton(1, −.05, .1, .2, .5)`` priced at σ_total = 0.229128784747792 against
    ``dlab.models.merton.price`` (lam, mu_j, delta passed explicitly: they have silent defaults, G0) and the
    oracle's own Merton series; E X = μ = −0.012998740916550 ≠ −s²/2 (GV-11)."""
    law = PoissonNormalMixture.from_merton(*MERTON)
    K = np.array([60.0, 80.0, 95.0, 100.0, 110.0, 125.0, 160.0])
    got = law_price(S0, K, T0, R0, law.sigma_total, Q0, right, law=law)
    lib = merton.price(S0, K, T0, R0, 0.2, Q0, right, lam=1.0, mu_j=-0.05, delta=0.1).price
    orc = [OD.merton_price(S0, k, T0, R0, 0.2, Q0, right, lam=1.0, mu_j=-0.05, delta=0.1) for k in K]
    scale = np.maximum(S0, K)
    _close_scaled(got.price, lib, scale, 1e-11, label="vs dlab.models.merton")
    _close_scaled(got.price, orc, scale, 1e-11, label="vs the oracle series")
    i = int(np.flatnonzero(K == 110.0)[0])
    key = "mixture_call_K110" if right == "call" else "mixture_put_K110"
    assert_close(got.price[i], NBS.values[key], atol=1e-11 * 110.0, label="stored golden")
    assert_close(got.diagnostics["mu"], NBS.values["mixture_mu"], rtol=1e-12, label="E X = mu")
    s = got.diagnostics["s"]
    assert np.all(np.abs(got.diagnostics["mu"] + 0.5 * s * s) > 1e-4)
    assert got.diagnostics["law_horizon_mismatch"] is False


@pytest.mark.replication
def test_bs_at_sigma_d_is_not_the_merton_price():
    """GV-11: BS at the diffusion σ_d gives 2.4606, not the Merton 3.0247 (documentation of the trap)."""
    law = PoissonNormalMixture.from_merton(*MERTON)
    good = law_price(S0, 110.0, T0, R0, law.sigma_total, Q0, law=law).price
    assert abs(good - NBS.values["bs_sigma_d_call_K110"]) > 0.5
    assert abs(good - NBS.values["bs_sigma_total_call_K110"]) > 0.1


@pytest.mark.replication
def test_laplace_closed_form_and_quadrature():
    """[R-exact] M0 calls K 60 / 100 / 140 and the s = 1.4 market (T 1, σ 1.4): the library closed form
    (``method="auto"``) against the oracle compact and two-term forms (computed in the test) and the stored
    goldens, and against the library quadrature (``method="quad"``), 1e-11·S."""
    for (T, sig), key in (((0.5, 0.2), "m0_calls"), ((1.0, 1.4), "s14_calls")):
        K = np.array([60.0, 100.0, 140.0])
        cf = law_price(S0, K, T, R0, sig, Q0, "call", law=Laplace())
        assert cf.diagnostics["method"] == "closed_form"
        qd = law_price(S0, K, T, R0, sig, Q0, "call", law=Laplace(), method="quad")
        assert qd.diagnostics["method"] == "quad"
        for form in ("compact", "two_term"):
            ref = [OD.laplace_price(S0, k, T, R0, sig, Q0, "call", form=form) for k in K]
            assert_close(cf.price, ref, atol=1e-11 * S0, label=f"{key} vs oracle {form}")
        assert_close(cf.price, [LAP.values[key][k] for k in K], atol=1e-11 * S0, label=f"{key} golden")
        assert_close(qd.price, cf.price, atol=1e-11 * S0, label=f"{key} quad vs closed form")
        put = law_price(S0, K, T, R0, sig, Q0, "put", law=Laplace())
        refp = [OD.laplace_price(S0, k, T, R0, sig, Q0, "put") for k in K]
        assert_close(put.price, refp, atol=1e-11 * S0, label=f"{key} puts")


@pytest.mark.replication
def test_laplace_compact_otm_forms_relative_accuracy():
    """Compact OTM forms at s = 0.1414 (β = 0.1): K 40 put, K 110 call, K 300 call at rel 1e-12."""
    gold = LAP.values["compact"]
    for K, right, key in ((40.0, "put", "K40_put"), (110.0, "call", "K110_call"), (300.0, "call", "K300_call")):
        got = law_price(S0, K, T0, R0, SIG0, Q0, right, law=Laplace()).price
        assert_close(got, OD.laplace_price(S0, K, T0, R0, SIG0, Q0, right), rtol=1e-12, label=key)
        assert_close(got, gold[key], rtol=1e-12, label=f"{key} golden")
        qd = law_price(S0, K, T0, R0, SIG0, Q0, right, law=Laplace(), method="quad").price
        assert_close(qd, got, rtol=1e-11, label=f"{key} quad")


@pytest.mark.replication
def test_gv22_share_measure_x_max_regression():
    """ERRATA GV-22: Laplace at s = 1.4, r = q = 0, K = F. An x_max from the f_Z tail alone (z 25.8) truncates
    the share-measure integral and gives call/F 0.257149; the library (closed form, and quadrature with the
    tilted-rate limit) gives the exact 0.946621 (oracle ``gv22_demo``)."""
    demo = OD.gv22_demo()
    for method in ("auto", "quad"):
        res = law_price(100.0, 100.0, 1.0, 0.0, 1.4, 0.0, law=Laplace(), method=method)
        assert_close(res.price / 100.0, demo["call_over_F_exact"], atol=1e-11, label=method)
        assert abs(res.price / 100.0 - demo["call_over_F_truncated"]) > 0.5
        if method == "quad":
            assert res.diagnostics["z_hi"] > 100.0 * demo["z_f"]       # the tilted rate √2 − s = 0.0142


# --------------------------------------------------------------------------------------------------- #
# labels, diagnostics
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", [Normal(), Laplace(), TruncatedStudentT(nu=4.0),
                                 PoissonNormalMixture.from_merton(*MERTON)], ids=lambda x: x.name)
def test_labels_vega_definition_and_diagnostics(law):
    res = law_price(S0, [90.0, 110.0], T0, R0, SIG0, Q0, law=law, greeks=True,
                    shape_provenance="P-estimated:garch11-t")
    assert res.measure == f"Q-model:law:{law.name}" and validate_measure(res.measure) == res.measure
    assert res.model_id == f"law:{law.name}"
    assert res.greeks.vega_kind == "sigma"
    d = res.diagnostics
    assert d["vega_definition"] == VEGA_DEFINITION and d["shape_fixed_greeks"] is True
    assert d["shape_provenance"] == "P-estimated:garch11-t"
    assert d["law"] == law.name and d["law_params"] == dict(law.params) and d["model"] == res.model_id
    for key in ("s", "mu", "log_mgf", "log_mgf_excess", "z_lo", "z_hi", "n_nodes", "code"):
        assert np.shape(d[key]) == (2,), key
    assert list(d["code"]) == ["ok", "ok"]
    assert_close(d["s"], SIG0 * math.sqrt(T0), rtol=1e-15)
    assert_close(d["log_mgf"], -d["mu"], rtol=1e-15)
    assert_close(d["log_mgf_excess"], d["log_mgf"] - 0.5 * d["s"] ** 2, rtol=1e-15, atol=1e-18)
    if d["method"] == "quad":
        assert np.all(d["n_nodes"] > 0) and np.all(d["z_lo"] < d["z_hi"])
        assert np.all(d["n_nodes"] % d["nodes_per_panel"] == 0)
    else:
        assert np.all(d["n_nodes"] == 0) and np.isnan(d["z_lo"]).all()
    assert d["n_degenerate"] == 0 and d["n_tail_bound_exceeded"] == 0
    assert set(METHODS) == {"auto", "quad", "closed_form"}


def test_scalar_diagnostics_are_python_scalars():
    res = law_price(S0, 110.0, T0, R0, SIG0, Q0, law=TruncatedStudentT(nu=4.0), greeks=True)
    d = res.diagnostics
    for key in ("s", "mu", "log_mgf", "log_mgf_excess", "z_lo", "z_hi", "edge_share_mass"):
        assert type(d[key]) is float, key
    assert type(d["code"]) is str and type(d["n_nodes"]) is int
    assert type(res.price) is float
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        assert type(getattr(res.greeks, f)) is float, f
    assert type(res.greeks.extras["rho_b"]) is float


def test_mixture_law_horizon_mismatch_is_flagged_not_raised():
    law = PoissonNormalMixture.from_merton(*MERTON)
    at = law_price(S0, 110.0, 0.5, R0, law.sigma_total, Q0, law=law)
    off = law_price(S0, 110.0, 1.0, R0, law.sigma_total, Q0, law=law)
    assert at.diagnostics["law_horizon_mismatch"] is False and "warnings" not in at.diagnostics
    assert off.diagnostics["law_horizon_mismatch"] is True and math.isfinite(off.price)
    assert any(w.startswith("law_horizon_mismatch") for w in off.diagnostics["warnings"])
    assert_close(off.diagnostics["horizon"], 0.5, rtol=1e-15)


# --------------------------------------------------------------------------------------------------- #
# degenerate cells, shapes, NaN
# --------------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("law", [Normal(), Laplace(), TruncatedStudentT(nu=3.0)], ids=lambda x: x.name)
def test_degenerate_cells_follow_the_lognormal_policy(law):
    """σ = 0 → DF(F − K)⁺; T = 0 → the payoff; S = 0 → the limits (``greeks.bsm``); Dirac Γ NaN plus a
    warning (R2); the one-sided kink vega scales by E|Z|·√(π/2)."""
    S = np.array([100.0, 100.0, 100.0, 0.0, 100.0, 100.0])
    K = np.array([90.0, 120.0, 100.0, 100.0, 100.0, 95.0])
    T = np.array([0.5, 0.5, 0.0, 0.5, 0.0, 0.0])
    sig = np.array([0.0, 0.0, 0.2, 0.2, 0.2, 0.2])
    for right in ("call", "put"):
        res = law_price(S, K, T, R0, sig, Q0, right, law=law, greeks=True)
        ref = bsm.price(S, K, T, R0, sig, Q0, right, greeks=True)
        assert_close(res.price, ref.price, rtol=1e-15, atol=1e-15, label=f"{right} price")
        for f in ("delta", "theta", "rho", "epsilon"):
            _close_nan(getattr(res.greeks, f), getattr(ref.greeks, f), label=f)
        assert list(res.diagnostics["code"]) == ["degenerate"] * 6 and res.diagnostics["n_degenerate"] == 6
        assert np.isnan(res.greeks.gamma[2])                      # T = 0 at S = K: Dirac (R2)
        assert any("NaN" in w or "Dirac" in w for w in res.diagnostics["warnings"])
    kink = law_price(100.0, 100.0 * math.exp(0.02 * 0.5), 0.5, 0.03, 0.0, 0.01, law=law, greeks=True)
    bs_k = bsm.price(100.0, 100.0 * math.exp(0.02 * 0.5), 0.5, 0.03, 0.0, 0.01, greeks=True)
    assert_close(kink.greeks.vega, bs_k.greeks.vega * law.mean_abs() * math.sqrt(0.5 * math.pi), rtol=1e-14,
                 label="one-sided kink vega DF F sqrt(T) E|Z|/2")


def test_r1_shapes_and_broadcasting():
    law = Laplace()
    out = law_price(S0, 110.0, T0, R0, SIG0, Q0, law=law)
    assert type(out.price) is float
    one = law_price(S0, [110.0], T0, R0, SIG0, Q0, law=law, greeks=True)
    assert one.price.shape == (1,) and one.greeks.delta.shape == (1,) and one.greeks.extras["rho_b"].shape == (1,)
    grid = law_price(S0, np.array([[90.0], [110.0]]), np.array([0.25, 0.5, 1.0]), R0, SIG0, Q0,
                     np.array(["call", "put", "call"]), law=Normal(), greeks=True)
    assert grid.price.shape == (2, 3) and grid.greeks.vega.shape == (2, 3) and grid.diagnostics["s"].shape == (2, 3)
    for i, K in enumerate((90.0, 110.0)):
        for j, (T, right) in enumerate(zip((0.25, 0.5, 1.0), ("call", "put", "call"))):
            ref = bsm.price(S0, K, T, R0, SIG0, Q0, right).price
            _close_scaled(grid.price[i, j], ref, K, 1e-12)
    assert law_price(S0, np.empty((0,)), T0, R0, SIG0, Q0, law=law).price.shape == (0,)


def test_nan_propagates_cell_by_cell():
    res = law_price([100.0, np.nan, 100.0], [110.0, 110.0, np.nan], T0, R0, SIG0, Q0, law=TruncatedStudentT(nu=4.0),
                    greeks=True)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1:]).all()
    assert list(res.diagnostics["code"]) == ["ok", "nan_input", "nan_input"]
    assert np.isnan(res.greeks.delta[1:]).all() and np.isfinite(res.greeks.theta[0])
    assert math.isnan(law_price(S0, 110.0, T0, R0, math.nan, Q0, law=Normal()).price)


def test_deep_strikes_stay_finite_for_every_law():
    """No ``tail_bound_exceeded`` on a wide strike ladder (K/F from 0.01 to 20): the strike-relative limits
    keep the analytic tail bound below tail_rel × the OTM price."""
    K = np.geomspace(1.0, 2000.0, 120)
    for law in (Normal(), Laplace(), TruncatedStudentT(nu=2.05), PoissonNormalMixture.from_merton(*MERTON)):
        for method in ("auto", "quad"):
            res = law_price(S0, K, T0, R0, SIG0, Q0, law=law, method=method)
            assert np.isfinite(res.price).all(), (law.name, method)
            assert res.diagnostics["n_tail_bound_exceeded"] == 0


# --------------------------------------------------------------------------------------------------- #
# [X] wrappers
# --------------------------------------------------------------------------------------------------- #
def test_wiring_price_european_delegates_to_law_price():
    """Wiring (contract §4.4 ``price_european`` row): the object wrapper equals ``law_price`` (rtol 1e-15)."""
    law = TruncatedStudentT(nu=4.0)
    opt = Option("put", 95.0, 0.5)
    mkt = Market(100.0, 0.03, div_yield=0.01, sigma=0.2)
    got = price_european(law, opt, mkt, greeks=True)
    ref = law_price(100.0, 95.0, 0.5, 0.03, 0.2, 0.01, "put", law=law, greeks=True)
    assert_close(got.price, ref.price, rtol=1e-15)
    assert_close(got.greeks.delta, ref.greeks.delta, rtol=1e-15)
    assert got.measure == ref.measure and got.model_id == ref.model_id
    with pytest.raises(ValueError, match="style"):
        price_european(law, Option("put", 95.0, 0.5, "american"), mkt)
    with pytest.raises(ValueError, match="sigma"):
        price_european(law, opt, Market(100.0, 0.03, div_yield=0.01))


def _book(n_bs=0):
    from dlab.exposure.book import Book
    ids = ["L1", "L2", "L3"] + (["BS"] if n_bs else [])
    return Book.from_arrays(position_id=ids, instrument_id=[f"I-{i}" for i in ids], underlying_id="U",
                            quantity=[1.0, -2.0, 3.0] + ([1.0] if n_bs else []), as_of="2026-11-20T21:00:00Z",
                            kind=["option"] * len(ids), right=["call", "put", "call"] + (["put"] if n_bs else []),
                            strike=[90.0, 100.0, 115.0] + ([100.0] if n_bs else []),
                            expiry=[0.5, 0.5, 0.25] + ([0.5] if n_bs else []), style=["european"] * len(ids))


def test_wiring_law_pricer_spec_through_exposure():
    """[X] ``exposure.price_positions`` through ``law_pricer_spec(Laplace(), sigma=.2)`` on a 3-row Book equals
    ``law_price`` per row (rtol 1e-12; wiring); the spec declares vol_basis "model:law:laplace:sigma" and
    params["sigma"]."""
    from dlab.exposure.pricing import PricingPolicy, price_positions

    spec = law_pricer_spec(Laplace(), sigma=0.2)
    assert spec.vol_basis == "model:law:laplace:sigma" and spec.params["sigma"] == 0.2
    assert spec.measure == "Q-model:law:laplace" and spec.model_id == "law:laplace" and spec.vega_kind == "sigma"
    book = _book()
    pol = PricingPolicy(european=spec)
    tau = np.array([0.5, 0.5, 0.25])
    bp = price_positions(book, S=100.0, tau=tau, r=0.03, sigma=np.nan, q=0.01, policy=pol, greeks=True)
    ref = law_price(100.0, [90.0, 100.0, 115.0], tau, 0.03, 0.2, 0.01, ["call", "put", "call"], law=Laplace(),
                    greeks=True)
    assert_close(bp.value, ref.price, rtol=1e-12, label="values")
    assert_close(bp.greeks.delta, ref.greeks.delta, rtol=1e-6, label="numerical delta through the callable")
    assert list(bp.measure) == ["Q-model:law:laplace"] * 3
    assert list(bp.vol_basis) == ["model:law:laplace:sigma"] * 3


def test_law_rows_never_sum_with_bs_iv_rows():
    """L11: ``aggregate(..., on_mixed_vol="raise")`` over a Book mixing a law-priced row with a BS ``bs_iv`` row
    raises for the σ-derivatives (vega, vanna, volga, veta at order 2)."""
    from dlab.exposure.aggregation import aggregate
    from dlab.exposure.pricing import PricerSpec, PricingPolicy, price_positions

    book = _book(n_bs=1)
    spec = law_pricer_spec(Laplace(), sigma=0.2)
    pol = PricingPolicy(european=PricerSpec("black_scholes"), by_position={i: spec for i in ("L1", "L2", "L3")})
    tau = np.array([0.5, 0.5, 0.25, 0.5])
    sigma = np.array([np.nan, np.nan, np.nan, 0.2])
    bp = price_positions(book, S=100.0, tau=tau, r=0.03, sigma=sigma, q=0.01, policy=pol, greeks=True, order=2)
    with pytest.raises(ValueError) as exc:
        aggregate(book, bp.greeks, spot=100.0, measure=bp.measure, vega_kind=bp.vega_kind,
                  vol_basis=bp.vol_basis, on_mixed_vol="raise")
    msg = str(exc.value)
    assert "bs_iv" in msg and "model:law:laplace:sigma" in msg
    ok = aggregate(book, bp.greeks, spot=100.0, measure=bp.measure, vega_kind=bp.vega_kind,
                   vol_basis=bp.vol_basis, on_mixed_vol="nan")
    for f in ("vega", "vanna", "volga", "veta"):
        assert np.isnan(ok.table("book").raw_net[f][0]), f
    assert np.isfinite(ok.table("book").raw_net["delta"][0])
