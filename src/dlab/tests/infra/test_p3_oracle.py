"""Self-test of the Phase 3 golden oracle ``dlab.tests._p3_oracle`` (contract §0.5, wave 0 / gate G0).

The oracle is the source of every "independent closed form" golden in Phase 3, so it is validated
here without reference to the code it will judge:

1. against central finite differences of its own price (Richardson-extrapolated, error O(h^4)) for
   every first-order Greek, and of its own lower-order Greeks for the second- and third-order ones
   (the chain is anchored at the price: each link is itself FD-checked), plus direct price
   second differences and a mixed (S, sigma) difference at looser tolerance;
2. against the independent erfc oracle ``tests/greeks/_bsm_oracle.py`` (price, delta, gamma, vega);
3. against model-free identities: put-call parity (value, delta, theta, rho, epsilon), the BSM PDE,
   nu/Gamma = S^2 sigma tau, rho_b = rho + epsilon = -tau V (ERRATA GV-02), and the exact
   theta_tt = r Theta - b S Charm - 1/2 sigma^2 S^2 Color obtained by differentiating the PDE in tau;
4. against printed benchmarks (Hull 49/50/20wk, ERRATA GP claim M11) and the sign counterexamples of
   contract §11;
5. a convention cross-check against dlab.greeks.bsm (order 3) — not a golden for dlab, but proof
   that the oracle and dlab use the same raw-calculus conventions (theta, charm, veta, color are
   d/dt per calendar year; vega per 1.00 sigma);
6. independence: the oracle imports only numpy / scipy / stdlib (never dlab).

Sources: Phase 3 interface contract §0.5, §12.4 (golden-value rule); IMPLEMENTATION_PLAN §5 (T1
tolerances); ERRATA GV-02, GP-01 (abs + rel near vanna / volga zeros), GP-10/GP-15 (central tau
differences), GV-19 (Richardson for higher orders).
"""
from __future__ import annotations

import ast
import itertools
import pathlib
import warnings

import numpy as np
import pytest

from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close
from dlab.tests.greeks import _bsm_oracle as E
from dlab.tests.greeks._bsm_oracle import fd1, fd2

# (S, K, T, r, sigma, q, right). Chosen away from d1 = 0 / d2 = 0 where possible; the tolerances
# below are abs + rel anyway (GP-01), with the absolute part scaled to each Greek's natural size.
POINTS = [
    (100.0, 100.0, 0.25, 0.05, 0.20, 0.02, "call"),
    (100.0, 95.0, 0.5, 0.05, 0.22, 0.02, "put"),
    (400.0, 420.0, 0.25, 0.05, 0.25, 0.0, "call"),
    (49.0, 50.0, 20.0 / 52.0, 0.05, 0.20, 0.0, "call"),
    (100.0, 110.0, 1.0, 0.05, 0.20, 0.02, "put"),
    (150.0, 100.0, 1.0, 0.01, 0.20, 0.08, "call"),
    (50.0, 100.0, 1.0, 0.05, 0.20, 0.0, "put"),
    (100.0, 105.0, 0.138793726912051, -0.01, 0.540370243444252, 0.03, "call"),
    (100.0, 90.0, 2.0, 0.03, 0.35, 0.01, "put"),
    (100.0, 102.0, 5.0 / 365.0, 0.05, 0.30, 0.0, "put"),
    (100.0, 95.0, 0.5, 0.05, 0.30, 0.02, "call"),
    (100.0, 100.0, 0.25, 0.0, 0.20, 0.0, "put"),
]
IDS = [f"{p[6]}-S{p[0]:g}-K{p[1]:g}-T{p[2]:.4g}" for p in POINTS]


def _scales(S, K, T, r, sigma, q):
    """Natural magnitudes used for the absolute part of the tolerances."""
    srt = sigma * np.sqrt(T)
    g = 1.0 / (S * srt)  # gamma scale
    return {
        "value": S, "delta": 1.0, "gamma": g, "vega": S * np.sqrt(T), "theta": S * sigma / np.sqrt(T),
        "rho": K * T, "epsilon": S * T, "rho_b": S * T, "vanna": np.sqrt(T) / sigma,
        "volga": S * np.sqrt(T) / sigma, "charm": 1.0 / T, "veta": S / np.sqrt(T),
        "speed": g / (S * srt), "zomma": g / sigma, "color": g / T, "ultima": S * np.sqrt(T) / sigma**2,
        "theta_tt": S * sigma / T**1.5,
    }


def _bind(S, K, T, r, sigma, q, right):
    """Partial applications of the oracle in each variable (for the FD helpers)."""
    def f(fn, var):
        args = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q)

        def g(x):
            a = dict(args)
            a[var] = x
            return fn(a["S"], a["K"], a["T"], a["r"], a["sigma"], a["q"], right)
        return g
    return f


# --------------------------------------------------------------------------------------------- #
# 1. finite differences of the oracle itself
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("pt", POINTS, ids=IDS)
def test_first_order_greeks_match_fd_of_price(pt):
    S, K, T, r, sigma, q, right = pt
    f = _bind(*pt)
    sc = _scales(S, K, T, r, sigma, q)
    hS, hs, hT, hr = 1e-3 * S, 1e-3 * sigma, 1e-3 * T, 1e-3
    checks = {
        "delta": (O.delta(*pt), fd1(f(O.price, "S"), S, hS)),
        "vega": (O.vega(*pt), fd1(f(O.price, "sigma"), sigma, hs)),
        "theta": (O.theta(*pt), -fd1(f(O.price, "T"), T, hT)),
        "rho": (O.rho(*pt), fd1(f(O.price, "r"), r, hr)),
        "epsilon": (O.epsilon(*pt), fd1(f(O.price, "q"), q, hr)),
    }
    for name, (got, ref) in checks.items():
        assert_close(got, ref, rtol=1e-8, atol=1e-10 * sc[name], label=name)
    # rho_b: dV/dr with b = r - q fixed, i.e. r and q moved together
    ref_b = fd1(lambda h: O.price(S, K, T, r + h, sigma, q + h, right), 0.0, hr)
    assert_close(O.rho_b(*pt), ref_b, rtol=1e-8, atol=1e-10 * sc["rho_b"], label="rho_b")


@pytest.mark.parametrize("pt", POINTS, ids=IDS)
def test_higher_order_greeks_match_fd_of_lower_greeks(pt):
    S, K, T, r, sigma, q, right = pt
    f = _bind(*pt)
    sc = _scales(S, K, T, r, sigma, q)
    hS, hs, hT = 1e-3 * S, 1e-3 * sigma, 1e-3 * T
    checks = {
        "gamma": (O.gamma(*pt), fd1(f(O.delta, "S"), S, hS)),
        "speed": (O.speed(*pt), fd1(f(O.gamma, "S"), S, hS)),
        "vanna": (O.vanna(*pt), fd1(f(O.delta, "sigma"), sigma, hs)),
        "vanna_via_vega": (O.vanna(*pt), fd1(f(O.vega, "S"), S, hS)),
        "volga": (O.volga(*pt), fd1(f(O.vega, "sigma"), sigma, hs)),
        "ultima": (O.ultima(*pt), fd1(f(O.volga, "sigma"), sigma, hs)),
        "zomma": (O.zomma(*pt), fd1(f(O.gamma, "sigma"), sigma, hs)),
        "zomma_via_vanna": (O.zomma(*pt), fd1(f(O.vanna, "S"), S, hS)),
        "charm": (O.charm(*pt), -fd1(f(O.delta, "T"), T, hT)),
        "charm_via_theta": (O.charm(*pt), fd1(f(O.theta, "S"), S, hS)),
        "veta": (O.veta(*pt), -fd1(f(O.vega, "T"), T, hT)),
        "veta_via_theta": (O.veta(*pt), fd1(f(O.theta, "sigma"), sigma, hs)),
        "color": (O.color(*pt), -fd1(f(O.gamma, "T"), T, hT)),
        "color_via_charm": (O.color(*pt), fd1(f(O.charm, "S"), S, hS)),
        "theta_tt": (O.theta_tt(*pt), -fd1(f(O.theta, "T"), T, hT)),
    }
    for name, (got, ref) in checks.items():
        key = name.split("_via_")[0]
        assert_close(got, ref, rtol=1e-7, atol=1e-9 * sc[key], label=name)


@pytest.mark.parametrize("pt", POINTS, ids=IDS)
def test_second_order_greeks_match_direct_price_differences(pt):
    """Anchor without the chain: second derivatives straight from the price.

    Steps are 1% of each variable's natural scale (S sigma sqrt(tau), sigma, tau); the measured
    worst error over POINTS was 3.9e-9 of (|g| + scale) when this test was written (wave 0), so the
    tolerance below has a ~5x margin.
    """
    S, K, T, r, sigma, q, right = pt
    f = _bind(*pt)
    sc = _scales(S, K, T, r, sigma, q)
    hS, hs, hT = 1e-2 * S * sigma * np.sqrt(T), 1e-2 * sigma, 1e-2 * T
    tol = dict(rtol=1e-7)
    assert_close(O.gamma(*pt), fd2(f(O.price, "S"), S, hS), atol=2e-8 * sc["gamma"], **tol, label="gamma")
    assert_close(O.volga(*pt), fd2(f(O.price, "sigma"), sigma, hs), atol=2e-8 * sc["volga"], **tol,
                 label="volga")
    assert_close(O.theta_tt(*pt), fd2(f(O.price, "T"), T, hT), atol=2e-8 * sc["theta_tt"], **tol,
                 label="theta_tt")

    # mixed (S, sigma) central difference with Richardson extrapolation
    def mixed(h, k):
        p = lambda s, v: O.price(s, K, T, r, v, q, right)  # noqa: E731
        num = p(S + h, sigma + k) - p(S + h, sigma - k) - p(S - h, sigma + k) + p(S - h, sigma - k)
        return num / (4 * h * k)
    ref = (4.0 * mixed(hS / 2, hs / 2) - mixed(hS, hs)) / 3.0
    assert_close(O.vanna(*pt), ref, atol=2e-8 * sc["vanna"], **tol, label="vanna (mixed)")


# --------------------------------------------------------------------------------------------- #
# 2. agreement with the independent erfc oracle
# --------------------------------------------------------------------------------------------- #
def test_matches_bsm_erfc_oracle_on_a_grid():
    S = np.array([50.0, 80.0, 95.0, 100.0, 105.0, 120.0, 200.0])[:, None, None, None]
    T = np.array([1.0 / 365.0, 0.1, 0.5, 2.0])[None, :, None, None]
    sig = np.array([0.05, 0.2, 0.6])[None, None, :, None]
    right = np.array(["call", "put"])[None, None, None, :]
    K, r, q = 100.0, 0.04, 0.015
    for name, mine, ref in (
        ("price", O.price, E.price), ("delta", O.delta, E.delta),
        ("gamma", O.gamma, E.gamma), ("vega", O.vega, E.vega),
    ):
        got = np.asarray(mine(S, K, T, r, sig, q, right))
        exp = np.asarray(ref(S, K, T, r, sig, q, right))
        exp = np.broadcast_to(exp, got.shape)
        scale = {"price": 100.0, "delta": 1.0, "gamma": 1.0, "vega": 100.0}[name]
        assert_close(got, exp, rtol=1e-12, atol=1e-14 * scale, label=name)


# --------------------------------------------------------------------------------------------- #
# 3. identities
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("pt", POINTS, ids=IDS)
def test_put_call_identities(pt):
    S, K, T, r, sigma, q, _ = pt
    c = O.greeks(S, K, T, r, sigma, q, "call")
    p = O.greeks(S, K, T, r, sigma, q, "put")
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    tol = dict(rtol=1e-13, atol=1e-13 * (S + K * max(T, 1.0)))  # GP-17 scaling
    assert_close(c["value"] - p["value"], S * dq - K * dr, **tol, label="parity")
    assert_close(c["delta"] - p["delta"], dq, rtol=1e-13, atol=1e-15, label="delta parity")
    assert_close(c["theta"] - p["theta"], q * S * dq - r * K * dr, **tol, label="theta parity")
    assert_close(c["rho"] - p["rho"], K * T * dr, **tol, label="rho parity")
    assert_close(c["epsilon"] - p["epsilon"], -S * T * dq, **tol, label="epsilon parity")
    for name in ("gamma", "vega", "vanna", "volga", "veta", "speed", "zomma", "color", "ultima"):
        assert_close(c[name], p[name], rtol=1e-12, atol=1e-15 * abs(_scales(S, K, T, r, sigma, q)[name]),
                     label=f"{name} call == put")
    assert_close(c["charm"] - p["charm"], q * dq, rtol=1e-12, atol=1e-14, label="charm parity")


@pytest.mark.parametrize("pt", POINTS, ids=IDS)
def test_pde_and_ratio_identities(pt):
    S, K, T, r, sigma, q, right = pt
    g = O.greeks(*pt)
    b = r - q
    pde = g["theta"] + b * S * g["delta"] + 0.5 * sigma**2 * S**2 * g["gamma"] - r * g["value"]
    assert abs(pde) <= 1e-12 * max(abs(g["value"]), 1e-8 * S) + 1e-13 * S  # GP-18 denominator
    assert_close(g["vega"] / g["gamma"], S**2 * sigma * T, rtol=1e-13, label="nu/Gamma")
    assert_close(g["rho_b"], g["rho"] + g["epsilon"], rtol=1e-12, atol=1e-13 * S * T, label="rho_b")
    assert_close(g["rho_b"], -T * g["value"], rtol=1e-12, atol=1e-13 * S * T, label="rho_b = -tau V")
    # theta_tt (central tau difference) vs the exact PDE-derived closed form
    exact = r * g["theta"] - b * S * g["charm"] - 0.5 * sigma**2 * S**2 * g["color"]
    sc = _scales(S, K, T, r, sigma, q)["theta_tt"]
    assert_close(g["theta_tt"], exact, rtol=1e-7, atol=1e-9 * sc, label="theta_tt vs PDE")
    assert_close(O.theta_tt_pde(*pt), exact, rtol=1e-14, atol=1e-15 * sc, label="theta_tt_pde")


def test_greeks_dict_is_consistent_with_single_functions():
    pt = POINTS[1]
    g = O.greeks(*pt)
    assert set(g) == {"value", *O.GREEK_NAMES, "rho_b", "theta_tt"}
    for name in O.GREEK_NAMES:
        assert_close(g[name], getattr(O, name)(*pt), rtol=1e-15, atol=1e-300, label=name)
    assert_close(g["value"], O.price(*pt), rtol=1e-15, label="value")


# --------------------------------------------------------------------------------------------- #
# 4. printed benchmarks
# --------------------------------------------------------------------------------------------- #
def test_hull_benchmark_printed_digits():
    """ERRATA GP claim M11 (Hull): S=49, K=50, r=.05, sigma=.2, tau=20/52 (q = 0)."""
    pt = (49.0, 50.0, 20.0 / 52.0, 0.05, 0.20, 0.0, "call")
    g = O.greeks(*pt)
    for name, printed, half_ulp in (("value", 2.4005, 5e-5), ("delta", 0.5216, 5e-5),
                                    ("gamma", 0.06554, 5e-6), ("vega", 12.105, 5e-4),
                                    ("theta", -4.3053, 5e-5), ("rho", 8.9070, 5e-5)):
        assert_close(g[name], printed, atol=half_ulp, label=name)


def test_contract_sign_counterexamples_and_typical_atm():
    """Contract §11 F3 cells (independently stated there; rtol 1e-6)."""
    assert_close(O.theta(150.0, 100.0, 1.0, 0.01, 0.2, 0.08, "call"), 8.587432, rtol=1e-6)
    assert_close(O.theta(50.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put"), 4.738419, rtol=1e-6)
    pt = (100.0, 100.0, 0.25, 0.05, 0.2, 0.0, "call")
    assert_close([O.delta(*pt), O.gamma(*pt), O.vega(*pt), O.theta(*pt)],
                 [0.569460, 0.039288, 19.644000, -10.474151], rtol=1e-5)


def test_contract_book_a_and_gp03_values():
    """Values quoted in contract §2 (Book A) and §8 (GP-03), produced there by a separate scipy oracle."""
    assert_close(O.price(100.0, 100.0, 0.5, 0.05, 0.20, 0.02, "call"), 6.307635154954198, rtol=1e-13)
    assert_close(O.delta(100.0, 100.0, 0.5, 0.05, 0.20, 0.02, "call"), 0.5644849344925215, rtol=1e-13)
    assert_close(O.price(100.0, 95.0, 0.5, 0.05, 0.22, 0.02, "put"), 3.2961583878719267, rtol=1e-13)
    assert_close(O.delta(100.0, 95.0, 0.5, 0.05, 0.22, 0.02, "put"), -0.30409862660233183, rtol=1e-13)
    g = O.greeks(100.0, 95.0, 0.5, 0.05, 0.25, 0.02, "call")
    assert_close([g["value"], g["delta"], g["gamma"], g["theta"]],
                 [10.392429683992, 0.671710306722, 0.020068367113, -7.766874158757], rtol=1e-11)


# --------------------------------------------------------------------------------------------- #
# 5. convention cross-check against dlab.greeks.bsm (order 3)
# --------------------------------------------------------------------------------------------- #
def test_conventions_agree_with_dlab_bsm():
    from dlab.greeks import bsm

    for pt in POINTS:
        S, K, T, r, sigma, q, right = pt
        gv = bsm.greeks(S, K, T, r, sigma, q, right, order=3)
        g = O.greeks(*pt)
        sc = _scales(S, K, T, r, sigma, q)
        for name in O.GREEK_NAMES:
            assert_close(getattr(gv, name), g[name], rtol=1e-10, atol=1e-12 * sc[name],
                         label=f"{name} at {pt}")
        assert_close(gv.extras["rho_b"], g["rho_b"], rtol=1e-10, atol=1e-12 * sc["rho_b"], label="rho_b")
        assert_close(bsm.price(S, K, T, r, sigma, q, right).price, g["value"], rtol=1e-12,
                     atol=1e-14 * S, label="price")


# --------------------------------------------------------------------------------------------- #
# limits, shapes, validation, implied vol
# --------------------------------------------------------------------------------------------- #
def test_degenerate_cells_price_limits_and_nan_greeks():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # sigma = 0, tau > 0: discounted forward intrinsic
        assert_close(O.price(99.5, 100.0, 1.0, 0.05, 0.0, 0.0, "call"),
                     99.5 - 100.0 * np.exp(-0.05), rtol=1e-15)
        assert O.price(110.0, 100.0, 1.0, 0.05, 0.0, 0.0, "put") == 0.0
        # tau = 0: payoff
        assert_close(O.price(105.0, 100.0, 0.0, 0.05, 0.2, 0.0, "call"), 5.0, rtol=1e-15)
        assert_close(O.price(95.0, 100.0, 0.0, 0.05, 0.2, 0.0, "put"), 5.0, rtol=1e-15)
        # S = 0
        assert O.price(0.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call") == 0.0
        assert_close(O.price(0.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put"), 100.0 * np.exp(-0.05), rtol=1e-15)
        # Greeks are defined on the regular domain only
        for name in (*O.GREEK_NAMES, "rho_b", "theta_tt"):
            v = O.greeks(100.0, 100.0, 0.0, 0.05, 0.2, 0.0, "call")[name]
            assert np.isnan(v), name
            v = O.greeks(100.0, 100.0, 1.0, 0.05, 0.0, 0.0, "call")[name]
            assert np.isnan(v), name
        assert np.isnan(O.price(np.nan, 100.0, 1.0, 0.05, 0.2))


def test_shapes_scalars_and_broadcast():
    v = O.price(100.0, 100.0, 0.25, 0.05, 0.2, 0.0, "call")
    assert type(v) is float
    g = O.greeks(100.0, 100.0, 0.25, 0.05, 0.2, 0.0, "call")
    assert all(type(x) is float for x in g.values())
    rights = np.array(["call", "put", "call"])
    a = O.price(np.array([90.0, 100.0, 110.0]), 100.0, 0.25, 0.05, 0.2, 0.0, rights)
    assert isinstance(a, np.ndarray) and a.shape == (3,)
    assert_close(a[1], O.price(100.0, 100.0, 0.25, 0.05, 0.2, 0.0, "put"), rtol=1e-15)
    one = O.delta(np.array([100.0]), 100.0, 0.25, 0.05, 0.2)
    assert isinstance(one, np.ndarray) and one.shape == (1,)


@pytest.mark.parametrize("kw", [
    dict(right="c"), dict(S=-1.0), dict(K=0.0), dict(T=-0.1), dict(sigma=-0.2), dict(S=np.inf),
    dict(r=np.inf),
])
def test_invalid_inputs_raise(kw):
    args = dict(S=100.0, K=100.0, T=0.25, r=0.05, sigma=0.2, q=0.0, right="call")
    args.update(kw)
    with pytest.raises(ValueError):
        O.price(**args)


def test_implied_vol_round_trip_and_bounds():
    rng = np.random.default_rng(7)
    S = 100.0
    K = S * np.exp(rng.uniform(-0.3, 0.3, 40))
    T = rng.uniform(5 / 365, 2.0, 40)
    sig = rng.uniform(0.08, 0.6, 40)
    right = np.where(rng.random(40) < 0.5, "call", "put")
    r, q = 0.03, 0.01
    px = O.price(S, K, T, r, sig, q, right)
    iv = O.implied_vol(px, S, K, T, r, q, right)
    assert_close(iv, sig, rtol=1e-10, label="iv round trip")
    # on the sigma = 0 bound -> exactly 0; below it or above the upper bound -> NaN
    lb = O.price(S, 90.0, 1.0, r, 0.0, q, "call")
    assert O.implied_vol(lb, S, 90.0, 1.0, r, q, "call") == 0.0
    assert np.isnan(O.implied_vol(lb - 1e-3, S, 90.0, 1.0, r, q, "call"))
    assert np.isnan(O.implied_vol(S, S, 90.0, 1.0, r, q, "call"))
    assert type(O.implied_vol(px[0], S, K[0], T[0], r, q, right[0])) is float


# --------------------------------------------------------------------------------------------- #
# 6. independence
# --------------------------------------------------------------------------------------------- #
def test_oracle_never_imports_dlab():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"__future__", "math", "numpy", "scipy", "typing"}, mods


def test_fd_helpers_reach_their_order():
    """Sanity of the Richardson helper used above: error falls ~h^4 on the oracle delta."""
    pt = POINTS[0]
    f = _bind(*pt)(O.price, "S")
    exact = O.delta(*pt)
    errs = [abs(fd1(f, 100.0, h) - exact) for h in (8.0, 4.0, 2.0)]
    ratios = [a / b for a, b in itertools.pairwise(errs)]
    assert all(10.0 < x < 22.0 for x in ratios), ratios
