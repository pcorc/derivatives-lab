"""Self-test of the Phase 6 greeks / ladder oracle ``dlab.tests._p6_oracle.greeks_ladder``
(contract §1.4, sub-gate G0-greeks).

The oracle is the golden source of B8 (``greeks.surfaces`` / ``greeks.shadow``) and B9
(``structures.ladder``), so it is validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the earlier test oracles would
   be allowed, none is used); its BSM agrees with the separately written ``_p3_oracle`` (all 14
   Greeks and rho_b, a different algebra for the time Greeks) and ``_p4_oracle`` (price, first-order
   Greeks, the mock skew, the Ticket-A plug and package);
2. calculus: every Greek is the central difference of the next lower one (third order included), and
   rho_b = rho + epsilon (GV-02); the sigma -> 0 and tau -> 0 limits (GV-18); the IV inversion; the
   cancellation-free OTM quadrature;
3. the contract §1.4 table row of this domain (own PCHIP vs ``scipy.interpolate.PchipInterpolator``
   on the 5% ladder, rtol 1e-12) plus PCHIP edge rules, the exactness of the interval extrema, and the
   behaviours behind §9.3 / §10.4: tau_min and the clamp (GS2), the Helvia grid and the GV-03 / GV-08 /
   GV-17 rates, shadow Greeks as total derivatives (GV-05), the trailing beta (point in time, matrix
   OLS cross-check, noisy recovery within 4 SE on independent seeds), the lambda-form node battery
   (ME-11; it reproduces the Phase 5 ``check_chain`` magnitudes measured at G0), the interpolant
   report and its precedence (QL3; G16, G17, G17b, the DO-28 co-breach scan), the plug solve and its
   bracket rules (QL6), sticky-strike prices, and the deep-put bounds with their parity cancellation;
4. the golden index: every acceptance row of this domain is present with a provenance label, its
   ERRATA ids exist in specs/ERRATA.md, and every stored value is recomputed from the oracle's
   functions (rtol 1e-11 for closed forms; extremum values rtol 1e-9 and locations at their search
   tolerance). The contract's printed digits are documentation (S15): compared at their printed
   precision only.

Measured runtime: the whole file (214 tests) 2.6 s on numpy 2.5.5 / scipy 1.18.1 and 1.6 s on numpy
1.26.4 / scipy 1.11.4; the slowest test 0.36 s (the recomputation). A mutation run of 30 oracle defects
(scratchpad g0greeks/mutants.py) kills 29; the survivor (">=" for ">" in the sigma -> 0 ITM test) is
equivalent, because g = 0 is the masked forward kink.

Sources: Phase 6 interface contract §1.4, §9.3, §10.4, Appendix A, Appendix B; ERRATA GV-02, GV-03,
GV-05, GV-08, GV-17, GV-18, DO-20, DO-22, DO-26, DO-28, ME-11, ME-13.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys
from collections.abc import Mapping
from decimal import Decimal

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from dlab.tests import _p3_oracle as P3
from dlab.tests import _p4_oracle as P4
from dlab.tests._helpers import assert_close, independent_seeds, loglog_slope
from dlab.tests._p6_oracle import greeks_ladder as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
M = O.MOCK
S0, L, R, Q, T1 = M["spot"], M["level"], M["r"], M["q"], M["T"]
EPS = np.finfo(float).eps
MKT = {"S": S0, "r": R, "q": Q, "T": T1}
DF1 = math.exp(-R * T1)
TAU_MIN = O.tau_min_years(1.0)
GREEKS14 = ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm", "veta",
            "speed", "zomma", "color", "ultima")


def _ladder(lo, step, hi=1.5):
    return O.ladder_nodes(lo, hi, step)


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests._p3_oracle", "dlab.tests._p4_oracle", "dlab.tests._p5_oracle",
                "dlab.tests.oracles.heston_lewis"}


def _imports(source: str) -> set[str]:
    """Imported module names; ``from dlab.x import y`` records dlab.x.y (so an oracle submodule is
    allowed and anything else under dlab is named); dynamic imports are recorded as such."""
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            if node.level == 0 and mod.split(".")[0] == "dlab":
                mods.update(f"{mod}.{a.name}" for a in node.names)
            else:
                mods.add(mod)
        elif isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("import_module", "__import__"):
                mods.add("<dynamic import>")
    return mods


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if name in ALLOWED_DLAB or top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_relative_and_dynamic_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.greeks import bsm\n"
           "from . import x\nimport dlab.models.binomial\nfrom dlab.tests import _p4_oracle\n"
           "import pandas\nimport importlib\nm = importlib.import_module('dlab.vol')\n")
    assert _bad_imports(src) == [".", "<dynamic import>", "dlab.greeks.bsm",
                                 "dlab.models.binomial", "pandas"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert not _bad_imports(src), f"greeks_ladder imports {_bad_imports(src)}"
    assert not any(n.startswith("dlab") for n in _imports(src))


# --------------------------------------------------------------------------------------------- #
# 2. BSM: two transcriptions, calculus identities, limits, inversion
# --------------------------------------------------------------------------------------------- #
def _bsm_grid():
    S, T, sig, rq = np.meshgrid([60.0, 95.0, 100.0, 105.0, 150.0], [0.01, 0.25, 2.0],
                                [0.05, 0.2, 0.8], [0, 1, 2], indexing="ij")
    r = np.choose(rq, [0.05, -0.01, 0.03])
    q = np.choose(rq, [0.0, 0.03, 0.03])
    return S.ravel(), 100.0, T.ravel(), r.ravel(), sig.ravel(), q.ravel()


@pytest.mark.parametrize("right", ["call", "put"])
def test_bs_greeks_match_p3_oracle_on_a_grid(right):
    S, K, T, r, sig, q = _bsm_grid()
    mine = O.bs_greeks(S, K, T, r, sig, q, right)
    ref = P3.greeks(S, K, T, r, sig, q, right)
    assert_close(O.bs(S, K, T, r, sig, q, right), ref["value"], rtol=1e-12, atol=1e-12,
                 label="price")
    assert_close(mine["price"], ref["value"], rtol=1e-12, atol=1e-12, label="price (greeks)")
    for key in (*GREEKS14, "rho_b"):
        scale = max(1.0, float(np.max(np.abs(ref[key]))))
        assert_close(mine[key], ref[key], rtol=1e-11, atol=1e-12 * scale, label=key)


@pytest.mark.parametrize("cp", [1, -1])
@pytest.mark.parametrize("S,K,T,r,q,sig", [(745.38, 862.2231188134673, 1.0, 0.042, 0.0118, 0.15),
                                           (100.0, 80.0, 0.25, 0.05, 0.02, 0.3),
                                           (100.0, 120.0, 2.0, -0.01, 0.03, 0.6)])
def test_bs_matches_p4_oracle(S, K, T, r, q, sig, cp):
    right = "call" if cp == 1 else "put"
    ref = P4.bs_greeks(S, K, T, r, q, sig, cp)
    mine = O.bs_greeks(S, K, T, r, sig, q, right)
    assert_close(O.bs(S, K, T, r, sig, q, right), P4.bs(S, K, T, r, q, sig, cp), rtol=1e-13,
                 atol=1e-13, label="price")
    for key in ("price", "delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b", "d1", "d2"):
        assert_close(mine[key], ref[key], rtol=1e-12, atol=1e-14, label=key)


def _fd(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


@pytest.mark.parametrize("right", ["call", "put"])
def test_every_greek_is_the_derivative_of_the_lower_one(right):
    """Central differences of the oracle's own price / Greeks (independent of the Greek algebra)."""
    S, K, T, r, sig, q = 105.0, 100.0, 0.5, 0.03, 0.25, 0.01

    def at(**kw):
        a = {"S": S, "T": T, "r": r, "sig": sig, "q": q} | kw
        return O.bs_greeks(a["S"], K, a["T"], a["r"], a["sig"], a["q"], right)

    g = at()
    hS, hT, hs, hr = 1e-4 * S, 1e-5, 1e-5, 1e-5
    pairs = {
        "delta": _fd(lambda x: at(S=x)["price"], S, hS),
        "gamma": _fd(lambda x: at(S=x)["delta"], S, hS),
        "speed": _fd(lambda x: at(S=x)["gamma"], S, hS),
        "vega": _fd(lambda x: at(sig=x)["price"], sig, hs),
        "vanna": _fd(lambda x: at(sig=x)["delta"], sig, hs),
        "volga": _fd(lambda x: at(sig=x)["vega"], sig, hs),
        "zomma": _fd(lambda x: at(sig=x)["gamma"], sig, hs),
        "ultima": _fd(lambda x: at(sig=x)["volga"], sig, hs),
        "theta": -_fd(lambda x: at(T=x)["price"], T, hT),
        "charm": -_fd(lambda x: at(T=x)["delta"], T, hT),
        "veta": -_fd(lambda x: at(T=x)["vega"], T, hT),
        "color": -_fd(lambda x: at(T=x)["gamma"], T, hT),
        "rho": _fd(lambda x: at(r=x)["price"], r, hr),
        "epsilon": _fd(lambda x: at(q=x)["price"], q, hr),
        "rho_b": _fd(lambda x: at(r=x, q=q + (x - r))["price"], r, hr),
    }
    for key, fd in pairs.items():
        assert_close(g[key], fd, rtol=1e-6, atol=1e-9, label=key)
    assert_close(g["rho_b"], g["rho"] + g["epsilon"], rtol=1e-12, label="rho_b = rho + epsilon")


def test_degenerate_limits_and_the_forward_kink():
    K, T, r, q = 100.0, 0.5, 0.05, 0.02
    S = np.array([80.0, 95.0, 120.0])
    for right, w in (("call", 1.0), ("put", -1.0)):
        assert_close(O.bs(S, K, 0.0, r, 0.2, q, right), np.maximum(w * (S - K), 0.0), atol=1e-300,
                     label=f"payoff {right}")
        fwd = np.maximum(w * (S * math.exp(-q * T) - K * math.exp(-r * T)), 0.0)
        lim = O.sigma_zero_limits(S, K, T, r, q, right)
        itm = fwd > 0.0
        # the gap cancels two terms ~K (np.exp vs math.exp): 4 eps K = 8.9e-14, measured 2.8e-14; OTM is exactly 0
        for lab, price in ((f"sigma 0 {right}", O.bs(S, K, T, r, 0.0, q, right)), ("limit price", lim["price"])):
            assert_close(price[itm], fwd[itm], atol=4.0 * EPS * K, label=lab)
            assert_close(price[~itm], 0.0, atol=1e-300, label=f"{lab} OTM")
        tiny = O.bs_greeks(S, K, T, r, 1e-7, q, right)
        assert_close(lim["delta"], tiny["delta"], rtol=1e-15, atol=1e-300, label="limit delta")
        assert_close(lim["gamma"], tiny["gamma"], atol=1e-300, label="limit gamma")
    kink = O.forward_kink(K, T, r, q)
    assert_close(kink, K * math.exp(-(r - q) * T), rtol=1e-15, label="kink")
    at_kink = O.sigma_zero_limits(kink, K, T, r, q, "call")
    assert at_kink["kink"] is True
    assert math.isnan(at_kink["delta"]) and math.isnan(at_kink["gamma"])
    off = O.bs_greeks(np.array([100.0, 100.0, 0.0]), K, np.array([0.0, 0.5, 0.5]), r,
                      np.array([0.2, 0.0, 0.2]), q, "call")
    assert np.all(np.isnan(off["gamma"])) and np.all(np.isnan(off["charm"]))


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("K,sig", [(70.0, 0.45), (100.0, 0.2), (130.0, 0.12), (100.0, 2.5)])
def test_bs_iv_round_trip_and_bounds(K, sig, right):
    S, T, r, q = 100.0, 0.75, 0.04, 0.01
    assert_close(O.bs_iv(O.bs(S, K, T, r, sig, q, right), S, K, T, r, q, right), sig, rtol=1e-11,
                 label="round trip")
    bound = O.bs(S, K, T, r, 0.0, q, right)
    assert_close(O.bs_iv(bound, S, K, T, r, q, right), 0.0, atol=1e-300, label="at the bound")
    assert math.isnan(O.bs_iv(bound - 1e-6, S, K, T, r, q, right))
    assert math.isnan(O.bs_iv(1.0, S, K, 0.0, r, q, right))


@pytest.mark.parametrize("args", [(100.0, 80.0, 1.0, 0.05, 0.2, 0.02, "put"),
                                  (100.0, 130.0, 0.5, 0.03, 0.25, 0.01, "call"),
                                  (100.0, 100.0, 0.25, 0.05, 0.2, 0.02, "put"),
                                  (745.38, 149.076, 1.0, 0.042, 0.30431, 0.0118, "put")])
def test_otm_quadrature_matches_bs_where_bs_is_accurate(args):
    assert_close(O.bs_otm_quad(*args), O.bs(*args), rtol=1e-12, label=str(args))


def test_right_validation():
    with pytest.raises(ValueError):
        O.bs(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, "c")
    with pytest.raises(ValueError):
        O.bs(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, 2)
    assert_close(O.bs(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, -1), O.bs(100.0, 100.0, 1.0, 0.0, 0.2),
                 rtol=1e-15, label="put = call at F = K")


# --------------------------------------------------------------------------------------------- #
# 3. display transcription (greeks.units table)
# --------------------------------------------------------------------------------------------- #
FUTURES_KEYS = {"delta_futures", "gamma_futures_1pct", "vanna_futures", "charm_futures"}


def test_display_produces_every_units_key():
    g = O.bs_greeks(100.0, 100.0, 0.25, 0.05, 0.2, 0.02, "call")
    assert set(O.display(g, spot=100.0, units=1.0)) == set(O.DISPLAY_KEYS) - FUTURES_KEYS
    assert set(O.display(g, spot=100.0, units=1.0, futures_multiplier=50.0)) == set(O.DISPLAY_KEYS)
    assert len(O.DISPLAY_KEYS) == 22


def test_display_scaling_rules():
    g = O.bs_greeks(100.0, 105.0, 0.25, 0.05, 0.2, 0.02, "call")
    one = O.display(g, spot=101.0, units=1.0, futures_multiplier=50.0)
    big = O.display(g, spot=101.0, units=-1599.7, futures_multiplier=50.0)
    for k in one:
        assert_close(big[k], -1599.7 * one[k], rtol=1e-14, label=f"linear {k}")
    assert_close(one["cash_gamma_1pct"] / one["gamma_pnl_1pct"], 200.0, rtol=1e-14,
                 label="DO-22: cash gamma is 200x the P&L gamma")
    s252 = O.display(g, spot=101.0, units=1.0, time_basis=252.0)
    for k in ("theta", "charm", "veta", "color"):
        assert_close(s252[k] / one[k], 365.0 / 252.0, rtol=1e-14, label=f"time basis {k}")
    full = O.display(g, spot=101.0, units=1.0, vol_point=1.0)
    for k, power in (("vega", 1), ("vanna", 1), ("zomma", 1), ("volga", 2), ("ultima", 3)):
        assert_close(full[k] / one[k], 100.0**power, rtol=1e-12, label=f"vol point {k}")
    assert_close(one["delta_dollars"], g["delta"] * 101.0, rtol=1e-15, label="delta dollars")
    assert_close(one["vanna_futures"], g["vanna"] * 0.01 / 50.0, rtol=1e-15, label="vanna fut")
    assert_close(one["rho_b"], g["rho_b"] * 0.01, rtol=1e-15, label="rho_b")


# --------------------------------------------------------------------------------------------- #
# 4. surfaces: tau_min, clamp, Helvia, GV-03 rates
# --------------------------------------------------------------------------------------------- #
def test_tau_min_is_one_act365f_minute():
    assert_close(TAU_MIN, 1.0 / 525600.0, rtol=1e-15, label="1 minute")
    assert_close(O.tau_min_years(30.0), 30.0 / 525600.0, rtol=1e-15, label="30 minutes")


def test_clamp_rules_and_clamped_cells_equal_the_tau_min_values():
    with pytest.raises(ValueError):
        O.clamp_tau([0.1, -1e-9], TAU_MIN)
    t, mask = O.clamp_tau([0.0, 0.5 * TAU_MIN, TAU_MIN, 1e-3], None)
    assert not mask.any()
    assert_close(t, [0.0, 0.5 * TAU_MIN, TAU_MIN, 1e-3], atol=1e-300, label="no clamp")
    S = [7400.0, 7500.0, 7600.0]
    grid = O.greek_grid(S, [0.0, 0.5 * TAU_MIN, TAU_MIN, 1e-3], 7500.0, 0.0, 0.18, 0.0,
                        tau_min=TAU_MIN)
    assert grid["tau_clamped"].tolist() == [[True, True, False, False]] * 3
    at_min = O.bs_greeks(np.array(S), 7500.0, TAU_MIN, 0.0, 0.18, 0.0, "call")
    for key in ("gamma", "charm", "color", "vanna", "speed"):
        for j in (0, 1, 2):
            assert_close(grid[key][:, j], at_min[key], rtol=1e-15, atol=1e-300, label=key)
    raw = O.greek_grid(S, [0.0, 1e-3], 7500.0, 0.0, 0.18, 0.0, tau_min=None)
    assert np.all(np.isnan(raw["gamma"][:, 0])) and np.all(np.isfinite(raw["gamma"][:, 1]))
    off = O.bs_greeks(7575.0, 7500.0, TAU_MIN, 0.0, 0.18, 0.0, "call")
    assert_close(off["gamma"], 0.0, atol=1e-300, label="1.01 K: the density underflows")


def test_helvia_grid_edges_and_location_grid_dependence():
    hg = O.helvia_grid()
    assert hg["volga_usd"].shape == (241, 120)
    assert_close(hg["volga_min_S"], 7800.0, rtol=1e-15, label="volga min on the S edge (GV-08)")
    cont, where = O.helvia_volga_min_continuous()
    assert cont <= hg["volga_min"]
    assert_close(where, 11.94, atol=0.01, label="continuous location")
    hg240 = O.helvia_grid(sessions=np.geomspace(1.0, 60.0, 240))
    assert abs(hg240["volga_min_sessions"] - hg["volga_min_sessions"]) > 0.05     # GV-08 clarif.
    assert_close(hg["vanna_futures"].max(), np.max(hg["vanna_futures"][:, 0]), rtol=1e-12,
                 label="vanna peak in the 1-session column")


def test_gv03_and_gv17_rates():
    sess = (1.0, 5.0, 10.0, 20.0, 60.0)
    ext = [-O.volga_extreme_unbounded(s)[0] for s in sess]
    assert np.all(np.diff(ext) > 0.0)
    slope = loglog_slope(np.array(sess), np.array(ext))
    assert 0.45 < slope < 0.55, slope                                  # ~ sqrt(tau) (GV-17)
    vanna = [O.max_abs_over_S("vanna", s)[0] for s in (1.0, 0.1, 0.01)]
    assert vanna[0] > vanna[1] > vanna[2] > O.PHI_1 / 0.18
    assert_close(vanna[2], O.PHI_1 / 0.18, rtol=2e-3, label="vanna bound phi(1)/sigma")
    for field in ("charm", "speed"):
        m = [O.max_abs_over_S(field, s)[0] for s in (1.0, 0.1, 0.01)]
        assert_close(m[1] / m[0], 10.0, rtol=0.01, label=f"{field} ~ 1/tau")
        assert_close(m[2] / m[1], 10.0, rtol=0.005, label=f"{field} ~ 1/tau")
    atm = [O.gv03_atm(s) for s in (1.0, 0.1, 0.01)]
    for key, power in (("vanna", -0.5), ("charm", 0.5), ("gamma", 0.5), ("speed", 0.5),
                       ("color", 1.5)):
        for a, b in ((0, 1), (1, 2)):
            assert_close(atm[b][key] / atm[a][key], 10.0**power, rtol=1e-3, label=f"ATM {key}")


# --------------------------------------------------------------------------------------------- #
# 5. Ticket-A package and the exact skew plug (Phase 4 anchors)
# --------------------------------------------------------------------------------------------- #
def _p4_skew(K):
    return P4.skew(K, M["atm"], M["slope"], M["floor"], P4.forward(S0, R, Q, T1))


def test_mock_skew_and_exact_plug_match_p4_oracle():
    K = np.array([7.4538, 670.842, 745.38, 862.22, 1500.0])
    assert_close(O.mock_skew(K), _p4_skew(K), rtol=1e-15, label="skew")
    ref = P4.oracle_solve_plug(lambda k, cp: P4.bs(S0, k, T1, R, Q, _p4_skew(k), cp), S0,
                               M["multiplier"])
    mine = O.exact_skew_plug()
    for key in ("plug", "fixed", "C_d", "P_a", "P_b"):
        assert_close(mine[key], ref[key], rtol=1e-12, label=key)
    assert_close(mine["cap"], ref["cap_vs_level"], rtol=1e-11, label="cap")


@pytest.mark.parametrize("S,T", [(745.38, 1.0), (0.9 * 745.38, 0.5), (745.38, 1.0 / 365.0)])
def test_package_greeks_match_p4_and_p3_oracles(S, T):
    legs = O.ticket_a_legs()
    mine = O.package_greeks(S, T, legs)
    ref4 = P4.package_greeks(S, legs["strikes"], [int(w) for w in legs["rights"]],
                             [int(s) for s in legs["sides"]], T, R, Q, legs["sigmas"])
    for key in ("price", "delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b"):
        assert_close(mine[key], ref4[key], rtol=1e-12, atol=1e-13, label=f"P4 {key}")
    for key in GREEKS14:
        ref3 = math.fsum(float(side) * P3.greeks(S, K, T, R, s, Q, "call" if w > 0 else "put")[key]
                         for K, w, side, s in zip(legs["strikes"], legs["rights"], legs["sides"],
                                                  legs["sigmas"]))
        assert_close(mine[key], ref3, rtol=1e-10, atol=1e-12 * max(1.0, abs(ref3)),
                     label=f"P3 {key}")


def test_package_greeks_need_the_structures_own_cap_strike():
    """Builder note: a cap strike off by Phase 4's xtol 1e-6 moves delta by more than 1e-9."""
    plug = O.exact_skew_plug()["plug"]
    a = O.package_greeks(S0, T1, O.ticket_a_legs(plug))["delta"]
    b = O.package_greeks(S0, T1, O.ticket_a_legs(plug + 1e-6))["delta"]
    assert abs(b - a) / abs(a) > 1e-9


# --------------------------------------------------------------------------------------------- #
# 6. shadow Greeks (GV-05)
# --------------------------------------------------------------------------------------------- #
P8 = (100.0, 100.0, 0.25, 0.05, 0.2, 0.02)


@pytest.mark.parametrize("beta", [-0.8, -2.0, 0.5])
@pytest.mark.parametrize("right", ["call", "put"])
def test_shadow_greeks_are_total_derivatives_along_sigma_of_S(right, beta):
    g = O.bs_greeks(*P8, right)
    sh = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=P8[0],
                         beta=beta)
    d1, d2 = O.shadow_fd(*P8, right, beta)
    assert_close(sh["delta_shadow"], d1, atol=1e-7, label="Delta_sh")
    assert_close(sh["gamma_shadow"], d2, atol=1e-7, label="Gamma_sh")
    _, d2_log = O.shadow_fd(*P8, right, beta, path="log")
    assert_close(sh["log_path_gamma"], d2_log, atol=1e-7, label="log path")


def test_shadow_put_call_relations_and_broadcasting():
    c, p = O.bs_greeks(*P8, "call"), O.bs_greeks(*P8, "put")
    betas = np.array([-2.0, -0.8, 0.5])
    shc = O.shadow_greeks(c["delta"], c["gamma"], c["vega"], c["vanna"], c["volga"], spot=100.0,
                          beta=betas)
    shp = O.shadow_greeks(p["delta"], p["gamma"], p["vega"], p["vanna"], p["volga"], spot=100.0,
                          beta=betas)
    assert shc["delta_shadow"].shape == (3,)
    assert_close(shc["delta_shadow"] - shp["delta_shadow"], math.exp(-P8[5] * P8[2]), rtol=1e-12,
                 label="put / call Delta_sh differ by e^{-q tau}")
    assert_close(shc["gamma_shadow"], shp["gamma_shadow"], rtol=1e-13, label="Gamma_sh")
    one = O.shadow_greeks(c["delta"], c["gamma"], c["vega"], c["vanna"], c["volga"], spot=100.0,
                          beta=-0.8)
    assert isinstance(one["delta_shadow"], float)


def test_eta_coefficient_is_the_mixed_derivative():
    g = O.bs_greeks(*P8, "call")
    eta = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=100.0,
                          beta=-0.8)["eta_coefficient"]
    fd = O.eta_fd(*P8, "call", -0.8)
    assert_close(eta, fd, atol=1e-5, label="eta coefficient")
    assert abs(g["vanna"] - fd) > 1e-3                 # the spec's vanna alone is off (GV-05)


# --------------------------------------------------------------------------------------------- #
# 7. trailing spot-vol beta (GS7)
# --------------------------------------------------------------------------------------------- #
def test_synthetic_design_reproduces_the_reader_draws():
    spot, iv = O.synthetic_spot_iv(1000, -0.8, seed=12345)
    rng = np.random.default_rng(12345)
    ret = 0.01 * rng.standard_normal(1000)
    eta = 0.005 * rng.standard_normal(1000)
    tb = O.trailing_spot_vol_beta(spot, iv, window=60)
    assert spot.shape == iv.shape == (1001,)
    assert_close(tb["ret"], ret, atol=1e-15, label="returns")
    assert_close(tb["dsig"], 0.0002 - 0.8 * ret + eta, atol=1e-15, label="iv changes")


@pytest.mark.parametrize("fit_intercept", [True, False])
def test_trailing_beta_matches_matrix_ols_per_window(fit_intercept):
    spot, iv = O.synthetic_spot_iv(400, -0.8, seed=7)
    tb = O.trailing_spot_vol_beta(spot, iv, window=60, fit_intercept=fit_intercept)
    for k in (59, 60, 200, 399):
        x, y = tb["ret"][k - 59:k + 1], tb["dsig"][k - 59:k + 1]
        X = np.column_stack([np.ones_like(x), x]) if fit_intercept else x[:, None]
        coef, rss, *_ = np.linalg.lstsq(X, y, rcond=None)
        cov = float(rss[0]) / (x.size - X.shape[1]) * np.linalg.inv(X.T @ X)
        assert_close(tb["beta"][k], coef[-1], rtol=1e-10, label=f"beta {k}")
        assert_close(tb["se"][k], math.sqrt(cov[-1, -1]), rtol=1e-9, label=f"se {k}")
        assert_close(tb["alpha"][k], coef[0] if fit_intercept else 0.0, rtol=1e-9, atol=1e-15,
                     label=f"alpha {k}")
    assert np.all(np.isnan(tb["beta"][:59])) and np.all(np.isfinite(tb["beta"][59:]))


def test_trailing_beta_noiseless_recovery_and_first_valid_index():
    spot, iv = O.synthetic_spot_iv(1000, -0.8, seed=12345, eta_sd=0.0)
    b = O.trailing_spot_vol_beta(spot, iv, window=60)["beta"]
    assert int(np.flatnonzero(np.isfinite(b))[0]) == 59
    assert_close(b[59:], -0.8, atol=1e-12, label="noiseless")


def test_trailing_beta_is_point_in_time():
    spot, iv = O.synthetic_spot_iv(1000, -0.8, seed=12345)
    base = O.trailing_spot_vol_beta(spot, iv, window=60)["beta"]
    s2, v2 = spot.copy(), iv.copy()
    s2[502:] *= 1.3
    v2[502:] += 0.05
    pert = O.trailing_spot_vol_beta(s2, v2, window=60)["beta"]
    assert_close(pert[59:501], base[59:501], atol=1e-15, label="future perturbation")
    assert abs(pert[501] - base[501]) > 1e-6
    s3, v3 = O.synthetic_spot_iv(1100, -0.8, seed=12345)
    assert_close(s3[:1001], spot, rtol=1e-15, label="prefix (draw order)")
    ext = O.trailing_spot_vol_beta(np.concatenate([spot, s3[1001:] * spot[-1] / s3[1000]]),
                                   np.concatenate([iv, v3[1001:] - v3[1000] + iv[-1]]),
                                   window=60)["beta"]
    assert_close(ext[59:1000], base[59:], atol=1e-15, label="append")


def test_trailing_beta_missing_pairs_degenerate_windows_and_flat_runs():
    spot, iv = O.synthetic_spot_iv(200, -0.8, seed=3)
    iv = iv.copy()
    iv[100] = np.nan                                      # kills pairs 99 and 100 (return index)
    tb = O.trailing_spot_vol_beta(spot, iv, window=60)
    assert tb["n_obs"][100] == 58 and math.isnan(tb["beta"][100])
    tb2 = O.trailing_spot_vol_beta(spot, iv, window=60, min_obs=50)
    assert math.isfinite(tb2["beta"][100])
    flat = O.trailing_spot_vol_beta(np.full(80, 100.0), np.linspace(0.2, 0.3, 80), window=60)
    assert np.all(np.isnan(flat["beta"]))
    ivr = np.array([0.2, 0.21, 0.21, 0.21, 0.21, 0.21, 0.21, 0.21, 0.22, 0.22, 0.22, 0.23])
    assert O.zero_change_runs(ivr) == (2, 6)
    assert O.zero_change_runs(np.arange(5.0)) == (0, 0)


def test_noisy_recovery_within_4_se_on_non_overlapping_windows():
    """Contract §9.3 G10 design, checked feasible on the oracle (5 independent seeds x 16 windows;
    P(|t_58| > 4) = 2e-4 per window)."""
    for rng in independent_seeds(5):
        spot, iv = O.synthetic_spot_iv(1000, -0.8, seed=rng)
        tb = O.trailing_spot_vol_beta(spot, iv, window=60)
        k = np.arange(59, 1000, 60)
        assert k.size == 16
        assert np.all(np.abs(tb["beta"][k] + 0.8) <= 4.0 * tb["se"][k])


def test_full_sample_beta_is_one_regression():
    spot, iv = O.synthetic_spot_iv(1000, -0.8, seed=12345)
    tb = O.trailing_spot_vol_beta(spot, iv, window=60)
    X = np.column_stack([np.ones(1000), tb["ret"]])
    coef = np.linalg.lstsq(X, tb["dsig"], rcond=None)[0]
    assert_close(O.full_sample_beta(spot, iv), coef[1], rtol=1e-11, label="full sample")


# --------------------------------------------------------------------------------------------- #
# 8. PCHIP and its exact interval extrema
# --------------------------------------------------------------------------------------------- #
def _pchip_cases():
    cases = {f"mock {lo}/{st}": _ladder(lo, st) for lo, st in
             ((0.70, 0.05), (0.70, 0.10), (0.70, 0.025), (0.40, 0.20), (0.50, 0.05))}
    cases["G17b"] = (np.array([100.0, 200.0, 300.0]), np.array([300.0, 205.0, 175.0]))
    cases["sign changes"] = (np.array([0.0, 1.0, 2.5, 3.0, 4.5, 6.0, 6.5]),
                             np.array([1.0, 3.0, 2.0, 2.0, 5.0, -1.0, 0.5]))
    cases["edge guard 3 d0"] = (np.array([0.0, 1.0, 1.1, 3.0]), np.array([0.0, 1.0, 0.0, 0.5]))
    cases["two nodes"] = (np.array([1.0, 2.0]), np.array([3.0, 1.0]))
    cases["unequal monotone"] = (np.array([0.0, 0.3, 1.7, 2.0, 5.0]),
                                 np.array([10.0, 9.0, 4.0, 3.9, 0.1]))
    return cases


PCHIP_CASES = _pchip_cases()


@pytest.mark.parametrize("name", list(PCHIP_CASES))
def test_own_pchip_matches_scipy(name):
    x, y = PCHIP_CASES[name]
    own, sp = O.Pchip(x, y), PchipInterpolator(x, y, extrapolate=False)
    scale = max(1.0, float(np.max(np.abs(y))))
    assert_close(own.m, sp.derivative()(x), rtol=1e-12, atol=1e-15 * scale, label="node slopes")
    t = np.linspace(x[0], x[-1], 20001)
    assert_close(own(t), sp(t), rtol=1e-12, atol=1e-13 * scale, label="values")
    assert_close(own(t, 1), sp.derivative()(t), rtol=1e-9, atol=1e-12 * scale, label="f'")
    assert_close(own(t, 2), sp.derivative(2)(t), rtol=1e-8, atol=1e-11 * scale, label="f''")
    left, right = own.curvature_ends()
    h = np.diff(x)
    assert_close(left, 2.0 * sp.c[1], rtol=1e-10, atol=1e-13 * scale, label="f'' left ends")
    assert_close(right, 6.0 * sp.c[0] * h + 2.0 * sp.c[1], rtol=1e-10, atol=1e-13 * scale,
                 label="f'' right ends")


def test_pchip_refuses_extrapolation_and_bad_nodes():
    K, C = _ladder(0.70, 0.05)
    p = O.Pchip(K, C)
    for bad in (K[0] - 1e-9, K[-1] + 1e-9, np.array([K[0], 1.6 * L]), np.nan):
        with pytest.raises(ValueError):
            p(bad)
    with pytest.raises(ValueError):
        O.pchip_derivatives([1.0, 1.0, 2.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        O.pchip_derivatives([1.0], [1.0])


@pytest.mark.parametrize("name", ["mock 0.7/0.05", "mock 0.7/0.1", "mock 0.4/0.2", "G17b",
                                  "sign changes"])
def test_interval_extremes_are_exact(name):
    x, y = PCHIP_CASES[name]
    ex = O.interval_extremes(O.Pchip(x, y))
    sp = PchipInterpolator(x, y)
    d1, d2 = sp.derivative(), sp.derivative(2)
    for i in range(x.size - 1):
        t = np.linspace(x[i], x[i + 1], 4001)
        f1, f2 = d1(t), d2(t[:-1])
        span1 = max(1e-12, float(np.ptp(f1)))
        assert ex["fp_min"][i] <= f1.min() + 1e-12 * span1
        assert_close(ex["fp_min"][i], f1.min(), atol=1e-6 * span1, label=f"min f' {i}")
        assert ex["fp_max"][i] >= f1.max() - 1e-12 * span1
        assert_close(ex["fp_max"][i], f1.max(), atol=1e-6 * span1, label=f"max f' {i}")
        assert ex["min_f2"][i] <= f2.min() + 1e-12 * max(1e-12, abs(float(f2.min())))
        assert_close(ex["min_f2"][i], f2.min(), atol=1e-3 * max(1e-15, float(np.ptp(f2))),
                     label=f"min f'' {i}")
    assert_close(ex["min_f2_h2"], ex["min_f2"] * np.diff(x) ** 2, rtol=1e-15, label="f'' h^2")


# --------------------------------------------------------------------------------------------- #
# 9. interpolant report (QL3) and node battery (ME-11)
# --------------------------------------------------------------------------------------------- #
REPORT_KEYS = {"check_id", "interval", "K", "magnitude", "tol"}


def test_interp_report_g16_g17_g17b():
    for lo, st, ids in ((0.70, 0.10, ("interp.convexity",)),
                        (0.50, 0.05, ("interp.convexity", "interp.convexity")),
                        (0.70, 0.05, ()),
                        (0.60, 0.10, ("interp.slope", "interp.convexity", "interp.convexity")),
                        (0.40, 0.20, ("interp.slope", "interp.slope", "interp.convexity",
                                      "interp.convexity"))):
        K, C = _ladder(lo, st)
        rep = O.interp_report(K, C, S=S0, r=R, T=T1)
        assert tuple(f["check_id"] for f in rep["failures"]) == ids, (lo, st)
        assert rep["passed"] is (not ids)
        assert O.node_violation(K, C, **MKT)["violated"] == ()
        for f in rep["failures"]:
            assert REPORT_KEYS <= set(f) and f["magnitude"] >= 0.0
            assert_close(abs(f["value"]), f["magnitude"], rtol=1e-15, label="magnitude")
            assert f["magnitude"] > f["threshold"]
        if ids:
            assert rep["first"]["check_id"] == ids[0]
            assert rep["first"] is rep["worst"][ids[0]]
    rep = O.interp_report([100.0, 200.0, 300.0], [300.0, 205.0, 175.0], S=380.0, r=0.042, T=1.0)
    assert [f["check_id"] for f in rep["failures"]] == ["interp.slope"]
    assert np.min(rep["extremes"]["min_f2"]) > 0.0
    assert O.node_violation([100.0, 200.0, 300.0], [300.0, 205.0, 175.0], S=380.0, r=0.042,
                            q=0.0, T=1.0)["violated"] == ()


def test_spread_tolerance_and_dense_confirmation():
    K, C = _ladder(0.50, 0.05)
    rep = O.interp_report(K, C, S=S0, r=R, T=T1)
    assert not rep["passed"]
    assert rep["dense_min_f2"] >= float(np.min(rep["extremes"]["min_f2"]))
    wide = O.interp_report(K, C, S=S0, r=R, T=T1, call_bid=C - 0.05, call_ask=C + 0.05)
    assert wide["passed"]
    assert_close(wide["tol"], 0.025, rtol=1e-12, label="tol = half of the half-spread")


def test_monotone_check_fires_on_a_rising_interpolant():
    K = np.array([100.0, 110.0, 120.0, 130.0])
    C = np.array([20.0, 12.0, 12.5, 6.0])
    rep = O.interp_report(K, C, S=118.0, r=0.0, T=1.0)
    assert "interp.monotone" in {f["check_id"] for f in rep["failures"]}
    assert O.node_violation(K, C, S=118.0, r=0.0, q=0.0, T=1.0)["violated"][0] == "B6.call_monotone"


def test_mock_precedence_scan_reproduces_the_architect():
    sc = O.mock_precedence_scan()
    assert (sc["n_ladders"], sc["n_slope"], sc["n_slope_only"]) == (63, 43, 0)


def test_node_violation_reproduces_the_phase5_check_chain_magnitudes():
    K, C = _ladder(0.70, 0.05)
    meas = G["G15"].values["measured_check_chain"]
    j = int(np.argmin(np.abs(K / L - 1.10)))
    Cb = C.copy()
    Cb[j] += 3.0
    nb = O.node_violation(K, Cb, **MKT)
    assert nb["violated"] == ("B10.call_convex",)
    assert_close(nb["at_K"]["B10.call_convex"], 1.10 * L, rtol=1e-15, label="butterfly node")
    assert_close(nb["magnitude"]["B10.call_convex"], meas["butterfly_B10"], rtol=1e-9, label="B10")
    k2 = int(np.argmin(np.abs(K / L - 1.20)))
    Cs = C.copy()
    Cs[k2] = C[k2 - 1] + 0.5
    ns = O.node_violation(K, Cs, **MKT)
    assert ns["violated"] == ("B6.call_monotone", "B10.call_convex")
    assert_close(ns["magnitude"]["B6.call_monotone"], meas["call_spread_B6"], rtol=1e-9, label="B6")
    assert_close(ns["magnitude"]["B10.call_convex"], meas["call_spread_B10"], rtol=1e-9,
                 label="B10 spread")


def test_node_violation_level_bounds_and_unequal_spacing():
    K, C = _ladder(0.70, 0.05)
    lo = C.copy()
    lo[0] = S0 * math.exp(-Q * T1) - K[0] * DF1 - 0.01
    assert "B3.call_lower" in O.node_violation(K, lo, **MKT)["violated"]
    hi = C.copy()
    hi[0] = S0 * math.exp(-Q * T1) + 0.01
    assert "B7.call_upper" in O.node_violation(K, hi, **MKT)["violated"]
    neg = C.copy()
    neg[-1] = -1e-3                     # deep OTM: S c - K P < 0, so B3 (no max, ME-15) holds
    nv = O.node_violation(K, neg, **MKT)
    assert nv["violated"] == ("B1.nonneg",)
    assert_close(nv["excess"]["B3.call_lower"], S0 * math.exp(-Q * T1) - K * DF1 - neg,
                 rtol=1e-15, atol=1e-12, label="B3 = S c - K P - C")
    Ku = np.array([80.0, 81.0, 100.0, 101.0, 130.0])          # ERRATA ME-11 false positive
    Cu = O.bs(100.0, Ku, 1.0, 0.05, 0.2, 0.0, "call")
    assert np.any(np.diff(Cu, 2) < 0.0)
    assert O.node_violation(Ku, Cu, S=100.0, r=0.05, q=0.0, T=1.0)["violated"] == ()


# --------------------------------------------------------------------------------------------- #
# 10. ladder: plug, recovery, sticky strike, deep leg
# --------------------------------------------------------------------------------------------- #
def test_ladder_parity_puts_are_the_bs_skew_puts_at_the_nodes():
    K, C = _ladder(0.70, 0.05)
    p = O.Pchip(K, C)
    assert_close(p(K), C, rtol=1e-15, label="nodes reproduced")
    for k in (L, 0.9 * L, 0.75 * L, 1.3 * L):
        assert_close(O.ladder_put(p, k, **MKT), P4.bs(S0, k, T1, R, Q, _p4_skew(k), -1),
                     rtol=1e-12, label=f"put {k}")


def test_ladder_plug_g11_and_its_bracket_rules():
    K, C = _ladder(0.70, 0.05)
    pl = O.ladder_plug(K, C, bracket=(1.01, 1.50))
    assert_close(pl["residual"], 0.0, atol=1e-9, label="g(plug)")
    assert_close(O.ladder_plug(K, C)["plug"], pl["plug"], rtol=1e-15, label="default bracket")
    assert_close(pl["FI"], P4.forward_intrinsic(S0, 0.01 * L, T1, R, Q), rtol=1e-15, label="FI")
    with pytest.raises(ValueError, match="bracket"):
        O.ladder_plug(K, C, bracket=(1.01, 3.0))
    Kt, Ct = _ladder(0.70, 0.05, hi=1.10)
    with pytest.raises(ValueError, match="no plug"):
        O.ladder_plug(Kt, Ct)
    Kn, Cn = _ladder(0.95, 0.05)
    with pytest.raises(ValueError, match="buffer_end"):
        O.ladder_plug(Kn, Cn)
    K25, C25 = _ladder(0.70, 0.025)
    exact = O.exact_skew_plug()["plug"]
    gap5 = abs(pl["plug"] - exact)
    gap25 = abs(O.ladder_plug(K25, C25)["plug"] - exact)
    assert gap25 < gap5 / 4.0                                         # interpolation converges


@pytest.mark.parametrize("ratio", [1.15, 1.17])
def test_ladder_plant_recovers_the_planted_strike(ratio):
    K, C = _ladder(0.70, 0.05)
    res = O.ladder_plant(K, C, ratio * L, bracket=(1.01, 1.50))
    assert_close(res["recovered"], ratio * L, atol=2e-12 * L, label="T4 recovery")


def test_ladder_sigma_and_sticky_strike_prices():
    K, C = _ladder(0.70, 0.05)
    p = O.Pchip(K, C)
    for k in (1.10 * L, L, 0.9 * L):                            # nodes: the IV is the skew
        assert_close(O.ladder_sigma(K, C, k), O.mock_skew(k), rtol=1e-12, label=f"node {k}")
        assert_close(O.ladder_sigma(K, C, k, right="put"), O.mock_skew(k), rtol=1e-11,
                     label=f"put {k}")
    k = O.ladder_plug(K, C)["plug"]
    sL = O.ladder_sigma(K, C, k)
    assert_close(O.sticky_strike_price(sL, k, S=S0, T=T1), p(k), rtol=1e-12,
                 label="quote state reproduces the ladder")
    up = O.sticky_strike_price(sL, k, S=1.02 * S0, T=T1)
    assert_close(up, O.bs(1.02 * S0, k, T1, R, sL, Q), rtol=1e-15, label="sticky strike")
    assert up > p(k)


def test_deep_put_bounds_and_the_parity_cancellation():
    K, C = _ladder(0.70, 0.05)
    Kd = 0.01 * L
    lo, hi = O.deep_put_bounds(K, C, Kd)
    assert_close(lo, 0.0, atol=1e-300, label="lower bound")
    assert hi > 1e-6                                             # bounds_exceed_tolerance
    true_put = O.bs_otm_quad(S0, Kd, T1, R, O.mock_skew(Kd), Q, "put")
    assert lo <= true_put <= hi
    gaps = []
    for k_min in (0.5, 0.3, 0.2):
        d = O.mock_deep_put_upper(k_min)
        assert_close(d["parity"], d["direct"], atol=1e-13, label=f"parity vs direct {k_min}")
        p_direct = O.bs(S0, d["K_1"], T1, R, O.mock_skew(d["K_1"]), Q, "put")
        assert_close(d["direct"], Kd / d["K_1"] * p_direct, rtol=1e-12, label=f"bs put {k_min}")
        gaps.append(abs(d["parity"] / d["direct"] - 1.0))
    assert gaps[2] > 1e-9          # rtol 1e-12 is infeasible for a parity-derived bound at 0.2 L


# --------------------------------------------------------------------------------------------- #
# 11. golden index
# --------------------------------------------------------------------------------------------- #
GOLDEN_IDS = ("G1", "G2", "G3,G4", "G5", "G6", "G7", "G8", "G9", "G10", "G11", "G12", "G13", "G15",
              "G16", "G17", "G17b", "G18", "perf")
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured", "[H]")


def test_every_contract_row_is_indexed_with_a_label():
    assert tuple(G) == GOLDEN_IDS
    assert sorted(i for ids in O.APPENDIX_A_ROWS.values() for i in ids) == sorted(GOLDEN_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values and isinstance(g.setup, Mapping) and g.where.startswith("§"), gid
        with pytest.raises(TypeError):
            g.values["new"] = 1.0


def test_golden_errata_ids_exist_in_the_register():
    errata = REPO / "specs" / "ERRATA.md"
    if not errata.is_file():                                       # pragma: no cover
        pytest.skip("specs/ERRATA.md is not next to the source tree (installed copy)")
    known = set(re.findall(r"\*\*([A-Z]{2}-\d{2})\*\*", errata.read_text(encoding="utf-8")))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"DO-28", "GV-30"} <= known


def _py(x):
    if isinstance(x, Mapping):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return tuple(_py(v) for v in x)
    if isinstance(x, np.ndarray):
        return tuple(_py(v) for v in x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _leaves(x, path=()):
    if isinstance(x, Mapping):
        for k, v in x.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _leaves(v, path + (i,))
    else:
        yield path, x


def _fresh():
    """Every stored value recomputed from the oracle's functions (the recipe of the generator)."""
    out = {}
    out["G1"] = {"tau_min_years": TAU_MIN, "minutes_per_year": 525600.0}
    hg, hg240 = O.helvia_grid(), O.helvia_grid(sessions=np.geomspace(1.0, 60.0, 240))
    out["G2"] = {k: hg[k] for k in G["G2"].values if not k.endswith("_240")}
    out["G2"] |= {"volga_min_240": hg240["volga_min"],
                  "volga_min_sessions_240": hg240["volga_min_sessions"]}
    cont = O.helvia_volga_min_continuous()
    out["G3,G4"] = {
        "volga_continuous_min": cont[0], "volga_continuous_sessions": cont[1],
        "volga_unbounded": {s: O.volga_extreme_unbounded(s) for s in (1.0, 5.0, 10.0, 20.0, 60.0)},
        **{f"max_abs_{f}": {s: O.max_abs_over_S(f, s) for s in (1.0, 0.1, 0.01)}
           for f in ("vanna", "charm", "speed")},
        "phi1_over_sigma": O.PHI_1 / 0.18, "atm": {s: O.gv03_atm(s) for s in (1.0, 0.1, 0.01)}}
    g5 = O.bs_greeks(7500.0, 7500.0, TAU_MIN, 0.0, 0.18, 0.0, "call")
    out["G5"] = {k: g5[k] for k in G["G5"].values if k in g5}
    out["G5"]["gamma_at_1.01K"] = O.bs_greeks(7575.0, 7500.0, TAU_MIN, 0.0, 0.18, 0.0)["gamma"]
    ex = O.exact_skew_plug()
    pk0 = O.package_greeks(S0, T1)
    out["G6"] = {"exact_plug": {k: ex[k] for k in ("plug", "cap", "fixed", "C_d", "P_a", "P_b")},
                 "per_share": pk0, "display": O.package_display(pk0, spot=S0)}
    out["G7"] = {}
    for cid, (S, T) in G["G7"].setup["cells"].items():
        pk = O.package_greeks(S, T)
        out["G7"][cid] = {"S": S, "T": T, "per_share": pk, "display": O.package_display(pk, spot=S)}
    base, shadow, fdl, fdlog = {}, {}, {}, {}
    for w in ("call", "put"):
        g = O.bs_greeks(*P8, w)
        base[w] = {k: g[k] for k in ("delta", "gamma", "vega", "vanna", "volga")}
        shadow[w] = {b: O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"],
                                        spot=100.0, beta=b) for b in (-0.8, -2.0, 0.5)}
        fdl[w] = {b: O.shadow_fd(*P8, w, b) for b in (-0.8, -2.0, 0.5)}
        fdlog[w] = {b: O.shadow_fd(*P8, w, b, path="log") for b in (-0.8, -2.0, 0.5)}
    out["G8"] = {"base": base, "shadow": shadow, "fd_linear": fdl, "fd_log": fdlog}
    out["G9"] = {"eta_coefficient": shadow["call"][-0.8]["eta_coefficient"],
                 "eta_fd": O.eta_fd(*P8, "call", -0.8), "vanna_alone": base["call"]["vanna"]}
    spot, iv = O.synthetic_spot_iv(1000, -0.8, seed=12345)
    b = O.trailing_spot_vol_beta(spot, iv, window=60)["beta"]
    valid = b[np.isfinite(b)]
    rng = np.random.default_rng(12345)
    ret = 0.01 * rng.standard_normal(1000)
    dsig = 0.0002 - 0.8 * ret + 0.005 * rng.standard_normal(1000)
    ret[501:] *= 3.0
    dsig[501:] += 0.05
    b2 = O.trailing_spot_vol_beta(100.0 * np.concatenate(([1.0], np.cumprod(1.0 + ret))),
                                  0.2 + np.concatenate(([0.0], np.cumsum(dsig))), window=60)["beta"]
    sp0, iv0 = O.synthetic_spot_iv(1000, -0.8, seed=12345, eta_sd=0.0)
    out["G10"] = {"first_valid_index": int(np.flatnonzero(np.isfinite(b))[0]),
                  "full_sample_beta": O.full_sample_beta(spot, iv),
                  "mean_valid_beta": float(valid.mean()), "sd_valid_beta": float(valid.std()),
                  "se_theory": 0.005 / (0.01 * math.sqrt(58.0)),
                  "noiseless_max_abs_error": float(np.nanmax(np.abs(
                      O.trailing_spot_vol_beta(sp0, iv0, window=60)["beta"] + 0.8))),
                  "perturbation_change_at_501": float(abs(b[501] - b2[501]))}
    K5, C5 = _ladder(0.70, 0.05)
    pl = O.ladder_plug(K5, C5, bracket=(1.01, 1.50))
    pl25 = O.ladder_plug(*_ladder(0.70, 0.025), bracket=(1.01, 1.50))
    out["G11"] = {"K": K5, "C": C5, **{k: pl[k] for k in ("plug", "cap", "fixed", "FI", "P_a", "P_b",
                                                          "C_plug", "dCdK_plug")},
                  "exact_plug": ex["plug"], "exact_cap": ex["cap"],
                  "dcap_bp": (pl["plug"] - ex["plug"]) / L * 1e4, "plug_2p5": pl25["plug"],
                  "cap_2p5": pl25["cap"], "dcap_bp_2p5": (pl25["plug"] - ex["plug"]) / L * 1e4}
    out["G12"] = {}
    for tag, ks in (("node_1.15L", 1.15 * L), ("between_1.17L", 1.17 * L)):
        res = O.ladder_plant(K5, C5, ks, bracket=(1.01, 1.50))
        out["G12"][tag] = {"K_star": ks, **res}
    out["G13"] = {}
    for tag, k in (("K_1.10L", 1.10 * L), ("K_plug", pl["plug"]), ("K_1.17L", 1.17 * L)):
        sL = O.ladder_sigma(K5, C5, k)
        out["G13"][tag] = {"K": k, "sigma_L": sL,
                           "price_S_1.02": O.sticky_strike_price(sL, k, S=1.02 * S0, T=T1),
                           "price_T_0.5": O.sticky_strike_price(sL, k, S=S0, T=0.5)}
    out["G13"]["dCdK_plug"] = pl["dCdK_plug"]
    out["G13"]["blotter"] = {"cap_iv": out["G13"]["K_plug"]["sigma_L"],
                             "put_iv_a": O.ladder_sigma(K5, C5, L, right="put"),
                             "put_iv_b": O.ladder_sigma(K5, C5, 0.9 * L, right="put")}
    j = int(np.argmin(np.abs(K5 / L - 1.10)))
    Cb = C5.copy()
    Cb[j] += 3.0
    nb = O.node_violation(K5, Cb, **MKT)
    k2 = int(np.argmin(np.abs(K5 / L - 1.20)))
    Cs = C5.copy()
    Cs[k2] = C5[k2 - 1] + 0.5
    ns = O.node_violation(K5, Cs, **MKT)
    out["G15"] = {"butterfly": {"violated": nb["violated"], "B10": nb["magnitude"]["B10.call_convex"],
                                "B10_at_K": nb["at_K"]["B10.call_convex"]},
                  "call_spread": {"violated": ns["violated"],
                                  "B6": ns["magnitude"]["B6.call_monotone"],
                                  "B6_at_K": ns["at_K"]["B6.call_monotone"],
                                  "B10": ns["magnitude"]["B10.call_convex"]},
                  "clean_5pct": O.node_violation(K5, C5, **MKT)["violated"],
                  "clean_10pct": O.node_violation(*_ladder(0.70, 0.10), **MKT)["violated"],
                  "measured_check_chain": G["G15"].values["measured_check_chain"]}
    out["G16"] = {}
    for tag, (lo, hi_, st) in G["G16"].setup["ladders"].items():
        K, C = _ladder(lo, st, hi_)
        rep = O.interp_report(K, C, S=S0, r=R, T=T1)
        e = rep["extremes"]
        i = int(np.argmin(e["min_f2"]))
        out["G16"][tag] = {"passed": rep["passed"],
                           "check_ids": tuple(f["check_id"] for f in rep["failures"]),
                           "intervals": tuple(f["interval"] for f in rep["failures"]),
                           "min_f2": e["min_f2"][i], "min_f2_h2": e["min_f2_h2"][i],
                           "at_K": e["at_K_min_f2"][i], "interval": i,
                           "nodes_violated": O.node_violation(K, C, **MKT)["violated"]}
    out["G17"] = {}
    for tag, (lo, hi_, st) in G["G17"].setup["ladders"].items():
        K, C = _ladder(lo, st, hi_)
        rep = O.interp_report(K, C, S=S0, r=R, T=T1)
        w_ = rep["worst"]

        def pick(cid, key, w_=w_):
            return None if cid not in w_ else w_[cid][key]

        out["G17"][tag] = {"first": None if rep["first"] is None else rep["first"]["check_id"],
                           "check_ids": tuple(f["check_id"] for f in rep["failures"]),
                           "intervals": tuple(f["interval"] for f in rep["failures"]),
                           "m0": rep["node_derivatives"][0], "minus_DF": -rep["DF"],
                           "slope_value": pick("interp.slope", "value"),
                           "slope_at_K": pick("interp.slope", "K"),
                           "convexity_value": pick("interp.convexity", "value"),
                           "convexity_at_K": pick("interp.convexity", "K"),
                           "nodes_violated": O.node_violation(K, C, **MKT)["violated"]}
    sc = O.mock_precedence_scan()
    out["G17"]["scan"] = {k: sc[k] for k in ("n_ladders", "n_slope", "n_slope_only", "n_convexity")}
    st17 = G["G17b"].setup
    rep = O.interp_report(st17["K"], st17["C"], S=st17["S"], r=st17["r"], T=st17["T"])
    out["G17b"] = {"m": rep["node_derivatives"], "min_f2": np.min(rep["extremes"]["min_f2"]),
                   "slope_value": rep["failures"][0]["value"],
                   "check_ids": tuple(f["check_id"] for f in rep["failures"]),
                   "secants": np.diff(st17["C"]) / np.diff(st17["K"]), "minus_DF": -rep["DF"],
                   "nodes_violated": O.node_violation(st17["K"], st17["C"], S=st17["S"],
                                                      r=st17["r"], q=st17["q"],
                                                      T=st17["T"])["violated"]}
    lo18, hi18 = O.deep_put_bounds(K5, C5, 0.01 * L)
    out["G18"] = {"FI": pl["FI"], "bounds_0.70": (lo18, hi18), "bounds_exceed_tolerance": hi18 > 1e-6,
                  "upper": {k: {kk: v for kk, v in O.mock_deep_put_upper(k).items() if kk != "K_d"}
                            for k in (0.5, 0.3, 0.2)}}
    out["perf"] = G["perf"].values
    return _py(out)


def _tolerance(gid, path):
    """(rtol, atol) per stored leaf: closed forms rtol 1e-11; extremum values 1e-9, their
    locations at the search tolerance; the noiseless beta error at its 1e-12 bound."""
    if gid == "G3,G4":
        if path[0] in ("volga_unbounded", "max_abs_vanna", "max_abs_charm", "max_abs_speed"):
            return (1e-9, 0.0) if path[-1] == 0 else (0.0, 1e-3)
        if path[0] == "volga_continuous_sessions":
            return 0.0, 1e-6
    if gid == "G10" and path[0] == "noiseless_max_abs_error":
        return 0.0, 1e-12
    if gid == "G10" and path[0] == "perturbation_change_at_501":
        return 1e-9, 0.0
    if gid == "G8" and path[0] in ("fd_linear", "fd_log"):
        # second difference, h 1e-3: one ulp of the ~50 legs / h^2 = 7.1e-9, measured 1.5e-8 (first: below 1e-8)
        return 0.0, 5e-8 if path[-1] == 1 else 1e-8
    if gid == "G9" and path[0] == "eta_fd":
        return 0.0, 1e-8                        # one ulp of the ~50 legs / (4 h e = 4e-6) = 1.8e-9, measured 1.8e-9
    if gid == "G11" and path[0] in ("dcap_bp", "dcap_bp_2p5"):
        # gap of two brentq roots: each stops within xtol + 4 eps K (2.4e-11 bp) and moves 7.2e-12 bp per ulp of
        # fixed (|dC/dK| 0.21); +-2 ulp of fixed moves the exact plug 3.4e-11 bp, measured 3.4e-11
        return 0.0, 1.5e-10
    if gid == "G16" and path[-1] in ("min_f2", "min_f2_h2"):
        # second difference of calls ~S: 12 eps S = 2e-12 currency, measured 4.9e-13 (min_f2: over h^2)
        h = (0.1 if path[0].startswith("10pct") else 0.05) * L
        return 1e-11, 12.0 * EPS * S0 / (h * h if path[-1] == "min_f2" else 1.0)
    if gid == "G18" and path[0] == "upper" and path[-1] == "parity":
        # parity put: absolute rounding ~eps S times K_d / K_1 (oracle docstring), measured 1.4 eps S K_d / K_1
        return 0.0, 8.0 * EPS * S0 * 0.01 / path[1]
    return 1e-11, 1e-300


def test_golden_constants_recompute_from_the_oracle():
    fresh = _fresh()
    n = 0
    for gid, g in G.items():
        stored = dict(_leaves(_py(g.values)))
        new = dict(_leaves(fresh[gid]))
        assert stored.keys() == new.keys(), (gid, set(stored) ^ set(new))
        for path, sv in stored.items():
            nv = new[path]
            n += 1
            if isinstance(sv, (bool, str, int)) or sv is None:
                assert nv == sv and type(nv) is type(sv), (gid, path, sv, nv)
                continue
            rtol, atol = _tolerance(gid, path)
            if gid == "G10" and path[0] == "noiseless_max_abs_error":
                assert 0.0 <= nv <= atol and 0.0 <= sv <= atol, (sv, nv)
                continue
            assert_close(nv, sv, rtol=rtol, atol=atol, label=f"{gid} {path}")
    assert n >= 450                                   # 452 stored leaves (not vacuous)


# contract §9.3 / §10.4 printed goldens: (label, stored value x scale, printed string)
def _v(gid, *keys, scale=1.0):
    out = G[gid].values
    for k in keys:
        out = out[k]
    return out * scale


def _printed_rows():
    k = 1e-3                                                         # USD -> $k
    pc = 100.0                                                       # decimal -> percent
    c1, c2, c3 = "S0.9_T0.5", "S1.1_T0.5", "S1.0_T1d"
    sh = ("G8", "shadow")
    rows = [
        ("G1", _v("G1", "tau_min_years"), "1.902587519025875e-06"),
        ("G5 gamma", _v("G5", "gamma"), "0.21424168345588374"),
        ("G5 charm", _v("G5", "charm"), "-13.015182269944933"),
        ("G5 color", _v("G5", "color"), "56302.71527988507"),
        ("G5 vanna", _v("G5", "vanna"), "2.751391e-4"),
        ("G5 speed", _v("G5", "speed"), "-4.284834e-5"),
        ("G2 volga", _v("G2", "volga_min"), "-22390.317"),
        ("G2 sessions", _v("G2", "volga_min_sessions"), "11.908"),
        ("G2 sessions 240", _v("G2", "volga_min_sessions_240"), "11.989"),
        ("G2 vanna lo", _v("G2", "vanna_futures_min"), "-28.005126"),
        ("G2 vanna hi", _v("G2", "vanna_futures_max"), "26.580640"),
        ("G2 charm lo", _v("G2", "charm_futures_first_min"), "-239.225763"),
        ("G2 charm hi", _v("G2", "charm_futures_first_max"), "244.715616"),
        ("G3 volga", _v("G3,G4", "volga_continuous_min", scale=k), "-22.390360"),
        ("G3 sessions", _v("G3,G4", "volga_continuous_sessions"), "11.9414"),
        ("G3 phi1/sigma", _v("G3,G4", "phi1_over_sigma"), "1.3443"),
    ]
    for s, p in zip((1.0, 5.0, 10.0, 20.0, 60.0), ("-7.766", "-17.537", "-24.983", "-35.696",
                                                    "-63.411")):
        rows.append((f"G4 volga {s}", _v("G3,G4", "volga_unbounded", s, 0, scale=k), p))
    for s, pv, pch in zip((1.0, 0.1, 0.01), ("1.3596", "1.3491", "1.3458"),
                          ("30.83", "305.98", "3052.29")):
        rows.append((f"G3 vanna {s}", _v("G3,G4", "max_abs_vanna", s, 0), pv))
        rows.append((f"G3 charm {s}", _v("G3,G4", "max_abs_charm", s, 0), pch))
    for key, p in zip(("price", "delta", "gamma", "vega", "theta", "vanna", "volga", "charm"),
                      ("737.106282", "0.546302828", "-0.001732934", "-147.685024649",
                       "30.122913572", "-0.89119517", "-1572.91395", "0.101651159")):
        rows.append((f"G6 {key}", _v("G6", "per_share", key), p))
    for key, p in zip(("delta_dollars", "gamma_pnl_1pct", "vega", "theta"),
                      ("651402961.54", "-77009.807", "-2362517.34", "132020.89")):
        rows.append((f"G6 display {key}", _v("G6", "display", key), p))
    for i, p in enumerate(("0.567912576", "0.1626576", "0.171929325", "0.149843047")):
        rows.append((f"G6 leg sigma {i}", G["G6"].setup["sigmas"][i], p))
    for cell, keys, prints in (
            (c1, ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm"),
             ("0.641476109", "-0.001360745", "-58.260064256", "27.569382583", "1.151521547",
              "-55.08037658", "-0.16078771")),
            (c2, ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm"),
             ("0.485869247", "-0.002622269", "-126.759852335", "39.415103505", "-1.558615357",
              "-165.824593928", "0.30481767")),
            (c3, ("delta", "gamma", "vega", "theta"),
             ("0.505558753", "0.062856175", "15.562699046", "-442.262317669"))):
        for key, p in zip(keys, prints):
            rows.append((f"G7 {cell} {key}", _v("G7", cell, "per_share", key), p))
    for key, p in zip(("delta_dollars", "gamma_pnl_1pct", "vega", "theta", "vanna", "volga",
                       "charm"),
                      ("688397486.28", "-48980.798", "-931986.248", "120829.428", "18420.890",
                       "-8811.208", "-704.691")):
        rows.append((f"G7 display {key}", _v("G7", c1, "display", key), p))
    for w, key, p in (("call", "delta", "0.5469963940"), ("put", "delta", "-0.4480160852"),
                      ("call", "vega", "19.69317191"), ("call", "vanna", "-0.04923293"),
                      ("call", "volga", "0.30770581"), ("call", "gamma", "0.0393863438")):
        rows.append((f"G8 base {w} {key}", _v("G8", "base", w, key), p))
    for w, b, key, p in (("call", -0.8, "delta_shadow", "0.3894510187"),
                         ("put", -0.8, "delta_shadow", "-0.6055614605"),
                         ("call", -0.8, "gamma_shadow", "0.0401937639"),
                         ("call", -2.0, "delta_shadow", "0.1531329558"),
                         ("call", -2.0, "gamma_shadow", "0.0414787433"),
                         ("call", 0.5, "delta_shadow", "0.6454622536"),
                         ("call", 0.5, "gamma_shadow", "0.0389017072"),
                         ("call", -0.8, "log_path_gamma", "0.0417692176")):
        rows.append((f"G8 {w} {b} {key}", _v(*sh, w, b, key), p))
    rows += [
        ("G9 eta", _v("G9", "eta_coefficient"), "-0.05169458"),
        ("G9 eta FD", _v("G9", "eta_fd"), "-0.05169534"),
        ("G11 P_a", _v("G11", "P_a"), "36.88783434056"),
        ("G11 P_b", _v("G11", "P_b"), "14.48647284836"),
        ("G11 fixed", _v("G11", "fixed"), "751.8903437642"),
        ("G11 FI", _v("G11", "FI"), "729.4889822720"),
        ("G11 plug", _v("G11", "plug"), "862.3117038434"),
        ("G11 cap %", _v("G11", "cap", scale=pc), "15.6875290246"),
        ("G11 exact plug", _v("G11", "exact_plug"), "862.2231188135"),
        ("G11 exact cap %", _v("G11", "exact_cap", scale=pc), "15.6756444784"),
        ("G11 dcap bp", _v("G11", "dcap_bp"), "1.1885"),
        ("G11 plug 2.5%", _v("G11", "plug_2p5"), "862.2352324158"),
        ("G11 dcap bp 2.5%", _v("G11", "dcap_bp_2p5"), "0.1625"),
        ("G12 m* node", _v("G12", "node_1.15L", "m_star"), "0.9874110424"),
        ("G12 m* between", _v("G12", "between_1.17L", "m_star"), "0.9915684668"),
        ("G13 dC/dK", _v("G13", "dCdK_plug"), "-0.212257"),
        ("G13 blotter put b", _v("G13", "blotter", "put_iv_b"), "0.171929325378"),
        ("G13 blotter cap", _v("G13", "blotter", "cap_iv"), "0.149916285976"),
    ]
    for tag, (sig, p1, p2) in zip(("K_1.10L", "K_plug", "K_1.17L"),
                                  (("0.154270304177", "31.8744586042", "11.3097946325"),
                                   ("0.149916285976", "18.6839107027", "4.3976550235"),
                                   ("0.148907378936", "16.3145670515", "3.4392951982"))):
        rows.append((f"G13 sigma {tag}", _v("G13", tag, "sigma_L"), sig))
        rows.append((f"G13 S' {tag}", _v("G13", tag, "price_S_1.02"), p1))
        rows.append((f"G13 T' {tag}", _v("G13", tag, "price_T_0.5"), p2))
    rows += [
        ("G16 10% f''", _v("G16", "10pct_0.7", "min_f2"), "-1.973966e-4"),
        ("G16 10% f''h2", _v("G16", "10pct_0.7", "min_f2_h2"), "-1.096718"),
        ("G16 10% at K", _v("G16", "10pct_0.7", "at_K"), "596.304"),
        ("G16 0.5 f''", _v("G16", "5pct_0.5", "min_f2"), "-1.414165e-5"),
        ("G16 0.5 f''h2", _v("G16", "5pct_0.5", "min_f2_h2"), "-1.964245e-2"),
        ("G16 0.7 f''", _v("G16", "5pct_0.7", "min_f2"), "1.374230e-5"),
        ("G17 m0", _v("G17", "0.6_0.1", "m0"), "-0.964713"),
        ("G17 -DF", _v("G17", "0.6_0.1", "minus_DF"), "-0.958870"),
        ("G17 slope", _v("G17", "0.6_0.1", "slope_value"), "-5.843101e-3"),
        ("G17 convexity", _v("G17", "0.6_0.1", "convexity_value"), "-1.960209"),
        ("G17 0.4 slope", _v("G17", "0.4_0.2", "slope_value"), "-1.261260e-2"),
        ("G17 0.4 convexity", _v("G17", "0.4_0.2", "convexity_value"), "-33.65879"),
        ("G17b m0", _v("G17b", "m", 0), "-1.275"),
        ("G17b m1", _v("G17b", "m", 1), "-0.456"),
        ("G17b min f''", _v("G17b", "min_f2"), "2.4e-4"),
        ("G17b slope", _v("G17b", "slope_value"), "-0.316130"),
        ("G18 FI", _v("G18", "FI"), "729.4889822720"),
        ("G18 upper 0.70", _v("G18", "bounds_0.70", 1), "0.0144765804"),
    ]
    for kmin, p in zip((0.5, 0.3, 0.2), ("3.722266e-4", "1.534560e-6", "3.029498e-8")):
        rows.append((f"G18 upper {kmin}", _v("G18", "upper", kmin, "parity"), p))
    return rows


@pytest.mark.parametrize("label,value,printed", _printed_rows(), ids=lambda x: str(x)[:40])
def test_contract_printed_digits_are_documentation(label, value, printed):
    """S15: the contract's printed strings agree with the full-precision constants at their own
    printed precision (half a unit in the last printed digit, at least 4 ulp)."""
    half = 0.5 * 10.0 ** Decimal(printed).as_tuple().exponent
    atol = max(half * (1.0 + 1e-9), 4.0 * math.ulp(abs(float(printed))))
    assert_close(value, float(printed), atol=atol, label=label)
