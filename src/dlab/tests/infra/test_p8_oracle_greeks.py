"""Self-test of the Phase 8 Greeks-labs oracle ``dlab.tests._p8_oracle.greeks`` (sub-gate G0-greeks).

The oracle is the golden source for B7 (``greeks.regimes``, the shadow surfaces, the G1-G4 figure data), so it is
validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a
   synthetic source; allowed dlab imports: ``dlab.tests.{_helpers, _p5_oracle, _p6_oracle, _p7_oracle,
   oracles}``, of which the module uses none);
2. the contract §1.4 row of this domain: own BSM vs ``_p6_oracle.greeks_ladder`` at the P6 G8 shadow and G5
   clamp cells (rtol 1e-12), extended to a 200-cell random lattice and to the P6 G8 shadow goldens;
3. a second, independent method for every function family: every Greek against central differences of the
   next-lower analytic Greek (or of the price), parity identities, the GV-16 ultima against the naive form and
   an FD of volga at d2 ~ 0, the flip ratio from Greeks against its closed form (strike independence, both
   bases), the Helvia trio against ``_p6_oracle.greeks_ladder.helvia_grid``, the shadow ratio Greek form
   against its closed form and Gamma_sh against an FD along sigma(S), the band roots against brentq and the
   sign pattern, the timeline argmax against a bounded scalar polish;
4. the golden index: every GR-G id present with a provenance label, its ERRATA ids exist in specs/ERRATA.md,
   every stored constant is recomputed from the oracle (stored on numpy 2.5.5 / scipy 1.18.1; rtol 1e-11 across
   venvs, contract §1.4; argmax indices, counts and flags exactly), and the contract's printed digits agree at
   their own printed precision (they are documentation).

Measured runtime (numpy 2.5.5, laptop under concurrent load): the whole file ~3 s; the slowest test (the GR-G4
recompute) ~1 s.

Sources: Phase 8 interface contract §1.4, §8.2 (GR-G1 ... GR-G12), Appendix A, Appendix B; ERRATA GV-02, GV-03,
GV-04, GV-05, GV-08, GV-16, GV-17, GV-34.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys

import numpy as np
import pytest
from scipy.optimize import brentq, minimize_scalar

from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as P6
from dlab.tests._p8_oracle import greeks as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
V = {gid: G[gid].values for gid in G}


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB_PREFIXES = ("dlab.tests._helpers", "dlab.tests._p5_oracle", "dlab.tests._p6_oracle",
                         "dlab.tests._p7_oracle", "dlab.tests.oracles")


def _imports(source: str) -> set[str]:
    """Imported module names; ``from dlab.x import y`` records dlab.x.y; dynamic imports are recorded."""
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


def _allowed_dlab(name: str) -> bool:
    return any(name == p or name.startswith(p + ".") for p in ALLOWED_DLAB_PREFIXES)


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if _allowed_dlab(name) or top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_relative_dynamic_and_third_party_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.greeks import bsm\n"
           "from . import x\nimport dlab.greeks.regimes\nfrom dlab.tests import _p6_oracle\n"
           "from dlab.tests._p6_oracle import greeks_ladder\nfrom dlab.tests._helpers import assert_close\n"
           "import dlab.tests._p7_oracle.heston\nfrom dlab.tests import _p6_oraclex\n"
           "import pandas\nimport importlib\nm = importlib.import_module('dlab.vol')\n")
    assert _bad_imports(src) == [".", "<dynamic import>", "dlab.greeks.bsm", "dlab.greeks.regimes",
                                 "dlab.tests._p6_oraclex", "pandas"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert not _bad_imports(src), f"_p8_oracle/greeks.py imports {_bad_imports(src)}"
    assert not any(n.startswith("dlab") for n in _imports(src))


def test_oracle_has_no_banned_numpy_names():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert not re.search(r"np\.(trapz|trapezoid|math)\b|nansum|nanmean|factorial", src)


def test_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert not missing, missing
    assert len(set(O.__all__)) == len(O.__all__)


# --------------------------------------------------------------------------------------------- #
# 2. own BSM vs _p6_oracle.greeks_ladder (contract §1.4 row, rtol 1e-12)
# --------------------------------------------------------------------------------------------- #
#: own field -> P6 field (P6 has no dual_delta / dual_gamma)
_P6_MAP = {"V": "price", "delta": "delta", "gamma": "gamma", "vega": "vega", "theta": "theta", "rho": "rho",
           "epsilon": "epsilon", "rho_b": "rho_b", "vanna": "vanna", "volga": "volga", "charm": "charm",
           "veta": "veta", "speed": "speed", "zomma": "zomma", "color": "color", "ultima": "ultima",
           "d1": "d1", "d2": "d2"}


def _compare_p6(S, K, T, r, q, sig, right, *, rtol, atol=0.0, label=""):
    own = O.bsm_greeks(S, K, T, r, r - q, sig, right)
    ref = P6.bs_greeks(S, K, T, r, sig, q, right)
    for k, k6 in _P6_MAP.items():
        assert_close(own[k], ref[k6], rtol=rtol, atol=atol, label=f"{label} {right} {k}")


@pytest.mark.parametrize("right", ["call", "put"])
def test_own_bsm_matches_p6_oracle_at_the_g8_shadow_cell(right):
    s = P6.GOLDENS["G8"].setup
    _compare_p6(s["S"], s["K"], s["T"], s["r"], s["q"], s["sigma"], right, rtol=1e-12, label="P6 G8")


@pytest.mark.parametrize("right", ["call", "put"])
def test_own_bsm_matches_p6_oracle_at_the_g5_clamp_cell(right):
    s = P6.GOLDENS["G5"].setup
    for S in (s["S"], s["S_off"] * 0.995):
        _compare_p6(S, s["K"], s["tau"], s["r"], s["q"], s["sigma"], right, rtol=1e-12, atol=1e-300,
                    label=f"P6 G5 S={S}")
    if right == "call":
        g = O.bsm_greeks(s["S"], s["K"], s["tau"], s["r"], 0.0, s["sigma"])
        for k in ("delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "speed", "color"):
            assert_close(g[k], P6.GOLDENS["G5"].values[k], rtol=1e-11, label=f"G5 {k}")


def test_own_bsm_matches_p6_oracle_on_a_random_lattice():
    rng = np.random.default_rng(20261130)
    n = 200
    S = 100.0 * np.exp(rng.uniform(-0.4, 0.4, n))
    T = rng.uniform(0.01, 3.0, n)
    r = rng.uniform(-0.02, 0.08, n)
    q = rng.uniform(-0.03, 0.06, n)
    sig = rng.uniform(0.05, 0.8, n)
    right = np.where(rng.uniform(size=n) < 0.5, "call", "put")
    own = O.bsm_greeks(S, 100.0, T, r, r - q, sig, right)
    ref = P6.bs_greeks(S, 100.0, T, r, sig, q, right)
    for k, k6 in _P6_MAP.items():
        scale = np.max(np.abs(ref[k6]))
        assert_close(own[k], ref[k6], rtol=1e-11, atol=1e-13 * scale, label=f"lattice {k}")


@pytest.mark.parametrize("right", ["call", "put"])
def test_shadow_greeks_reproduce_the_p6_g8_goldens(right):
    s, vals = P6.GOLDENS["G8"].setup, P6.GOLDENS["G8"].values
    g = O.bsm_greeks(s["S"], s["K"], s["T"], s["r"], s["r"] - s["q"], s["sigma"], right)
    for k in ("delta", "gamma", "vega", "vanna", "volga"):
        assert_close(g[k], vals["base"][right][k], rtol=1e-12, label=f"G8 base {k}")
    for beta in s["betas"]:
        sh = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=s["S"], beta=beta)
        for k in ("delta_shadow", "gamma_shadow"):
            assert_close(sh[k], vals["shadow"][right][beta][k], rtol=1e-12, label=f"G8 {beta} {k}")


def test_shadow_greeks_match_p6_shadow_on_the_helvia_grid():
    h = O.helvia_grid()
    g = h["raw"]
    for beta in (-0.8, -2.0, 0.5):
        own = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=h["SS"], beta=beta)
        ref = P6.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=h["SS"], beta=beta)
        for k in ("delta_shadow", "gamma_shadow"):
            assert_close(own[k], ref[k], rtol=1e-14, atol=1e-18, label=f"helvia shadow {beta} {k}")


# --------------------------------------------------------------------------------------------- #
# 3. second methods
# --------------------------------------------------------------------------------------------- #
_FD_CELLS = [(105.0, 100.0, 0.4, 0.05, 0.03, 0.25), (88.0, 100.0, 20 / 252, 0.04, 0.03, 0.18),
             (100.0, 100.0, 1.5, 0.0, 0.0, 0.3), (120.0, 100.0, 0.8, 0.02, -0.01, 0.45)]


def _fd(f, x, h):
    """Five-point central difference (truncation O(h^4))."""
    return (-f(x + 2 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2 * h)) / (12.0 * h)


@pytest.mark.parametrize("cell", _FD_CELLS)
@pytest.mark.parametrize("right", ["call", "put"])
def test_every_greek_matches_central_differences(cell, right):
    S, K, T, r, b, sig = cell
    q = r - b

    def g(S=S, K=K, T=T, r=r, b=b, sig=sig):
        return O.bsm_greeks(S, K, T, r, b, sig, right)

    base = g()
    hS, hs, hT, hr, hK = 1e-3 * S, 1e-5, 1e-6, 1e-6, 1e-3 * K
    checks = {
        "delta": _fd(lambda x: g(S=x)["V"], S, hS),
        "gamma": _fd(lambda x: g(S=x)["delta"], S, hS),
        "vega": _fd(lambda x: g(sig=x)["V"], sig, hs),
        "theta": -_fd(lambda x: g(T=x)["V"], T, hT),
        "rho": _fd(lambda x: g(r=x, b=x - q)["V"], r, hr),          # q fixed (GV-02)
        "epsilon": _fd(lambda x: g(b=r - x)["V"], q, hr),
        "rho_b": _fd(lambda x: g(r=x)["V"], r, hr),                 # b fixed (GV-02)
        "dual_delta": _fd(lambda x: g(K=x)["V"], K, hK),
        "dual_gamma": _fd(lambda x: g(K=x)["dual_delta"], K, hK),
        "vanna": _fd(lambda x: g(sig=x)["delta"], sig, hs),
        "volga": _fd(lambda x: g(sig=x)["vega"], sig, hs),
        "charm": -_fd(lambda x: g(T=x)["delta"], T, hT),
        "veta": -_fd(lambda x: g(T=x)["vega"], T, hT),
        "speed": _fd(lambda x: g(S=x)["gamma"], S, hS),
        "zomma": _fd(lambda x: g(sig=x)["gamma"], sig, hs),
        "color": -_fd(lambda x: g(T=x)["gamma"], T, hT),
        "ultima": _fd(lambda x: g(sig=x)["volga"], sig, hs),
    }
    for k, fd in checks.items():
        scale = max(abs(base[k]), 1e-3 * abs(base["V"]) / S ** 2, 1e-12)
        assert_close(base[k], fd, atol=2e-6 * scale, rtol=2e-6, label=f"{cell} {right} {k}")


def test_parity_and_call_put_identities():
    S = np.linspace(60.0, 140.0, 41)
    for (T, r, b, sig) in ((0.5, 0.05, 0.02, 0.2), (20 / 252, 0.0, 0.0, 0.18)):
        c = O.bsm_greeks(S, 100.0, T, r, b, sig, "call")
        p = O.bsm_greeks(S, 100.0, T, r, b, sig, "put")
        E, DF = math.exp((b - r) * T), math.exp(-r * T)
        assert_close(c["V"] - p["V"], S * E - 100.0 * DF, rtol=1e-12, atol=1e-12)
        assert_close(c["delta"] - p["delta"], E, rtol=1e-13, atol=1e-15)
        assert_close(c["dual_delta"] - p["dual_delta"], -DF, rtol=1e-13, atol=1e-15)
        for k in ("gamma", "vega", "vanna", "volga", "speed", "zomma", "ultima", "dual_gamma"):
            assert_close(c[k], p[k], rtol=1e-13, atol=1e-300, label=k)
        assert_close(c["vega"], c["gamma"] * S * S * sig * T, rtol=1e-13)   # nu = Gamma S^2 sigma tau
        assert_close(c["rho_b"], -T * c["V"], rtol=1e-15, atol=1e-300)
        assert_close(c["rho"] + c["epsilon"], c["rho_b"], rtol=1e-10, atol=1e-12)


def test_ultima_gv16_form_equals_naive_form_and_is_finite_at_d2_zero():
    S = np.linspace(80.0, 120.0, 21)
    g = O.bsm_greeks(S, 100.0, 0.5, 0.03, 0.01, 0.25)
    d1, d2, sig = g["d1"], g["d2"], 0.25
    ok = np.abs(d1 * d2) > 1e-3
    naive = g["volga"] / sig * (d1 * d2 - d1 / d2 - d2 / d1 - 1.0)
    assert_close(g["ultima"][ok], naive[ok], rtol=1e-9)
    # d2 = 0 exactly: S = K e^{-(b - sigma^2/2) tau}
    T, b = 0.5, 0.01
    S0 = 100.0 * math.exp(-(b - 0.5 * sig * sig) * T)
    g0 = O.bsm_greeks(S0, 100.0, T, 0.03, b, sig)
    assert abs(g0["d2"]) < 1e-12 and math.isfinite(g0["ultima"])
    h = 1e-5
    fd = (O.bsm_greeks(S0, 100.0, T, 0.03, b, sig + h)["volga"]
          - O.bsm_greeks(S0, 100.0, T, 0.03, b, sig - h)["volga"]) / (2 * h)
    assert_close(g0["ultima"], fd, rtol=1e-6)


def test_regular_domain_and_right_validation():
    g = O.bsm_greeks(np.array([100.0, 0.0, 100.0, 100.0]), 100.0, np.array([0.5, 0.5, 0.0, 0.5]), 0.0, 0.0,
                     np.array([0.2, 0.2, 0.2, 0.0]))
    assert math.isfinite(g["V"][0]) and np.all(np.isnan(g["V"][1:]))
    assert isinstance(O.bsm_greeks(100.0, 100.0, 0.5, 0.0, 0.0, 0.2)["gamma"], float)
    with pytest.raises(ValueError):
        O.bsm_greeks(100.0, 100.0, 0.5, 0.0, 0.0, 0.2, "straddle")
    with pytest.raises(ValueError):
        O.bsm_greeks(100.0, 100.0, 0.5, 0.0, 0.0, 0.2, 2)


# --- flip heuristic ---------------------------------------------------------------------------- #
@pytest.mark.parametrize("basis,factor", [("mean_vs_sd", 1.0), ("sd_vs_sd", math.sqrt(2.0))])
def test_flip_ratio_from_greeks_equals_the_closed_form_on_random_single_options(basis, factor):
    rng = np.random.default_rng(7)
    n = 300
    S = 7500.0 * np.exp(rng.uniform(-0.1, 0.1, n))
    K = 7500.0 * np.exp(rng.uniform(-0.05, 0.05, n))
    sess = np.exp(rng.uniform(np.log(0.5), np.log(120.0), n))
    r = rng.uniform(-0.01, 0.05, n)
    b = rng.uniform(-0.02, 0.05, n)
    sig = rng.uniform(0.1, 0.4, n)
    d = rng.uniform(0.5, 4.0, n)
    right = np.where(rng.uniform(size=n) < 0.5, "call", "put")
    R = O.option_flip_ratio(S, K, sess, r, b, sig, right, d=d, basis=basis)
    ss = O.sigma_sigma_from_d(d)
    dt = 1.0 / 252.0
    closed = factor * sig * math.sqrt(dt) / (2.0 * (sess / 252.0) * ss)
    assert_close(R, closed, rtol=1e-12)
    assert_close(O.flip_tau(sig, sigma_sigma=ss, dt=dt, basis=basis), factor * sig * math.sqrt(dt) / (2 * ss),
                 rtol=1e-15)
    # R(tau*) = 1
    tau_star = O.flip_tau_sessions(sig, d, basis=basis)
    assert_close(O.option_flip_ratio(S, K, tau_star, r, b, sig, right, d=d, basis=basis), 1.0, rtol=1e-12)


def test_flip_sessions_nine_over_d_and_basis_rules():
    d = np.array([0.5, 1.0, 2.25, 3.0, 9.0])
    assert_close(O.flip_tau_sessions(0.18, d), 9.0 / d, rtol=1e-14)
    assert_close(O.flip_tau_sessions(0.18, d, basis="sd_vs_sd"), math.sqrt(2.0) * 9.0 / d, rtol=1e-14)
    assert_close(O.d_from_tau_star(0.18, O.flip_tau_sessions(0.18, d)), d, rtol=1e-14)
    assert_close(O.sigma_sigma_from_d(1.0), 0.01 * math.sqrt(252.0), rtol=1e-15)
    with pytest.raises(ValueError):
        O.flip_ratio(1.0, 1.0, 100.0, 0.2, sigma_sigma=0.3, dt=1 / 252, basis="mean")
    assert np.isnan(O.flip_ratio(1e-3, 0.0, 100.0, 0.2, sigma_sigma=0.3, dt=1 / 252))


def test_regime_map_shape_flip_line_and_dominance():
    S = np.linspace(7200.0, 7800.0, 25)
    y = np.array([1.0, 2.0, 4.0, 8.0, 16.0])
    m = O.regime_map(S, 7500.0, 0.0, 0.0, 0.18, sessions_grid=y, d=2.25)
    assert m["R"].shape == (5, 25)
    assert_close(m["flip_sessions"], 4.0, rtol=1e-14)
    assert_close(m["R"], np.broadcast_to((4.0 / y)[:, None], (5, 25)), rtol=1e-12)
    assert m["gamma_dominates"][:2].all() and not m["gamma_dominates"][3:].any()


def test_position_flip_ratio_linear_for_flat_sigma_common_expiry():
    S = np.linspace(7200.0, 7800.0, 241)
    legs = ((7300.0, 0.18, 2.0, 7.0), (7500.0, 0.18, -1.0, 7.0, "put"), (7700.0, 0.18, 0.5, 7.0))
    assert_close(O.position_flip_ratio(S, legs, sigma=0.18, d=2.25), 9.0 / 2.25 / 7.0, rtol=1e-9)


# --- Helvia trio --------------------------------------------------------------------------------- #
def test_helvia_trio_matches_the_p6_oracle_grid():
    own, ref = O.helvia_grid(), P6.helvia_grid()
    for k in ("volga_usd", "vanna_futures", "charm_futures"):
        assert_close(own[k], ref[k], rtol=1e-12, atol=1e-12 * np.max(np.abs(ref[k])), label=k)
    t = O.helvia_trio()
    for k in ("volga_min", "volga_min_S", "volga_min_sessions", "vanna_futures_min", "vanna_futures_max",
              "charm_futures_first_min", "charm_futures_first_max"):
        assert_close(t[k], ref[k], rtol=1e-12, label=k)
    assert_close(t["flow_S_lo"], -ref["vanna_futures"][0, t["flow_index"]], rtol=1e-12)


def test_display_trio_matches_the_p6_display_transcription():
    g = O.bsm_greeks(np.array([7300.0, 7600.0]), 7500.0, 10 / 252, 0.0, 0.0, 0.18)
    own = O.display_trio(g, units=-100000.0, futures_multiplier=50.0)
    ref = P6.display(g, spot=np.array([7300.0, 7600.0]), units=-100000.0, time_basis=252.0,
                     futures_multiplier=50.0)
    assert_close(own["volga_usd"], ref["volga"], rtol=1e-15)
    assert_close(own["vanna_futures"], ref["vanna_futures"], rtol=1e-15)
    assert_close(own["charm_futures"], ref["charm_futures"], rtol=1e-15)


# --- shadow ------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("beta", [-0.8, -2.0, 0.6])
def test_shadow_ratio_greek_form_equals_closed_form(beta):
    r = O.shadow_ratio_grid(beta)
    assert_close(r["ratio"], r["closed"], rtol=1e-12, atol=1e-12)
    rng = np.random.default_rng(11)
    S = 100.0 * np.exp(rng.uniform(-0.3, 0.3, 100))
    T = rng.uniform(0.02, 2.0, 100)
    g = O.bsm_greeks(S, 100.0, T, 0.03, 0.01, 0.22)
    sh = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=S, beta=beta)
    assert_close(sh["gamma_shadow"] / g["gamma"], O.shadow_ratio_closed(g["d1"], g["d2"], T, beta),
                 rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("S,n", O.SHADOW_CELLS)
def test_shadow_cell_matches_a_finite_difference_along_the_linear_vol_path(S, n):
    beta, K, sig, T = -0.8, 7500.0, 0.18, n / 252.0

    def V(x):
        return O.bsm_price(x, K, T, 0.0, 0.0, sig + beta * (x - S) / S)

    h = 0.05
    c = O.shadow_cell(S, n, beta)
    assert_close(c["delta_shadow"], (V(S + h) - V(S - h)) / (2 * h), rtol=1e-7)
    assert_close(c["gamma_shadow"], (V(S + h) - 2 * V(S) + V(S - h)) / h ** 2, rtol=2e-5)
    assert_close(c["gamma_shadow_units"], -100000.0 * c["gamma_shadow"], rtol=1e-15)


@pytest.mark.parametrize("tau", [0.25, 1.0, 2.0])
def test_shadow_band_roots_match_brentq_and_the_sign_pattern(tau):
    lo, hi = O.shadow_band_roots(tau)

    def ratio(x):
        g = O.bsm_greeks(7500.0 * math.exp(x), 7500.0, tau, 0.0, 0.0, 0.18)
        sh = O.shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"],
                             spot=7500.0 * math.exp(x), beta=-0.8)
        return sh["gamma_shadow"] / g["gamma"]

    for root in (lo, hi):
        ref = brentq(ratio, root - 0.02, root + 0.02, xtol=1e-14)
        assert_close(root, ref, atol=1e-10)
    assert ratio(0.5 * (lo + hi)) < 0.0 and ratio(lo - 0.01) > 0.0 and ratio(hi + 0.01) > 0.0
    assert math.isnan(O.shadow_band_roots(tau, beta=0.8)[0])   # s > 0, s sigma tau < 4: no band


# --- timeline -------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("m", [0.95, 1.05])
def test_timeline_argmax_brackets_the_continuous_maximum(m):
    tl = O.timeline(7500.0 * m)
    n = tl["sessions"]
    for name, key in (("volga", "volga_usd"), ("vanna", "vanna_futures"), ("charm", "charm_futures")):
        k = tl[f"{name}_argmax_index"]

        def neg(lx, key=key):
            g = O.bsm_greeks(7500.0 * m, 7500.0, math.exp(lx) / 252.0, 0.0, 0.0, 0.18)
            return -abs(float(O.display_trio(g, units=-100000.0, futures_multiplier=50.0)[key]))

        res = minimize_scalar(neg, bounds=(math.log(n[k - 1]), math.log(n[k + 1])), method="bounded",
                              options={"xatol": 1e-12})
        assert n[k - 1] <= math.exp(res.x) <= n[k + 1]
        assert_close(-res.fun, tl[f"{name}_max"], rtol=1e-6)
        assert_close(tl[f"{name}_normalized"].max(), 1.0, rtol=1e-15)
    assert tl["dominant"].shape == n.shape and set(np.unique(tl["dominant"])) <= {"volga", "vanna", "charm"}
    assert tl["narrative_supported"] is False


def test_band_max_charm_peaks_at_the_session_floor():
    bt = O.band_timeline(0.05)
    assert bt["charm_argmax_index"] == 0
    assert np.all(np.diff(bt["charm"][:200]) < 0.0)   # 1/tau growth toward the floor (GV-03)


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
_ERRATA_IDS = set(re.findall(r"^\*\*([A-Z]{2}-\d+)\*\*", (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8"),
                             flags=re.M))


def test_golden_index_covers_every_gr_id_with_labels_and_errata():
    assert O.APPENDIX_A_IDS == tuple(f"GR-G{i}" for i in range(1, 13))
    assert set(O.RECOMPUTABLE) == {g for g in G if G[g].values}
    for gid, g in G.items():
        assert g.label and g.where.startswith("§8.2"), gid
        missing = [e for e in g.errata if e not in _ERRATA_IDS]
        assert not missing, (gid, missing)
    with pytest.raises(KeyError):
        O.recompute_golden("GR-G6")


def _leaves(obj, path=""):
    if isinstance(obj, dict) or hasattr(obj, "items"):
        for k, v in obj.items():
            yield from _leaves(v, f"{path}/{k}")
    elif isinstance(obj, (tuple, list)):
        for i, v in enumerate(obj):
            yield from _leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


@pytest.mark.parametrize("gid", sorted(O.RECOMPUTABLE))
def test_golden_constants_recompute_from_the_oracle(gid):
    stored = dict(_leaves(G[gid].values))
    new = dict(_leaves(O.recompute_golden(gid)))
    assert stored and set(new) == set(stored), set(new) ^ set(stored)
    for k, v in stored.items():
        if isinstance(v, (bool, str)) or isinstance(new[k], (bool, str)):
            assert new[k] == v and type(new[k]) is type(v), (gid, k)
        elif isinstance(v, int):
            assert isinstance(new[k], int) and new[k] == v, (gid, k)
        else:
            assert_close(new[k], v, rtol=1e-11, atol=1e-300, label=f"{gid} {k}")


def _printed(value, printed):
    """Compare at half a unit of the printed string's last digit."""
    mant, _, exp = printed.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    scale = 10.0 ** int(exp) if exp else 1.0
    assert_close(value, float(printed), atol=0.5 * 10.0 ** -decimals * scale * (1 + 1e-9), rtol=4e-16,
                 label=printed)


_A20 = V["GR-G7"]["atm_n20_call"]
_A60 = V["GR-G7"]["atm_n60_call"]
_A1 = V["GR-G7"]["atm_n1_call"]
_OFF = V["GR-G7"]["SK0.9_n20_r.04_b.03_call"]
_G7_ORDER = ("V", "delta", "gamma", "vega", "theta", "vanna", "volga", "charm", "veta", "speed", "zomma",
             "color", "ultima")
_G4 = V["GR-G4"]


@pytest.mark.parametrize("value,printed", [
    # GR-G1
    *zip(V["GR-G1"]["tau_star_sessions_mean"], ("9.000000", "4.000000", "3.000000")),
    *zip(V["GR-G1"]["tau_star_sessions_sd"], ("12.727922", "5.656854", "4.242641")),
    (V["GR-G1"]["d_for_4_sessions_mean"], "2.25"), (V["GR-G1"]["d_for_4_sessions_sd"], "3.181981"),
    (V["GR-G1"]["sigma_sigma_2.25"], "0.357176"),
    # GR-G2
    *[(x, p) for key, p in (("R_2s", "2"), ("R_4s", "1"), ("R_10s", "0.4")) for x in V["GR-G2"][key]],
    # GR-G3
    *zip(V["GR-G3"]["spread_flat"], ("1.000000",) * 4),
    *zip(V["GR-G3"]["spread_per_leg"], ("0.857351", "0.492777", "1.830299", "1.246720")),
    *zip(V["GR-G3"]["calendar"], ("0.076589", "0.374777", "0.375206", "0.086492")),
    # GR-G4
    (_G4["0.95"]["volga_argmax_sessions"], "20.3963"), (_G4["0.95"]["vanna_argmax_sessions"], "21.5879"),
    (_G4["0.95"]["charm_argmax_sessions"], "6.8588"), (_G4["1.05"]["volga_argmax_sessions"], "18.4579"),
    (_G4["1.05"]["vanna_argmax_sessions"], "17.6659"), (_G4["1.05"]["charm_argmax_sessions"], "6.1369"),
    (_G4["ratio_scan"]["min"], "0.94"), (_G4["ratio_scan"]["max"], "1.04"),
    # GR-G5
    (V["GR-G5"]["volga_min"], "-22390.317252"), (V["GR-G5"]["volga_min_S"], "7800"),
    (V["GR-G5"]["volga_min_sessions"], "11.9085"), (V["GR-G5"]["vanna_futures_min"], "-28.005126"),
    (V["GR-G5"]["vanna_futures_max"], "26.580640"), (V["GR-G5"]["charm_futures_first_min"], "-239.225763"),
    (V["GR-G5"]["charm_futures_first_max"], "244.715616"), (V["GR-G5"]["flow_S_lo"], "20.2069"),
    (V["GR-G5"]["flow_S_hi"], "-20.2615"),
    # GR-G7 (ATM n 20, n 60, n 1, S/K .9 r .04 b .03)
    *[(_A20[k], p) for k, p in zip(_G7_ORDER, (
        "2.02278986423", "0.510113949321", "0.0786471951381", "11.2353135912", "-12.7408456124",
        "0.0561765679558", "-0.0401261199684", "-0.0637042280619", "-70.7369726042", "-0.00117970792707",
        "-0.437209744718", "0.49579585051", "-0.222779581142"))],
    *[(_A60[k], p) for k, p in zip(_G7_ORDER, (
        "3.50282426094", "0.517514121305", "0.0453777984636", "19.447627913", "-7.3512033511",
        "0.0972381395648", "-0.208367441925", "-0.0367560167555", "-40.7612557242", "-0.000680666976954",
        "-0.252585071051", "0.0954771568573", "-1.15536439127"))],
    (_A1["gamma"], "0.351828366041"), (_A1["charm"], "-0.284980976493"), (_A1["color"], "44.331799026"),
    (_OFF["delta"], "0.0224407449309"), (_OFF["gamma"], "0.0116929491661"), (_OFF["vanna"], "0.609584295163"),
    (_OFF["volga"], "30.9954866298"), (_OFF["charm"], "-0.722615146013"), (_OFF["ultima"], "193.346178967"),
    # GR-G8
    (V["GR-G8"]["s-0.8"]["ratio_min"], "0.635475"), (V["GR-G8"]["s-0.8"]["ratio_max"], "1.378443"),
    (V["GR-G8"]["s-2"]["ratio_min"], "0.211026"), (V["GR-G8"]["s-2"]["ratio_max"], "2.060051"),
    # GR-G9
    (V["GR-G9"]["S7500_n5"]["gamma"], "2.097764187074e-3"),
    (V["GR-G9"]["S7500_n5"]["gamma_shadow"], "2.091766293960e-3"),
    (V["GR-G9"]["S7500_n5"]["delta"], "0.505057381019"), (V["GR-G9"]["S7500_n5"]["delta_shadow"], "0.460105291296"),
    (V["GR-G9"]["S7500_n5"]["gamma_shadow_units"], "-209.176629"),
    (V["GR-G9"]["S7350_n20"]["gamma_shadow"], "8.157360044896e-4"),
    (V["GR-G9"]["S7350_n20"]["delta_shadow"], "0.270688461190"),
    (V["GR-G9"]["S7650_n1"]["gamma_shadow"], "1.172534484306e-3"),
    (V["GR-G9"]["S7650_n1"]["delta_shadow"], "0.955789406604"),
    # GR-G11
    *zip(V["GR-G11"]["tau0.25"], ("-0.267882", "-0.182118")),
    *zip(V["GR-G11"]["tau1"], ("-0.311905", "-0.138095")),
    *zip(V["GR-G11"]["tau2"], ("-0.350019", "-0.099981")),
])
def test_contract_printed_digits_agree_at_their_precision(value, printed):
    _printed(value, printed)


def test_golden_flags_and_indices():
    """GR-G4 narrative False and band charm on the floor; GR-G8 no negative cells; GR-G5 volga on the S edge."""
    assert _G4["0.95"]["narrative_supported"] is False and _G4["1.05"]["narrative_supported"] is False
    assert _G4["band_0.05"]["charm_argmax_index"] == 0
    assert V["GR-G8"]["s-0.8"]["negative_cells"] == 0 and V["GR-G8"]["s-2"]["negative_cells"] == 0
    assert_close(V["GR-G5"]["volga_min_S"], 7800.0, atol=1e-9)
    lo, hi = V["GR-G3"]["spread_flat_range"]
    assert_close([lo, hi], [1.0, 1.0], rtol=1e-12)
