"""Self-test of the Phase 7 Heston oracle ``dlab.tests._p7_oracle.heston`` (contract §1.4, sub-gate G0-heston).

The oracle is the golden source of B3 (``models.heston`` extensions), B6 (recalibration goldens) and the Heston
quote data of B4, so it is validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the repository Lewis oracle, the P5
   oracle and ``_helpers`` would be allowed, none is used by the module itself);
2. the contract §1.4 table rows of this domain: the vectorized Lewis (composite GL) pricer vs the repository's
   ``oracles.heston_lewis`` at the HE-G2 point (K 70..130, 1e-11·S), the closed-form CF vs the Riccati ODE at
   τ .5 / 10 / 30 and five complex z (rtol 1e-9), Forde-Jacquier σ∞ closed form vs −8 min Λ (rtol 1e-10), the CIR
   Var(∫v) closed form vs the integral of Cov(v_s, v_t) (rtol 1e-12) and E∫v vs −d ln L/ds at 0 (rtol 1e-9);
3. further second methods and identities behind §4.2 / §7.2: CF factorization, GL vs adaptive quad, the
   automatic upper limit at short τ, analytic vs FD dv0 / dtheta, homogeneity, time scaling, ρ_r + ε = −τV,
   the Euler identity, the ξ = 0 closed forms and the one-sided dxi by two methods, Forde-Jacquier behaviour,
   ρ = 0 symmetry, Eq. 27, the original-form trap (per-τ NaN pattern), the recalibration ladders, and the Monte
   Carlo reference loop (stream layout, batch invariance, coupling, martingale control, CF agreement, the HE-G10
   variance-reduction floors; the HP-32 coupled step-bias ladder as ``slow``);
4. the golden index: every Appendix A id of this domain is present with a provenance label and its ERRATA ids
   exist in specs/ERRATA.md; every stored value is recomputed from the oracle's functions (rtol 1e-11 for closed
   forms and direct prices; finite-difference values at the looser tolerances stated per id because their
   roundoff differs between BLAS / numpy builds); the contract's printed digits are documentation, compared at
   their printed precision only.

Sources: Phase 7 interface contract §1.4, §4.2, §7.2, Appendix A, Appendix B; ERRATA HP-01, HP-03, HP-14, HP-22,
HP-28, HP-32, MS-02, MS-27, GV-02.
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys
from collections.abc import Mapping

import numpy as np
import pytest

from dlab.tests._helpers import assert_close, assert_mc_within, bonferroni_z
from dlab.tests._p7_oracle import heston as O
from dlab.tests.oracles.heston_lewis import heston_call_lewis

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
P_MS02 = {"kappa": 2.0, "theta": 0.04, "xi": 0.4, "rho": -0.7, "v0": 0.04}
G5 = O.G5_POINT
G5_PAR = tuple(G5[k] for k in O.PARAM_NAMES)
G5_K = np.asarray(G5["K"])


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests.oracles.heston_lewis", "dlab.tests._p5_oracle", "dlab.tests._helpers"}


def _imports(source: str) -> set[str]:
    """Imported module names; ``from dlab.x import y`` records dlab.x.y; relative and dynamic imports are
    recorded as such."""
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
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom dlab.models import heston\n"
           "from . import x\nimport dlab.vol\nfrom dlab.tests.oracles import heston_lewis\n"
           "import pandas\nimport importlib\nm = importlib.import_module('dlab.vol')\n")
    assert _bad_imports(src) == [".", "<dynamic import>", "dlab.models.heston", "dlab.vol", "pandas"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    src = pathlib.Path(O.__file__).read_text(encoding="utf-8")
    assert not _bad_imports(src), f"heston oracle imports {_bad_imports(src)}"
    assert not any(n.startswith("dlab") for n in _imports(src))


# --------------------------------------------------------------------------------------------- #
# 2. contract §1.4 table rows
# --------------------------------------------------------------------------------------------- #
def test_gl_lewis_pricer_matches_repository_lewis_oracle_at_the_he_g2_point():
    """§1.4 row: vectorized Lewis Heston vs oracles.heston_lewis at the HE-G2 point (K 70..130), 1e-11·S
    (measured 9.06e-14 by the readers)."""
    K = np.arange(70.0, 130.0 + 1e-9, 5.0)
    S, T, r, q = G5["S"], G5["T"], G5["r"], G5["q"]
    ref = np.asarray(heston_call_lewis(S, K, T, r, q, *G5_PAR), dtype=float)
    assert_close(O.heston_call_gl(S, K, T, r, q, *G5_PAR), ref, atol=1e-11 * S, label="GL vs Lewis oracle")


@pytest.mark.parametrize("tau", [0.5, 10.0, 30.0])
def test_closed_form_cf_matches_the_riccati_ode(tau):
    """§1.4 row: closed-form CF vs solve_ivp DOP853 (rtol 1e-12) at five complex z, rtol 1e-9."""
    for z in (0.3 - 0.5j, 3.0 - 0.5j, 17.0 - 0.5j, 1.0 + 0.0j, 5.0 - 1.0j):
        a = complex(O.cf_closed(z, tau, **P_MS02))
        b = O.cf_ode(z, tau, **P_MS02)
        assert abs(a - b) <= 1e-9 * max(1.0, abs(b)), (tau, z, a, b)


@pytest.mark.parametrize("name", list(O.G7_SETS))
def test_forde_jacquier_closed_form_equals_minus_eight_min_lambda(name):
    """§1.4 row: σ∞ closed form vs √(−8 min Λ(p)), rtol 1e-10; p* in (0, 1)."""
    k, th, xi, rho, _ = O.G7_SETS[name]
    s_min, p_star = O.fj_sigma_inf_by_min(k, th, xi, rho)
    assert_close(O.fj_sigma_inf(k, th, xi, rho), s_min, rtol=1e-10, label=name)
    assert 0.0 < p_star < 1.0


@pytest.mark.parametrize("cell", [(2.0, 0.04, 0.4, 0.04, 1.0), (2.0, 0.04, 0.4, 0.09, 1.0),
                                  (1.0, 0.04, 0.8, 0.02, 0.25), (0.5, 0.06, 1.2, 0.03, 5.0)])
def test_cir_moments_closed_form_vs_integral_and_laplace(cell):
    """§1.4 row: Var(∫v) closed form vs the integral of Cov(v_s, v_t) (rtol 1e-12); E∫v vs −d ln L/ds at 0
    (rtol 1e-9). Cells with v0 = θ and v0 ≠ θ."""
    kappa, theta, xi, v0, T = cell
    assert_close(O.int_var_var(kappa, theta, xi, v0, T), O.int_var_var_by_integral(kappa, theta, xi, v0, T),
                 rtol=1e-12, label="Var int v")
    assert_close(O.int_var_mean_from_laplace(kappa, theta, xi, v0, T), O.int_var_mean(kappa, theta, v0, T),
                 rtol=1e-9, label="E int v")
    assert_close(O.cir_laplace(0.0, kappa, theta, xi, v0, T), 1.0, rtol=1e-15, label="L(0)")


def test_hp03_variance_form_at_v0_equal_theta():
    """Var∫v at v0 = θ reduces to ERRATA HP-03's ξ²θ/κ²[T − 2(1 − e^{−κT})/κ + (1 − e^{−2κT})/(2κ)]."""
    k, th, xi, T = 2.0, 0.04, 0.4, 1.0
    hp03 = xi**2 * th / k**2 * (T - 2 * (1 - math.exp(-k * T)) / k + (1 - math.exp(-2 * k * T)) / (2 * k))
    assert_close(O.int_var_var(k, th, xi, th, T), hp03, rtol=1e-13, label="HP-03 form")


# --------------------------------------------------------------------------------------------- #
# 3. second methods and identities
# --------------------------------------------------------------------------------------------- #
def test_cf_factorization_and_original_form_agree_where_no_branch_is_crossed():
    u = np.linspace(0.01, 50.0, 7) - 0.5j
    C, D = O.cd_closed(u, 0.5, 2.0, 0.04, 0.5, -0.7)
    for v0 in (0.01, 0.03, 0.09):
        assert_close(np.abs(np.exp(C + D * v0) - O.cf_closed(u, 0.5, 2.0, 0.04, 0.5, -0.7, v0)), 0.0,
                     atol=1e-15, label=f"factorization v0={v0}")
    small = np.linspace(0.0, 5.0, 11) - 0.5j
    a, b = O.cf_original(small, 0.1, **P_MS02), O.cf_closed(small, 0.1, **P_MS02)
    assert_close(np.abs(a - b), 0.0, atol=1e-12, label="original = stable at tau .1, |u| <= 5")


def test_gl_matches_adaptive_quad_up_to_long_maturities():
    K = np.array([80.0, 100.0, 125.0])
    for T in (0.25, 1.0, 10.0, 30.0, 60.0):
        gl = O.heston_call_gl(100.0, K, T, 0.0, 0.0, **P_MS02)
        qd = [O.heston_call_quad(100.0, k, T, 0.0, 0.0, **P_MS02) for k in K]
        assert_close(gl, qd, atol=1e-11 * 100.0, label=f"T={T}")


@pytest.mark.parametrize("T", [1.0 / 365.0, 7.0 / 365.0])
def test_auto_upper_limit_prices_short_maturities(T):
    """U=None sizes the GL range from the CF decay; the default U = 400 is not enough at one day."""
    K = np.array([90.0, 100.0, 110.0])
    ref = np.asarray(heston_call_lewis(100.0, K, T, 0.03, 0.01, *G5_PAR), dtype=float)
    assert_close(O.heston_call_gl(100.0, K, T, 0.03, 0.01, *G5_PAR, U=None), ref, atol=1e-11 * 100.0,
                 label="auto U")
    assert O.auto_upper_limit(T, *G5_PAR) > 400.0


def test_puts_by_parity_and_input_checks():
    S, T, r, q = G5["S"], G5["T"], G5["r"], G5["q"]
    c = O.heston_price_gl(S, G5_K, T, r, q, "call", *G5_PAR)
    p = O.heston_price_gl(S, G5_K, T, r, q, "put", *G5_PAR)
    assert_close(c - p, S * math.exp(-q * T) - G5_K * math.exp(-r * T), atol=1e-12 * S, label="parity")
    assert_close(O.heston_price_quad(S, 100.0, T, r, q, "put", *G5_PAR), p[1], atol=1e-11 * S, label="quad put")
    with pytest.raises(ValueError):
        O.heston_call_gl(S, 100.0, T, r, q, 2.0, 0.04, 0.0, -0.7, 0.03)        # xi = 0
    with pytest.raises(ValueError):
        O.heston_call_gl(S, 100.0, T, r, q, 0.1, 0.04, 1.0, 0.5, 0.03)         # kappa - rho xi / 2 <= 0
    with pytest.raises(ValueError):
        O.heston_price_gl(S, 100.0, T, r, q, "c", *G5_PAR)


def test_analytic_dv0_dtheta_match_central_differences():
    S, T, r, q = G5["S"], G5["T"], G5["r"], G5["q"]
    dv0, dth = O.lewis_dv0_dtheta(S, G5_K, T, r, q, *G5_PAR)
    k, th, xi, rho, v0 = G5_PAR
    h = 1e-5

    def V(th_, v0_):
        return O.heston_call_gl(S, G5_K, T, r, q, k, th_, xi, rho, v0_)

    assert_close(dv0, (V(th, v0 + h) - V(th, v0 - h)) / (2 * h), rtol=1e-7, label="dv0")
    assert_close(dth, (V(th + h, v0) - V(th - h, v0)) / (2 * h), rtol=1e-7, label="dtheta")


def test_homogeneity_of_the_gl_pricer():
    """V(S_i, K) = (S_i/S0) V(S0, K S0/S_i) (the HE-G2 vectorization identity), atol 1e-12·S."""
    S0, K, T, r, q = 100.0, 100.0, 0.5, 0.03, 0.01
    par = (2.0, 0.04, 0.5, -0.7, 0.03)
    for Si in (70.0, 85.0, 100.0, 120.0, 140.0):
        a = O.heston_call_gl(Si, K, T, r, q, *par)
        b = Si / S0 * O.heston_call_gl(S0, K * S0 / Si, T, r, q, *par)
        assert_close(a, b, atol=1e-12 * Si, label=f"S={Si}")


def test_time_scaling_identity_and_rho_b():
    """HE-G2: V at (cτ, r/c, q/c; κ/c, θ/c, ξ/c, ρ, v0/c) equals V (1e-11·(S e^{−qT} + K e^{−rT})); ρ_r + ε = −τV."""
    S, T, r, q = G5["S"], G5["T"], G5["r"], G5["q"]
    base = O.heston_call_gl(S, G5_K, T, r, q, *G5_PAR)
    scale = S * math.exp(-q * T) + G5_K * math.exp(-r * T)
    for c in O.G2_SCALES:
        assert_close(O.time_scaled_price(c, S, G5_K, T, r, q, *G5_PAR), base, atol=1e-11 * float(scale.min()),
                     label=f"c={c}")
    fd = O.fd_sensitivities(S, G5_K, T, r, q, *G5_PAR)
    resid = np.abs(fd["rho_b"] + T * fd["price"])
    assert np.all(resid <= 1e-8 * (np.abs(fd["rho_r"]) + np.abs(fd["epsilon"]))), resid


def test_euler_identity_at_the_he_g5_point():
    """HE-G5: −τΘ = rρ_r + qε + κ∂κ + θ∂θ + ξ∂ξ + v0∂v0 (atol 1e-5; independent residual measured 1.8e-8)."""
    S, T, r, q = G5["S"], G5["T"], G5["r"], G5["q"]
    fd = O.fd_sensitivities(S, G5_K, T, r, q, *G5_PAR)
    assert_close(fd["euler_lhs"], fd["euler_rhs"], atol=1e-6, label="Euler identity")
    assert_close(fd["vega_sqrt_v0"], 2 * math.sqrt(G5["v0"]) * fd["dv0"], rtol=1e-15, label="vega kind")


def test_xi0_closed_forms_and_the_one_sided_dxi():
    p = O.G4_POINT
    cf = O.xi0_closed_forms(p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["v0"])
    h = 1e-6

    def price(**kw):
        a = {"kappa": p["kappa"], "theta": p["theta"], "v0": p["v0"], **kw}
        return O.xi0_closed_forms(p["S"], p["K"], p["T"], p["r"], p["q"], a["kappa"], a["theta"], a["v0"])["price"]

    for name, key in (("v0", "dv0"), ("theta", "dtheta"), ("kappa", "dkappa")):
        x = p[name]
        fd = (price(**{name: x + h}) - price(**{name: x - h})) / (2 * h)
        # dkappa (0.38) is small against the FD round-off eps S / h = 2.2e-8 (terms of size S cancel in the price);
        # measured 3.9e-9 under 1-ulp noise. dv0 and dtheta are ~50, so rtol 1e-8 covers them
        assert_close(cf[key], fd, rtol=1e-8, atol=1.5e-8 if key == "dkappa" else 0.0, label=key)
    assert_close(cf["parallel_var"], cf["dv0"] + cf["dtheta"], rtol=1e-14, label="parallel_var")
    vega_bs = float(O.bs_vega(p["S"], p["K"], p["T"], p["r"], p["q"], cf["sigma_bar"]))
    assert_close(cf["parallel_var"], vega_bs / (2 * cf["sigma_bar"]), rtol=1e-14, label="vega_BS/(2 sigma)")
    args = (p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], p["rho_for_dxi"], p["v0"])
    d1, d2 = O.dxi_at_zero(*args), O.dxi_at_zero_first_order(*args)
    assert_close(d1, d2, rtol=1e-5, label="dxi: FD fit vs first-order expansion")
    v_small = float(O.heston_call_gl(p["S"], p["K"], p["T"], p["r"], p["q"], p["kappa"], p["theta"], 1e-4,
                                     p["rho_for_dxi"], p["v0"])[0])
    assert_close((v_small - cf["price"]) / 1e-4, d1, rtol=1e-2, label="GL at xi 1e-4")


def test_forde_jacquier_behaviour():
    g = G["HE-G7"].values["ms02"]
    ivs, s_inf = np.asarray(g["atm_iv"]), g["sigma_inf"]
    i60 = O.G7_T.index(60.0)
    assert abs(ivs[i60] - s_inf) < 1e-3 and abs(ivs[i60] - math.sqrt(0.04)) > 5e-3
    assert -1.1 <= g["loglog_slope_30_120"] <= -0.85
    assert abs(g["extrapolated"] - s_inf) < 1e-5
    assert abs(G["HE-G7"].values["feller_violating"]["extrapolated"]
               - G["HE-G7"].values["feller_violating"]["sigma_inf"]) < 1e-4
    assert math.isnan(O.fj_sigma_inf(0.2, 0.04, 0.5, 0.5))                  # kappa - rho xi <= 0
    assert_close(O.fj_sigma_inf(2.0, 0.04, 1e-6, 0.0), 0.2, rtol=1e-9, label="xi -> 0 gives sqrt(theta)")
    assert_close(O.atm_iv(60.0, 2.0, 0.04, 0.4, -0.7, 0.04), ivs[i60], rtol=1e-11, label="recompute IV(60)")


def test_rho0_smile_symmetry():
    for k, (a, b) in O.rho0_symmetry().items():
        assert abs(a - b) <= 1e-10, (k, a, b)


def test_eq27_round_trip_and_invariants():
    kq, tq = O.p_to_q(3.0, 0.03, -1.0)
    assert_close((kq, tq), (2.0, 0.045), rtol=1e-14, label="HE-G12")
    kp, tp = O.q_to_p(kq, tq, -1.0)
    assert_close((kp, tp), (3.0, 0.03), rtol=1e-14, label="round trip")
    assert_close(kq * tq, kp * tp, rtol=1e-14, label="kappa theta invariant")
    v = O.parametric_vrp(3.0, 0.03, -1.0, 0.04, 1.0)
    assert v["vrp_per_year"] > 0.0
    assert_close(v["EQ_int_v"], O.int_var_mean(2.0, 0.045, 0.04, 1.0), rtol=1e-15, label="E^Q")


@pytest.mark.parametrize("i", range(3))
def test_original_form_trap_on_every_fifteenth_tau(i):
    """HE-G8 reduced: the NaN pattern of the original CF on every 15th τ matches the stored full run; the
    vectorized stable / original prices equal the scalar CF functions on the same nodes."""
    name, p = O.TRAP_NAMES[i], O.TRAP_SETS[i]
    taus = np.linspace(0.1, 15.0, 300)
    idx = np.arange(0, 300, 15)
    st, og = O._atm_prices_both_forms(taus[idx], *p)
    stored = set(G["HE-G8"].values[name]["nan_index"])
    assert [j in stored for j in idx] == list(~np.isfinite(og))
    for j in (0, 5, 13):
        t = taus[idx[j]]
        assert_close(st[j], O.heston_call_gl(100.0, 100.0, t, 0.0, 0.0, *p, U=300.0, n_panels=600)[0],
                     rtol=1e-12, label=f"stable tau={t}")
        u, w = O.gl_nodes(300.0, 600)
        with np.errstate(all="ignore"):
            orig = 100.0 - 100.0 / math.pi * np.sum(w * np.real(O.cf_original(u - 0.5j, t, *p)) / (u * u + 0.25))
        if np.isfinite(og[j]):
            assert_close(og[j], orig, rtol=1e-12, label=f"original tau={t}")
        else:
            assert not np.isfinite(orig)
    assert G["HE-G8"].values[name]["n_nan"] >= 50 or G["HE-G8"].values[name]["n_bad"] >= 50


def test_recalibration_ladders():
    """RC-G2 behaviour: Taylor residual ratio per halving in [3.5, 4.5]; order-gap relative error ≤ 0.2 and
    halving ratio 2 ± 0.5; RC-G1 decompositions add up (wiring, telescoping)."""
    v = G["RC-G2"].values
    for ratio in v["residual_ratios"]:
        assert all(3.5 <= x <= 4.5 for x in ratio), ratio
    for greek in ("price", "delta"):
        rows = v[f"order_gap_{greek}"]
        assert max(rows[0]["rel_err"]) <= 0.2
        for a, b in zip(rows[:-1], rows[1:]):
            assert all(1.5 <= x / y <= 2.5 for x, y in zip(a["rel_err"], b["rel_err"])), greek
    for greek in ("price", "delta"):
        d = G["RC-G1"].values[greek]
        for key in ("market_first", "calibration_first", "shapley"):
            assert_close(np.add(d[key]["market"], d[key]["calibration"]), d["total"], rtol=1e-12, atol=1e-15,
                         label=f"{greek} {key}")
    r = v["taylor_rows"][0]
    assert_close(np.add(r["taylor"], r["residual"]), r["calibration"], rtol=1e-12, label="taylor + residual")


# ---- Monte Carlo reference loop ---------------------------------------------------------------- #
def test_stream_layout_and_batch_invariance():
    a = O.spawn_children(7, 4)
    g = np.random.default_rng(7)
    b = g.spawn(2) + g.spawn(2)
    for x, y in zip(a, b):
        assert np.array_equal(x.standard_normal(5), y.standard_normal(5))
    z1 = O.draw_normals(O.spawn_children(3, 1)[0], 1000, 8)
    z2 = O.draw_normals(O.spawn_children(3, 1)[0], 1000, 8, batch_size=128)
    assert np.array_equal(z1, z2)


def test_coupled_normals_and_full_paths():
    ch = O.spawn_children(11, 2)
    zv, zp = O.draw_normals(ch[0], 2000, 16), O.draw_normals(ch[1], 2000, 16)
    zc = O.coarse_normals(zv)
    assert zc.shape == (2000, 8)
    assert_close(zc[:, 3], (zv[:, 6] + zv[:, 7]) / math.sqrt(2.0), rtol=1e-15, atol=1e-15, label="sum")
    with pytest.raises(ValueError):
        O.coarse_normals(zv[:, :15])
    pt = O.euler_loop(*P_MS02.values(), 100.0, 1.0, 0.03, zv, zp, store_full=True)
    assert pt["S"].shape == (2000, 17)
    assert_close(pt["S"][:, -1], pt["S_T"], rtol=1e-15, label="S_T")
    assert_close(pt["v"][:, -1], pt["v_T"], rtol=1e-15, atol=1e-300, label="v_T")
    dt = 1.0 / 16
    assert_close(pt["int_v"], np.sum(np.maximum(pt["v"][:, :-1], 0.0), axis=1) * dt, rtol=1e-13,
                 label="int v (left point)")


def test_step_bias_pair_legs_are_the_coupled_loops():
    p, n, M, seed = (1.0, 0.04, 0.8, -0.7, 0.04), 4, 3000, 21
    res = O.step_bias_pair(*p, 100.0, 100.0, 1.0, 0.03, 0.0, n_steps=n, n_paths=M, seed=seed)
    ch = O.spawn_children(seed, 4)
    zv, zp = O.draw_normals(ch[2], M, 2 * n), O.draw_normals(ch[3], M, 2 * n)
    fine = O.euler_loop(*p, 100.0, 1.0, 0.03, zv, zp)
    coarse = O.euler_loop(*p, 100.0, 1.0, 0.03, O.coarse_normals(zv), O.coarse_normals(zp))
    yf = O.mc_estimators(fine, 100.0, 100.0, 1.0, 0.03, 0.0, p[3])["conditional_cv"]
    yc = O.mc_estimators(coarse, 100.0, 100.0, 1.0, 0.03, 0.0, p[3])["conditional_cv"]
    assert_close(res["P_2n"], yf.mean(), rtol=1e-12, label="2n leg")
    assert_close(res["P_n"], yc.mean(), rtol=1e-12, label="n leg")
    assert res["se_d"] < res["se_independent"]
    with pytest.raises(ValueError):
        O.step_bias_pair(*p, 100.0, 100.0, 1.0, 0.03, 0.0, n_steps=n, n_paths=M, seed=seed, estimator="x")


@pytest.fixture(scope="module")
def mc_runs():
    """HE-G10 design at 50k paths / 64 steps on children 0, 1 of seed 2024, both sets."""
    m = O.G10_MKT
    out = {}
    for name, p in O.G10_SETS.items():
        ch = O.spawn_children(2024, 2)
        zv, zp = O.draw_normals(ch[0], 50_000, 64), O.draw_normals(ch[1], 50_000, 64)
        out[name] = O.euler_loop(*p, m["S"], m["T"], m["r"] - m["q"], zv, zp)
    return out


def test_variance_reduction_floors_of_the_oracle_estimators(mc_runs):
    """HE-G10 floors (calls and puts; the conditional put is the BS put at (S_eff, σ_eff)), fixed seed."""
    m = O.G10_MKT
    floors = G["HE-G10"].values["documentation"]["floors"]
    for name, paths in mc_runs.items():
        rho = O.G10_SETS[name][3]
        for right in ("call", "put"):
            est = O.mc_estimators(paths, m["S"], m["K"], m["T"], m["r"], m["q"], rho, right)
            vp = est["plain"].var(ddof=1)
            for e, floor in zip(("cv_terminal", "conditional", "conditional_cv"), floors[right][name]):
                assert vp / est[e].var(ddof=1) >= floor, (name, right, e)


def test_mc_martingale_control_and_cf_agreement(mc_runs):
    """E[S_eff] = S (a discrete martingale of the scheme) and E[e^{−rT}S_T] = S e^{−qT} within z_B; the
    Feller-boundary conditional_cv price within 4 SE of the CF (HP-32: bias ≈ −0.004 at 64 steps)."""
    m = O.G10_MKT
    for name, paths in mc_runs.items():
        rho = O.G10_SETS[name][3]
        est = O.mc_estimators(paths, m["S"], m["K"], m["T"], m["r"], m["q"], rho)
        s_mean, s_se = O.mc_price(est["S_eff"])
        x_mean, x_se = O.mc_price(math.exp(-m["r"] * m["T"]) * paths["S_T"])
        assert_mc_within([s_mean, x_mean], [s_se, x_se], [m["S"], m["S"] * math.exp(-m["q"] * m["T"])],
                         n_tests=4, label=name)
    paths = mc_runs["feller_boundary"]
    est = O.mc_estimators(paths, m["S"], m["K"], m["T"], m["r"], m["q"], O.G10_SETS["feller_boundary"][3])
    p, se = O.mc_price(est["conditional_cv"])
    assert abs(p - G["HE-G10"].values["feller_boundary"]) <= 4.0 * se


def test_integrated_variance_mean_from_the_loop():
    """HE-G9: E[∫v] of the scheme within z_B of the closed form (20k paths, 100 steps)."""
    s = O.G9_SET
    ch = O.spawn_children(31, 2)
    zv, zp = O.draw_normals(ch[0], 20_000, 100), O.draw_normals(ch[1], 20_000, 100)
    pt = O.euler_loop(s["kappa"], s["theta"], s["xi"], -0.7, s["v0"], 100.0, s["T"], 0.0, zv, zp)
    m, se = O.mc_price(pt["int_v"])
    assert_mc_within(m, se, O.int_var_mean(s["kappa"], s["theta"], s["v0"], s["T"]), label="E int v")


@pytest.mark.slow
def test_coupled_step_bias_ladder_hp32():
    """HE-G11 (b) with the oracle: Feller-violated set, conditional_cv, 100k paths, n = 16 / 32 / 64; the ratio
    d_n/d_2n in [1.5, 3.5] wherever |d_2n| ≥ 5·SE(d_2n)."""
    p = O.G10_SETS["feller_violated"]
    m = O.G10_MKT
    d, se = [], []
    for n in (16, 32, 64):
        res = O.step_bias_pair(*p, m["S"], m["K"], m["T"], m["r"], m["q"], n_steps=n, n_paths=100_000, seed=5,
                               batch_size=25_000)
        d.append(res["d"])
        se.append(res["se_d"])
    n_asserted = 0
    for i in range(2):
        if abs(d[i + 1]) >= 5 * se[i + 1]:
            assert 1.5 <= d[i] / d[i + 1] <= 3.5, (d, se)
            n_asserted += 1
    assert n_asserted >= 1


# --------------------------------------------------------------------------------------------- #
# 4. golden index
# --------------------------------------------------------------------------------------------- #
GOLDEN_IDS = ("HE-G1", "HE-G2", "HE-G3", "HE-G4", "HE-G5", "HE-G6", "HE-G7", "HE-G8", "HE-G9", "HE-G10",
              "HE-G11", "HE-G12", "RC-G1", "RC-G2", "SF-G8")
LABELS = ("R-exact", "Corrected", "Derived", "MC", "Measured", "[H]")


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert O.APPENDIX_A_IDS == GOLDEN_IDS
    assert tuple(G) == GOLDEN_IDS
    assert set(O.RECOMPUTABLE) <= set(GOLDEN_IDS)
    for gid, g in G.items():
        assert any(lab in g.label for lab in LABELS), (gid, g.label)
        assert g.values and isinstance(g.setup, Mapping) and g.where.startswith("§"), gid
        with pytest.raises(TypeError):
            g.values["new"] = 1.0
    for gid in set(GOLDEN_IDS) - set(O.RECOMPUTABLE):
        assert "documentation" in G[gid].values, gid
    with pytest.raises(KeyError):
        O.recompute_golden("HE-G1")


def test_golden_errata_ids_exist_in_the_register():
    errata = REPO / "specs" / "ERRATA.md"
    if not errata.is_file():                                       # pragma: no cover
        pytest.skip("specs/ERRATA.md is not next to the source tree (installed copy)")
    known = set(re.findall(r"\*\*([A-Z]{2}-\d{2})\*\*", errata.read_text(encoding="utf-8")))
    missing = {gid: [e for e in g.errata if e not in known] for gid, g in G.items()}
    assert not {k: v for k, v in missing.items() if v}, missing
    assert {"HP-32", "MS-02", "HP-14"} <= known


def _leaves(x, path=()):
    if isinstance(x, Mapping):
        for k, v in x.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from _leaves(v, path + (i,))
    else:
        yield path, x


def _flat(x):
    return {p: v for p, v in _leaves(x)}


#: per-id (rtol, atol) for the recomputation; closed forms and direct prices 1e-11; finite-difference values
#: looser (their roundoff, amplified by 1/h, differs between numpy / BLAS builds). Paths matching a key use it.
RTOL = {
    "HE-G2": (1e-11, 1e-12), "HE-G6": (1e-11, 0.0), "HE-G9": (1e-11, 0.0), "HE-G10": (1e-11, 0.0),
    "HE-G12": (1e-11, 0.0), "SF-G8": (1e-11, 0.0),
    "HE-G4": (1e-11, 1e-14), "HE-G5": (1e-8, 1e-8), "HE-G7": (1e-9, 0.0), "RC-G1": (1e-11, 1e-13),
    "RC-G2": (1e-8, 1e-8),
}
LOOSE = {("HE-G4", "dxi_at_zero"): (1e-7, 0.0), ("HE-G4", "dxi_first_order"): (1e-6, 0.0),
         ("HE-G7", "p_star"): (1e-6, 0.0), ("RC-G1", "delta"): (1e-7, 1e-12),
         # rel_err = |gap/pred - 1| inherits the relative roundoff of the delta gap (|gap| 5.5e-7 at K 90, step
         # 1/8, against ~4e-12 FD-delta noise): measured 8.8e-6 apart between numpy 2.5.5 and the 1.26 floor
         ("RC-G2", ("order_gap_delta", "rel_err")): (0.0, 5e-5),
         ("RC-G2", "order_gap_delta"): (1e-4, 1e-10), ("RC-G2", "order_gap_price"): (1e-6, 1e-12),
         ("RC-G2", "residual_ratios"): (1e-6, 0.0)}   # ratios of second-order residuals (1e-3 … 1e-2)


def _tol(gid, path):
    for (g, key), tol in LOOSE.items():
        keys = key if isinstance(key, tuple) else (key,)
        if g == gid and all(k in path for k in keys):
            return tol
    return RTOL[gid]


@pytest.mark.parametrize("gid", [g for g in O.RECOMPUTABLE if g != "HE-G8"])
def test_stored_values_are_recomputed(gid):
    fresh = _flat(O.recompute_golden(gid))
    stored = _flat({k: v for k, v in G[gid].values.items() if k != "documentation"})
    assert set(fresh) == set(stored), gid
    for path, v in stored.items():
        f = fresh[path]
        if isinstance(v, (bool, int, str)) and not isinstance(v, float):
            assert f == v, (gid, path)
            continue
        rtol, atol = _tol(gid, path)
        assert_close(np.asarray(f, dtype=float), float(v), rtol=rtol, atol=atol if atol > 0 else 1e-300,
                     label=f"{gid} {path}")


@pytest.mark.slow
def test_stored_trap_counts_are_recomputed():
    fresh = O.recompute_golden("HE-G8")
    for name, v in fresh.items():
        s = G["HE-G8"].values[name]
        assert (v["n_nan"], v["n_bad"], v["nan_index"]) == (s["n_nan"], s["n_bad"], s["nan_index"]), name
        for key in ("max_abs_first_diff_stable", "max_abs_second_diff_stable"):
            assert_close(v[key], s[key], rtol=1e-9, label=f"{name} {key}")


def test_contract_printed_digits_match_at_their_precision():
    """Documentation: the contract's printed goldens agree with the stored values at the printed precision."""
    v = {gid: G[gid].values for gid in GOLDEN_IDS}
    assert_close(v["HE-G2"]["V"], (22.2082270216, 6.8328269046, 0.4393639827), atol=1e-10, label="HE-G2")
    g4 = v["HE-G4"]
    assert_close([g4[k] for k in ("price", "vbar", "dv0", "dtheta", "parallel_var", "vega_sqrt_v0",
                                  "d_sqrt_theta", "parallel_vol", "dkappa")],
                 [5.258500920139, 0.039641735469, 50.550536867020, 47.053722444961, 97.604259311982,
                  17.511219640713, 21.043064396268, 38.554284036981, 0.383627771408], atol=1e-12, label="HE-G4")
    assert_close(g4["dxi_at_zero"], -1.52666, rtol=1e-4, label="HE-G4 dxi")
    g5 = v["HE-G5"]
    printed = {"dv0": (17.3256181, 44.62131987, 16.34236791), "dtheta": (13.87277584, 45.4569472, 18.31474414),
               "dxi": (0.6735585, -1.57528167, -0.92252641), "drho": (-0.5533418, 0.15697313, 1.59105235),
               "dkappa": (-0.03170626, 0.29211281, 0.14668483), "rho_r": (52.94870354, 44.82864434, 7.10561356),
               "epsilon": (-69.60487381, -49.95326452, -7.43513655),
               "theta_t": (-3.22922845, -5.32979874, -1.63688633),
               "vega_sqrt_v0": (6.00177017, 15.45727862, 5.66116231),
               "parallel_var": (31.19839395, 90.07826708, 34.65711205),
               "parallel_vol": (11.5508805, 33.64005751, 12.98705996),
               "euler_lhs": (2.42192134, 3.99734906, 1.22766475)}
    for k, val in printed.items():
        assert_close(g5[k], val, rtol=2e-8, atol=1e-8, label=f"HE-G5 {k}")
    assert_close(v["HE-G6"]["model_iv"], (0.2310539304, 0.1735664292, 0.1334702775), atol=1e-10, label="HE-G6")
    assert_close(v["HE-G6"]["bs_vega_at_model_iv"], (14.5051422306, 33.4871359988, 13.5987396771), atol=1e-10,
                 label="HE-G6 vega")
    g7 = v["HE-G7"]
    assert_close(g7["ms02"]["sigma_inf"], 0.1932398480, atol=1e-10, label="sigma_inf")
    assert_close(g7["ms02"]["atm_iv"], (0.1861284491, 0.1888156323, 0.1906522268, 0.1922799793, 0.1927467973,
                                        0.1929899720), atol=1e-10, label="MS-02 IVs")
    assert_close(g7["feller_violating"]["sigma_inf"], 0.2289164388, atol=1e-10, label="FV sigma_inf")
    assert_close(g7["feller_violating"]["atm_iv"], (0.1754592070, 0.2056827844, 0.2150792993, 0.2235628166,
                                                    0.2261194894, 0.2274849637), atol=1e-10, label="FV IVs")
    assert_close(g7["small_xi"]["sigma_inf"], 0.1999843793, atol=1e-10, label="small xi")
    assert_close(g7["small_xi"]["atm_iv"][-1], 0.1999715452, atol=1e-10, label="small xi IV(120)")
    assert_close(g7["ms02"]["loglog_slope_30_120"], -0.971, atol=5e-4, label="slope")
    assert tuple(v["HE-G8"][n]["n_nan"] for n in O.TRAP_NAMES) == (193, 258, 137)
    assert_close(v["HE-G9"]["Var_int_v"], 6.0921020e-4, atol=1e-11, label="HE-G9")
    assert_close((v["HE-G10"]["feller_boundary"], v["HE-G10"]["feller_violated"]), (9.0987244916, 7.8476025805),
                 atol=1e-10, label="HE-G10 CF")
    assert_close((v["HE-G12"]["kappa_q"], v["HE-G12"]["theta_q"]), (2.0, 0.045), rtol=1e-14, label="HE-G12")
    rc = v["RC-G1"]["price"]
    assert_close(rc["V"]["m0,p0"], (12.775487646912, 5.729386845231, 1.484657728583), atol=1e-12, label="V00")
    assert_close(rc["V"]["m1,p1"], (14.564503276482, 7.263231630173, 2.442105450343), atol=1e-12, label="V11")
    assert_close(rc["order_gap"], (0.016188377496, 0.025030692444, -0.017865211770), atol=1e-12, label="gap")
    d = v["RC-G2"]["derivatives_m1_p0"]
    assert_close(d["v0"], (26.1837161737, 42.4594108473, 41.3899129498), rtol=2e-8, label="RC-G2 dv0")
    # dkappa is small, so the h = 1e-5 FD roundoff (~5e-9 absolute, summation-order dependent) dominates its
    # last printed digits; the contract's K 90 entry −0.041571532 reads −0.0415715228 here (|Δ| 9.2e-9, far
    # inside B6's rtol 2e-6).
    assert_close(d["kappa"], (-0.041571532, 0.0640950759, 0.1756439403), atol=1e-8, label="RC-G2 dkappa")
    assert_close(v["RC-G2"]["taylor_rows"][0]["residual"], (-0.0079874322, -0.0166267903, -0.0221986667),
                 atol=1e-8, label="residual s=1")       # FD-derivative noise, as for dkappa
    for k, iv in zip(("0.05", "0.1", "0.2"), (0.094967665221, 0.108150222482, 0.133368832302)):
        assert_close(v["SF-G8"][k]["iv_plus"], iv, atol=1e-12, label=f"SF-G8 {k}")
