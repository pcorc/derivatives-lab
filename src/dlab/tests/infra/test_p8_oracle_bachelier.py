"""Self-test of the Phase 8 Bachelier oracle ``dlab.tests._p8_oracle.bachelier`` (contract §1.4, sub-gate
G0-bachelier).

The oracle is the golden source of B1 (``models.bachelier``, ``vol.implied.implied_normal_vol``, the api route)
and B2 (``dlab.bachelier``), so it is validated here without reference to the code it will judge:

1. independence: it imports only numpy / scipy / stdlib (an AST scan; the scanner is itself checked on a synthetic
   source); the package ``__init__`` has no imports; every ``__all__`` name exists;
2. the contract §1.4 rows of this domain: the erfcx Bachelier against the quadrature reference over
   d in [-37, -8] (rel 2.5e-12); the scalar Brent normal IV round trip on 200 lattice cells (rel price 1e-11);
   the h(m) Brent inversion against quadrature of E[(X - m)+] on the 30-day table (1e-12 sigma_T);
3. a second, independent method for every function family: naive vs erfcx vs quad vs ``_p5_oracle.bachelier``;
   parity, translation and homogeneity (BA-23); the degenerate branch and the underflow threshold (BA4);
   closed-form vs finite-difference Greeks in both spaces (BA-18, BA-27, BA-28); IV codes; ATM quantities by
   quadrature (BA-05); h(m) parity, derivatives and series (BA-01, BA-11); calls of more (BA-02, BA-20); first
   passage, truncated mean, absorbed density and the bridge crossing rule (BA-04, BA-13, BA-22); take-profit
   (BA-03, BA-15, BA-21); carry and advantage (BA-07, BA-09, BA-17); estimation (BA-14, BA-16, seeded MC); the vol
   bridge (BA-10) against ``_p5_oracle.bs``; the 1900 tables (BA-06, BA-26);
4. the golden index: every Appendix A id of this domain is present with a provenance label, its ERRATA ids exist
   in specs/ERRATA.md, every stored value is replayed from the oracle (rtol 1e-11; cancellation-sized fields at an
   absolute floor stated per test), and the contract's printed digits are documentation, compared at their own
   printed precision only.

Measured runtime (numpy 2.5.5, idle laptop): the whole file ≈ 2 s; no test above 1 s.

Sources: Phase 8 interface contract §1.4, §2.2, §3.2, Appendix A, Appendix B; ERRATA BA-01 … BA-28.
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
from scipy import integrate
from scipy.special import ndtr, ndtri

from dlab.tests import _p5_oracle as P5
from dlab.tests._helpers import assert_close, bonferroni_z
from dlab.tests._p8_oracle import bachelier as O

REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
SQ2PI = math.sqrt(2.0 * math.pi)


# --------------------------------------------------------------------------------------------- #
# 1. independence
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB_PREFIXES = ("dlab.tests._helpers", "dlab.tests._p5_oracle", "dlab.tests._p6_oracle",
                         "dlab.tests._p7_oracle", "dlab.tests.oracles")


def _imports(source: str) -> set[str]:
    mods = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            mods.add(("." * node.level) + (node.module or ""))
    return mods


def _bad_imports(source: str) -> list[str]:
    bad = []
    for name in _imports(source):
        top = name.split(".")[0]
        if any(name == p or name.startswith(p + ".") for p in ALLOWED_DLAB_PREFIXES):
            continue
        if top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.append(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_relative_and_third_party_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import special\nfrom dlab.models import bachelier\n"
           "from . import meanvar\nimport dlab.bachelier.primes\nfrom dlab.tests._p5_oracle import bs\n"
           "from dlab.tests._p7_oracle import heston\nimport dlab.tests.oracles.heston_lewis\n"
           "import mpmath\n\ndef f():\n    import dlab.vol.implied\n")
    assert _bad_imports(src) == [".", "dlab.bachelier.primes", "dlab.models", "dlab.vol.implied", "mpmath"]


def test_oracle_imports_only_numpy_scipy_and_stdlib():
    bad = _bad_imports(pathlib.Path(O.__file__).read_text(encoding="utf-8"))
    assert not bad, f"_p8_oracle/bachelier.py imports {bad}"


def test_package_init_has_no_imports():
    init = pathlib.Path(O.__file__).with_name("__init__.py").read_text(encoding="utf-8")
    assert not _imports(init) - {"__future__"}


def test_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert not missing, missing


# --------------------------------------------------------------------------------------------- #
# 2. the contract §1.4 rows
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("sT,DF", [(1.0, 1.0), (68.6468, 0.97), (1e-3, 0.5)])
def test_row_erfcx_matches_quad_in_the_deep_tail(right, sT, DF):
    """§1.4 row: erfcx form vs the quadrature reference for d in [-37, -8] (OTM side; rel 2.5e-12). The quad
    integrates the payoff against the density with phi(d) factored out, so it does not use the erfcx identity."""
    w = 1.0 if right == "call" else -1.0
    for d in np.linspace(-37.0, -8.0, 30):
        K = 10.0
        F = K + w * d * sT
        ref = O.price_quad(F, K, 1.0, sT, right, DF)
        assert ref > 0.0
        assert_close(O.price_erfcx(F, K, 1.0, sT, right, DF), ref, rtol=2.5e-12, label=f"{right} d={d}")


def _row_cells():
    cells = O.iv_lattice_cells()
    idx = np.random.default_rng(20261130).permutation(len(cells))[:200]
    return [cells[i] for i in sorted(idx)]


def test_row_brent_normal_iv_round_trip_on_200_lattice_cells():
    """§1.4 row: price -> Brent sigma_n -> price on 200 cells of the BA-G12 lattice (rel price 1e-11, atol
    1e-14 x scale for zero time values); sigma itself within rtol 1e-8 on the OTM side for |d| <= 6."""
    n_sigma = 0
    for F, K, T, s, right in _row_cells():
        p = float(O.price_erfcx(F, K, T, s, right))
        sig, code = O.implied_normal_vol_brent(p, F, K, T, right)
        assert code in ("brent", "atm", "at_lower_bound"), (F, K, T, s, right, code)
        back = float(O.price_erfcx(F, K, T, sig, right))
        assert_close(back, p, rtol=1e-11, atol=1e-14 * max(1.0, abs(F), abs(K)), label=f"{F} {K} {T} {s} {right}")
        w = 1.0 if right == "call" else -1.0
        d = w * (F - K) / (s * math.sqrt(T))
        if d <= 0.0 and abs(d) <= 6.0 + 1e-9:
            assert_close(sig, s, rtol=1e-8, label=f"sigma {F} {K} {T} {s} {right}")
            n_sigma += 1
    assert n_sigma >= 60


@pytest.mark.parametrize("t", [10, 20, 30, 45])
def test_row_prime_inversion_matches_quad(t):
    """§1.4 row: the Brent foot m of h(m) = h against quadrature of E[(X - m)+] (1e-12 sigma_T); the 30-day
    table is the contract row, the other horizons the Appendix A rows."""
    sT = float(O.sigma_T_1900(t))
    for h in (50.0, 25.0, 10.0):
        m = O.solve_prime(h, sT)
        assert_close(O.h_of_m_quad(m, sT), h, atol=1e-12 * sT, label=f"t={t} h={h}")


# --------------------------------------------------------------------------------------------- #
# 3. independent methods: prices
# --------------------------------------------------------------------------------------------- #
LATTICE = [(F, K, T, s) for F in (-1.0, 0.0, 0.3, 100.0) for K in (-2.0, 0.1, 95.0, 100.0, 104.0)
           for T in (0.01, 0.5, 3.0) for s in (0.2, 5.0, 30.0)]


@pytest.mark.parametrize("right", ["call", "put"])
def test_naive_erfcx_quad_and_p5_oracle_agree_at_moderate_d(right):
    n = 0
    for F, K, T, s in LATTICE:
        d = (F - K) / (s * math.sqrt(T))
        if abs(d) > 6.0:
            continue
        e = O.price_erfcx(F, K, T, s, right)
        assert_close(O.price_naive(F, K, T, s, right), e, rtol=1e-12, atol=1e-14 * max(1, abs(F), abs(K)))
        assert_close(O.price_quad(F, K, T, s, right), e, rtol=1e-12, atol=1e-14 * max(1, abs(F), abs(K)))
        assert_close(P5.bachelier(F, K, T, 0.0, s, right), e, rtol=1e-12, atol=1e-14 * max(1, abs(F), abs(K)))
        n += 1
    assert n > 50


def test_vectorized_forms_match_scalar_calls():
    F = np.array([-1.0, 0.0, 0.3, 100.0])
    for right in ("call", "put"):
        v = O.price_erfcx(F, 0.1, 0.5, 2.0, right)
        assert v.shape == (4,)
        assert_close(v, [O.price_erfcx(float(f), 0.1, 0.5, 2.0, right) for f in F], rtol=1e-15)
        assert isinstance(O.price_erfcx(0.0, 0.1, 0.5, 2.0, right), float)


def test_parity_translation_homogeneity():
    """Forward parity C - P = F - K, spot parity C - P = DF (F - K); translation C(F + s, K + s) = C(F, K);
    homogeneity C(lF, lK, l sigma) = l C (BA-23)."""
    for F, K, T, s in LATTICE:
        scale = max(1.0, abs(F), abs(K))
        c, p = O.price_erfcx(F, K, T, s, "call"), O.price_erfcx(F, K, T, s, "put")
        assert_close(c - p, F - K, atol=1e-12 * scale)
        for shift in (-7.5, 3.0):
            assert_close(O.price_erfcx(F + shift, K + shift, T, s), c, rtol=1e-12, atol=1e-13 * (scale + 7.5))
        for lam in (0.01, 3.0):
            assert_close(O.price_erfcx(lam * F, lam * K, T, lam * s), lam * c, rtol=1e-12, atol=1e-300)
    for S, K, T, r, q, s in ((100.0, 95.0, 0.5, 0.05, 0.02, 20.0), (50.0, 0.0, 2.0, -0.01, 0.03, 4.0)):
        F = S * math.exp((r - q) * T)
        cs, ps = O.price_spot(S, K, T, r, q, s, "call"), O.price_spot(S, K, T, r, q, s, "put")
        assert_close(cs - ps, math.exp(-r * T) * (F - K), atol=1e-12 * max(1.0, S, K))


def test_degenerate_branch_and_underflow_threshold():
    """sigma_T = 0 gives the intrinsic value; phi(underflow_d) = 1e-300; just above / below the threshold
    phi is above / below the floor; deep below the price is a subnormal or zero (|price| < 1e-300 sigma_T)."""
    for F, K in ((1.0, 0.5), (0.5, 1.0), (1.0, 1.0), (-2.0, -3.0)):
        assert_close(O.price_erfcx(F, K, 1.0, 0.0, "call"), max(F - K, 0.0), atol=1e-15)
        assert_close(O.price_erfcx(F, K, 0.0, 3.0, "put"), max(K - F, 0.0), atol=1e-15)
    dz = O.underflow_d()
    assert -37.2 < dz < -37.1
    assert_close(float(O.phi(dz)), O.PHI_FLOOR, rtol=1e-12)
    assert float(O.phi(dz + 1e-6)) > O.PHI_FLOOR > float(O.phi(dz - 1e-6))
    for d in (-37.5, -38.5):
        p = O.price_erfcx(d, 0.0, 1.0, 1.0)
        assert 0.0 <= p < 1e-300


def test_black76_matches_p5_bs():
    for F, K, T, s, r in ((100.0, 90.0, 0.5, 0.2, 0.03), (100.0, 130.0, 2.0, 0.4, 0.0), (5.0, 5.0, 1.0, 0.1, 0.05)):
        S = F * math.exp(-r * T)
        for right in ("call", "put"):
            assert_close(O.black76(F, K, T, s, right, math.exp(-r * T)), P5.bs(S, K, T, r, s, 0.0, right),
                         rtol=1e-13)


# --------------------------------------------------------------------------------------------- #
# 3. Greeks
# --------------------------------------------------------------------------------------------- #
FWD_CELLS = [(0.3, 0.1, 2.0, 0.5), (100.0, 104.0, 0.25, 12.0), (-0.5, -1.0, 1.0, 0.8), (1.0, 1.0, 0.5, 0.3)]
SPOT_CELLS = [(100.0, 95.0, 0.5, 0.05, 0.02, 20.0), (100.0, 102.0, 0.5, 0.05, 0.02, 12.0),
              (50.0, 60.0, 2.0, -0.01, 0.03, 4.0)]
FIRST = ("delta", "vega", "theta", "dual_delta", "rho", "epsilon", "rho_b")
SECOND = ("gamma", "volga", "vanna", "dual_gamma")


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("cell", FWD_CELLS)
def test_forward_greeks_closed_form_vs_finite_differences(cell, right):
    g = O.greeks_forward(*cell, right)
    fd = O.fd_greeks_forward(*cell, right)
    for k, v in fd.items():
        tol = 1e-7 if k in FIRST else 1e-5
        assert_close(g[k], v, rtol=tol, atol=tol * 1e-3, label=f"{cell} {right} {k}")


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("cell", SPOT_CELLS)
def test_spot_greeks_closed_form_vs_finite_differences(cell, right):
    g = O.greeks_spot(*cell, right)
    fd = O.fd_greeks_spot(*cell, right)
    for k, v in fd.items():
        tol = 1e-6 if k in FIRST else 1e-5
        assert_close(g[k], v, rtol=tol, atol=tol * 1e-3, label=f"{cell} {right} {k}")


def test_greek_identities():
    """Forward: delta_c - delta_p = 1, theta_c = theta_p, d2C/dK2 = Gamma, gamma = vega/(sigma_n T) ... ;
    spot: Gamma_S / (d2V/dK2) = e^{2(r - q)T} (BA-27); rho_b = rho + epsilon (b fixed)."""
    for cell in FWD_CELLS:
        c, p = O.greeks_forward(*cell, "call"), O.greeks_forward(*cell, "put")
        assert_close(c["delta"] - p["delta"], 1.0, atol=1e-15)
        assert_close(c["theta"], p["theta"], rtol=1e-15)
        assert_close(c["dual_gamma"], c["gamma"], rtol=1e-15)
        F, K, T, s = cell
        assert_close(c["vega"], c["gamma"] * s * T, rtol=1e-13)
        assert_close(c["theta"], -0.5 * s * s * c["gamma"], rtol=1e-13)
    for S, K, T, r, q, s in SPOT_CELLS:
        for right in ("call", "put"):
            g = O.greeks_spot(S, K, T, r, q, s, right)
            assert_close(g["gamma"] / g["dual_gamma"], O.spot_strike_gamma_ratio(r, q, T), rtol=1e-13)
            assert_close(g["rho"] + g["epsilon"], g["rho_b"], rtol=1e-12, atol=1e-12)
    g27 = G["BA-27"].values
    assert_close(g27["ratio"], math.exp(0.03), rtol=1e-13)


def test_degenerate_gamma_and_vega_limits():
    """BA-28: ATM Gamma(sigma_n = 10^-k) = phi(0) 10^k (Dirac growth); vega -> sqrt(T) phi(0)."""
    for k in (1, 2, 4, 6):
        assert_close(O.greeks_forward(1.0, 1.0, 1.0, 10.0 ** -k)["gamma"], 10.0 ** k / SQ2PI, rtol=1e-13)
    assert_close(O.greeks_forward(1.0, 1.0, 4.0, 1e-12)["vega"], 2.0 / SQ2PI, rtol=1e-13)


def test_density_is_forward_strike_second_derivative():
    """BA.C05 / BA-27: d2C/dK2 by second differences equals the density phi(d)/sigma_T in forward space."""
    F, T, s = 100.0, 0.5, 10.0
    sT = s * math.sqrt(T)
    h = 1e-3 * sT
    for K in np.linspace(F - 3 * sT, F + 3 * sT, 13):
        d2 = (O.price_erfcx(F, K + h, T, s) - 2 * O.price_erfcx(F, K, T, s) + O.price_erfcx(F, K - h, T, s)) / h / h
        assert_close(d2, O.density_forward(K, F, T, s), rtol=1e-6, atol=1e-8 / sT)
    mass = integrate.quad(lambda x: O.density_forward(x, F, T, s), F - 40 * sT, F + 40 * sT, points=[F])[0]
    assert_close(mass, 1.0, atol=1e-10)


# --------------------------------------------------------------------------------------------- #
# 3. normal IV codes and closed forms
# --------------------------------------------------------------------------------------------- #
def test_normal_iv_codes_and_atm_closed_form():
    assert O.implied_normal_vol_brent(0.1, 1.0, 1.0, 0.0)[1] == "expired"
    assert math.isnan(O.implied_normal_vol_brent(0.1, 1.0, 1.0, 0.0)[0])
    s, code = O.implied_normal_vol_brent(0.5 - 1e-6, 1.5, 1.0, 1.0, "call")
    assert code == "below_lower_bound" and math.isnan(s)
    s, code = O.implied_normal_vol_brent(0.5, 1.5, 1.0, 1.0, "call")
    assert code == "at_lower_bound"
    assert_close(s, 0.0, atol=1e-300)
    s, code = O.implied_normal_vol_brent(0.3989422804014327, 0.0, 0.0, 1.0)
    assert code == "atm"
    assert_close(s, 1.0, rtol=1e-14)
    DF = math.exp(-0.1)
    C = DF * O.price_erfcx(1.0, 1.0, 2.0, 0.3)
    s, code = O.implied_normal_vol_brent(C, 1.0, 1.0, 2.0, "call", DF)
    assert code == "atm"
    assert_close(s, 0.3, rtol=1e-14)
    s, code = O.implied_normal_vol_brent(DF * O.price_erfcx(1.0, 0.8, 2.0, 0.3, "put"), 1.0, 0.8, 2.0, "put", DF)
    assert code == "brent"
    assert_close(s, 0.3, rtol=1e-12)


def test_iv_lattice_definition():
    cells = O.iv_lattice_cells()
    assert len(cells) == 4 * 11 * 4 * 3 * 2 == G["BA-G12"].values["n_cells"]
    F, K, T, s, right = cells[0]
    assert (F, T, s, right) == (-1.0, 1.0 / 365.0, 0.001, "call")
    assert_close((F - K) / (s * math.sqrt(T)), -12.0, rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# 3. ATM, primes, calls of more
# --------------------------------------------------------------------------------------------- #
def test_atm_quantities_by_quadrature_and_invariance():
    """BA-05: straddle = E|X| by quad; P(X > a), P(|X| > 2a) by quad; P(X > a) the same for every T."""
    for s, T in ((1.0, 1.0), (12.5, 30.0), (0.3, 1.0 / 365.0)):
        q = O.atm_quantities(s, T)
        sT = s * math.sqrt(T)
        dens = lambda x: math.exp(-0.5 * (x / sT) ** 2) / (SQ2PI * sT)  # noqa: E731
        L = 40.0 * sT
        assert_close(integrate.quad(lambda x: abs(x) * dens(x), -L, L, points=[0.0], epsabs=0, epsrel=1e-13)[0],
                     q["straddle"], rtol=1e-12)
        assert_close(integrate.quad(dens, q["a"], L, epsabs=0, epsrel=1e-13)[0], q["p_exceed_a"], rtol=1e-12)
        assert_close(2 * integrate.quad(dens, 2 * q["a"], L, epsabs=0, epsrel=1e-13)[0], q["p_abs_exceed_2a"],
                     rtol=1e-12)
        assert_close(float(ndtr(q["median_spread"] / sT) - ndtr(-q["median_spread"] / sT)), 0.5, rtol=1e-14)
        assert_close(q["alpha_over_k_sqrt_t"], q["median_spread"] / q["a"], rtol=1e-14)
        assert_close(q["p_exceed_a"], G["BL-G1"].values["p_exceed_a"], rtol=1e-14)


def test_prime_value_quad_parity_and_derivatives():
    """h(m) vs quad at both signs; parity h(-m) = h(m) + m; dh/dm = -Phi(-m/sigma_T) and d2h/dm2 = density by
    central differences."""
    for sT in (1.0, 68.6468):
        for u in (-3.0, -0.4, 0.0, 0.25, 1.0, 4.0):
            m = u * sT
            assert_close(O.h_of_m(m, sT), O.h_of_m_quad(m, sT), rtol=1e-12, atol=1e-14 * sT)
            assert_close(O.h_of_m(-m, sT), O.h_of_m(m, sT) + m, rtol=1e-13, atol=1e-14 * sT)
            hh = 1e-4 * sT
            fd1 = (O.h_of_m(m + hh, sT) - O.h_of_m(m - hh, sT)) / (2 * hh)
            fd2 = (O.h_of_m(m + hh, sT) - 2 * O.h_of_m(m, sT) + O.h_of_m(m - hh, sT)) / hh ** 2
            assert_close(fd1, -float(ndtr(-u)), rtol=1e-7, atol=1e-10)
            assert_close(fd2, float(O.phi(u)) / sT, rtol=1e-5, atol=1e-8 / sT)


def test_prime_inversion_round_trip_and_short_circuit():
    for sT in (1.0, 39.633, 84.07):
        a = sT / SQ2PI
        assert O.solve_prime(a, sT) == 0.0          # contract BL-G2: the h = a short circuit is exactly 0.0
        for h in (0.01 * a, 0.3 * a, 0.99 * a, 1.01 * a, 3.0 * a, 20.0 * a):
            m = O.solve_prime(h, sT)
            assert_close(O.h_of_m(m, sT), h, atol=1e-12 * sT)
            assert (m > 0) == (h < a)
    with pytest.raises(ValueError):
        O.solve_prime(0.0, 1.0)
    q = O.prime_quote(25.0, float(O.sigma_T_1900(30)))
    assert_close(q["spread"], q["m"] + 25.0, rtol=1e-15)
    assert_close(q["p_exercise"], float(ndtr(-q["m"] / q["sigma_T"])), rtol=1e-15)


def test_prime_series_orders_and_law():
    """BA-01: the corrected series errs O(m^6) (4-term error < 2e-9 sigma_T at |m| <= .1 sigma_T, ratio of
    errors at m and m/2 about 2^6); the spec form errs O(m^2). BA-11: the law is exact at m = 0 and even in m."""
    for sT in (1.0, 50.0):
        for u in np.linspace(-0.1, 0.1, 9):
            m = u * sT
            assert abs(O.prime_series(m, sT) - O.h_of_m(m, sT)) < 2e-9 * sT
        e1 = O.prime_series(0.2 * sT, sT) - O.h_of_m(0.2 * sT, sT)
        e2 = O.prime_series(0.1 * sT, sT) - O.h_of_m(0.1 * sT, sT)
        assert 50 < e1 / e2 < 70
        s1 = O.prime_series_spec(0.2 * sT, sT) - O.h_of_m(0.2 * sT, sT)
        s2 = O.prime_series_spec(0.1 * sT, sT) - O.h_of_m(0.1 * sT, sT)
        assert 3.5 < s1 / s2 < 4.5
        assert_close(O.prime_law_ratio(0.0, sT), 1.0, rtol=1e-15)
        for u in (0.1, 0.6, 1.0):
            assert_close(O.prime_law_ratio(u * sT, sT), O.prime_law_ratio(-u * sT, sT), rtol=1e-13)
    with pytest.raises(ValueError):
        O.prime_series(0.1, 1.0, terms=5)


@pytest.mark.parametrize("n", [2, 3, 5])
def test_calls_of_more_root_expectation_and_positive_part(n):
    """BA-02: the root solves the reduced equation; E[payoff] = 0 by quadrature (1e-12 sigma_T); the positive
    expectation n E[(X - r)+] = n r/(n - 1) by quadrature."""
    c = O.call_of_more(n)
    assert abs(O.call_of_more_residual(c["u_star"], n)) < 1e-14
    for sT in (1.0, 3.0):
        assert abs(O.call_of_more_expectation_quad(n, sT)) < 1e-12 * sT
        r = c["u_star"] * sT
        assert_close(n * O.h_of_m_quad(r, sT), c["posexp_over_sigma_T"] * sT, rtol=1e-12)
    for bad in (1, 2.5, True):
        with pytest.raises(ValueError):
            O.call_of_more(bad)


# --------------------------------------------------------------------------------------------- #
# 3. first passage, absorbed density, bridge rule, take-profit
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("c,s,T", [(1 / SQ2PI, 1.0, 1.0), (2 / SQ2PI, 1.0, 1.0), (-3.0, 2.0, 0.7), (1.7, 1.0, 1.0)])
def test_first_passage_forms(c, s, T):
    """P_touch = int f (1e-10); the cdf at the median is 1/2; the density peaks at the mode; the relative
    median halves the touch probability; P_touch(c = 0) = 1."""
    assert_close(O.touch_prob_quad(c, s, T), O.touch_prob(c, s, T), atol=1e-10)
    assert_close(O.fp_cdf(O.fp_median(c, s), c, s), 0.5, rtol=1e-13)
    mo = O.fp_mode(c, s)
    assert O.fp_density(mo, c, s) > max(O.fp_density(mo * (1 - 1e-3), c, s), O.fp_density(mo * (1 + 1e-3), c, s))
    tr = O.relative_median(c, s, T)
    assert_close(O.fp_cdf(tr, c, s), 0.5 * O.touch_prob(c, s, T), rtol=1e-12)
    assert_close(O.touch_prob(0.0, s, T), 1.0, atol=1e-15)
    assert_close([O.fp_density(0.0, c, s), O.fp_cdf(-1.0, c, s)], 0.0, atol=1e-300)


def test_truncated_mean_closed_form_vs_quad_and_limit():
    """BA-22: closed form = quad (1e-9 relative), increasing in T toward 2c/(sigma_n sqrt(2 pi))."""
    vals = []
    for T in (1.0, 10.0, 100.0, 1e4):
        tm = O.truncated_mean(1.0, 1.0, T)
        assert_close(tm, O.truncated_mean_quad(1.0, 1.0, T), rtol=1e-9)
        vals.append(tm / math.sqrt(T))
    assert all(b > a for a, b in zip(vals, vals[1:]))
    assert vals[-1] < 2.0 / SQ2PI
    assert_close(O.truncated_mean(1.0, 1.0, 1e12) / 1e6, 2.0 / SQ2PI, rtol=1e-5)
    assert_close(O.truncated_mean(2.0, 3.0, 5.0), O.truncated_mean_quad(-2.0, 3.0, 5.0), rtol=1e-9)


@pytest.mark.parametrize("c", [1 / SQ2PI, 2 / SQ2PI, 1.7, -0.9])
def test_absorbed_density_mass_and_sign(c):
    """BL-G8: mass on the start side = 1 - P_touch (1e-12); density >= 0 there and 0 beyond the barrier."""
    assert_close(O.absorbed_mass_quad(c, 1.0, 1.0), O.no_touch_mass(c, 1.0, 1.0), atol=1e-12)
    x = np.linspace(-6.0, 6.0, 241)
    p = O.absorbed_density(x, c, 1.0, 1.0)
    assert np.all(p >= -1e-18)
    beyond = (x >= c) if c > 0 else (x <= c)
    assert_close(p[beyond], 0.0, atol=1e-300)


def test_bridge_crossing_rule_integrates_to_the_touch_probability():
    """BA-13: one bridge step from 0 over [0, T]: E[p_cross(0, X_T)] = P_touch (reflection), endpoint >= c
    counts as touched."""
    c, s, T = 0.8, 1.3, 0.9
    sT = s * math.sqrt(T)
    f = lambda x: O.bridge_cross_prob(0.0, x, c, s, T) * math.exp(-0.5 * (x / sT) ** 2) / (SQ2PI * sT)  # noqa: E731
    val = integrate.quad(f, -40 * sT, c, epsabs=1e-15, epsrel=1e-13)[0] + float(1.0 - ndtr(c / sT))
    assert_close(val, O.touch_prob(c, s, T), rtol=1e-12)
    assert_close(O.bridge_cross_prob(c, c - 1.0, c, s, T), 1.0, atol=1e-15)
    assert 0.0 < O.bridge_cross_prob(c - 0.1, c - 0.2, c, s, T) < 1.0


@pytest.mark.parametrize("cr", [0.3, 1.0, 2.0, 5.0])
def test_take_profit_forms_agree(cr):
    """BA-03: closed = printed = quad (1e-12 a); optional stopping = 0; BA-15 joint vs conditional."""
    for sT in (1.0, 68.6468):
        a = sT / SQ2PI
        tp = O.take_profit(cr * a, sT)
        assert_close(tp["e_plus_printed"], tp["e_plus"], atol=1e-12 * a)
        assert_close(tp["e_plus_quad"], tp["e_plus"], atol=1e-12 * a)
        assert abs(tp["optional_stopping"]) < 1e-12 * a
        u = cr / SQ2PI
        joint = integrate.quad(lambda x: float(O.absorbed_density(x, cr * a, sT, 1.0)), 0.0, cr * a,
                               epsabs=1e-15, epsrel=1e-13)[0]
        assert_close(tp["joint"], joint, atol=1e-13)
        assert_close(tp["conditional"], joint / float(2 * ndtr(u) - 1), rtol=1e-11)


def test_take_profit_limits_and_domain():
    assert_close(O.take_profit(50.0, 1.0)["e_plus"], 1.0 / SQ2PI, rtol=1e-14)
    assert O.take_profit(1e-9, 1.0)["e_plus"] < 1e-8
    with pytest.raises(ValueError):
        O.take_profit(0.0, 1.0)


# --------------------------------------------------------------------------------------------- #
# 3. carry, advantage, estimation, vol bridge, the 1900 tables
# --------------------------------------------------------------------------------------------- #
def test_buyer_advantage_exact_by_quadrature_and_first_order_printed_form():
    """BA-09: E+ = E[X+] by quad for X ~ N(mu, sigma_T^2); E+ - |E-| = mu; the printed form agrees to first
    order (difference O(mu^2))."""
    for mu, a in ((7.92, 27.386), (25.0, 27.386), (300.0, 95.525)):
        sT = a * SQ2PI
        dens = lambda x: math.exp(-0.5 * ((x - mu) / sT) ** 2) / (SQ2PI * sT)  # noqa: E731
        ep = integrate.quad(lambda x: x * dens(x), 0.0, mu + 40 * sT, epsabs=0, epsrel=1e-13)[0]
        em = integrate.quad(lambda x: -x * dens(x), mu - 40 * sT, 0.0, epsabs=0, epsrel=1e-13)[0]
        assert_close(ep - em, mu, rtol=1e-11)
        assert_close(O.buyer_advantage_exact(mu, sT), ep / (ep + em), rtol=1e-11)
        assert_close(O.directional_probability(mu, sT), float(ndtr(mu / sT)), rtol=1e-15)
    a = 10.0
    d1 = O.buyer_advantage_exact(0.1, a * SQ2PI) - O.buyer_advantage_printed(0.1, a)
    d2 = O.buyer_advantage_exact(0.05, a * SQ2PI) - O.buyer_advantage_printed(0.05, a)
    assert 3.5 < d1 / d2 < 4.5


def test_estimation_recovers_k_and_shows_the_undemeaned_bias():
    """BA-14 / BA-16 (seeded MC, 400k increments, |z| <= z_B(4, .01)): trading-day differences give
    mean|dX|/2 -> a1 and k_hat (dt = 365/307) -> 5; the undemeaned ratio at 5 c per step -> 1.0662, the
    demeaned ratio -> 1."""
    t2c = O.DAYS_PER_YEAR / O.TRADING_DAYS_1900
    n = 400_000
    zb = bonferroni_z(4, 0.01)
    sd = O.K_1900 * SQ2PI * math.sqrt(t2c)
    dX = O.simulate_increments(n, k=O.K_1900, dt=t2c, seed=11)
    se_k = O.K_1900 * math.sqrt(math.pi / 2 - 1) / math.sqrt(n)        # sd(|Z|) sqrt(2 pi)/2 per obs
    assert abs(O.k_hat(dX, t2c) - O.K_1900) / se_k <= zb
    assert abs(O.k_hat_undemeaned(dX, 1.0) - G["BL-G11"].values["a1_undemeaned_target"]) / (se_k * math.sqrt(t2c)) <= zb
    dY = O.simulate_increments(n, k=O.K_1900, dt=t2c, drift_per_unit=5.0 / t2c, seed=12)
    se_r = 1.0 / math.sqrt(n)
    assert abs(O.normality_ratio(dY, t2c, demean=False) - O.undemeaned_ratio_expected(5.0, sd)) / se_r <= zb
    assert abs(O.normality_ratio(dY, t2c) - 1.0) / se_r <= zb
    assert_close(O.sigma_hat(dX, t2c), O.K_1900 * SQ2PI, rtol=0.01)


def test_undemeaned_ratio_expectation_by_quadrature():
    for drift, sd in ((5.0, 13.67), (0.0, 1.0), (-2.0, 1.5)):
        dens = lambda x: math.exp(-0.5 * ((x - drift) / sd) ** 2) / (SQ2PI * sd)  # noqa: E731
        e_abs = integrate.quad(lambda x: abs(x) * dens(x), drift - 40 * sd, drift + 40 * sd, points=[0.0],
                               epsabs=0, epsrel=1e-13)[0]
        assert_close(O.undemeaned_ratio_expected(drift, sd), e_abs * math.sqrt(math.pi / 2) / sd, rtol=1e-12)


def test_vol_bridge_exact_series_inverse_and_bs_match():
    """BA-10: Bachelier ATM at the exact sigma_n equals Black-76 ATM; the inverse round-trips; exact /
    first-order = 1 - sigma^2 T/24 + O(sigma^4 T^2); the F-rule convergence |ratio - 1| ~ sigma^2 T/24."""
    for sig, F, T in ((0.2, 100.0, 1.0), (0.05, 101.26, 0.25), (0.8, 3.0, 2.0)):
        sn = O.normal_from_lognormal_exact(sig, F, T)
        assert_close(O.price_erfcx(F, F, T, sn), O.black76(F, F, T, sig), rtol=1e-13)
        assert_close(O.lognormal_from_normal_exact(sn, F, T), sig, rtol=1e-12)
        assert abs(sn / (F * sig) - (1 - sig ** 2 * T / 24)) < 0.01 * (sig ** 2 * T) ** 2
        assert_close(O.normal_from_lognormal_first_order(sig, F), F * sig, rtol=1e-15)
    conv = O.bridge_convergence(np.geomspace(0.4, 1e-3, 12))
    dev = np.abs(conv["ratio_minus_1"])
    assert np.all(np.diff(dev) < 0)
    small = conv["sigma_sqrt_T"] <= 0.1
    assert_close(conv["ratio_minus_1"][small] / conv["series"][small], 1.0, rtol=1e-2)
    s_rule = O.bridge_ratios(1e-4, 1.0, 0.05)["S_rule_ratio"]
    assert_close(s_rule, math.exp(-0.05), rtol=1e-8)


def test_1900_tables_structure_and_consistency():
    """BA-06 / BA-26: a = 5 sqrt t computed; a1, b1 from 365/307; every prime row inverts h; the 30-day
    exercise / profit probabilities agree with the paper's prose within 0.05 (soft)."""
    t = O.reproduce_1900_tables()
    for days, a in t["a_table"].items():
        assert_close(a, 5.0 * math.sqrt(days), rtol=1e-15)
    assert_close(t["a1"], 5.0 * math.sqrt(365 / 307), rtol=1e-15)
    assert_close(t["b1"], 0.264 * 365 / 307, rtol=1e-15)
    assert_close(t["median_1m"], float(ndtri(0.75)) * 5.0 * SQ2PI * math.sqrt(30), rtol=1e-15)
    assert len(t["primes"]) == 12
    for (days, h), q in t["primes"].items():
        assert_close(O.h_of_m_quad(q["m"], q["sigma_T"]), h, atol=1e-12 * q["sigma_T"])
    for h, pex, ppr in ((50, 0.75, 0.40), (25, 0.50, 0.30), (10, 0.25, 0.20)):
        assert abs(t["primes"][(30, h)]["p_exercise"] - pex) < 0.05
        assert abs(t["primes"][(30, h)]["p_profit"] - ppr) < 0.05
    assert set(t["directional"]) == set(t["directional_inputs"])


# --------------------------------------------------------------------------------------------- #
# 4. the golden index
# --------------------------------------------------------------------------------------------- #
APPENDIX_A_IDS = ("BA-G1", "BA-G2", "BA-G3", "BA-G7", "BA-G8", "BA-G10", "BA-G12", "BA-G13", "BL-G1", "BL-G3",
                  "BL-G4", "BL-G5", "BL-G6", "BL-G7", "BL-G8", "BL-G9", "BL-G12", "BL-G13", "BL-G14", "BL-G15")


def test_every_appendix_a_id_is_indexed_with_a_label():
    assert {i for ids in O.APPENDIX_A_ROWS.values() for i in ids} == set(APPENDIX_A_IDS)
    assert set(APPENDIX_A_IDS) <= set(G)
    for gid, g in G.items():
        assert re.fullmatch(r"\[(spec✓|own|errata-fix)[^\]]*\]", g.label), (gid, g.label)
        assert g.where and g.note, gid


def test_golden_errata_ids_exist_in_the_register():
    text = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    headings = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", text, flags=re.M))
    for gid, g in G.items():
        assert set(g.errata) <= headings, (gid, set(g.errata) - headings)
        for ref in re.findall(r"BA-\d{2}", g.label):
            assert ref in headings, (gid, ref)
    assert {f"BA-{i:02d}" for i in range(1, 29)} <= headings


def test_golden_mappings_are_read_only():
    with pytest.raises(TypeError):
        G["BA-G10"].values["call"]["delta"] = 0.0                          # type: ignore[index]
    with pytest.raises(TypeError):
        G["BL-G15"].values["primes"][(30, 50)]["m"] = 0.0                  # type: ignore[index]


def _walk(a, b, path, atol):
    if isinstance(b, Mapping):
        assert set(a) == set(b), path
        for k in b:
            _walk(a[k], b[k], f"{path}/{k}", atol)
    elif isinstance(b, (tuple, list)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _walk(x, y, f"{path}/{i}", atol)
    elif isinstance(b, str):
        assert a == b, path
    else:
        assert_close(a, b, rtol=1e-11, atol=atol, label=path)


#: absolute floors where a stored value is a difference of nearly equal numbers (series errors, residuals)
_REPLAY_ATOL = {"BL-G3": 1e-15, "BL-G5": 1e-15}


@pytest.mark.parametrize("gid", sorted(O._SPECS))
def test_stored_values_replay_from_the_oracle(gid):
    """Stored by recomputation: every literal equals ``recompute(gid)`` at rtol 1e-11 on this venv (BA-G7's
    tail prices are compared relatively, no absolute floor)."""
    _walk(O.recompute(gid), G[gid].values, gid, _REPLAY_ATOL.get(gid, 0.0))


def test_stored_values_satisfy_their_identities():
    """BA-G2 = _p5_oracle.bachelier; BL-G8 = 1 - P_touch by quad; BL-G13 / BL-G12 inputs; BA-G13 round trip."""
    v = G["BA-G2"].values
    assert_close(v["call"], P5.bachelier(100.0, 1.0, 1.0, 0.0, 100.0, "call"), rtol=1e-13)
    assert_close(v["put"], P5.bachelier(100.0, 100.0, 1.0, 0.0, 100.0, "put"), rtol=1e-13)
    for name, c in (("a", 1 / SQ2PI), ("2a", 2 / SQ2PI), ("1.7", 1.7)):
        assert_close(G["BL-G8"].values[name], O.absorbed_mass_quad(c, 1.0, 1.0), atol=1e-12)
    assert_close(G["BA-G13"].values["discounted_sigma"], 0.3, rtol=1e-14)
    assert_close(G["BA-G13"].values["atm_sigma"], 1.0, rtol=1e-14)
    assert_close(G["BL-G6"].values["a"]["p_touch"], O.touch_prob_quad(1 / SQ2PI, 1.0, 1.0), atol=1e-10)


_V = {gid: g.values for gid, g in G.items()}
_P15 = _V["BL-G15"]["primes"]
PRINTED = [
    (_V["BA-G1"]["call"], "0.3989422804014327"), (_V["BA-G2"]["call"], "107.4914161991277"),
    (_V["BA-G2"]["put"], "39.89422804014327"), (_V["BA-G3"]["call"], "0.6295360103159497"),
    (_V["BA-G3"]["put"], "0.1295360103159498"), (_V["BA-G7"]["underflow_d"], "-37.1"),
    (_V["BA-G8"]["price"], "0.3933039556972636"), (_V["BA-G8"]["delta"], "0.6113512946052392"),
    (_V["BA-G8"]["gamma"], "0.5420673935524315"), (_V["BA-G8"]["vega"], "0.5420673935524316"),
    (_V["BA-G8"]["theta"], "-0.06775842419405394"), (_V["BA-G8"]["dual_delta"], "-0.6113512946"),
    (_V["BA-G10"]["call"]["forward"], "101.51130646157189"), (_V["BA-G10"]["call"]["price"], "9.25101455934427"),
    (_V["BA-G10"]["put"]["price"], "2.900472827119076"), (_V["BA-G10"]["call"]["delta"], "0.670652047597"),
    (_V["BA-G10"]["call"]["gamma"], "0.025499664186"), (_V["BA-G10"]["call"]["vega"], "0.247460352166"),
    (_V["BA-G10"]["call"]["theta"], "-6.498612458137"), (_V["BA-G10"]["call"]["rho"], "28.907095100187"),
    (_V["BA-G10"]["call"]["epsilon"], "-33.532602379859"), (_V["BA-G10"]["call"]["rho_b"], "-4.625507279672"),
    (_V["BA-G10"]["call"]["vanna"], "-0.008178208614"), (_V["BA-G10"]["call"]["volga"], "0.002622901056"),
    (_V["BA-G10"]["put"]["theta"], "-3.84599004350"), (_V["BA-G10"]["put"]["rho"], "-17.42012572116"),
    (_V["BA-G13"]["discounted_price"], "0.15314995381804053"),
    (_V["BA-27"]["ratio"], "1.030455"), (_V["BA-27"]["gamma_S"], "0.0471732"), (_V["BA-27"]["d2V_dK2"], "0.0457790"),
    (_V["BA-28"]["gamma_atm"][4] / 1e4, "0.39894"), (_V["BA-28"]["vega_atm_limit"], "0.3989422804"),
    (_V["BL-G1"]["a"], "0.3989422804014327"), (_V["BL-G1"]["straddle"], "0.7978845608028654"),
    (_V["BL-G1"]["p_exceed_a"], "0.3449678672755814"), (_V["BL-G1"]["p_abs_exceed_2a"], "0.4249374836833619"),
    (_V["BL-G1"]["z75"], "0.6744897501960817"), (_V["BL-G1"]["alpha_over_k_sqrt_t"], "1.6906950787902986"),
    (_V["BL-G3"][0.1]["exact"], "0.350935331205"), (_V["BL-G3"][0.1]["spec_err"], "1.996e-3"),
    (_V["BL-G3"][0.1]["err3"], "1.661e-6"), (_V["BL-G3"][0.1]["err4"], "-1.661e-9"),
    (_V["BL-G3"][0.3]["spec_err"], "1.809e-2"), (_V["BL-G3"][0.3]["err3"], "1.334e-4"),
    (_V["BL-G3"][0.3]["err4"], "-1.202e-6"),
    (_V["BL-G4"][0.1], "0.9943"), (_V["BL-G4"][0.3], "0.9500"), (_V["BL-G4"][0.6], "0.8146"),
    (_V["BL-G4"][1.0], "0.5671"),
    (_V["BL-G5"][2]["u_star"], "0.27602980"), (_V["BL-G5"][2]["r_over_a"], "0.69190411"),
    (_V["BL-G5"][2]["p_success"], "0.391263"), (_V["BL-G5"][2]["posexp_over_sigma_T"], "0.552060"),
    (_V["BL-G5"][3]["u_star"], "0.43632656"), (_V["BL-G5"][3]["r_over_a"], "1.09370850"),
    (_V["BL-G5"][3]["p_success"], "0.331300"), (_V["BL-G5"][3]["posexp_over_sigma_T"], "0.654490"),
    (_V["BL-G5"][3]["residual_at_spec"], "6.21e-4"),
    (_V["BL-G6"]["a"]["p_touch"], "0.6899357346"), (_V["BL-G6"]["a"]["mode_over_T"], "0.05305165"),
    (_V["BL-G6"]["a"]["t_rel_over_T"], "0.1784485"), (_V["BL-G6"]["2a"]["p_touch"], "0.4249374837"),
    (_V["BL-G6"]["2a"]["mode_over_T"], "0.21220659"), (_V["BL-G6"]["2a"]["t_rel_over_T"], "0.4095270"),
    (_V["BL-G6"]["median_coefficient"], "2.1981093383"), (_V["BL-G6"]["a"]["median_over_mode"], "6.594328"),
    (_V["BL-G7"]["over_sqrt_T"][1.0], "0.166631"), (_V["BL-G7"]["over_sqrt_T"][10.0], "0.521222"),
    (_V["BL-G7"]["over_sqrt_T"][100.0], "0.701871"), (_V["BL-G7"]["over_sqrt_T"][1e4], "0.787924"),
    (_V["BL-G7"]["limit"], "0.7978845608"),
    (_V["BL-G8"]["a"], "0.31006426544884"), (_V["BL-G8"]["2a"], "0.57506251631664"),
    (_V["BL-G8"]["1.7"], "0.91086907448291"),
    (_V["BL-G9"][1.0]["e_plus_over_a"], "0.69756013"), (_V["BL-G9"][2.0]["e_plus_over_a"], "0.94115737"),
    (_V["BL-G9"][0.3]["e_plus_over_a"], "0.27148811"), (_V["BL-G9"][5.0]["e_plus_over_a"], "0.99998123"),
    (_V["BL-G9"][1.0]["joint"], "0.02253"), (_V["BL-G9"][1.0]["conditional"], "0.07267"),
    (_V["BL-G9"][2.0]["joint"], "0.13033"), (_V["BL-G9"][2.0]["conditional"], "0.22664"),
    (_V["BL-G11"]["undemeaned_ratio_drift5"], "1.066"),
    (_V["BL-G12"]["fwd_1m_nb_computed"], "0.54593"), (_V["BL-G12"]["fwd_1m_as_printed"], "0.54588"),
    (_V["BL-G12"]["cash_30d_drift_25"], "0.64214"), (_V["BL-G12"]["cash_30d_drift_coupon"], "0.64028"),
    (_V["BL-G12"]["cash_1y_drift_300"], "0.89488"), (_V["BL-G12"]["cash_1y_drift_300_a95.5"], "0.89494"),
    (_V["BL-G12"]["cash_1y_drift_25n_over_30"], "0.89801"),
    (_V["BL-G13"]["fwd_1m"][0], "0.5718"), (_V["BL-G13"]["fwd_1m"][1], "0.5632"),
    (_V["BL-G13"]["cash_30d"][0], "0.7142"), (_V["BL-G13"]["cash_30d"][1], "0.6567"),
    (_V["BL-G13"]["cash_1y"][0], "0.9628"), (_V["BL-G13"]["cash_1y"][1], "0.8055"),
    (_V["BL-G14"][(0.2, 1.0, 0.0)]["exact_over_first_order"], "0.9983358"),
    (_V["BL-G14"][(0.2, 1.0, 0.0)]["series"], "0.9983333"),
    (_V["BL-G14"][(0.2, 1.0, 0.0)]["F_rule_ratio"], "1.00167"),
    (_V["BL-G14"][(0.2, 1.0, 0.05)]["S_rule_ratio"], "0.95282"),
    (_V["BL-G14"][(0.05, 0.25, 0.05)]["exact_over_first_order"], "0.9999740"),
    (_V["BL-G14"][(0.05, 0.25, 0.05)]["F_rule_ratio"], "1.00003"),
    (_V["BL-G15"]["a_table"][10], "15.8114"), (_V["BL-G15"]["a_table"][20], "22.3607"),
    (_V["BL-G15"]["a_table"][30], "27.3861"), (_V["BL-G15"]["a_table"][45], "33.5410"),
    (_V["BL-G15"]["a1"], "5.451892"), (_V["BL-G15"]["b1"], "0.313876"),
    (_V["BL-G15"]["median_1m"], "46.3016"), (_V["BL-G15"]["median_1_trading_day"], "9.2175"),
    (_P15[(30, 50)]["sigma_T"], "68.6468"),
    (_P15[(30, 50)]["m"], "-37.325083"), (_P15[(30, 50)]["spread"], "12.674917"),
    (_P15[(30, 50)]["p_exercise"], "0.706685"), (_P15[(30, 50)]["p_profit"], "0.426756"),
    (_P15[(30, 25)]["m"], "4.912440"), (_P15[(30, 25)]["spread"], "29.912440"),
    (_P15[(30, 25)]["p_exercise"], "0.471476"), (_P15[(30, 25)]["p_profit"], "0.331511"),
    (_P15[(30, 10)]["m"], "47.266017"), (_P15[(30, 10)]["spread"], "57.266017"),
    (_P15[(30, 10)]["p_exercise"], "0.245557"), (_P15[(30, 10)]["p_profit"], "0.202081"),
] + [
    (_P15[(t, h)][f], s)
    for t, rows in ((10, ("-47.8045 -15.8741 13.4179", "2.1955 9.1259 23.4179", "0.8861 0.6556 0.3675",
                          "0.4779 0.4089 0.2773")),
                    (20, ("-42.8249 -5.0941 31.6809", "7.1751 19.9059 41.6809", "0.7776 0.5362 0.2860",
                          "0.4491 0.3612 0.2285")),
                    (45, ("-28.9736 18.7419 67.7642", "21.0264 43.7419 77.7642", "0.6348 0.4118 0.2101",
                          "0.4013 0.3014 0.1775")))
    for f, row in zip(("m", "spread", "p_exercise", "p_profit"), rows)
    for h, s in zip((50, 25, 10), row.split())
]


def _half_ulp(printed: str) -> float:
    mant, _, exp = printed.lower().partition("e")
    decimals = len(mant.split(".")[1]) if "." in mant else 0
    return 0.5 * 10.0 ** (int(exp or 0) - decimals)


@pytest.mark.parametrize("value,printed", PRINTED)
def test_contract_printed_digits_are_documentation(value, printed):
    """The contract's printed strings (§2.2, §3.2, §0.4, Appendix A) agree with the full-precision stored values
    at their own printed precision (half a unit in the last printed digit, floored at 4 eps |value| for the
    17-digit prints, which the readers produced with an algebraically equal float form, e.g. the naive put)."""
    atol = max(_half_ulp(printed) * (1 + 1e-9), 4 * np.finfo(float).eps * abs(value))
    assert_close(value, float(printed), atol=atol, label=printed)
