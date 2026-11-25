"""Self-test of the Phase 6 GARCH oracle ``dlab.tests._p6_oracle.garch`` (contract §1.4; sub-gate G0-garch).

The oracle is the golden source for B4 (``dlab.volforecast`` core) and B1's G-BIC row, so it is validated
here without reference to the code it will judge:

1. independence: the module imports only numpy / scipy / stdlib and the repository's earlier test
   oracles (an AST scan, itself checked on synthetic sources);
2. the contract §1.4 rows of this domain: G-REC (the spec §9.1 5-step hand recursion and its Gaussian /
   std-t log-likelihoods) against an exact rational recursion, rtol 1e-13; loop vs ``scipy.signal.lfilter``
   for (p, q) ∈ {(2,1), (1,2), (3,2), (2,0)} (plus the GJR and EWMA forms), rtol 1e-13; G-UNC against
   exact arithmetic, rtol 1e-12;
3. the other goldens of the domain, each recomputed in the test: G-FC (closed forms vs exact rational
   values, vs the general recursion, Monte Carlo cross-checks with Bonferroni bands), G-NIC, G-EWMA,
   G-SCALE (GV-10), G-GV07 (quadrature vs an Owen's-T closed form, and a Monte Carlo that separates κ⁻
   from P(z<0)), the G-RECOV band constants (GV-27), G-BIC (MS-32) and the VF3 backcast look-ahead row;
4. the Revision 2 ``qmle`` (VF4): the finite penalty without warnings, recorded optimizer warnings, the
   ℓ_dec = ℓ_x − n ln s map, optimality against an independent Nelder-Mead polish of an in-test
   likelihood, scale equivariance, the fixed constant-mean backcast, planted-value recovery; its standard
   errors (VF5) against complex-step derivatives of an in-test likelihood;
5. the golden index: every id present, ERRATA ids exist in specs/ERRATA.md, printed digits agree at their
   printed precision (documentation, contract §13.4), stored values agree with the recomputation (rtol
   1e-11 or tighter where scipy is involved, so the stored numpy 2.5.5 / scipy 1.18.1 values also hold on
   the numpy 1.26.4 / scipy 1.11.4 floor).

Measured runtimes: the whole file 3.4 s on numpy 2.5.5 / scipy 1.18.1 and 4.1 s on numpy 1.26.4 /
scipy 1.11.4; no test above 0.9 s (the slowest: the G-FC Monte Carlo cross-checks, the G-BIC table, the
GV-07 Monte Carlo and the planted-value recovery).

Sources: Phase 6 interface contract §0.3 VF3–VF6, §1.4, §2.4, §5.4, §13.4, Appendix A, Appendix B; ERRATA
GV-07, GV-10, GV-27, MS-32; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §9.1 (claim M9).
"""
from __future__ import annotations

import ast
import math
import pathlib
import re
import sys
import warnings
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType

import numpy as np
import pytest
from scipy import optimize, signal
from scipy.special import loggamma

from dlab.tests._helpers import BASE_SEED, assert_close, assert_mc_within, bonferroni_z, \
    independent_seeds
from dlab.tests._p6_oracle import garch as O

ORACLE = pathlib.Path(O.__file__)
REPO = pathlib.Path(__file__).resolve().parents[4]
G = O.GOLDENS
#: stored (numpy 2.5.5 / scipy 1.18.1) constant vs a scipy-dependent recomputation on either venv (§1.4)
XVENV = 1e-11
EPS5 = np.array(O._REC_EPS)
GARCH = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
GJR = {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90}


def _printed(s: str) -> tuple[float, float]:
    """(value, half a unit in the last printed place) of a contract-printed number."""
    d = Decimal(s)
    return float(d), 0.5 * 10.0 ** d.as_tuple().exponent


def _assert_printed(value, printed, label):
    if isinstance(printed, str):
        v, tol = _printed(printed)
        assert_close(value, v, atol=tol * (1 + 1e-9), label=label)
    else:
        for i, (a, s) in enumerate(zip(value, printed)):
            _assert_printed(a, s, f"{label}[{i}]")


def _sim(n, seed, omega=1e-6, alpha=(0.08,), gamma=(), beta=(0.90,)):
    return O.simulate(omega, alpha, gamma, beta, n, rng=np.random.default_rng(seed))[0]


# --------------------------------------------------------------------------------------------- #
# 1. independence (AST scan)
# --------------------------------------------------------------------------------------------- #
ALLOWED_DLAB = {"dlab.tests._p3_oracle", "dlab.tests._p4_oracle", "dlab.tests._p5_oracle",
                "dlab.tests.oracles.heston_lewis"}
DYNAMIC_IMPORT = {"__import__", "import_module"}


def _imported(source: str) -> list[str]:
    out = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = "." * node.level + (node.module or "")
            if node.level or base.split(".")[0] == "dlab":
                out += [f"{base}.{a.name}" for a in node.names]
            else:
                out.append(base)
        elif isinstance(node, (ast.Name, ast.Attribute)):
            name = node.id if isinstance(node, ast.Name) else node.attr
            if name in DYNAMIC_IMPORT:
                out.append(f"<dynamic {name}>")
    return out


def _bad_imports(source: str) -> list[str]:
    bad = set()
    for name in _imported(source):
        top = name.split(".")[0]
        if name in ALLOWED_DLAB or top in ("numpy", "scipy", "__future__"):
            continue
        if top and top in sys.stdlib_module_names:
            continue
        bad.add(name)
    return sorted(bad)


def test_import_scanner_flags_dlab_relative_dynamic_and_third_party_imports():
    src = ("import math\nimport numpy as np\nfrom scipy import stats\nfrom collections.abc import Mapping\n"
           "from dlab.tests import _p5_oracle\nimport dlab.tests._p4_oracle\n"
           "from dlab.volforecast import garch\nfrom dlab.tests._helpers import assert_close\n"
           "from . import econ\nimport dlab\nimport pandas\nimport importlib\n"
           "m = importlib.import_module('dlab')\n")
    assert _bad_imports(src) == ["..econ", "<dynamic import_module>", "dlab",
                                 "dlab.tests._helpers.assert_close", "dlab.volforecast.garch",
                                 "pandas"]


def test_oracle_imports_only_numpy_scipy_stdlib():
    assert _bad_imports(ORACLE.read_text(encoding="utf-8")) == []


# --------------------------------------------------------------------------------------------- #
# 2. exact references (fractions) for the hand recursion and the closed forms
# --------------------------------------------------------------------------------------------- #
def _fr(x) -> Fraction:
    return Fraction(str(x))


def _exact_backcast(eps) -> Fraction:
    lam = Fraction(94, 100)
    w = [lam ** i for i in range(min(75, len(eps)))]
    return sum(wi * _fr(e) ** 2 for wi, e in zip(w, eps)) / sum(w)


def _exact_garch(eps, omega, alpha, gamma=0.0, beta=0.0) -> list[Fraction]:
    """σ²_1..σ²_{n+1}, GARCH(1,1) / GJR(1,1) / ARCH(1) with the arch backcast (pre-sample ε²·1 = bc/2)."""
    e = [_fr(v) for v in eps]
    w, a, g, b = _fr(omega), _fr(alpha), _fr(gamma), _fr(beta)
    bc = _exact_backcast(eps)
    s2 = [w + a * bc + g * bc / 2 + b * bc]
    for t in range(1, len(e) + 1):
        x = e[t - 1]
        s2.append(w + (a + (g if x < 0 else 0)) * x * x + b * s2[-1])
    return s2


def _exact_ewma(eps, lam) -> list[Fraction]:
    e = [_fr(v) for v in eps]
    lam = _fr(lam)
    s2 = [_exact_backcast(eps)]
    for t in range(1, len(e) + 1):
        s2.append(lam * s2[-1] + (1 - lam) * e[t - 1] ** 2)
    return s2


def _loglik_normal(eps, s2):
    return sum(-0.5 * (math.log(2 * math.pi) + math.log(v) + e * e / v) for e, v in zip(eps, s2))


def _loglik_std_t(eps, s2, nu):
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
    return sum(c - 0.5 * math.log(v) - (nu + 1) / 2 * math.log1p(e * e / (v * (nu - 2)))
               for e, v in zip(eps, s2))


def test_g_rec_hand_recursion_matches_exact_arithmetic_and_the_stored_golden():
    """Contract §1.4 row G-REC (rtol 1e-13): the spec §9.1 5-step hand recursion, τ = min(75, 5) = 5."""
    v = G["G-REC"].values
    bc = float(_exact_backcast(O._REC_EPS))
    assert_close(O.backcast(EPS5), bc, rtol=1e-14, label="backcast")
    cases = {
        "garch_sigma2": (O.garch_loop(EPS5, 1e-6, (0.08,), (), (0.90,), include_next=True),
                         _exact_garch(O._REC_EPS, 1e-6, 0.08, 0.0, 0.90)),
        "gjr_sigma2": (O.garch_loop(EPS5, 1e-6, (0.04,), (0.10,), (0.88,), include_next=True),
                       _exact_garch(O._REC_EPS, 1e-6, 0.04, 0.10, 0.88)),
        "ewma_sigma2": (O.ewma_loop(EPS5, 0.94, include_next=True), _exact_ewma(O._REC_EPS, 0.94)),
        "arch1_sigma2": (O.garch_loop(EPS5, 2e-5, (0.5,), include_next=True),
                         _exact_garch(O._REC_EPS, 2e-5, 0.5)),
    }
    for key, (oracle, exact) in cases.items():
        exact = np.array([float(x) for x in exact])
        assert_close(oracle, exact, rtol=1e-13, label=key)
        assert_close(v[key], exact[:5], rtol=1e-13, label=f"stored {key}")
    assert_close(v["garch_sigma2_next"], float(_exact_garch(O._REC_EPS, 1e-6, 0.08, 0.0, 0.90)[5]),
                 rtol=1e-13, label="sigma2_6")
    assert_close(v["backcast"], bc, rtol=1e-14, label="stored backcast")
    # sigma2_1 rules of contract VF3
    assert_close(v["garch_sigma2"][0], 1e-6 + 0.98 * bc, rtol=1e-14, label="GARCH sigma2_1")
    assert_close(v["gjr_sigma2"][0], 1e-6 + 0.92 * bc + 0.10 * bc / 2, rtol=1e-14, label="GJR sigma2_1")
    assert_close(v["ewma_sigma2"][0], bc, rtol=1e-15, label="EWMA sigma2_1")
    # log-likelihoods on the exact path (spec claim M9 for std-t)
    s2 = [float(x) for x in _exact_garch(O._REC_EPS, 1e-6, 0.08, 0.0, 0.90)[:5]]
    ll_n = _loglik_normal(O._REC_EPS, s2)
    ll_t = _loglik_std_t(O._REC_EPS, s2, 6.0)
    assert_close(O.loglik(EPS5, GARCH), ll_n, rtol=1e-13, label="Gaussian loglik")
    assert_close(O.loglik(EPS5, {**GARCH, "nu": 6.0}, dist="t"), ll_t, rtol=1e-13, label="std-t loglik")
    assert_close(v["garch_loglik_normal"], ll_n, rtol=1e-13, label="stored Gaussian loglik")
    assert_close(v["garch_loglik_std_t"], ll_t, rtol=1e-13, label="stored std-t loglik")
    for key, printed in G["G-REC"].printed.items():
        _assert_printed(v[key], printed, f"G-REC printed {key}")


def test_g_unc_moments_match_exact_arithmetic():
    """Contract §1.4 row G-UNC (rtol 1e-12): σ̄² 5e-5, half-life, annualized vol; GJR P with κ⁻ = ½."""
    v = G["G-UNC"].values
    P = O.persistence((0.08,), (), (0.90,))
    vb = O.unconditional_variance(1e-6, P)
    vb_exact = float(Fraction(1, 10 ** 6) / (1 - Fraction(98, 100)))
    expect = {"persistence": 0.98, "sigma2_bar": vb_exact, "daily_vol": math.sqrt(vb_exact),
              "annualized_vol": math.sqrt(252 * vb_exact), "half_life": math.log(0.5) / math.log(0.98),
              "gjr_persistence": 0.975,
              "gjr_sigma2_bar": float(Fraction(1, 10 ** 6) / (1 - Fraction(975, 1000))),
              "gjr_half_life": math.log(0.5) / math.log(0.975)}
    got = {"persistence": P, "sigma2_bar": vb, "daily_vol": math.sqrt(vb),
           "annualized_vol": O.annualized_vol(vb), "half_life": O.half_life(P),
           "gjr_persistence": O.persistence((0.03,), (0.09,), (0.90,)),
           "gjr_sigma2_bar": O.unconditional_variance(1e-6, O.persistence((0.03,), (0.09,), (0.90,))),
           "gjr_half_life": O.half_life(O.persistence((0.03,), (0.09,), (0.90,)))}
    for key, e in expect.items():
        assert_close(got[key], e, rtol=1e-12, label=key)
        assert_close(v[key], e, rtol=1e-12, label=f"stored {key}")
    m = O.moments(GJR, o=1)
    assert_close([m["persistence"], m["unconditional_variance"], m["half_life"], m["kappa_minus"]],
                 [0.975, expect["gjr_sigma2_bar"], expect["gjr_half_life"], 0.5], rtol=1e-12,
                 label="moments(GJR)")
    assert math.isnan(O.unconditional_variance(1e-6, 1.0)) and math.isnan(O.half_life(1.0))
    for key, printed in G["G-UNC"].printed.items():
        _assert_printed(v[key], printed, f"G-UNC printed {key}")


# --------------------------------------------------------------------------------------------- #
# 3. loop vs lfilter (contract §1.4 row; B4's §5.4 row)
# --------------------------------------------------------------------------------------------- #
def _reader_loop(eps, omega, alphas, betas):
    """Reader ``vf_oracle.filter_garch_pq`` transcribed (any p, q; arch convention; no γ)."""
    e2 = np.asarray(eps) ** 2
    bc = O.backcast(eps)
    s2 = np.empty(e2.size)
    for t in range(e2.size):
        v = omega
        for j, a in enumerate(alphas):
            v += a * (bc if t - 1 - j < 0 else e2[t - 1 - j])
        for j, b in enumerate(betas):
            v += b * (bc if t - 1 - j < 0 else s2[t - 1 - j])
        s2[t] = v
    return s2


@pytest.mark.parametrize("alpha,gamma,beta", [
    ((0.05, 0.03), (), (0.9,)),                       # (p, q) = (2, 1)
    ((0.08,), (), (0.5, 0.4)),                        # (1, 2)
    ((0.04, 0.02, 0.02), (), (0.45, 0.45)),           # (3, 2)
    ((0.3, 0.2), (), ()),                             # (2, 0)
    ((0.03,), (0.09,), (0.90,)),                      # GJR (1, 1, 1)
    ((0.03, 0.02), (0.05,), (0.5, 0.3)),              # GJR (2, 1, 2)
])
def test_loop_and_lfilter_recursions_agree(alpha, gamma, beta):
    """Contract §1.4 row (rtol 1e-13; reader g09 measured 8.2e-16) on the reader's data (n 3000, seed 5)."""
    r = _sim(3000, 5)
    loop = O.garch_loop(r, 1e-6, alpha, gamma, beta, include_next=True)
    fast = O.garch_lfilter(r, 1e-6, alpha, gamma, beta, include_next=True)
    assert_close(fast, loop, rtol=1e-13, label=f"lfilter vs loop {alpha} {gamma} {beta}")
    if not gamma:
        assert_close(loop[:-1], _reader_loop(r, 1e-6, alpha, beta), rtol=1e-15, label="reader loop")
    # explicit backcast / negative pre-sample overrides reach both forms identically
    loop2 = O.garch_loop(r, 1e-6, alpha, gamma, beta, bc=2e-4, neg_bc=0.3e-4)
    fast2 = O.garch_lfilter(r, 1e-6, alpha, gamma, beta, bc=2e-4, neg_bc=0.3e-4)
    assert_close(fast2, loop2, rtol=1e-13, label="overrides")


def test_ewma_loop_is_the_garch11_recursion_with_zero_omega():
    r = _sim(3000, 5)
    lam = 0.94
    ew = O.ewma_loop(r, lam, include_next=True)
    assert_close(ew, O.garch_lfilter(r, 0.0, (1 - lam,), (), (lam,), include_next=True), rtol=1e-13,
                 label="EWMA vs GARCH(0, 1-lam, lam)")
    assert_close(ew[0], O.backcast(r), rtol=1e-15, label="EWMA sigma2_1 = bc")


def test_backcast_uses_the_first_min_75_n_observations():
    r = _sim(200, 7)
    w = O.backcast_weights(r.size)
    assert w.size == 75
    assert_close(w.sum(), 1.0, rtol=1e-15, label="weights sum")
    assert_close(w[1:] / w[:-1], 0.94, rtol=1e-14, label="decay")
    r2 = r.copy()
    r2[75:] *= 5.0
    assert_close(O.backcast(r2), O.backcast(r), rtol=1e-15, label="index >= 75 unused")
    assert O.backcast_weights(5).size == 5
    # constant mean: the backcast is taken from r - mean(r) (VF3)
    f = O.filter_variance(r, {"mu": 0.001, **GARCH}, mean="constant")
    assert_close(f["backcast"], O.backcast(r - r.mean()), rtol=1e-15, label="constant-mean backcast")
    assert_close(f["eps"], r - 0.001, rtol=1e-15, label="eps = r - mu")


def test_vf3_backcast_lookahead_row():
    """Contract §5.4 row (VF3): perturbing e_60 ×3 moves σ²_1 by 1.14% and σ²_11 by 0.42% (the in-window
    look-ahead of the backcast); perturbing index 100 moves nothing at indices ≤ 100."""
    v = G["VF3-LOOKAHEAD"].values
    r = _sim(500, 12)
    base = O.garch_loop(r, 1e-6, (0.08,), (), (0.90,))
    r2 = r.copy()
    r2[60] *= 3.0
    rc = np.abs(O.garch_loop(r2, 1e-6, (0.08,), (), (0.90,)) - base) / base
    for i in (0, 10, 40, 60):
        assert_close(rc[i], v[f"rel_change_sigma2_{i}"], rtol=1e-12, label=f"rel change {i}")
    assert rc[0] > 0.0 and np.all(rc[:61] > 0.0)
    r3 = r.copy()
    r3[100] *= 3.0
    pert3 = O.garch_loop(r3, 1e-6, (0.08,), (), (0.90,))
    assert_close(pert3[:101], base[:101], rtol=1e-15, label="nothing <= 100 moves")
    assert abs(pert3[101] - base[101]) > 1e-3 * base[101]
    for key, printed in G["VF3-LOOKAHEAD"].printed.items():
        _assert_printed(v[key], printed, f"printed {key}")


# --------------------------------------------------------------------------------------------- #
# 4. forecasts, NIC, EWMA, scale identity
# --------------------------------------------------------------------------------------------- #
def test_g_fc_closed_forms_match_exact_arithmetic_and_the_general_recursion():
    """G-FC (rtol 1e-12): σ²_{t+1} = 2σ̄², E σ² at h 1/2/10/21/63/252, TV(21), TV(252); TV = cumsum;
    h → ∞ → σ̄²; the general recursion reproduces the closed form (GARCH and GJR with κ⁻)."""
    v = G["G-FC"].values
    vb_e, P_e = Fraction(5, 10 ** 5), Fraction(98, 100)
    path_e = [float(vb_e * (1 + P_e ** (h - 1))) for h in range(1, 253)]
    tv_e = [float(H * vb_e + vb_e * (1 - P_e ** H) / (1 - P_e)) for H in range(1, 253)]
    P = O.persistence((0.08,), (), (0.90,))
    vb = O.unconditional_variance(1e-6, P)
    path = O.forecast_closed(2 * vb, 1e-6, P, 252)
    tv = O.total_variance_closed(2 * vb, 1e-6, P, 252)
    assert_close(path, path_e, rtol=1e-12, label="closed path vs exact")
    assert_close(tv, tv_e, rtol=1e-12, label="closed TV vs exact")
    assert_close(np.cumsum(path), tv, rtol=1e-13, label="TV = cumsum")
    hz = G["G-FC"].setup["horizons"]
    assert_close(v["path"], [path_e[h - 1] for h in hz], rtol=1e-12, label="stored path")
    assert_close([v["TV21"], v["TV252"]], [tv_e[20], tv_e[251]], rtol=1e-12, label="stored TV")
    assert_close(O.forecast_closed(2 * vb, 1e-6, P, 5000)[-1], vb, rtol=1e-12, label="h -> inf")
    # general recursion: a history giving sigma2_{t+1} = 2 sigma_bar^2 (eps_t^2 = sigma_t^2 = h0)
    h0 = (2 * vb - 1e-6) / 0.98
    rec = O.forecast_recursion(1e-6, (0.08,), (), (0.90,), e2_hist=[h0], sigma2_hist=[h0], horizon=252)
    assert_close(rec, path, rtol=1e-12, label="recursion vs closed (GARCH)")
    # GJR: sigma2_{t+1} from the data (indicator), then kappa- = 1/2 for k >= 1
    e2, neg, s2 = 4e-5, 4e-5, 3e-5
    rec = O.forecast_recursion(1e-6, (0.03,), (0.09,), (0.90,), e2_hist=[e2], neg_hist=[neg],
                               sigma2_hist=[s2], horizon=100)
    s1 = 1e-6 + 0.03 * e2 + 0.09 * neg + 0.90 * s2
    assert_close(rec, O.forecast_closed(s1, 1e-6, 0.975, 100), rtol=1e-12, label="recursion vs closed (GJR)")
    with pytest.raises(ValueError):
        O.forecast_closed(1e-4, 1e-6, 1.0, 5)
    for key, printed in G["G-FC"].printed.items():
        _assert_printed(v[key], printed, f"G-FC printed {key}")


def test_garch22_recursion_by_hand_and_forecast_from_returns():
    """GARCH(2,2) (1e-6, α .05/.03, β .5/.4) from the reader g09 history (chronological; ε_t² 3e-5,
    σ_t² 6e-5): h = 1..3 by hand; ``forecast_from_returns`` starts at the filter's σ²_{n+1}."""
    v = G["G-FC"].values
    s = G["G-FC"].setup
    f = O.forecast_recursion(1e-6, (0.05, 0.03), (), (0.5, 0.4), e2_hist=s["garch22_e2_hist"],
                             sigma2_hist=s["garch22_sigma2_hist"], horizon=40)
    h1 = 1e-6 + 0.05 * 3e-5 + 0.03 * 8e-5 + 0.5 * 6e-5 + 0.4 * 5e-5
    h2 = 1e-6 + 0.05 * h1 + 0.03 * 3e-5 + 0.5 * h1 + 0.4 * 6e-5
    h3 = 1e-6 + 0.05 * h2 + 0.03 * h1 + 0.5 * h2 + 0.4 * h1
    assert_close(f[:3], [h1, h2, h3], rtol=1e-14, label="GARCH(2,2) by hand")
    assert_close(v["garch22_path"], f[[h - 1 for h in s["garch22_horizons"]]], rtol=1e-13,
                 label="stored GARCH(2,2) path")
    assert_close(v["garch22_sigma2_bar"], 1e-6 / (1 - 0.98), rtol=1e-12, label="GARCH(2,2) limit")
    # from data: GJR(2,1,2) and GARCH(1,1) on a simulated sample
    r = _sim(800, 3)
    prm = {"omega": 1e-6, "alpha[1]": 0.03, "alpha[2]": 0.02, "gamma[1]": 0.05, "beta[1]": 0.5,
           "beta[2]": 0.35}
    fr = O.forecast_from_returns(r, prm, 30, p=2, o=1, q=2)
    nxt = O.garch_loop(r, 1e-6, (0.03, 0.02), (0.05,), (0.5, 0.35), include_next=True)[-1]
    assert_close([fr["variance"][0], fr["sigma2_next"]], [nxt, nxt], rtol=1e-15, label="h = 1 = filter")
    assert_close(fr["total_variance"], np.cumsum(fr["variance"]), rtol=1e-15, label="cumsum")
    fr11 = O.forecast_from_returns(r, GARCH, 60)
    assert_close(fr11["variance"], O.forecast_closed(fr11["sigma2_next"], 1e-6, 0.98, 60), rtol=1e-12,
                 label="GARCH(1,1) from returns = closed form")
    hist = O.history_from_filter(r[:1], [5e-5], bc=2e-5, lags=3)
    assert_close(hist["e2_hist"][:2] + hist["neg_hist"][:2] + hist["sigma2_hist"],
                 [2e-5, 2e-5, 1e-5, 1e-5, 2e-5, 2e-5, 5e-5], rtol=1e-15, label="left padding")


def test_g_fc_monte_carlo_cross_checks():
    """G-FC MC (contract: 1e5 paths slow for the library; the oracle's own MC is cheap): simulated
    E σ²_{t+h} vs the closed form at h 2/5/10/20/60 for normal and std-t ν 5 innovations, and the
    GARCH(2,2) recursion vs MC at h 2/3/10/40; one Bonferroni family per test (14 cells)."""
    P = 0.98
    vb = 1e-6 / (1 - P)
    hz = np.array(G["G-FC"].setup["mc_horizons"])
    closed = O.forecast_closed(2 * vb, 1e-6, P, 60)
    h0 = (2 * vb - 1e-6) / 0.98
    rng_n, rng_t, rng_22 = independent_seeds(3, base=BASE_SEED + 604)
    est, se, truth = [], [], []
    for rng, draw in ((rng_n, O.normal_draws), (rng_t, lambda g, m: O.std_t_draws(g, 5.0, m))):
        mc, mse = O.mc_forecast(1e-6, (0.08,), (), (0.90,), e2_hist=[h0], sigma2_hist=[h0], horizon=60,
                                n_paths=100_000, rng=rng, draw=draw)
        assert_close(mc[0], closed[0], rtol=1e-13, label="h = 1 deterministic")
        est += list(mc[hz - 1]); se += list(mse[hz - 1]); truth += list(closed[hz - 1])
    s = G["G-FC"].setup
    f22 = O.forecast_recursion(1e-6, (0.05, 0.03), (), (0.5, 0.4), e2_hist=s["garch22_e2_hist"],
                               sigma2_hist=s["garch22_sigma2_hist"], horizon=40)
    mc, mse = O.mc_forecast(1e-6, (0.05, 0.03), (), (0.5, 0.4), e2_hist=s["garch22_e2_hist"],
                            sigma2_hist=s["garch22_sigma2_hist"], horizon=40, n_paths=100_000, rng=rng_22)
    assert_close(mc[0], f22[0], rtol=1e-13, label="GARCH(2,2) h = 1")
    idx = np.array([2, 3, 10, 40]) - 1
    est += list(mc[idx]); se += list(mse[idx]); truth += list(f22[idx])
    assert_mc_within(est, se, truth, n_tests=len(est), alpha=0.01, label="G-FC MC")


def test_g_nic_slope_ratio_and_curve():
    """G-NIC (rtol 1e-9): GJR (α .03, γ .09, β .90) |slope(−e)|/|slope(+e)| = (α + γ)/α = 4."""
    v = G["G-NIC"].values
    for e, stored in zip((0.01, 0.02), v["slope_ratio"]):
        r = O.nic_slope_ratio(e, 1e-6, 0.03, 0.09, 0.90)
        assert_close(r, 4.0, rtol=1e-9, label=f"ratio at {e}")
        assert_close(stored, 4.0, rtol=1e-9, label=f"stored ratio at {e}")
    vb = 1e-6 / (1 - 0.975)
    e = np.linspace(-0.05, 0.05, 11)
    expect = 1e-6 + np.where(e < 0, 0.12, 0.03) * e * e + 0.90 * vb
    assert_close(O.news_impact(e, 1e-6, 0.03, 0.09, 0.90), expect, rtol=1e-14, label="NIC curve")
    assert_close(O.news_impact(e, 1e-6, 0.03, 0.09, 0.90, sigma2_prev=2e-4),
                 expect - 0.90 * vb + 0.90 * 2e-4, rtol=1e-14, label="NIC sigma2_prev")
    _assert_printed(v["slope_ratio"][0], G["G-NIC"].printed["slope_ratio"], "printed ratio")


def test_g_ewma_weights_and_window_statistics():
    """G-EWMA (rtol 1e-14): Σ of the first 10 / 75 / 250 weights = 1 − λⁿ; 1/(1 − λ), λ/(1 − λ),
    ln ½ / ln λ."""
    v = G["G-EWMA"].values
    w = O.ewma_weights(0.94, 250)
    sums = [w[:n].sum() for n in (10, 75, 250)]
    exact = [float(1 - Fraction(94, 100) ** n) for n in (10, 75, 250)]
    assert_close(sums, exact, rtol=1e-14, label="weight sums")
    assert_close(v["weight_sums"], exact, rtol=1e-14, label="stored sums")
    stats_ = O.ewma_window_stats(0.94)
    expect = {"effective_window": 1 / 0.06, "centre_of_mass": 0.94 / 0.06,
              "weight_half_life": math.log(0.5) / math.log(0.94)}
    for key, e in expect.items():
        assert_close(stats_[key], e, rtol=1e-14, label=key)
        assert_close(v[key], e, rtol=1e-14, label=f"stored {key}")
    for key, printed in G["G-EWMA"].printed.items():
        _assert_printed(v[key], printed, f"printed {key}")


def test_g_scale_loglik_identity_at_fixed_parameters():
    """G-SCALE (GV-10; atol 1e-8): ℓ(c r; c²ω) − ℓ(r; ω) = −n ln c for GARCH, GJR and std-t, n 2000,
    c 100 (the backcast scales by c² with the data)."""
    v = G["G-SCALE"].values
    r = _sim(2000, 11)
    target = -2000 * math.log(100.0)
    assert_close(v["minus_n_ln_c"], target, rtol=1e-15, label="stored -n ln c")
    for nm, prm, dist, o in (("garch", GARCH, "normal", 0), ("gjr", GJR, "normal", 1),
                             ("std_t", {**GARCH, "nu": 7.0}, "t", 0)):
        scaled = {**prm, "omega": prm["omega"] * 1e4}
        d = O.loglik(100.0 * r, scaled, o=o, dist=dist) - O.loglik(r, prm, o=o, dist=dist)
        assert_close(d, target, atol=1e-8, label=nm)
        assert_close(v[f"delta_loglik_{nm}"], target, atol=1e-8, label=f"stored {nm}")
    _assert_printed(target, G["G-SCALE"].printed["minus_n_ln_c"], "printed -n ln 100")
    assert_close(O.bic_pct(0.0, 2000), -2 * target, rtol=1e-15, label="bic_pct shift")


# --------------------------------------------------------------------------------------------- #
# 5. GV-07: κ⁻ vs P(z<0) for a skewed law
# --------------------------------------------------------------------------------------------- #
def test_g_gv07_skew_normal_moments_by_quadrature_and_closed_form():
    """Standardized skew-normal(a = −4): P(z<0) and κ⁻ = E[z²·1(z<0)] by quadrature (reader g04 §7)
    and by the Owen's-T closed form (no quadrature) agree at rtol 1e-12; the law is standardized."""
    q = O.skewnorm_standardized(-4.0)
    c = O.skewnorm_standardized_closed(-4.0)
    assert_close([q["P_neg"], q["kappa_minus"]], [c["P_neg"], c["kappa_minus"]], rtol=1e-12,
                 label="quad vs closed")
    assert_close(q["P_neg_owens"], c["P_neg"], rtol=1e-15, label="Owen's T")
    assert_close(q["mean"], 0.0, atol=1e-12, label="E z")
    assert_close(q["var"], 1.0, rtol=1e-12, label="E z^2")
    # the symmetric limit a = 0: P(z<0) = kappa- = 1/2
    c0 = O.skewnorm_standardized_closed(0.0)
    assert_close([c0["P_neg"], c0["kappa_minus"]], [0.5, 0.5], rtol=1e-15, label="a = 0")
    assert_close([O.kappa_minus("normal"), O.kappa_minus("t", 5.0), O.KAPPA_MINUS_SYMMETRIC],
                 0.5, rtol=1e-15, label="symmetric kappa-")
    v = G["G-GV07"].values
    assert_close([v["P_neg"], v["kappa_minus"]], [c["P_neg"], c["kappa_minus"]], rtol=XVENV,
                 label="stored P_neg, kappa-")


def test_g_gv07_forecast_values_recomputed():
    """GJR (1e-6, .03, .09, .90) with the skew-normal: persistence, σ̄² and E σ²_{t+60} (from
    σ²_{t+1} = 1.5σ̄²_κ) under κ⁻ vs the wrong P(z<0) rule (ERRATA GV-07 clarification)."""
    v = G["G-GV07"].values
    c = O.skewnorm_standardized_closed(-4.0)
    pk = 0.03 + c["kappa_minus"] * 0.09 + 0.90
    pp = 0.03 + c["P_neg"] * 0.09 + 0.90
    vk, vp = 1e-6 / (1 - pk), 1e-6 / (1 - pp)
    s1 = 1.5 * vk
    fk = vk + pk ** 59 * (s1 - vk)
    fp = vp + pp ** 59 * (s1 - vp)
    expect = {"persistence_kappa": pk, "persistence_P_neg": pp, "sigma2_bar_kappa": vk,
              "sigma2_bar_P_neg": vp, "sigma2_next": s1, "forecast60_kappa": fk, "forecast60_P_neg": fp}
    for key, e in expect.items():
        assert_close(v[key], e, rtol=XVENV, label=key)
    assert_close(O.persistence((0.03,), (0.09,), (0.90,), kappa_minus=c["kappa_minus"]), pk, rtol=1e-14,
                 label="persistence(kappa)")
    for key, printed in G["G-GV07"].printed.items():
        _assert_printed(v[key], printed, f"printed {key}")


def test_g_gv07_monte_carlo_separates_kappa_minus_from_p_negative():
    """GJR with standardized skew-normal(−4) innovations, 1e5 paths: E σ²_{t+h} (h 2, 10, 60) agrees with
    the κ⁻ forecast within z_B(3, .01) and rejects the P(z<0) forecast at h 60 by |z| > 20 (reader:
    +0.32 vs +84.8)."""
    v = G["G-GV07"].values
    c = O.skewnorm_standardized_closed(-4.0)
    pk = O.persistence((0.03,), (0.09,), (0.90,), kappa_minus=c["kappa_minus"])
    pp = O.persistence((0.03,), (0.09,), (0.90,), kappa_minus=c["P_neg"])
    s1 = v["sigma2_next"]
    (rng,) = independent_seeds(1, base=BASE_SEED + 607)
    mc, se = O.mc_forecast(1e-6, (0.03,), (0.09,), (0.90,), e2_hist=[0.0], neg_hist=[0.0],
                           sigma2_hist=[(s1 - 1e-6) / 0.90], horizon=60, n_paths=100_000, rng=rng,
                           draw=lambda g, m: O.skewnorm_standardized_draws(g, -4.0, m))
    assert_close(mc[0], s1, rtol=1e-13, label="h = 1")
    idx = np.array([2, 10, 60]) - 1
    assert_mc_within(mc[idx], se[idx], O.forecast_closed(s1, 1e-6, pk, 60)[idx], n_tests=3,
                     label="kappa- forecast")
    z_wrong = (mc[59] - O.forecast_closed(s1, 1e-6, pp, 60)[59]) / se[59]
    assert z_wrong > 20.0, z_wrong


# --------------------------------------------------------------------------------------------- #
# 6. simulation
# --------------------------------------------------------------------------------------------- #
def _reader_simulate(omega, alpha, beta, n, rng, burn=500):
    """Reader ``vf_oracle.simulate_garch11`` transcribed."""
    tot = n + burn
    z = rng.standard_normal(tot)
    s2 = np.empty(tot)
    eps = np.empty(tot)
    s2[0] = omega / (1 - alpha - beta)
    eps[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, tot):
        s2[t] = omega + alpha * eps[t - 1] ** 2 + beta * s2[t - 1]
        eps[t] = np.sqrt(s2[t]) * z[t]
    return eps[burn:], s2[burn:]


@pytest.mark.parametrize("seed,n", [(0, 5000), (11, 2000), (12, 500), (5, 3000)])
def test_simulate_reproduces_the_reader_paths(seed, n):
    """Every golden data set of this domain is the reader's simulated path, reproduced draw for draw."""
    e1, s1 = _reader_simulate(1e-6, 0.08, 0.90, n, np.random.default_rng(seed))
    e2, s2 = O.simulate(1e-6, (0.08,), (), (0.90,), n, rng=np.random.default_rng(seed))
    assert_close(e2, e1, rtol=1e-15, atol=1e-300, label="returns")
    assert_close(s2, s1, rtol=1e-15, label="sigma2")


def test_simulate_gjr_t_and_input_rules():
    z = np.random.default_rng(1).standard_normal(30)
    e, s2 = O.simulate(1e-6, (0.03,), (0.09,), (0.90,), 20, z=z, burn=10, sigma2_0=4e-5)
    s, ee = [4e-5], [math.sqrt(4e-5) * z[0]]
    for t in range(1, 30):
        s.append(1e-6 + (0.03 + 0.09 * (ee[-1] < 0)) * ee[-1] ** 2 + 0.90 * s[-1])
        ee.append(math.sqrt(s[-1]) * z[t])
    assert_close(e, ee[10:], rtol=1e-14, atol=1e-300, label="GJR eps")
    assert_close(s2, s[10:], rtol=1e-14, label="GJR sigma2")
    (rng,) = independent_seeds(1, base=BASE_SEED + 609)
    d = O.std_t_draws(rng, 5.0, 1_000_000)
    assert_mc_within(np.mean(d * d), math.sqrt(8.0 / d.size), 1.0, label="std-t unit variance")
    with pytest.raises(ValueError):
        O.simulate(1e-6, (0.1,), (), (0.9,), 10, rng=np.random.default_rng(0))   # IGARCH needs sigma2_0
    with pytest.raises(ValueError):
        O.simulate(1e-6, (0.08,), (), (0.90,), 10, z=np.zeros(5), burn=0)


# --------------------------------------------------------------------------------------------- #
# 7. QMLE (Revision 2: garch.qmle with the VF4 penalty and errstate rules) and standard errors
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def r0():
    """The G-BIC / G-RECOV seed-0 sample: simulate(1e-6, .08, .90), n 5000, default_rng(0)."""
    return _sim(5000, 0)


@pytest.fixture(scope="module")
def fit0(r0):
    return O.qmle(r0, with_se=True)


def test_objective_returns_the_finite_penalty_without_warnings(r0):
    """VF4: a trial point with σ² ≤ 0, an overflowing σ² or ν < 2 gives ``PENALTY`` (finite), never a
    warning, ±inf or NaN."""
    pn = O.ScaledProblem(r0[:500])
    pt = O.ScaledProblem(r0[:500], dist="t")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bad = [pn.objective([-5.0, 0.0, 0.0]),                 # sigma2 < 0 (log of a negative)
               pn.objective([1.0, 0.0, 1e308]),                # sigma2 overflows to inf
               pt.objective([0.05, 0.05, 0.9, 1.5])]           # nu < 2
        ok = pn.objective([0.05, 0.05, 0.90])
    assert_close(bad, O.PENALTY, rtol=1e-15, label="penalty")
    assert math.isfinite(ok) and ok < 1e3


def test_qmle_records_optimizer_warnings_and_never_raises(r0, monkeypatch):
    """VF4: a ``minimize`` that emits scipy's SLSQP clip RuntimeWarning is recorded (message → count) and
    not re-raised, even under ``simplefilter("error", RuntimeWarning)``."""
    real = optimize.minimize
    # injected copy of scipy's message, tagged so that a genuine clip warning (scipy 1.11) counts apart
    msg = "[injected] Values in x were outside bounds during a minimize step, clipping to bounds"

    def noisy(*a, **k):
        warnings.warn(msg, RuntimeWarning)
        return real(*a, **k)

    monkeypatch.setattr(O.optimize, "minimize", noisy)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fr = O.qmle(r0[:1000], n_best=1)
    assert fr["converged"]
    rec = dict(fr["optimizer_warnings"])
    assert rec[f"RuntimeWarning: {msg}"] == 1
    assert all(isinstance(c, int) and c >= 1 for c in rec.values())
    assert isinstance(fr["optimizer_warnings"], MappingProxyType)


def test_qmle_loglik_maps_back_exactly(fit0, r0):
    """ℓ_dec = ℓ_x − n ln s: the reported log-likelihood equals the decimal-scale loop filter at the
    mapped-back parameters; AIC / BIC / bic_pct follow from it (GV-10)."""
    fr = fit0
    assert fr["converged"] and fr["n"] == 5000 and fr["k"] == 3
    assert fr["names"] == ("omega", "alpha[1]", "beta[1]")
    assert_close(fr["loglik"], O.loglik(r0, fr["params"]), rtol=1e-12, label="l_dec")
    assert_close(fr["backcast"], O.backcast(r0), rtol=1e-13, label="backcast")
    assert_close(fr["scale"], math.sqrt(np.mean(r0 * r0)), rtol=1e-15, label="RMS scale")
    ll = fr["loglik"]
    assert_close([fr["aic"], fr["bic"], fr["bic_pct"]],
                 [-2 * ll + 6, -2 * ll + 3 * math.log(5000), -2 * ll + 3 * math.log(5000)
                  + 2 * 5000 * math.log(100)], rtol=1e-14, label="criteria")
    assert_close(fr["persistence"], fr["params"]["alpha[1]"] + fr["params"]["beta[1]"], rtol=1e-15,
                 label="persistence")


def _garch_ll_lfilter(x, th, bc):
    """In-test GARCH(1,1)-normal terms through ``lfilter`` with an explicit initial state (reader
    ``vf_oracle.filter_garch11`` form; real parameters)."""
    om, a, b = th
    e2lag = np.concatenate([[bc], x[:-1] ** 2])
    s2, _ = signal.lfilter([1.0], [1.0, -b], om + a * e2lag, zi=[b * bc])
    return -0.5 * (np.log(2 * np.pi) + np.log(s2) + x * x / s2)


def _garch_ll(x, th, bc, dist="normal"):
    """In-test GARCH(1,1) terms by a Python loop over complex scalars (for complex-step derivatives)."""
    om, a, b = complex(th[0]), complex(th[1]), complex(th[2])
    e2 = (x * x).tolist()
    s2 = [om + (a + b) * bc]
    for t in range(1, len(e2)):
        s2.append(om + a * e2[t - 1] + b * s2[-1])
    s2 = np.array(s2)
    e2 = np.asarray(e2)
    if dist == "normal":
        return -0.5 * (np.log(2 * np.pi) + np.log(s2) + e2 / s2)
    nu = th[3]
    c = loggamma((nu + 1) / 2) - loggamma(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
    return c - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(e2 / (s2 * (nu - 2)))


def test_qmle_optimum_survives_an_independent_nelder_mead_polish(fit0, r0):
    """Optimality: Nelder-Mead on an in-test likelihood, started at the oracle's optimum, cannot raise the
    log-likelihood by more than 1e-6 (the oracle's SLSQP stops at ftol 1e-12 on the mean objective)."""
    s = fit0["scale"]
    x = r0 / s
    w = 0.94 ** np.arange(75)
    bc = float(np.sum(w / w.sum() * x[:75] ** 2))

    def nll(th):
        if th[0] <= 0 or th[1] < 0 or th[2] < 0 or th[1] + th[2] >= 1:
            return 1e12
        return -float(np.sum(_garch_ll_lfilter(x, th, bc)))

    th0 = np.asarray(fit0["theta_scaled"])
    res = optimize.minimize(nll, th0, method="Nelder-Mead",
                            options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 400})
    gain = (-res.fun) - (-nll(th0))
    assert gain <= 1e-6, gain
    assert_close(-nll(th0) - 5000 * math.log(s), fit0["loglik"], rtol=1e-12, label="in-test l at optimum")


def _complex_step_se(r, th_nat, dist):
    """Non-robust and robust SEs of GARCH(1,1) by complex-step derivatives of the in-test likelihood on
    the RMS-scaled problem (scores exact to rounding; Hessian = central differences of the complex-step
    gradient)."""
    s = math.sqrt(np.mean(r * r))
    x = r / s
    w = 0.94 ** np.arange(75)
    bc = float(np.sum(w / w.sum() * x[:75] ** 2))
    D = np.ones(len(th_nat))
    D[0] = s * s
    th = np.asarray(th_nat, float) / D
    k = th.size
    hc = 1e-30

    def scores(t):
        cols = []
        for i in range(k):
            tc = t.astype(complex)
            tc[i] += 1j * hc
            cols.append(_garch_ll(x, tc, bc, dist).imag / hc)
        return np.column_stack(cols)

    G_ = scores(th)
    H = np.empty((k, k))
    for j in range(k):
        d = 1e-5 * max(abs(th[j]), 1e-3)
        tp, tm = th.copy(), th.copy()
        tp[j] += d
        tm[j] -= d
        H[:, j] = (scores(tp).sum(0) - scores(tm).sum(0)) / (2 * d)
    H = 0.5 * (H + H.T)
    Hi = np.linalg.inv(-H)
    Vr = Hi @ (G_.T @ G_) @ Hi
    return np.sqrt(np.diag(Hi)) * D, np.sqrt(np.diag(Vr)) * D


@pytest.mark.parametrize("dist", ["normal", "t"])
def test_standard_errors_match_complex_step_derivatives(dist):
    """VF5 oracle check (B4 compares its SEs with the oracle's at rtol 1e-4): at the fitted point of a
    simulated GARCH(1,1) sample (n 2000; normal or std-t ν 6 innovations) the oracle's default
    (Richardson-extrapolated) Hessian SEs agree with complex-step derivatives of an in-test likelihood at
    rtol 1e-5 (measured ≤ 2.3e-6 non-robust and robust); the reader's plain four-point recipe at rel_h
    1e-4 (``richardson=False``) carries an O(h²) truncation error of ≈ 2e-5 to 5e-5 (measured) and is held
    to rtol 1e-4."""
    (rng,) = independent_seeds(1, base=BASE_SEED + (613 if dist == "normal" else 614))
    r, _ = O.simulate(1e-6, (0.08,), (), (0.90,), 2000, rng=rng, dist=dist,
                      nu=6.0 if dist == "t" else None)
    fr = O.qmle(r, dist=dist)
    assert fr["converged"], fr["message"]
    names = fr["names"]
    nr, rb = _complex_step_se(r, [fr["params"][n] for n in names], dist)
    se = O.standard_errors(r, fr["params"], dist=dist)
    assert_close([se["se_nonrobust"][n] for n in names], nr, rtol=1e-5, label="non-robust")
    assert_close([se["se_robust"][n] for n in names], rb, rtol=1e-5, label="robust")
    assert_close(np.sqrt(np.diag(se["cov_nonrobust"])), nr, rtol=1e-5, label="cov diagonal")
    plain = O.standard_errors(r, fr["params"], dist=dist, richardson=False)
    assert_close([plain["se_nonrobust"][n] for n in names], nr, rtol=1e-4, label="plain non-robust")
    assert_close([plain["se_robust"][n] for n in names], rb, rtol=1e-4, label="plain robust")


def test_qmle_is_scale_equivariant(fit0, r0):
    """G-SCALE fitted form (GV-10): fitting 100·r gives ℓ − n ln 100 (atol 1e-6) and ω·1e4, α, β within
    1e-3·SE; the SEs map by the same factors (rtol 1e-4). The RMS scaling makes the two problems equal up
    to rounding, but scipy 1.11's SLSQP still stops at a slightly different point (measured: SE(ω) moves
    by 2.2e-6 relative on the numpy 1.26 floor), so the comparison is an optimizer statement."""
    f100 = O.qmle(100.0 * r0, with_se=True)
    assert_close(f100["loglik"], fit0["loglik"] - 5000 * math.log(100.0), atol=1e-6, label="loglik")
    se = fit0["se"]["se_nonrobust"]
    for nm, fac in (("omega", 1e4), ("alpha[1]", 1.0), ("beta[1]", 1.0)):
        assert_close(f100["params"][nm] / fac, fit0["params"][nm], atol=1e-3 * se[nm], label=nm)
        assert_close(f100["se"]["se_nonrobust"][nm] / fac, se[nm], rtol=1e-4, label=f"SE {nm}")


def test_qmle_constant_mean_holds_the_starting_backcast(r0):
    """VF3 constant mean: the backcast is computed once from r − r̄ and held fixed while μ moves; the
    reported ℓ equals the decimal filter with that backcast, not with a backcast re-taken at μ̂."""
    r = r0[:2000] + 2e-4
    fr = O.qmle(r, mean="constant")
    assert fr["converged"] and fr["names"][0] == "mu"
    bc = O.backcast(r - r.mean())
    assert_close(fr["backcast"], bc, rtol=1e-13, label="fixed backcast")
    assert_close(fr["loglik"], O.loglik(r, fr["params"], mean="constant"), rtol=1e-12, label="loglik")
    assert_close(fr["scale"], math.sqrt(np.mean((r - r.mean()) ** 2)), rtol=1e-15, label="demeaned RMS")
    mu = fr["params"]["mu"]
    other = O.loglik(r, fr["params"], mean="constant", bc=O.backcast(r - mu))
    assert abs(other - fr["loglik"]) > 1e-9


def test_qmle_input_rules():
    with pytest.raises(ValueError, match="constant"):
        O.qmle(np.full(200, 0.0))
    with pytest.raises(ValueError):
        O.qmle(np.array([0.01, np.nan, 0.02]))
    with pytest.raises(ValueError):
        O.param_names(p=0)
    with pytest.raises(ValueError):
        O.param_names(p=1, o=2)
    assert O.param_names(2, 1, 2, "t", "constant") == (
        "mu", "omega", "alpha[1]", "alpha[2]", "gamma[1]", "beta[1]", "beta[2]", "nu")
    assert [O.model_id(1, 0, 0), O.model_id(1, 0, 1), O.model_id(1, 1, 1, "t"), O.model_id(2, 0, 1)] == [
        "arch1-normal", "garch11-normal", "gjr11-t", "garch21-normal"]
    grid = O.start_grid(o=1, dist="t")
    assert len(grid) == 3 * 3 * 2 * 2 and all(g.size == 5 for g in grid)
    assert len(O.start_grid()) == 9 and len(O.start_grid(q=0)) == 5
    for th in O.start_grid(o=1):
        assert_close(th[0] + th[1] + 0.5 * th[2] + th[3], 1.0, rtol=1e-12, label="variance targeting")


def test_qmle_recovers_planted_values_within_bonferroni_bands():
    """A one-seed-per-model version of G-RECOV for the oracle itself: GARCH-normal (1e-6, .08, .90),
    GARCH-t (…, ν 6), GJR-normal (1e-6, .03, .09, .90), n 5000, burn 500; |θ̂ − θ| ≤ z_B(11, .01)·SE
    (non-robust) over all 11 parameter cells (GV-27)."""
    rngs = independent_seeds(3, base=BASE_SEED + 611)
    cells, zb = [], bonferroni_z(11, 0.01)
    cases = (("normal", 0, GARCH, None), ("t", 0, {**GARCH, "nu": 6.0}, 6.0), ("normal", 1, GJR, None))
    for rng, (dist, o, truth, nu) in zip(rngs, cases):
        d = O.unpack(truth, o=o, dist=dist)
        r, _ = O.simulate(d["omega"], d["alpha"], d["gamma"], d["beta"], 5000, rng=rng, dist=dist, nu=nu)
        fr = O.qmle(r, o=o, dist=dist, with_se=True)
        assert fr["converged"], fr["message"]
        for nm, val in truth.items():
            cells.append((nm, (fr["params"][nm] - val) / fr["se"]["se_nonrobust"][nm]))
    assert len(cells) == 11
    assert all(abs(z) <= zb for _, z in cells), cells


# --------------------------------------------------------------------------------------------- #
# 8. G-RECOV band constants, G-BIC
# --------------------------------------------------------------------------------------------- #
def test_g_recov_band_constants(fit0):
    """GV-27 / contract §5.4 G-RECOV: z_B(33, .01) = 3.6127, z_B(3, .01) = 2.9352, the per-fit band's FWER
    over 33 cells 0.1043, P(Bin(60, .99) ≥ 57) = 0.9969, 0.99^60 = 0.5472, coverage floor 0.85."""
    v = G["G-RECOV"].values
    b = O.recovery_bands()
    z3 = bonferroni_z(3, 0.01)
    expect = {"z_B_cells": bonferroni_z(33, 0.01), "z_B_fit": z3,
              "fwer_per_fit_band_over_cells": 1 - (1 - 0.01 / 3) ** 33,
              "p_joint_at_least": sum(math.comb(60, k) * 0.99 ** k * 0.01 ** (60 - k) for k in range(57, 61)),
              "all_pass_prob": 0.99 ** 60, "two_se_coverage": math.erf(2 / math.sqrt(2))}
    for key, e in expect.items():
        assert_close(b[key], e, rtol=1e-12, label=key)
        assert_close(v[key], e, rtol=XVENV, label=f"stored {key}")
    # coverage floor: the largest k with P(Bin(60, p) <= k - 1) < .01/11, as a fraction (binomial quantile)
    p2 = expect["two_se_coverage"]
    cdf = np.cumsum([math.comb(60, k) * p2 ** k * (1 - p2) ** (60 - k) for k in range(61)])
    kq = int(np.argmax(cdf >= 0.01 / 11))
    assert_close([b["coverage_floor"], v["coverage_floor"]], [kq / 60, kq / 60], rtol=1e-15, label="floor")
    # seed-0 fit (GV-27 evidence: omega-hat 8.29402e-7, SE 1.936e-7): an optimizer statement
    se0 = fit0["se"]["se_nonrobust"]["omega"]
    assert_close(fit0["params"]["omega"], v["seed0_omega_hat"], atol=1e-3 * se0, label="omega-hat")
    assert_close(fit0["params"]["omega"], _printed(G["G-RECOV"].printed["seed0_omega_hat"])[0],
                 atol=1e-2 * se0, label="printed omega-hat (reader optimizer)")
    assert_close(se0, v["seed0_omega_se_nonrobust"], rtol=1e-4, label="SE omega")
    for key, printed in G["G-RECOV"].printed.items():
        if key != "seed0_omega_hat":
            _assert_printed(v[key], printed, f"printed {key}")


def test_g_bic_table_and_argmin(r0):
    """G-BIC (MS-32, GV-10): the arch-convention (p, q) grid (p ARCH lags, q GARCH lags) on the seed-0
    sample, every cell fitted on the same n = 5000 observations with k = 1 + p + q; BIC = −2ℓ + k ln n from
    the decimal-scale log-likelihood; argmin (1, 1); every cell's BIC equal to the stored value at absolute
    1e-4 and to the reader's printed table at its 3 dp; bic_pct(1, 1) = 9899.811. Fits run under
    ``simplefilter("error", RuntimeWarning)`` (VF4 warning safety on both scipy versions)."""
    v = G["G-BIC"].values
    bic = {}
    for p in (1, 2):
        for q in (0, 1, 2):
            with warnings.catch_warnings():
                warnings.simplefilter("error", RuntimeWarning)
                fr = O.qmle(r0, p=p, q=q)
            assert fr["converged"], (p, q, fr["message"])
            assert fr["k"] == 1 + p + q == v["k"][(p, q)] and fr["n"] == 5000
            assert_close(fr["bic"], -2 * O.loglik(r0, fr["params"], p=p, q=q) + fr["k"] * math.log(5000),
                         rtol=1e-12, label=f"BIC({p},{q}) from loglik")
            bic[(p, q)] = fr["bic"]
            assert_close(fr["bic"], v["bic_dec"][(p, q)], atol=1e-4, label=f"stored BIC({p},{q})")
    assert min(bic, key=bic.get) == v["argmin"] == (1, 1)
    # nested cells: a larger model never has a lower log-likelihood (up to optimizer noise)
    ll = {k: -(b - v["k"][k] * math.log(5000)) / 2 for k, b in bic.items()}
    for small, big in (((1, 0), (1, 1)), ((1, 1), (1, 2)), ((1, 0), (2, 0)), ((2, 1), (2, 2))):
        assert ll[big] >= ll[small] - 1e-6, (small, big)
    for key, s in G["G-BIC"].printed["bic_dec"].items():
        _assert_printed(bic[key], s, f"printed BIC{key}")
    _assert_printed(O.bic_pct(bic[(1, 1)], 5000), G["G-BIC"].printed["bic_pct_11"], "printed bic_pct")


# --------------------------------------------------------------------------------------------- #
# 9. the golden index
# --------------------------------------------------------------------------------------------- #
EXPECTED_IDS = {"G-REC", "G-UNC", "G-FC", "G-NIC", "G-EWMA", "G-SCALE", "G-RECOV", "G-GV07", "G-BIC",
                "VF3-LOOKAHEAD"}


def test_golden_index_is_complete_read_only_and_cites_existing_errata():
    """Every contract Appendix A id of this domain is present with a label and a section; values, setup
    and printed digits are read-only; each printed key has a stored value; every ERRATA id is a heading
    in specs/ERRATA.md."""
    assert set(G) == EXPECTED_IDS
    assert isinstance(G, MappingProxyType)
    errata = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    heads = set(re.findall(r"^\*\*([A-Z]{2}-\d{2})\*\*", errata, flags=re.M))
    cited = set()
    for gid, g in G.items():
        assert g.id == gid and g.label and g.where, gid
        assert isinstance(g.values, MappingProxyType) and isinstance(g.setup, MappingProxyType)
        assert isinstance(g.printed, MappingProxyType)
        assert set(g.printed) <= set(g.values), (gid, set(g.printed) - set(g.values))
        cited |= set(g.errata)
        with pytest.raises(TypeError):
            g.values["x"] = 1.0  # type: ignore[index]
    assert cited == {"GV-07", "GV-10", "GV-27", "MS-32"}
    assert cited <= heads, cited - heads
    labels = {gid: g.label.split(" ")[0] for gid, g in G.items()}
    assert labels["G-RECOV"] == "MC" and labels["G-GV07"] == "Corrected" and labels["G-REC"] == "R-exact"


def test_oracle_public_names_exist():
    missing = [n for n in O.__all__ if not hasattr(O, n)]
    assert missing == []
    assert O.SESSIONS_PER_YEAR == 252 and O.BACKCAST_TAU == 75
    assert_close([O.BACKCAST_LAMBDA, O.PENALTY, O.PERSISTENCE_MARGIN, O.PCT_SCALE],
                 [0.94, 1e12, 1e-6, 100.0], rtol=1e-15, label="constants")
