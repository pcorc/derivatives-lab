"""Plot-data tests for ``dlab.viz.distributions`` (Phase 6 contract §4.5; figures D1-D4; GV.C15).

Pure numpy; always runs (the numpy-1.26 venv has no matplotlib and runs these too).

Market M0 (S 100, T 0.5, r 0.03, q 0.01, σ 0.2); laws Normal, Laplace, truncated t (ν 4, c 10;
reading B) and the Merton mixture (λ 1, μ_J −0.05, δ 0.1, σ_d 0.2) at horizon T, every law at the
**common σ** (variance-matched; the mixture is *not* at its σ_total, ERRATA GV-11).

Asserted:
- wiring (contract §4.5 "plot data equals the runner output", rtol 1e-12): D1-D3 equal the rows of
  ``dlab.distributions.compare_laws`` and D4 equals ``law_price(greeks=True)`` /
  ``numerical_greeks(law_price, ...)`` per law (tests named ``test_wiring_*``);
- goldens from ``dlab.tests._p6_oracle.distributions`` computed in the test (never from the code
  under test): D1 densities f_Z((x − μ)/s)/s with μ = −ln M_Z(s) of the oracle laws; D2 law − BS
  with the Laplace closed form (GV-06), the oracle quadrature pricer (truncated t, mixture at the
  common σ) and the accurate deep-OTM BS; D3 IVs at k ∈ {±.3, ±.2, ±.1, 0} by the oracle pricer
  and brentq inversion; D4 Δ, Γ, scale-vega by the Laplace closed forms / the oracle M6
  quadrature and the Normal law's FD vanna, volga, charm against closed-form Black-Scholes
  written in this file;
- the Normal D2 curve is zero (≤ 1e-12·S) and its D3 curve flat (|IV − σ| ≤ 1e-10);
- GV-29: the largest absolute D2 difference of the symmetric laws is at the money;
- captions computed (they follow the inputs), state "common σ (variance-matched)", σ and the
  mixture's unused σ_total; legends carry "Q-model:law:<name>"; measure labels validate; every
  numeric field has a unit; objects are frozen with read-only arrays; inputs are validated
  (ValueError naming the argument; ``InadmissibleLawError`` for a law without an MGF);
- import rules (no matplotlib / pandas at import) and the ``law_`` export prefix.

Sources: Phase 6 interface contract §4.2-§4.5, §0.5, §13.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
§4.5 (D1-D4), §8 Phase 1; specs/COMPONENT_CATALOG.md GV.C15; ERRATA GV-06, GV-11, GV-28, GV-29.
"""
from __future__ import annotations

import ast
import dataclasses
import math
import os
import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest
from scipy import special

import dlab.viz.distributions as VD
from dlab.core.result import GREEK_UNITS, validate_measure
from dlab.distributions.laws import (
    Cauchy,
    InadmissibleLawError,
    Laplace,
    Normal,
    PoissonNormalMixture,
    StudentT,
    TruncatedStudentT,
)
from dlab.distributions.pricing import law_price
from dlab.distributions.smile import compare_laws
from dlab.greeks.numerical import numerical_greeks
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import distributions as O

MODULE_PATH = pathlib.Path(VD.__file__).resolve()
SRC_ROOT = MODULE_PATH.parents[2]
S0, T0, R0, Q0, SIG0 = 100.0, 0.5, 0.03, 0.01, 0.2
F0 = S0 * math.exp((R0 - Q0) * T0)
MIX = dict(lam=1.0, mu_j=-0.05, delta=0.1, sigma_d=0.2)
NAMES = ("normal", "laplace", "t_trunc", "poisson_normal_mixture")
D4_SPOTS = np.array([70.0, 90.0, 100.0, 110.0, 130.0])


def _lib_laws(T: float = T0):
    return [Normal(), Laplace(), TruncatedStudentT(nu=4.0, truncation_sd=10.0),
            PoissonNormalMixture.from_merton(MIX["lam"], MIX["mu_j"], MIX["delta"], MIX["sigma_d"], T)]


def _oracle_laws(T: float = T0):
    return {"normal": O.NormalZ(), "laplace": O.LaplaceZ(), "t_trunc": O.TruncTZ(4.0, 10.0),
            "poisson_normal_mixture": O.MixtureZ(MIX["lam"], MIX["mu_j"], MIX["delta"],
                                                 MIX["sigma_d"], T)}


@pytest.fixture(scope="module")
def d1():
    return VD.law_density_data()


@pytest.fixture(scope="module")
def d2():
    return VD.law_price_diff_data()


@pytest.fixture(scope="module")
def d3():
    return VD.law_smile_data()


@pytest.fixture(scope="module")
def d4():
    return VD.law_greek_profile_data(S=D4_SPOTS)


@pytest.fixture(scope="module")
def oracle():
    return _oracle_laws()


def _bs_closed(S, K, T, r, sigma, q):
    """Closed-form Black-Scholes call Greeks written here: vanna ∂²V/∂S∂σ, volga ∂²V/∂σ² and charm
    ∂Δ/∂t = −∂Δ/∂T (per calendar year)."""
    S = np.asarray(S, dtype=float)
    sT = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sT
    d2 = d1 - sT
    eq = math.exp(-q * T)
    pdf = np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    vega = S * eq * pdf * math.sqrt(T)
    vanna = -eq * pdf * d2 / sigma
    volga = vega * d1 * d2 / sigma
    charm = q * eq * special.ndtr(d1) - eq * pdf * (2.0 * (r - q) * T - d2 * sT) / (2.0 * T * sT)
    return {"vanna": vanna, "volga": volga, "charm": charm}


# --------------------------------------------------------------------------------------------- #
# defaults
# --------------------------------------------------------------------------------------------- #
def test_default_laws_market_and_grids(d1, d2, d3, d4):
    for d in (d1, d2, d3, d4):
        assert d.law_names == NAMES
        assert_close([d.T, d.r, d.q, d.sigma], [T0, R0, Q0, SIG0], rtol=1e-15)
        assert_close(d.s, SIG0 * math.sqrt(T0), rtol=1e-15)
    for d in (d1, d2, d3):
        assert_close([d.S, d.forward], [S0, F0], rtol=1e-15)
    assert d1.x.size == 401
    assert_close(d1.x[[0, -1]], [-8.0 * d1.s, 8.0 * d1.s], rtol=1e-15)
    assert_close(d2.strikes, np.arange(60.0, 161.0), rtol=1e-15)
    assert_close(d3.k, np.arange(-40, 41) / 100.0, atol=1e-15)
    assert_close(d3.strikes, F0 * np.exp(np.arange(-40, 41) / 100.0), rtol=1e-15)
    assert d4.greek_names == ("delta", "gamma", "vega", "vanna", "volga", "charm")
    assert d4.right == "call"
    assert_close(d4.K, 100.0, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# D1: densities
# --------------------------------------------------------------------------------------------- #
def test_wiring_d1_equals_compare_laws(d1):
    c = compare_laws(_lib_laws(), S0, [F0], T0, R0, SIG0, Q0, density_points=401)
    assert_close(d1.x, c.density_x, rtol=1e-12, atol=1e-300)
    assert_close(d1.density, c.density[:4], rtol=1e-12, atol=1e-300)
    assert_close(d1.mu, [c.diagnostics["mu_by_law"][n] for n in NAMES], rtol=1e-12)


def test_d1_densities_and_mu_match_the_oracle_laws(d1, oracle):
    s = SIG0 * math.sqrt(T0)
    for j, name in enumerate(NAMES):
        law = oracle[name]
        mu = -law.log_mgf(s)
        assert_close(d1.mu[j], mu, rtol=1e-11, label=name)
        z = (d1.x - mu) / s
        ref = np.array([math.exp(law.logpdf(float(v))) for v in z]) / s
        assert_close(d1.density[j], ref, rtol=1e-10, atol=1e-300, label=name)
    assert_close(d1.mu[0], -0.5 * s * s, rtol=1e-14)


def test_d1_mass_on_grid_is_the_trapezoid_of_the_rows(d1):
    dx = np.diff(d1.x)
    mass = [float(np.sum(0.5 * (row[1:] + row[:-1]) * dx)) for row in d1.density]
    assert_close(d1.mass_on_grid, mass, rtol=1e-12)
    assert np.all(d1.mass_on_grid <= 1.0 + 1e-12) and np.all(d1.mass_on_grid > 0.999)


# --------------------------------------------------------------------------------------------- #
# D2: price difference
# --------------------------------------------------------------------------------------------- #
def test_wiring_d2_equals_compare_laws(d2):
    c = compare_laws(_lib_laws(), S0, d2.strikes, T0, R0, SIG0, Q0)
    assert c.law_names[-1] == "black_scholes"
    assert_close(d2.otm_price, c.otm_price[:4], rtol=1e-12, atol=1e-300)
    assert_close(d2.bs_otm, c.otm_price[4], rtol=1e-12, atol=1e-300)
    assert_close(d2.price_diff, c.price_diff_vs_bs[:4], rtol=1e-12, atol=1e-14)
    assert_close(d2.k, c.k, rtol=1e-12, atol=1e-15)


def test_d2_goldens_match_the_oracle(d2, oracle):
    rows = {n: j for j, n in enumerate(NAMES)}
    for K in (70.0, 85.0, 100.0, 115.0, 130.0):
        i = int(np.argmin(np.abs(d2.strikes - K)))
        right = "call" if K >= F0 else "put"
        assert d2.otm_right[i] == right
        bs = O.bs_otm(S0, K, T0, R0, SIG0, Q0)
        assert_close(d2.bs_otm[i], bs, rtol=1e-12)
        lap = O.laplace_price(S0, K, T0, R0, SIG0, Q0, right)
        assert_close(d2.price_diff[rows["laplace"], i], lap - bs, atol=1e-11 * S0, label=f"K {K}")
        for name, tol in (("t_trunc", 1e-9), ("poisson_normal_mixture", 1e-10)):
            ref = O.law_otm_quad(oracle[name], S0, K, T0, R0, SIG0, Q0, right)
            assert_close(d2.price_diff[rows[name], i], ref - bs, atol=tol, label=f"{name} K {K}")
        assert_close(d2.price_ratio[:, i], d2.otm_price[:, i] / bs, rtol=1e-12)


def test_d2_normal_row_is_zero_and_gv29_peak_is_at_the_money(d2):
    assert np.max(np.abs(d2.price_diff[0])) <= 1e-12 * S0
    assert_close(d2.price_ratio[0], 1.0, atol=1e-10)
    for j in (1, 2):                                      # the symmetric fat-tailed laws
        i = int(np.argmax(np.abs(d2.price_diff[j])))
        assert_close(d2.strikes[i], 100.0, rtol=1e-15)
        assert d2.price_diff[j, i] < 0.0
        assert_close(d2.largest_abs_strike[j], 100.0, rtol=1e-15)
        assert_close(d2.largest_abs_diff[j], d2.price_diff[j, i], rtol=1e-15)
        assert d2.price_ratio[j, 0] > 10.0 and d2.price_ratio[j, -1] > 10.0
    assert list(d2.otm_right) == ["call" if k >= F0 else "put" for k in d2.strikes]


# --------------------------------------------------------------------------------------------- #
# D3: smiles
# --------------------------------------------------------------------------------------------- #
def test_wiring_d3_equals_compare_laws(d3):
    c = compare_laws(_lib_laws(), S0, d3.strikes, T0, R0, SIG0, Q0)
    assert_close(d3.iv, c.iv[:4], rtol=1e-12)
    assert_close(d3.iv_diff, c.iv_diff_vs_bs[:4], rtol=1e-12, atol=1e-15)
    assert (d3.codes == np.asarray(c.codes[:4])).all()


def test_d3_iv_goldens_match_the_oracle_smile(d3, oracle):
    idx = [int(np.argmin(np.abs(d3.k - k))) for k in O.SMILE_K]
    assert_close(d3.k[idx], O.SMILE_K, atol=1e-15)
    for j, name in enumerate(NAMES):
        ref = O.law_smile(oracle[name], S0, T0, R0, SIG0, Q0, O.SMILE_K)
        assert_close(d3.iv[j, idx], ref, atol=1e-9, label=name)


def test_d3_normal_is_flat_and_the_smile_shapes(d3):
    assert np.all(np.abs(d3.iv[0] - SIG0) <= 1e-10)
    assert (d3.codes == "ok").all()
    j0 = int(np.argmin(np.abs(d3.k)))
    assert_close(d3.atm_k, 0.0, atol=1e-15)
    assert_close(d3.atm_iv, d3.iv[:, j0], rtol=1e-15)
    i3m, i3p = int(np.argmin(np.abs(d3.k + 0.3))), int(np.argmin(np.abs(d3.k - 0.3)))
    for j in (1, 2):                                      # Laplace, truncated t (T1 shape row)
        assert d3.iv[j, j0] < SIG0 < min(d3.iv[j, i3m], d3.iv[j, i3p])
    i1m, i1p = int(np.argmin(np.abs(d3.k + 0.1))), int(np.argmin(np.abs(d3.k - 0.1)))
    assert d3.iv[3, i1m] > d3.iv[3, j0] > d3.iv[3, i1p]   # mixture skew (no monotonicity, GV-29)


# --------------------------------------------------------------------------------------------- #
# D4: Greek profiles
# --------------------------------------------------------------------------------------------- #
def test_wiring_d4_equals_law_price_and_numerical_greeks(d4):
    for j, law in enumerate(_lib_laws()):
        res = law_price(D4_SPOTS, 100.0, T0, R0, SIG0, Q0, "call", law=law, greeks=True)
        for g in ("delta", "gamma", "vega"):
            assert_close(getattr(d4, g)[j], getattr(res.greeks, g), rtol=1e-12, label=g)
        num = numerical_greeks(law_price, D4_SPOTS, 100.0, T0, R0, SIG0, Q0, "call",
                               names=("vanna", "volga", "charm"), model_kwargs={"law": law})
        for g in ("vanna", "volga", "charm"):
            assert_close(getattr(d4, g)[j], getattr(num, g), rtol=1e-12, atol=1e-12, label=g)


def test_d4_analytic_greeks_match_the_oracle(d4, oracle):
    for i, S in enumerate(D4_SPOTS):
        lap = O.laplace_greeks(S, 100.0, T0, R0, SIG0, Q0)
        assert_close([d4.delta[1, i], d4.gamma[1, i], d4.vega[1, i]],
                     [lap["delta_call"], lap["gamma"], lap["vega"]], rtol=1e-12, label=f"S {S}")
        bs = O.bs_greeks(S, 100.0, T0, R0, SIG0, Q0, "call")
        assert_close([d4.delta[0, i], d4.gamma[0, i], d4.vega[0, i]],
                     [bs["delta"], bs["gamma"], bs["vega"]], rtol=1e-12, label=f"S {S}")
        for j, name in ((2, "t_trunc"), (3, "poisson_normal_mixture")):
            q = O.law_greeks_quad(oracle[name], S, 100.0, T0, R0, SIG0, Q0)
            assert_close([d4.delta[j, i], d4.gamma[j, i], d4.vega[j, i]],
                         [q["delta_call"], q["gamma"], q["vega"]], rtol=1e-9, label=f"{name} S {S}")


def test_d4_normal_fd_greeks_match_closed_form_black_scholes(d4):
    ref = _bs_closed(D4_SPOTS, 100.0, T0, R0, SIG0, Q0)
    for g in ("vanna", "volga", "charm"):
        scale = float(np.max(np.abs(ref[g])))
        assert_close(getattr(d4, g)[0], ref[g], atol=1e-6 * scale, label=g)


def test_d4_put_profile_shares_gamma_and_vega_and_shifts_delta():
    call = VD.law_greek_profile_data(S=[90.0, 110.0], laws=[Laplace()])
    put = VD.law_greek_profile_data(S=[90.0, 110.0], laws=[Laplace()], right="put")
    assert put.right == "put"
    assert_close(put.delta, call.delta - math.exp(-Q0 * T0), atol=1e-14)
    assert_close(put.gamma, call.gamma, rtol=1e-12)
    assert_close(put.vega, call.vega, rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# captions, labels, units, immutability
# --------------------------------------------------------------------------------------------- #
def test_captions_state_the_common_sigma_and_the_unused_sigma_total(d1, d2, d3, d4):
    lam, mu_j, delta, sd = MIX["lam"], MIX["mu_j"], MIX["delta"], MIX["sigma_d"]
    sigma_total = math.sqrt(sd * sd + lam * (mu_j * mu_j + delta * delta))
    for tag, d in (("D1", d1), ("D2", d2), ("D3", d3), ("D4", d4)):
        assert d.caption.startswith(tag)
        assert "common σ (variance-matched)" in d.caption
        assert "σ = 0.2" in d.caption
        assert f"not its σ_total {sigma_total:.6g}" in d.caption
        assert d.diagnostics["sigma_by_law"] == {n: SIG0 for n in NAMES}


def test_captions_are_computed_from_the_inputs():
    d = VD.law_smile_data(laws=[Normal(), Laplace()], sigma=0.25, T=1.0)
    assert "σ = 0.25" in d.caption and "s = σ√T = 0.25" in d.caption
    assert "σ_total" not in d.caption and "T 1 y" in d.caption
    d2 = VD.law_price_diff_data(laws=[Laplace()], K=[90.0, 100.0, 120.0])
    i = int(np.argmax(np.abs(d2.price_diff[0])))
    assert f"laplace {d2.price_diff[0, i]:+.6g} at K {d2.strikes[i]:g}" in d2.caption
    d4 = VD.law_greek_profile_data(S=[90.0, 100.0, 110.0], laws=[Laplace()], K=100.0)
    assert f"laplace {d4.gamma[0, 1]:.6g}" in d4.caption


def test_legends_and_measures_carry_the_law_labels(d1, d2, d3, d4):
    labels = tuple(f"Q-model:law:{n}" for n in NAMES)
    for d in (d1, d2, d3, d4):
        for lab, leg in zip(labels, d.legend_labels):
            assert validate_measure(lab) == lab
            assert leg.endswith(f": {lab}")
        for field, tup in d.measures.items():
            assert hasattr(d, field), field
            for lab in tup:
                validate_measure(lab)
    assert d1.measures["density"] == labels
    assert d2.measures["otm_price"] == labels and d2.measures["bs_otm"] == ("Q",)
    assert d2.measures["price_diff"] == (*labels, "Q")
    assert d3.measures["iv"] == labels and d3.measures["iv_diff"] == (*labels, "Q")
    assert all(d4.measures[g] == labels for g in d4.greek_names)


def test_every_numeric_field_has_a_unit_and_objects_are_read_only(d1, d2, d3, d4):
    for d in (d1, d2, d3, d4):
        assert dataclasses.is_dataclass(d) and type(d).__eq__ is object.__eq__
        for f in dataclasses.fields(d):
            v = getattr(d, f.name)
            if isinstance(v, np.ndarray):
                assert not v.flags.writeable, f.name
                assert f.name in d.units, f.name
            elif isinstance(v, float):
                assert type(v) is float and f.name in d.units, f.name
        with pytest.raises(dataclasses.FrozenInstanceError):
            d.caption = "x"
        with pytest.raises(TypeError):
            d.units["x"] = "y"
        with pytest.raises(TypeError):
            d.measures["x"] = ("Q",)
    assert d4.units["vega"].startswith(GREEK_UNITS["vega"])


def test_plot_data_is_deterministic(d2):
    again = VD.law_price_diff_data()
    assert_close(again.price_diff, d2.price_diff, atol=1e-15)
    assert again.caption == d2.caption


def test_a_mixture_takes_the_figure_horizon():
    d = VD.law_density_data(T=1.0, points=11)
    assert_close(d.diagnostics["law_params"]["poisson_normal_mixture"]["horizon"], 1.0, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# input validation
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("maker", [VD.law_density_data, VD.law_price_diff_data, VD.law_smile_data])
@pytest.mark.parametrize("kwargs,name", [
    ({"S": 0.0}, "S"), ({"S": math.nan}, "S"), ({"T": -1.0}, "T"), ({"T": math.inf}, "T"),
    ({"sigma": 0.0}, "sigma"), ({"r": math.inf}, "r"), ({"q": math.nan}, "q"), ({"S": True}, "S"),
    ({"laws": []}, "laws"), ({"laws": "normal"}, "laws"), ({"laws": [1.0]}, "law"),
])
def test_invalid_settings_raise_naming_the_argument(maker, kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        maker(**kwargs)


@pytest.mark.parametrize("maker", [VD.law_price_diff_data, VD.law_smile_data])
@pytest.mark.parametrize("K", [[100.0, 90.0], [0.0, 100.0], [90.0, math.nan], [[90.0, 100.0]]])
def test_invalid_strike_grids_raise_naming_k(maker, K):
    with pytest.raises(ValueError, match=r"\bK\b"):
        maker(K=K, laws=[Normal()])


@pytest.mark.parametrize("kwargs,name", [
    ({"S": [100.0, 90.0]}, "S"), ({"S": [-1.0, 100.0]}, "S"), ({"K": 0.0}, "K"),
    ({"right": "straddle"}, "right"), ({"right": None}, "right"), ({"T": 0.0}, "T"),
])
def test_d4_invalid_settings_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VD.law_greek_profile_data(laws=[Normal()], **kwargs)


@pytest.mark.parametrize("points", [2, 2.5, True, 10 ** 6])
def test_d1_points_validated(points):
    with pytest.raises(ValueError, match=r"\bpoints\b"):
        VD.law_density_data(points=points)


@pytest.mark.parametrize("law", [StudentT(nu=4.0), Cauchy()])
def test_a_law_without_an_mgf_is_inadmissible(law):
    for maker in (VD.law_density_data, VD.law_price_diff_data, VD.law_smile_data):
        with pytest.raises(InadmissibleLawError):
            maker(laws=[law])


def test_data_constructors_check_shapes(d2):
    with pytest.raises(ValueError, match="LawPriceDiffData"):
        dataclasses.replace(d2, price_diff=d2.price_diff[:, :-1])
    with pytest.raises(ValueError, match="legend label"):
        dataclasses.replace(d2, legend_labels=d2.legend_labels[:-1])


# --------------------------------------------------------------------------------------------- #
# module rules
# --------------------------------------------------------------------------------------------- #
def test_module_exports():
    assert set(VD.__all__) >= {"law_density_data", "law_price_diff_data", "law_smile_data",
                               "law_greek_profile_data", "plot_law_densities",
                               "plot_law_price_diff", "plot_law_smiles", "plot_law_greek_profiles"}
    for name in VD.__all__:
        assert hasattr(VD, name), name
        assert name.lower().startswith(("law", "plot_law")), name


def test_importing_the_module_loads_no_matplotlib():
    code = textwrap.dedent("""
        import sys
        import dlab.viz.distributions
        bad = sorted(m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas"))
        assert not bad, bad
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**os.environ, "PYTHONPATH": str(SRC_ROOT)})
    assert out.returncode == 0, out.stdout + out.stderr


def test_module_level_imports_exclude_optional_packages():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in ("matplotlib", "pandas"), n
