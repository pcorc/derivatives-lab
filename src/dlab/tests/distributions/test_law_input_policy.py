"""Input policy of the laws and the log-density kernels (contract §0.2 D-inf and its named exemptions, §4.1
"Input policy"; gate G3a part: ``Normal``, ``StudentT``, ``std_normal_logpdf``, ``std_t_logpdf``).

* Law parameters: ±inf, NaN, non-numeric, bool, None and arrays raise ValueError naming the argument; ν > 2.
* Law methods: pdf / logpdf / cdf / sf accept x = ±inf (exact limits; the named D-inf exemption), ppf
  accepts u ∈ {0, 1} (support ends) and raises for u outside [0, 1] naming ``u``; mgf / log_mgf raise for
  u = ±inf naming ``u``; NaN propagates cell by cell; bools and non-numeric input raise naming the argument.
* Kernels (not exempt): ±inf raises naming ``z`` / ``nu``; ν ≤ 2 raises naming ``nu``; NaN propagates.
* ``rvs``: ``size`` must be a non-negative int or a tuple of them (bool, float, None, negatives refused);
  ``seed`` follows R3 (``dlab._util.rng.make_rng``).

G3 adds the parameters of ``Laplace``, ``TruncatedStudentT`` (ν > 2, c > √3), ``PoissonNormalMixture`` (λ ≥ 0,
μ_J finite, δ ≥ 0, σ_d > 0 — the contract reads σ_d ≥ 0; σ_d = 0 leaves a point mass with no density, a
reported deviation — horizon > 0) and ``Cauchy`` (scale > 0), and the input policy of ``law_price`` (domain,
D-inf, None / text, right, law, method, flags, quadrature settings), the smiles and ``law_pricer_spec``.

Error messages are matched only on the argument name (contract §13.4 "typed errors").

Sources: Phase 6 interface contract §0.1 R3, §0.2, §4.1, §11 (the exit test uses the exemption list);
AGENTS.md "no silent failure".
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.distributions.laws import (Cauchy, Laplace, Normal, PoissonNormalMixture, StudentT, TruncatedStudentT,
                                     std_normal_logpdf, std_t_logpdf)
from dlab.distributions.pricing import law_price, law_pricer_spec
from dlab.distributions.smile import law_smile, smile_from_prices
from dlab.tests._helpers import assert_close

LAWS = [Normal(), StudentT(nu=5.0)]


def _id(law):
    return law.name


@pytest.mark.parametrize("bad", [2.0, 1.5, 0.0, -3.0, math.inf, -math.inf, math.nan, np.float64(np.nan)])
def test_student_t_refuses_nu_outside_the_domain(bad):
    with pytest.raises(ValueError, match="nu"):
        StudentT(nu=bad)


@pytest.mark.parametrize("bad", [True, False, np.bool_(True), None, "5", [5.0], np.array([5.0]), 3 + 0j])
def test_student_t_refuses_non_real_scalars(bad):
    with pytest.raises(ValueError, match="nu"):
        StudentT(nu=bad)


def test_student_t_accepts_numpy_and_integer_nu():
    for given, value in ((np.float32(5.0), 5.0), (np.int64(7), 7.0), (np.array(4.5), 4.5), (6, 6.0)):
        law = StudentT(nu=given)
        assert type(law.nu) is float
        assert_close(law.nu, value, rtol=1e-15)
    assert StudentT(nu=2.0000001).nu > 2.0


@pytest.mark.parametrize("law", LAWS, ids=_id)
@pytest.mark.parametrize("method", ["pdf", "logpdf", "cdf", "sf", "mgf", "log_mgf", "ppf"])
def test_methods_refuse_bool_none_and_text(law, method):
    f = getattr(law, method)
    arg = "u" if method in ("ppf", "mgf", "log_mgf") else "x"
    for bad in (True, np.array([True, False]), None, "0.3", [0.1, None], 1 + 2j):
        with pytest.raises(ValueError, match=arg):
            f(bad)


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_ppf_refuses_probabilities_outside_the_unit_interval(law):
    for bad in (-1e-300, -0.1, 1.0 + 1e-15, 2.0, math.inf, -math.inf, [0.2, 1.5]):
        with pytest.raises(ValueError, match="u"):
            law.ppf(bad)
    assert math.isnan(law.ppf(math.nan))


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_mgf_refuses_infinite_arguments(law):
    for method in (law.mgf, law.log_mgf):
        for bad in (math.inf, -math.inf, [0.1, math.inf]):
            with pytest.raises(ValueError, match="u"):
                method(bad)


def test_kernels_refuse_infinite_z_and_bad_nu():
    for bad in (math.inf, -math.inf, [0.0, math.inf]):
        with pytest.raises(ValueError, match="z"):
            std_normal_logpdf(bad)
        with pytest.raises(ValueError, match="z"):
            std_t_logpdf(bad, 5.0)
    for bad_nu in (2.0, 1.0, -1.0, math.inf, [5.0, 2.0], [5.0, -math.inf]):
        with pytest.raises(ValueError, match="nu"):
            std_t_logpdf(0.3, bad_nu)
    for bad in (True, None, "x", np.array([True])):
        with pytest.raises(ValueError, match="z"):
            std_normal_logpdf(bad)
        with pytest.raises(ValueError, match="z"):
            std_t_logpdf(bad, 5.0)
        with pytest.raises(ValueError, match="nu"):
            std_t_logpdf(0.3, bad)


def test_kernels_propagate_nan_cell_by_cell():
    out = std_normal_logpdf([np.nan, 0.0])
    assert np.isnan(out[0]) and np.isfinite(out[1])
    out = std_t_logpdf([np.nan, 0.0, 0.5], [5.0, np.nan, 5.0])
    assert np.isnan(out[:2]).all() and np.isfinite(out[2])
    assert math.isnan(std_t_logpdf(0.1, math.nan)) and math.isnan(std_normal_logpdf(math.nan))


@pytest.mark.parametrize("law", LAWS, ids=_id)
def test_rvs_refuses_bad_size_and_seed(law):
    for bad in (True, -1, 2.5, None, "10", (2, -1), (2, 2.0), [3], np.array(3.0)):
        with pytest.raises(ValueError, match="size"):
            law.rvs(bad)
    for bad_seed in (-1, 1.5, "0", True, np.random.RandomState(0)):
        with pytest.raises(ValueError, match="seed"):
            law.rvs(3, seed=bad_seed)
    with pytest.raises(TypeError):
        law.rvs(3, 0)                                   # seed is keyword-only


# --------------------------------------------------------------------------------------------------- #
# G3 laws: parameters
# --------------------------------------------------------------------------------------------------- #
G3_LAWS = [Laplace(), TruncatedStudentT(nu=4.0), PoissonNormalMixture(lam=1.0, mu_j=-0.05, delta=0.1, sigma_d=0.2,
                                                                       horizon=0.5), Cauchy()]
_NON_REAL = [True, np.bool_(False), None, "5", [5.0], np.array([5.0]), 3 + 0j]


def test_truncated_t_parameter_policy():
    for bad in (2.0, 1.0, math.inf, math.nan) + tuple(_NON_REAL):
        with pytest.raises(ValueError, match="nu"):
            TruncatedStudentT(nu=bad)
    for bad in (math.sqrt(3.0), 1.7, 0.0, -10.0, math.inf, math.nan) + tuple(_NON_REAL):
        with pytest.raises(ValueError, match="truncation_sd"):
            TruncatedStudentT(nu=4.0, truncation_sd=bad)
    law = TruncatedStudentT(nu=np.int64(4), truncation_sd=np.float32(10.0))
    assert type(law.nu) is float and type(law.truncation_sd) is float
    assert TruncatedStudentT(nu=4.0, truncation_sd=1.7321).support[1] > math.sqrt(3.0)


def test_mixture_parameter_policy():
    ok = {"lam": 1.0, "mu_j": -0.05, "delta": 0.1, "sigma_d": 0.2, "horizon": 0.5}
    bads = {"lam": (-0.1, math.inf, math.nan), "mu_j": (math.inf, -math.inf, math.nan),
            "delta": (-1e-9, math.inf, math.nan), "sigma_d": (0.0, -0.2, math.inf, math.nan),
            "horizon": (0.0, -1.0, math.inf, math.nan)}
    for name, values in bads.items():
        for bad in tuple(values) + tuple(_NON_REAL):
            with pytest.raises(ValueError, match=name):
                PoissonNormalMixture(**{**ok, name: bad})
    with pytest.raises(ValueError, match="sigma_d"):          # sigma_d = 0: a point mass (deviation)
        PoissonNormalMixture.from_merton(1.0, -0.05, 0.1, 0.0, 0.5)
    law = PoissonNormalMixture(**{**ok, "lam": 0, "mu_j": np.float32(-0.05)})
    assert type(law.lam) is float and type(law.mu_j) is float


def test_cauchy_and_laplace_parameter_policy():
    for bad in (0.0, -1.0, math.inf, math.nan) + tuple(_NON_REAL):
        with pytest.raises(ValueError, match="scale"):
            Cauchy(scale=bad)
    with pytest.raises(TypeError):
        Laplace(scale=2.0)


@pytest.mark.parametrize("law", G3_LAWS, ids=lambda x: x.name)
@pytest.mark.parametrize("method", ["pdf", "logpdf", "cdf", "sf", "mgf", "log_mgf", "ppf"])
def test_g3_law_methods_refuse_bool_none_and_text(law, method):
    f = getattr(law, method)
    arg = "u" if method in ("ppf", "mgf", "log_mgf") else "x"
    for bad in (True, np.array([True, False]), None, "0.3", [0.1, None], 1 + 2j):
        with pytest.raises(ValueError, match=arg):
            f(bad)
    for bad in (-0.1, 1.5, math.inf):
        if method == "ppf":
            with pytest.raises(ValueError, match="u"):
                f(bad)
    if method in ("mgf", "log_mgf"):
        with pytest.raises(ValueError, match="u"):
            f([0.1, -math.inf])


@pytest.mark.parametrize("law", G3_LAWS, ids=lambda x: x.name)
def test_g3_rvs_refuses_bad_size_and_seed(law):
    for bad in (True, -1, 2.5, None, "10", (2, -1), [3]):
        with pytest.raises(ValueError, match="size"):
            law.rvs(bad)
    for bad_seed in (-1, 1.5, "0", True):
        with pytest.raises(ValueError, match="seed"):
            law.rvs(3, seed=bad_seed)


# --------------------------------------------------------------------------------------------------- #
# law_price, smiles, wrappers
# --------------------------------------------------------------------------------------------------- #
_GOOD = dict(S=100.0, K=110.0, T=0.5, r=0.03, sigma=0.2, q=0.01)


def _lp(**over):
    a = {**_GOOD, **over}
    kw = {k: over[k] for k in over if k not in _GOOD}
    return law_price(a["S"], a["K"], a["T"], a["r"], a["sigma"], a["q"], kw.pop("right", "call"),
                     law=kw.pop("law", Normal()), **kw)


def test_law_price_market_input_policy():
    """Domain and D-inf errors name the argument (``check_lognormal_inputs`` wording)."""
    for name, bad, word in (("S", -1.0, "spot S"), ("K", 0.0, "strike K"), ("T", -0.1, "time to expiry T"),
                            ("sigma", -0.2, "volatility sigma")):
        with pytest.raises(ValueError, match=word):
            _lp(**{name: bad})
    for name, word in (("S", "spot S"), ("K", "strike K"), ("T", "time to expiry T"), ("r", "rate r"),
                       ("sigma", "volatility sigma"), ("q", "dividend yield q")):
        for bad in (math.inf, -math.inf, [1.0, math.inf]):
            with pytest.raises(ValueError, match=word):
                _lp(**{name: bad})
        for bad in (None, "x", [1.0, None]):
            with pytest.raises(ValueError, match=name):
                _lp(**{name: bad})
    with pytest.raises(ValueError, match="broadcast"):
        law_price([100.0, 101.0], [90.0, 100.0, 110.0], 0.5, 0.03, 0.2, law=Normal())


def test_law_price_option_policy():
    for bad in ("Call", "c", ["call", "straddle"], 1, None):
        with pytest.raises(ValueError, match="right"):
            _lp(right=bad)
    for bad in (None, Normal, "normal", 3, StudentT):
        with pytest.raises(ValueError, match="law"):
            _lp(law=bad)
    for bad in ("cos", "Quad", None, 1):
        with pytest.raises(ValueError, match="method"):
            _lp(method=bad)
    for law in (Normal(), TruncatedStudentT(nu=4.0)):
        with pytest.raises(ValueError, match="closed_form"):
            _lp(method="closed_form", law=law)
    for bad in ("yes", 1, None):
        with pytest.raises(ValueError, match="greeks"):
            _lp(greeks=bad)
    for bad in (1, 300, 2.5, True, None):
        with pytest.raises(ValueError, match="nodes_per_panel"):
            _lp(nodes_per_panel=bad)
    for name in ("panel_width", "tail_abs", "tail_rel"):
        for bad in (0.0, -1.0, math.inf, math.nan, True, "1e-3", 20.0):
            with pytest.raises(ValueError, match=name):
                _lp(**{name: bad})
    for bad in ("", "  ", 3):
        with pytest.raises(ValueError, match="shape_provenance"):
            _lp(shape_provenance=bad)
    with pytest.raises(TypeError):
        law_price(100.0, 110.0, 0.5, 0.03, 0.2)              # law is required (keyword-only)


def test_smile_input_policy():
    for bad in (-1e-3, 1e-2, math.inf, True, "0"):
        with pytest.raises(ValueError, match="price_floor_rel"):
            law_smile(Normal(), 100.0, 110.0, 0.5, 0.03, 0.2, 0.01, price_floor_rel=bad)
    for bad in ("Q-model:", "PP", None, "Q-model: x"):
        with pytest.raises(ValueError, match="measure"):
            smile_from_prices(1.0, 100.0, 110.0, 0.5, 0.03, 0.01, otm_right="call", measure=bad)
    with pytest.raises(ValueError, match="otm_right"):
        smile_from_prices(1.0, 100.0, 80.0, 0.5, 0.03, 0.01, otm_right="call", measure="Q")
    with pytest.raises(ValueError, match="otm_price"):
        smile_from_prices(math.inf, 100.0, 110.0, 0.5, 0.03, 0.01, otm_right="call", measure="Q")
    with pytest.raises(ValueError, match="law"):
        law_smile("laplace", 100.0, 110.0, 0.5, 0.03, 0.2)
    with pytest.raises(ValueError, match="law"):
        law_pricer_spec(None, sigma=0.2)
