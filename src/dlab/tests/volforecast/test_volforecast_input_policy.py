"""Input policy of the GARCH family and EWMA (Phase 6 contract §0.2 D-inf, §0.5, VF14, MS-32; gate G4).

Rows covered:

* ``GarchSpec``: the ``arch`` index convention (ERRATA MS-32: p ARCH lags ≥ 1, o ∈ {0, 1} ≤ p, q GARCH lags,
  p, q ≤ 9), ``dist`` / ``mean`` vocabularies, bools and floats refused, numpy integers normalized, value
  equality; ``model_id`` (VF14: ``arch{p}-{dist}``, ``garch{p}{q}-{dist}``, ``gjr{p}{q}-{dist}``) and
  ``param_names`` (``arch`` names and order) against the oracle;
* parameters: exactly ``spec.param_names``; finite reals; ω > 0, α ≥ 0, β ≥ 0, α + γ ≥ 0, ν > 2; ValueError
  naming ``params`` (and the key);
* returns: NaN, ±inf, bools, text, empty and 2-D raise naming ``returns``; a ``ReturnSeries`` labelled other than
  "P" (VF14) and a ``PriceSeries`` / ``RVSeries`` raise naming ``returns``; arrays are taken as P;
* options: ``init``, ``cov_type``, ``lookahead``, ``horizon``, ``method``, ``n_sims``, ``seed``, ``spec`` and
  ``fit`` arguments raise naming themselves; forecaster ids;
* label rules of the outputs (``FilterResult`` "P", ``ForecastResult`` ``P-forecast:<model_id>``, point in time
  only with ``lookahead=None``).

Golden sources: the oracle's ``model_id`` / ``param_names`` (``_p6_oracle.garch``); the rest are refusals.

Sources: Phase 6 interface contract §0.2, §0.3 VF3, VF5, VF7, VF14, §0.5, §5.3; AGENTS.md (no silent failure);
ERRATA MS-32.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.data import PriceSeries, ReturnSeries, RVSeries
from dlab.tests._p6_oracle import garch as O
from dlab.tests.volforecast._oracle_b4 import GARCH, GJR, fixed_fit, sample
from dlab.volforecast import garch as G

R = np.asarray(sample("vf3"))
DATES = np.datetime64("2025-01-01") + np.arange(R.size)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# --------------------------------------------------------------------------------------------- #
# GarchSpec
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("p, o, q, dist", [(1, 0, 1, "normal"), (1, 0, 0, "t"), (2, 0, 0, "normal"),
                                           (1, 1, 1, "t"), (2, 1, 2, "normal"), (1, 0, 2, "normal"),
                                           (1, 1, 0, "normal"), (9, 1, 9, "t")])
def test_model_id_and_param_names_follow_the_arch_convention(p, o, q, dist):
    for mean in ("zero", "constant"):
        spec = G.GarchSpec(p=p, o=o, q=q, dist=dist, mean=mean)
        assert spec.model_id == O.model_id(p, o, q, dist)
        assert spec.param_names == O.param_names(p, o, q, dist, mean)
        assert spec.k == len(spec.param_names) and spec.max_lag == max(p, o, q)


def test_documented_model_ids():
    assert G.GarchSpec().model_id == "garch11-normal"
    assert G.GarchSpec(o=1, dist="t").model_id == "gjr11-t"
    assert G.GarchSpec(q=0).model_id == "arch1-normal"
    assert G.GarchSpec(p=2, q=0, dist="t").model_id == "arch2-t"


@pytest.mark.parametrize("kw, name", [
    ({"p": 0}, "p"), ({"p": 10}, "p"), ({"p": 1.0}, "p"), ({"p": True}, "p"), ({"o": 2}, "o"),
    ({"o": -1}, "o"), ({"q": -1}, "q"), ({"q": 10}, "q"), ({"q": None}, "q"), ({"dist": "skewt"}, "dist"),
    ({"dist": None}, "dist"), ({"mean": "arma"}, "mean"), ({"mean": 0}, "mean"),
])
def test_bad_specs_raise_naming_the_field(kw, name):
    with pytest.raises(ValueError, match=name):
        G.GarchSpec(**kw)


def test_o_cannot_exceed_p_and_spec_is_a_value_type():
    with pytest.raises(ValueError, match="o"):
        G.GarchSpec(p=1, o=1, q=1).__class__(p=1, o=2)
    s = G.GarchSpec(p=np.int64(2), q=np.int32(1))
    assert type(s.p) is int and type(s.q) is int
    assert s == G.GarchSpec(p=2, q=1) and hash(s) == hash(G.GarchSpec(p=2, q=1))
    with pytest.raises(AttributeError):
        s.p = 3


# --------------------------------------------------------------------------------------------- #
# parameters
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("params, key", [
    ({"omega": 1e-6, "alpha[1]": 0.08}, "beta"),
    ({**GARCH, "gamma[1]": 0.1}, "gamma"),
    ({**GARCH, "omega": 0.0}, "omega"),
    ({**GARCH, "omega": -1e-6}, "omega"),
    ({**GARCH, "omega": np.inf}, "omega"),
    ({**GARCH, "omega": np.nan}, "omega"),
    ({**GARCH, "alpha[1]": -0.01}, "alpha"),
    ({**GARCH, "beta[1]": -0.01}, "beta"),
    ({**GARCH, "beta[1]": True}, "beta"),
    ({**GARCH, "beta[1]": "0.9"}, "beta"),
])
def test_bad_garch_params_raise_naming_params(params, key):
    with pytest.raises(ValueError, match="params") as exc:
        G.filter_variance(R, G.GarchSpec(), params)
    assert key in str(exc.value)


def test_gjr_and_t_parameter_rules():
    spec = G.GarchSpec(o=1)
    G.filter_variance(R, spec, {**GJR, "gamma[1]": -0.03})            # alpha + gamma = 0 is allowed
    with pytest.raises(ValueError, match="gamma"):
        G.filter_variance(R, spec, {**GJR, "gamma[1]": -0.031})
    t = G.GarchSpec(dist="t")
    for bad in (2.0, 1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="nu"):
            G.filter_variance(R, t, {**GARCH, "nu": bad})
    with pytest.raises(ValueError, match="params"):
        G.filter_variance(R, G.GarchSpec(mean="constant"), GARCH)
    with pytest.raises(ValueError, match="params"):
        G.filter_variance(R, G.GarchSpec(), [1e-6, 0.08, 0.9])


# --------------------------------------------------------------------------------------------- #
# returns
# --------------------------------------------------------------------------------------------- #
BAD_RETURNS = [np.append(R[:200], np.nan), np.append(R[:200], np.inf), np.append(R[:200], -np.inf),
               np.zeros(200, dtype=bool), np.array(["a"] * 200), np.empty(0), R[:200].reshape(2, 100), None]


@pytest.mark.parametrize("bad", BAD_RETURNS, ids=["nan", "inf", "-inf", "bool", "text", "empty", "2d", "none"])
def test_bad_returns_raise_naming_returns(bad):
    with pytest.raises(ValueError, match="returns"):
        G.fit(bad)
    with pytest.raises(ValueError, match="returns"):
        G.filter_variance(bad, G.GarchSpec(), GARCH)
    with pytest.raises(ValueError, match="returns"):
        G.forecast_with_params(bad, G.GarchSpec(), GARCH, 3)


def test_series_labels():
    good = ReturnSeries(DATES, R)
    assert G.filter_variance(good, G.GarchSpec(), GARCH).origin == DATES[-1]
    for label in ("Q", "Q-model-free", "P-forecast:garch11-normal"):
        series = ReturnSeries(DATES, R, measure=label)
        with pytest.raises(ValueError, match="returns"):
            G.filter_variance(series, G.GarchSpec(), GARCH)
        with pytest.raises(ValueError, match="returns"):
            G.forecast_with_params(series, G.GarchSpec(), GARCH, 3)
    prices = PriceSeries(DATES, 100.0 * np.exp(np.cumsum(R)))
    with pytest.raises(ValueError, match="returns"):
        G.fit(prices)
    rv = RVSeries(DATES, R * R, estimator="squared_log_return")
    with pytest.raises(ValueError, match="returns"):
        G.filter_variance(rv, G.GarchSpec(), GARCH)
    assert G.fit(prices.log_returns()).measure == "P"


# --------------------------------------------------------------------------------------------- #
# options
# --------------------------------------------------------------------------------------------- #
def test_option_refusals_name_the_option():
    spec = G.GarchSpec()
    with pytest.raises(ValueError, match="init"):
        G.fit(R, init="zero")
    with pytest.raises(ValueError, match="init"):
        G.filter_variance(R, spec, GARCH, init=None)
    for bad in ("classic", "none", None):
        with pytest.raises(ValueError, match="cov_type"):
            G.fit(R, cov_type=bad)
    with pytest.raises(ValueError, match="lookahead"):
        G.fit(R, lookahead="future")
    with pytest.raises(ValueError, match="spec"):
        G.fit(R, spec=(1, 1))
    for bad in (0, -1, 2.0, True, None):
        with pytest.raises(ValueError, match="horizon"):
            G.forecast_with_params(R, spec, GARCH, bad)
    with pytest.raises(ValueError, match="method"):
        G.forecast_with_params(R, spec, GARCH, 3, method="mc")
    for bad in (1, 0, 1.5, True):
        with pytest.raises(ValueError, match="n_sims"):
            G.forecast_with_params(R, spec, GARCH, 3, method="simulation", n_sims=bad)
    with pytest.raises(ValueError, match="seed"):
        G.forecast_with_params(R, spec, GARCH, 3, method="simulation", n_sims=10, seed="x")
    with pytest.raises(ValueError, match="fit"):
        G.forecast(G.filter_variance(R, spec, GARCH), 3)
    with pytest.raises(ValueError, match="lookahead"):
        G.forecast_with_params(R, spec, GARCH, 3, lookahead=True)


def test_forecaster_constructor_refusals():
    with pytest.raises(ValueError, match="spec"):
        G.GarchForecaster("garch11")
    with pytest.raises(ValueError, match="forecaster_id"):
        G.GarchForecaster(forecaster_id="a b")
    with pytest.raises(ValueError, match="init"):
        G.ParamForecaster(G.GarchSpec(), GARCH, init="x")
    with pytest.raises(ValueError, match="params"):
        G.ParamForecaster(G.GarchSpec(), {"omega": 1e-6})
    with pytest.raises(ValueError, match="lookahead"):
        G.ParamForecaster(G.GarchSpec(), GARCH, lookahead="later")
    with pytest.raises(ValueError, match="spec"):
        G.GarchModel(None)


def test_garch_model_forecast_refuses_a_fit_of_another_spec():
    fit = fixed_fit(G.GarchSpec(o=1), dict(GJR), eps_tail=[0.01], sigma2_tail=[1e-4], sigma2_next=1e-4,
                    backcast=1e-4)
    with pytest.raises(ValueError, match="fit"):
        G.GarchModel(G.GarchSpec()).forecast(fit, 3)


def test_output_labels():
    f = G.filter_variance(R, G.GarchSpec(o=1, dist="t"), {**GJR, "nu": 6.0})
    assert f.measure == "P" and f.model_id == "gjr11-t"
    fr = G.forecast_with_params(R, G.GarchSpec(o=1, dist="t"), {**GJR, "nu": 6.0}, 4)
    assert fr.measure == "P-forecast:gjr11-t" and fr.point_in_time is True and fr.lookahead is None
