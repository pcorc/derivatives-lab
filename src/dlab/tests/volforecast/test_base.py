"""Tests of ``dlab.volforecast.base`` (Phase 6 contract §5.1, §5.4; VF2, VF7, VF12, VF14; gate G4a).

Rows covered (contract §5.4):

* **ForecastResult** — ``total_variance`` = cumsum(``variance``) (rtol 1e-15); a mismatched given total raises;
  ``measure`` must equal ``"P-forecast:" + model_id``; horizons exactly 1..H; arrays read-only; ``annualized_vol``,
  ``total_at``.
* **sessions (VF12)** — ``expected_total_variance`` with a constant-v test double returns n·v; 2026-11-24 →
  2026-12-24 with the holiday 2026-11-26 gives n 21; Fri 2026-11-20 → Mon 2026-11-23 gives n 1; the same day gives
  (0.0, 0); an intraday instant raises naming ``asof``.
* **session mapping and stale origin (VF12)** — ``session_dates`` maps ['2026-11-23T21:00Z', '2026-11-24T21:00Z']
  to the two session dates and refuses two stamps on one UTC date; a test double with the per-session path
  v_h = h·1e-6 and data ending Fri 2026-11-20, asked at asof Mon 2026-11-23 for expiry Wed 2026-11-25 (n 2): g = 1,
  TV = total_at(3) − total_at(1) = 5e-6, ``info["stale_origin"]`` True; a gap of 4 sessions with the default
  ``max_stale_sessions=3`` raises naming ``asof``.
* the protocols (``VolModel`` is runtime-checkable; ``GarchModel`` / ``EWMAModel`` conform and delegate to the
  module functions, wiring rows at the end of this file, gate G4), ``FitResult`` / ``FilterResult`` /
  ``ForecastInput`` validation and
  the base input policy (D-inf, bools refused, ValueError naming the argument).
* ``provider_total_variance`` (additive helper, the engine of ``expected_total_variance``): several session
  counts from ONE provider forecast (the VRP term structure, contract §6.2), the stale-origin second call shared
  by every count, R1 over ``sessions``, per-element status; a wiring test pins
  ``expected_total_variance`` = ``provider_total_variance`` at n (paired with the ramp / numpy oracles).
* warning safety of the base layer (VF4): NaN / negative cells, NaN totals and the display never warn.

Golden sources: exact arithmetic and in-test numpy (``np.busday_count`` with the explicit holiday list, a
dyadic per-session variance so n·v is exact), never the code under test. The providers are local test doubles
(contract §5 G4a: the library ``ConstantVarianceProvider`` is B5's). The doubles build their
``ForecastResult`` with the class under test, but every expected number is computed independently here.

Sources: Phase 6 interface contract §0.3 VF2, VF6, VF7, VF12, VF14, §0.5, §5.1, §5.4; ERRATA HP-21, GV-15.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import warnings
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR
from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close
from dlab.volforecast import base
from dlab.volforecast.base import (ANNUALIZATION_DEFAULT, FORECAST_METHODS, LOOKAHEAD_MODES, PCT_SCALE,
                                   VOL_POINTS, FilterResult, FitResult, ForecastInput, ForecastResult,
                                   Forecaster, PForecastProvider, VolModel, expected_total_variance,
                                   session_date, session_dates)

D = np.datetime64
THANKSGIVING = ("2026-11-26",)
#: a dyadic per-session variance (2^-13 ≈ 1.22e-4, i.e. about 17.5% annualized on 252): n·v and cumsum are exact
V_DYADIC = 2.0 ** -13


# --------------------------------------------------------------------------------------------- #
# independent oracles and builders
# --------------------------------------------------------------------------------------------- #
def np_sessions(start: str, end: str, holidays=(), weekmask: str = "1111100") -> int:
    """Sessions in (start, end] by numpy's busday_count (independent of dlab.core.daycount)."""
    one = np.timedelta64(1, "D")
    return int(np.busday_count(D(start, "D") + one, D(end, "D") + one, weekmask=weekmask,
                               holidays=list(holidays)))


def make_forecast(variance=(1e-4, 2e-4, 3e-4), **kw) -> ForecastResult:
    """A valid GARCH-labelled ForecastResult; ``variance`` reaches the constructor unconverted (so the type's
    own input policy is what a test exercises) and the default horizons are 1..size."""
    args = dict(origin=D("2026-11-20"), horizons=np.arange(1, np.size(variance) + 1), variance=variance,
                method="analytic",
                model_id="garch11-normal", measure="P-forecast:garch11-normal", n_obs=500,
                point_in_time=True, lookahead=None,
                params={"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90})
    args.update(kw)
    return ForecastResult(**args)


def make_fit(**kw) -> FitResult:
    n = 5
    args = dict(model_id="garch11-normal", spec=None,
                params={"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90},
                se={"omega": 2e-7, "alpha[1]": 0.01, "beta[1]": 0.012},
                se_nonrobust={"omega": 1.9e-7, "alpha[1]": 0.009, "beta[1]": 0.011},
                se_robust={"omega": 2e-7, "alpha[1]": 0.01, "beta[1]": 0.012}, cov_type="robust",
                loglik=12.5, aic=-19.0, bic=-20.2, nobs=n, k=3,
                sigma2=np.full(n, 1e-4), std_resid=np.linspace(-1.0, 1.0, n), sigma2_next=1.1e-4,
                converged=True, boundary={"omega": False, "alpha[1]": False, "beta[1]": False},
                near_integrated=False, persistence=0.98, unconditional_variance=5e-5,
                half_life=34.3, kappa_minus=0.5, scale=0.01, backcast=1.2e-4, origin=n - 1,
                point_in_time=True, lookahead=None, measure="P")
    args.update(kw)
    return FitResult(**args)


def make_filter(**kw) -> FilterResult:
    args = dict(sigma2=np.full(4, 1e-4), sigma2_next=1e-4, std_resid=np.zeros(4), loglik=10.0,
                backcast=1e-4, model_id="ewma", params={"lam": 0.94}, origin=3, measure="P")
    args.update(kw)
    return FilterResult(**args)


class ConstantDouble:
    """Local constant-variance provider: per-session v at every horizon, origin = the last data session <= asof
    (``last_data``; None = asof itself). Records its calls. The totals are passed as v·h (one rounding)."""

    def __init__(self, v: float, *, last_data: str | None = None, provider_id: str = "double-const",
                 origin_override=None):
        self.v = v
        self.last_data = last_data
        self.provider_id = provider_id
        self.origin_override = origin_override
        self.calls: list[tuple[np.datetime64, int]] = []

    def origin(self, asof):
        if self.origin_override is not None:
            return self.origin_override
        a = D(asof, "D")
        return a if self.last_data is None else min(a, D(self.last_data, "D"))

    def path(self, h: np.ndarray) -> np.ndarray:
        return np.full(h.size, self.v)

    def forecast(self, asof, horizon_sessions):
        self.calls.append((asof, horizon_sessions))
        h = np.arange(1, horizon_sessions + 1)
        v = self.path(h)
        total = self.v * h.astype(float) if type(self) is ConstantDouble else None
        return ForecastResult(origin=self.origin(asof), horizons=h, variance=v, total_variance=total,
                              method="provider", model_id="const-double",
                              measure="P-forecast:const-double", n_obs=0, point_in_time=True,
                              lookahead=None, params={"v": self.v})


class RampDouble(ConstantDouble):
    """Per-session path v_h = h·1e-6 (contract §5.4 stale-origin row)."""

    def path(self, h: np.ndarray) -> np.ndarray:
        return h * 1e-6


# --------------------------------------------------------------------------------------------- #
# constants (VF2)
# --------------------------------------------------------------------------------------------- #
def test_unit_constants_live_in_base():
    assert ANNUALIZATION_DEFAULT is SESSIONS_PER_YEAR
    assert_close(PCT_SCALE, 100.0, rtol=1e-15, label="PCT_SCALE")
    assert_close(VOL_POINTS, 100.0, rtol=1e-15, label="VOL_POINTS")
    assert FORECAST_METHODS == ("analytic", "simulation", "kernel", "provider", "regression")
    assert LOOKAHEAD_MODES == (None, "paper", "full_sample")
    for name in ("ForecastResult", "FitResult", "FilterResult", "ForecastInput", "VolModel", "Forecaster",
                 "PForecastProvider", "session_date", "session_dates", "expected_total_variance",
                 "ANNUALIZATION_DEFAULT", "PCT_SCALE", "VOL_POINTS", "FORECAST_METHODS"):
        assert name in base.__all__, name


# --------------------------------------------------------------------------------------------- #
# ForecastResult
# --------------------------------------------------------------------------------------------- #
def test_total_variance_is_the_cumsum_of_variance():
    v = np.random.default_rng(3).uniform(5e-5, 3e-4, 63)
    fr = make_forecast(v)
    assert_close(fr.total_variance, np.cumsum(v), rtol=1e-15, label="total = cumsum(variance)")
    assert fr.horizon == 63
    assert fr.horizons.dtype.kind == "i"
    assert list(fr.horizons) == list(range(1, 64))


def test_given_total_is_kept_when_it_matches_the_cumsum():
    v = np.array([1e-4, 2e-4, 3e-4])
    given = np.cumsum(v) * (1.0 + 1e-13)
    fr = make_forecast(v, total_variance=given)
    assert_close(fr.total_variance, given, rtol=1e-15, label="given totals stored as given")


@pytest.mark.parametrize("total", [np.cumsum([1e-4, 2e-4, 3e-4]) * (1.0 + 1e-11),
                                   np.array([1e-4, 3e-4]),
                                   np.array([1e-4, 3e-4, np.nan]),
                                   np.array([1e-4, 3e-4, np.inf])])
def test_mismatched_given_total_raises_naming_total_variance(total):
    with pytest.raises(ValueError, match=r"^total_variance"):
        make_forecast((1e-4, 2e-4, 3e-4), total_variance=total)


@pytest.mark.parametrize("measure", ["P-forecast:garch11-t", "P", "Q", "P-forecast:", "traded"])
def test_measure_must_equal_p_forecast_prefix_plus_model_id(measure):
    with pytest.raises(ValueError, match=r"^measure"):
        make_forecast(measure=measure)


def test_measure_label_validates_with_core():
    fr = make_forecast(model_id="ewma", measure="P-forecast:ewma")
    assert validate_measure(fr.measure) == "P-forecast:ewma"
    assert fr.measure == "P-forecast:" + fr.model_id


@pytest.mark.parametrize("model_id", ["", "garch 11", None, 11])
def test_model_id_must_be_a_label_suffix(model_id):
    with pytest.raises(ValueError, match=r"^model_id"):
        make_forecast(model_id=model_id, measure=f"P-forecast:{model_id}")


@pytest.mark.parametrize("horizons", [[0, 1, 2], [1, 2, 4], [2, 3, 4], [1, 2], [[1, 2, 3]], [],
                                      np.array([True, True, True]), [1.0, 2.5, 3.0]])
def test_horizons_must_be_exactly_1_to_H(horizons):
    with pytest.raises(ValueError, match=r"^(horizons|variance)"):
        make_forecast((1e-4, 2e-4, 3e-4), horizons=horizons)


def test_integral_float_horizons_are_stored_as_ints():
    fr = make_forecast(horizons=np.array([1.0, 2.0, 3.0]))
    assert fr.horizons.dtype.kind == "i"


def test_arrays_are_read_only_copies():
    v = np.array([1e-4, 2e-4])
    lv = np.log(v)
    fr = make_forecast(v, log_variance=lv, method="simulation", stderr=np.array([1e-6, 2e-6]),
                       diagnostics={"seed": 0})
    v[0] = 9.0
    lv[0] = 9.0
    assert_close(fr.variance, [1e-4, 2e-4], rtol=1e-15, label="variance copied")
    assert_close(fr.log_variance, np.log([1e-4, 2e-4]), rtol=1e-15, label="log_variance copied")
    for name in ("horizons", "variance", "total_variance", "log_variance", "stderr", "annualized_vol"):
        arr = getattr(fr, name)
        assert not arr.flags.writeable, name
        with pytest.raises(ValueError):
            arr[0] = 1
    with pytest.raises(dataclasses.FrozenInstanceError):
        fr.variance = np.zeros(2)


def test_annualized_vol_and_total_at():
    v = np.array([1e-4, 1.5e-4, 2e-4, 0.5e-4])
    fr = make_forecast(v)
    assert_close(fr.annualized_vol, np.sqrt(SESSIONS_PER_YEAR * v), rtol=1e-15, label="annualized_vol")
    assert_close(make_forecast(v, annualization=260).annualized_vol, np.sqrt(260.0 * v), rtol=1e-15,
                 label="annualized_vol A 260")
    assert isinstance(fr.annualization, float)
    zero = fr.total_at(0)
    assert isinstance(zero, float)
    assert_close(zero, 0.0, atol=1e-300, label="total_at(0) is the empty sum")
    cum = np.cumsum(v)
    for h in range(1, 5):
        got = fr.total_at(h)
        assert isinstance(got, float)
        assert_close(got, cum[h - 1], rtol=1e-15, label=f"total_at({h})")
    assert_close(fr.total_at(np.int64(2)), cum[1], rtol=1e-15, label="numpy int")


@pytest.mark.parametrize("n", [5, -1, True, 2.0, "2", None])
def test_total_at_refuses_out_of_range_and_non_int(n):
    fr = make_forecast(np.full(4, 1e-4))
    with pytest.raises(ValueError, match=r"^n\b"):
        fr.total_at(n)


def test_variance_policy_inf_raises_nan_needs_a_code():
    with pytest.raises(ValueError, match=r"^variance"):
        make_forecast((1e-4, np.inf, 1e-4))
    with pytest.raises(ValueError, match=r"^variance"):
        make_forecast((1e-4, np.nan, 1e-4))
    with pytest.raises(ValueError, match=r"^variance"):
        make_forecast((1e-4, np.nan, 1e-4), diagnostics={"code": ""})
    with pytest.raises(ValueError, match=r"^variance"):
        make_forecast([[1e-4, 2e-4, 3e-4]])
    with pytest.raises(ValueError, match=r"^variance"):
        make_forecast(("a", "b", "c"))


def test_nan_cells_with_a_code_propagate():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fr = make_forecast((np.nan, np.nan), diagnostics={"code": "no_converged_fit"})
        assert np.isnan(fr.total_variance).all()
        assert np.isnan(fr.annualized_vol).all()
        assert np.isnan(fr.total_at(2))
    assert fr.diagnostics["code"] == "no_converged_fit"


def test_negative_variance_is_kept_for_the_evaluator_and_displays_nan_without_warning():
    """VF7 (d): the evaluator turns f <= 0 into NaN with code nonpositive_forecast; the result type keeps it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fr = make_forecast((1e-4, -1e-5))
        vol = fr.annualized_vol
    assert_close(vol[0], np.sqrt(SESSIONS_PER_YEAR * 1e-4), rtol=1e-15, label="positive cell")
    assert np.isnan(vol[1])
    assert_close(fr.total_at(2), 1e-4 - 1e-5, rtol=1e-15, label="signed total")


@pytest.mark.parametrize("field,value", [
    ("method", "garch"), ("method", None),
    ("annualization", 0.0), ("annualization", -1.0), ("annualization", np.inf), ("annualization", True),
    ("annualization", "252"), ("annualization", np.nan),
    ("n_obs", -1), ("n_obs", True), ("n_obs", 1.5), ("n_obs", None),
    ("point_in_time", "yes"), ("point_in_time", 1), ("point_in_time", None),
    ("lookahead", "future"), ("lookahead", True),
    ("params", {"omega": "x"}), ("params", {"omega": np.inf}), ("params", {"omega": True}),
    ("params", {1: 0.1}), ("params", [("omega", 1e-6)]), ("params", None),
    ("units", {"variance": 3}), ("units", "decimal"),
    ("diagnostics", ["code"]),
])
def test_field_validation_names_the_field(field, value):
    with pytest.raises(ValueError, match=rf"^{field}"):
        make_forecast(**{field: value})


def test_point_in_time_requires_no_lookahead():
    """PIT rule (4): point_in_time is True only if lookahead is None."""
    with pytest.raises(ValueError, match=r"^point_in_time"):
        make_forecast(point_in_time=True, lookahead="paper")
    fr = make_forecast(point_in_time=False, lookahead="full_sample")
    assert fr.point_in_time is False
    assert fr.lookahead == "full_sample"
    assert make_forecast(point_in_time=np.bool_(True)).point_in_time is True


@pytest.mark.parametrize("origin,expected", [
    ("2026-11-20", D("2026-11-20", "D")),
    (dt.date(2026, 11, 20), D("2026-11-20", "D")),
    (D("2026-11-20T21:00", "us"), D("2026-11-20", "D")),       # VF12: a stamp maps to its UTC date
    ("2026-11-20T21:00Z", D("2026-11-20", "D")),
    (499, 499), (np.int64(499), 499), (0, 0),
])
def test_origin_is_a_session_date_or_an_int_index(origin, expected):
    fr = make_forecast(origin=origin)
    if isinstance(expected, int):
        assert type(fr.origin) is int
        assert fr.origin == expected
    else:
        assert fr.origin.dtype == np.dtype("datetime64[D]")
        assert fr.origin == expected


@pytest.mark.parametrize("origin", [-1, True, None, 3.0, "2026-13-01", D("NaT", "D")])
def test_origin_refuses_non_dates(origin):
    with pytest.raises(ValueError, match=r"^origin"):
        make_forecast(origin=origin)


def test_stderr_is_simulation_only_and_simulation_records_its_seed():
    fr = make_forecast((1e-4, 1e-4), method="simulation", stderr=(1e-7, 2e-7),
                       diagnostics={"seed": 0, "n_sims": 20000})
    assert_close(fr.stderr, [1e-7, 2e-7], rtol=1e-15, label="stderr")
    with pytest.raises(ValueError, match=r"^stderr"):
        make_forecast((1e-4, 1e-4), stderr=(1e-7, 2e-7))
    with pytest.raises(ValueError, match=r"^stderr"):
        make_forecast((1e-4, 1e-4), method="simulation", stderr=(1e-7, -2e-7), diagnostics={"seed": 0})
    with pytest.raises(ValueError, match=r"^stderr"):
        make_forecast((1e-4, 1e-4), method="simulation", stderr=(1e-7,), diagnostics={"seed": 0})
    with pytest.raises(ValueError, match=r"^diagnostics"):
        make_forecast((1e-4, 1e-4), method="simulation")


def test_log_variance_policy():
    v = np.array([1e-4, 2e-4])
    fr = make_forecast(v, method="kernel", log_variance=np.log(v) - 0.1)
    assert_close(fr.log_variance, np.log(v) - 0.1, rtol=1e-15, label="log_variance")
    with pytest.raises(ValueError, match=r"^log_variance"):
        make_forecast(v, log_variance=np.log(v)[:1])
    with pytest.raises(ValueError, match=r"^log_variance"):
        make_forecast(v, log_variance=[-np.inf, -9.0])
    with pytest.raises(ValueError, match=r"^log_variance"):
        make_forecast(v, log_variance=[np.nan, -9.0])
    assert make_forecast(v).log_variance is None


def test_units_and_diagnostics_are_read_only_mappings():
    diag = {"flags": ["a", "b"], "nested": {"k": np.array([1.0, 2.0])}, "seed": 0}
    fr = make_forecast(units={"variance": "decimal^2 per session (custom)"}, diagnostics=diag)
    diag["flags"].append("c")
    diag["nested"]["k"][0] = 9.0
    assert isinstance(fr.diagnostics, MappingProxyType)
    assert fr.diagnostics["flags"] == ("a", "b")
    assert_close(fr.diagnostics["nested"]["k"], [1.0, 2.0], rtol=1e-15, label="nested copy")
    assert not fr.diagnostics["nested"]["k"].flags.writeable
    with pytest.raises(TypeError):
        fr.diagnostics["new"] = 1
    assert isinstance(fr.units, MappingProxyType)
    assert fr.units["variance"] == "decimal^2 per session (custom)"
    # a units entry for every numeric field and the display property
    for name in ("origin", "horizons", "variance", "total_variance", "log_variance", "annualization",
                 "annualized_vol", "n_obs", "params", "stderr"):
        assert isinstance(fr.units[name], str) and fr.units[name], name
    with pytest.raises(TypeError):
        fr.units["variance"] = "x"


def test_result_type_uses_identity_equality():
    a, b = make_forecast(), make_forecast()
    assert a == a
    assert a != b
    assert [f.name for f in dataclasses.fields(ForecastResult)][:3] == ["origin", "horizons", "variance"]


# --------------------------------------------------------------------------------------------- #
# FitResult / FilterResult
# --------------------------------------------------------------------------------------------- #
def test_fit_result_freezes_and_converts():
    sig = np.full(5, 1e-4)
    fit = make_fit(sigma2=sig, nobs=np.int64(5), loglik=np.float64(12.5))
    sig[0] = 9.0
    assert_close(fit.sigma2, np.full(5, 1e-4), rtol=1e-15, label="sigma2 copied")
    for name in ("sigma2", "std_resid"):
        assert not getattr(fit, name).flags.writeable, name
    for name in ("loglik", "aic", "bic", "sigma2_next", "persistence", "unconditional_variance",
                 "half_life", "kappa_minus", "scale", "backcast"):
        assert type(getattr(fit, name)) is float, name
    assert type(fit.nobs) is int and type(fit.k) is int
    assert fit.measure == "P"
    for name in ("params", "se", "se_nonrobust", "se_robust", "boundary", "units", "diagnostics"):
        assert isinstance(getattr(fit, name), MappingProxyType), name
    assert all(type(x) is bool for x in fit.boundary.values())
    for name in ("params", "se", "sigma2", "std_resid", "loglik", "aic", "bic", "half_life", "scale",
                 "backcast", "unconditional_variance", "persistence", "kappa_minus", "sigma2_next"):
        assert fit.units[name], name
    assert make_fit() != make_fit()


@pytest.mark.parametrize("field,value", [
    ("measure", "Q"), ("measure", "P-forecast:garch11-normal"),
    ("sigma2", np.full(4, 1e-4)), ("std_resid", np.zeros(6)), ("sigma2", np.array([1e-4, np.inf, 1, 1, 1])),
    ("nobs", 0), ("nobs", True), ("k", -1),
    ("cov_type", "classic"),
    ("se", {"omega": 1.9e-7, "alpha[1]": 0.009, "beta[1]": 0.011}),       # robust but se != se_robust
    ("se_robust", {"omega": 2e-7, "zeta": 0.01}),                          # key not a parameter
    ("se_nonrobust", {"omega": -1.0}),
    ("converged", 1), ("near_integrated", "no"), ("boundary", {"omega": 0}),
    ("loglik", "12"), ("persistence", True),
    ("lookahead", "future"), ("origin", -3),
])
def test_fit_result_validation_names_the_field(field, value):
    with pytest.raises(ValueError, match=rf"^{field}"):
        make_fit(**{field: value})


def test_fit_result_cov_type_and_spec_consistency():
    nonrobust = make_fit(cov_type="nonrobust",
                         se={"omega": 1.9e-7, "alpha[1]": 0.009, "beta[1]": 0.011})
    assert nonrobust.cov_type == "nonrobust"
    fixed = make_fit(model_id="ewma", params={"lam": 0.94}, se={}, se_nonrobust={}, se_robust={},
                     cov_type="none", boundary={}, k=0)
    assert fixed.cov_type == "none"
    with pytest.raises(ValueError, match=r"^cov_type"):
        make_fit(cov_type="none")

    class Spec:
        model_id = "garch11-normal"

    class OtherSpec:
        model_id = "gjr11-normal"

    assert make_fit(spec=Spec()).spec.model_id == "garch11-normal"
    with pytest.raises(ValueError, match=r"^spec"):
        make_fit(spec=OtherSpec())
    with pytest.raises(ValueError, match=r"^point_in_time"):
        make_fit(point_in_time=True, lookahead="paper")
    assert make_fit(origin="2026-11-20T21:00Z").origin == D("2026-11-20", "D")


def test_filter_result_validation():
    flt = make_filter()
    assert flt.measure == "P" and flt.model_id == "ewma"
    assert not flt.sigma2.flags.writeable and not flt.std_resid.flags.writeable
    assert type(flt.loglik) is float and type(flt.sigma2_next) is float and type(flt.backcast) is float
    assert flt.units["sigma2"] and flt.units["loglik"]
    with pytest.raises(ValueError, match=r"^measure"):
        make_filter(measure="P-forecast:ewma")
    with pytest.raises(ValueError, match=r"^std_resid"):
        make_filter(std_resid=np.zeros(3))
    with pytest.raises(ValueError, match=r"^sigma2"):
        make_filter(sigma2=np.zeros(0), std_resid=np.zeros(0))
    with pytest.raises(ValueError, match=r"^params"):
        make_filter(params={"lam": "0.94"})
    assert make_filter() != make_filter()


# --------------------------------------------------------------------------------------------- #
# ForecastInput (VF7: everything ends at the origin)
# --------------------------------------------------------------------------------------------- #
def test_forecast_input_maps_stamps_to_sessions_and_ends_at_the_origin():
    stamps = np.array(["2026-11-18T21:00", "2026-11-19T21:00", "2026-11-20T21:00"], dtype="datetime64[us]")
    r = np.array([0.01, -0.02, 0.005])
    w = ForecastInput(origin_index=9, dates=stamps, returns=r)
    r[0] = 9.0
    assert w.dates.dtype == np.dtype("datetime64[D]")
    assert list(w.dates) == [D("2026-11-18"), D("2026-11-19"), D("2026-11-20")]
    assert w.origin_date == D("2026-11-20")
    assert_close(w.returns, [0.01, -0.02, 0.005], rtol=1e-15, label="returns copied")
    assert not w.returns.flags.writeable and not w.dates.flags.writeable
    assert w.n == 3 and w.start_index == 7
    assert w.returns_measure == "P" and w.rv is None and w.rv_measure is None and w.rv_estimator is None
    assert_close(w.require_returns(), [0.01, -0.02, 0.005], rtol=1e-15, label="require_returns")
    with pytest.raises(ValueError, match=r"^rv"):
        w.require_rv()
    assert ForecastInput(origin_index=2, returns=r) != ForecastInput(origin_index=2, returns=r)


def test_forecast_input_rv_window():
    rv = np.array([1e-4, 0.0, 2e-4])
    w = ForecastInput(origin_index=2, rv=rv, rv_estimator="squared_log_return", rv_measure="P",
                      origin_date="2026-11-20", dates=["2026-11-18", "2026-11-19", "2026-11-20"])
    assert_close(w.require_rv(), rv, rtol=1e-15, atol=1e-300, label="rv")
    assert w.rv_estimator == "squared_log_return"
    with pytest.raises(ValueError, match=r"^returns"):
        w.require_returns()


@pytest.mark.parametrize("kw,name", [
    (dict(returns=[0.01, 0.02], origin_index=0), "origin_index"),
    (dict(returns=[0.01, 0.02], origin_index=-1), "origin_index"),
    (dict(returns=[0.01, 0.02], origin_index=True), "origin_index"),
    (dict(origin_index=3), "returns"),
    (dict(returns=[0.01, np.nan], origin_index=3), "returns"),
    (dict(returns=[0.01, np.inf], origin_index=3), "returns"),
    (dict(returns=[[0.01, 0.02]], origin_index=3), "returns"),
    (dict(returns=[], origin_index=3), "returns"),
    (dict(rv=[1e-4, -1e-6], origin_index=3), "rv"),
    (dict(returns=[0.01, 0.02], rv=[1e-4], origin_index=3), "rv"),
    (dict(returns=[0.01, 0.02], returns_measure="Q-model:x y", origin_index=3), "returns_measure"),
    (dict(returns=[0.01, 0.02], rv_measure="P", origin_index=3), "rv_measure"),
    (dict(returns=[0.01, 0.02], rv_estimator="parkinson", origin_index=3), "rv_estimator"),
    (dict(rv=[1e-4, 2e-4], rv_estimator="", origin_index=3), "rv_estimator"),
    (dict(returns=[0.01, 0.02], dates=["2026-11-19"], origin_index=3), "dates"),
    (dict(returns=[0.01, 0.02], dates=["2026-11-19T10:00", "2026-11-19T21:00"], origin_index=3), "dates"),
    (dict(returns=[0.01, 0.02], dates=["2026-11-19", "2026-11-20"], origin_date="2026-11-19",
          origin_index=3), "origin_date"),
    (dict(returns=[0.01, 0.02], origin_date="2026-11-20", origin_index=3), "origin_date"),
])
def test_forecast_input_validation_names_the_field(kw, name):
    with pytest.raises(ValueError, match=rf"^{name}"):
        ForecastInput(**kw)


def test_forecast_input_non_p_labels_reach_the_forecaster_seam():
    """VF7 / VF14: the window carries the label; a forecaster that needs P data refuses it, naming the data."""
    w = ForecastInput(origin_index=1, returns=[0.01, 0.02], returns_measure="Q")
    assert w.returns_measure == "Q"
    with pytest.raises(ValueError, match=r"^returns"):
        w.require_returns()
    w = ForecastInput(origin_index=1, rv=[1e-4, 2e-4], rv_measure="P-forecast:ewma")
    with pytest.raises(ValueError, match=r"^rv"):
        w.require_rv()


# --------------------------------------------------------------------------------------------- #
# protocols
# --------------------------------------------------------------------------------------------- #
class _VolModelLike:
    model_id = "toy"

    def fit(self, returns, **kw): ...

    def filter(self, returns, params): ...

    def forecast(self, fit, horizon, **kw): ...

    def simulate(self, params, n, *, seed=0, **kw): ...

    def news_impact(self, params, eps): ...


class _NoNewsImpact:
    model_id = "toy"

    def fit(self, returns, **kw): ...

    def filter(self, returns, params): ...

    def forecast(self, fit, horizon, **kw): ...

    def simulate(self, params, n, *, seed=0, **kw): ...


class _ForecasterLike:
    forecaster_id = "toy"

    def forecast(self, window, horizon, *, refit): ...


def test_protocols_are_runtime_checkable():
    assert isinstance(_VolModelLike(), VolModel)
    assert not isinstance(_NoNewsImpact(), VolModel)
    assert isinstance(_ForecasterLike(), Forecaster)
    assert not isinstance(_VolModelLike(), Forecaster)
    assert isinstance(ConstantDouble(1e-4), PForecastProvider)
    assert not isinstance(_ForecasterLike(), PForecastProvider)


# --------------------------------------------------------------------------------------------- #
# session_date / session_dates (VF12)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("asof", ["2026-11-24", dt.date(2026, 11, 24), D("2026-11-24"), D("2026-11-24T00:00"),
                                  dt.datetime(2026, 11, 24), "2026-11-24T00:00Z", np.array(D("2026-11-24"))])
def test_session_date_accepts_date_only_values(asof):
    d = session_date(asof)
    assert d.dtype == np.dtype("datetime64[D]")
    assert d == D("2026-11-24")


@pytest.mark.parametrize("asof", ["2026-11-24T21:00Z", D("2026-11-24T16:00"), dt.datetime(2026, 11, 24, 21),
                                  "2026-11-24T00:00-05:00"])
def test_session_date_refuses_an_intraday_instant_naming_the_argument(asof):
    with pytest.raises(ValueError, match=r"^asof"):
        session_date(asof)
    with pytest.raises(ValueError, match=r"^expiry"):
        session_date(asof, "expiry")


@pytest.mark.parametrize("asof", [None, 5, True, 2026.0, D("NaT", "D"), "NaT", "2026-11", ["2026-11-24"],
                                  np.array(["2026-11-24"], dtype="datetime64[D]")])
def test_session_date_refuses_non_dates(asof):
    with pytest.raises(ValueError, match=r"^asof"):
        session_date(asof)


def test_session_date_allow_instant_maps_to_the_utc_date():
    assert session_date("2026-11-24T21:00Z", allow_instant=True) == D("2026-11-24")
    assert session_date("2026-11-24T23:30-05:00", "mfiv_asof", allow_instant=True) == D("2026-11-25")
    with pytest.raises(ValueError, match=r"^allow_instant"):
        session_date("2026-11-24", allow_instant=1)


def test_session_dates_contract_example():
    out = session_dates(np.array(["2026-11-23T21:00", "2026-11-24T21:00"], dtype="datetime64[us]"), "returns")
    assert out.dtype == np.dtype("datetime64[D]")
    assert list(out) == [D("2026-11-23"), D("2026-11-24")]
    assert not out.flags.writeable
    assert list(session_dates(["2026-11-23T21:00Z", "2026-11-24T21:00Z"], "rv")) == [D("2026-11-23"),
                                                                                     D("2026-11-24")]
    # the asof close is kept: a date-only asof compares with session dates, not with raw stamps (C-M2)
    assert (out <= D("2026-11-24")).all()
    assert session_dates(np.array([], dtype="datetime64[D]"), "returns").size == 0
    assert list(session_dates(np.array(["1969-12-31T21:00", "1970-01-01T03:00"], dtype="datetime64[us]"),
                              "returns")) == [D("1969-12-31"), D("1970-01-01")]


@pytest.mark.parametrize("dates", [
    ["2026-11-24T10:00Z", "2026-11-24T21:00Z"],                         # two stamps on one UTC date
    ["2026-11-24", "2026-11-23"],                                       # decreasing
    np.array(["2026-11-23", "NaT"], dtype="datetime64[D]"),
    np.array([["2026-11-23", "2026-11-24"]], dtype="datetime64[D]"),
    np.array(["2026-11", "2026-12"], dtype="datetime64[M]"),
    [1.0, 2.0], "2026-11-24", None,
])
def test_session_dates_refuses_naming_the_series(dates):
    with pytest.raises(ValueError, match=r"^rv\b"):
        session_dates(dates, "rv")


# --------------------------------------------------------------------------------------------- #
# expected_total_variance (VF12, HP-21)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("asof,expiry,holidays,n_contract", [
    ("2026-11-24", "2026-12-24", THANKSGIVING, 21),
    ("2026-11-20", "2026-11-23", (), 1),
    ("2026-11-02", "2026-12-02", THANKSGIVING, 21),
    ("2026-11-02", "2026-12-02", (), 22),
    ("2026-11-25", "2026-11-27", THANKSGIVING, 1),
])
def test_constant_provider_returns_n_times_v(asof, expiry, holidays, n_contract):
    n_oracle = np_sessions(asof, expiry, holidays)
    assert n_oracle == n_contract
    prov = ConstantDouble(V_DYADIC)
    tv, n = expected_total_variance(prov, asof, expiry, holidays=holidays)
    assert type(n) is int and n == n_oracle
    assert type(tv) is float
    assert_close(tv, n_oracle * V_DYADIC, rtol=1e-15, label="TV = n v")
    assert prov.calls == [(D(asof, "D"), n_oracle)]
    v = 0.18 ** 2 / 252.0
    tv2, _ = expected_total_variance(ConstantDouble(v), asof, expiry, holidays=holidays)
    assert_close(tv2, n_oracle * v, rtol=1e-15, label="TV = n v (non-dyadic)")


def test_info_for_a_fresh_origin():
    tv, n, info = expected_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", "2026-12-24",
                                          holidays=THANKSGIVING, return_info=True)
    assert n == 21
    assert info["origin"] == D("2026-11-24") and info["gap_sessions"] == 0
    assert info["stale_origin"] is False
    assert info["provider_id"] == "double-const"
    assert info["forecast_model_id"] == "const-double"
    assert info["measure"] == "P-forecast:const-double"
    assert info["point_in_time"] is True
    assert info["asof"] == D("2026-11-24") and info["expiry"] == D("2026-12-24")


@pytest.mark.parametrize("asof,expiry", [("2026-11-24", "2026-11-24"), ("2026-11-21", "2026-11-22"),
                                         ("2026-11-25", "2026-11-26")])
def test_no_sessions_returns_zero_without_calling_the_provider(asof, expiry):
    prov = ConstantDouble(V_DYADIC)
    tv, n = expected_total_variance(prov, asof, expiry, holidays=THANKSGIVING)
    assert n == 0 and type(n) is int
    assert_close(tv, 0.0, atol=1e-300, label="TV over no session")
    assert prov.calls == []
    tv, n, info = expected_total_variance(prov, asof, expiry, holidays=THANKSGIVING, return_info=True)
    assert info["gap_sessions"] == 0 and info["stale_origin"] is False and info["origin"] is None
    assert info["provider_id"] == "double-const"


def test_intraday_asof_or_expiry_raises_naming_it():
    prov = ConstantDouble(V_DYADIC)
    with pytest.raises(ValueError, match=r"^asof"):
        expected_total_variance(prov, "2026-11-24T21:00Z", "2026-12-24")
    with pytest.raises(ValueError, match=r"^expiry"):
        expected_total_variance(prov, "2026-11-24", "2026-12-24T21:00Z")
    with pytest.raises(ValueError, match=r"^expiry"):
        expected_total_variance(prov, "2026-11-24", "2026-11-23")
    assert prov.calls == []


def test_stale_origin_is_bridged_with_the_gap():
    """Contract §5.4: data end Fri 2026-11-20, asof Mon 2026-11-23, expiry Wed 2026-11-25 (n 2), g = 1,
    TV = total_at(3) - total_at(1) = (1 + 2 + 3)e-6 - 1e-6 = 5e-6."""
    assert np_sessions("2026-11-20", "2026-11-23") == 1
    assert np_sessions("2026-11-23", "2026-11-25") == 2
    prov = RampDouble(0.0, last_data="2026-11-20")
    tv, n, info = expected_total_variance(prov, "2026-11-23", "2026-11-25", return_info=True)
    assert n == 2
    assert_close(tv, 2e-6 + 3e-6, rtol=1e-14, label="stale-origin TV")
    assert info["stale_origin"] is True and info["gap_sessions"] == 1
    assert info["origin"] == D("2026-11-20")
    assert prov.calls == [(D("2026-11-23"), 2), (D("2026-11-23"), 3)]


def test_stale_gap_limits():
    # g = 4 (Tue..Fri) with the default max 3 raises naming asof
    assert np_sessions("2026-11-16", "2026-11-20") == 4
    with pytest.raises(ValueError, match=r"^asof.*4 sessions"):
        expected_total_variance(ConstantDouble(V_DYADIC, last_data="2026-11-16"), "2026-11-20", "2026-11-24")
    # g = 3 is the largest accepted gap by default
    tv, n, info = expected_total_variance(ConstantDouble(V_DYADIC, last_data="2026-11-17"), "2026-11-20",
                                          "2026-11-24", return_info=True)
    assert info["gap_sessions"] == 3 and n == 2
    assert_close(tv, 2 * V_DYADIC, rtol=1e-15, label="constant path: TV independent of the gap")
    with pytest.raises(ValueError, match=r"^asof"):
        expected_total_variance(ConstantDouble(V_DYADIC, last_data="2026-11-20"), "2026-11-23", "2026-11-25",
                                max_stale_sessions=0)
    tv, n = expected_total_variance(ConstantDouble(V_DYADIC, last_data="2026-11-16"), "2026-11-20",
                                    "2026-11-24", max_stale_sessions=4)
    assert n == 2


@pytest.mark.parametrize("value", [-1, True, 1.0, None, np.inf])
def test_max_stale_sessions_validation(value):
    with pytest.raises(ValueError, match=r"^max_stale_sessions"):
        expected_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", "2026-12-24", max_stale_sessions=value)


def test_holidays_count_in_the_gap_and_weekmask_is_honoured():
    mlk = ("2027-01-18",)
    # data end Fri 2027-01-15, asof Tue 2027-01-19 with Monday a holiday: g = 1 (not 2)
    assert np_sessions("2027-01-15", "2027-01-19", mlk) == 1
    tv, n, info = expected_total_variance(RampDouble(0.0, last_data="2027-01-15"), "2027-01-19", "2027-01-21",
                                          holidays=mlk, return_info=True)
    assert info["gap_sessions"] == 1 and n == 2
    assert_close(tv, 2e-6 + 3e-6, rtol=1e-14, label="holiday gap")
    with pytest.raises(ValueError, match=r"^asof"):
        expected_total_variance(RampDouble(0.0, last_data="2027-01-15"), "2027-01-19", "2027-01-21",
                                max_stale_sessions=1)
    # a six-day week: Fri -> Mon spans the Saturday session
    six = "1111110"
    n6 = np_sessions("2026-11-20", "2026-11-23", (), six)
    assert n6 == 2
    tv, n = expected_total_variance(ConstantDouble(V_DYADIC), "2026-11-20", "2026-11-23", weekmask=six)
    assert n == n6
    assert_close(tv, n6 * V_DYADIC, rtol=1e-15, label="six-day week")


def test_int_origin_means_no_gap():
    prov = ConstantDouble(V_DYADIC, origin_override=1499)
    tv, n, info = expected_total_variance(prov, "2026-11-24", "2026-12-24", holidays=THANKSGIVING,
                                          return_info=True)
    assert info["gap_sessions"] == 0 and info["origin"] == 1499 and n == 21
    assert_close(tv, 21 * V_DYADIC, rtol=1e-15, label="int origin")


def test_provider_errors_are_named():
    with pytest.raises(ValueError, match=r"^provider.*after asof"):
        expected_total_variance(ConstantDouble(V_DYADIC, origin_override=D("2026-11-25")), "2026-11-24",
                                "2026-12-24")

    class Short(ConstantDouble):
        def forecast(self, asof, horizon_sessions):
            return super().forecast(asof, max(1, horizon_sessions - 1))

    with pytest.raises(ValueError, match=r"^provider"):
        expected_total_variance(Short(V_DYADIC), "2026-11-24", "2026-12-24")

    class NotAResult(ConstantDouble):
        def forecast(self, asof, horizon_sessions):
            return np.full(horizon_sessions, self.v)

    with pytest.raises(ValueError, match=r"^provider"):
        expected_total_variance(NotAResult(V_DYADIC), "2026-11-24", "2026-12-24")

    class Moving(RampDouble):
        def origin(self, asof):
            return D("2026-11-20") if not self.calls[:-1] else D("2026-11-19")

    with pytest.raises(ValueError, match=r"^provider"):
        expected_total_variance(Moving(0.0), "2026-11-23", "2026-11-25")

    class NoId:
        def forecast(self, asof, horizon_sessions): ...

    for bad in (NoId(), ConstantDouble(V_DYADIC, provider_id=""), None):
        with pytest.raises(ValueError, match=r"^provider"):
            expected_total_variance(bad, "2026-11-24", "2026-12-24")
    with pytest.raises(ValueError, match=r"^return_info"):
        expected_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", "2026-12-24", return_info="yes")


def test_nan_or_negative_totals_come_back_nan_with_a_code():
    class NaNPath(ConstantDouble):
        def forecast(self, asof, horizon_sessions):
            h = np.arange(1, horizon_sessions + 1)
            return ForecastResult(origin=D(asof, "D"), horizons=h, variance=np.full(h.size, np.nan),
                                  method="provider", model_id="nan-double", measure="P-forecast:nan-double",
                                  n_obs=0, point_in_time=True, lookahead=None, params={},
                                  diagnostics={"code": "insufficient_history"})

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        tv, n, info = expected_total_variance(NaNPath(0.0), "2026-11-24", "2026-12-24", return_info=True)
        assert np.isnan(tv) and n == 22
        assert info["code"] == "insufficient_history"
        tv, n, info = expected_total_variance(ConstantDouble(-1e-6), "2026-11-24", "2026-12-24",
                                              return_info=True)
    assert np.isnan(tv)
    assert info["code"] == "negative_total_variance"


# --------------------------------------------------------------------------------------------- #
# provider_total_variance: several session counts from ONE provider forecast (the VRP term-structure engine)
# --------------------------------------------------------------------------------------------- #
def ramp_total(n: int) -> float:
    """Exact oracle of the ramp path v_h = h·1e-6: TV(n) = n(n + 1)/2 · 1e-6."""
    return n * (n + 1) / 2.0 * 1e-6


def test_provider_total_variance_one_forecast_for_several_counts():
    """Fresh origin: one call with horizon max(n_e); TV_e = total_at(n_e)."""
    prov = RampDouble(0.0)
    tv, info = base.provider_total_variance(prov, "2026-11-24", [3, 0, 21, 1])
    assert isinstance(tv, np.ndarray) and tv.shape == (4,)
    assert_close(tv, [ramp_total(k) for k in (3, 0, 21, 1)], rtol=1e-14, atol=1e-300, label="ramp totals")
    assert prov.calls == [(D("2026-11-24"), 21)]
    assert info["status"] == ("ok", "no_sessions", "ok", "ok")
    assert info["sessions"] == (3, 0, 21, 1) and info["horizon_requested"] == 21
    assert info["gap_sessions"] == 0 and info["stale_origin"] is False
    assert "code" not in info


def test_provider_total_variance_stale_origin_shares_the_second_call():
    """Data end Fri 2026-11-20, asof Mon 2026-11-23: g = 1; ONE second call with horizon g + max(n_e) = 4;
    TV_e = TV(1 + n_e) - TV(1)."""
    prov = RampDouble(0.0, last_data="2026-11-20")
    tv, info = base.provider_total_variance(prov, "2026-11-23", (2, 3))
    assert prov.calls == [(D("2026-11-23"), 3), (D("2026-11-23"), 4)]
    assert_close(tv, [ramp_total(1 + n) - ramp_total(1) for n in (2, 3)], rtol=1e-14, label="stale totals")
    assert info["gap_sessions"] == 1 and info["stale_origin"] is True and info["horizon_requested"] == 4
    assert info["origin"] == D("2026-11-20")


def test_provider_total_variance_r1_and_scalar_info():
    tv, info = base.provider_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", 5)
    assert type(tv) is float
    assert_close(tv, 5 * V_DYADIC, rtol=1e-15, label="scalar")
    assert info["status"] == "ok" and info["sessions"] == 5
    tv1, _ = base.provider_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", [5])
    assert isinstance(tv1, np.ndarray) and tv1.shape == (1,)
    tv0, info0 = base.provider_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", np.int64(0))
    assert type(tv0) is float and info0["status"] == "no_sessions" and info0["origin"] is None
    assert_close(tv0, 0.0, atol=1e-300, label="no sessions")


def test_wiring_expected_total_variance_is_provider_total_variance_at_n():
    """Wiring: expected_total_variance(asof, expiry) = provider_total_variance at n = sessions in (asof, expiry]
    (stale origin included); n comes from the numpy oracle and the total from the ramp oracle."""
    n = np_sessions("2026-11-23", "2026-12-24", THANKSGIVING)
    a, n_a, info_a = expected_total_variance(RampDouble(0.0, last_data="2026-11-20"), "2026-11-23",
                                             "2026-12-24", holidays=THANKSGIVING, return_info=True)
    b, info_b = base.provider_total_variance(RampDouble(0.0, last_data="2026-11-20"), "2026-11-23", n,
                                             holidays=THANKSGIVING)
    assert n_a == n
    assert_close(a, b, rtol=1e-15, label="wiring")
    assert_close(a, ramp_total(1 + n) - ramp_total(1), rtol=1e-13, label="ramp oracle")
    for key in ("origin", "gap_sessions", "stale_origin", "provider_id", "forecast_model_id", "status"):
        assert info_a[key] == info_b[key], key


def test_provider_total_variance_per_element_status():
    class PartlyNegative(ConstantDouble):
        def path(self, h):
            return np.where(h <= 2, 1e-6, -1e-6)

    tv, info = base.provider_total_variance(PartlyNegative(0.0), "2026-11-24", [1, 2, 3])
    assert_close(tv[:2], [1e-6, 2e-6], rtol=1e-15, label="valid cells")
    assert np.isnan(tv[2])
    assert info["status"] == ("ok", "ok", "negative_total_variance")


@pytest.mark.parametrize("sessions", [-1, True, 2.5, np.inf, np.nan, [], [[1, 2]], ["1"], None, [1, -2]])
def test_provider_total_variance_refuses_bad_sessions(sessions):
    prov = ConstantDouble(V_DYADIC)
    with pytest.raises(ValueError, match=r"^sessions"):
        base.provider_total_variance(prov, "2026-11-24", sessions)
    assert prov.calls == []


def test_integral_float_sessions_are_accepted():
    tv, _ = base.provider_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", [2.0, 4.0])
    assert_close(tv, [2 * V_DYADIC, 4 * V_DYADIC], rtol=1e-15, label="float counts")


@pytest.mark.parametrize("weekmask", ["1111", "0000000", 5, None])
def test_weekmask_is_validated_naming_it(weekmask):
    with pytest.raises(ValueError, match=r"^weekmask"):
        expected_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", "2026-12-24", weekmask=weekmask)
    with pytest.raises(ValueError, match=r"^weekmask"):
        base.provider_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", 3, weekmask=weekmask)


def test_holidays_are_validated_by_the_session_counter():
    with pytest.raises(ValueError, match=r"^holidays"):
        expected_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", "2026-12-24", holidays=["NaT"])


# --------------------------------------------------------------------------------------------- #
# remaining policies
# --------------------------------------------------------------------------------------------- #
def test_nan_parameters_need_a_code_or_a_failed_fit():
    """NaN cells only with a diagnostic (ForecastResult); NaN parameters only on a non-converged fit."""
    with pytest.raises(ValueError, match=r"^params"):
        make_forecast(params={"omega": np.nan})
    fr = make_forecast((np.nan,), params={"H": np.nan}, diagnostics={"code": ("insufficient_history",)})
    assert np.isnan(fr.params["H"])
    with pytest.raises(ValueError, match=r"^params"):
        make_fit(params={"omega": np.nan, "alpha[1]": 0.08, "beta[1]": 0.90})
    fit = make_fit(params={"omega": np.nan, "alpha[1]": 0.08, "beta[1]": 0.90}, converged=False,
                   se={"omega": np.nan}, se_robust={"omega": np.nan}, se_nonrobust={})
    assert fit.converged is False and np.isnan(fit.se["omega"])
    assert np.isnan(make_fit(half_life=np.nan, unconditional_variance=np.nan).half_life)
    with pytest.raises(ValueError, match=r"^half_life"):
        make_fit(half_life=np.inf)


def test_boundary_keys_name_parameters():
    with pytest.raises(ValueError, match=r"^boundary"):
        make_fit(boundary={"zeta": True})
    with pytest.raises(ValueError, match=r"^boundary"):
        make_fit(boundary=[("omega", True)])
    assert make_fit(boundary={"omega": np.bool_(True)}).boundary["omega"] is True


def test_require_names_the_forecaster():
    w = ForecastInput(origin_index=1, returns=[0.01, 0.02], returns_measure="traded")
    with pytest.raises(ValueError, match=r"^returns.*'garch11-normal'"):
        w.require_returns(who="garch11-normal")
    assert ForecastInput(origin_index=5, rv=[1e-4, 2e-4]).rv_measure == "P"


def test_session_dates_name_and_input_array_untouched():
    with pytest.raises(ValueError, match=r"^name"):
        session_dates(["2026-11-24"], "")
    stamps = np.array(["2026-11-23T21:00", "2026-11-24T21:00"], dtype="datetime64[us]")
    out = session_dates(stamps, "returns")
    assert stamps.flags.writeable and stamps.dtype == np.dtype("datetime64[us]")
    assert out.dtype == np.dtype("datetime64[D]")
    days = np.array(["2026-11-23", "2026-11-24"], dtype="datetime64[D]")
    same_unit = session_dates(days, "returns")
    assert same_unit is not days and days.flags.writeable and not same_unit.flags.writeable


def test_forecast_result_replace_revalidates():
    fr = make_forecast()
    fr2 = dataclasses.replace(fr, variance=np.array([2e-4, 2e-4, 2e-4]), total_variance=None)
    assert_close(fr2.total_variance, [2e-4, 4e-4, 6e-4], rtol=1e-15, label="replace recomputes the total")
    with pytest.raises(ValueError, match=r"^total_variance"):
        dataclasses.replace(fr, variance=np.array([2e-4, 2e-4, 2e-4]))     # the stored total no longer matches


def test_base_runs_warning_free():
    """VF4 warning safety of the base layer: NaN / negative cells, NaN totals and display never warn."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fr = make_forecast((np.nan, -1e-6, 1e-4), diagnostics={"code": "partial"},
                           log_variance=[np.nan, -9.0, -9.2])
        assert np.isnan(fr.annualized_vol[:2]).all()
        assert_close(fr.annualized_vol[2], np.sqrt(SESSIONS_PER_YEAR * 1e-4), rtol=1e-15, label="valid cell")
        assert np.isnan(fr.total_at(3))
        expected_total_variance(ConstantDouble(V_DYADIC), "2026-11-24", "2026-12-24", return_info=True)
        session_dates(np.array(["2026-11-23T21:00", "2026-11-24T21:00"], dtype="datetime64[us]"), "rv")
        session_date("2026-11-24T21:00Z", allow_instant=True)


# --------------------------------------------------------------------------------------------- #
# VolModel conformance of the library bindings (contract §5.4 row "VolModel conformance"; C-M6; gate G4)
# --------------------------------------------------------------------------------------------- #
def test_library_models_conform_to_volmodel():
    from dlab.volforecast.ewma import EWMAForecaster, EWMAModel
    from dlab.volforecast.garch import GarchForecaster, GarchModel, GarchSpec, ParamForecaster
    assert isinstance(GarchModel(GarchSpec()), VolModel)
    assert isinstance(GarchModel(GarchSpec(o=1, dist="t")), VolModel)
    assert isinstance(EWMAModel(), VolModel)
    assert GarchModel(GarchSpec(o=1, dist="t")).model_id == "gjr11-t" and EWMAModel().model_id == "ewma"
    for fc in (GarchForecaster(), ParamForecaster(GarchSpec(), {"omega": 1e-6, "alpha[1]": 0.08,
                                                                 "beta[1]": 0.9}), EWMAForecaster()):
        assert isinstance(fc, Forecaster)


def test_wiring_garch_model_delegates_to_the_module_functions():
    """Each protocol method of ``GarchModel`` is the module function (wiring; the functions themselves are pinned
    to ``_p6_oracle.garch`` in test_garch_fit / test_garch_forecast / test_garch_simulate)."""
    from dlab.tests.volforecast._oracle_b4 import GJR, sample
    from dlab.volforecast import garch as G
    spec = G.GarchSpec(o=1)
    m = G.GarchModel(spec)
    r = np.asarray(sample("gjr")[:1500])
    a, b = m.fit(r), G.fit(r, spec)
    assert_close(a.loglik, b.loglik, rtol=1e-15)
    assert_close(np.array(list(a.params.values())), np.array(list(b.params.values())), rtol=1e-15)
    assert_close(m.forecast(a, 7).variance, G.forecast(a, 7).variance, rtol=1e-15)
    assert_close(m.filter(r, GJR).sigma2, G.filter_variance(r, spec, GJR).sigma2, rtol=1e-15)
    assert_close(m.simulate(GJR, 50, seed=3).returns, G.simulate(spec, GJR, 50, seed=3).returns, rtol=1e-15,
                 atol=1e-300)
    e = np.linspace(-0.02, 0.02, 5)
    assert_close(m.news_impact(GJR, e), G.news_impact(spec, GJR, e), rtol=1e-15)


def test_wiring_ewma_model_filter_is_ewma_variance():
    from dlab.tests.volforecast._oracle_b4 import sample
    from dlab.volforecast.ewma import EWMAModel, ewma_variance
    r = np.asarray(sample("vf3"))
    assert_close(EWMAModel().filter(r, {"lam": 0.94}).sigma2, ewma_variance(r).sigma2, rtol=1e-15)
