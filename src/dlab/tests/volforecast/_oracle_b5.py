"""B5 test doubles and small independent references for the volforecast evaluation tests (Phase 6 B5).

The forecasters below are **test doubles**, not code under test: each builds its ``ForecastResult`` (the upstream
B4 type, gate G4a) from arithmetic written here with numpy and the G0-eval oracle (``_p6_oracle.evaluation``),
so the evaluator, the providers and the VRP can be exercised before the real GARCH / EWMA forecasters land
(gate G4) and their outputs compared with numbers computed independently of them. Nothing here imports
``dlab.volforecast.evaluation``, ``bridge``, ``providers`` or ``vrp`` (the code under test).

Doubles
    ``TrailingForecaster``  deterministic, data-dependent, with a STALE parameter between refits:
                            on ``refit=True`` it "fits" theta = mean(r^2) over the window it receives;
                            at every call it forecasts v_h = theta + phi^h (r_t^2 - theta) from the window's
                            last return r_t. Before its first refit it returns NaN with code
                            ``no_converged_fit`` (contract VF7 (a)). Records every call (``calls``).
                            ``fail_refits``: refit ordinals (its own count of refit calls) that "do not
                            converge": the parameter is kept (the VF7 (a) fallback).
    ``ConstantForecaster``  flat path v per session (optionally non point-in-time), records calls.
    ``RaisingForecaster``   raises RuntimeError at one origin index.
    ``OracleGarch11``       the true-parameter GARCH(1,1) of ``_p6_oracle.evaluation.rolling_eval``:
                            sigma^2_{t+1} = omega + alpha r_t^2 + beta sigma^2_t on the window's own backcast
                            filter, path E_t sigma^2_{t+h} by ``garch11_path``.
    ``OracleEwma``          EWMA(lambda) of the same oracle: flat sigma^2_{t+1}.
    ``trailing_reference``  the TrailingForecaster's numbers by an explicit loop (for the ModelProvider anchor
                            rule).

Sources: Phase 6 interface contract §6.1–§6.3 (spy forecasters, PathForecaster, VF7), §13.4 (golden values
never from the code under test); task-brief oracle-addition override (helpers named ``_oracle_<builder>.py``).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from dlab.tests._p6_oracle import evaluation as O
from dlab.volforecast.base import ForecastResult

__all__ = ["TrailingForecaster", "ConstantForecaster", "RaisingForecaster", "OracleGarch11", "OracleEwma",
           "trailing_path", "trailing_reference", "garch_returns"]


def trailing_path(theta: float, r_last: float, phi: float, H: int) -> np.ndarray:
    """v_h = theta + phi^h (r_t^2 - theta), h = 1..H (the TrailingForecaster's path)."""
    h = np.arange(1, H + 1, dtype=float)
    return theta + phi ** h * (r_last * r_last - theta)


class TrailingForecaster:
    """Deterministic forecaster with a stale parameter between refits (module docstring)."""

    def __init__(self, forecaster_id: str = "trail", *, phi: float = 0.9, window: Any = None,
                 refit_every: Any = None, point_in_time: bool = True, fail_refits: tuple[int, ...] = (),
                 use: str = "returns", model_id: str | None = None):
        self.forecaster_id = forecaster_id
        self.model_id = model_id or forecaster_id
        self.phi = float(phi)
        if window is not None:
            self.window = window
        if refit_every is not None:
            self.refit_every = refit_every
        self.pit = bool(point_in_time)
        self.fail_refits = tuple(fail_refits)
        self.use = use
        self.theta: float | None = None
        self.n_refits = 0
        self.calls: list[dict[str, Any]] = []

    def _data(self, window) -> np.ndarray:
        if self.use == "returns":
            return window.require_returns(who=self.forecaster_id)
        return np.sqrt(window.require_rv(who=self.forecaster_id))

    def forecast(self, window, horizon: int, *, refit: bool) -> ForecastResult:
        x = self._data(window)
        self.calls.append({"origin_index": window.origin_index, "start_index": window.start_index,
                           "n": window.n, "last_date": None if window.dates is None else window.dates[-1],
                           "refit": bool(refit), "last_value": float(x[-1])})
        if refit:
            ordinal = self.n_refits
            self.n_refits += 1
            if ordinal not in self.fail_refits:
                self.theta = float(np.mean(x * x))
        origin = window.origin_date if window.origin_date is not None else window.origin_index
        diag: dict[str, Any] = {}
        if self.theta is None:
            v = np.full(horizon, np.nan)
            diag["code"] = "no_converged_fit"
            params = {"theta": float("nan")}
        else:
            v = trailing_path(self.theta, float(x[-1]), self.phi, horizon)
            params = {"theta": self.theta}
        return ForecastResult(origin=origin, horizons=np.arange(1, horizon + 1), variance=v, method="analytic",
                              model_id=self.model_id, measure="P-forecast:" + self.model_id, n_obs=window.n,
                              point_in_time=self.pit, lookahead=None, params=params, diagnostics=diag)


def trailing_reference(r: np.ndarray, t: int, a: int, W: int, H: int, phi: float = 0.9) -> np.ndarray:
    """The TrailingForecaster's path at origin t with the parameter fitted on the window [a − W + 1, a] and
    applied to the window ending at t: the anchor / window selection written out by hand (the arithmetic is
    the double's own numpy mean, so the comparison isolates the selection)."""
    theta = float(np.mean(np.asarray(r[a - W + 1: a + 1], dtype=float) ** 2))
    return trailing_path(theta, float(r[t]), phi, H)


class ConstantForecaster:
    """Flat path ``v`` per session; ``point_in_time`` as given; records every call."""

    def __init__(self, v: float, forecaster_id: str = "const", *, point_in_time: bool = True,
                 window: Any = None, refit_every: Any = None):
        self.v = float(v)
        self.forecaster_id = forecaster_id
        self.pit = bool(point_in_time)
        if window is not None:
            self.window = window
        if refit_every is not None:
            self.refit_every = refit_every
        self.calls: list[dict[str, Any]] = []

    def forecast(self, window, horizon: int, *, refit: bool) -> ForecastResult:
        self.calls.append({"origin_index": window.origin_index, "start_index": window.start_index,
                           "n": window.n, "refit": bool(refit),
                           "last_date": None if window.dates is None else window.dates[-1],
                           "returns_last": None if window.returns is None else float(window.returns[-1])})
        origin = window.origin_date if window.origin_date is not None else window.origin_index
        return ForecastResult(origin=origin, horizons=np.arange(1, horizon + 1), variance=np.full(horizon, self.v),
                              method="analytic", model_id=self.forecaster_id,
                              measure="P-forecast:" + self.forecaster_id, n_obs=window.n,
                              point_in_time=self.pit, lookahead=None, params={"v": self.v})


class RaisingForecaster(ConstantForecaster):
    """Raises RuntimeError("boom") at origin index ``at``."""

    def __init__(self, at: int, forecaster_id: str = "raiser"):
        super().__init__(1e-4, forecaster_id)
        self.at = int(at)

    def forecast(self, window, horizon: int, *, refit: bool) -> ForecastResult:
        if window.origin_index == self.at:
            raise RuntimeError("boom")
        return super().forecast(window, horizon, refit=refit)


class OracleGarch11:
    """True-parameter GARCH(1,1) forecaster from the G0-eval oracle (no fitting; ignores ``refit``)."""

    def __init__(self, omega: float = 1e-6, alpha: float = 0.08, beta: float = 0.90,
                 forecaster_id: str = "garch"):
        self.omega, self.alpha, self.beta = float(omega), float(alpha), float(beta)
        self.forecaster_id = forecaster_id

    def forecast(self, window, horizon: int, *, refit: bool) -> ForecastResult:
        r = window.require_returns(who=self.forecaster_id)
        s2 = O.garch11_filter(r, self.omega, self.alpha, self.beta)
        nxt = self.omega + self.alpha * r[-1] ** 2 + self.beta * s2[-1]
        v = O.garch11_path(horizon, self.omega, self.alpha, self.beta, nxt)
        origin = window.origin_date if window.origin_date is not None else window.origin_index
        return ForecastResult(origin=origin, horizons=np.arange(1, horizon + 1), variance=v, method="analytic",
                              model_id="garch11-oracle", measure="P-forecast:garch11-oracle", n_obs=window.n,
                              point_in_time=True, lookahead=None,
                              params={"omega": self.omega, "alpha[1]": self.alpha, "beta[1]": self.beta})


class OracleEwma:
    """EWMA(lambda) forecaster from the G0-eval oracle: flat sigma^2_{t+1}."""

    def __init__(self, lam: float = 0.94, forecaster_id: str = "ewma"):
        self.lam = float(lam)
        self.forecaster_id = forecaster_id

    def forecast(self, window, horizon: int, *, refit: bool) -> ForecastResult:
        r = window.require_returns(who=self.forecaster_id)
        s2 = O.ewma_filter(r, self.lam)
        nxt = self.lam * s2[-1] + (1.0 - self.lam) * r[-1] ** 2
        origin = window.origin_date if window.origin_date is not None else window.origin_index
        return ForecastResult(origin=origin, horizons=np.arange(1, horizon + 1), variance=np.full(horizon, nxt),
                              method="analytic", model_id="ewma-oracle", measure="P-forecast:ewma-oracle",
                              n_obs=window.n, point_in_time=True, lookahead=None, params={"lam": self.lam})


def garch_returns(n: int, seed: Any = (2026, 77), burn: int = 200) -> np.ndarray:
    """Seeded GARCH(1,1) (1e-6, .08, .90) decimal returns from the oracle simulator."""
    r, _ = O.simulate_garch11(1e-6, 0.08, 0.90, n, np.random.default_rng(list(seed)), burn=burn)
    return r
