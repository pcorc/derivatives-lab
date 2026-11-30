"""Greek-P&L identification regressions R1-R6, multiple testing and Bonferroni power (Track A).

Purpose [M]
    Given observation pairs (``attribution.panel.build_pairs``) decide, horizon by horizon and bucket by
    bucket, whether the Taylor Greek loadings are identified (spec §3.7, catalog GV.C10), and test the
    shadow-gamma hypothesis (spec §3.6, R6). Every estimator is labelled: R2 / R3 / R5 are approximations of
    S6, whose estimators are unknown (U4).

Regressions (spec §3.7; OLS, HAC, VIF, condition numbers and partial R^2 only through
``dlab.econometrics.regression``, imported inside the functions, ID1)
    R1  per horizon: dV = b_D (delta dS) + b_G (1/2 gamma dS^2) + b_v (vega dsigma) + b_T (theta dt) + e
        (no intercept); ``include_higher_order`` adds speed dS^3/6, charm dS dt and 1/2 color dS^2 dt
        (their coefficients are not 1: documentation only). The vega column is dropped, and recorded in
        ``dropped_columns``, when sd(dsigma) <= 1e-12 max(1, sd(dS/S0)) (ID4, ERRATA GV-12: a constant-sigma
        world makes the design rank-deficient).
    R2  per horizon and bucket B (moneyness x maturity): through-origin OLS of
        resid = dV - delta dS - vega dsigma - theta dt on x = 1/2 dS^2 -> gamma_hat_B with its SE;
        gamma_bs_B = bucket mean of the pair gammas; Corr_B(gamma_hat, gamma_bs) over the fitted buckets.
        Corrected spec math (review finding R4-IG-01; ERRATA GV-35): spec §3.7 writes
        resid = y - vega dsigma - theta dt with the FINANCED y = dV - delta dS - r0 (V0 - delta S0) dt, but the
        BSM theta already holds the carry, theta = r V - b S delta - 1/2 sigma^2 S^2 gamma (ERRATA GP-03), so
        the spec residual counts the financing twice (resid ~ 1/2 gamma dS^2 - r0 (V0 - delta S0) dt) and
        biases gamma_hat by about -(2/3) r (V - delta S)/(sigma^2 S^2) whatever the horizon (BS world, r .05:
        median gamma_hat/gamma_bs - 1 = +0.117 and 18 of 24 spurious rejections; the unfinanced residual
        gives the r = 0 behaviour). Identical to the spec form when r0 = 0. R5 deciles and R6 use the same
        residual.
    R3  per horizon: y/V0 = c0 + c1 (dS/S0)^2 + c2 dsigma + e; partial R^2 of each regressor (c2 dropped
        when dsigma has zero variance, ID4 rule). Pairs with V0 <= 0 (a floored or zero quote) or a
        non-finite y/V0 are excluded and counted in ``n_excluded_zero_V`` (``nobs`` = pairs fitted); none
        left -> NaN coefficients with status "too_few_pairs", never a RuntimeWarning.
    R4  per horizon: Corr(dS, dsigma) and Corr(1/2 gamma dS^2, vega dsigma) ("not_applicable" when dsigma has
        zero variance; never a silent NaN), VIF of the R1 design (flag > 5; perfect collinearity -> inf and a
        flag), condition numbers (Belsley and raw).
    R5  per horizon: exposure ratio X_i = vega_i sd^(dsigma) / (1/2 gamma_i S0_i^2 var^(dS/S0)) with
        sd^ / var^ TRAILING: the last ``R5_WINDOW`` pairs of the horizon whose end ts1 <= ts0_i (point in time;
        a fixed-shape slice per distinct start, ID-G2; NaN before a full window); deciles of the finite X (cut
        points cross-sectional) and Corr_B(gamma_hat, gamma_bs) per decile.
    R6  R2 with the shadow gamma Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga (``greeks.shadow``;
        ERRATA GV-05): corr_shadow = Corr_B(gamma_hat, mean Gamma_sh), improved = corr_shadow > corr_bs. The
        acceptance in the deterministic linear world is on correlations and relative bands, never z-bands
        (the higher-order remainder bias dominates the SE, ID5).

Multiple testing (ID6)
    Tests: per (horizon, bucket) of R2, H0: gamma_hat_B = gamma_bs_B (the BS gamma is what the hedged P&L
    loads on); for a planted fixture per (bucket, regressor), H0: loading = 0. Two-sided p from the fit's
    reference law (t(n - k) for cov="classical", N(0, 1) otherwise). ``adjust_pvalues``: Bonferroni
    (p <= alpha/m; adjusted min(1, m p)), Holm (step-down; adjusted cumulative max of (m - i + 1) p_(i)), BH
    (step-up at q = alpha; adjusted reverse cumulative min of m p_(i)/i); z_B(m, alpha) = Phi^-1(1 -
    alpha/(2m)). ``bonferroni_power(delta, m, alpha) = Phi(delta - z_B) + Phi(-delta - z_B)`` (R1 shapes).

Spot-vol beta for R6 (ID5)
    A float (label "P", ``beta_source="float"``), a ``greeks.shadow.SpotVolBeta`` (its latest value, "P"), or
    a ``vol.surface.SkewBeta``-shaped object (duck-typed: ``.rule`` non-blank str, ``.beta`` one real number,
    ``.measures["beta"]`` exactly the one label "Q-model:smile_dynamics:<rule>"): passed to ``shadow_greeks``
    as ``float(beta)``, then the beta label and the shadow fields are relabelled with that label,
    ``beta_source="skew"``, ``rule`` recorded. Anything else (no ``.rule`` / ``.measures["beta"]``, a blank
    rule, several labels, a "P" or other-rule label) raises naming spot_vol_beta, as does a missing beta when
    "R6" is requested. The resolver is shared with the shadow surfaces (``greeks.surfaces``, GR2).

Labels (ID8, contract §0.5)
    ``IdentificationReport.measures``: r1, r2, r3, r5, r6, testing -> ("Q", "P") (Q Greeks loaded on P
    moves); r4 (design diagnostics) -> ("P",); beta -> ("P",) or the SkewBeta label, r6 -> ("Q", that label)
    with a SkewBeta. A planted fixture (a synthetic regression) is ("P",) throughout.

Units
    Loadings dimensionless (1 = the Greek term explains its share exactly); gamma_hat per (unit of spot)^2;
    SEs in the estimate's unit; correlations, p-values, partial R^2, VIF dimensionless.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.6, §3.7 R1-R6, §6 A5-A7, §7.3 U4, §9.1; catalog GV.C08
    (R6), GV.C09, GV.C10; Phase 8 interface contract §0.3 ID1, ID4-ID8, §7.1, §7.2 (ID-G2 ... ID-G8, ID-G10);
    ERRATA GP-03, GV-05, GV-12, GV-14, GV-30, GV-35; review findings R4-IG-01 (R2 residual), R4-IG-02 (R3 zero
    prices), R4-IG-03 (shared SkewBeta rule). Tag [M] (regressions), [R-exact] (Bonferroni / BH arithmetic).

Limitations
    * HAC on a stacked panel: the pairs are ordered by (contract, ts0), so the Newey-West lags (at least
      overlap - 1) capture within-contract overlap; cross-contract dependence is not modelled (use
      cov="cluster": clusters by ts0).
    * R2 / R3 / R5 are approximations of S6 (estimator unknown, U4); R5's decile cut points are
      cross-sectional (the X inputs are trailing).
    * R6 uses one beta per call and the linear-in-dS/S0 shadow gamma (GV-05).
    * The pair field y (``build_pairs``) is contract-literal, y = dV - delta dS - r0 (V0 - delta S0) dt: it
      leaves out the short stock's dividend (the fully financed hedge is dV - delta dS - (r0 V0 - b0 delta
      S0) dt), so R3's y/V0 carries a pair-dependent offset +q delta S0 dt / V0 when q != 0 (only its mean
      goes into R3's intercept). R2 / R5 / R6 no longer use y (unfinanced residual, R4-IG-01).
    * Heston-world results are reported as found, never asserted (ID7).
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import special

from .._util.arrays import all_scalar, as_real_array, to_output
from ..core.result import validate_measure
from .panel import PairSet, _freeze

__all__ = [
    "MULTIPLE_TESTING", "REGRESSIONS", "COV_TYPES", "S6_LABELS", "R5_WINDOW", "VIF_THRESHOLD",
    "adjust_pvalues", "bonferroni_power", "z_bonferroni", "IdentificationReport", "identify",
]

MULTIPLE_TESTING = ("bonferroni", "holm", "bh")
REGRESSIONS = ("R1", "R2", "R3", "R4", "R5", "R6")
COV_TYPES = ("classical", "HC0", "HC1", "HAC", "cluster")
#: trailing window (pairs) of the R5 sd / var estimates
R5_WINDOW = 250
VIF_THRESHOLD = 5.0
NOT_APPLICABLE = "not_applicable"
_S6 = "approximation of S6; estimator unknown (U4)"
S6_LABELS = MappingProxyType({
    "R1": "established Greek-loading regression (spec §3.7)",
    "R2": f"bucket empirical gamma: {_S6}",
    "R3": f"model-free regression: {_S6} (exact normalization unknown)",
    "R4": "established collinearity diagnostics",
    "R5": f"exposure-ratio deciles: proposed definition; {_S6}",
    "R6": "shadow-gamma test: our hypothesis (spec §3.6; ERRATA GV-05)",
})
_R1_COLUMNS = ("delta", "gamma", "vega", "theta")
_R1_HIGHER = ("speed", "charm", "color")


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_)) or (isinstance(x, np.ndarray) and x.dtype == np.bool_)


def _alpha(alpha: Any) -> float:
    if _is_bool(alpha) or not isinstance(alpha, (int, float, np.integer, np.floating)):
        raise ValueError(f"alpha must be a number in (0, 1), got {_short(alpha)}")
    a = float(alpha)
    if not (0.0 < a < 1.0):
        raise ValueError(f"alpha must lie in (0, 1), got {a!r}")
    return a


def _count(m: Any, name: str = "m") -> int:
    if _is_bool(m) or not isinstance(m, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= 1, got {_short(m)}")
    if int(m) < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {int(m)}")
    return int(m)


def z_bonferroni(m: Any, alpha: Any = 0.05) -> float:
    """Two-sided Bonferroni critical value z_B(m, alpha) = Phi^-1(1 - alpha/(2m))."""
    return float(-special.ndtri(_alpha(alpha) / (2.0 * _count(m))))


# --------------------------------------------------------------------------------------------- #
# multiple testing and power
# --------------------------------------------------------------------------------------------- #
def adjust_pvalues(p, *, method="bonferroni", alpha=0.05) -> Mapping[str, Any]:
    """Multiple-testing adjustment of the 1-D p-values ``p`` (module docstring, ID6).

    Returns a read-only mapping: method, m, alpha, z_B (= z_bonferroni(m, alpha)), raw (p), adjusted
    (input order), reject (bool, input order), n_reject. ``method`` in ``MULTIPLE_TESTING``; p must be a
    non-empty 1-D array in [0, 1] (NaN, inf, bools raise naming p)."""
    if method not in MULTIPLE_TESTING:
        raise ValueError(f"method must be one of {MULTIPLE_TESTING}, got {_short(method)}")
    a = _alpha(alpha)
    if _is_bool(p) or isinstance(p, (str, bytes)):
        raise ValueError(f"p must be a 1-D array of p-values, got {_short(p)}")
    pv = np.array(as_real_array(p, "p"), dtype=np.float64)
    if pv.ndim != 1 or pv.size < 1:
        raise ValueError(f"p must be a non-empty 1-D array, got shape {pv.shape}")
    if not np.all(np.isfinite(pv)) or np.any((pv < 0.0) | (pv > 1.0)):
        raise ValueError("p must hold finite p-values in [0, 1]")
    m = pv.size
    order = np.argsort(pv, kind="stable")
    ps = pv[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    adj_sorted: np.ndarray
    if method == "bonferroni":
        adj = np.minimum(1.0, m * pv)
        reject = pv <= a / m
    elif method == "holm":
        adj_sorted = np.minimum(1.0, np.maximum.accumulate((m - ranks + 1.0) * ps))
        ok = ps <= a / (m - ranks + 1.0)
        n_rej = m if ok.all() else int(np.argmin(ok))
        rej_sorted = np.zeros(m, dtype=bool)
        rej_sorted[:n_rej] = True
        adj = np.empty(m)
        adj[order] = adj_sorted
        reject = np.empty(m, dtype=bool)
        reject[order] = rej_sorted
    else:
        adj_sorted = np.minimum(1.0, np.minimum.accumulate((m * ps / ranks)[::-1])[::-1])
        below = np.flatnonzero(ps <= a * ranks / m)
        kmax = int(below[-1]) + 1 if below.size else 0
        rej_sorted = np.zeros(m, dtype=bool)
        rej_sorted[:kmax] = True
        adj = np.empty(m)
        adj[order] = adj_sorted
        reject = np.empty(m, dtype=bool)
        reject[order] = rej_sorted
    adj = np.array(adj, dtype=np.float64)
    reject = np.array(reject, dtype=bool)
    for arr in (pv, adj, reject):
        arr.setflags(write=False)
    return MappingProxyType({"method": method, "m": int(m), "alpha": a, "z_B": z_bonferroni(m, a), "raw": pv,
                             "adjusted": adj, "reject": reject, "n_reject": int(reject.sum())})


def bonferroni_power(delta, m, alpha=0.05):
    """Power of one two-sided Bonferroni test at standardized effect delta = beta/SE:
    Phi(delta - z_B) + Phi(-delta - z_B), z_B = z_bonferroni(m, alpha). R1 shapes (0-d input -> Python
    float); bools and +/-inf raise naming delta; NaN propagates."""
    if _is_bool(delta) or isinstance(delta, (str, bytes)):
        raise ValueError(f"delta must be real-numeric, got {_short(delta)}")
    d = as_real_array(delta, "delta")
    if np.isinf(d).any():
        raise ValueError("delta must be finite or NaN, got +/-inf")
    zb = z_bonferroni(m, alpha)
    out = special.ndtr(d - zb) + special.ndtr(-d - zb)
    return to_output(np.asarray(out, dtype=np.float64), all_scalar(delta))


# --------------------------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------------------------- #
_REPORT_UNITS = MappingProxyType({
    "r1": "loadings dimensionless (1 = the Greek term explains its share); se, same unit; r2 dimensionless",
    "r2": "gamma_hat, gamma_bs per (unit of spot)^2; se same; z, p-values, corr dimensionless; n counts",
    "r3": "coefficients in units of y/V0 per regressor unit; partial R^2 dimensionless",
    "r4": "correlations, VIF, condition numbers dimensionless",
    "r5": "exposure ratio dimensionless; decile correlations dimensionless; counts",
    "r6": "gamma per (unit of spot)^2; correlations dimensionless; beta absolute vol per unit simple return",
    "testing": "p-values and z_B dimensionless; counts",
    "beta": "absolute vol (decimal) per unit simple return",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class IdentificationReport:
    """R1-R6 results, multiple testing and labels (module docstring).

    ``r1``..``r6``: read-only mappings horizon -> result mapping (a regression not requested or not
    applicable to the pair kind holds {"status": "not_requested" | "not_applicable"}); ``testing``: the
    ``adjust_pvalues`` mapping plus ``tests`` ((horizon, bucket[, regressor]) per test) and the null used;
    ``labels``: the S6 approximation labels; ``beta`` (float or None), ``beta_source``, ``rule``;
    ``horizons``, ``kind``, ``cov``; ``measures`` (mixed, ID8), ``units``, ``diagnostics``. eq=False;
    outside R1. ``to_record()`` gives a JSON-serializable summary row (NaN -> None).
    """

    horizons: tuple[str, ...]
    kind: str
    cov: str
    r1: Mapping[str, Any]
    r2: Mapping[str, Any]
    r3: Mapping[str, Any]
    r4: Mapping[str, Any]
    r5: Mapping[str, Any]
    r6: Mapping[str, Any]
    testing: Mapping[str, Any]
    labels: Mapping[str, str]
    beta: float | None
    beta_source: str | None
    rule: str | None
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _REPORT_UNITS)
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "horizons", tuple(self.horizons))
        for name in ("r1", "r2", "r3", "r4", "r5", "r6", "testing", "labels", "units", "diagnostics"):
            put(self, name, _freeze(dict(getattr(self, name))))
        if self.beta is not None:
            put(self, "beta", float(self.beta))
        known = {"r1", "r2", "r3", "r4", "r5", "r6", "testing", "beta"}
        meas = {}
        for k, v in dict(self.measures).items():
            if k not in known:
                raise ValueError(f"IdentificationReport.measures key {k!r} names no field")
            labels = (v,) if isinstance(v, str) else tuple(v)
            if not labels:
                raise ValueError(f"IdentificationReport.measures[{k!r}] is empty")
            meas[k] = tuple(validate_measure(x) for x in labels)
        put(self, "measures", MappingProxyType(meas))

    def to_record(self) -> dict[str, Any]:
        """A JSON-serializable summary (one persistence row): per horizon the R1 loadings, R2 / R6
        correlations, R4 flags, the testing summary, labels and measures (lists; NaN -> None)."""
        def clean(x: Any) -> Any:
            if isinstance(x, Mapping):
                return {str(k): clean(v) for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [clean(v) for v in x]
            if isinstance(x, np.ndarray):
                return clean(x.tolist())
            if isinstance(x, (np.bool_, bool)):
                return bool(x)
            if isinstance(x, (np.integer, int)):
                return int(x)
            if isinstance(x, (np.floating, float)):
                return float(x) if math.isfinite(float(x)) else None
            if isinstance(x, np.datetime64):
                return str(x)
            return x if isinstance(x, (str, type(None))) else str(x)

        per_h = {}
        for h in self.horizons:
            r1, r2, r4, r6 = (getattr(self, f).get(h, {}) for f in ("r1", "r2", "r4", "r6"))
            per_h[h] = {"r1_loadings": r1.get("loadings"), "r1_columns": r1.get("columns"),
                        "r1_dropped": r1.get("dropped_columns"), "r1_status": r1.get("status"),
                        "r2_corr_bs": r2.get("corr_bs"), "r2_status": r2.get("status"),
                        "r4_corr_dS_dsigma": r4.get("corr_dS_dsigma"), "r4_vif_flags": r4.get("vif_flags"),
                        "r6_corr_shadow": r6.get("corr_shadow"), "r6_improved": r6.get("improved")}
        rec = {"kind": self.kind, "cov": self.cov, "horizons": list(self.horizons), "per_horizon": per_h,
               "testing": {k: self.testing.get(k) for k in ("method", "m", "alpha", "z_B", "n_reject", "null")},
               "beta": self.beta, "beta_source": self.beta_source, "rule": self.rule,
               "labels": dict(self.labels), "measures": {k: list(v) for k, v in self.measures.items()}}
        out = clean(rec)
        json.dumps(out)
        return out


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _econ():
    from ..econometrics import regression

    return regression


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation by centred sums; NaN when fewer than 3 points or a zero spread."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3:
        return float("nan")
    da, db = a - a.mean(), b - b.mean()
    den = math.sqrt(float(np.sum(da * da)) * float(np.sum(db * db)))
    return float(np.sum(da * db) / den) if den > 0.0 else float("nan")


def _zero_var(dsig: np.ndarray, dS: np.ndarray, S0: np.ndarray) -> bool:
    """ID4: dsigma has zero variance when sd(dsigma) <= 1e-12 max(1, sd(dS/S0))."""
    if dsig.size < 2:
        return True
    return bool(np.std(dsig) <= 1e-12 * max(1.0, float(np.std(dS / S0))))


def _fit(regression, y, X, *, cov, overlap, groups, names):
    """``econometrics.ols`` with the covariance options of ``cov``; None + reason on a numerical failure."""
    n = int(np.asarray(y).shape[0])
    kw: dict[str, Any] = {"cov": cov, "names": names}
    if cov == "HAC":
        kw["overlap"] = int(max(1, min(overlap, n - 1)))
    elif cov == "cluster":
        kw["groups"] = groups
    try:
        return regression.ols(y, X, **kw), None
    except ValueError as exc:
        return None, str(exc)


def _pvalue(stat: float, fit) -> float:
    if not math.isfinite(stat):
        return float("nan")
    if fit.pvalue_dist == "t":
        return float(2.0 * special.stdtr(fit.df_resid, -abs(stat)))
    return float(2.0 * special.ndtr(-abs(stat)))


def _resolve_beta(spot_vol_beta):
    """(value passed to shadow_greeks, float beta, label, source, rule).

    One rule with the shadow surfaces (GR2 / ID5; R4-IG-03): everything but a ``SpotVolBeta`` (passed to
    ``shadow_greeks`` as the object) is resolved by ``greeks.surfaces._shadow_beta``."""
    from ..greeks.shadow import SpotVolBeta
    from ..greeks.surfaces import _shadow_beta

    if isinstance(spot_vol_beta, SpotVolBeta):
        if not math.isfinite(spot_vol_beta.latest):
            raise ValueError("spot_vol_beta: the SpotVolBeta holds no finite estimate (latest is NaN)")
        return spot_vol_beta, float(spot_vol_beta.latest), "P", "spot_vol_beta", None
    b, lab, source, rule, _prov = _shadow_beta(spot_vol_beta)
    return b, b, lab, source, rule


# --------------------------------------------------------------------------------------------- #
# per-regression routines
# --------------------------------------------------------------------------------------------- #
def _r1(reg, p, *, cov, overlap, include_higher_order):
    dsig_zero = _zero_var(p["dsigma"], p["dS"], p["S0"])
    cols = {"delta": p["delta"] * p["dS"], "gamma": 0.5 * p["gamma"] * p["dS"] ** 2,
            "vega": p["vega"] * p["dsigma"], "theta": p["theta"] * p["dt"]}
    if include_higher_order:
        cols.update({"speed": p["speed"] * p["dS"] ** 3 / 6.0, "charm": p["charm"] * p["dS"] * p["dt"],
                     "color": 0.5 * p["color"] * p["dS"] ** 2 * p["dt"]})
    dropped = ("vega",) if dsig_zero else ()
    names = tuple(c for c in cols if c not in dropped)
    X = np.column_stack([cols[c] for c in names]) if p["dV"].size else np.zeros((0, len(names)))
    out: dict[str, Any] = {"columns": names, "dropped_columns": dropped, "nobs": int(p["dV"].size),
                           "vega_drop_rule": "sd(dsigma) <= 1e-12 max(1, sd(dS/S0)) (ID4)"}
    nan = np.full(len(names), np.nan)
    if p["dV"].size <= len(names):
        out.update(status="too_few_pairs", loadings=nan, se=nan, pvalues=nan, r2=float("nan"))
        return out, X, names, dsig_zero
    fit, err = _fit(reg, p["dV"], X, cov=cov, overlap=overlap, groups=p["ts0"].astype(np.int64), names=names)
    if fit is None:
        out.update(status="rank_deficient", reason=err, loadings=nan, se=nan, pvalues=nan, r2=float("nan"))
    else:
        out.update(status="ok", loadings=np.asarray(fit.params), se=np.asarray(fit.bse),
                   pvalues=np.asarray(fit.pvalues), r2=float(fit.r2), cov_type=fit.cov_type, lags=fit.lags)
    return out, X, names, dsig_zero


def _bucket_fits(reg, p, idx_by_bucket, *, cov, overlap, gamma_field="gamma"):
    """R2 per bucket over the pair subsets ``idx_by_bucket`` (list of (bucket, indices))."""
    # unfinanced residual: theta already carries r V - b S delta (GP-03), so the spec's financed y would count
    # the hedge financing twice (R4-IG-01; module docstring R2)
    resid = p["dV"] - p["delta"] * p["dS"] - p["vega"] * p["dsigma"] - p["theta"] * p["dt"]
    x = 0.5 * p["dS"] ** 2
    rows = []
    for b, idx in idx_by_bucket:
        n = int(idx.size)
        g_bs = float(np.mean(p[gamma_field][idx])) if n else float("nan")
        rec = {"bucket": b, "n": n, "gamma_bs": g_bs, "gamma_hat": float("nan"), "se": float("nan"),
               "z": float("nan"), "pvalue": float("nan"), "status": "ok"}
        if n < 2:
            rec["status"] = "too_few_pairs"
            rows.append(rec)
            continue
        fit, err = _fit(reg, resid[idx], x[idx], cov=cov, overlap=overlap,
                        groups=p["ts0"][idx].astype(np.int64), names=("half_dS2",))
        if fit is None:
            rec["status"] = "failed"
            rec["reason"] = err
            rows.append(rec)
            continue
        gh, se = float(fit.params[0]), float(fit.bse[0])
        z = (gh - g_bs) / se if se > 0.0 else float("nan")
        rec.update(gamma_hat=gh, se=se, z=z, pvalue=_pvalue(z, fit), df=int(fit.df_resid),
                   pvalue_dist=fit.pvalue_dist)
        rows.append(rec)
    return rows


def _r2(reg, p, bucket_ids, *, cov, overlap):
    groups = [(b, np.flatnonzero(p["bucket"] == b)) for b in bucket_ids]
    groups = [(b, idx) for b, idx in groups if idx.size]
    rows = _bucket_fits(reg, p, groups, cov=cov, overlap=overlap)
    buckets = np.array([r["bucket"] for r in rows], dtype=np.int64)
    gh = np.array([r["gamma_hat"] for r in rows])
    gbs = np.array([r["gamma_bs"] for r in rows])
    ok = np.isfinite(gh)
    out = {"buckets": buckets, "n": np.array([r["n"] for r in rows], dtype=np.int64), "gamma_hat": gh,
           "se": np.array([r["se"] for r in rows]), "gamma_bs": gbs, "z": np.array([r["z"] for r in rows]),
           "pvalues": np.array([r["pvalue"] for r in rows]),
           "bucket_status": tuple(r["status"] for r in rows),
           "corr_bs": _corr(gh[ok], gbs[ok]), "n_fitted": int(ok.sum()),
           "null": "H0: gamma_hat_B = gamma_bs_B", "status": "ok" if ok.sum() >= 3 else "too_few_buckets"}
    return out, groups


def _r3(reg, p, *, cov, overlap):
    # y/V0 is undefined for a zero (floored or quoted-at-zero) price: such pairs are excluded and counted
    # (R4-IG-02), never divided (no RuntimeWarning, contract §0.5)
    keep = p["V0"] > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        y_all = np.where(keep, p["y"] / np.where(keep, p["V0"], 1.0), np.nan)
    keep &= np.isfinite(y_all)
    n_excl = int(np.count_nonzero(~keep))
    y = y_all[keep]
    dS, S0, dsig = p["dS"][keep], p["S0"][keep], p["dsigma"][keep]
    cols = {"dS2": (dS / S0) ** 2, "dsigma": dsig}
    dropped = ("dsigma",) if _zero_var(dsig, dS, S0) else ()
    names = tuple(c for c in cols if c not in dropped)
    out: dict[str, Any] = {"columns": ("const",) + names, "dropped_columns": dropped,
                           "label": S6_LABELS["R3"], "nobs": int(y.size), "n_excluded_zero_V": n_excl,
                           "exclusion_rule": "pairs with V0 <= 0 or non-finite y/V0 are excluded (counted)"}
    if y.size <= len(names) + 1:
        out.update(status="too_few_pairs", coefficients=np.full(len(names) + 1, np.nan), partial_r2=np.full(len(names) + 1, np.nan))
        return out
    X = np.column_stack([cols[c] for c in names])
    kw: dict[str, Any] = {"cov": cov, "names": names, "add_constant": True}
    if cov == "HAC":
        kw["overlap"] = int(max(1, min(overlap, y.size - 1)))
    elif cov == "cluster":
        kw["groups"] = p["ts0"][keep].astype(np.int64)
    try:
        fit = reg.ols(y, X, **kw)
    except ValueError as exc:
        out.update(status="rank_deficient", reason=str(exc), coefficients=np.full(len(names) + 1, np.nan),
                   partial_r2=np.full(len(names) + 1, np.nan))
        return out
    out.update(status="ok", coefficients=np.asarray(fit.params), se=np.asarray(fit.bse),
               partial_r2=np.asarray(reg.partial_r2(fit)), r2=float(fit.r2))
    return out


def _r4(reg, p, X, names, dsig_zero):
    out: dict[str, Any] = {}
    if dsig_zero:
        out["corr_dS_dsigma"] = NOT_APPLICABLE
        out["corr_gamma_vega"] = NOT_APPLICABLE
        out["corr_note"] = "dsigma has zero variance (ID4 rule): both correlations are not applicable"
    else:
        out["corr_dS_dsigma"] = _corr(p["dS"], p["dsigma"])
        out["corr_gamma_vega"] = _corr(0.5 * p["gamma"] * p["dS"] ** 2, p["vega"] * p["dsigma"])
    out["vif_columns"] = names
    if X.shape[0] < X.shape[1] + 2:
        out.update(vif=np.full(len(names), np.nan), vif_flags=(), vif_status="too_few_pairs",
                   cond={"belsley": float("nan"), "raw": float("nan")})
        return out
    try:
        v = np.asarray(reg.vif(X, names=names), dtype=np.float64)
        # vif skips a constant non-zero column (an intercept): map back to the design's columns
        const = np.all(X == X[0], axis=0) & (X[0] != 0.0)
        full = np.full(len(names), np.nan)
        full[~const] = v
        out["vif"] = full
        out["vif_status"] = "ok"
    except ValueError as exc:
        out["vif"] = np.full(len(names), np.inf)
        out["vif_status"] = "perfect_collinearity"
        out["vif_reason"] = str(exc)
    flags = tuple(nm for nm, val in zip(names, out["vif"]) if not (val <= VIF_THRESHOLD) and not np.isnan(val))
    out["vif_flags"] = flags
    out["vif_threshold"] = VIF_THRESHOLD
    out["cond"] = dict(reg.condition_number(X))
    return out


def _r5(reg, p, bucket_ids, *, cov, overlap):
    n = p["y"].size
    out: dict[str, Any] = {"window": R5_WINDOW, "label": S6_LABELS["R5"],
                           "estimates": "trailing: the last window pairs with ts1 <= ts0 (point in time)"}
    if _zero_var(p["dsigma"], p["dS"], p["S0"]):
        out.update(status=NOT_APPLICABLE, exposure_ratio=np.full(n, np.nan),
                   reason="dsigma has zero variance (ID4 rule): the exposure ratio is identically 0")
        return out
    ts1 = p["ts1"].astype(np.int64)
    ts0 = p["ts0"].astype(np.int64)
    o1 = np.argsort(ts1, kind="stable")
    ts1s = ts1[o1]
    dsig_s = p["dsigma"][o1]
    ret_s = (p["dS"] / p["S0"])[o1]
    k = np.searchsorted(ts1s, ts0, side="right")
    sd = np.full(n, np.nan)
    var = np.full(n, np.nan)
    W = R5_WINDOW
    for kk in np.unique(k):
        if kk < W:
            continue
        sl = slice(int(kk) - W, int(kk))                     # fixed-shape trailing slice
        rows = k == kk
        sd[rows] = np.std(dsig_s[sl], ddof=1)
        var[rows] = np.var(ret_s[sl], ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        X = p["vega"] * sd / (0.5 * p["gamma"] * p["S0"] ** 2 * var)
    fin = np.isfinite(X)
    out["exposure_ratio"] = X
    out["n_finite"] = int(fin.sum())
    if fin.sum() < 10:
        out.update(status="insufficient_history", decile_corr=np.full(10, np.nan),
                   decile_n=np.zeros(10, dtype=np.int64))
        return out
    cuts = np.quantile(X[fin], np.linspace(0.1, 0.9, 9))
    dec = np.full(n, -1, dtype=np.int64)
    dec[fin] = np.searchsorted(cuts, X[fin], side="right")
    corr = np.full(10, np.nan)
    cnt = np.zeros(10, dtype=np.int64)
    for d in range(10):
        sub = dec == d
        cnt[d] = int(sub.sum())
        groups = [(b, np.flatnonzero(sub & (p["bucket"] == b))) for b in bucket_ids]
        groups = [(b, idx) for b, idx in groups if idx.size >= 2]
        if len(groups) < 3:
            continue
        rows = _bucket_fits(reg, p, groups, cov=cov, overlap=overlap)
        gh = np.array([r["gamma_hat"] for r in rows])
        gb = np.array([r["gamma_bs"] for r in rows])
        ok = np.isfinite(gh)
        corr[d] = _corr(gh[ok], gb[ok])
    out.update(status="ok", decile=dec, cuts=cuts, decile_corr=corr, decile_n=cnt)
    return out


def _r6(p, groups, r2, beta_in, beta_label):
    from ..core.result import GreekVector
    from ..greeks.shadow import shadow_greeks

    gv = GreekVector(delta=p["delta"], gamma=p["gamma"], vega=p["vega"], vanna=p["vanna"], volga=p["volga"],
                     vega_kind="sigma")
    if p["y"].size == 0:
        return {"status": "no_pairs", "corr_bs": float("nan"), "corr_shadow": float("nan"), "improved": False}
    sh = shadow_greeks(gv, spot=p["S0"], beta=beta_in)
    g_sh = np.asarray(sh.gamma_shadow, dtype=np.float64).reshape(-1)
    gsh_b = np.array([float(np.mean(g_sh[idx])) for _, idx in groups])
    gh = np.asarray(r2["gamma_hat"])
    ok = np.isfinite(gh)
    cbs = r2["corr_bs"]
    csh = _corr(gh[ok], gsh_b[ok])
    return {"status": "ok" if ok.sum() >= 3 else "too_few_buckets", "buckets": r2["buckets"],
            "gamma_hat": gh, "gamma_bs": r2["gamma_bs"], "gamma_shadow": gsh_b, "corr_bs": cbs,
            "corr_shadow": csh, "improved": bool(math.isfinite(csh) and math.isfinite(cbs) and csh > cbs),
            "beta_label": beta_label, "shadow_rule": "Gamma + 2 (s/S) vanna + (s/S)^2 volga (GV-05)"}


def _planted(reg, p, bucket_ids, *, cov, overlap):
    x = np.asarray(p["x"])
    if x.ndim == 1:
        x = x[:, None]
    k = x.shape[1]
    names = tuple(f"x{j}" for j in range(k))
    est, se, pv, keys, status = [], [], [], [], []
    for b in bucket_ids:
        idx = np.flatnonzero(p["bucket"] == b)
        fit = err = None
        if idx.size > k:
            fit, err = _fit(reg, p["y"][idx], x[idx], cov=cov, overlap=overlap,
                            groups=np.arange(idx.size), names=names)
        for j in range(k):
            keys.append((int(b), j))
            if fit is None:
                est.append(float("nan"))
                se.append(float("nan"))
                pv.append(float("nan"))
                status.append("failed" if err else "too_few_pairs")
            else:
                est.append(float(fit.params[j]))
                se.append(float(fit.bse[j]))
                pv.append(float(fit.pvalues[j]))
                status.append("ok")
    return {"tests": tuple(keys), "loadings": np.array(est), "se": np.array(se), "pvalues": np.array(pv),
            "bucket_status": tuple(status), "null": "H0: loading = 0", "status": "ok"}


# --------------------------------------------------------------------------------------------- #
# identify
# --------------------------------------------------------------------------------------------- #
def identify(pairs, *, regressions=("R1", "R2", "R3", "R4", "R5", "R6"), cov="HAC", multiple_testing="bonferroni",
             alpha=0.05, spot_vol_beta=None, include_higher_order=False) -> IdentificationReport:
    """Run the requested identification regressions on ``pairs`` (module docstring).

    ``regressions``: a non-empty subset of ``REGRESSIONS``; ``cov``: one of ``COV_TYPES`` ("HAC": Newey-West
    with lag >= overlap - 1; "cluster": clusters by ts0); ``multiple_testing``: one of ``MULTIPLE_TESTING``
    over the R2 bucket tests of every horizon (planted fixtures: every bucket x regressor); ``alpha`` in
    (0, 1); ``spot_vol_beta``: required for "R6" on option pairs (float, SpotVolBeta or a SkewBeta with its
    rule; ValueError naming spot_vol_beta otherwise); ``include_higher_order``: add the speed / charm / color
    columns to R1. Returns an ``IdentificationReport``.
    """
    if not isinstance(pairs, PairSet):
        raise ValueError(f"pairs must be a PairSet (from build_pairs or planted_exposure_panel), got "
                         f"{type(pairs).__name__}")
    if isinstance(regressions, str) or not isinstance(regressions, Sequence) or not regressions:
        raise ValueError(f"regressions must be a non-empty tuple drawn from {REGRESSIONS}, got {_short(regressions)}")
    req = tuple(regressions)
    bad = [r for r in req if r not in REGRESSIONS]
    if bad or len(set(req)) != len(req):
        raise ValueError(f"regressions must be unique names from {REGRESSIONS}, got {req}")
    if cov not in COV_TYPES:
        raise ValueError(f"cov must be one of {COV_TYPES}, got {_short(cov)}")
    if multiple_testing not in MULTIPLE_TESTING:
        raise ValueError(f"multiple_testing must be one of {MULTIPLE_TESTING}, got {_short(multiple_testing)}")
    a = _alpha(alpha)
    if not isinstance(include_higher_order, (bool, np.bool_)):
        raise ValueError(f"include_higher_order must be True or False, got {_short(include_higher_order)}")
    reg = _econ()
    planted = pairs.kind == "planted"
    beta_in = beta = beta_label = source = rule = None
    if "R6" in req and not planted:
        if spot_vol_beta is None:
            raise ValueError("spot_vol_beta is required when 'R6' is requested (a float, a SpotVolBeta or a "
                             "SkewBeta with its rule)")
        beta_in, beta, beta_label, source, rule = _resolve_beta(spot_vol_beta)
    elif spot_vol_beta is not None and not planted:
        beta_in, beta, beta_label, source, rule = _resolve_beta(spot_vol_beta)

    bucket_ids = list(range(len(pairs.bucket_keys)))
    res: dict[str, dict[str, Any]] = {r: {} for r in ("r1", "r2", "r3", "r4", "r5", "r6")}
    tests: list[tuple] = []
    raw_p: list[float] = []
    for h in pairs.horizons:
        p = pairs.pairs[h]
        ov = pairs.overlap[h]
        if planted:
            pl = _planted(reg, p, bucket_ids, cov=cov, overlap=ov) if "R2" in req else {"status": "not_requested"}
            res["r2"][h] = pl
            for r in ("r1", "r3", "r4", "r5", "r6"):
                res[r][h] = {"status": NOT_APPLICABLE, "reason": "planted regression fixture (kind='planted')"}
            if "R2" in req:
                for key, pv in zip(pl["tests"], pl["pvalues"]):
                    tests.append((h,) + tuple(key))
                    raw_p.append(float(pv))
            continue
        need_r1 = any(r in req for r in ("R1", "R4"))
        r1 = X = names = None
        dsig_zero = _zero_var(p["dsigma"], p["dS"], p["S0"])
        if need_r1:
            r1, X, names, dsig_zero = _r1(reg, p, cov=cov, overlap=ov, include_higher_order=bool(include_higher_order))
        res["r1"][h] = r1 if "R1" in req else {"status": "not_requested"}
        groups = None
        r2 = None
        if any(r in req for r in ("R2", "R6")):
            r2, groups = _r2(reg, p, bucket_ids, cov=cov, overlap=ov)
        res["r2"][h] = r2 if "R2" in req else {"status": "not_requested"}
        res["r3"][h] = _r3(reg, p, cov=cov, overlap=ov) if "R3" in req else {"status": "not_requested"}
        res["r4"][h] = _r4(reg, p, X, names, dsig_zero) if "R4" in req else {"status": "not_requested"}
        res["r5"][h] = _r5(reg, p, bucket_ids, cov=cov, overlap=ov) if "R5" in req else {"status": "not_requested"}
        res["r6"][h] = (_r6(p, groups, r2, beta_in, beta_label) if "R6" in req else {"status": "not_requested"})
        if "R2" in req:
            for b, pv in zip(r2["buckets"], r2["pvalues"]):
                tests.append((h, int(b)))
                raw_p.append(float(pv))
    finite = [i for i, v in enumerate(raw_p) if math.isfinite(v)]
    if finite:
        adj = adjust_pvalues(np.array([raw_p[i] for i in finite]), method=multiple_testing, alpha=a)
        testing = dict(adj)
        testing["tests"] = tuple(tests[i] for i in finite)
        testing["n_untestable"] = len(raw_p) - len(finite)
    else:
        testing = {"method": multiple_testing, "m": 0, "alpha": a, "z_B": float("nan"), "raw": np.zeros(0),
                   "adjusted": np.zeros(0), "reject": np.zeros(0, dtype=bool), "n_reject": 0, "tests": (),
                   "n_untestable": len(raw_p)}
    testing["null"] = ("H0: loading = 0 per bucket and regressor" if planted
                       else "H0: gamma_hat_B = gamma_bs_B per horizon and bucket (R2)")
    testing["label"] = "multiple testing across buckets (ID6)"
    if planted:
        measures = {k: ("P",) for k in ("r1", "r2", "r3", "r4", "r5", "r6", "testing")}
    else:
        qp = ("Q", "P")
        measures = {"r1": qp, "r2": qp, "r3": qp, "r4": ("P",), "r5": qp, "testing": qp,
                    "r6": ("Q", beta_label) if beta_label is not None else qp}
        if beta_label is not None:
            measures["beta"] = (beta_label,)
    diag = {"regressions": req, "cov": cov, "overlap": dict(pairs.overlap), "clock": pairs.clock,
            "n_pairs": {h: pairs.n_pairs(h) for h in pairs.horizons}, "include_higher_order": bool(include_higher_order),
            "beta_source": source, "rule": rule,
            "heston_world_note": "Heston-world results are reported as found, never asserted (ID7)",
            "pairs_world": pairs.diagnostics.get("panel_world")}
    return IdentificationReport(horizons=pairs.horizons, kind=pairs.kind, cov=cov, r1=res["r1"], r2=res["r2"],
                                r3=res["r3"], r4=res["r4"], r5=res["r5"], r6=res["r6"], testing=testing,
                                labels=dict(S6_LABELS), beta=beta, beta_source=source, rule=rule,
                                measures=measures, diagnostics=diag)
