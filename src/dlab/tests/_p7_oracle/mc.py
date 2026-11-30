"""Independent golden oracle for the Monte Carlo delta / gamma control variates and the SE ladder
(Phase 7 contract §1.4, sub-gate G0-mc; unblocks B8 ``models.paths.hedge_cv_price`` / ``se_ladder``).

Purpose
    Every golden of contract §9.2 (CV-G1 … CV-G3) comes from this module (or from in-test scipy), never
    from ``dlab.models`` or ``dlab.greeks``. It is a plain numpy / scipy port of the reader script
    ``scratchpad/p7_design/box_volswap_cv/g_mccv.py`` (the per-path loop, the MS-05 table, the SE ladder),
    extended with the OLS standard errors of the regression betas (CV3; the critics' ``r3_mccv_beta.py``
    showed the beta goldens are themselves one MC estimate each), an optional hedge vol different from the
    simulation vol (the non-tautological unbiasedness check of §9.2) and an optional caller-supplied normal
    matrix (path-major, the ``simulate_paths`` layout) so a builder can compare per-path control variates
    on identical draws. Validated by ``tests/infra/test_p7_oracle_mc.py``.

Model and equations (w = +1 call, -1 put; b = r - q; continuous r, q; T in ACT/365F years)
    Paths        exact GBM log steps under Q on N equal dates t_i = i dt, dt = T/N:
                 S_{i+1} = S_i exp((b - sigma^2/2) dt + sigma sqrt(dt) Z_i), Z_i ~ N(0, 1).
    Greeks       Black-Scholes at (t_i, S_i) with the hedge vol s_h (default sigma), tau_i = T - t_i:
                 d1 = [ln(S/K) + (b + s_h^2/2) tau] / (s_h sqrt tau);
                 Delta = e^{-q tau} N(d1) (call), e^{-q tau}(N(d1) - 1) (put; bug #4);
                 Gamma = e^{-q tau} n(d1) / (S s_h sqrt tau).
    Controls     (time-T currency; E = 0 for any adapted Delta, Gamma; sigma is the simulation vol)
                 cv1 = sum_{i<N} Delta_i [S_{i+1} - S_i e^{b dt}] e^{r(T - t_{i+1})};
                 cv2 = sum_{i<N} Gamma_i [(S_{i+1} - S_i)^2 - S_i^2 m2] e^{r(T - t_{i+1})},
                 m2 = e^{(2b + sigma^2) dt} - 2 e^{b dt} + 1 = E[(S_{i+1} - S_i)^2 | S_i] / S_i^2.
    Estimators   per path, time-0 currency, D = e^{-rT}:
                 plain            D payoff
                 literal          D payoff - cv1 (spec text, mixed units, effective beta e^{rT}; ERRATA MS-05;
                                  a negative control, never an estimator)
                 delta_cv         D (payoff - cv1)                      (beta 1)
                 delta_gamma_cv   D (payoff - cv1 - cv2/2)              (betas 1, 1/2; MS-05 clarification)
                 delta_cv_reg     D (payoff - b1 cv1), b1 in-sample OLS
                 delta_gamma_cv_reg  D (payoff - b1 cv1 - b2 cv2), (b1, b2) in-sample OLS
                 antithetic variants: pair averages (path i, path i + M/2; SE over M/2 pairs).
    Regression   OLS of the payoff on [1, controls] (time-T units; regressing D payoff on D cv gives the same
                 coefficients and the same coefficient SEs, both scale out); classical SE
                 sqrt(s^2 [(X'X)^-1]_jj), s^2 = RSS / (M - p - 1); HC0 on request.
    Ladder       SE_x = sd(samples)/sqrt(n_samples); VRF_x = (SE_plain / SE_x)^2 at equal M; non-antithetic
                 and antithetic rungs on independent streams (ERRATA MS-38; contract CV4).
    Degeneracy   CV5 [H] (ERRATA MS-31): sigma sqrt(T) >= Phi^-1(1 - 1/M) flags a degenerate sample.

Stream layout
    Default (``Z=None``): ``rng = np.random.default_rng(seed)`` (an int or a Generator), then per step one
    ``rng.standard_normal(M)`` (time-major), or ``standard_normal(M/2)`` concatenated with its negation
    under antithetic sampling (path i + M/2 is the partner of path i). This is the reader script's layout:
    the stored goldens replay it bit for bit. ``Z=`` takes an (M, N) path-major matrix instead (row j =
    path j's normals, the ``models.paths.simulate_paths`` layout); the paths do not depend on K or the
    right, so one seed gives one path set for every strike.

Goldens
    ``GOLDENS`` maps CV-G1, CV-G2, CV-G3 (Appendix A; all labelled MC) to a ``Golden`` with its inputs
    (``setup``), full-precision values computed with this module on numpy 2.5.5 / scipy 1.18.1 by replaying
    the reader's seeds (CV-G1 / CV-G2: 200k paths, seeds 11 / 12 / 13 for N 4 / 12 / 52, calls and puts
    on the same paths; CV-G3: 100k paths, N 52, seed 21 for the non-antithetic rungs and 22 for the
    antithetic ones), the provenance label, the ERRATA ids and the contract section. They are stored by
    recomputation: ``tests/infra/test_p7_oracle_mc.py`` replays every stored value from the functions here
    on both venvs (rtol 1e-11) and checks the contract's printed digits at their own precision
    (documentation). These are MC goldens: a builder compares its own estimator (its own stream) with
    them only inside sampling bands (SE-scaled or Bonferroni, §9.2), never at a fixed tolerance.

Sources: Phase 7 interface contract §1.4, §9 (CV1-CV5, CV-G1 … CV-G3), Appendix A, Appendix B
    (``box_volswap_cv/g_mccv.py``; critic ``c_mccv.py``, ``r3_mccv_beta.py``, ``r3_ladder_ratio.py``);
    SPEC_DERIVATIVES_LAB §3.3, §4 item 7; catalog MS.C09; ERRATA MS-05 (and its Phase 7 clarification),
    MS-31, MS-38.

Limitations
    Scalar S, K, T, r, q, sigma per call (loop over strikes on one seed for a strike vector). The loop holds
    O(M) arrays and draws O(M N) normals, so 200k x 52 costs 3-8 s (load dependent); it is a test oracle, not a
    pricer. ``bs_delta`` / ``bs_gamma`` need tau > 0, sigma > 0, S > 0 (the loop never evaluates them at
    tau = 0). The degeneracy flag is the contract's heuristic threshold [H], not a proof of bias.
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import ndtr, ndtri

__all__ = [
    "CELL", "ESTIMATORS", "LADDER_RUNGS", "MS05_SEEDS", "LADDER_SEEDS", "LADDER_CELLS",
    "bs_price", "bs_delta", "bs_gamma", "second_moment_factor",
    "hedge_cv_paths", "estimator_samples", "ols_betas", "summarize", "run_cell",
    "ms05_table", "se_ladder", "degenerate_sample",
    "Golden", "GOLDENS", "APPENDIX_A_ROWS",
]

#: the §9.2 cell: S = K = 100, T 1, r .08, q .03, sigma .25 (ERRATA MS-05's test point)
CELL = MappingProxyType({"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.08, "q": 0.03, "sigma": 0.25})
#: per-path estimators of ``estimator_samples`` (contract names; "literal" is the MS-05 negative control)
ESTIMATORS = ("plain", "literal", "delta_cv", "delta_gamma_cv", "delta_cv_reg", "delta_gamma_cv_reg")
#: SE-ladder rungs (contract CV_ESTIMATORS plus the MS-38 "antithetic + delta-CV" negative rung)
LADDER_RUNGS = ("plain", "antithetic", "delta_cv", "delta_gamma_cv", "combined", "delta_cv+antithetic")
#: reader seeds of the MS-05 table (g_mccv.py): N -> seed, calls and puts on the same paths
MS05_SEEDS = MappingProxyType({4: 11, 12: 12, 52: 13})
#: reader seeds of the SE ladder: non-antithetic rungs, antithetic rungs
LADDER_SEEDS = (21, 22)
#: SE-ladder cells (K, right) at N 52, M 100k
LADDER_CELLS = ((100.0, "call"), (100.0, "put"), (80.0, "call"), (120.0, "call"), (80.0, "put"))


def _ro(d: Mapping[Any, Any]) -> Mapping[Any, Any]:
    """Read-only copy, nested mappings included."""
    return MappingProxyType({k: _ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


def _w(right: str) -> float:
    if right == "call":
        return 1.0
    if right == "put":
        return -1.0
    raise ValueError(f"right must be 'call' or 'put', got {right!r}")


# --------------------------------------------------------------------------------------------- #
# A. Black-Scholes (own copy; scalar inputs, vector S allowed in the Greeks)
# --------------------------------------------------------------------------------------------- #
def bs_price(S: float, K: float, T: float, r: float, q: float, sigma: float, right: str = "call") -> float:
    """Black-Scholes-Merton price with continuous r, q (T > 0, sigma > 0)."""
    w = _w(right)
    v = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / v
    d2 = d1 - v
    return float(w * (S * math.exp(-q * T) * ndtr(w * d1) - K * math.exp(-r * T) * ndtr(w * d2)))


def _d1(S, K, tau, b, s_h):
    return (np.log(S / K) + (b + 0.5 * s_h * s_h) * tau) / (s_h * math.sqrt(tau))


def bs_delta(S, K: float, tau: float, r: float, q: float, sigma: float, right: str = "call"):
    """Spot delta e^{-q tau} N(d1) (call), e^{-q tau}(N(d1) - 1) (put; bug #4). S scalar or array."""
    w = _w(right)
    nd = ndtr(_d1(np.asarray(S, dtype=float), K, tau, r - q, sigma))
    return math.exp(-q * tau) * (nd if w > 0 else nd - 1.0)


def bs_gamma(S, K: float, tau: float, r: float, q: float, sigma: float):
    """Gamma e^{-q tau} n(d1) / (S sigma sqrt tau). S scalar or array."""
    S = np.asarray(S, dtype=float)
    d1 = _d1(S, K, tau, r - q, sigma)
    return math.exp(-q * tau) * np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) / (S * sigma * math.sqrt(tau))


def second_moment_factor(b: float, sigma: float, dt: float) -> float:
    """m2 = E[(S_{t+dt} - S_t)^2 | S_t] / S_t^2 = e^{(2b + sigma^2) dt} - 2 e^{b dt} + 1 under GBM."""
    return math.exp((2.0 * b + sigma * sigma) * dt) - 2.0 * math.exp(b * dt) + 1.0


# --------------------------------------------------------------------------------------------- #
# B. the per-path loop
# --------------------------------------------------------------------------------------------- #
def hedge_cv_paths(S0: float, K: float, T: float, r: float, q: float, sigma: float, right: str = "call", *,
                   n_steps: int, n_paths: int, seed: Any = None, antithetic: bool = False,
                   hedge_sigma: float | None = None, Z: Any = None) -> dict[str, Any]:
    """Per-path payoff and control variates of the reader loop (g_mccv.run).

    Returns a dict with ``payoff`` (undiscounted, time T), ``cv1``, ``cv2`` (time-T currency), ``S_T``,
    ``discount`` e^{-rT} and ``antithetic``. ``seed``: an int or a Generator (the default stream layout);
    ``Z``: an (n_paths, n_steps) path-major normal matrix used instead (``seed`` and ``antithetic`` must
    then be None / False; pass paired rows yourself)."""
    w = _w(right)
    N = int(n_steps)
    M = int(n_paths)
    if N < 1 or M < 2:
        raise ValueError("n_steps must be >= 1 and n_paths >= 2")
    s_h = float(sigma if hedge_sigma is None else hedge_sigma)
    if Z is not None:
        if seed is not None or antithetic:
            raise ValueError("Z excludes seed and antithetic")
        Z = np.asarray(Z, dtype=float)
        if Z.shape != (M, N):
            raise ValueError(f"Z must have shape (n_paths, n_steps) = {(M, N)}, got {Z.shape}")
        rng = None
    else:
        if antithetic and M % 2:
            raise ValueError("n_paths must be even with antithetic=True")
        rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    dt = T / N
    b = r - q
    Mh = M // 2 if antithetic else M
    S = np.full(M, float(S0))
    cv1 = np.zeros(M)
    cv2 = np.zeros(M)
    m2 = second_moment_factor(b, sigma, dt)
    growth = math.exp(b * dt)
    for i in range(N):
        tau = T - i * dt
        if Z is None:
            z = rng.standard_normal(Mh)
            if antithetic:
                z = np.concatenate([z, -z])
        else:
            z = Z[:, i]
        sq = s_h * math.sqrt(tau)
        d1 = (np.log(S / K) + (b + 0.5 * s_h * s_h) * tau) / sq
        delta = math.exp(-q * tau) * (ndtr(d1) if w > 0 else ndtr(d1) - 1.0)
        gamma = math.exp(-q * tau) * np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) / (S * sq)
        Sn = S * np.exp((b - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z)
        fv = math.exp(r * (T - (i + 1) * dt))
        cv1 += delta * (Sn - S * growth) * fv
        cv2 += gamma * ((Sn - S) ** 2 - S * S * m2) * fv
        S = Sn
    return {"payoff": np.maximum(w * (S - K), 0.0), "cv1": cv1, "cv2": cv2, "S_T": S,
            "discount": math.exp(-r * T), "antithetic": bool(antithetic)}


def ols_betas(y, controls: Sequence[Any], *, kind: str = "classical") -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on [1, controls...]: (slopes, their SEs). ``kind`` "classical" (s^2 (X'X)^-1,
    s^2 = RSS/(M - p - 1)) or "hc0" (White). The slopes use ``np.linalg.lstsq`` exactly as the reader."""
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones(y.size)] + [np.asarray(c, dtype=float) for c in controls])
    coef = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ coef
    n, k = X.shape
    R = np.linalg.qr(X, mode="r")
    Rinv = solve_triangular(R, np.eye(k))
    xtx_inv = Rinv @ Rinv.T
    if kind == "classical":
        cov = xtx_inv * (resid @ resid) / (n - k)
    elif kind == "hc0":
        meat = (X * resid[:, None] ** 2).T @ X
        cov = xtx_inv @ meat @ xtx_inv
    else:
        raise ValueError(f"kind must be 'classical' or 'hc0', got {kind!r}")
    return coef[1:], np.sqrt(np.diag(cov))[1:]


def estimator_samples(paths: Mapping[str, Any], *, beta_kind: str = "classical") -> dict[str, Any]:
    """Per-path (or per-pair under antithetic sampling) samples of every ``ESTIMATORS`` entry plus the
    in-sample regression betas and their SEs (``beta_delta_cv``, ``beta_delta_cv_se``,
    ``beta_delta_gamma_cv``, ``beta_delta_gamma_cv_se``)."""
    pay, cv1, cv2, D = paths["payoff"], paths["cv1"], paths["cv2"], paths["discount"]
    b1, b1_se = ols_betas(pay, [cv1], kind=beta_kind)
    bb, bb_se = ols_betas(pay, [cv1, cv2], kind=beta_kind)
    est = {
        "plain": D * pay,
        "literal": D * pay - cv1,
        "delta_cv": D * (pay - cv1),
        "delta_gamma_cv": D * (pay - cv1 - 0.5 * cv2),
        "delta_cv_reg": D * (pay - b1[0] * cv1),
        "delta_gamma_cv_reg": D * (pay - bb[0] * cv1 - bb[1] * cv2),
    }
    if paths["antithetic"]:
        h = pay.size // 2
        est = {k: 0.5 * (v[:h] + v[h:]) for k, v in est.items()}
    return {"samples": est, "beta_delta_cv": b1, "beta_delta_cv_se": b1_se,
            "beta_delta_gamma_cv": bb, "beta_delta_gamma_cv_se": bb_se}


def summarize(y) -> tuple[float, float, float]:
    """(mean, sd (ddof 1), SE = sd / sqrt(n)) of one sample vector."""
    y = np.asarray(y, dtype=float)
    sd = float(y.std(ddof=1))
    return float(y.mean()), sd, sd / math.sqrt(y.size)


def run_cell(S0: float, K: float, T: float, r: float, q: float, sigma: float, right: str = "call", *,
             n_steps: int, n_paths: int, seed: Any, antithetic: bool = False,
             hedge_sigma: float | None = None) -> dict[str, Any]:
    """The reader's ``run``: per estimator (mean, sd, se), the betas with SEs, the control means with SEs
    ((mean, se) of cv1 and cv2 over the M paths) and the z of every estimator mean against BS."""
    p = hedge_cv_paths(S0, K, T, r, q, sigma, right, n_steps=n_steps, n_paths=n_paths, seed=seed,
                       antithetic=antithetic, hedge_sigma=hedge_sigma)
    e = estimator_samples(p)
    stats = {k: summarize(v) for k, v in e["samples"].items()}
    ref = bs_price(S0, K, T, r, q, sigma, right)
    c1 = summarize(p["cv1"])
    c2 = summarize(p["cv2"])
    return {
        "bs": ref,
        "estimators": stats,
        "z": {k: (m - ref) / se for k, (m, _, se) in stats.items()},
        "beta_delta_cv": float(e["beta_delta_cv"][0]), "beta_delta_cv_se": float(e["beta_delta_cv_se"][0]),
        "beta_delta_gamma_cv": tuple(float(x) for x in e["beta_delta_gamma_cv"]),
        "beta_delta_gamma_cv_se": tuple(float(x) for x in e["beta_delta_gamma_cv_se"]),
        "cv1_mean": (c1[0], c1[2]), "cv2_mean": (c2[0], c2[2]),
    }


def ms05_table(n_paths: int = 200_000, *, seeds: Mapping[int, int] = MS05_SEEDS,
               rights: Sequence[str] = ("call", "put"), cell: Mapping[str, float] = CELL) -> dict[str, Any]:
    """The MS-05 table of g_mccv.py: right -> N -> ``run_cell`` output (seeds per N, calls and puts on
    the same paths)."""
    c = cell
    return {right: {N: run_cell(c["S"], c["K"], c["T"], c["r"], c["q"], c["sigma"], right, n_steps=N,
                                n_paths=n_paths, seed=sd)
                    for N, sd in seeds.items()}
            for right in rights}


def se_ladder(S0: float, K: float, T: float, r: float, q: float, sigma: float, right: str = "call", *,
              n_steps: int = 52, n_paths: int = 100_000, seeds: tuple[Any, Any] = LADDER_SEEDS) -> dict[str, Any]:
    """The SE ladder of g_mccv.py at equal M: ``se``, ``vrf`` = (SE_plain / SE)^2, ``mean`` and ``z``
    against BS per ``LADDER_RUNGS`` entry. Non-antithetic rungs (plain, delta_cv, delta_gamma_cv) on
    ``seeds[0]``; antithetic rungs (antithetic, combined = antithetic + delta-gamma, the MS-38
    antithetic + delta-CV) on ``seeds[1]`` (n_paths / 2 pairs)."""
    o = run_cell(S0, K, T, r, q, sigma, right, n_steps=n_steps, n_paths=n_paths, seed=seeds[0])
    a = run_cell(S0, K, T, r, q, sigma, right, n_steps=n_steps, n_paths=n_paths, seed=seeds[1], antithetic=True)
    src = {"plain": o["estimators"]["plain"], "antithetic": a["estimators"]["plain"],
           "delta_cv": o["estimators"]["delta_cv"], "delta_gamma_cv": o["estimators"]["delta_gamma_cv"],
           "combined": a["estimators"]["delta_gamma_cv"], "delta_cv+antithetic": a["estimators"]["delta_cv"]}
    se = {k: v[2] for k, v in src.items()}
    return {"bs": o["bs"], "se": se, "mean": {k: v[0] for k, v in src.items()},
            "vrf": {k: (se["plain"] / v) ** 2 for k, v in se.items()},
            "z": {k: (v[0] - o["bs"]) / v[2] for k, v in src.items()}}


def degenerate_sample(sigma: float, T: float, n_paths: int) -> bool:
    """CV5 [H] (ERRATA MS-31): True when sigma sqrt(T) >= Phi^-1(1 - 1/n_paths)."""
    return bool(sigma * math.sqrt(T) >= float(ndtri(1.0 - 1.0 / n_paths)))


# --------------------------------------------------------------------------------------------- #
# C. goldens
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One Appendix A row of this domain: ``setup`` (inputs), ``values`` (full-precision results computed
    once with this module; MC goldens, banded by the consumers), the provenance ``label``, ``errata`` ids,
    the contract section ``where`` and a ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[Any, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _ro(setup)
        self.values = _ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


#: contract Appendix A rows of this domain -> the GOLDENS ids that carry them
APPENDIX_A_ROWS = _ro({"CV-G1": ("CV-G1",), "CV-G2": ("CV-G2",), "CV-G3": ("CV-G3",)})

# Values below were computed with the functions above (numpy 2.5.5 / scipy 1.18.1) and are replayed on
# both venvs by tests/infra/test_p7_oracle_mc.py.
_CV_G1_VALUES = {('call', 4): {'bs': 11.9714150638355,
               'estimators': {'plain': (11.960044232033882, 17.98624405808556, 0.04021846437378099),
                              'literal': (11.965140154342139, 3.863539742369093, 0.008639137497709316),
                              'delta_cv': (11.96474836121655, 3.732857411688644, 0.008346922922849727),
                              'delta_gamma_cv': (11.97625764959851, 1.7311221972683655, 0.003870906910450866),
                              'delta_cv_reg': (11.964849792466444, 3.7143299196702273, 0.008305494191243962),
                              'delta_gamma_cv_reg': (11.974966981889274,
                                                     1.5131127184674138,
                                                     0.0033834228961126386)},
               'z': {'plain': -0.2827266525131634,
                     'literal': -0.7263351804535638,
                     'delta_cv': -0.798701830671099,
                     'delta_gamma_cv': 1.2510209816555942,
                     'delta_cv_reg': -0.7904732960958026,
                     'delta_gamma_cv_reg': 1.0498002061327478},
               'cv1_mean': (-0.005095922308254685, 0.04172924045767212),
               'cv2_mean': (-0.024935726524639122, 0.018999394457888015)},
 ('call', 12): {'bs': 11.9714150638355,
                'estimators': {'plain': (11.98080145391382, 17.987797834728113, 0.04022193872397559),
                               'literal': (11.972990991372587, 2.6111307500144267, 0.005838665855172268),
                               'delta_cv': (11.973591488269165, 2.237675520509417, 0.005003594575446282),
                               'delta_gamma_cv': (11.971344414162402,
                                                  0.734763942862964,
                                                  0.001642982123657359),
                               'delta_cv_reg': (11.973540748906585, 2.234196580896998, 0.004995815429983295),
                               'delta_gamma_cv_reg': (11.971527769329999,
                                                      0.6894197633244442,
                                                      0.0015415894558252737)},
                'z': {'plain': 0.23336493406579714,
                      'literal': 0.26991226697620857,
                      'delta_cv': 0.4349721786700926,
                      'delta_gamma_cv': -0.04300087753917518,
                      'delta_cv_reg': 0.4254931153633315,
                      'delta_gamma_cv_reg': 0.07310992824461728},
                'cv1_mean': (0.007810462541234574, 0.04293237173746348),
                'cv2_mean': (0.004868452639928595, 0.010882366020335299)},
 ('call', 52): {'bs': 11.9714150638355,
                'estimators': {'plain': (12.017131626919628, 18.066482517334144, 0.04039788302307067),
                               'literal': (11.966417112122732, 1.8390127190604562, 0.004112157451305903),
                               'delta_cv': (11.970316229311546, 1.1034492200266648, 0.002467387465698745),
                               'delta_gamma_cv': (11.971056386720562,
                                                  0.23317487125227573,
                                                  0.00052139486276485),
                               'delta_cv_reg': (11.970243142324943,
                                                1.1030911557651415,
                                                0.0024665868096696653),
                               'delta_gamma_cv_reg': (11.971181996289625,
                                                      0.22711909754725407,
                                                      0.0005078537411040659)},
                'z': {'plain': 1.1316573954635027,
                      'literal': -1.2154086442340153,
                      'delta_cv': -0.445343319292363,
                      'delta_gamma_cv': -0.6879183907502511,
                      'delta_cv_reg': -0.4751186968014485,
                      'delta_gamma_cv_reg': -0.4589265117343986},
                'cv1_mean': (0.05071451479689438, 0.043612767698468065),
                'cv2_mean': (-0.0016036058984552131, 0.005293864742471062)},
 ('put', 4): {'bs': 7.238496347648265,
              'estimators': {'plain': (7.231695244573788, 10.541247363325615, 0.0235709456720365),
                             'literal': (7.231877827428814, 3.8534629648950407, 0.008616605138283197),
                             'delta_cv': (7.2318637897918325, 3.7174383050456346, 0.008312444752243638),
                             'delta_gamma_cv': (7.243373078173793, 1.8339659564821893, 0.004100872547114596),
                             'delta_cv_reg': (7.231860515275694, 3.7122954278130442, 0.00830094492915163),
                             'delta_gamma_cv_reg': (7.24242550549349,
                                                    1.472139282303463,
                                                    0.0032918035075782965)},
              'z': {'plain': -0.2885375567491869,
                    'literal': -0.7681122800957063,
                    'delta_cv': -0.7979070001809736,
                    'delta_gamma_cv': 1.1891933898211027,
                    'delta_cv_reg': -0.7994068662312196,
                    'delta_gamma_cv_reg': 1.19361858512475},
              'cv1_mean': (-0.00018258285502682612, 0.024371797688762915),
              'cv2_mean': (-0.024935726524639122, 0.018999394457888015)},
 ('put', 12): {'bs': 7.238496347648265,
               'estimators': {'plain': (7.250276959601373, 10.55531049059541, 0.02360239178058799),
                              'literal': (7.239879343441767, 2.420629561689947, 0.005412692248284242),
                              'delta_cv': (7.240678750160986, 2.234699973663293, 0.0049969410504281135),
                              'delta_gamma_cv': (7.2384316760542236,
                                                 0.7617203675970794,
                                                 0.0017032585217931977),
                              'delta_cv_reg': (7.240741569579751, 2.2336662437404127, 0.004994629560050177),
                              'delta_gamma_cv_reg': (7.238204248765783,
                                                     0.6737556053187662,
                                                     0.0015065633337142802)},
               'z': {'plain': 0.49912788765741617,
                     'literal': 0.2555097777709091,
                     'delta_cv': 0.43674770038230015,
                     'delta_gamma_cv': -0.03796933537352265,
                     'delta_cv_reg': 0.44952721808328705,
                     'delta_gamma_cv_reg': -0.19388423702206067},
               'cv1_mean': (0.01039761615960557, 0.025153753059695375),
               'cv2_mean': (0.004868452639928595, 0.010882366020335299)},
 ('put', 52): {'bs': 7.238496347648265,
               'estimators': {'plain': (7.238772954269966, 10.539064612991778, 0.02356606489391213),
                              'literal': (7.237254566095323, 1.4144112626908023, 0.003162719731517946),
                              'delta_cv': (7.237371305325793, 1.1031542798711738, 0.0024667279594617723),
                              'delta_gamma_cv': (7.238111462734805,
                                                 0.23763803653683205,
                                                 0.0005313748037359352),
                              'delta_cv_reg': (7.237372827553055, 1.1030954240097586, 0.002466596353754774),
                              'delta_gamma_cv_reg': (7.238094989010182,
                                                     0.22401921569777022,
                                                     0.0005009221945664022)},
               'z': {'plain': 0.011737497242158189,
                     'literal': -0.3926309184363424,
                     'delta_cv': -0.4560869057965187,
                     'delta_gamma_cv': -0.7243190884366684,
                     'delta_cv_reg': -0.455494103646079,
                     'delta_gamma_cv_reg': -0.8012394787801058},
               'cv1_mean': (0.0015183881746436987, 0.025416193701858634),
               'cv2_mean': (-0.0016036058984552131, 0.005293864742471062)}}
_CV_G2_VALUES = {('call', 4): {'beta_delta_cv': 1.0215621735612552,
               'beta_delta_cv_se': 0.0004821206474770466,
               'beta_delta_gamma_cv': (0.9623170532485573, 0.4516302736197313),
               'beta_delta_gamma_cv_se': (0.00020510005632538554, 0.0004504706498543588)},
 ('call', 12): {'beta_delta_cv': 1.007037393114125,
                'beta_delta_cv_se': 0.0002818721941338048,
                'beta_delta_gamma_cv': (0.9874754908591203, 0.4792944329927235),
                'beta_delta_gamma_cv_se': (8.812918598254986e-05, 0.00034768128240243794)},
 ('call', 52): {'beta_delta_cv': 1.001561174108072,
                'beta_delta_cv_se': 0.00013699776710292432,
                'beta_delta_gamma_cv': (0.9971667210185239, 0.4952499881085252),
                'beta_delta_gamma_cv_se': (2.8282663578207775e-05, 0.00023300278653408423)},
 ('put', 4): {'beta_delta_cv': 0.980571883463307,
              'beta_delta_cv_se': 0.0008250318231042693,
              'beta_delta_gamma_cv': (1.093859219569656, 0.45814718638726326),
              'beta_delta_gamma_cv_se': (0.0003449884294227973, 0.00044253979912321393)},
 ('put', 12): {'beta_delta_cv': 0.9934550898108697,
               'beta_delta_cv_se': 0.00048098465628629994,
               'beta_delta_gamma_cv': (1.0319722900285213, 0.4823215782463057),
               'beta_delta_gamma_cv_se': (0.00014761958965900932, 0.0003412113411842288)},
 ('put', 52): {'beta_delta_cv': 0.998913973952798,
               'beta_delta_cv_se': 0.0002350814201663205,
               'beta_delta_gamma_cv': (1.007439028908363, 0.4959151813286412),
               'beta_delta_gamma_cv_se': (4.790444151383646e-05, 0.00022999238248892263)}}
_CV_G3_VALUES = {(100.0, 'call'): {'bs': 11.9714150638355,
                   'se': {'plain': 0.05677732990094314,
                          'antithetic': 0.04202336065904686,
                          'delta_cv': 0.00346815775698539,
                          'delta_gamma_cv': 0.0007480104723244264,
                          'combined': 0.0007543177892553587,
                          'delta_cv+antithetic': 0.00482156095055067},
                   'mean': {'plain': 11.959252612622329,
                            'antithetic': 11.918541889199068,
                            'delta_cv': 11.975878319240548,
                            'delta_gamma_cv': 11.972586169845028,
                            'combined': 11.97213678423266,
                            'delta_cv+antithetic': 11.97726817049259},
                   'vrf': {'plain': 1.0,
                           'antithetic': 1.825443387420573,
                           'delta_cv': 268.0107669172782,
                           'delta_gamma_cv': 5761.4868296820405,
                           'combined': 5665.538953750594,
                           'delta_cv+antithetic': 138.66747495737616},
                   'z': {'plain': -0.21421315927309376,
                         'antithetic': -1.2581852999672132,
                         'delta_cv': 1.2869239861012651,
                         'delta_gamma_cv': 1.5656278258891845,
                         'combined': 0.9567855981120282,
                         'delta_cv+antithetic': 1.2139443464714719}},
 (100.0, 'put'): {'bs': 7.238496347648265,
                  'se': {'plain': 0.03331466059291053,
                         'antithetic': 0.02417487962953903,
                         'delta_cv': 0.0034672031454635417,
                         'delta_gamma_cv': 0.0007621090850395043,
                         'combined': 0.0007538558757800562,
                         'delta_cv+antithetic': 0.004820277057606708},
                  'mean': {'plain': 7.220955916100893,
                           'antithetic': 7.214996940780123,
                           'delta_cv': 7.242956501267492,
                           'delta_gamma_cv': 7.239664351871972,
                           'combined': 7.239235009562769,
                           'delta_cv+antithetic': 7.244366395822699},
                  'vrf': {'plain': 1.0,
                          'antithetic': 1.8990751260562746,
                          'delta_cv': 92.32348934862351,
                          'delta_gamma_cv': 1910.8936112776946,
                          'combined': 1952.9635500696725,
                          'delta_cv+antithetic': 47.76686994500819},
                  'z': {'plain': -0.5265078867741806,
                        'antithetic': -0.9720588986688615,
                        'delta_cv': 1.286383702397769,
                        'delta_gamma_cv': 1.5325945414310467,
                        'combined': 0.9798450051734964,
                        'delta_cv+antithetic': 1.2177823192073005}},
 (80.0, 'call'): {'bs': 24.66145876501202,
                  'se': {'plain': 0.07182381960097302,
                         'antithetic': 0.03145104735929473,
                         'delta_cv': 0.0020623816884979295,
                         'delta_gamma_cv': 0.0004849376584449674,
                         'combined': 0.00046486654423637984,
                         'delta_cv+antithetic': 0.0022988913111154307},
                  'mean': {'plain': 24.65703434078794,
                           'antithetic': 24.611088464746558,
                           'delta_cv': 24.662715207789454,
                           'delta_gamma_cv': 24.660734181142608,
                           'combined': 24.661157675527818,
                           'delta_cv+antithetic': 24.66177316056193},
                  'vrf': {'plain': 1.0,
                          'antithetic': 5.215149580590969,
                          'delta_cv': 1212.8271390851203,
                          'delta_gamma_cv': 21936.39068578571,
                          'combined': 23871.53856265289,
                          'delta_cv+antithetic': 976.1130450635485},
                  'z': {'plain': -0.06160107118586229,
                        'antithetic': -1.6015460372443606,
                        'delta_cv': 0.6092193236778052,
                        'delta_gamma_cv': -1.4941794203747893,
                        'combined': -0.6476901552424611,
                        'delta_cv+antithetic': 0.13675964078285643}},
 (120.0, 'call'): {'bs': 4.876890067640101,
                   'se': {'plain': 0.03833290381811455,
                          'antithetic': 0.03474541547363456,
                          'delta_cv': 0.0036425291594514952,
                          'delta_gamma_cv': 0.0007723610543721366,
                          'combined': 0.0007509087767214169,
                          'delta_cv+antithetic': 0.004278628675511164},
                   'mean': {'plain': 4.856249834518985,
                            'antithetic': 4.819708859913205,
                            'delta_cv': 4.877517398779961,
                            'delta_gamma_cv': 4.876859685104261,
                            'combined': 4.87662195369529,
                            'delta_cv+antithetic': 4.8785125435789025},
                   'vrf': {'plain': 1.0,
                           'antithetic': 1.2171620991146985,
                           'delta_cv': 110.74837553746497,
                           'delta_gamma_cv': 2463.2171826568215,
                           'combined': 2605.9679970594434,
                           'delta_cv+antithetic': 80.26648480965255},
                   'z': {'plain': -0.5384468971892152,
                         'antithetic': -1.6457194984554488,
                         'delta_cv': 0.17222405433113896,
                         'delta_gamma_cv': -0.03933721886687876,
                         'combined': -0.3570526182710284,
                         'delta_cv+antithetic': 0.3792046615514391}},
 (80.0, 'put'): {'bs': 1.4662131210920464,
                 'se': {'plain': 0.013557660767640095,
                        'antithetic': 0.0126825248717611,
                        'delta_cv': 0.00206129957360521,
                        'delta_gamma_cv': 0.0004931746027390735,
                        'combined': 0.0004618409149038699,
                        'delta_cv+antithetic': 0.0022974743775645034},
                 'mean': {'plain': 1.4564107165337883,
                          'antithetic': 1.4452165885949,
                          'delta_cv': 1.4674664620836824,
                          'delta_gamma_cv': 1.4654854354368383,
                          'combined': 1.4659289731252139,
                          'delta_cv+antithetic': 1.4665444581593186},
                 'vrf': {'plain': 1.0,
                         'antithetic': 1.1427680263133901,
                         'delta_cv': 43.26007810526141,
                         'delta_gamma_cv': 755.7325346826469,
                         'combined': 861.7567947620491,
                         'delta_cv+antithetic': 34.82315955871208},
                 'z': {'plain': -0.7230159189153648,
                       'antithetic': -1.655548300472665,
                       'delta_cv': 0.6080343719490979,
                       'delta_gamma_cv': -1.4755132384485103,
                       'combined': -0.615250744710783,
                       'delta_cv+antithetic': 0.14421795973342574}}}

_CV_SETUP = {**dict(CELL), "n_paths": 200_000, "seeds": dict(MS05_SEEDS), "rights": ("call", "put"),
             "keys": "(right, N)", "beta_se_kind": "classical"}

GOLDENS = _ro({
    "CV-G1": Golden(
        "CV-G1", _CV_SETUP, _CV_G1_VALUES, "MC (MS-05)", ("MS-05",), "§0.4, §9.2",
        "ms05_table(200_000): per estimator (mean, sd, se) with sd the per-path sd, z of the mean vs BS, "
        "control means (mean, se); re-measures ERRATA MS-05's sds to 0.6%; 'literal' is the spec-text "
        "negative control (mixed units)"),
    "CV-G2": Golden(
        "CV-G2", _CV_SETUP, _CV_G2_VALUES, "MC (MS-05 clarification)", ("MS-05",), "§9.2",
        "in-sample OLS betas of the payoff on [1, cv1] and on [1, cv1, cv2] with classical OLS SEs (SE_gold "
        "of the CV-G2 band |b1_lib - b1_gold| <= z_B(6, .01) sqrt(SE_lib^2 + SE_gold^2)); same runs as CV-G1"),
    "CV-G3": Golden(
        "CV-G3", {**dict(CELL), "K": "per cell", "n_steps": 52, "n_paths": 100_000, "seeds": LADDER_SEEDS,
                  "cells": LADDER_CELLS, "keys": "(K, right)"},
        _CV_G3_VALUES, "MC (MS-38)", ("MS-38", "MS-05"), "§0.4, §9.2",
        "se_ladder at N 52, M 100k: SEs, VRF = (SE_plain/SE)^2, means and z per rung; non-antithetic rungs "
        "on seed 21, antithetic rungs on seed 22 (n_paths/2 pairs)"),
})
