"""Bachelier (1900) replication tables ("calculated") and a delta-hedging illustration (catalog BA.C15).

Purpose
    ``reproduce_1900()`` recomputes every replicable number of the paper's tables (spec §9.6 group R) from its two
    calibration constants, k = 5 centimes per sqrt(calendar day) and b = 0.264 centimes per day, through this
    package's formulas: the a = k sqrt(t) table, the single-trading-day a_1 and b_1, the median spreads, the
    directional probabilities, the prime table (feet, spreads, exercise and profit probabilities for premia
    h in {50, 25, 10} at t in {10, 20, 30, 45} days) and the buyer's advantage. Every value is tagged
    "calculated"; the paper's (and the spec's) printed digits are kept apart under ``"as_printed"`` as
    annotations; no "observed" column is ever produced (the 1894-1898 Rente data are not available, U6, U8).
    ``hedging_illustration()`` is a project extension [X]: the P&L of a delta-hedged short normal call against
    the rebalancing frequency on simulated P paths.

Equations (paper units: centimes, calendar days; a = k sqrt(t), sigma_T = a sqrt(2 pi))
    a(10, 20, 30, 45) = 15.8114, 22.3607, 27.3861, 33.5410 (computed: never the printed 27.38 / 16.13; BA-06)
    a_1 = k sqrt(365/307) = 5.451892, b_1 = b 365/307 = 0.313876 (one trading day; BA-06)
    median spread alpha = z_.75 sigma_T: 1 month 46.3016, 1 trading day 9.2175 (paper 46 / 9)
    directional Phi(drift / sigma_T) (``carry.directional_probability``): forward 1 m drift 30 b = 7.92 (BA-19);
    cash 30 d drift 25 and 300 x 30/365; cash 1 y drift 300 at a = 5 sqrt 365; the spec's 25 n/30 (BA-17)
    primes ``primes.prime(h, sigma_n, T)`` with sigma_n = k sqrt(2 pi) per sqrt(calendar day) and T = t days:
    30 d: h 50 -> m -37.325083, spread 12.674917, P_ex 0.706685, P_profit 0.426756; h 25 -> 4.912440 / 29.912440
    / 0.471476 / 0.331511; h 10 -> 47.266017 / 57.266017 / 0.245557 / 0.202081 (ERRATA BA-26: these 6-dp values
    replace BA-08's 4-dp list, which does not reproduce)
    advantage ``carry.buyer_advantage`` exact and the paper's first-order formula (BA-09)

    Hedging illustration (project extension, tagged [X], "P"): X follows the exact ABM dX = mu dt + sigma_n dW
    under P (``dlab.models.paths.simulate_paths(model="abm", measure="P")``; X0 = F0), a futures-style price
    (zero cost of carry). The hedger sells one call at the Bachelier model value V0 = e^{-rT} c(F0, K, T,
    sigma_n) and holds Delta_k = e^{-r(T - t_{k+1})} Phi(d_k) futures over (t_k, t_{k+1}] (N equal rebalancing
    intervals; d_k = (X_k - K) / (sigma_n sqrt(T - t_k))); variation margin and the premium accrue at the
    financing rate r to T. The tailing factor uses t_{k+1}, the date the step's margin is paid, so each margin is
    worth exactly Phi(d_k) (X_{k+1} - X_k) at T and the gross P&L does not depend on r (tailing by e^{-r(T - t_k)}
    would under-hedge by e^{-r dt} and add an r- and drift-dependent bias). In time-T currency, per path:
        gross = V0 e^{rT} + sum_k Delta_k (X_{k+1} - X_k) e^{r(T - t_{k+1})} - (X_T - K)+
        costs = tc [|Delta_0| e^{rT} + sum_{k>=1} |Delta_k - Delta_{k-1}| e^{r(T - t_k)} + |Delta_{N-1}|]
        pnl   = gross - costs
    E[gross] = 0 exactly when mu = 0 (X is then a martingale and the model is right); for any mu the gross P&L
    -> 0 path by path as N -> infinity, with sd ~ N^{-1/2}. tc = ``transaction_cost`` (price units per unit of
    the underlying traded, >= 0); with tc = 0 the output says ``"costs_booked": False`` (plan §5.3).

Units
    Replication: centimes, calendar days, probabilities. Hedging: price units, years (T), sigma_n per sqrt(year),
    mu price units per year, financing_rate continuous decimal per year, P&L in time-T price units per option.

Measures
    Replication rows: ``"measures"`` maps each section to its label (ATM quantities and primes
    "Q-model:bachelier"; directional and advantage "P"); every value carries tag "calculated". Hedging: "P"
    (the P&L distribution), the hedge priced under "Q-model:bachelier" (``"pricing_measure"``).

Determinism and seeds
    ``reproduce_1900`` is deterministic (no seed). ``hedging_illustration`` follows owner decision R3: ``seed``
    (default ``DEFAULT_SEED``; None draws and records fresh entropy; a Generator is recorded as "generator") is
    passed to ``simulate_paths``; ``diagnostics["seed"]`` replays the run bitwise. Every rebalancing frequency
    uses the same paths (sub-sampled from one fine grid: common random numbers).

Sources: SPEC_bachelier_1900 §3.6, §3.7, §3.11, §4.8, §6.7, §9.6; catalog BA.C15; IMPLEMENTATION_PLAN §5.3;
    Phase 8 interface contract §0.3 BA10, BA11, §0.5 (4), §3.1, §3.2 BL-G15, BL-G16; ERRATA BA-06, BA-07, BA-08,
    BA-09, BA-16, BA-17, BA-19, BA-26. Tags [R-approx] (the replication tables: calculated, not as printed), [X]
    (hedging illustration).

Limitations
    * Calculated columns only: the paper's observed columns (option spreads, exercise frequencies, touch counts)
      need the 1894-1898 data (data-gated; runbook). The printed table digits are unreadable in the source, so the
      stored baseline is this module's own calculation (circular by construction; BA.C15) and is cross-checked
      against the independent oracle in the tests.
    * The 10-day a-table digit 16.13 of the companion reference stays an open flag (U8); 15.8114 is used.
    * The hedging illustration ignores margin financing asymmetries, discrete dividends and model error in
      sigma_n (the hedger uses the simulation's sigma_n).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import ndtri

from .._util.rng import DEFAULT_SEED
from ..core.daycount import DAYS_PER_YEAR
from ..models import bachelier as _kernel
from .carry import B_1900, COUPON_1900, buyer_advantage, cash_drift, directional_probability
from .estimation import TRADING_DAYS_1900, TRADING_TO_CALENDAR_1900, sigma_n_from_k
from .primes import MEASURE as Q_MEASURE
from .primes import _int, _num, _short, prime

__all__ = ["reproduce_1900", "hedging_illustration", "K_1900", "TABLE_DAYS", "TABLE_PREMIA", "REPLICATION_KEYS"]

#: Bachelier's coefficient of instability, centimes per sqrt(calendar day) (paper; named constant, BA10)
K_1900 = 5.0
#: horizons of the prime table, calendar days
TABLE_DAYS = (10, 20, 30, 45)
#: premia of the prime table, centimes
TABLE_PREMIA = (50.0, 25.0, 10.0)
#: the keys of ``reproduce_1900()`` (contract §3.1)
REPLICATION_KEYS = ("constants", "a_table", "a1_b1", "median_spreads", "directional", "primes", "advantage",
                    "as_printed", "tags", "measures")
CALCULATED = "calculated"
_MONTH_DAYS = 30
_SQ2PI = math.sqrt(2.0 * math.pi)
_Z75 = float(ndtri(0.75))


def _ro(a: Any) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _a(t_days: float) -> float:
    return K_1900 * math.sqrt(t_days)


def reproduce_1900() -> dict:
    """The 1900 replication values (contract BA11, §3.1; spec §9.6): a plain dict with keys ``REPLICATION_KEYS``.

    ``constants`` (inputs: k, b, coupon per year, trading days, days per year, calendar days per trading day);
    ``a_table`` (``t_days``, ``a``, ``sigma_T`` arrays); ``a1_b1`` (``a1``, ``b1``); ``median_spreads``
    (``one_month``, ``one_trading_day``); ``directional`` (case -> ``drift``, ``a``, ``probability``); ``primes``
    (``t_days`` (4,), ``h`` (3,), ``sigma_T`` (4,), ``m``, ``spread``, ``p_exercise``, ``p_profit`` (4, 3), row t,
    column h); ``advantage`` (case -> ``mu``, ``a``, ``exact``, ``paper_formula``); ``as_printed`` (the paper's /
    spec's printed digits and the probabilities at the printed inputs: annotations, never targets); ``tags``
    (section -> "calculated" | "paper constant (input)" | "as printed (annotation)"); ``measures`` (section ->
    label). Floats are Python floats, arrays read-only float64. Deterministic."""
    t2c = TRADING_TO_CALENDAR_1900
    sig_day = float(sigma_n_from_k(K_1900))                 # sigma_n per sqrt(calendar day)
    days = np.array(TABLE_DAYS, dtype=np.float64)
    a_tab = K_1900 * np.sqrt(days)

    m = np.empty((len(TABLE_DAYS), len(TABLE_PREMIA)))
    spread, p_ex, p_pr = np.empty_like(m), np.empty_like(m), np.empty_like(m)
    for i, t in enumerate(TABLE_DAYS):
        for j, h in enumerate(TABLE_PREMIA):
            q = prime(h, sig_day, float(t))
            m[i, j], spread[i, j], p_ex[i, j], p_pr[i, j] = q.m, q.spread, q.p_exercise, q.p_profit

    a30, a365 = _a(_MONTH_DAYS), _a(DAYS_PER_YEAR)
    fwd_drift = _MONTH_DAYS * B_1900
    cases = {
        "forward_1m": (fwd_drift, a30, "forward purchase, 1 month: drift 30 b = 7.92 (BA-19), a = 5 sqrt 30"),
        "cash_30d_drift_25": (25.0, a30, "cash purchase, 30 days, drift 25 (paper)"),
        "cash_30d_coupon_accrual": (float(cash_drift(_MONTH_DAYS)), a30,
                                    "cash purchase, 30 days, drift 300 x 30/365 = 24.66 (BA-17)"),
        "cash_1y_drift_300": (COUPON_1900, a365, "cash purchase, 1 year, drift 300, a = 5 sqrt 365"),
        "cash_1y_spec_25n_over_30": (25.0 * DAYS_PER_YEAR / _MONTH_DAYS, a365,
                                     "the spec's cash drift 25 n/30 at n = 365 (BA-17: inconsistent with 300)"),
    }
    directional = {k: {"drift": float(mu), "a": float(a), "probability": float(directional_probability(mu, a * _SQ2PI)),
                       "note": note}
                   for k, (mu, a, note) in cases.items()}
    adv_cases = {"forward_1m": (fwd_drift, a30), "cash_30d": (25.0, a30), "cash_1y": (COUPON_1900, a365)}
    advantage = {k: {"mu": float(mu), "a": float(a),
                     "exact": float(buyer_advantage(mu, a * _SQ2PI, form="exact")),
                     "paper_formula": float(buyer_advantage(mu, a * _SQ2PI, form="as_printed"))}
                 for k, (mu, a) in adv_cases.items()}

    as_printed = {
        "a_30d": 27.38, "a_10d_companion": 16.13, "a1": 5.45, "b1": 0.313, "median_one_month": 46.0,
        "median_one_trading_day": 9.0, "forward_1m_drift": 7.91, "cash_1y_a": 95.5,
        "directional_prose": {"forward_1m": 0.55, "cash_30d": 0.64, "cash_1y": 0.89},
        "exercise_prose_30d": (0.75, 0.5, 0.25), "profit_prose_30d": (0.40, 0.30, 0.20),
        "probability_at_printed_inputs": {
            "forward_1m": float(directional_probability(7.91, 27.38 * _SQ2PI)),
            "cash_1y_a95.5": float(directional_probability(COUPON_1900, 95.5 * _SQ2PI)),
        },
        "note": ("printed digits of the paper / spec (spec §9.6) and the probabilities at those printed inputs: "
                 "annotations for comparison, never regression targets (BA-06, BA-07, BA-19, BA-26; the 16.13 "
                 "flag stays open, U8)"),
    }
    tags = {"constants": "paper constant (input)", "a_table": CALCULATED, "a1_b1": CALCULATED,
            "median_spreads": CALCULATED, "directional": CALCULATED, "primes": CALCULATED, "advantage": CALCULATED,
            "as_printed": "as printed (annotation)"}
    measures = {"a_table": Q_MEASURE, "a1_b1": Q_MEASURE, "median_spreads": Q_MEASURE, "primes": Q_MEASURE,
                "directional": "P", "advantage": "P"}
    return {
        "constants": {"k": K_1900, "b": B_1900, "coupon_per_year": COUPON_1900,
                      "trading_days_per_year": TRADING_DAYS_1900, "days_per_year": DAYS_PER_YEAR,
                      "trading_to_calendar": t2c, "sigma_n_per_sqrt_day": sig_day},
        "a_table": {"t_days": _ro(days), "a": _ro(a_tab), "sigma_T": _ro(a_tab * _SQ2PI)},
        "a1_b1": {"a1": K_1900 * math.sqrt(t2c), "b1": B_1900 * t2c},
        "median_spreads": {"one_month": _Z75 * _a(_MONTH_DAYS) * _SQ2PI,
                           "one_trading_day": _Z75 * K_1900 * math.sqrt(t2c) * _SQ2PI},
        "directional": directional,
        "primes": {"t_days": _ro(days), "h": _ro(TABLE_PREMIA), "sigma_T": _ro(a_tab * _SQ2PI), "m": _ro(m),
                   "spread": _ro(spread), "p_exercise": _ro(p_ex), "p_profit": _ro(p_pr)},
        "advantage": advantage,
        "as_printed": as_printed,
        "tags": tags,
        "measures": measures,
    }


# --------------------------------------------------------------------------------------------- #
# hedging illustration (project extension [X])
# --------------------------------------------------------------------------------------------- #
_HEDGE_UNITS = {
    "pnl": "time-T price units per short call (gross minus costs)", "gross_pnl": "time-T price units per short call",
    "costs": "time-T price units per short call", "mean_pnl": "time-T price units", "sd_pnl": "time-T price units",
    "se_mean_pnl": "time-T price units", "mean_gross_pnl": "time-T price units",
    "se_mean_gross_pnl": "time-T price units", "mean_costs": "time-T price units",
    "premium": "price units at t = 0 (model value of the call sold)",
    "n_rebalances": "hedge rebalancing intervals over [0, T] (count)",
    "sigma_n": "price units per sqrt(year)", "T": "years", "K": "price units", "F0": "price units",
    "mu": "price units per year (P drift of X)", "financing_rate": "continuous decimal per year",
    "transaction_cost": "price units per unit of the underlying traded",
}


def _counts(n_rebalances: Any) -> tuple[int, ...]:
    raw = (n_rebalances,) if isinstance(n_rebalances, (int, np.integer)) and not isinstance(
        n_rebalances, (bool, np.bool_)) else n_rebalances
    if isinstance(raw, (str, bytes)) or not hasattr(raw, "__iter__"):
        raise ValueError(f"n_rebalances must be an integer >= 1 or a sequence of them, got {_short(n_rebalances)}")
    out = tuple(_int(v, "n_rebalances", lo=1) for v in raw)
    if not out:
        raise ValueError("n_rebalances must not be empty")
    if len(set(out)) != len(out):
        raise ValueError(f"n_rebalances must not repeat a count, got {out}")
    top = max(out)
    if any(top % v for v in out):
        raise ValueError(f"every n_rebalances must divide the largest ({top}) so all frequencies share one path "
                         f"grid, got {out}")
    return out


def hedging_illustration(*, sigma_n, T, K, F0, mu, financing_rate, n_rebalances, n_paths, transaction_cost=0.0,
                         seed=DEFAULT_SEED) -> dict:
    """Delta-hedged short normal call: P&L against the rebalancing frequency on simulated P paths (project
    extension [X]; contract §3.1, §0.5 (4); equations in the module docstring).

    sigma_n > 0, T > 0, K and F0 finite reals, mu (explicit P drift, price units per year), financing_rate
    (explicit), n_rebalances an integer >= 1 or a sequence of distinct ones each dividing the largest, n_paths an
    integer >= 2, transaction_cost >= 0 (price units per unit traded), seed per R3. Returns a plain dict:
    ``n_rebalances`` (int array), ``pnl`` / ``gross_pnl`` / ``costs`` (len(n_rebalances), n_paths) read-only,
    ``mean_pnl``, ``sd_pnl``, ``se_mean_pnl``, ``mean_gross_pnl``, ``se_mean_gross_pnl``, ``mean_costs`` (per
    count), ``premium``, ``inputs``, ``costs_booked`` (False when transaction_cost == 0), ``flags``, ``measure``
    "P", ``pricing_measure`` "Q-model:bachelier", ``tag`` "[X] project extension", ``units``, ``diagnostics``
    (seed, seed_drawn, scheme, n_steps, ...)."""
    from ..models import paths as _paths

    s = _num(sigma_n, "sigma_n")
    if not s > 0.0:
        raise ValueError(f"sigma_n must be > 0 (price units per sqrt(year)), got {s!r}")
    t_exp = _num(T, "T")
    if not t_exp > 0.0:
        raise ValueError(f"T must be > 0 (years), got {t_exp!r}")
    k = _num(K, "K")
    x0 = _num(F0, "F0")
    drift = _num(mu, "mu")
    r = _num(financing_rate, "financing_rate")
    tc = _num(transaction_cost, "transaction_cost")
    if tc < 0.0:
        raise ValueError(f"transaction_cost must be >= 0 (price units per unit traded), got {tc!r}")
    counts = _counts(n_rebalances)
    n_p = _int(n_paths, "n_paths", lo=2)
    n_max = max(counts)

    sim = _paths.simulate_paths(x0, t_exp, n_max, n_p, model="abm", mu=drift, sigma=s, measure="P", seed=seed)
    X_all, times = np.asarray(sim.paths), np.asarray(sim.times)
    prem_fv = float(_kernel.price_forward(x0, k, t_exp, s, "call").price)   # futures-style: forward value c(F0)
    premium = prem_fv * math.exp(-r * t_exp)
    pnl, gross, costs = (np.empty((len(counts), n_p)) for _ in range(3))
    for i, n in enumerate(counts):
        idx = np.arange(0, n_max + 1, n_max // n)
        X, t = X_all[:, idx], times[idx]
        tau = t_exp - t[:-1]
        d = _kernel.price_forward(X[:, :-1], k, tau[None, :], s, "call", greeks=True)
        # exact futures tailing (review fix R1-BA-02): the margin on (t_k, t_{k+1}] is paid at t_{k+1} and grown
        # by e^{r(T - t_{k+1})}, so the position is e^{-r(T - t_{k+1})} Phi(d_k)
        grow = np.exp(r * (t_exp - t[1:]))[None, :]
        delta = np.asarray(d.greeks.delta, dtype=np.float64) / grow
        hedge = np.sum(delta * np.diff(X, axis=1) * grow, axis=1)
        payoff = np.maximum(X[:, -1] - k, 0.0)
        g = prem_fv + hedge - payoff
        trades = np.abs(np.diff(delta, axis=1)) * np.exp(r * (t_exp - t[1:-1]))[None, :]
        cost = tc * (np.abs(delta[:, 0]) * math.exp(r * t_exp) + np.sum(trades, axis=1) + np.abs(delta[:, -1]))
        gross[i], costs[i], pnl[i] = g, cost, g - cost
    sd = np.std(pnl, axis=1, ddof=1)
    flags = []
    if tc == 0.0:
        flags.append("costs_not_booked: transaction_cost = 0 (declared; plan §5.3)")
    sim_diag = dict(sim.diagnostics)
    return {
        "n_rebalances": np.array(counts, dtype=np.int64),
        "pnl": _ro(pnl), "gross_pnl": _ro(gross), "costs": _ro(costs),
        "mean_pnl": _ro(pnl.mean(axis=1)), "sd_pnl": _ro(sd), "se_mean_pnl": _ro(sd / math.sqrt(n_p)),
        "mean_gross_pnl": _ro(gross.mean(axis=1)),
        "se_mean_gross_pnl": _ro(np.std(gross, axis=1, ddof=1) / math.sqrt(n_p)),
        "mean_costs": _ro(costs.mean(axis=1)), "premium": premium,
        "inputs": {"sigma_n": s, "T": t_exp, "K": k, "F0": x0, "mu": drift, "financing_rate": r,
                   "transaction_cost": tc, "n_paths": n_p},
        "costs_booked": tc > 0.0, "flags": tuple(flags), "measure": "P", "pricing_measure": Q_MEASURE,
        "tag": "[X] project extension (not in the 1900 paper)", "units": dict(_HEDGE_UNITS),
        "diagnostics": {"seed": sim_diag.get("seed"), "seed_drawn": sim_diag.get("seed_drawn"),
                        "scheme": sim_diag.get("scheme"), "n_steps": n_max, "drift": drift,
                        "underlying": "futures-style price X (zero cost of carry); variation margin financed at r"},
    }
