"""Synthetic identification worlds (Track A lab A6): BS world, linear spot-vol world, Heston world, planted
exposures.

Purpose [H] (design) / [M] (components)
    Ground-truth panels on which the identification regressions (``attribution.identification``) must, or
    need not, recover the Greek loadings (spec §6 A6, catalog GV.C11). Paths are P paths with an explicit
    drift ``mu``; option values are model prices; every generator records its seed (R3), streams and layout.

Worlds
    BS world (``simulate_bs_world``): n contracts, each on its own GBM spot path from S0 (exact log-normal
    steps): K/S0 ~ U(lo, hi) (``moneyness=(lo, hi)``), tau0 drawn uniformly from ``taus_sessions``, sigma
    constant; ln S_{j+1} = ln S_j + (mu - sigma^2/2) dt_j + sigma sqrt(dt_j) Z_j. Calls priced by
    ``greeks.bsm.price`` at sigma, iv = sigma stored exactly (ID4). Trading clock (default; ID3): a session
    is 1/A year (A = ``core.daycount.SESSIONS_PER_YEAR``) split into ``steps_per_session`` equal steps; the
    "overnight" gap (close -> next open) carries ``overnight_fraction`` f of a session's variance and
    decrements tau by f sessions (required when "overnight" is requested); without f the overnight gap
    carries no trading time. Calendar clock: every increment and the tau decrement by ACT/365F wall time.
    Rows per contract: the open t0 and the end of each requested horizon ("5min", "1h": the intraday step
    that ends there; "1d": the next open, 1 + f sessions later; "overnight": the close and the next open).
    Optional bid-ask noise (GV.C11 gap): V observed = max(V_model + U(-hs, hs), 0) (the floored count is
    recorded), bid = max(V_model - hs, 0), ask = V_model + hs.
    Streams (R3): ``make_rng(seed)[0].spawn(3)`` -> (moneyness, tau draws, path normals); the normals are one
    (n, n_steps) row-major call; the noise, when hs > 0, comes from a fourth child (``.spawn(1)`` after the
    three, i.e. ``spawn(4)[3]``), so hs never changes the paths.
    Layout: one session per calendar day (open 14:30 UTC, ``session_minutes`` long) from the epoch
    2026-01-05; contract i starts on session floor(i * n_start / n), n_start = min(n, 20) (staggered starts
    give the trailing R5 estimates a history; the paths are independent either way).
Linear spot-vol world (``simulate_linear_spot_vol_world``; R2 / R6 ground truth, ID5): per bucket (K/S0 in
    ``moneyness``, tau in ``taus_sessions``) and per relative move x in ``moves`` a contract observed at t0
    (S0, sigma0, tau) and at t0 + dt (S0 (1 + x), sigma0 + s x + eta, tau - dt): dsigma = s dS/S0 + eta, eta ~
    N(0, eta_sd^2) (bucket-major, one ``standard_normal((n_buckets, n_moves))`` call; eta_sd = 0 is the
    deterministic world). Prices by ``greeks.bsm.price``; trading clock with dt in years.
Heston world (``simulate_heston_world``; A6 step 2, reported as found, ID7): ``heston.simulate_paths(params,
    S0, T, n_steps, n_paths, mu=mu, measure="P", r, q, lam=lam, store="full", seed)`` on the trading clock
    (78 five-minute steps per session; T = the longest horizon); contracts strikes x taus on every path;
    repriced by ``heston.price_grid`` with the Q-labelled side (params if Q, else ``HestonParams.from_p``)
    at the path's (S, v), converted to BS IV by ``vol.implied.implied_vol`` (reshaped; not R1); V / iv
    labelled "Q-model:heston", S "P". P-labelled params carry lam (lam must be None); Q-labelled params need
    lam for the P dynamics (``simulate_paths``' rule). Path p starts on session floor(p n_start / n_paths)
    of the synthetic calendar (as the BS world; the paths are independent and all start at S0, v0).
Planted exposures (``planted_exposure_panel``; ID-G8): per bucket B, y = sum_k c_kB x_kB + noise_sd e,
    x ~ N(0, 1) of shape (B, n, k) then e ~ N(0, 1) of shape (B, n) from ``make_rng(seed)[0]``; a PairSet of
    kind "planted" labelled "P" throughout (a synthetic regression fixture).

Labels (ID8): synthetic panels S -> ("P",); V, iv (and bid / ask) -> ("Q",) for the BS and linear worlds,
    ("Q-model:heston",) for the Heston world. Units: currency per share, decimal vols, years on the clock,
    sessions for ``trading_time`` / ``trading_tau``.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.6, §6 A6, §7.2 P12; catalog GV.C11; Phase 8 interface
    contract §0.3 ID3-ID5, ID7, ID8, §7.1, §7.2 (ID-G3, ID-G4, ID-G5, ID-G8, ID-G9); ERRATA GV-05, GV-12, GV-30.

Limitations
    * One independent path per contract (BS world): no cross-sectional spot correlation; intraday seasonality,
      jumps and discrete dividends are absent. The default layout glues sessions (one per calendar day).
    * The Heston world prices on the CF grid per state (the bottleneck, A6 "performance"); IV failures are NaN
      and their pairs are dropped by ``build_pairs`` (counted). No "overnight" horizon there (no declared
      fraction in the signature: requesting it raises naming horizons).
    * The linear world is a deterministic laboratory (no drift); its eta is independent of dS by design.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from .._util.arrays import as_real_array
from .._util.rng import DEFAULT_SEED, make_rng
from ..core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR
from .panel import HORIZON_NAMES, SURVIVORSHIP_NOTE, AttributionPanel, PairSet

__all__ = ["SYNTHETIC_EPOCH", "STEPS_PER_SESSION", "simulate_bs_world", "simulate_linear_spot_vol_world",
           "simulate_heston_world", "planted_exposure_panel"]

#: open of session 0 of the synthetic calendar (UTC; 09:30 New York standard time)
SYNTHETIC_EPOCH = np.datetime64("2026-01-05T14:30:00", "ns")
#: five-minute steps of a 390-minute session (the Heston world's grid)
STEPS_PER_SESSION = 78
_N_START = 20
_NS_PER_MINUTE = 60_000_000_000
_DAY_MINUTES = 1440.0
_MIN_PER_YEAR_CAL = _DAY_MINUTES * DAYS_PER_YEAR


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _num(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False, hi: float | None = None) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lo is not None and (v < lo or (lo_open and v == lo)):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    if hi is not None and v >= hi:
        raise ValueError(f"{name} must be < {hi:g}, got {v!r}")
    return v


def _int(x: Any, name: str, lo: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {lo}, got {_short(x)}")
    if int(x) < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {int(x)}")
    return int(x)


def _vec(x: Any, name: str, *, positive: bool = False) -> np.ndarray:
    if isinstance(x, (bool, np.bool_, str, bytes)):
        raise ValueError(f"{name} must be a 1-D sequence of finite numbers, got {_short(x)}")
    a = np.array(as_real_array(x, name), dtype=np.float64)
    if a.ndim != 1 or a.size < 1:
        raise ValueError(f"{name} must be a non-empty 1-D sequence, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    if positive and np.any(a <= 0.0):
        raise ValueError(f"{name} must be > 0")
    return a


def _horizons(h: Any, allowed: Sequence[str]) -> tuple[str, ...]:
    if isinstance(h, str) or not isinstance(h, Sequence) or not h:
        raise ValueError(f"horizons must be a non-empty tuple of names from {tuple(allowed)}, got {_short(h)}")
    out = tuple(h)
    bad = [x for x in out if not isinstance(x, str) or x not in allowed]
    if bad or len(set(out)) != len(out):
        raise ValueError(f"horizons must be unique names from {tuple(allowed)}, got {out}")
    return out


def _bsm_call(S, K, T, r, sigma, q):
    from ..greeks import bsm

    return np.asarray(bsm.price(S, K, T, r, sigma, q, "call").price, dtype=np.float64)


def _ns(minutes: np.ndarray | float) -> np.ndarray:
    return np.round(np.asarray(minutes, dtype=np.float64) * _NS_PER_MINUTE).astype(np.int64)


# --------------------------------------------------------------------------------------------- #
# BS world
# --------------------------------------------------------------------------------------------- #
def simulate_bs_world(*, n, sigma, mu, r, q, S0, moneyness, taus_sessions, horizons, steps_per_session,
                      session_minutes=390.0, overnight_fraction=None, half_spread=0.0, clock="trading",
                      seed=DEFAULT_SEED) -> AttributionPanel:
    """Constant-sigma Black-Scholes world (module docstring): n call contracts on independent GBM paths, rows
    at the open and at the end of each requested horizon; P paths (explicit ``mu``), Q prices, iv = sigma.

    ``moneyness`` = (lo, hi) for K/S0 ~ U(lo, hi); ``taus_sessions`` the tau choices at t0 (sessions);
    ``horizons`` names from ("5min", "1h", "1d", "overnight"); ``steps_per_session`` steps of
    session_minutes / steps_per_session minutes (each intraday horizon must be a whole number of steps);
    ``overnight_fraction`` f in (0, 1] (trading clock; required with "overnight"); ``half_spread`` >= 0
    (price units); ``clock`` "trading" | "calendar"; ``seed`` per R3. Returns an ``AttributionPanel``.
    """
    n = _int(n, "n", 2)
    sigma = _num(sigma, "sigma", lo=0.0, lo_open=True)
    mu = _num(mu, "mu")
    r = _num(r, "r")
    q = _num(q, "q")
    S0 = _num(S0, "S0", lo=0.0, lo_open=True)
    mon = _vec(moneyness, "moneyness", positive=True)
    if mon.size != 2 or not mon[0] < mon[1]:
        raise ValueError(f"moneyness must be (lo, hi) with 0 < lo < hi (K/S0 ~ U(lo, hi)), got {mon.tolist()}")
    taus = _vec(taus_sessions, "taus_sessions", positive=True)
    hz = _horizons(horizons, HORIZON_NAMES)
    sps = _int(steps_per_session, "steps_per_session", 1)
    smin = _num(session_minutes, "session_minutes", lo=0.0, lo_open=True, hi=_DAY_MINUTES)
    if clock not in ("trading", "calendar"):
        raise ValueError(f"clock must be 'trading' or 'calendar', got {_short(clock)}")
    hs = _num(half_spread, "half_spread", lo=0.0)
    f = None
    if overnight_fraction is not None:
        if clock != "trading":
            raise ValueError("overnight_fraction applies to the trading clock only (the calendar clock uses the "
                             "wall-time gap)")
        f = _num(overnight_fraction, "overnight_fraction", lo=0.0, lo_open=True)
        if f > 1.0:
            raise ValueError(f"overnight_fraction must lie in (0, 1], got {f!r}")
    elif "overnight" in hz and clock == "trading":
        raise ValueError("overnight_fraction is required when 'overnight' is requested on the trading clock "
                         "(the declared variance fraction of one session, GV.C11)")
    step_min = smin / sps
    idx_of = {}
    for h in hz:
        if h in ("5min", "1h"):
            want = 5.0 if h == "5min" else 60.0
            k = want / step_min
            if abs(k - round(k)) > 1e-9 or round(k) < 1 or round(k) > sps:
                raise ValueError(f"steps_per_session: the {h!r} horizon must be a whole number of steps of "
                                 f"{step_min:g} minutes within the session")
            idx_of[h] = int(round(k))
    gap = clock == "calendar" or f is not None
    n_intraday = sps if ("1d" in hz or "overnight" in hz) else max(idx_of.values())
    n_steps = n_intraday + (1 if gap and ("1d" in hz or "overnight" in hz) else 0)
    A = float(SESSIONS_PER_YEAR)
    # per-step year fractions and trading-clock / wall offsets of every step end
    if clock == "trading":
        dt_steps = np.full(n_steps, 1.0 / (sps * A))
        if n_steps > n_intraday:
            dt_steps[-1] = f / A
    else:
        dt_steps = np.full(n_steps, step_min / _MIN_PER_YEAR_CAL)
        if n_steps > n_intraday:
            dt_steps[-1] = (_DAY_MINUTES - smin) / _MIN_PER_YEAR_CAL
    # row offsets: name -> step index (0 = open); "next_open" = n_steps when there is a gap step
    need = {0}
    for h in hz:
        if h in idx_of:
            need.add(idx_of[h])
        else:
            need.add(n_steps)                    # next open (1d end; overnight end)
            if h == "overnight":
                need.add(n_intraday)             # the close
    steps = np.array(sorted(need), dtype=np.int64)
    next_open = n_steps if ("1d" in hz or "overnight" in hz) else None
    # wall minutes and trading sessions of each stored step
    wall_min = np.where(steps == next_open, _DAY_MINUTES, steps * step_min) if next_open is not None \
        else steps * step_min
    sess = np.where(steps <= n_intraday, steps / sps, 1.0 + (f or 0.0)) if next_open is not None else steps / sps
    rng, info = make_rng(seed)
    c_m, c_t, c_z = rng.spawn(3)
    kos = c_m.uniform(mon[0], mon[1], n)
    tau_s = c_t.choice(taus, n)
    Z = c_z.standard_normal((n, n_steps))
    noise = None
    if hs > 0.0:
        c_e = rng.spawn(1)[0]
        noise = c_e.uniform(-hs, hs, (n, steps.size))
    incr = (mu - 0.5 * sigma * sigma) * dt_steps + sigma * np.sqrt(dt_steps) * Z
    logS = np.concatenate([np.zeros((n, 1)), np.cumsum(incr, axis=1)], axis=1)
    S = S0 * np.exp(logS[:, steps])                                  # (n, n_rows_per_contract)
    K = S0 * kos
    max_sess = float(sess.max())
    if np.any(tau_s - max_sess <= 0.0):
        raise ValueError("taus_sessions must exceed the longest horizon (sessions) so every row is before expiry")
    start = (np.arange(n) * min(n, _N_START)) // n                   # staggered start sessions
    if clock == "trading":
        cyc = 1.0 + (f or 0.0)                                        # sessions per calendar day
        tt = start[:, None] * cyc + sess[None, :]
        ttau = tau_s[:, None] - sess[None, :]
        T_years = ttau / A
        expiry_min = start * _DAY_MINUTES + np.ceil(tau_s / cyc) * _DAY_MINUTES + smin
    else:
        tt = ttau = None
        expiry_min = start * _DAY_MINUTES + tau_s * _DAY_MINUTES
        T_years = (expiry_min[:, None] - (start[:, None] * _DAY_MINUTES + wall_min[None, :])) / _MIN_PER_YEAR_CAL
    Vm = _bsm_call(S, K[:, None], T_years, r, sigma, q)
    ts_ns = SYNTHETIC_EPOCH.astype(np.int64) + _ns(start[:, None] * _DAY_MINUTES + wall_min[None, :])
    exp_ns = SYNTHETIC_EPOCH.astype(np.int64) + _ns(expiry_min)
    nr = steps.size
    cid = np.array([f"BSW{i:05d}C" for i in range(n)], dtype=object)
    und = np.array([f"BSW{i:05d}" for i in range(n)], dtype=object)
    cols = {"ts": ts_ns.reshape(-1), "contract_id": np.repeat(cid, nr), "underlying": np.repeat(und, nr),
            "K": np.repeat(K, nr), "expiry": np.repeat(exp_ns, nr), "S": S.reshape(-1), "Vm": Vm.reshape(-1)}
    if tt is not None:
        cols["tt"] = tt.reshape(-1)
        cols["ttau"] = ttau.reshape(-1)
    n_floored = 0
    if noise is not None:
        v_obs = Vm + noise
        n_floored = int(np.count_nonzero(v_obs < 0.0))
        cols["V"] = np.maximum(v_obs, 0.0).reshape(-1)
        cols["bid"] = np.maximum(Vm - hs, 0.0).reshape(-1)
        cols["ask"] = (Vm + hs).reshape(-1)
    else:
        cols["V"] = cols["Vm"]
    o = np.argsort(cols["ts"], kind="stable")
    lab = ("Q",)
    measures = {"S": ("P",), "V": lab, "iv": lab}
    if noise is not None:
        measures.update(bid=lab, ask=lab)
    diag = {**info, "world": "bs", "streams": {"moneyness": "make_rng(seed)[0].spawn(3)[0]",
                                                "tau": "make_rng(seed)[0].spawn(3)[1]",
                                                "path_normals": "make_rng(seed)[0].spawn(3)[2], (n, n_steps)",
                                                "noise": "make_rng(seed)[0].spawn(4)[3] (only when half_spread > 0)"},
            "n": n, "n_steps": n_steps, "sigma": sigma, "mu": mu, "r": r, "q": q, "S0": S0,
            "moneyness_K_over_S0": (float(mon[0]), float(mon[1])), "taus_sessions": tuple(float(t) for t in taus),
            "horizons": hz, "steps_per_session": sps, "session_minutes": smin, "step_minutes": step_min,
            "overnight_fraction": f, "half_spread": hs, "n_floored": n_floored, "clock": clock,
            "sessions_per_year": A, "n_start_sessions": int(min(n, _N_START)),
            "layout": "one session per calendar day from SYNTHETIC_EPOCH (open 14:30 UTC); staggered starts",
            "iv": "sigma stored exactly (ID4)", "drift": "explicit mu (P paths); prices under Q at sigma",
            "survivorship": SURVIVORSHIP_NOTE, "n_dropped": 0, "source": "simulate_bs_world"}
    return AttributionPanel(ts=cols["ts"][o].astype("datetime64[ns]"), tz="UTC", underlying=cols["underlying"][o],
                            contract_id=cols["contract_id"][o], cp=np.ones(n * nr, dtype=np.int8), K=cols["K"][o],
                            expiry=cols["expiry"][o].astype("datetime64[ns]"), S=cols["S"][o], V=cols["V"][o],
                            price_type="mid", iv=np.full(n * nr, sigma), r=r, b=r - q,
                            bid=cols["bid"][o] if noise is not None else None,
                            ask=cols["ask"][o] if noise is not None else None,
                            trading_time=cols["tt"][o] if tt is not None else None,
                            trading_tau=cols["ttau"][o] if tt is not None else None,
                            measures=measures, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# linear spot-vol world
# --------------------------------------------------------------------------------------------- #
def _offset_minutes(u_sessions: float, session_minutes: float) -> float:
    """Wall offset (minutes) of a trading-clock offset u (sessions) on the one-session-per-day layout:
    whole sessions are whole days, a fraction of a session is that fraction of the session's minutes."""
    whole = math.floor(u_sessions + 1e-12)
    frac = u_sessions - whole
    if abs(frac) < 1e-12:
        frac = 0.0
    return whole * _DAY_MINUTES + frac * session_minutes


def simulate_linear_spot_vol_world(*, s, sigma0, eta_sd, r, q, S0, moves, moneyness, taus_sessions, dt,
                                   seed=DEFAULT_SEED) -> AttributionPanel:
    """Linear spot-vol world (module docstring; ID5): dsigma = s dS/S0 + eta, eta ~ N(0, eta_sd^2).

    ``s`` the spot-vol beta (absolute vol per unit relative move); ``sigma0`` > 0; ``eta_sd`` >= 0 (decimal
    vol per pair; 0 = deterministic); ``moves`` relative spot moves (1-D, each > -1); ``moneyness`` K/S0
    values; ``taus_sessions`` tau choices (sessions, each > dt A); ``dt`` the pair length in years on the
    trading clock; ``seed`` per R3 (recorded even when eta_sd = 0). Non-positive vol at t1 raises naming
    moves. Returns an ``AttributionPanel`` (two rows per contract, trading clock).
    """
    s = _num(s, "s")
    sigma0 = _num(sigma0, "sigma0", lo=0.0, lo_open=True)
    eta_sd = _num(eta_sd, "eta_sd", lo=0.0)
    r = _num(r, "r")
    q = _num(q, "q")
    S0 = _num(S0, "S0", lo=0.0, lo_open=True)
    mv = _vec(moves, "moves")
    if np.any(mv <= -1.0):
        raise ValueError("moves must be > -1 (relative moves; S1 = S0 (1 + x) > 0)")
    mon = _vec(moneyness, "moneyness", positive=True)
    taus = _vec(taus_sessions, "taus_sessions", positive=True)
    dt = _num(dt, "dt", lo=0.0, lo_open=True)
    A = float(SESSIONS_PER_YEAR)
    u = dt * A
    if np.any(taus - u <= 0.0):
        raise ValueError("taus_sessions must exceed dt (in sessions) so the pair ends before expiry")
    rng, info = make_rng(seed)
    nb = mon.size * taus.size
    nm = mv.size
    eta = rng.standard_normal((nb, nm)) * eta_sd
    km = np.repeat(mon, taus.size)                                   # moneyness-major buckets
    kt = np.tile(taus, mon.size)
    K = S0 * km
    dS = S0 * mv
    sig1 = sigma0 + s * mv[None, :] + eta                            # (nb, nm)
    if np.any(sig1 <= 0.0):
        raise ValueError("moves: sigma0 + s x + eta must stay > 0 at t1 (implied vol would be non-positive)")
    smin = 390.0
    off = _offset_minutes(u, smin)
    V0 = _bsm_call(S0, K, kt / A, r, sigma0, q)                       # (nb,)
    V1 = _bsm_call((S0 + dS)[None, :], K[:, None], ((kt - u) / A)[:, None], r, sig1, q)
    n_c = nb * nm
    bi, mj = np.divmod(np.arange(n_c), nm)
    cid = np.array([f"LIN{j:04d}_B{b:03d}" for b, j in zip(bi, mj)], dtype=object)
    und = np.array([f"LIN{j:04d}" for j in mj], dtype=object)
    t0 = SYNTHETIC_EPOCH.astype(np.int64)
    t1 = t0 + int(_ns(off))
    exp_ns = t0 + _ns(np.ceil(kt[bi]) * _DAY_MINUTES + smin)
    ts = np.concatenate([np.full(n_c, t0), np.full(n_c, t1)])
    order = np.argsort(ts, kind="stable")
    rep = lambda a: np.concatenate([a, a])[order]                     # noqa: E731
    S_rows = np.concatenate([np.full(n_c, S0), (S0 + dS)[mj]])[order]
    V_rows = np.concatenate([V0[bi], V1[bi, mj]])[order]
    iv_rows = np.concatenate([np.full(n_c, sigma0), sig1[bi, mj]])[order]
    tt = np.concatenate([np.zeros(n_c), np.full(n_c, u)])[order]
    ttau = np.concatenate([kt[bi], kt[bi] - u])[order]
    diag = {**info, "world": "linear_spot_vol", "streams": {"eta": "make_rng(seed)[0], (n_buckets, n_moves) "
                                                                    "bucket-major"},
            "s": s, "sigma0": sigma0, "eta_sd": eta_sd, "r": r, "q": q, "S0": S0, "dt": dt,
            "moves": tuple(float(x) for x in mv), "moneyness_K_over_S0": tuple(float(x) for x in mon),
            "taus_sessions": tuple(float(x) for x in taus), "bucket_order": "moneyness-major, then tau",
            "clock": "trading", "sessions_per_year": A, "session_minutes": smin, "pair_offset_minutes": off,
            "rule": "dsigma = s dS/S0 + eta (linear in dS/S0: the path along which Gamma_sh is exact, GV-05)",
            "survivorship": SURVIVORSHIP_NOTE, "n_dropped": 0, "source": "simulate_linear_spot_vol_world"}
    return AttributionPanel(ts=ts[order].astype("datetime64[ns]"), tz="UTC", underlying=rep(und),
                            contract_id=rep(cid), cp=np.ones(2 * n_c, dtype=np.int8), K=rep(K[bi]),
                            expiry=rep(exp_ns).astype("datetime64[ns]"), S=S_rows, V=V_rows, price_type="mid",
                            iv=iv_rows, r=r, b=r - q, trading_time=tt, trading_tau=ttau,
                            measures={"S": ("P",), "V": ("Q",), "iv": ("Q",)}, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Heston world
# --------------------------------------------------------------------------------------------- #
def simulate_heston_world(*, params, lam=None, mu, r, q, S0, strikes, taus, horizons, n_paths,
                          seed=DEFAULT_SEED) -> AttributionPanel:
    """Heston (rho < 0) world (module docstring; A6 step 2): P paths by ``heston.simulate_paths`` on the
    trading clock, contracts ``strikes`` x ``taus`` (years at t0 on the trading clock, each longer than the
    longest horizon) on every path, repriced by ``heston.price_grid`` (Q side) and inverted to BS IV.
    ``horizons`` names from ("5min", "1h", "1d"); ``n_paths`` >= 1; ``seed`` per R3. Returns an
    ``AttributionPanel`` with V / iv labelled "Q-model:heston" and S "P"."""
    from ..models import heston
    from ..vol.implied import implied_vol

    mu = _num(mu, "mu")
    r = _num(r, "r")
    q = _num(q, "q")
    S0 = _num(S0, "S0", lo=0.0, lo_open=True)
    Ks = _vec(strikes, "strikes", positive=True)
    Ts = _vec(taus, "taus", positive=True)
    if isinstance(horizons, Sequence) and not isinstance(horizons, str) and "overnight" in tuple(horizons):
        raise ValueError("horizons: the Heston world has no overnight gap (no declared overnight fraction); "
                         "use '5min', '1h' or '1d'")
    hz = _horizons(horizons, ("5min", "1h", "1d"))
    n_paths = _int(n_paths, "n_paths", 1)
    A = float(SESSIONS_PER_YEAR)
    sps = STEPS_PER_SESSION
    steps_of = {"5min": 1, "1h": 12, "1d": sps}
    n_steps = max(steps_of[h] for h in hz)
    T = n_steps / (sps * A)
    if np.any(Ts - T <= 0.0):
        raise ValueError("taus must exceed the longest horizon (years on the trading clock)")
    paths = heston.simulate_paths(params, S0, T, n_steps, n_paths, mu=mu, measure="P", r=r, q=q, lam=lam,
                                  store="full", seed=seed)
    pp = paths.params
    if isinstance(params, heston.HestonParams) and params.measure != "P":
        pq = params                                                   # the caller's Q side, unchanged
    else:
        pq = pp if pp.measure != "P" else heston.HestonParams.from_p(
            kappa=pp.kappa, theta=pp.theta, lam=pp.lam, xi=pp.xi, rho=pp.rho, v0=pp.v0, provenance=pp.provenance)
    steps = np.array(sorted({0} | {steps_of[h] for h in hz}), dtype=np.int64)
    S_st = np.asarray(paths.S)[:, steps]                              # (P, nt)
    v_st = np.maximum(np.asarray(paths.v)[:, steps], 1e-12)           # truncated variance as the state
    nK, nT, nt = Ks.size, Ts.size, steps.size
    Sg = np.broadcast_to(S_st[:, :, None, None], (n_paths, nt, nK, nT))
    vg = np.broadcast_to(v_st[:, :, None, None], (n_paths, nt, nK, nT))
    Kg = np.broadcast_to(Ks[None, None, :, None], (n_paths, nt, nK, nT))
    u = steps / sps                                                   # sessions elapsed
    Tg = np.broadcast_to((Ts[None, None, None, :] - (u / A)[None, :, None, None]), (n_paths, nt, nK, nT))
    pr = heston.price_grid(Sg.reshape(-1), Kg.reshape(-1), Tg.reshape(-1), r, q, "call", params=pq,
                           v0=vg.reshape(-1))
    V = np.asarray(pr.price, dtype=np.float64).reshape(-1)
    iv = np.atleast_1d(np.asarray(implied_vol(V, Sg.reshape(-1), Kg.reshape(-1), Tg.reshape(-1), r, q, "call"),
                                  dtype=np.float64)).reshape(-1)
    n_iv_nan = int(np.count_nonzero(np.isnan(iv)))
    pi, ti, ki, Ti = np.unravel_index(np.arange(V.size), (n_paths, nt, nK, nT))
    off_min = np.array([_offset_minutes(float(x), 390.0) for x in u])
    start = (pi * min(n_paths, _N_START)) // n_paths                 # staggered start sessions (R5 history)
    ts_ns = SYNTHETIC_EPOCH.astype(np.int64) + _ns(start * _DAY_MINUTES + off_min[ti])
    exp_ns = SYNTHETIC_EPOCH.astype(np.int64) + _ns(start * _DAY_MINUTES + np.ceil(Ts[Ti] * A) * _DAY_MINUTES
                                                    + 390.0)
    cid = np.array([f"HSW{a:04d}_K{b:02d}_T{c:02d}" for a, b, c in zip(pi, ki, Ti)], dtype=object)
    und = np.array([f"HSW{a:04d}" for a in pi], dtype=object)
    o = np.argsort(ts_ns, kind="stable")
    tt = start + u[ti]
    ttau = Ts[Ti] * A - u[ti]
    lab = ("Q-model:heston",)
    diag = {**{k: v for k, v in paths.diagnostics.items() if k in ("seed", "seed_drawn", "streams", "n_paths",
                                                                   "n_steps", "feller_satisfied", "warnings")},
            "world": "heston", "mu": mu, "r": r, "q": q, "S0": S0, "lam": lam,
            "params_simulated": {"kappa": pp.kappa, "theta": pp.theta, "xi": pp.xi, "rho": pp.rho, "v0": pp.v0,
                                 "measure": pp.measure},
            "params_pricing": {"kappa": pq.kappa, "theta": pq.theta, "xi": pq.xi, "rho": pq.rho, "v0": pq.v0,
                               "measure": pq.measure},
            "strikes": tuple(float(k) for k in Ks), "taus_years": tuple(float(t) for t in Ts), "horizons": hz,
            "clock": "trading", "sessions_per_year": A, "steps_per_session": sps, "session_minutes": 390.0,
            "n_iv_nan": n_iv_nan, "repricing": "heston.price_grid (Q side) -> vol.implied.implied_vol",
            "state_variance_floor": 1e-12, "note": "results reported as found, never asserted (ID7)",
            "survivorship": SURVIVORSHIP_NOTE, "n_dropped": 0, "source": "simulate_heston_world"}
    return AttributionPanel(ts=ts_ns[o].astype("datetime64[ns]"), tz="UTC", underlying=und[o], contract_id=cid[o],
                            cp=np.ones(V.size, dtype=np.int8), K=Ks[ki][o],
                            expiry=exp_ns[o].astype("datetime64[ns]"), S=S_st[pi, ti][o],
                            V=np.maximum(V, 0.0)[o], price_type="mid", iv=iv[o], r=r, b=r - q,
                            trading_time=tt[o], trading_tau=ttau[o], measures={"S": ("P",), "V": lab, "iv": lab},
                            diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# planted exposures
# --------------------------------------------------------------------------------------------- #
def planted_exposure_panel(*, loadings, n_per_bucket, noise_sd, seed=DEFAULT_SEED) -> PairSet:
    """Planted-exposure regression fixture (module docstring; ID-G8): loadings (B, k) (1-D -> (B, 1)), y_B =
    x_B c_B + noise_sd e_B with x (B, n, k) then e (B, n) standard normal from ``make_rng(seed)[0]``.
    Returns a ``PairSet`` of kind "planted" (one horizon "planted"; fields y, x (B n, k), bucket), labelled
    "P" throughout."""
    if isinstance(loadings, (bool, np.bool_, str, bytes)):
        raise ValueError(f"loadings must be a finite (B, k) array, got {_short(loadings)}")
    c = np.array(as_real_array(loadings, "loadings"), dtype=np.float64)
    if c.ndim == 1:
        c = c[:, None]
    if c.ndim != 2 or c.shape[0] < 1 or c.shape[1] < 1:
        raise ValueError(f"loadings must be (B, k) with B, k >= 1, got shape {c.shape}")
    if not np.all(np.isfinite(c)):
        raise ValueError("loadings must be finite")
    n = _int(n_per_bucket, "n_per_bucket", 2)
    sd = _num(noise_sd, "noise_sd", lo=0.0)
    rng, info = make_rng(seed)
    B, k = c.shape
    x = rng.standard_normal((B, n, k))
    e = rng.standard_normal((B, n))
    y = np.einsum("bnk,bk->bn", x, c) + sd * e
    pairs = {"y": y.reshape(-1), "x": x.reshape(B * n, k), "bucket": np.repeat(np.arange(B), n).astype(np.int64)}
    diag = {**info, "world": "planted", "loadings": c, "n_per_bucket": n, "noise_sd": sd,
            "streams": "make_rng(seed)[0]: x (B, n, k) then e (B, n), standard normal",
            "survivorship": SURVIVORSHIP_NOTE, "panel_world": "planted"}
    return PairSet(horizons=("planted",), pairs={"planted": pairs}, moneyness_edges=np.array([0.0, 1.0]),
                   maturity_edges=np.arange(B + 1, dtype=np.float64), bucket_keys=tuple((0, b) for b in range(B)),
                   overlap={"planted": 1}, n_dropped={"planted": 0}, clock="trading",
                   sessions_per_year=float(SESSIONS_PER_YEAR), kind="planted",
                   measures={"y": ("P",), "x": ("P",)}, diagnostics=diag)
