"""Independent golden oracle for the Phase 8 Greeks labs (contract §1.4, sub-gate G0-greeks; unblocks B7
``greeks.regimes``, the shadow surfaces of ``greeks.surfaces`` and the G1-G4 figure data).

Purpose
    Every golden of contract §8.2 (GR-G1 ... GR-G11) comes from this module (or from in-test scipy), never
    from ``dlab.greeks``, ``dlab.exposure`` or ``dlab.viz``. It is a plain numpy / scipy transcription of the
    G0 reader scripts ``p8_design/greeks_labs/g_bsm.py`` and ``g_regimes2.py``: its own generalized BSM in
    cost-of-carry form (Haug's (S, K, tau, r, b, sigma) parametrisation, a different algebra from the
    ``_p6_oracle.greeks_ladder`` q-form, which validates it), the Helvia display trio, the GV-04 flip
    heuristic, the G4 timeline argmax and band-max, shadow Greeks and the closed-form shadow-gamma sign band.
    Validated by ``tests/infra/test_p8_oracle_greeks.py``.

Models and equations (w = +1 call, -1 put; b = r - q cost of carry; tau years)
    BSM          v = sigma sqrt(tau), d1 = [ln(S/K) + (b + sigma^2/2) tau]/v, d2 = d1 - v,
                 E = e^{(b - r) tau} (= e^{-q tau}), DF = e^{-r tau}, n the normal pdf, N the cdf;
                 V = w [S E N(w d1) - K DF N(w d2)].
    1st order    delta w E N(w d1); vega S E n(d1) sqrt(tau) (per 1.00 sigma);
                 theta = dV/dt = -dV/dtau = -S E n(d1) sigma/(2 sqrt tau) - w (b - r) S E N(w d1)
                                            - w r K DF N(w d2)   (per year of tau);
                 rho (q fixed, b moves with r; GV-02) w K tau DF N(w d2); epsilon dV/dq = -w S tau E N(w d1);
                 rho_b (b fixed; GV-02) -tau V; dual_delta dV/dK = -w DF N(w d2);
                 dual_gamma d2V/dK2 = DF n(d2)/(K v).
    2nd order    gamma E n(d1)/(S v); vanna -E n(d1) d2/sigma; volga vega d1 d2/sigma;
                 charm = -d(delta)/dtau = -E [n(d1) (b/v - d2/(2 tau)) + w (b - r) N(w d1)];
                 veta  = -d(vega)/dtau  = vega [(r - b) + b d1/v - (1 + d1 d2)/(2 tau)].
    3rd order    speed -(gamma/S)(1 + d1/v); zomma gamma (d1 d2 - 1)/sigma;
                 color = -d(gamma)/dtau = gamma [(r - b) + b d1/v + (1 - d1 d2)/(2 tau)];
                 ultima (vega/sigma^2)(d1^2 d2^2 - d1^2 - d2^2 - d1 d2) (GV-16: no singularity at d1 d2 = 0).
    Flip (GV-04) sigma_sigma = vol_point d / sqrt(dt) (d vol points per session, dt = 1/A years);
                 R = (1/2)|Gamma| S^2 sigma^2 dt / (|nu| sigma_sigma sqrt dt) (mean-vs-sd), times sqrt 2 for
                 "sd_vs_sd" (the s.d. of the delta-hedged gamma P&L is sqrt 2 times its mean scale, GV-04(a));
                 single option: nu = Gamma S^2 sigma tau, so R = sigma sqrt(dt)/(2 tau sigma_sigma) and
                 tau* = sigma sqrt(dt)/(2 sigma_sigma) (strike independent; x sqrt 2 for sd_vs_sd); in sessions
                 tau*/dt = sigma/(2 vol_point d) = 9/d at sigma .18. Multi-leg: Gamma, nu summed over legs, the
                 numerator diffusion sigma one declared value (GV-04(c) clarification: a plane only for a flat-
                 sigma common-expiry position).
    Display      N = contracts x m_o signed units, vp = 0.01, A sessions per year, m_f futures multiplier:
                 volga_usd = N volga vp^2; vanna_futures = N vanna vp/m_f; charm_futures = N charm/(A m_f)
                 (tau = sessions/A, so charm per session); hedge flow per +1 vp = -vanna_futures.
    Timeline     |display| curves over sessions at fixed S (G4); argmax index on the sessions grid; band-max
    (GV-34)      M(n) = max over S in K[1 - k, 1 + k] of |display|; normalized curve = curve / its own max;
                 the band-max |charm| grows like 1/tau (GV-03) so its argmax sits on the session floor.
    Shadow       Delta_sh = Delta + (s/S) vega; Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga (GV-05);
                 Gamma_sh/Gamma = 1 - 2 s d2 sqrt(tau) + s^2 tau d1 d2 (any b, r: E cancels).
    Sign band    with x = ln(S/K), b = r = 0, a = s/sigma, c = s sigma tau: Gamma_sh = 0 iff
                 (a x - 1)^2 = c^2/4 - c, i.e. x = (1 +- sqrt(c^2/4 - c))/a (real for s < 0 or s sigma tau >= 4);
                 between the two roots a long option has Gamma_sh < 0 (s < 0).

Units
    Raw calculus Greeks per AGENTS.md (vega per 1.00 sigma, time Greeks per year of the tau argument;
    the labs pass tau = sessions/252, so "per year" is per 252 sessions). Display values as above.

Constants
    ``GOLDENS`` maps each contract §8.2 id of this domain (GR-G1 ... GR-G12) to its setup, its values (computed
    once with this module on numpy 2.5.5 / scipy 1.18.1; ids without oracle values carry an empty mapping),
    provenance label, ERRATA ids, contract section and note. ``tests/infra/test_p8_oracle_greeks.py``
    recomputes every value on both venvs at rtol 1e-11 (argmax indices exactly); tests compare against values
    these functions compute inside the test, never against the contract's printed digits.

Limitations
    Regular domain only: tau > 0, sigma > 0, S > 0, K > 0 (NaN elsewhere; no tau_min clamp, no sigma -> 0
    limit; ``_p6_oracle.greeks_ladder`` has those). ``flip_ratio`` returns NaN where nu == 0. The
    ``narrative_supported`` reading of ``timeline`` is this oracle's own [HEUR] rule (volga argmax at least
    twice the vanna argmax, i.e. "months vs weeks", and charm last); the library's rule may differ and is
    judged on the argmax facts, not on this flag. The band roots use the b = r = 0 closed form only.

Sources: Phase 8 contract §1.4, §8 (GR-G1 ... GR-G12), Appendix A, Appendix B (greeks_labs/g_bsm.py,
g_regimes2.py); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2, §3.5.3, §3.6, §4.2, §4.5; ERRATA GV-02, GV-03,
GV-04 (incl. the Phase 8 GV-04(c) clarification), GV-05, GV-08, GV-16, GV-17, GV-34. [N]
"""
from __future__ import annotations

import math
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.special import ndtr

__all__ = [
    # constants
    "SESSIONS_PER_YEAR", "VOL_POINT", "FLIP_BASES", "FIELDS", "HELVIA", "G1_SESSIONS", "SHADOW_CELLS",
    # BSM
    "bsm_greeks", "bsm_price",
    # flip heuristic
    "sigma_sigma_from_d", "d_from_tau_star", "flip_ratio", "flip_tau", "flip_tau_sessions",
    "option_flip_ratio", "position_flip_ratio",
    # display / Helvia
    "helvia_units", "display_trio", "helvia_grid", "helvia_trio",
    # regimes
    "regime_map", "timeline", "band_timeline", "argmax_ratio_scan",
    # shadow
    "shadow_greeks", "shadow_ratio_closed", "shadow_ratio_grid", "shadow_cell", "shadow_band_roots",
    # goldens
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
]

#: trading sessions per year (own copy; never imports dlab)
SESSIONS_PER_YEAR = 252.0
#: one vol point in decimal vol
VOL_POINT = 0.01
#: flip-ratio bases (contract §8.1)
FLIP_BASES = ("mean_vs_sd", "sd_vs_sd")
#: every field ``bsm_greeks`` returns (raw Greeks, price "V", the extras rho_b / dual_delta / dual_gamma, d1, d2)
FIELDS = ("V", "delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b", "dual_delta", "dual_gamma",
          "vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima", "d1", "d2")
_SQ2PI = math.sqrt(2.0 * math.pi)


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read-only copy, nested mappings included."""
    return MappingProxyType({k: _ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


#: Helvia trio inputs (SPEC_GREEKS §4.2; ERRATA GV-08, GV-17): short 1000 x m_o 100, ES m_f 50, A 252
HELVIA = _ro({
    "K": 7500.0, "sigma": 0.18, "r": 0.0, "b": 0.0, "contracts": -1000.0, "option_multiplier": 100.0,
    "futures_multiplier": 50.0, "A": SESSIONS_PER_YEAR, "S_lo": 7200.0, "S_hi": 7800.0, "n_S": 241,
    "sessions_lo": 1.0, "sessions_hi": 60.0, "n_sessions": 120,
})
#: G1 atlas sessions-to-expiry panels (contract §8.1)
G1_SESSIONS = (60.0, 20.0, 5.0, 1.0)
#: GR-G9 shadow cells (S, sessions) at K 7500, sigma .18, r = b = 0, s -0.8
SHADOW_CELLS = ((7500.0, 5.0), (7350.0, 20.0), (7650.0, 1.0))


# --------------------------------------------------------------------------------------------- #
# A. generalized BSM (cost-of-carry form) through third order
# --------------------------------------------------------------------------------------------- #
def _w(right: Any) -> np.ndarray:
    a = np.asarray(right)
    if a.dtype.kind in "US":
        low = np.char.lower(a.astype(str))
        if not np.all((low == "call") | (low == "put")):
            raise ValueError(f"right must be 'call' or 'put', got {right!r}")
        return np.where(low == "call", 1.0, -1.0)
    w = a.astype(float)
    if not np.all((w == 1.0) | (w == -1.0)):
        raise ValueError(f"numeric right must be +1 or -1, got {right!r}")
    return w


def _out(x: Any, scalar: bool) -> Any:
    x = np.asarray(x, dtype=float)
    return float(x) if scalar else x


def bsm_greeks(S, K, tau, r, b, sigma, right="call") -> dict[str, Any]:
    """Price ``V``, every raw Greek through third order and the extras (see ``FIELDS``) in cost-of-carry
    form (b = r - q). Broadcast over all inputs (``right`` may be an array of "call" / "put" or +-1);
    floats when every input is scalar. Cells outside tau > 0, sigma > 0, S > 0, K > 0 are NaN."""
    w0 = _w(right)
    xs = [np.asarray(x, dtype=float) for x in (S, K, tau, r, b, sigma)] + [w0]
    scalar = all(np.ndim(x) == 0 for x in xs)
    S, K, T, r, b, sig, w = (np.array(a, dtype=float) for a in np.broadcast_arrays(*xs))
    reg = (T > 0.0) & (sig > 0.0) & (S > 0.0) & (K > 0.0)
    with np.errstate(all="ignore"):
        rt = np.sqrt(T)
        v = sig * rt
        d1 = (np.log(S / K) + (b + 0.5 * sig * sig) * T) / v
        d2 = d1 - v
        E = np.exp((b - r) * T)
        DF = np.exp(-r * T)
        n1 = np.exp(-0.5 * d1 * d1) / _SQ2PI
        n2 = np.exp(-0.5 * d2 * d2) / _SQ2PI
        N1, N2 = ndtr(w * d1), ndtr(w * d2)
        V = w * (S * E * N1 - K * DF * N2)
        gamma = E * n1 / (S * v)
        vega = S * E * n1 * rt
        out = {
            "V": V,
            "delta": w * E * N1,
            "gamma": gamma,
            "vega": vega,
            "theta": -S * E * n1 * sig / (2.0 * rt) - w * (b - r) * S * E * N1 - w * r * K * DF * N2,
            "rho": w * K * T * DF * N2,
            "epsilon": -w * S * T * E * N1,
            "rho_b": -T * V,
            "dual_delta": -w * DF * N2,
            "dual_gamma": DF * n2 / (K * v),
            "vanna": -E * n1 * d2 / sig,
            "volga": vega * d1 * d2 / sig,
            "charm": -E * (n1 * (b / v - d2 / (2.0 * T)) + w * (b - r) * N1),
            "veta": vega * ((r - b) + b * d1 / v - (1.0 + d1 * d2) / (2.0 * T)),
            "speed": -gamma / S * (1.0 + d1 / v),
            "zomma": gamma * (d1 * d2 - 1.0) / sig,
            "color": gamma * ((r - b) + b * d1 / v + (1.0 - d1 * d2) / (2.0 * T)),
            "ultima": vega / (sig * sig) * (d1 * d1 * d2 * d2 - d1 * d1 - d2 * d2 - d1 * d2),
            "d1": d1,
            "d2": d2,
        }
    return {k: _out(np.where(reg, x, np.nan), scalar) for k, x in out.items()}


def bsm_price(S, K, tau, r, b, sigma, right="call") -> Any:
    """Price only (``bsm_greeks(...)["V"]``)."""
    return bsm_greeks(S, K, tau, r, b, sigma, right)["V"]


# --------------------------------------------------------------------------------------------- #
# B. flip heuristic (GV-04)
# --------------------------------------------------------------------------------------------- #
def _basis_factor(basis: str) -> float:
    if basis == "mean_vs_sd":
        return 1.0
    if basis == "sd_vs_sd":
        return math.sqrt(2.0)
    raise ValueError(f"basis must be one of {FLIP_BASES}, got {basis!r}")


def sigma_sigma_from_d(d, *, sessions_per_year: float = SESSIONS_PER_YEAR, vol_point: float = VOL_POINT):
    """Annual vol-of-vol from d vol points per session: sigma_sigma = vol_point d sqrt(A)."""
    return np.asarray(d, dtype=float) * vol_point * math.sqrt(sessions_per_year) + 0.0


def flip_ratio(gamma, vega, S, sigma, *, sigma_sigma, dt, basis: str = "mean_vs_sd"):
    """R = (1/2)|Gamma| S^2 sigma^2 dt / (|nu| sigma_sigma sqrt dt), x sqrt 2 for "sd_vs_sd"; NaN at nu == 0."""
    f = _basis_factor(basis)
    G, nu, S, sig, ss = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (gamma, vega, S, sigma,
                                                                                    sigma_sigma)))
    num = 0.5 * np.abs(G) * S * S * sig * sig * dt
    den = np.abs(nu) * ss * math.sqrt(dt)
    with np.errstate(divide="ignore", invalid="ignore"):
        R = f * num / den
    return np.where(den == 0.0, np.nan, R)


def flip_tau(sigma, *, sigma_sigma, dt, basis: str = "mean_vs_sd"):
    """tau* = sigma sqrt(dt)/(2 sigma_sigma) years (x sqrt 2 for "sd_vs_sd")."""
    f = _basis_factor(basis)
    return f * np.asarray(sigma, dtype=float) * math.sqrt(dt) / (2.0 * np.asarray(sigma_sigma, dtype=float))


def flip_tau_sessions(sigma, d, *, basis: str = "mean_vs_sd", sessions_per_year: float = SESSIONS_PER_YEAR,
                      vol_point: float = VOL_POINT):
    """tau* in sessions = sigma/(2 vol_point d) (x sqrt 2 for "sd_vs_sd"); 9/d at sigma .18."""
    dt = 1.0 / sessions_per_year
    ss = sigma_sigma_from_d(d, sessions_per_year=sessions_per_year, vol_point=vol_point)
    return flip_tau(sigma, sigma_sigma=ss, dt=dt, basis=basis) * sessions_per_year


def d_from_tau_star(sigma, sessions, *, basis: str = "mean_vs_sd", vol_point: float = VOL_POINT):
    """d (vol points per session) giving a flip at ``sessions``: sigma/(2 vol_point sessions) (x sqrt 2)."""
    return _basis_factor(basis) * np.asarray(sigma, dtype=float) / (2.0 * vol_point
                                                                   * np.asarray(sessions, dtype=float))


def option_flip_ratio(S, K, sessions, r, b, sigma, right="call", *, d, basis: str = "mean_vs_sd",
                      sessions_per_year: float = SESSIONS_PER_YEAR):
    """R of one option from its own Greeks at tau = sessions/A (broadcast)."""
    dt = 1.0 / sessions_per_year
    g = bsm_greeks(S, K, np.asarray(sessions, dtype=float) / sessions_per_year, r, b, sigma, right)
    ss = sigma_sigma_from_d(d, sessions_per_year=sessions_per_year)
    return flip_ratio(g["gamma"], g["vega"], S, sigma, sigma_sigma=ss, dt=dt, basis=basis)


def position_flip_ratio(S, legs: Sequence[tuple], *, sigma: float, d: float, r: float = 0.0, b: float = 0.0,
                        basis: str = "mean_vs_sd", sessions_per_year: float = SESSIONS_PER_YEAR):
    """R of a multi-leg position: legs are (K, sigma_leg, weight, sessions, right) tuples (right optional,
    default "call"); Gamma and nu are summed with the weights; the numerator diffusion uses ``sigma``."""
    S = np.asarray(S, dtype=float)
    G = np.zeros_like(S)
    nu = np.zeros_like(S)
    for leg in legs:
        K, s_leg, wt, sess = leg[:4]
        right = leg[4] if len(leg) > 4 else "call"
        g = bsm_greeks(S, K, sess / sessions_per_year, r, b, s_leg, right)
        G = G + wt * g["gamma"]
        nu = nu + wt * g["vega"]
    ss = sigma_sigma_from_d(d, sessions_per_year=sessions_per_year)
    return flip_ratio(G, nu, S, sigma, sigma_sigma=ss, dt=1.0 / sessions_per_year, basis=basis)


def regime_map(S_grid, K, r, b, sigma, right="call", *, sessions_grid, d, basis: str = "mean_vs_sd",
               sessions_per_year: float = SESSIONS_PER_YEAR) -> dict[str, Any]:
    """Single-option regime map: R on the (n_y, n_S) grid (rows sessions, columns S), the flip line (sessions,
    one value: strike independent) and the mask ``gamma_dominates`` = R > 1."""
    S = np.asarray(S_grid, dtype=float)
    y = np.asarray(sessions_grid, dtype=float)
    YY, SS = np.meshgrid(y, S, indexing="ij")
    R = option_flip_ratio(SS, K, YY, r, b, sigma, right, d=d, basis=basis, sessions_per_year=sessions_per_year)
    return {"S_grid": S, "sessions_grid": y, "R": R,
            "flip_sessions": float(flip_tau_sessions(sigma, d, basis=basis, sessions_per_year=sessions_per_year)),
            "gamma_dominates": R > 1.0}


# --------------------------------------------------------------------------------------------- #
# C. display trio and the Helvia grid (GV-08, GV-17)
# --------------------------------------------------------------------------------------------- #
def helvia_units() -> float:
    """N = contracts x m_o = -100000 signed units."""
    return HELVIA["contracts"] * HELVIA["option_multiplier"]


def display_trio(g: Mapping[str, Any], *, units: float, futures_multiplier: float,
                 sessions_per_year: float = SESSIONS_PER_YEAR, vol_point: float = VOL_POINT) -> dict[str, Any]:
    """volga_usd = N volga vp^2, vanna_futures = N vanna vp/m_f, charm_futures = N charm/(A m_f)."""
    N, mf, A = float(units), float(futures_multiplier), float(sessions_per_year)
    return {"volga_usd": N * np.asarray(g["volga"]) * vol_point * vol_point,
            "vanna_futures": N * np.asarray(g["vanna"]) * vol_point / mf,
            "charm_futures": N * np.asarray(g["charm"]) / (A * mf)}


def helvia_grid(S: Any = None, sessions: Any = None) -> dict[str, Any]:
    """Raw Greeks and the display trio on the Helvia (n_S, n_sessions) grid, indexing "ij", tau = sessions/A."""
    H = HELVIA
    S = np.linspace(H["S_lo"], H["S_hi"], H["n_S"]) if S is None else np.asarray(S, dtype=float)
    sess = (np.geomspace(H["sessions_lo"], H["sessions_hi"], H["n_sessions"]) if sessions is None
            else np.asarray(sessions, dtype=float))
    SS, NN = np.meshgrid(S, sess, indexing="ij")
    g = bsm_greeks(SS, H["K"], NN / H["A"], H["r"], H["b"], H["sigma"], "call")
    out = {"S": S, "sessions": sess, "SS": SS, "NN": NN, "raw": g}
    out.update(display_trio(g, units=helvia_units(), futures_multiplier=H["futures_multiplier"],
                            sessions_per_year=H["A"]))
    return out


def helvia_trio(flow_sessions: float = 5.0) -> dict[str, Any]:
    """GR-G5 magnitudes: volga min (USD) with its S and sessions, the vanna_futures range, the charm_futures
    range at the first (1-session) column, and the hedge flow per +1 vp (= -vanna_futures) at the grid
    sessions nearest ``flow_sessions`` at the lowest and highest S."""
    h = helvia_grid()
    vo = h["volga_usd"]
    i, j = np.unravel_index(int(np.argmin(vo)), vo.shape)
    jf = int(np.argmin(np.abs(h["sessions"] - flow_sessions)))
    flow = -h["vanna_futures"]
    return {"volga_min": float(vo[i, j]), "volga_min_S": float(h["SS"][i, j]),
            "volga_min_sessions": float(h["NN"][i, j]),
            "vanna_futures_min": float(h["vanna_futures"].min()),
            "vanna_futures_max": float(h["vanna_futures"].max()),
            "charm_futures_first_min": float(h["charm_futures"][:, 0].min()),
            "charm_futures_first_max": float(h["charm_futures"][:, 0].max()),
            "flow_sessions": float(h["sessions"][jf]), "flow_index": jf,
            "flow_S_lo": float(flow[0, jf]), "flow_S_hi": float(flow[-1, jf])}


# --------------------------------------------------------------------------------------------- #
# D. G4 timeline (GV-34)
# --------------------------------------------------------------------------------------------- #
_TRIO = (("volga", "volga_usd"), ("vanna", "vanna_futures"), ("charm", "charm_futures"))


def timeline(S: float, *, sessions: Any = None, K: float = 7500.0, sigma: float = 0.18, r: float = 0.0,
             b: float = 0.0, right: Any = "call", units: float | None = None,
             futures_multiplier: float = 50.0, sessions_per_year: float = SESSIONS_PER_YEAR) -> dict[str, Any]:
    """|display| curves of volga / vanna / charm at fixed S over ``sessions`` (default geomspace(.1, 252,
    20001)), their argmax indices and sessions, the normalized curves (own max), the dominant Greek per
    session (largest normalized value; ties to the first of volga, vanna, charm) and the oracle's [HEUR]
    ``narrative_supported`` = argmax volga >= 2 argmax vanna > argmax charm ("months volga, weeks vanna,
    charm last")."""
    n = np.geomspace(0.1, 252.0, 20001) if sessions is None else np.asarray(sessions, dtype=float)
    N = helvia_units() if units is None else float(units)
    g = bsm_greeks(float(S), K, n / sessions_per_year, r, b, sigma, right)
    disp = display_trio(g, units=N, futures_multiplier=futures_multiplier, sessions_per_year=sessions_per_year)
    out: dict[str, Any] = {"sessions": n}
    norm = []
    for name, key in _TRIO:
        c = np.abs(disp[key])
        k = int(np.argmax(c))
        out[name] = c
        out[f"{name}_argmax_index"] = k
        out[f"{name}_argmax_sessions"] = float(n[k])
        out[f"{name}_max"] = float(c[k])
        out[f"{name}_normalized"] = c / c[k]
        norm.append(c / c[k])
    out["dominant"] = np.array([_TRIO[i][0] for i in np.argmax(np.vstack(norm), axis=0)])
    av, aw, ac = (out[f"{nm}_argmax_sessions"] for nm, _ in _TRIO)
    out["volga_vanna_argmax_ratio"] = av / aw
    out["narrative_supported"] = bool(av >= 2.0 * aw and aw > ac)
    return out


def band_timeline(k: float, *, n_S: int = 401, sessions: Any = None, K: float = 7500.0, sigma: float = 0.18,
                  units: float | None = None, futures_multiplier: float = 50.0,
                  sessions_per_year: float = SESSIONS_PER_YEAR) -> dict[str, Any]:
    """Band-max curves M(n) = max over S in linspace(K(1 - k), K(1 + k), n_S) of |display| (r = b = 0, call)
    on ``sessions`` (default geomspace(.1, 252, 4001)) with argmax indices and sessions."""
    n = np.geomspace(0.1, 252.0, 4001) if sessions is None else np.asarray(sessions, dtype=float)
    N = helvia_units() if units is None else float(units)
    Sb = np.linspace(K * (1.0 - k), K * (1.0 + k), int(n_S))
    SS, NN = np.meshgrid(Sb, n, indexing="ij")
    g = bsm_greeks(SS, K, NN / sessions_per_year, 0.0, 0.0, sigma, "call")
    disp = display_trio(g, units=N, futures_multiplier=futures_multiplier, sessions_per_year=sessions_per_year)
    out: dict[str, Any] = {"sessions": n}
    for name, key in _TRIO:
        M = np.abs(disp[key]).max(axis=0)
        j = int(np.argmax(M))
        out[name] = M
        out[f"{name}_argmax_index"] = j
        out[f"{name}_argmax_sessions"] = float(n[j])
    return out


def argmax_ratio_scan(moneyness: Sequence[float] = (0.95, 0.98, 0.99, 1.01, 1.02, 1.05), *,
                      sessions: Any = None, K: float = 7500.0) -> dict[str, Any]:
    """volga / vanna argmax-sessions ratio at each S/K (GV-34: 0.94-1.04)."""
    ratios = tuple(timeline(K * m, sessions=sessions, K=K)["volga_vanna_argmax_ratio"] for m in moneyness)
    return {"moneyness": tuple(float(m) for m in moneyness), "ratios": ratios,
            "min": float(min(ratios)), "max": float(max(ratios))}


# --------------------------------------------------------------------------------------------- #
# E. shadow Greeks (GV-05)
# --------------------------------------------------------------------------------------------- #
def shadow_greeks(delta, gamma, vega, vanna, volga, *, spot, beta) -> dict[str, Any]:
    """Delta_sh = Delta + (s/S) vega; Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga (broadcast)."""
    D, G, V, Va, Vo, S, s = np.broadcast_arrays(*(np.asarray(x, dtype=float)
                                                  for x in (delta, gamma, vega, vanna, volga, spot, beta)))
    k = s / S
    scalar = all(np.ndim(x) == 0 for x in (delta, gamma, vega, vanna, volga, spot, beta))
    return {"delta_shadow": _out(D + k * V, scalar), "gamma_shadow": _out(G + 2.0 * k * Va + k * k * Vo, scalar)}


def shadow_ratio_closed(d1, d2, tau, beta):
    """Gamma_sh / Gamma = 1 - 2 s d2 sqrt(tau) + s^2 tau d1 d2."""
    d1, d2, tau, s = (np.asarray(x, dtype=float) for x in (d1, d2, tau, beta))
    return 1.0 - 2.0 * s * d2 * np.sqrt(tau) + s * s * tau * d1 * d2


def shadow_ratio_grid(beta: float) -> dict[str, Any]:
    """Gamma_sh/Gamma on the Helvia grid (Greek form and closed form) with its range and negative-cell count."""
    h = helvia_grid()
    g = h["raw"]
    sh = shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=h["SS"], beta=beta)
    ratio = sh["gamma_shadow"] / g["gamma"]
    closed = shadow_ratio_closed(g["d1"], g["d2"], h["NN"] / HELVIA["A"], beta)
    return {"ratio": ratio, "closed": closed, "gamma_shadow": sh["gamma_shadow"],
            "ratio_min": float(ratio.min()), "ratio_max": float(ratio.max()),
            "negative_cells": int(np.count_nonzero(sh["gamma_shadow"] < 0.0))}


def shadow_cell(S: float, sessions: float, beta: float = -0.8, *, right: Any = "call") -> dict[str, float]:
    """GR-G9 cell at the Helvia K, sigma, r = b = 0, tau = sessions/252: raw Gamma / Delta / vega / vanna /
    volga, the shadow pair and the position values N Gamma, N Gamma_sh (gamma_units, N = -100000)."""
    H = HELVIA
    g = bsm_greeks(S, H["K"], sessions / H["A"], H["r"], H["b"], H["sigma"], right)
    sh = shadow_greeks(g["delta"], g["gamma"], g["vega"], g["vanna"], g["volga"], spot=S, beta=beta)
    N = helvia_units()
    return {"gamma": g["gamma"], "delta": g["delta"], "vega": g["vega"], "vanna": g["vanna"],
            "volga": g["volga"], "gamma_shadow": sh["gamma_shadow"], "delta_shadow": sh["delta_shadow"],
            "gamma_units": N * g["gamma"], "gamma_shadow_units": N * sh["gamma_shadow"]}


def shadow_band_roots(tau: float, beta: float = -0.8, sigma: float = 0.18) -> tuple[float, float]:
    """(lo, hi) in x = ln(S/K) where Gamma_sh = 0 (b = r = 0): x = (1 -+ sqrt(c^2/4 - c))/a with a = s/sigma,
    c = s sigma tau; NaN pair when c^2/4 - c < 0 (no sign change). Between the roots Gamma_sh < 0 for s < 0."""
    a = beta / sigma
    c = beta * sigma * tau
    disc = 0.25 * c * c - c
    if a == 0.0 or disc < 0.0:
        return (math.nan, math.nan)
    rt = math.sqrt(disc)
    x1, x2 = (1.0 - rt) / a, (1.0 + rt) / a
    return (min(x1, x2), max(x1, x2))


# --------------------------------------------------------------------------------------------- #
# F. goldens (contract §8.2)
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One contract §8.2 entry of this domain: ``setup`` (inputs), ``values`` (full-precision results computed
    once with this module), provenance ``label``, ``errata`` ids, contract section ``where`` and ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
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


def _t(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, dtype=float).ravel())


_G1_DS = (1.0, 2.25, 3.0)
_G3_S = (7300.0, 7450.0, 7550.0, 7700.0)
_G3_POSITIONS = {
    "spread_flat": ((7400.0, 0.18, 1.0, 4.0), (7600.0, 0.18, -1.0, 4.0)),
    "spread_per_leg": ((7400.0, 0.20, 1.0, 4.0), (7600.0, 0.16, -1.0, 4.0)),
    "calendar": ((7500.0, 0.18, 1.0, 4.0), (7500.0, 0.18, -1.0, 24.0)),
}
_G4_MONEYNESS = (0.95, 1.05)
_G7_KEYS = tuple(k for k in FIELDS if k not in ("d1", "d2"))
_G8_BETAS = (-0.8, -2.0)
_G11_TAUS = (0.25, 1.0, 2.0)


def _helvia_S() -> np.ndarray:
    return np.linspace(HELVIA["S_lo"], HELVIA["S_hi"], HELVIA["n_S"])


def _rc_G1() -> dict:
    sig = 0.18
    return {
        "sigma_sigma": _t(sigma_sigma_from_d(_G1_DS)),
        "tau_star_years_mean": _t(flip_tau(sig, sigma_sigma=sigma_sigma_from_d(_G1_DS), dt=1 / 252.0)),
        "tau_star_sessions_mean": _t(flip_tau_sessions(sig, _G1_DS)),
        "tau_star_sessions_sd": _t(flip_tau_sessions(sig, _G1_DS, basis="sd_vs_sd")),
        "d_for_4_sessions_mean": float(d_from_tau_star(sig, 4.0)),
        "d_for_4_sessions_sd": float(d_from_tau_star(sig, 4.0, basis="sd_vs_sd")),
        "sigma_sigma_2.25": float(sigma_sigma_from_d(2.25)),
    }


def _rc_G2() -> dict:
    S = _helvia_S()
    out = {}
    for n in (2.0, 4.0, 10.0):
        R = option_flip_ratio(S, 7500.0, n, 0.0, 0.0, 0.18, d=2.25)
        out[f"R_{n:g}s"] = (float(R.min()), float(R.max()))
        out[f"closed_{n:g}s"] = float(0.18 * math.sqrt(1 / 252.0)
                                      / (2.0 * n / 252.0 * float(sigma_sigma_from_d(2.25))))
    return out


def _rc_G3() -> dict:
    S = _helvia_S()
    idx = [int(np.argmin(np.abs(S - x))) for x in _G3_S]
    out = {}
    for name, legs in _G3_POSITIONS.items():
        R = position_flip_ratio(S, legs, sigma=0.18, d=2.25)
        out[name] = _t(R[idx])
        if name == "spread_flat":
            out["spread_flat_range"] = (float(R.min()), float(R.max()))
    return out


def _rc_G4() -> dict:
    out: dict = {}
    for m in _G4_MONEYNESS:
        tl = timeline(7500.0 * m)
        out[f"{m:.2f}"] = {f"{nm}_{f}": tl[f"{nm}_{f}"] for nm, _ in _TRIO
                           for f in ("argmax_index", "argmax_sessions", "max")}
        out[f"{m:.2f}"]["narrative_supported"] = tl["narrative_supported"]
    sc = argmax_ratio_scan()
    out["ratio_scan"] = {"ratios": sc["ratios"], "min": sc["min"], "max": sc["max"]}
    bt = band_timeline(0.05)
    out["band_0.05"] = {f"{nm}_{f}": bt[f"{nm}_{f}"] for nm, _ in _TRIO
                        for f in ("argmax_index", "argmax_sessions")}
    return out


def _rc_G5() -> dict:
    return helvia_trio()


def _rc_G7() -> dict:
    out: dict = {}
    for n in G1_SESSIONS:
        for right in ("call", "put"):
            g = bsm_greeks(100.0, 100.0, n / 252.0, 0.0, 0.0, 0.18, right)
            out[f"atm_n{n:g}_{right}"] = {k: g[k] for k in _G7_KEYS}
    for m in (0.9, 1.1):
        for right in ("call", "put"):
            g = bsm_greeks(100.0 * m, 100.0, 20.0 / 252.0, 0.04, 0.03, 0.18, right)
            out[f"SK{m:g}_n20_r.04_b.03_{right}"] = {k: g[k] for k in _G7_KEYS}
    return out


def _rc_G8() -> dict:
    out = {}
    for s in _G8_BETAS:
        r = shadow_ratio_grid(s)
        out[f"s{s:g}"] = {"ratio_min": r["ratio_min"], "ratio_max": r["ratio_max"],
                          "negative_cells": r["negative_cells"]}
    return out


def _rc_G9() -> dict:
    return {f"S{S:g}_n{n:g}": shadow_cell(S, n) for S, n in SHADOW_CELLS}


def _rc_G11() -> dict:
    return {f"tau{t:g}": shadow_band_roots(t) for t in _G11_TAUS}


_RECOMPUTE = {"GR-G1": _rc_G1, "GR-G2": _rc_G2, "GR-G3": _rc_G3, "GR-G4": _rc_G4, "GR-G5": _rc_G5,
              "GR-G7": _rc_G7, "GR-G8": _rc_G8, "GR-G9": _rc_G9, "GR-G11": _rc_G11}
#: ids whose deterministic values ``recompute_golden`` regenerates
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute ``GOLDENS[gid].values`` with this module's functions."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no oracle values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
# computed with the functions above on numpy 2.5.5 / scipy 1.18.1; recomputed on both venvs by
# tests/infra/test_p8_oracle_greeks.py
_STORED: dict[str, dict] = {'GR-G1': {'d_for_4_sessions_mean': 2.25,
           'd_for_4_sessions_sd': 3.181980515339464,
           'sigma_sigma': (0.15874507866387544, 0.3571764269937197, 0.4762352359916263),
           'sigma_sigma_2.25': 0.3571764269937197,
           'tau_star_sessions_mean': (9.0, 4.000000000000001, 3.0),
           'tau_star_sessions_sd': (12.727922061357857, 5.6568542494923815, 4.242640687119286),
           'tau_star_years_mean': (0.03571428571428571, 0.015873015873015876, 0.011904761904761904)},
 'GR-G11': {'tau0.25': (-0.2678824264705252, -0.1821175735294748),
            'tau1': (-0.31190477547292783, -0.13809522452707215),
            'tau2': (-0.3500190385501344, -0.09998096144986558)},
 'GR-G2': {'R_10s': (0.3999999999999998, 0.40000000000000013),
           'R_2s': (1.9999999999999991, 2.000000000000001),
           'R_4s': (0.9999999999999993, 1.0000000000000002),
           'closed_10s': 0.4,
           'closed_2s': 2.0000000000000004,
           'closed_4s': 1.0000000000000002},
 'GR-G3': {'calendar': (0.07658949754526681, 0.3747767488198037, 0.37520585315149585, 0.08649195286079227),
           'spread_flat': (0.9999999999999998, 0.9999999999999996, 0.9999999999999998, 1.0),
           'spread_flat_range': (0.9999999999998749, 1.0000000000000084),
           'spread_per_leg': (0.8573505878565193, 0.4927771430494697, 1.8302990499922351, 1.2467198820848382)},
 'GR-G4': {'0.95': {'charm_argmax_index': 10797,
                    'charm_argmax_sessions': 6.858767510142125,
                    'charm_max': 23.386824327081513,
                    'narrative_supported': False,
                    'vanna_argmax_index': 13725,
                    'vanna_argmax_sessions': 21.58793596191454,
                    'vanna_max': 28.300669454748228,
                    'volga_argmax_index': 13580,
                    'volga_argmax_sessions': 20.396280087469286,
                    'volga_max': 27975.255463860987},
           '1.05': {'charm_argmax_index': 10513,
                    'charm_argmax_sessions': 6.13685969494272,
                    'charm_max': 24.180000646421803,
                    'narrative_supported': False,
                    'vanna_argmax_index': 13213,
                    'vanna_argmax_sessions': 17.66587964255179,
                    'vanna_max': 25.605367498571763,
                    'volga_argmax_index': 13325,
                    'volga_argmax_sessions': 18.457934915810167,
                    'volga_max': 27978.163167481292},
           'band_0.05': {'charm_argmax_index': 0,
                         'charm_argmax_sessions': 0.1,
                         'vanna_argmax_index': 2745,
                         'vanna_argmax_sessions': 21.58793596191454,
                         'volga_argmax_index': 2665,
                         'volga_argmax_sessions': 18.457934915810185},
           'ratio_scan': {'max': 1.0448353147018252,
                          'min': 0.9447999161870976,
                          'ratios': (0.9447999161870976,
                                     0.9790755799200905,
                                     0.9894824808555684,
                                     1.009442720824263,
                                     1.0189746066250907,
                                     1.0448353147018252)}},
 'GR-G5': {'charm_futures_first_max': 244.71561641956106,
           'charm_futures_first_min': -239.22576282027816,
           'flow_S_hi': -20.261470752048936,
           'flow_S_lo': 20.20693903387756,
           'flow_index': 47,
           'flow_sessions': 5.03842770839916,
           'vanna_futures_max': 26.58064031336424,
           'vanna_futures_min': -28.005125734025118,
           'volga_min': -22390.317251856737,
           'volga_min_S': 7800.0,
           'volga_min_sessions': 11.908476904407856},
 'GR-G7': {'SK0.9_n20_r.04_b.03_call': {'V': 0.037513604156339975,
                                        'charm': -0.7226151460133973,
                                        'color': -0.24384610481318336,
                                        'delta': 0.02244074493087297,
                                        'dual_delta': -0.019821534396222276,
                                        'dual_gamma': 0.009471288824513365,
                                        'epsilon': -0.1602910352205212,
                                        'gamma': 0.011692949166065883,
                                        'rho': 0.15731376504938313,
                                        'rho_b': -0.002977270171138093,
                                        'speed': 0.005008169112529189,
                                        'theta': -1.5934382567182688,
                                        'ultima': 193.34617896746272,
                                        'vanna': 0.6095842951625468,
                                        'vega': 1.3530412606447666,
                                        'veta': -45.26479772679242,
                                        'volga': 30.99548662982126,
                                        'zomma': 0.20290140143389176},
           'SK0.9_n20_r.04_b.03_put': {'V': 9.791956893406152,
                                       'charm': -0.7326072126540355,
                                       'color': -0.24384610481318336,
                                       'delta': -0.9767659191329662,
                                       'dual_delta': 0.9770088961537311,
                                       'dual_gamma': 0.009471288824513365,
                                       'epsilon': 6.976899422378329,
                                       'gamma': 0.011692949166065883,
                                       'rho': -7.754038858362945,
                                       'rho_b': -0.7771394359846152,
                                       'speed': 0.005008169112529189,
                                       'theta': 1.4945974678240894,
                                       'ultima': 193.34617896746272,
                                       'vanna': 0.6095842951625468,
                                       'vega': 1.3530412606447666,
                                       'veta': -45.26479772679242,
                                       'volga': 30.99548662982126,
                                       'zomma': 0.20290140143389176},
           'SK1.1_n20_r.04_b.03_call': {'V': 10.28443328517453,
                                        'charm': 0.6852770921196156,
                                        'color': -0.16926460568681423,
                                        'delta': 0.9737488529375428,
                                        'dual_delta': -0.9682794053795518,
                                        'dual_gamma': 0.012870671945962024,
                                        'epsilon': -8.50098204945474,
                                        'gamma': 0.010636918963604977,
                                        'rho': 7.684757185551998,
                                        'rho_b': -0.8162248639027404,
                                        'speed': -0.0038187502058791177,
                                        'theta': -4.887042738532759,
                                        'ultima': 149.52238159886153,
                                        'vanna': -0.626667933130632,
                                        'vega': 1.838667420851718,
                                        'veta': -52.425805628595256,
                                        'volga': 37.90454299241146,
                                        'zomma': 0.16018848587913867},
           'SK1.1_n20_r.04_b.03_put': {'V': 0.054743293147542005,
                                       'charm': 0.6752850254789772,
                                       'color': -0.16926460568681423,
                                       'delta': -0.025457811126296453,
                                       'dual_delta': 0.028551025170401523,
                                       'dual_gamma': 0.012870671945962024,
                                       'epsilon': 0.22225073205496906,
                                       'gamma': 0.010636918963604977,
                                       'rho': -0.22659543786032957,
                                       'rho_b': -0.004344705805360476,
                                       'speed': -0.0038187502058791177,
                                       'theta': -1.9988483468031681,
                                       'ultima': 149.52238159886153,
                                       'vanna': -0.626667933130632,
                                       'vega': 1.838667420851718,
                                       'veta': -52.425805628595256,
                                       'volga': 37.90454299241146,
                                       'zomma': 0.16018848587913867},
           'atm_n1_call': {'V': 0.4523556029841984,
                           'charm': -0.2849809764928088,
                           'color': 44.33179902598604,
                           'delta': 0.502261778014921,
                           'dual_delta': -0.497738221985079,
                           'dual_gamma': 0.35182836604050455,
                           'epsilon': -0.19931022937100037,
                           'gamma': 0.35182836604050455,
                           'rho': 0.19751516745439643,
                           'rho_b': -0.001795061916603962,
                           'speed': -0.005277425490607568,
                           'theta': -56.99619529856174,
                           'ultima': -0.0024930347028882943,
                           'vanna': 0.01256529878716088,
                           'vega': 2.5130597574321754,
                           'veta': -316.6353515444365,
                           'volga': -0.00044876067097003136,
                           'zomma': -1.9546648600522945},
           'atm_n1_put': {'V': 0.4523556029841984,
                          'charm': -0.2849809764928088,
                          'color': 44.33179902598604,
                          'delta': -0.497738221985079,
                          'dual_delta': 0.502261778014921,
                          'dual_gamma': 0.35182836604050455,
                          'epsilon': 0.19751516745439643,
                          'gamma': 0.35182836604050455,
                          'rho': -0.19931022937100037,
                          'rho_b': -0.001795061916603962,
                          'speed': -0.005277425490607568,
                          'theta': -56.99619529856174,
                          'ultima': -0.0024930347028882943,
                          'vanna': 0.01256529878716088,
                          'vega': 2.5130597574321754,
                          'veta': -316.6353515444365,
                          'volga': -0.00044876067097003136,
                          'zomma': -1.9546648600522945},
           'atm_n20_call': {'V': 2.0227898642270645,
                            'charm': -0.06370422806186157,
                            'color': 0.49579585051034397,
                            'delta': 0.5101139493211353,
                            'dual_delta': -0.4898860506788647,
                            'dual_gamma': 0.07864719513810074,
                            'epsilon': -4.048523407310597,
                            'gamma': 0.07864719513810074,
                            'rho': 3.8879845291973387,
                            'rho_b': -0.1605388781132591,
                            'speed': -0.0011797079270715112,
                            'theta': -12.740845612372318,
                            'ultima': -0.22277958114212162,
                            'vanna': 0.05617656795578621,
                            'vega': 11.235313591157247,
                            'veta': -70.73697260424647,
                            'volga': -0.04012611996841872,
                            'zomma': -0.4372097447181164},
           'atm_n20_put': {'V': 2.0227898642270645,
                           'charm': -0.06370422806186157,
                           'color': 0.49579585051034397,
                           'delta': -0.4898860506788647,
                           'dual_delta': 0.5101139493211353,
                           'dual_gamma': 0.07864719513810074,
                           'epsilon': 3.8879845291973387,
                           'gamma': 0.07864719513810074,
                           'rho': -4.048523407310597,
                           'rho_b': -0.1605388781132591,
                           'speed': -0.0011797079270715112,
                           'theta': -12.740845612372318,
                           'ultima': -0.22277958114212162,
                           'vanna': 0.05617656795578621,
                           'vega': 11.235313591157247,
                           'veta': -70.73697260424647,
                           'volga': -0.04012611996841872,
                           'zomma': -0.4372097447181164},
           'atm_n5_call': {'V': 1.0114762038319327,
                           'charm': -0.12743917436474933,
                           'color': 3.965411509441805,
                           'delta': 0.5050573810191596,
                           'dual_delta': -0.49494261898084035,
                           'dual_gamma': 0.1573323140305548,
                           'epsilon': -1.0020979782126183,
                           'gamma': 0.1573323140305548,
                           'rho': 0.9820290059143657,
                           'rho_b': -0.020068972298252632,
                           'speed': -0.0023599847104583222,
                           'theta': -25.487834872949875,
                           'ultima': -0.027867600000015154,
                           'vanna': 0.02809505607688477,
                           'vega': 5.619011215376957,
                           'veta': -141.57632563207704,
                           'volga': -0.00501697429944371,
                           'zomma': -0.8742088865612444},
           'atm_n5_put': {'V': 1.0114762038319327,
                          'charm': -0.12743917436474933,
                          'color': 3.965411509441805,
                          'delta': -0.49494261898084035,
                          'dual_delta': 0.5050573810191596,
                          'dual_gamma': 0.1573323140305548,
                          'epsilon': 0.9820290059143657,
                          'gamma': 0.1573323140305548,
                          'rho': -1.0020979782126183,
                          'rho_b': -0.020068972298252632,
                          'speed': -0.0023599847104583222,
                          'theta': -25.487834872949875,
                          'ultima': -0.027867600000015154,
                          'vanna': 0.02809505607688477,
                          'vega': 5.619011215376957,
                          'veta': -141.57632563207704,
                          'volga': -0.00501697429944371,
                          'zomma': -0.8742088865612444},
           'atm_n60_call': {'V': 3.5028242609443296,
                            'charm': -0.03675601675549785,
                            'color': 0.0954771568572904,
                            'delta': 0.5175141213047216,
                            'dual_delta': -0.4824858786952783,
                            'dual_gamma': 0.04537779846357757,
                            'epsilon': -12.321764792969562,
                            'gamma': 0.04537779846357757,
                            'rho': 11.487759016554245,
                            'rho_b': -0.8340057764153165,
                            'speed': -0.0006806669769536635,
                            'theta': -7.351203351099566,
                            'ultima': -1.1553643912747258,
                            'vanna': 0.0972381395648091,
                            'vega': 19.447627912961817,
                            'veta': -40.76125572417232,
                            'volga': -0.20836744192459092,
                            'zomma': -0.2525850710510328},
           'atm_n60_put': {'V': 3.5028242609443296,
                           'charm': -0.03675601675549785,
                           'color': 0.0954771568572904,
                           'delta': -0.4824858786952783,
                           'dual_delta': 0.5175141213047216,
                           'dual_gamma': 0.04537779846357757,
                           'epsilon': 11.487759016554245,
                           'gamma': 0.04537779846357757,
                           'rho': -12.321764792969562,
                           'rho_b': -0.8340057764153165,
                           'speed': -0.0006806669769536635,
                           'theta': -7.351203351099566,
                           'ultima': -1.1553643912747258,
                           'vanna': 0.0972381395648091,
                           'vega': 19.447627912961817,
                           'veta': -40.76125572417232,
                           'volga': -0.20836744192459092,
                           'zomma': -0.2525850710510328}},
 'GR-G8': {'s-0.8': {'negative_cells': 0, 'ratio_max': 1.3784425196078407, 'ratio_min': 0.6354754738915995},
           's-2': {'negative_cells': 0, 'ratio_max': 2.060051499582485, 'ratio_min': 0.21102629106909765}},
 'GR-G9': {'S7350_n20': {'delta': 0.3545563100821089,
                         'delta_shadow': 0.27068846118951545,
                         'gamma': 0.0009984267725308747,
                         'gamma_shadow': 0.0008157360044895648,
                         'gamma_shadow_units': -81.57360044895648,
                         'gamma_units': -99.84267725308747,
                         'vanna': 0.8760634633140588,
                         'vega': 770.5358617007024,
                         'volga': 676.7098625963558},
           'S7500_n5': {'delta': 0.5050573810191596,
                        'delta_shadow': 0.46010529129614397,
                        'gamma': 0.002097764187074064,
                        'gamma_shadow': 0.002091766293959593,
                        'gamma_shadow_units': -209.17662939595928,
                        'gamma_units': -209.7764187074064,
                        'vanna': 0.02809505607688477,
                        'vega': 421.4258411532717,
                        'volga': -0.3762730724582782},
           'S7650_n1': {'delta': 0.9601214382538493,
                        'delta_shadow': 0.9557894066039828,
                        'gamma': 0.0009909876323224089,
                        'gamma_shadow': 0.0011725344843061549,
                        'gamma_shadow_units': -117.25344843061549,
                        'gamma_units': -99.09876323224088,
                        'vanna': -0.8313192265840142,
                        'vega': 41.425052651848695,
                        'volga': 701.919237235061}}}
#: GOLDENS_LITERALS_END

_HELVIA_SETUP = {k: HELVIA[k] for k in HELVIA}

_G = [
    Golden("GR-G1", {"sigma": 0.18, "dt": "1/252", "d": _G1_DS, "vol_point": VOL_POINT},
           _STORED.get("GR-G1", {}), "spec✓ GV-04", ("GV-04",), "§8.2 GR-G1",
           "tau* sessions = sigma/(2 vp d) = 9/d (mean-vs-sd), x sqrt 2 sd-vs-sd (GV-04(a))."),
    Golden("GR-G2", {**_HELVIA_SETUP, "d": 2.25, "sessions": (2.0, 4.0, 10.0)},
           _STORED.get("GR-G2", {}), "own (strike independence)", ("GV-04",), "§8.2 GR-G2",
           "(min, max) of R over the Helvia S grid; closed form sigma sqrt(dt)/(2 tau sigma_sigma)."),
    Golden("GR-G3", {"S": _G3_S, "sessions": 4.0, "d": 2.25, "sigma_numerator": 0.18,
                     "positions": {k: tuple(map(tuple, v)) for k, v in _G3_POSITIONS.items()},
                     "leg_tuple": "(K, sigma_leg, weight, sessions)"},
           _STORED.get("GR-G3", {}), "own (GV-04(c) clarification)", ("GV-04",), "§8.2 GR-G3",
           "Flat-sigma common-expiry spread: R = 1 at every S (a plane); per-leg sigma and calendars are not."),
    Golden("GR-G4", {"K": 7500.0, "sigma": 0.18, "r": 0.0, "b": 0.0, "units": -100000.0,
                     "futures_multiplier": 50.0, "A": SESSIONS_PER_YEAR,
                     "sessions": "geomspace(0.1, 252, 20001)", "moneyness": _G4_MONEYNESS,
                     "ratio_scan_moneyness": (0.95, 0.98, 0.99, 1.01, 1.02, 1.05),
                     "band": {"k": 0.05, "n_S": 401, "sessions": "geomspace(0.1, 252, 4001)"}},
           _STORED.get("GR-G4", {}), "errata-fix GV-34", ("GV-03", "GV-34"), "§8.2 GR-G4",
           "argmax sessions of |volga_usd|, |vanna_futures|, |charm_futures|; band-max charm at the floor "
           "(index 0); narrative_supported is this oracle's [HEUR] reading (False)."),
    Golden("GR-G5", dict(_HELVIA_SETUP, flow_sessions=5.0), _STORED.get("GR-G5", {}),
           "spec✓ GV-08, P6 G2", ("GV-08", "GV-17"), "§8.2 GR-G5",
           "volga USD per vp per vp (location grid-dependent, GV-17); vanna_futures ES per vp; charm_futures "
           "ES per session at the 1-session column; flow = -vanna_futures at the grid sessions nearest 5."),
    Golden("GR-G6", {"guard": "G1 atlas and G2 render each < 10 s, best of two"}, {}, "guard (performance)",
           (), "§8.2 GR-G6", "No oracle values."),
    Golden("GR-G7", {"atm": {"S": 100.0, "K": 100.0, "sigma": 0.18, "r": 0.0, "b": 0.0,
                             "sessions": G1_SESSIONS},
                     "off": {"S/K": (0.9, 1.1), "K": 100.0, "sessions": 20.0, "r": 0.04, "b": 0.03,
                             "sigma": 0.18},
                     "tau": "sessions / 252", "keys": _G7_KEYS},
           _STORED.get("GR-G7", {}), "own (G1 atlas)", ("GV-02", "GV-16"), "§8.2 GR-G7; Appendix A",
           "Every raw field for call and put; rho q-fixed and rho_b = -tau V (GV-02); ultima GV-16 form."),
    Golden("GR-G8", {**_HELVIA_SETUP, "betas": _G8_BETAS}, _STORED.get("GR-G8", {}), "own (GV-05)",
           ("GV-05",), "§8.2 GR-G8", "Gamma_sh/Gamma range on the Helvia grid and the negative-cell count."),
    Golden("GR-G9", {"K": 7500.0, "sigma": 0.18, "r": 0.0, "b": 0.0, "beta": -0.8, "cells": SHADOW_CELLS,
                     "units": -100000.0, "tau": "sessions / 252"},
           _STORED.get("GR-G9", {}), "spec✓ P6 G8", ("GV-05",), "§8.2 GR-G9",
           "Raw Greeks, the shadow pair and position gamma_units N Gamma / N Gamma_sh."),
    Golden("GR-G10", {"rule": "book shadow = sum N_i shadow(g_i); labels"}, {}, "identity", ("GV-30",),
           "§8.2 GR-G10", "No oracle values."),
    Golden("GR-G11", {"beta": -0.8, "sigma": 0.18, "r": 0.0, "b": 0.0, "taus": _G11_TAUS},
           _STORED.get("GR-G11", {}), "own (closed form)", ("GV-05",), "§8.2 GR-G11",
           "(lo, hi) ln(S/K) edges of the long-option Gamma_sh < 0 band."),
    Golden("GR-G12", {"rule": "input policy and frozen signatures"}, {}, "rules", (), "§8.2 GR-G12",
           "No oracle values."),
]

GOLDENS: Mapping[str, Golden] = MappingProxyType({g.id: g for g in _G})
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)
