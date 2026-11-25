"""Independent golden oracle for the Phase 6 Greek surfaces, shadow Greeks and quote ladder
(contract §1.4, sub-gate G0-greeks; unblocks B8 ``greeks.surfaces`` / ``greeks.shadow`` and B9
``structures.ladder``).

Purpose
    Every golden of contract §9.3 (G1-G10) and §10.4 (G11-G18, G17b) comes from this module (or
    from in-test scipy), never from ``dlab.greeks``, ``dlab.exposure``, ``dlab.structures`` or
    ``dlab.diagnostics``. It is a plain numpy / scipy transcription written separately from the
    library and from the earlier test oracles: its own generalized BSM to third order (time Greeks
    written with g = d(d1)/dtau, a different algebra from ``_p3_oracle``'s Haug form), its own
    Fritsch-Butland PCHIP with scipy's endpoint rule and exact interval extrema of f'' and f', the
    interpolant report (every failing interval and check, Revision 2), the lambda-form node battery
    (ERRATA ME-11; the contract's ``node_violation``, ported here at G0-greeks), the ladder plug solve
    (brentq), the deep-put bounds, shadow Greeks, a loop-form trailing spot-vol beta, the Helvia-grid
    extremes and the Ticket-A package. Ported from the reader scripts
    ``scratchpad/p6_design/greeks_ladder/`` (``bsm_oracle``, ``own_pchip``, ``ladder_goldens``,
    ``ladder_goldens2``, ``ladder_bounds``, ``ladder_slope``, ``shadow_goldens``, ``surface_goldens``,
    ``package_goldens``) and the architect's ``arch_rev2/ladder_precedence.py`` /
    ``ladder_g16.py`` (G16, G17, G17b, the DO-28 co-breach scan). Validated by
    ``tests/infra/test_p6_oracle_greeks.py``.

Models and equations (w = +1 call, -1 put; b = r - q; continuous r, q; tau = T years ACT/365F)
    BSM          d1 = [ln(S/K) + (b + sigma^2/2) tau] / v, v = sigma sqrt(tau), d2 = d1 - v;
                 V = DF w [F N(w d1) - K N(w d2)], F = S e^{b tau}, DF = e^{-r tau}, DQ = e^{-q tau}.
                 tau <= 0: payoff max(w(S - K), 0); sigma <= 0 (tau > 0): forward-moneyness limit
                 max(w(S DQ - K DF), 0) (ERRATA GV-18).
    Greeks       raw calculus, every time Greek d/dt = -d/dtau per calendar year, written with
                 g = d(d1)/dtau = b/v - d2/(2 tau) (so dd2/dtau = g - sigma/(2 sqrt tau)):
                 delta w DQ N(w d1); gamma DQ n(d1)/(S v); vega S DQ n(d1) sqrt(tau) (per 1.00 sigma);
                 theta -S DQ n(d1) sigma/(2 sqrt tau) + w[q S DQ N(w d1) - r K DF N(w d2)];
                 rho w K tau DF N(w d2) (q fixed); epsilon -w S tau DQ N(w d1); rho_b -tau V (b fixed,
                 GV-02); vanna -DQ n(d1) d2/sigma; volga vega d1 d2/sigma;
                 charm = -d(delta)/dtau = w q DQ N(w d1) - DQ n(d1) g;
                 veta  = -d(vega)/dtau  = vega [q + d1 g - 1/(2 tau)];
                 speed = -(gamma/S)(1 + d1/v); zomma = gamma (d1 d2 - 1)/sigma;
                 color = -d(gamma)/dtau = gamma [q + d1 g + 1/(2 tau)];
                 ultima = (vega/sigma^2)(d1^2 d2^2 - d1 d2 - d1^2 - d2^2) (GV-16, no singularity).
    OTM quad     cancellation-free price in payoff form (u = v, d2 as above, phi the normal density):
                 put  = DF K phi(d2) int_0^inf -expm1(-u t) e^{-d2 t - t^2/2} dt,
                 call = DF K phi(d2) int_0^inf  expm1(+u t) e^{+d2 t - t^2/2} dt
                 (positive integrands; the deep-put reference of G18, ERRATA ME-13).
    Display      transcription of the ``greeks.units`` table (N = signed units n M; vp = vol_point,
                 A = time basis, ru = rate_unit, m_f = futures multiplier): delta_units N delta;
                 delta_dollars N delta S; delta_futures N delta / m_f; gamma_units N gamma;
                 gamma_pnl_1pct N (1/2) gamma (0.01 S)^2 (DO-22 naming); cash_gamma_1pct N gamma S^2/100
                 (GP-12); gamma_futures_1pct N gamma 0.01 S / m_f; vega N vega vp; theta N theta / A;
                 rho, rho_b, epsilon N x ru; vanna N vanna vp; vanna_futures N vanna vp / m_f; volga
                 N volga vp^2; charm N charm / A; charm_futures N charm / (A m_f); veta N veta vp / A;
                 speed N speed; zomma N zomma vp; color N color / A; ultima N ultima vp^3.
    tau_min      minutes / (365 * 24 * 60) years (ACT/365F; 1 minute = 1/525600; GS2).
    Helvia       short 1000 options x m_o 100 (N = -100000), K 7500, sigma .18, r = q = 0, m_f 50,
                 A 252, tau = sessions / 252 (trading-time replication mode, GS3), S on
                 linspace(7200, 7800, 241), sessions on geomspace(1, 60, 120) (GV-08, GV-17); the
                 GV-03 rates: max_S |vanna| -> phi(1)/sigma, max_S |charm|, |speed| ~ 1/tau, vanna(K)
                 ~ sqrt(tau), gamma(K) ~ tau^-1/2, color(K) ~ tau^-3/2.
    Package      Ticket-A mock (S0 = L = ref = 745.38, r .042, q .0118, T 1, m .9889): legs deep call
                 K_d = .01 L (+), put K_a = L (+), put K_b = .9 L (-), cap call at the plug (-);
                 sticky strike: each leg's sigma frozen at sigma(K) = max(.16 - .55 ln(K/F0) .16, .09)
                 with F0 = S0 e^{(r - q) T} frozen (DO-17); per-share sums; N = 15,997 x 100.
    Shadow       sigma(S) = sigma0 + beta (S - S0)/S0 (linear in dS/S0): Delta_sh = Delta + (beta/S) vega,
                 Gamma_sh = Gamma + 2 (beta/S) vanna + (beta/S)^2 volga; along sigma0 + beta ln(S/S0) the
                 second total derivative is Gamma_sh - beta vega / S^2; the dS * eta coefficient of the
                 second-order expansion is vanna + (beta/S) volga (GV-05; the spec's vanna alone is
                 incomplete).
    Trailing     pairs j = 1..n-1: ret_j = S_j/S_{j-1} - 1 (simple), dsig_j = iv_j - iv_{j-1};
    beta         beta[k] (return index k = j - 1) = OLS slope of dsig on ret over (k - window, k],
                 finite pairs only, NaN when fewer than min_obs (default window) or Sxx = 0;
                 beta[k] uses data through close k + 1 and is held from that close (a signal on that
                 bar uses beta[k - 1]); classical slope SE sqrt(RSS / (n_obs - p) / Sxx), p = 2 with
                 an intercept, 1 without (GS7).
    PCHIP        Fritsch-Butland weighted harmonic mean at interior nodes (0 at a sign change or a zero
                 secant), scipy's one-sided three-point endpoint rule with its shape guards; linear
                 when there are 2 nodes. On [x_i, x_{i+1}] (h_i, secant d_i, node slopes m_i):
                 f = y_i + m_i t + c2 t^2 + c3 t^3, c2 = (3 d_i - 2 m_i - m_{i+1})/h_i,
                 c3 = (m_i + m_{i+1} - 2 d_i)/h_i^2; f''(x_i+) = (6 d_i - 4 m_i - 2 m_{i+1})/h_i,
                 f''(x_{i+1}-) = (-6 d_i + 2 m_i + 4 m_{i+1})/h_i (f'' linear: the ends bound it);
                 f' quadratic: extremes at the ends and at the vertex t* = -c2/(3 c3) when inside.
    Interpolant  contract §10.1 / QL3, every interval i, tol_i = max(rel_tol S, 0.5 max(hs_i, hs_{i+1})),
    report       hs = (ask - bid)/2 (0 without quotes): ``interp.slope`` when min f' + e^{-rT} <
                 -tol_i/h_i, ``interp.convexity`` when min f'' h_i^2 < -tol_i, ``interp.monotone``
                 when max f' > tol_i/h_i; failures listed in the precedence slope -> convexity ->
                 monotone (intervals ascending within a check); each check's worst interval named
                 (DO-20, DO-28).
    Node battery lambda-form excesses in ``check_chain`` order (positive = violation; ME-11, ME-15):
                 B1.nonneg -C; B3.call_lower S DQ - K DF - C; B7.call_upper C - S DQ; with the
                 divided-difference slopes s_i = (C_{i+1} - C_i)/(K_{i+1} - K_i): B6.call_monotone s_i;
                 B11.call_slope -DF - s_i; B10.call_convex -(s_{i+1} - s_i) (slope-change units).
    Ladder       C_L(K) = PCHIP of the node calls; P_L(K) = C_L(K) - S DQ + K DF (parity); deep leg
                 below K_min priced at the forward intrinsic FI = S DQ - K_d DF ("negligible deep
                 put", DO-14, DO-26); fixed = FI + P_L(K_a) - P_L(K_b); g(K) = fixed - C_L(K) - m ref,
                 brentq on bracket x L, which must lie inside [K_min, K_max] (QL6); cap = plug / L - 1.
                 Deep-put bounds from put convexity on [0, K_1] (P(0) = 0):
                 [max(0, P_1 + (K_d - K_1)(P_2 - P_1)/(K_2 - K_1)), (K_d/K_1) P_1], node puts by parity.
                 Ladder IV sigma_L(K) by brentq on the BS price; off-state prices are BS at sigma_L
                 (sticky strike, [H]) at the new S or T.

Units
    Spots, strikes, prices: currency per share. Rates, vols: decimal annualized; tau, T in ACT/365F
    years. Raw Greeks per the ``dlab.core.result`` conventions. Display values as in the table above
    (Helvia: USD, ES futures contracts for the futures keys; the contract prints volga in $k = USD /
    1000). beta: absolute vol per unit simple return. Interpolant values: f' dimensionless (currency
    per currency of strike), f'' h^2 currency.

Constants
    ``GOLDENS`` maps every contract acceptance row of this domain (G1, G2, "G3,G4", G5-G13, G15-G18,
    G17b, perf; ``APPENDIX_A_ROWS`` groups them by Appendix A row) to a ``Golden`` with its inputs
    (``setup``), full-precision values computed with this module on numpy 2.5.5 / scipy 1.18.1, the
    provenance label, the ERRATA ids and the contract section. They are stored by recomputation,
    never copied from the contract's printed digits (documentation, S15).
    ``tests/infra/test_p6_oracle_greeks.py`` recomputes every stored value from the functions here on
    both venvs (rtol 1e-11 for closed forms; optimizer locations at their own tolerance). Builders
    compare against values computed with these functions inside their tests. MC / Measured entries are
    documentation and never asserted as exact goldens.

Notes for builders
    * G6 / G7 package Greeks are sensitive to the cap strike at the 1e-9 level: Phase 4's
      ``solve_plug`` stops at xtol 1e-6, which moves delta by about 6e-9 relative. Pass the cap strike
      of the structure under test, ``ticket_a_legs(plug=K_cap)``, when comparing at rtol 1e-9.
    * G18 deep-put upper bounds of ladders starting at 0.3 L / 0.2 L are computed by parity from a call
      of about 600 currency, so they carry an absolute rounding error of order S eps (1e-13): parity
      and the direct BS put differ by 1.8e-9 / 7.6e-8 relative there (6.0e-12 at 0.5 L). Compare those
      bounds with an absolute tolerance (atol 1e-13 currency), not rtol 1e-12.

Sources: Phase 6 interface contract §1.4, §9 (GS1-GS8), §10 (QL1-QL6), Appendix A (G1-G18, G17b),
    Appendix B, Appendix C (C-M1); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2, §3.3, §3.6, §4.2,
    §6 A4-A5; SPEC_DEFINED_OUTCOME_STRUCTURES §3.2, §5.2, §6.1, §9 item 10; ERRATA GV-02, GV-03, GV-05,
    GV-08, GV-16, GV-17, GV-18, GV-30, GP-12, DO-14, DO-17, DO-20, DO-22, DO-26, DO-28, ME-11, ME-13,
    ME-15.

Limitations
    Scalar or lightly vectorized and slow by design (a test oracle, not a pricer). ``bs`` uses
    ``ndtr`` directly, so far-OTM prices lose relative accuracy (``bs_otm_quad`` is the
    cancellation-free reference). ``bs_greeks`` is NaN off the regular domain (tau > 0, sigma > 0,
    S > 0); ``sigma_zero_limits`` gives the sigma = 0 limits. The extremum helpers locate the peak on a
    dense grid and polish it with bounded Brent (``minimize_scalar``): values are exact to rounding,
    locations to about 1e-7 relative. ``trailing_spot_vol_beta`` is an O(n window) Python loop. The
    interpolant report reads its tolerance band literally from contract §10.1 (half of the larger
    node half-spread). ``node_violation`` returns raw excesses: tolerances and severities are
    ``check_chain``'s business.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, optimize
from scipy.special import ndtr

__all__ = [
    # constants
    "DAYS_PER_YEAR", "SESSIONS_PER_YEAR", "MINUTES_PER_DAY", "PHI_1", "HELVIA", "MOCK",
    "CHECK_PRECEDENCE", "NODE_CHECKS", "DISPLAY_KEYS", "APPENDIX_A_ROWS",
    # A. BSM
    "bs", "bs_greeks", "bs_iv", "bs_otm_quad", "sigma_zero_limits", "forward_kink",
    # B. display
    "display",
    # C. surfaces
    "tau_min_years", "clamp_tau", "greek_grid", "helvia_units", "helvia_grid",
    "helvia_volga_min_continuous", "volga_extreme_unbounded", "max_abs_over_S", "gv03_atm",
    # D. package
    "mock_forward", "mock_skew", "exact_skew_plug", "ticket_a_legs", "package_greeks",
    "package_display",
    # E. shadow
    "shadow_greeks", "shadow_fd", "eta_fd",
    # F. trailing beta
    "trailing_spot_vol_beta", "full_sample_beta", "zero_change_runs", "synthetic_spot_iv",
    # G. PCHIP and checks
    "pchip_derivatives", "Pchip", "interval_extremes", "interp_report", "node_violation",
    "mock_precedence_scan",
    # H. ladder
    "ladder_nodes", "ladder_put", "ladder_fixed", "ladder_plug", "ladder_plant", "ladder_sigma",
    "sticky_strike_price", "deep_put_bounds", "mock_deep_put_upper",
    # goldens
    "Golden", "GOLDENS",
]

#: ACT/365F calendar days per year and the display session basis (own copies; never imports dlab)
DAYS_PER_YEAR = 365.0
SESSIONS_PER_YEAR = 252.0
MINUTES_PER_DAY = 24.0 * 60.0
#: standard normal density at 1: the GV-03 vanna bound is PHI_1 / sigma
PHI_1 = math.exp(-0.5) / math.sqrt(2.0 * math.pi)
_SQ2PI = math.sqrt(2.0 * math.pi)
_EPS = float(np.finfo(float).eps)


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read-only copy, nested mappings included."""
    return MappingProxyType({k: _ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


# --------------------------------------------------------------------------------------------- #
# A. generalized BSM to third order
# --------------------------------------------------------------------------------------------- #
def _sign(right: Any) -> np.ndarray:
    """+1 / -1 from "call" / "put" (scalar or array of str) or from numeric +-1."""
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


def _prep(*xs: Any) -> tuple[bool, list[np.ndarray]]:
    scalar = all(np.ndim(x) == 0 for x in xs)
    arrs = np.broadcast_arrays(*[np.asarray(x, dtype=float) for x in xs])
    return scalar, [np.array(a, dtype=float) for a in arrs]


def _out(x: np.ndarray, scalar: bool) -> Any:
    x = np.asarray(x, dtype=float)
    return float(x) if scalar else x


def bs(S, K, T, r, sigma, q=0.0, right="call"):
    """Generalized BSM price, V = DF w [F N(w d1) - K N(w d2)].

    tau <= 0 gives the payoff max(w(S - K), 0); sigma <= 0 with tau > 0 the forward-moneyness limit
    max(w(S e^{-qT} - K e^{-rT}), 0) (GV-18). All-scalar input gives a float, else an array.
    """
    w0 = _sign(right)
    scalar, (S, K, T, r, sig, q, w) = _prep(S, K, T, r, sigma, q, w0)
    scalar = scalar and np.ndim(w0) == 0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        DF = np.exp(-r * T)
        F = S * np.exp((r - q) * T)
        v = sig * np.sqrt(np.where(T > 0.0, T, 0.0))
        d1 = (np.log(S / K) + (r - q) * T) / v + 0.5 * v
        d2 = d1 - v
        live = DF * w * (F * ndtr(w * d1) - K * ndtr(w * d2))
        fwd = np.maximum(w * (S * np.exp(-q * T) - K * DF), 0.0)
    out = np.where(T <= 0.0, np.maximum(w * (S - K), 0.0), np.where(v > 0.0, live, fwd))
    return _out(out, scalar)


def bs_greeks(S, K, T, r, sigma, q=0.0, right="call") -> dict[str, Any]:
    """Price, the 14 raw Greeks, rho_b, d1 and d2 on the regular domain (tau > 0, sigma > 0, S > 0;
    NaN elsewhere). Time Greeks are d/dt = -d/dtau per calendar year; vega per 1.00 sigma."""
    w0 = _sign(right)
    scalar, (S, K, T, r, sig, q, w) = _prep(S, K, T, r, sigma, q, w0)
    scalar = scalar and np.ndim(w0) == 0
    reg = (T > 0.0) & (sig > 0.0) & (S > 0.0)
    with np.errstate(all="ignore"):
        b = r - q
        rt = np.sqrt(T)
        v = sig * rt
        d1 = (np.log(S / K) + (b + 0.5 * sig * sig) * T) / v
        d2 = d1 - v
        DQ, DF = np.exp(-q * T), np.exp(-r * T)
        n1 = np.exp(-0.5 * d1 * d1) / _SQ2PI
        N1, N2 = ndtr(w * d1), ndtr(w * d2)
        g = b / v - d2 / (2.0 * T)                                  # d(d1)/dtau
        price = w * (S * DQ * N1 - K * DF * N2)
        gamma = DQ * n1 / (S * v)
        vega = S * DQ * n1 * rt
        out = {
            "price": price,
            "delta": w * DQ * N1,
            "gamma": gamma,
            "vega": vega,
            "theta": -S * DQ * n1 * sig / (2.0 * rt) + w * (q * S * DQ * N1 - r * K * DF * N2),
            "rho": w * K * T * DF * N2,
            "epsilon": -w * S * T * DQ * N1,
            "rho_b": -T * price,
            "vanna": -DQ * n1 * d2 / sig,
            "volga": vega * d1 * d2 / sig,
            "charm": w * q * DQ * N1 - DQ * n1 * g,
            "veta": vega * (q + d1 * g - 1.0 / (2.0 * T)),
            "speed": -(gamma / S) * (1.0 + d1 / v),
            "zomma": gamma * (d1 * d2 - 1.0) / sig,
            "color": gamma * (q + d1 * g + 1.0 / (2.0 * T)),
            "ultima": vega / (sig * sig) * (d1 * d1 * d2 * d2 - d1 * d2 - d1 * d1 - d2 * d2),
            "d1": d1,
            "d2": d2,
        }
    return {k: _out(np.where(reg, x, np.nan), scalar) for k, x in out.items()}


def bs_iv(price: float, S: float, K: float, T: float, r: float, q: float = 0.0,
          right: Any = "call", *, sig_hi: float = 5.0) -> float:
    """Brent inversion of ``bs`` on [0, sig_hi] (xtol 1e-15): 0.0 when ``price`` equals the
    sigma = 0 bound, NaN below it or at / above bs(sig_hi), at T <= 0 or for a NaN price."""
    p = float(price)
    if math.isnan(p) or float(T) <= 0.0:
        return math.nan

    def f(s: float) -> float:
        return bs(S, K, T, r, s, q, right) - p

    lo = f(0.0)
    if lo == 0.0:
        return 0.0
    hi = f(sig_hi)
    if not (lo < 0.0 < hi):
        return math.nan
    return float(optimize.brentq(f, 0.0, sig_hi, xtol=1e-15, rtol=4.0 * _EPS, maxiter=500))


def bs_otm_quad(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
                right: Any = "put") -> float:
    """Cancellation-free BSM price by quadrature of the payoff (scalar; tau > 0, sigma > 0).

    With u = sigma sqrt(T) and d2 = [ln(F/K) - u^2/2]/u: put = DF K phi(d2) int_0^inf
    -expm1(-u t) e^{-d2 t - t^2/2} dt, call = DF K phi(d2) int_0^inf expm1(u t) e^{d2 t - t^2/2} dt.
    Both integrands are positive, so out-of-the-money prices keep full relative accuracy (the
    ``bs`` formula subtracts two nearly equal terms there; ERRATA ME-13). Integrated on [0, 40]
    (the Gaussian factor is below e^-800 beyond) with epsrel 1e-13; any IntegrationWarning gives NaN.
    """
    w = float(_sign(right))
    S, K, T, r, sigma, q = (float(x) for x in (S, K, T, r, sigma, q))
    if not (T > 0.0 and sigma > 0.0 and S > 0.0 and K > 0.0):
        raise ValueError("bs_otm_quad needs T, sigma, S, K > 0")
    u = sigma * math.sqrt(T)
    F = S * math.exp((r - q) * T)
    d2 = (math.log(F / K) - 0.5 * u * u) / u
    if w > 0.0:
        def f(t: float) -> float:
            return math.expm1(u * t) * math.exp(d2 * t - 0.5 * t * t)
    else:
        def f(t: float) -> float:
            return -math.expm1(-u * t) * math.exp(-d2 * t - 0.5 * t * t)
    brk = sorted({min(max(1.0 / max(abs(d2), 1e-3), 1e-3), 39.0), 1.0, 5.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error", integrate.IntegrationWarning)
        try:
            val, _ = integrate.quad(f, 0.0, 40.0, points=brk, epsabs=0.0, epsrel=1e-13, limit=400)
        except integrate.IntegrationWarning:
            return math.nan
    return math.exp(-r * T) * K * math.exp(-0.5 * d2 * d2) / _SQ2PI * val


def forward_kink(K, T, r, q):
    """The sigma -> 0 kink S = K e^{-(r - q) tau} (ERRATA GV-18)."""
    scalar, (K, T, r, q) = _prep(K, T, r, q)
    return _out(K * np.exp(-(r - q) * T), scalar)


def sigma_zero_limits(S, K, T, r, q=0.0, right="call") -> dict[str, Any]:
    """sigma -> 0 limits at tau > 0 (GS8, GV-18): price max(w(S e^{-qT} - K e^{-rT}), 0), delta
    w e^{-qT} 1(w(S e^{-qT} - K e^{-rT}) > 0), gamma 0 away from the kink; ``kink`` marks
    S = K e^{-bT} (relative 1e-12), where delta and gamma are NaN."""
    w0 = _sign(right)
    scalar, (S, K, T, r, q, w) = _prep(S, K, T, r, q, w0)
    scalar = scalar and np.ndim(w0) == 0
    g = S * np.exp(-q * T) - K * np.exp(-r * T)
    kink = np.abs(S - K * np.exp(-(r - q) * T)) <= 1e-12 * np.abs(S)
    itm = w * g > 0.0
    delta = np.where(kink, np.nan, np.where(itm, w * np.exp(-q * T), 0.0))
    gamma = np.where(kink, np.nan, 0.0)
    out = {"price": np.maximum(w * g, 0.0), "delta": delta, "gamma": gamma}
    res: dict[str, Any] = {k: _out(x, scalar) for k, x in out.items()}
    res["kink"] = bool(kink) if scalar else kink
    return res


# --------------------------------------------------------------------------------------------- #
# B. display (transcription of the greeks.units table)
# --------------------------------------------------------------------------------------------- #
#: every display key ``display`` can produce (futures keys only with a futures multiplier)
DISPLAY_KEYS = ("delta_units", "delta_dollars", "delta_futures", "gamma_units", "gamma_pnl_1pct",
                "cash_gamma_1pct", "gamma_futures_1pct", "vega", "theta", "rho", "rho_b", "epsilon",
                "vanna", "vanna_futures", "volga", "charm", "charm_futures", "veta", "speed",
                "zomma", "color", "ultima")


def display(raw: Mapping[str, Any], *, spot: Any, units: float, time_basis: float = DAYS_PER_YEAR,
            vol_point: float = 0.01, rate_unit: float = 0.01,
            futures_multiplier: float | None = None) -> dict[str, Any]:
    """Display values of raw Greeks for N = ``units`` signed units (n x M) at ``spot``: every key of
    ``DISPLAY_KEYS`` whose raw Greek is present in ``raw`` (the futures keys only when
    ``futures_multiplier`` m_f is given). Both dollar-gamma conventions are returned."""
    N, S = float(units), spot
    A, vp, ru = float(time_basis), float(vol_point), float(rate_unit)
    mf = None if futures_multiplier is None else float(futures_multiplier)
    spec: dict[str, tuple[str, Any, bool]] = {
        "delta_units": ("delta", N, False),
        "delta_dollars": ("delta", N * S, False),
        "delta_futures": ("delta", None if mf is None else N / mf, True),
        "gamma_units": ("gamma", N, False),
        "gamma_pnl_1pct": ("gamma", N * 0.5 * (0.01 * S) ** 2, False),
        "cash_gamma_1pct": ("gamma", N * S * S / 100.0, False),
        "gamma_futures_1pct": ("gamma", None if mf is None else N * 0.01 * S / mf, True),
        "vega": ("vega", N * vp, False),
        "theta": ("theta", N / A, False),
        "rho": ("rho", N * ru, False),
        "rho_b": ("rho_b", N * ru, False),
        "epsilon": ("epsilon", N * ru, False),
        "vanna": ("vanna", N * vp, False),
        "vanna_futures": ("vanna", None if mf is None else N * vp / mf, True),
        "volga": ("volga", N * vp * vp, False),
        "charm": ("charm", N / A, False),
        "charm_futures": ("charm", None if mf is None else N / (A * mf), True),
        "veta": ("veta", N * vp / A, False),
        "speed": ("speed", N, False),
        "zomma": ("zomma", N * vp, False),
        "color": ("color", N / A, False),
        "ultima": ("ultima", N * vp ** 3, False),
    }
    out: dict[str, Any] = {}
    for key in DISPLAY_KEYS:
        src, factor, fut = spec[key]
        if src in raw and not (fut and mf is None):
            out[key] = factor * raw[src]
    return out


# --------------------------------------------------------------------------------------------- #
# C. surfaces: tau_min, clamp, Helvia grid, GV-03 / GV-08 / GV-17 extremes
# --------------------------------------------------------------------------------------------- #
def tau_min_years(minutes: float) -> float:
    """tau_min = minutes / (365 * 24 * 60) years (ACT/365F; GS2). 1 minute = 1/525600."""
    return float(minutes) / (DAYS_PER_YEAR * MINUTES_PER_DAY)


def clamp_tau(tau: Any, tau_min: float | None) -> tuple[np.ndarray, np.ndarray]:
    """(tau_eff, clamped): tau_eff = max(tau, tau_min) and the mask tau < tau_min (GS2); tau < 0
    raises; ``tau_min=None`` leaves tau unchanged (no cell clamped)."""
    t = np.asarray(tau, dtype=float)
    if np.any(t < 0.0):
        raise ValueError("tau must be >= 0")
    if tau_min is None:
        return t.copy(), np.zeros(t.shape, dtype=bool)
    clamped = t < float(tau_min)
    return np.where(clamped, float(tau_min), t), clamped


def greek_grid(S_grid: Any, tau_grid: Any, K: float, r: float, sigma: float, q: float = 0.0,
               right: Any = "call", *, tau_min: float | None = None) -> dict[str, Any]:
    """bs_greeks on the (n_S, n_tau) mesh S_grid x tau_grid (indexing "ij") at tau_eff
    = max(tau, tau_min); the result also carries ``tau_eff`` and the ``tau_clamped`` mask."""
    SS, TT = np.meshgrid(np.asarray(S_grid, float), np.asarray(tau_grid, float), indexing="ij")
    T_eff, clamped = clamp_tau(TT, tau_min)
    g = bs_greeks(SS, K, T_eff, r, sigma, q, right)
    g["tau_eff"], g["tau_clamped"] = T_eff, clamped
    return g


#: Helvia trio inputs (SPEC_GREEKS §4.2; ERRATA GV-08, GV-17): short 1000 x m_o 100, ES m_f 50
HELVIA = _ro({
    "K": 7500.0, "sigma": 0.18, "r": 0.0, "q": 0.0, "contracts": -1000.0,
    "option_multiplier": 100.0, "futures_multiplier": 50.0, "A": SESSIONS_PER_YEAR,
    "S_lo": 7200.0, "S_hi": 7800.0, "n_S": 241, "sessions_lo": 1.0, "sessions_hi": 60.0,
    "n_sessions": 120,
})


def helvia_units() -> float:
    """N = contracts x m_o = -100000 signed units."""
    return HELVIA["contracts"] * HELVIA["option_multiplier"]


def _helvia_raw(S: Any, sessions: Any) -> dict[str, Any]:
    H = HELVIA
    return bs_greeks(S, H["K"], np.asarray(sessions, float) / H["A"], H["r"], H["sigma"], H["q"],
                     "call")


def helvia_grid(S: Any = None, sessions: Any = None) -> dict[str, Any]:
    """Helvia display arrays on the (n_S, n_sessions) grid (defaults: the contract grid) with
    tau = sessions / 252: volga_usd = N volga vp^2 (USD per vol point, per vol point),
    vanna_futures = N vanna vp / m_f (ES per vol point), charm_futures = N charm / (A m_f) (ES per
    session); plus the extremes volga_min (USD), its S and sessions, the vanna_futures range and the
    charm_futures range in the first sessions column (1 session)."""
    H = HELVIA
    S = np.linspace(H["S_lo"], H["S_hi"], H["n_S"]) if S is None else np.asarray(S, float)
    sess = (np.geomspace(H["sessions_lo"], H["sessions_hi"], H["n_sessions"]) if sessions is None
            else np.asarray(sessions, float))
    SS, NS = np.meshgrid(S, sess, indexing="ij")
    g = _helvia_raw(SS, NS)
    d = display(g, spot=SS, units=helvia_units(), time_basis=H["A"],
                futures_multiplier=H["futures_multiplier"])
    volga, vanna_f, charm_f = d["volga"], d["vanna_futures"], d["charm_futures"]
    i, j = np.unravel_index(int(np.argmin(volga)), volga.shape)
    return {
        "S": S, "sessions": sess, "volga_usd": volga, "vanna_futures": vanna_f,
        "charm_futures": charm_f,
        "volga_min": float(volga[i, j]), "volga_min_S": float(SS[i, j]),
        "volga_min_sessions": float(NS[i, j]),
        "vanna_futures_min": float(vanna_f.min()), "vanna_futures_max": float(vanna_f.max()),
        "charm_futures_first_min": float(charm_f[:, 0].min()),
        "charm_futures_first_max": float(charm_f[:, 0].max()),
    }


def _helvia_volga_usd(S: Any, sessions: Any) -> Any:
    return helvia_units() * _helvia_raw(S, sessions)["volga"] * 1e-4


def _grid_polish(fun, lo: float, hi: float, n_grid: int, xatol: float) -> tuple[float, float]:
    """(min of fun, its argument) on [lo, hi]: dense grid, then bounded Brent within two cells."""
    x = np.linspace(lo, hi, int(n_grid))
    vals = np.asarray(fun(x), dtype=float)
    i = int(np.argmin(vals))
    a, b = x[max(i - 2, 0)], x[min(i + 2, x.size - 1)]
    res = optimize.minimize_scalar(lambda t: float(fun(t)), bounds=(a, b), method="bounded",
                                   options={"xatol": xatol, "maxiter": 1000})
    if float(res.fun) <= float(vals[i]):
        return float(res.fun), float(res.x)
    return float(vals[i]), float(x[i])


def helvia_volga_min_continuous(S: float = 7800.0, bounds: Sequence[float] = (1.0, 60.0),
                                xatol: float = 1e-10) -> tuple[float, float]:
    """(min over sessions of N volga vp^2 in USD, its sessions) at fixed S (GV-08: 11.9414
    sessions, -22,390.36 USD at S 7800). Grid plus bounded Brent; the value is exact to rounding."""
    return _grid_polish(lambda s: _helvia_volga_usd(S, s), float(bounds[0]), float(bounds[1]),
                        2001, xatol)


def volga_extreme_unbounded(sessions: float, S_bounds: Sequence[float] | None = None,
                            xatol: float = 1e-9) -> tuple[float, float]:
    """(min over S of N volga vp^2 in USD, its S) at fixed sessions, S in (K, 1.5 K) by default
    (GV-08 / GV-17: the extreme grows like sqrt(tau)); ``xatol`` is relative to K."""
    K = HELVIA["K"]
    lo, hi = (K, 1.5 * K) if S_bounds is None else (float(S_bounds[0]), float(S_bounds[1]))
    return _grid_polish(lambda x: _helvia_volga_usd(x, sessions), lo, hi, 20001, xatol * K)


def max_abs_over_S(field: str, sessions: float, S_bounds: Sequence[float] = (7000.0, 8000.0),
                   n_grid: int = 20001) -> tuple[float, float]:
    """(max over S of |raw Greek| at the Helvia K, sigma, r = q = 0, tau = sessions / 252, its S):
    a dense grid locates the peak, bounded Brent polishes it within two grid cells (GV-03)."""
    val, where = _grid_polish(lambda x: -np.abs(_helvia_raw(x, sessions)[field]),
                              float(S_bounds[0]), float(S_bounds[1]), n_grid,
                              1e-12 * HELVIA["K"])
    return -val, where


def gv03_atm(sessions: float) -> dict[str, float]:
    """Helvia raw Greeks at S = K and tau = sessions / 252 (GV-03: vanna ~ sqrt(tau) -> 0, charm,
    gamma and speed ~ tau^-1/2, color ~ tau^-3/2)."""
    g = _helvia_raw(HELVIA["K"], sessions)
    return {k: float(g[k]) for k in ("vanna", "charm", "gamma", "color", "speed")}


# --------------------------------------------------------------------------------------------- #
# D. Ticket-A mock package (sticky strike)
# --------------------------------------------------------------------------------------------- #
#: Ticket-A mock market (Phase 4 contract §1.4; own copy) and the ticket size
MOCK = _ro({
    "spot": 745.38, "reference": 745.38, "level": 745.38, "r": 0.042, "q": 0.0118, "T": 1.0,
    "multiplier": 0.9889, "ratios": (0.01, 1.0, 0.9), "atm": 0.16, "slope": 0.55, "floor": 0.09,
    "contracts": 15997.0, "contract_multiplier": 100.0,
})


def mock_forward() -> float:
    """F0 = S0 e^{(r - q) T}, frozen for the sticky-strike skew (DO-17)."""
    return MOCK["spot"] * math.exp((MOCK["r"] - MOCK["q"]) * MOCK["T"])


def mock_skew(K, *, atm: float | None = None, slope: float | None = None,
              floor: float | None = None, F: float | None = None):
    """sigma(K) = max(atm - slope ln(K/F) atm, floor), F frozen at F0 (DO-17)."""
    a = MOCK["atm"] if atm is None else float(atm)
    s = MOCK["slope"] if slope is None else float(slope)
    fl = MOCK["floor"] if floor is None else float(floor)
    F0 = mock_forward() if F is None else float(F)
    Ka = np.asarray(K, dtype=float)
    out = np.maximum(a - s * np.log(Ka / F0) * a, fl)
    return float(out) if Ka.ndim == 0 else out


def _mock_bs(K, right):
    M = MOCK
    return bs(M["spot"], K, M["T"], M["r"], mock_skew(K), M["q"], right)


def exact_skew_plug(*, bracket: Sequence[float] = (1.01, 3.0),
                    xtol: float = 1e-12) -> dict[str, float]:
    """Exact BS-skew plug of the mock (no ladder): fixed = C(K_d) + P(K_a) - P(K_b) at the skew,
    g(K) = fixed - C(K) - m ref, brentq on bracket x L. Returns plug, cap, fixed, C_d, P_a, P_b,
    budget, residual."""
    M = MOCK
    L = M["level"]
    Kd, Ka, Kb = (x * L for x in M["ratios"])
    Cd, Pa, Pb = _mock_bs(Kd, "call"), _mock_bs(Ka, "put"), _mock_bs(Kb, "put")
    fixed = Cd + Pa - Pb
    budget = M["multiplier"] * M["reference"]
    plug = float(optimize.brentq(lambda k: fixed - _mock_bs(k, "call") - budget, bracket[0] * L,
                                 bracket[1] * L, xtol=xtol, rtol=4.0 * _EPS, maxiter=500))
    return {"plug": plug, "cap": plug / L - 1.0, "fixed": fixed, "C_d": Cd, "P_a": Pa, "P_b": Pb,
            "budget": budget, "residual": fixed - _mock_bs(plug, "call") - budget}


def ticket_a_legs(plug: float | None = None) -> dict[str, Any]:
    """Ticket-A legs in role order (deep, buffer_start, buffer_end, cap): strikes, rights (+1 call,
    -1 put), sides, frozen sticky-strike sigmas sigma(K). The cap strike defaults to the exact skew
    plug; pass the structure's own cap strike when comparing a library package at rtol 1e-9."""
    L = MOCK["level"]
    Kc = exact_skew_plug()["plug"] if plug is None else float(plug)
    strikes = np.array([MOCK["ratios"][0] * L, MOCK["ratios"][1] * L, MOCK["ratios"][2] * L, Kc])
    return {"strikes": strikes, "rights": np.array([1.0, -1.0, -1.0, 1.0]),
            "sides": np.array([1.0, 1.0, -1.0, -1.0]), "sigmas": mock_skew(strikes)}


_PACKAGE_KEYS = ("price", "delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b", "vanna",
                 "volga", "charm", "veta", "speed", "zomma", "color", "ultima")


def package_greeks(S: float, T: float, legs: Mapping[str, Any] | None = None, *,
                   r: float | None = None, q: float | None = None) -> dict[str, float]:
    """Per-share package price and raw Greeks sum_i side_i g_i at (S, T) with every leg's sigma
    frozen (sticky strike); ``math.fsum`` over the legs."""
    lg = ticket_a_legs() if legs is None else legs
    rr = MOCK["r"] if r is None else float(r)
    qq = MOCK["q"] if q is None else float(q)
    per_leg = [bs_greeks(S, K, T, rr, s, qq, w)
               for K, w, s in zip(lg["strikes"], lg["rights"], lg["sigmas"])]
    return {k: math.fsum(side * g[k] for g, side in zip(per_leg, lg["sides"]))
            for k in _PACKAGE_KEYS}


def package_display(pk: Mapping[str, float], *, spot: float, units: float | None = None,
                    time_basis: float = DAYS_PER_YEAR) -> dict[str, float]:
    """``display`` of a package at the default ConventionSet (calendar day, per vol point, per 1%
    rate); N defaults to the ticket's 15,997 contracts x 100."""
    N = MOCK["contracts"] * MOCK["contract_multiplier"] if units is None else float(units)
    return {k: float(v) for k, v in display(pk, spot=spot, units=N, time_basis=time_basis).items()}


# --------------------------------------------------------------------------------------------- #
# E. shadow Greeks (GV-05)
# --------------------------------------------------------------------------------------------- #
def shadow_greeks(delta, gamma, vega, vanna, volga, *, spot, beta) -> dict[str, Any]:
    """Delta_sh = Delta + (beta/S) vega; Gamma_sh = Gamma + 2 (beta/S) vanna + (beta/S)^2 volga;
    eta_coefficient = vanna + (beta/S) volga (GV-05); log_path_gamma = Gamma_sh - beta vega / S^2
    (second total derivative along sigma0 + beta ln(S/S0)). Broadcast; floats for scalar input."""
    scalar, (D, G, V, Va, Vo, S, b) = _prep(delta, gamma, vega, vanna, volga, spot, beta)
    k = b / S
    gsh = G + 2.0 * k * Va + k * k * Vo
    out = {"delta_shadow": D + k * V, "gamma_shadow": gsh, "eta_coefficient": Va + k * Vo,
           "log_path_gamma": gsh - b * V / (S * S)}
    return {key: _out(x, scalar) for key, x in out.items()}


def shadow_fd(S0: float, K: float, T: float, r: float, sigma0: float, q: float, right: Any,
              beta: float, *, path: str = "linear", h: float = 1e-3) -> tuple[float, float]:
    """Central differences (first, second) of V(S, sigma(S)) at S0 along sigma(S) = sigma0 +
    beta (S - S0)/S0 (``path="linear"``) or sigma0 + beta ln(S/S0) (``"log"``)."""
    if path == "linear":
        def sig(S: float) -> float:
            return sigma0 + beta * (S - S0) / S0
    elif path == "log":
        def sig(S: float) -> float:
            return sigma0 + beta * math.log(S / S0)
    else:
        raise ValueError("path must be 'linear' or 'log'")

    def V(S: float) -> float:
        return bs(S, K, T, r, sig(S), q, right)

    up, mid, dn = V(S0 + h), V(S0), V(S0 - h)
    return (up - dn) / (2.0 * h), (up - 2.0 * mid + dn) / (h * h)


def eta_fd(S0: float, K: float, T: float, r: float, sigma0: float, q: float, right: Any,
           beta: float, *, h: float = 1e-2, e: float = 1e-4) -> float:
    """Mixed central difference d2/(dS d eta) of V(S0 + dS, sigma0 + beta dS/S0 + eta) at 0: the
    dS * eta coefficient of the expansion (GV-05)."""
    def f(dS: float, eta: float) -> float:
        return bs(S0 + dS, K, T, r, sigma0 + beta * dS / S0 + eta, q, right)

    return (f(h, e) - f(h, -e) - f(-h, e) + f(-h, -e)) / (4.0 * h * e)


# --------------------------------------------------------------------------------------------- #
# F. trailing spot-vol beta (GS7)
# --------------------------------------------------------------------------------------------- #
def trailing_spot_vol_beta(spot: Any, iv: Any, *, window: int = 60, min_obs: int | None = None,
                           fit_intercept: bool = True) -> dict[str, np.ndarray]:
    """Loop-form trailing OLS of dsig on the simple return over the return window (k - window, k].

    Returns arrays in return index (length n - 1): beta, alpha (0 without intercept), se (classical
    slope SE), n_obs (finite pairs in the window), ret, dsig. beta / alpha / se are NaN when
    n_obs < min_obs (default ``window``) or the window's Sxx is 0 (se also when n_obs <= p).
    """
    s = np.asarray(spot, dtype=float)
    v = np.asarray(iv, dtype=float)
    if s.ndim != 1 or s.shape != v.shape or s.size < 2:
        raise ValueError("spot and iv must be 1-D of equal length >= 2")
    w = int(window)
    mo = w if min_obs is None else int(min_obs)
    ret = s[1:] / s[:-1] - 1.0
    dsig = v[1:] - v[:-1]
    m = ret.size
    beta, alpha, se = (np.full(m, np.nan) for _ in range(3))
    n_obs = np.zeros(m, dtype=int)
    p = 2 if fit_intercept else 1
    for k in range(m):
        lo = max(0, k - w + 1)
        x, y = ret[lo:k + 1], dsig[lo:k + 1]
        ok = np.isfinite(x) & np.isfinite(y)
        x, y = x[ok], y[ok]
        n_obs[k] = x.size
        if x.size < mo or x.size == 0:
            continue
        if fit_intercept:
            xm, ym = x - x.mean(), y - y.mean()
            sxx = float(xm @ xm)
            if sxx <= 0.0:
                continue
            b = float(xm @ ym) / sxx
            a = float(y.mean() - b * x.mean())
        else:
            sxx = float(x @ x)
            if sxx <= 0.0:
                continue
            b = float(x @ y) / sxx
            a = 0.0
        resid = y - a - b * x
        beta[k], alpha[k] = b, a
        if x.size > p:
            se[k] = math.sqrt(float(resid @ resid) / (x.size - p) / sxx)
    return {"beta": beta, "alpha": alpha, "se": se, "n_obs": n_obs, "ret": ret, "dsig": dsig}


def full_sample_beta(spot: Any, iv: Any, *, fit_intercept: bool = True) -> float:
    """One OLS slope of dsig on the simple return over every finite pair (look-ahead diagnostic)."""
    n = np.asarray(spot, dtype=float).size
    res = trailing_spot_vol_beta(spot, iv, window=n - 1, min_obs=2, fit_intercept=fit_intercept)
    return float(res["beta"][-1])


def zero_change_runs(iv: Any) -> tuple[int, int]:
    """(number of maximal runs of exactly unchanged IV pairs, longest run in pairs) (GS7)."""
    d = np.diff(np.asarray(iv, dtype=float)) == 0.0
    count = longest = cur = 0
    for z in d:
        if z:
            cur += 1
            if cur == 1:
                count += 1
            longest = max(longest, cur)
        else:
            cur = 0
    return count, longest


def synthetic_spot_iv(n_returns: int, beta: float, *, seed: Any = 12345, ret_sd: float = 0.01,
                      eta_sd: float = 0.005, drift: float = 0.0002, S0: float = 100.0,
                      iv0: float = 0.2) -> tuple[np.ndarray, np.ndarray]:
    """Synthetic (spot, iv) of n_returns + 1 points: simple returns ret ~ N(0, ret_sd^2) and
    dsig = drift + beta ret + eta, eta ~ N(0, eta_sd^2) (the reader design ``shadow_goldens.py``:
    1000 returns, beta -0.8, default_rng(12345), all returns drawn first, then all eta).
    ``seed`` is an int or a numpy Generator; ``eta_sd=0`` gives the noiseless design."""
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    n = int(n_returns)
    ret = ret_sd * rng.standard_normal(n)
    eta = eta_sd * rng.standard_normal(n)
    spot = S0 * np.concatenate(([1.0], np.cumprod(1.0 + ret)))
    iv = iv0 + np.concatenate(([0.0], np.cumsum(drift + beta * ret + eta)))
    return spot, iv


# --------------------------------------------------------------------------------------------- #
# G. PCHIP, exact interval extrema, interpolant report, node battery
# --------------------------------------------------------------------------------------------- #
def _edge(h0: float, h1: float, d0: float, d1: float) -> float:
    """scipy's one-sided three-point endpoint derivative with its shape guards."""
    e = ((2.0 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
    if np.sign(e) != np.sign(d0):
        return 0.0
    if np.sign(d0) != np.sign(d1) and abs(e) > 3.0 * abs(d0):
        return 3.0 * d0
    return e


def pchip_derivatives(x: Any, y: Any) -> np.ndarray:
    """Node derivatives of the Fritsch-Butland PCHIP (scipy ``PchipInterpolator`` rules)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or x.size < 2 or not np.all(np.diff(x) > 0.0):
        raise ValueError("x must be 1-D, strictly increasing, >= 2 points, same shape as y")
    h = np.diff(x)
    d = np.diff(y) / h
    n = x.size
    if n == 2:
        return np.array([d[0], d[0]])
    m = np.zeros(n)
    for k in range(1, n - 1):
        if d[k - 1] * d[k] <= 0.0:
            m[k] = 0.0
        else:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])
    m[0] = _edge(h[0], h[1], d[0], d[1])
    m[-1] = _edge(h[-1], h[-2], d[-1], d[-2])
    return m


class Pchip:
    """Own cubic Hermite interpolant on PCHIP node derivatives; evaluation raises outside
    [x_0, x_n] (no extrapolation, QL4). ``c2`` / ``c3`` are the local power-basis coefficients."""

    def __init__(self, x: Any, y: Any):
        self.x = np.asarray(x, dtype=float).copy()
        self.y = np.asarray(y, dtype=float).copy()
        self.m = pchip_derivatives(self.x, self.y)
        self.h = np.diff(self.x)
        self.d = np.diff(self.y) / self.h
        self.c2 = (3.0 * self.d - 2.0 * self.m[:-1] - self.m[1:]) / self.h
        self.c3 = (self.m[:-1] + self.m[1:] - 2.0 * self.d) / (self.h * self.h)

    def _locate(self, t: np.ndarray) -> np.ndarray:
        if np.any(~np.isfinite(t)) or np.any((t < self.x[0]) | (t > self.x[-1])):
            raise ValueError(f"K outside the quoted range [{self.x[0]!r}, {self.x[-1]!r}]")
        return np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, self.x.size - 2)

    def __call__(self, t: Any, nu: int = 0):
        ta = np.asarray(t, dtype=float)
        i = self._locate(ta)
        u = ta - self.x[i]
        y0, m0, c2, c3 = self.y[i], self.m[i], self.c2[i], self.c3[i]
        if nu == 0:
            out = y0 + u * (m0 + u * (c2 + u * c3))
        elif nu == 1:
            out = m0 + u * (2.0 * c2 + 3.0 * c3 * u)
        elif nu == 2:
            out = 2.0 * c2 + 6.0 * c3 * u
        else:
            raise ValueError("nu must be 0, 1 or 2")
        return float(out) if ta.ndim == 0 else out

    def curvature_ends(self) -> tuple[np.ndarray, np.ndarray]:
        """(f''(x_i+), f''(x_{i+1}-)) per interval."""
        left = (6.0 * self.d - 4.0 * self.m[:-1] - 2.0 * self.m[1:]) / self.h
        right = (-6.0 * self.d + 2.0 * self.m[:-1] + 4.0 * self.m[1:]) / self.h
        return left, right


def interval_extremes(p: Pchip) -> dict[str, np.ndarray]:
    """Exact per-interval extremes of the interpolant (f'' linear, f' quadratic).

    Keys: K_left, K_right, h, f2_left, f2_right, min_f2, min_f2_h2, at_K_min_f2 (the end where it
    is attained), fp_min, at_K_fp_min, fp_max, at_K_fp_max (ends and the vertex when inside).
    """
    f2l, f2r = p.curvature_ends()
    n = p.h.size
    fp_min, fp_max = np.empty(n), np.empty(n)
    at_min, at_max = np.empty(n), np.empty(n)
    for i in range(n):
        cands = [(p.m[i], p.x[i]), (p.m[i + 1], p.x[i + 1])]
        c2, c3, h = p.c2[i], p.c3[i], p.h[i]
        if c3 != 0.0:
            ts = -c2 / (3.0 * c3)
            if 0.0 < ts < h:
                cands.append((p.m[i] + ts * (2.0 * c2 + 3.0 * c3 * ts), p.x[i] + ts))
        lo = min(cands, key=lambda c: c[0])
        hi = max(cands, key=lambda c: c[0])
        fp_min[i], at_min[i] = lo
        fp_max[i], at_max[i] = hi
    min_f2 = np.minimum(f2l, f2r)
    at_f2 = np.where(f2l <= f2r, p.x[:-1], p.x[1:])
    return {"K_left": p.x[:-1].copy(), "K_right": p.x[1:].copy(), "h": p.h.copy(),
            "f2_left": f2l, "f2_right": f2r, "min_f2": min_f2, "min_f2_h2": min_f2 * p.h * p.h,
            "at_K_min_f2": at_f2, "fp_min": fp_min, "at_K_fp_min": at_min, "fp_max": fp_max,
            "at_K_fp_max": at_max}


#: QL3 precedence of the interpolant checks (after the node battery)
CHECK_PRECEDENCE = ("interp.slope", "interp.convexity", "interp.monotone")


def interp_report(K: Any, C: Any, *, S: float, r: float, T: float, call_bid: Any = None,
                  call_ask: Any = None, rel_tol: float = 1e-6,
                  dense_points: int = 20) -> dict[str, Any]:
    """Every interval's exact interpolant check (contract §10.1, QL3; DO-20, DO-28).

    tol_i = max(rel_tol S, 0.5 max(hs_i, hs_{i+1})), hs = (ask - bid)/2 (0 without quotes).
    ``failures`` lists every failing (check, interval) in the precedence slope -> convexity ->
    monotone (intervals ascending within a check). Each entry has the ``LadderArbitrageError.report``
    keys check_id, interval (index), K (location of the extreme), magnitude (|breach| >= 0, in the
    check's unit), tol (the currency tol_i), plus K_interval (K_i, K_{i+1}), at_K (= K), value
    (signed: min f' + e^{-rT}, min f'' h^2, or max f'), threshold (tol_i / h_i for slope and
    monotone, tol_i for convexity) and unit ("slope" or "currency"). ``worst`` maps each failing
    check to its worst entry; ``first`` is the worst entry of the first failing check in the
    precedence (what a refusal reports), None when the interpolant passes. ``extremes`` holds
    ``interval_extremes``; ``dense_min_f2`` is a dense-grid confirmation (``dense_points`` per
    interval).
    """
    Ka, Ca = np.asarray(K, dtype=float), np.asarray(C, dtype=float)
    p = Pchip(Ka, Ca)
    ex = interval_extremes(p)
    n = p.h.size
    if call_bid is None or call_ask is None:
        hs = np.zeros(Ka.size)
    else:
        hs = 0.5 * (np.asarray(call_ask, dtype=float) - np.asarray(call_bid, dtype=float))
    tol = np.maximum(rel_tol * float(S), 0.5 * np.maximum(hs[:-1], hs[1:]))
    DF = math.exp(-float(r) * float(T))
    slope_val = ex["fp_min"] + DF
    rows: dict[str, list[dict[str, Any]]] = {c: [] for c in CHECK_PRECEDENCE}

    def row(cid: str, i: int, at: float, value: float, thr: float, unit: str) -> dict[str, Any]:
        return {"check_id": cid, "interval": i, "K": float(at), "magnitude": float(abs(value)),
                "tol": float(tol[i]), "K_interval": (float(Ka[i]), float(Ka[i + 1])),
                "at_K": float(at), "value": float(value), "threshold": float(thr), "unit": unit}

    for i in range(n):
        thr = float(tol[i] / p.h[i])
        if slope_val[i] < -thr:
            rows["interp.slope"].append(row("interp.slope", i, ex["at_K_fp_min"][i],
                                            slope_val[i], thr, "slope"))
        if ex["min_f2_h2"][i] < -tol[i]:
            rows["interp.convexity"].append(row("interp.convexity", i, ex["at_K_min_f2"][i],
                                                ex["min_f2_h2"][i], tol[i], "currency"))
        if ex["fp_max"][i] > thr:
            rows["interp.monotone"].append(row("interp.monotone", i, ex["at_K_fp_max"][i],
                                               ex["fp_max"][i], thr, "slope"))
    failures = [r_ for c in CHECK_PRECEDENCE for r_ in rows[c]]
    worst = {c: max(rows[c], key=lambda e: e["magnitude"]) for c in CHECK_PRECEDENCE if rows[c]}
    first = next((worst[c] for c in CHECK_PRECEDENCE if c in worst), None)
    grid = np.concatenate([np.linspace(Ka[i], Ka[i + 1], int(dense_points) + 1)[:-1]
                           for i in range(n)] + [Ka[-1:]])
    return {"passed": not failures, "failures": failures, "worst": worst, "first": first,
            "node_derivatives": p.m.copy(), "extremes": ex, "tol": tol, "DF": DF,
            "slope_value": slope_val, "dense_min_f2": float(np.min(p(grid, 2)))}


#: node checks of one call ladder in ``check_chain`` order (B1, the European level bounds, then
#: the strike-ladder kernels; rational_bounds.py)
NODE_CHECKS = ("B1.nonneg", "B3.call_lower", "B7.call_upper", "B6.call_monotone",
               "B11.call_slope", "B10.call_convex")


def node_violation(K: Any, C: Any, *, S: float, r: float, q: float, T: float) -> dict[str, Any]:
    """Lambda-form node battery of a European call ladder (ERRATA ME-11, ME-15; contract §10.4 G15).

    ``excess`` maps each of ``NODE_CHECKS`` to its excess array (positive = violation): B1 -C;
    B3 S e^{-qT} - K e^{-rT} - C; B7 C - S e^{-qT}; B6 s_i; B11 -e^{-rT} - s_i; B10 -(s_{i+1} - s_i)
    with the divided-difference slopes s_i (currency for B1 / B3 / B7, slope for B6 / B11, slope change
    for B10). ``magnitude`` is each check's maximum excess, ``at_index`` its node (B1 / B3 / B7), slope
    index i (B6 / B11) or middle node i + 1 (B10), ``at_K`` the matching strike (the left strike of a
    slope), and ``violated`` the checks with a positive maximum, in ``NODE_CHECKS`` order.
    """
    Ka, Ca = np.asarray(K, dtype=float), np.asarray(C, dtype=float)
    DQ, DF = math.exp(-q * T), math.exp(-r * T)
    s = np.diff(Ca) / np.diff(Ka)
    exc = {
        "B1.nonneg": -Ca,
        "B3.call_lower": S * DQ - Ka * DF - Ca,
        "B7.call_upper": Ca - S * DQ,
        "B6.call_monotone": s,
        "B11.call_slope": -DF - s,
        "B10.call_convex": -np.diff(s),
    }
    mags, where, at_K = {}, {}, {}
    for cid in NODE_CHECKS:
        e = exc[cid]
        i = int(np.argmax(e))
        mags[cid] = float(e[i])
        where[cid] = i + 1 if cid == "B10.call_convex" else i
        at_K[cid] = float(Ka[where[cid]])
    return {"excess": exc, "slopes": s, "magnitude": mags, "at_index": where, "at_K": at_K,
            "violated": tuple(c for c in NODE_CHECKS if mags[c] > 0.0)}


# --------------------------------------------------------------------------------------------- #
# H. quote ladder: nodes, parity puts, plug solve, T4 recovery, IVs, sticky strike, deep bounds
# --------------------------------------------------------------------------------------------- #
def ladder_nodes(lo: float, hi: float, step: float, *, level: float | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Mock ladder: K = round(arange(lo, hi + 1e-9, step), 10) x L and C = BS at the mock skew
    (the "5% ladder" is (0.70, 1.50, 0.05): 17 nodes)."""
    L = MOCK["level"] if level is None else float(level)
    K = np.round(np.arange(lo, hi + 1e-9, step), 10) * L
    return K, np.asarray(_mock_bs(K, "call"), dtype=float)


def mock_precedence_scan(lows: Sequence[float] | None = None,
                         steps: Sequence[float] = (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2)
                         ) -> dict[str, Any]:
    """DO-28 co-breach scan of the architect (``arch_rev2/ladder_precedence.py``): mock ladders
    lo..1.5 L for lo in ``lows`` (default arange(0.3, 0.7001, 0.05)) and every step (ladders with
    fewer than 3 nodes skipped), each through ``interp_report`` with the default tolerance.
    Returns n_ladders, n_slope (ladders with an ``interp.slope`` failure), n_slope_only (of those,
    without an ``interp.convexity`` failure), n_convexity and the slope-breaching (lo, step) list."""
    lo_grid = np.arange(0.3, 0.7001, 0.05) if lows is None else np.asarray(lows, dtype=float)
    M = MOCK
    n = n_slope = n_only = n_conv = 0
    slope_cases = []
    for lo in lo_grid:
        for step in steps:
            K, C = ladder_nodes(float(lo), 1.5, float(step))
            if K.size < 3:
                continue
            n += 1
            ids = {f["check_id"] for f in interp_report(K, C, S=M["spot"], r=M["r"],
                                                         T=M["T"])["failures"]}
            n_conv += "interp.convexity" in ids
            if "interp.slope" in ids:
                n_slope += 1
                n_only += "interp.convexity" not in ids
                slope_cases.append((round(float(lo), 10), float(step)))
    return {"n_ladders": n, "n_slope": n_slope, "n_slope_only": n_only, "n_convexity": n_conv,
            "slope_cases": tuple(slope_cases)}


def ladder_put(p: Pchip, k: Any, *, S: float, r: float, q: float, T: float):
    """P_L(k) = C_L(k) - S e^{-qT} + k e^{-rT} (parity on the interpolated call)."""
    ka = np.asarray(k, dtype=float)
    out = np.asarray(p(ka), dtype=float) - S * math.exp(-q * T) + ka * math.exp(-r * T)
    return float(out) if ka.ndim == 0 else out


def _market(S, r, q, T) -> dict[str, float]:
    M = MOCK
    return {"S": M["spot"] if S is None else float(S), "r": M["r"] if r is None else float(r),
            "q": M["q"] if q is None else float(q), "T": M["T"] if T is None else float(T)}


def ladder_fixed(K: Any, C: Any, *, S: float | None = None, r: float | None = None,
                 q: float | None = None, T: float | None = None, m: float | None = None,
                 ref: float | None = None, level: float | None = None,
                 ratios: Sequence[float] | None = None) -> dict[str, Any]:
    """Fixed legs off the ladder (defaults: the Ticket-A mock): the deep call at the forward
    intrinsic FI = S e^{-qT} - K_d e^{-rT} when K_d < K_min (else the PCHIP call), the buffer puts by
    parity (K_a, K_b must lie in [K_min, K_max]: ValueError naming the role otherwise, QL6).
    Returns K_d, K_a, K_b, FI (the deep call value), deep_below_range, P_a, P_b, fixed, budget
    (m ref), level."""
    M = MOCK
    kw = _market(S, r, q, T)
    m = M["multiplier"] if m is None else float(m)
    ref = M["reference"] if ref is None else float(ref)
    L = M["level"] if level is None else float(level)
    rat = M["ratios"] if ratios is None else tuple(ratios)
    p = Pchip(K, C)
    Kd, Ka, Kb = (float(x) * L for x in rat)
    for role, k in (("buffer_start", Ka), ("buffer_end", Kb)):
        if not (p.x[0] <= k <= p.x[-1]):
            raise ValueError(f"{role} strike {k!r} outside the quoted range "
                             f"[{float(p.x[0])!r}, {float(p.x[-1])!r}]")
    deep_below = Kd < p.x[0]
    Cd = (kw["S"] * math.exp(-kw["q"] * kw["T"]) - Kd * math.exp(-kw["r"] * kw["T"])
          if deep_below else float(p(Kd)))
    Pa = ladder_put(p, Ka, **kw)
    Pb = ladder_put(p, Kb, **kw)
    return {"K_d": Kd, "K_a": Ka, "K_b": Kb, "FI": Cd, "deep_below_range": bool(deep_below),
            "P_a": Pa, "P_b": Pb, "fixed": Cd + Pa - Pb, "budget": m * ref, "level": L}


def ladder_plug(K: Any, C: Any, *, S: float | None = None, r: float | None = None,
                q: float | None = None, T: float | None = None, m: float | None = None,
                ref: float | None = None, level: float | None = None,
                ratios: Sequence[float] | None = None, bracket: Sequence[float] | None = None,
                xtol: float = 1e-12) -> dict[str, float]:
    """Plug solve off the ladder: g(K) = fixed - C_L(K) - m ref by brentq on bracket x L.

    ``bracket=None`` means (1.01, K_max / L). An explicit bracket must lie inside the quoted range
    [K_min, K_max] (ValueError naming ``bracket`` otherwise, before any pricing: QL6, no
    extrapolation); g without a sign change on it raises ValueError with g(lo), g(hi) (g(K_max) < 0
    is the library's PlugExistenceError case "d"). Returns plug, cap (vs level), fixed, FI, P_a, P_b,
    C_plug, dCdK_plug (exact PCHIP derivative), budget, residual, bracket_lo, bracket_hi, g_lo, g_hi.
    """
    fx = ladder_fixed(K, C, S=S, r=r, q=q, T=T, m=m, ref=ref, level=level, ratios=ratios)
    p = Pchip(K, C)
    L = fx["level"]
    K_min, K_max = float(p.x[0]), float(p.x[-1])
    if bracket is None:
        lo, hi = 1.01 * L, K_max
    else:
        lo, hi = float(bracket[0]) * L, float(bracket[1]) * L
        if lo < K_min or hi > K_max:
            raise ValueError(f"bracket [{lo!r}, {hi!r}] is not inside the quoted range "
                             f"[{K_min!r}, {K_max!r}]")
    fixed, budget = fx["fixed"], fx["budget"]

    def g(k: float) -> float:
        return fixed - float(p(k)) - budget

    glo, ghi = g(lo), g(hi)
    if not (glo < 0.0 < ghi):
        raise ValueError(f"no plug on [{lo!r}, {hi!r}]: g(lo) = {glo!r}, g(hi) = {ghi!r}")
    plug = float(optimize.brentq(g, lo, hi, xtol=xtol, rtol=4.0 * _EPS, maxiter=500))
    return {"plug": plug, "cap": plug / L - 1.0, "fixed": fixed, "FI": fx["FI"], "P_a": fx["P_a"],
            "P_b": fx["P_b"], "C_plug": float(p(plug)), "dCdK_plug": float(p(plug, 1)),
            "budget": budget, "residual": g(plug), "bracket_lo": lo, "bracket_hi": hi,
            "g_lo": glo, "g_hi": ghi}


def ladder_plant(K: Any, C: Any, K_star: float, **kw: Any) -> dict[str, float]:
    """T4 recovery: m* = (fixed - C_L(K*)) / ref, then the plug solved at m* (``ladder_plug``
    keywords pass through). Returns m_star and recovered."""
    fx = ladder_fixed(K, C, **{k: v for k, v in kw.items() if k not in ("bracket", "xtol")})
    ref = MOCK["reference"] if kw.get("ref") is None else float(kw["ref"])
    m_star = (fx["fixed"] - float(Pchip(K, C)(K_star))) / ref
    kw2 = dict(kw)
    kw2["m"] = m_star
    return {"m_star": m_star, "recovered": ladder_plug(K, C, **kw2)["plug"]}


def ladder_sigma(K: Any, C: Any, k: float, *, S: float | None = None, r: float | None = None,
                 q: float | None = None, T: float | None = None, right: Any = "call") -> float:
    """sigma_L(k): the BS implied vol of the ladder price at the quote state (the PCHIP call, or
    its parity put for ``right="put"``)."""
    kw = _market(S, r, q, T)
    p = Pchip(K, C)
    price = float(p(k)) if float(_sign(right)) > 0.0 else ladder_put(p, k, **kw)
    return bs_iv(price, kw["S"], k, kw["T"], kw["r"], kw["q"], right)


def sticky_strike_price(sigma_L: float, k: float, *, S: float, T: float, r: float | None = None,
                        q: float | None = None, right: Any = "call") -> float:
    """Off-state ladder price: BS at the frozen sigma_L(k) (sticky strike, [H])."""
    rr = MOCK["r"] if r is None else float(r)
    qq = MOCK["q"] if q is None else float(q)
    return bs(S, k, T, rr, sigma_L, qq, right)


def deep_put_bounds(K: Any, C: Any, K_d: float, *, S: float | None = None, r: float | None = None,
                    q: float | None = None, T: float | None = None) -> tuple[float, float]:
    """Arbitrage bounds of the deep put at K_d < K_1 from put convexity on [0, K_1] (P(0) = 0):
    [max(0, P_1 + (K_d - K_1)(P_2 - P_1)/(K_2 - K_1)), (K_d/K_1) P_1], node puts by parity."""
    kw = _market(S, r, q, T)
    Ka, Ca = np.asarray(K, dtype=float), np.asarray(C, dtype=float)
    P = Ca - kw["S"] * math.exp(-kw["q"] * kw["T"]) + Ka * math.exp(-kw["r"] * kw["T"])
    lo = max(0.0, float(P[0] + (K_d - Ka[0]) * (P[1] - P[0]) / (Ka[1] - Ka[0])))
    return lo, float(K_d / Ka[0] * P[0])


def mock_deep_put_upper(k_min: float, *, step: float = 0.05) -> dict[str, float]:
    """Deep-put upper bound (K_d / K_1) P(K_1) of the mock ladder k_min..1.5 L at K_d = .01 L, with
    P(K_1) by parity from the node call (what a ladder computes) and directly from the
    cancellation-free ``bs_otm_quad`` put at the skew (G18; ERRATA DO-26, ME-13)."""
    M = MOCK
    K, C = ladder_nodes(k_min, 1.5, step)
    Kd, K1 = M["ratios"][0] * M["level"], float(K[0])
    parity = deep_put_bounds(K, C, Kd)[1]
    direct = Kd / K1 * bs_otm_quad(M["spot"], K1, M["T"], M["r"], mock_skew(K1), M["q"], "put")
    return {"K_1": K1, "K_d": Kd, "parity": parity, "direct": float(direct)}


# --------------------------------------------------------------------------------------------- #
# goldens (computed once with this module; recomputed by tests/infra/test_p6_oracle_greeks.py)
# --------------------------------------------------------------------------------------------- #
class Golden:
    """One contract acceptance row of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed once with this module; MC / Measured entries are documentation), the
    Appendix A provenance ``label`` (R-exact / Corrected / Derived / MC / Measured / [H]), ``errata``
    ids, the contract section ``where`` and a ``note``."""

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


#: contract Appendix A rows of this domain -> the GOLDENS ids that carry them
APPENDIX_A_ROWS = _ro({
    "G1-G7 (greeks)": ("G1", "G2", "G3,G4", "G5", "G6", "G7"),
    "G8-G10": ("G8", "G9", "G10"),
    "G11-G18": ("G11", "G12", "G13", "G15", "G16", "G17", "G18"),
    "G17b": ("G17b",),
    "perf": ("perf",),
})

# Values below were computed with the functions above (numpy 2.5.5 / scipy 1.18.1) and are
# recomputed on both venvs by tests/infra/test_p6_oracle_greeks.py.
_G: list[Golden] = [
    Golden('G1',
           {'minutes': 1.0},
           {'tau_min_years': 1.902587519025875e-06, 'minutes_per_year': 525600.0},
           'R-exact (arch-checked)',
           (), '§9.3 G1',
           '1 minute = 1/525600 ACT/365F years (GS2)'),
    Golden('G2',
           {'K': 7500.0,
            'sigma': 0.18,
            'r': 0.0,
            'q': 0.0,
            'contracts': -1000.0,
            'option_multiplier': 100.0,
            'futures_multiplier': 50.0,
            'A': 252.0,
            'S_lo': 7200.0,
            'S_hi': 7800.0,
            'n_S': 241,
            'sessions_lo': 1.0,
            'sessions_hi': 60.0,
            'n_sessions': 120,
            'tau': 'sessions / A',
            'units': -100000.0},
           {'volga_min': -22390.317251856737,
            'volga_min_S': 7800.0,
            'volga_min_sessions': 11.908476904407856,
            'vanna_futures_min': -28.005125734025114,
            'vanna_futures_max': 26.580640313364242,
            'charm_futures_first_min': -239.2257628202782,
            'charm_futures_first_max': 244.71561641956106,
            'volga_min_240': -22390.269958216308,
            'volga_min_sessions_240': 11.989323859409007},
           'R-exact (GV-08 values; the location is grid-dependent)',
           ('GV-08', 'GV-17'), '§9.3 G2; §0.4 GV-08 clarification',
           'volga in USD (N volga vp^2), vanna_futures ES per vol point, charm_futures ES per '
           'session at the 1-session column; the 240-point sessions grid moves the volga '
           'location to 11.989'),
    Golden('G3,G4',
           {'S_continuous': 7800.0,
            'sessions_bounds': (1.0, 60.0),
            'unbounded_S': (7500.0, 11250.0),
            'max_over_S_bounds': (7000.0, 8000.0),
            'max_over_S_grid': 20001},
           {'volga_continuous_min': -22390.360157961237,
            'volga_continuous_sessions': 11.941389119067006,
            'volga_unbounded': {1.0: (-7766.149215040486, 7621.483234968573),
                                5.0: (-17536.918230675394, 7775.069383392381),
                                10.0: (-24982.83382940636, 7892.70367774804),
                                20.0: (-35695.60915926649, 8062.904049848574),
                                60.0: (-63411.44522258069, 8508.931708469918)},
            'max_abs_vanna': {1.0: (1.3595676529509524, 7415.436965235659),
                              0.1: (1.3491062934147477, 7473.155463533358),
                              0.01: (1.3458065071799052, 7491.500605491756)},
            'max_abs_charm': {1.0: (30.834994368927603, 7415.436965235648),
                              0.1: (305.9773073464648, 7473.155463533358),
                              0.01: (3052.2891582840252, 7491.500605491756)},
            'max_abs_speed': {1.0: (3.385118261815808e-05, 7413.530383633886),
                              0.1: (0.0003357905180311845, 7472.963296780086),
                              0.01: (0.0033495757820497713, 7491.481324828429)},
            'phi1_over_sigma': 1.34428180288413,
            'atm': {1.0: {'vanna': 0.01256529878716088,
                          'charm': -0.2849809764928088,
                          'gamma': 0.00469104488054006,
                          'color': 0.5910906536798138,
                          'speed': -9.38208976108012e-07},
                    0.1: {'vanna': 0.003973553839000332,
                          'charm': -0.9012020106852753,
                          'gamma': 0.014834600998934577,
                          'color': 18.691657338791615,
                          'speed': -2.9669201997869157e-06},
                    0.01: {'vanna': 0.001256549871163026,
                           'charm': -2.8498551077977434,
                           'gamma': 0.04691119519008631,
                           'color': 591.081249385428,
                           'speed': -9.382239038017261e-06}}},
           'R-exact (GV-03, GV-17)',
           ('GV-03', 'GV-08', 'GV-17'), '§9.3 G3 / G4',
           'volga in USD (the contract prints $k); (value, location) pairs; max_abs_* are raw '
           'Greeks (vanna per 1.00 sigma, charm per year, speed per currency^2); atm = S = K '
           'values'),
    Golden('G5',
           {'S': 7500.0,
            'K': 7500.0,
            'sigma': 0.18,
            'r': 0.0,
            'q': 0.0,
            'tau': 1.902587519025875e-06,
            'S_off': 7575.0},
           {'price': 0.7428757041557219,
            'delta': 0.5000495250469437,
            'gamma': 0.21424168345588374,
            'vega': 4.127087224107348,
            'theta': -195227.734049174,
            'vanna': 0.00027513914827382316,
            'volga': -3.5334650891330026e-07,
            'charm': -13.015182269944932,
            'speed': -4.284833669117675e-05,
            'color': 56302.71527988506,
            'gamma_at_1.01K': 0.0},
           'R-exact (GS2 clamp cell)',
           ('GV-03', 'GV-18'), '§9.3 G5',
           'raw Greeks at tau_min = 1 minute; at S = 1.01 K the density underflows (d1 = 40), '
           'gamma 0.0'),
    Golden('G6',
           {'S': 745.38,
            'T': 1.0,
            'r': 0.042,
            'q': 0.0118,
            'strikes': (7.4538, 745.38, 670.842, 862.2231188134673),
            'rights': (1.0, -1.0, -1.0, 1.0),
            'sides': (1.0, 1.0, -1.0, -1.0),
            'sigmas': (0.567912576366952, 0.1626576, 0.17192932537788874, 0.14984304701818973),
            'units': 1599700.0},
           {'exact_plug': {'plug': 862.2231188134673,
                           'cap': 0.15675644478449557,
                           'fixed': 751.8903437642293,
                           'C_d': 729.4889822720211,
                           'P_a': 36.88783434056341,
                           'P_b': 14.486472848355099},
            'per_share': {'price': 737.1062820000002,
                          'delta': 0.5463028275043452,
                          'gamma': -0.0017329339623617464,
                          'vega': -147.68502464915485,
                          'theta': 30.122913572395703,
                          'rho': -329.90308043481133,
                          'epsilon': -407.2032015651888,
                          'rho_b': -737.1062820000002,
                          'vanna': -0.891195169709999,
                          'volga': -1572.9139502864164,
                          'charm': 0.10165115931561293,
                          'veta': 213.14607382307298,
                          'speed': -7.520110700025636e-06,
                          'zomma': -0.006418724376296941,
                          'color': 0.0007502316419972188,
                          'ultima': 23771.840293616817},
            'display': {'delta_units': 873920.633158701,
                        'delta_dollars': 651402961.5438325,
                        'gamma_units': -2772.1744595900855,
                        'gamma_pnl_1pct': -77009.80674574996,
                        'cash_gamma_1pct': -15401961.349149993,
                        'vega': -2362517.33931253,
                        'theta': 132020.8899774285,
                        'rho': -5277459.577715677,
                        'rho_b': -11791489.193154003,
                        'epsilon': -6514029.615438325,
                        'vanna': -14256.449129850855,
                        'volga': -251619.044627318,
                        'charm': 445.51057412927673,
                        'veta': 9341.637651911504,
                        'speed': -12.02992108683101,
                        'zomma': -102.68033384762217,
                        'color': 3.2880700211039753,
                        'ultima': 38027.81291769883}},
           'Derived (Phase 4 anchors; sticky strike)',
           ('DO-17', 'DO-22', 'GV-02'), '§9.3 G6',
           "cap strike = exact BS-skew plug (xtol 1e-12); pass the structure's own cap strike to"
           ' ticket_a_legs when comparing at rtol 1e-9; display at the default ConventionSet'),
    Golden('G7',
           {'cells': {'S0.9_T0.5': (670.842, 0.5),
                      'S1.1_T0.5': (819.918, 0.5),
                      'S1.0_T1d': (745.38, 0.0027397260273972603)},
            'legs': 'ticket_a_legs() (exact skew plug)'},
           {'S0.9_T0.5': {'S': 670.842,
                          'T': 0.5,
                          'per_share': {'price': 704.797227572232,
                                        'delta': 0.6414761085856854,
                                        'gamma': -0.0013607452154045076,
                                        'vega': -58.260064255825796,
                                        'theta': 27.56938258297609,
                                        'rho': -137.23405596819683,
                                        'epsilon': -215.1645578179192,
                                        'rho_b': -352.398613786116,
                                        'vanna': 1.1515215474555587,
                                        'volga': -55.08037657971079,
                                        'charm': -0.16078771015683382,
                                        'veta': 34.0470910306895,
                                        'speed': 3.3978125528937084e-05,
                                        'zomma': 0.004201134250820327,
                                        'color': -0.0017792990001615663,
                                        'ultima': -15376.59501914342},
                          'display': {'delta_units': 1026169.3309045209,
                                      'delta_dollars': 688397486.2826506,
                                      'gamma_units': -2176.784121082591,
                                      'gamma_pnl_1pct': -48980.79786018439,
                                      'cash_gamma_1pct': -9796159.572036877,
                                      'vega': -931986.2479004452,
                                      'theta': 120829.42826845712,
                                      'rho': -2195333.193323245,
                                      'rho_b': -5637320.624736498,
                                      'epsilon': -3441987.4314132533,
                                      'vanna': 18420.890194646574,
                                      'volga': -8811.207841456335,
                                      'charm': -704.6906847613344,
                                      'veta': 1492.1953841587397,
                                      'speed': 54.35480740864065,
                                      'zomma': 67.20554461037277,
                                      'color': -7.798204412488925,
                                      'ultima': -24597.939052123736}},
            'S1.1_T0.5': {'S': 819.918,
                          'T': 0.5,
                          'per_share': {'price': 792.0435879879547,
                                        'delta': 0.4858692467159226,
                                        'gamma': -0.0026222685360288277,
                                        'vega': -126.75985233525277,
                                        'theta': 39.415103505065645,
                                        'rho': -196.8353234795644,
                                        'epsilon': -199.1864705144129,
                                        'rho_b': -396.0217939939773,
                                        'vanna': -1.5586153573806427,
                                        'volga': -165.82459392782783,
                                        'charm': 0.3048176695741399,
                                        'veta': 192.20367944640202,
                                        'speed': -2.4368139619889117e-05,
                                        'zomma': 0.01567356863625004,
                                        'color': -0.0014772958827857638,
                                        'ultima': -7435.141452675364},
                          'display': {'delta_units': 777245.0339714614,
                                      'delta_dollars': 637277193.7638125,
                                      'gamma_units': -4194.842977085315,
                                      'gamma_pnl_1pct': -141002.4161757366,
                                      'cash_gamma_1pct': -28200483.235147316,
                                      'vega': -2027777.3578070386,
                                      'theta': 172746.13993713292,
                                      'rho': -3148774.669702592,
                                      'rho_b': -6335160.638521655,
                                      'epsilon': -3186385.968819063,
                                      'vanna': -24933.16987201814,
                                      'volga': -26526.96029063462,
                                      'charm': 1335.9365096376757,
                                      'veta': 8423.787013983818,
                                      'speed': -38.98171294993662,
                                      'zomma': 250.7300774740919,
                                      'color': -6.47460335258188,
                                      'ultima': -11893.995781844782}},
            'S1.0_T1d': {'S': 745.38,
                         'T': 0.0027397260273972603,
                         'per_share': {'price': 740.4037724766393,
                                       'delta': 0.505558752807013,
                                       'gamma': 0.0628561754380117,
                                       'vega': 15.562699046300827,
                                       'theta': -442.26231766946205,
                                       'rho': -0.9960832583817755,
                                       'epsilon': -1.0324202278555927,
                                       'rho_b': -2.028503486237368,
                                       'vanna': -0.013392830131487244,
                                       'volga': 0.0073023084751706316,
                                       'charm': -1.0113905121988689,
                                       'veta': -2839.454232723422,
                                       'speed': -0.0002227476782423452,
                                       'zomma': -0.386402960146871,
                                       'color': 11.474234111432459,
                                       'ultima': -0.17731533395518234},
                         'display': {'delta_units': 808742.3368653787,
                                     'delta_dollars': 602820363.052716,
                                     'gamma_units': 100551.02384818731,
                                     'gamma_pnl_1pct': 2793263.9260305422,
                                     'cash_gamma_1pct': 558652785.2061086,
                                     'vega': 248956.49664367433,
                                     'theta': -1938320.6289748999,
                                     'rho': -15934.343884333262,
                                     'rho_b': -32449.970269339174,
                                     'epsilon': -16515.62638500592,
                                     'vanna': -214.24510361340145,
                                     'volga': 1.168150286773046,
                                     'charm': -4432.66137634118,
                                     'veta': -124445.88865993585,
                                     'speed': -356.3294608842796,
                                     'zomma': -6181.288153469495,
                                     'color': 50288.58166591371,
                                     'ultima': -0.28365133972810525}}},
           'Derived (sticky strike: leg sigma frozen)',
           ('DO-17', 'DO-22'), '§9.3 G7',
           'per-share package Greeks and display values (N 1,599,700, default ConventionSet) per'
           ' cell'),
    Golden('G8',
           {'S': 100.0,
            'K': 100.0,
            'T': 0.25,
            'r': 0.05,
            'sigma': 0.2,
            'q': 0.02,
            'betas': (-0.8, -2.0, 0.5),
            'h': 0.001},
           {'base': {'call': {'delta': 0.5469963939951948,
                              'gamma': 0.03938634382447921,
                              'vega': 19.693171912239606,
                              'vanna': -0.049232929780599,
                              'volga': 0.3077058111287438},
                     'put': {'delta': -0.4480160851974875,
                             'gamma': 0.03938634382447921,
                             'vega': 19.693171912239606,
                             'vanna': -0.049232929780599,
                             'volga': 0.3077058111287438}},
            'shadow': {'call': {-0.8: {'delta_shadow': 0.389451018697278,
                                       'gamma_shadow': 0.04019376387288104,
                                       'eta_coefficient': -0.05169457626962895,
                                       'log_path_gamma': 0.04176921762586021},
                                -2.0: {'delta_shadow': 0.1531329557504027,
                                       'gamma_shadow': 0.04147874334015467,
                                       'eta_coefficient': -0.05538704600317387,
                                       'log_path_gamma': 0.04541737772260259},
                                0.5: {'delta_shadow': 0.6454622535563929,
                                      'gamma_shadow': 0.03890170717195144,
                                      'eta_coefficient': -0.047694400724955274,
                                      'log_path_gamma': 0.03791704857633946}},
                       'put': {-0.8: {'delta_shadow': -0.6055614604954043,
                                      'gamma_shadow': 0.04019376387288104,
                                      'eta_coefficient': -0.05169457626962895,
                                      'log_path_gamma': 0.04176921762586021},
                               -2.0: {'delta_shadow': -0.8418795234422796,
                                      'gamma_shadow': 0.04147874334015467,
                                      'eta_coefficient': -0.05538704600317387,
                                      'log_path_gamma': 0.04541737772260259},
                               0.5: {'delta_shadow': -0.34955022563628946,
                                     'gamma_shadow': 0.03890170717195144,
                                     'eta_coefficient': -0.047694400724955274,
                                     'log_path_gamma': 0.03791704857633946}}},
            'fd_linear': {'call': {-0.8: (0.38945101938114846, 0.0401937718663703),
                                   -2.0: (0.15313295787633407, 0.04147873422510884),
                                   0.5: (0.6454622529363796, 0.0389016880930626)},
                          'put': {-0.8: (-0.6055614598110548, 0.04019375809960479),
                                  -2.0: (-0.8418795213196439, 0.04147872711968148),
                                  0.5: (-0.34955022625582366, 0.03890170185982811)}},
            'fd_log': {'call': {-0.8: (0.38945101938114846, 0.04176922274723438),
                                -2.0: (0.1531329578550178, 0.0454173685326964),
                                0.5: (0.6454622529403764, 0.03791703306887939)},
                       'put': {-0.8: (-0.6055614598183823, 0.041769209424558085),
                               -2.0: (-0.8418795213442909, 0.04541736897678561),
                               0.5: (-0.349550226252493, 0.03791703306887939)}}},
           'Derived (GV-05; arch-checked Delta_sh at beta -0.8)',
           ('GV-05',), '§9.3 G8, FD identity',
           'fd_* are central differences (first, second) of V(S, sigma(S)) at S0 (h 1e-3): '
           'documentation of the identity, compared at atol 1e-7'),
    Golden('G9',
           {'S': 100.0,
            'K': 100.0,
            'T': 0.25,
            'r': 0.05,
            'sigma': 0.2,
            'q': 0.02,
            'beta': -0.8,
            'right': 'call',
            'h': 0.01,
            'e': 0.0001},
           {'eta_coefficient': -0.05169457626962895,
            'eta_fd': -0.05169534200710756,
            'vanna_alone': -0.049232929780599},
           'Derived (GV-05)',
           ('GV-05',), '§9.3 G9',
           "the dS*eta coefficient vanna + (beta/S) volga vs the spec's vanna alone"),
    Golden('G10',
           {'n_returns': 1000,
            'seed': 12345,
            'beta': -0.8,
            'drift': 0.0002,
            'ret_sd': 0.01,
            'eta_sd': 0.005,
            'window': 60,
            't0': 500,
            'perturbation': 'ret[t0 + 1:] *= 3; dsig[t0 + 1:] += 0.05 (return index)'},
           {'first_valid_index': 59,
            'full_sample_beta': -0.7885070741648458,
            'mean_valid_beta': -0.7932612419847982,
            'sd_valid_beta': 0.06452262407606747,
            'se_theory': 0.06565321642986127,
            'noiseless_max_abs_error': 2.9976021664879227e-15,
            'perturbation_change_at_501': 0.44480155590987747},
           'Derived (GS7; reader seed 12345)',
           (), '§9.3 G10',
           "synthetic_spot_iv(1000, -0.8, seed=12345) reproduces the reader's draws (returns "
           'first, then eta); noiseless_max_abs_error is a rounding measurement (bound 1e-12)'),
    Golden('G11',
           {'ladder': (0.7, 1.5, 0.05),
            'ladder_2p5': (0.7, 1.5, 0.025),
            'S': 745.38,
            'r': 0.042,
            'q': 0.0118,
            'T': 1.0,
            'm': 0.9889,
            'ref': 745.38,
            'ratios': (0.01, 1.0, 0.9),
            'bracket': (1.01, 1.5),
            'xtol': 1e-12},
           {'K': (521.766,
                  559.035,
                  596.304,
                  633.573,
                  670.842,
                  708.111,
                  745.38,
                  782.649,
                  819.918,
                  857.1869999999999,
                  894.456,
                  931.725,
                  968.994,
                  1006.263,
                  1043.532,
                  1080.801,
                  1118.07),
            'C': (237.3439165394388,
                  202.7945871886785,
                  169.28230829041277,
                  137.4014716857644,
                  107.87255735200081,
                  81.45270630305109,
                  58.80168313989715,
                  40.33801992247198,
                  26.134418428317282,
                  15.893900997909526,
                  9.018671119547843,
                  4.7463064073659025,
                  2.303040141387391,
                  1.0242867836159795,
                  0.4150974680002745,
                  0.15236783861822173,
                  0.05035107379307097),
            'plug': 862.311703843356,
            'cap': 0.15687529024572155,
            'fixed': 751.8903437642292,
            'FI': 729.4889822720211,
            'P_a': 36.88783434056336,
            'P_b': 14.48647284835522,
            'C_plug': 14.784061764229245,
            'dCdK_plug': -0.21225705453609367,
            'exact_plug': 862.2231188134673,
            'exact_cap': 0.15675644478449557,
            'dcap_bp': 1.1884546122607365,
            'plug_2p5': 862.2352324158098,
            'cap_2p5': 0.15677269636401547,
            'dcap_bp_2p5': 0.16251579519893058},
           'Derived (Phase 4 anchors: exact skew plug, parity puts)',
           ('DO-14', 'DO-26'), '§10.4 nodes and parity, G11',
           'PCHIP on the 17 node calls; puts by parity (= the BS skew puts at the nodes); deep '
           'leg at the forward intrinsic; dcap in bp of L'),
    Golden('G12',
           {'ladder': (0.7, 1.5, 0.05), 'bracket': (1.01, 1.5), 'xtol': 1e-12},
           {'node_1.15L': {'K_star': 857.1869999999999,
                           'm_star': 0.9874110423761299,
                           'recovered': 857.1869999999999},
            'between_1.17L': {'K_star': 872.0945999999999,
                              'm_star': 0.9915684667535893,
                              'recovered': 872.0945999999998}},
           'Derived',
           (), '§10.4 G12',
           'T4 recovery: m* planted at K*, plug re-solved'),
    Golden('G13',
           {'ladder': (0.7, 1.5, 0.05), 'S_shift': 1.02, 'T_short': 0.5},
           {'K_1.10L': {'K': 819.918,
                        'sigma_L': 0.15427030417721943,
                        'price_S_1.02': 31.874458604245074,
                        'price_T_0.5': 11.309794632458901},
            'K_plug': {'K': 862.311703843356,
                       'sigma_L': 0.14991628597550707,
                       'price_S_1.02': 18.68391070266733,
                       'price_T_0.5': 4.397655023453586},
            'K_1.17L': {'K': 872.0945999999999,
                        'sigma_L': 0.14890737893583836,
                        'price_S_1.02': 16.314567051500855,
                        'price_T_0.5': 3.439295198189891},
            'dCdK_plug': -0.21225705453609367,
            'blotter': {'cap_iv': 0.14991628597550707,
                        'put_iv_a': 0.16265760000000004,
                        'put_iv_b': 0.17192932537788885}},
           'Derived ([H] sticky strike)',
           (), '§10.4 G13, blotter (S7)',
           'sigma_L = BS IV of the ladder price; off-state prices BS at the frozen sigma_L'),
    Golden('G15',
           {'ladder': (0.7, 1.5, 0.05),
            'butterfly': 'C(1.10 L) += 3.0',
            'call_spread': 'C(1.20 L) = C(1.15 L) + 0.5',
            'S': 745.38,
            'r': 0.042,
            'q': 0.0118,
            'T': 1.0},
           {'butterfly': {'violated': ('B10.call_convex',),
                          'B10': 0.054654429586334485,
                          'B10_at_K': 819.918},
            'call_spread': {'violated': ('B6.call_monotone', 'B10.call_convex'),
                            'B6': 0.013415975743915813,
                            'B6_at_K': 857.1869999999999,
                            'B10': 0.3259436687473133},
            'clean_5pct': (),
            'clean_10pct': (),
            'measured_check_chain': {'butterfly_B10': 0.054654429586332764,
                                     'call_spread_B6': 0.013415975743915813,
                                     'call_spread_B10': 0.32594366874731356}},
           'Derived (lambda-form, ME-11) / Measured (Phase 5 check_chain magnitudes)',
           ('ME-11', 'ME-15'), '§10.4 G15; §0.6 (G0)',
           "measured_check_chain: check_chain(mode='market') magnitudes re-run at G0 on 2cc035c "
           "(documentation; the oracle's lambda-form must agree at rtol 1e-9)"),
    Golden('G16',
           {'ladders': {'10pct_0.7': (0.7, 1.5, 0.1),
                        '5pct_0.5': (0.5, 1.5, 0.05),
                        '5pct_0.7': (0.7, 1.5, 0.05)},
            'rel_tol': 1e-06,
            'S': 745.38,
            'r': 0.042,
            'q': 0.0118,
            'T': 1.0},
           {'10pct_0.7': {'passed': False,
                          'check_ids': ('interp.convexity',),
                          'intervals': (1,),
                          'min_f2': -0.0001973965747336878,
                          'min_f2_h2': -1.0967182833624471,
                          'at_K': 596.304,
                          'interval': 1,
                          'nodes_violated': ()},
            '5pct_0.5': {'passed': False,
                         'check_ids': ('interp.convexity', 'interp.convexity'),
                         'intervals': (1, 2),
                         'min_f2': -1.4141650216996567e-05,
                         'min_f2_h2': -0.019642446140239193,
                         'at_K': 409.959,
                         'interval': 1,
                         'nodes_violated': ()},
            '5pct_0.7': {'passed': True,
                         'check_ids': (),
                         'intervals': (),
                         'min_f2': 1.3742295108640553e-05,
                         'min_f2_h2': 0.019087750536377877,
                         'at_K': 1080.801,
                         'interval': 15,
                         'nodes_violated': ()}},
           'Derived (DO-20 clarification)',
           ('DO-20',), '§10.4 G16',
           'node-clean ladders whose PCHIP is not convex; min over every interval of the exact '
           "f''"),
    Golden('G17',
           {'ladders': {'0.6_0.1': (0.6, 1.5, 0.1),
                        '0.4_0.2': (0.4, 1.5, 0.2),
                        '0.7_0.1': (0.7, 1.5, 0.1)},
            'rel_tol': 1e-06,
            'scan': 'mock_precedence_scan() defaults',
            'S': 745.38,
            'r': 0.042,
            'q': 0.0118,
            'T': 1.0},
           {'0.6_0.1': {'first': 'interp.slope',
                        'check_ids': ('interp.slope', 'interp.convexity', 'interp.convexity'),
                        'intervals': (0, 1, 2),
                        'm0': -0.9647128816432969,
                        'minus_DF': -0.9588697805724845,
                        'slope_value': -0.005843101070812429,
                        'slope_at_K': 447.228,
                        'convexity_value': -1.960208611140122,
                        'convexity_at_K': 521.766,
                        'nodes_violated': ()},
            '0.4_0.2': {'first': 'interp.slope',
                        'check_ids': ('interp.slope',
                                      'interp.slope',
                                      'interp.convexity',
                                      'interp.convexity'),
                        'intervals': (0, 1, 1, 2),
                        'm0': -0.971482377397229,
                        'minus_DF': -0.9588697805724845,
                        'slope_value': -0.01261259682474447,
                        'slope_at_K': 298.152,
                        'convexity_value': -33.65878645387258,
                        'convexity_at_K': 596.304,
                        'nodes_violated': ()},
            '0.7_0.1': {'first': 'interp.convexity',
                        'check_ids': ('interp.convexity',),
                        'intervals': (1,),
                        'm0': -0.95773346352643,
                        'minus_DF': -0.9588697805724845,
                        'slope_value': None,
                        'slope_at_K': None,
                        'convexity_value': -1.0967182833624471,
                        'convexity_at_K': 596.304,
                        'nodes_violated': ()},
            'scan': {'n_ladders': 63, 'n_slope': 43, 'n_slope_only': 0, 'n_convexity': 50}},
           'Derived (DO-28; architect Rev 2 co-breach scan)',
           ('DO-28', 'DO-20'), '§10.4 G17; §0.4 DO-28',
           "slope_value = worst min f' + e^{-rT} (signed); convexity_value = worst min f'' h^2; "
           'the scan counts ladders with a slope failure and, of those, ones without a convexity'
           ' failure (0)'),
    Golden('G17b',
           {'K': (100.0, 200.0, 300.0),
            'C': (300.0, 205.0, 175.0),
            'S': 380.0,
            'r': 0.042,
            'q': 0.0,
            'T': 1.0,
            'rel_tol': 1e-06},
           {'m': (-1.275, -0.456, 0.0),
            'min_f2': 0.00024000000000000245,
            'slope_value': -0.3161302194275154,
            'check_ids': ('interp.slope',),
            'secants': (-0.95, -0.3),
            'minus_DF': -0.9588697805724845,
            'nodes_violated': ()},
           'Derived (architect Rev 2, arch_rev2/ladder_precedence.py)',
           ('DO-28',), '§10.4 G17b; §0.4 DO-28',
           'a convex, node-feasible ladder whose PCHIP breaches the slope bound alone'),
    Golden('G18',
           {'ladder': (0.7, 1.5, 0.05),
            'K_d': 7.4538,
            'deep_leg_atol': 1e-06,
            'ladders_from': (0.5, 0.3, 0.2),
            'S': 745.38,
            'r': 0.042,
            'q': 0.0118,
            'T': 1.0},
           {'FI': 729.4889822720211,
            'bounds_0.70': (0.0, 0.014476580388135778),
            'bounds_exceed_tolerance': True,
            'upper': {0.5: {'K_1': 372.69,
                            'parity': 0.0003722265761689414,
                            'direct': 0.0003722265761666943},
                      0.3: {'K_1': 223.614,
                            'parity': 1.5345599535976362e-06,
                            'direct': 1.534559950769469e-06},
                      0.2: {'K_1': 149.076,
                            'parity': 3.029498287787646e-08,
                            'direct': 3.029498057881752e-08}}},
           'Derived (DO-26)',
           ('DO-14', 'DO-26', 'ME-13'), '§10.4 G18',
           'upper bound (K_d/K_1) P(K_1): parity = from the node call (what a ladder computes, '
           'absolute error ~ S eps), direct = cancellation-free bs_otm_quad put; compare with '
           'atol 1e-13'),
    Golden('perf',
           {'cells': 28920, 'legs': 4, 'order': 3},
           {'bsm_s_115680_cells': 0.038, 'price_positions_s': 0.07, 'guard_s': 1.0},
           'Measured',
           (), '§9.3 performance; Appendix A perf',
           'probe fa5_surface_perf.py (documentation; the performance test asserts the 1 s guard'
           ' only)'),
]

#: every golden of this domain, keyed by its contract row id
GOLDENS: Mapping[str, Golden] = MappingProxyType({g.id: g for g in _G})
del _G
