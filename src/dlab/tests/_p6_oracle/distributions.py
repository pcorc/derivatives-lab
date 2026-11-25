"""Distribution-law reference implementations for the Phase 6 tests (sub-gate G0-dist; contract §1.4).

Purpose
    The independent golden source for B3 (``dlab.distributions``: laws, the law pricer, smiles). Ported from
    the contract readers' scripts ``p6_design/distributions/d1_laws.py``, ``d2_truncation.py``,
    ``d3_pricing.py``, ``d8_otm_oracle.py`` (with the ``d6_gl.py`` / ``d7_payoff_form.py`` /
    ``d9_relative_xmax.py`` helpers it imports), ``d11_tt_gl.py`` and ``d12_laplace_compact.py`` (contract
    Appendix B), plus the Greek, smile and diagnostic recipes of ``d4_smiles_greeks.py`` / ``d5_checks.py``
    and the mixture E|z| of ``critic/c2_dist.py``. Contents:

    * standardized shape laws Z (E Z = 0, Var Z = 1) as small scalar classes: ``NormalZ``, ``LaplaceZ``
      (scale 1/√2), ``StdTZ`` (the raw standardized t: moments only, its MGF does not exist), ``TruncTZ``
      (the truncated standardized t, readings A and B), ``MixtureZ`` (the standardized Poisson-normal
      Merton terminal law, ERRATA GV-11) and the test-only ``SkewNormalZ`` (ERRATA GV-07 evidence);
    * closed-form moments (E|z| of the t is spec claim M9; κ⁻ = E[z²·1(z<0)] is ERRATA GV-07) and generic
      log-space quadrature of the same moments and of the MGF;
    * the truncated t of contract DL3: v(a) = Var(W | |W| ≤ a) by an incomplete-beta closed form or by
      quadrature, reading B (a/√v(a) = c by brentq), reading A (truncate at c, then rescale), and the
      ν = 4 closed forms;
    * an adaptive-quadrature law pricer in payoff form (``scipy.integrate.quad`` on geometric panels; the
      OTM side integrated directly with ``expm1``, the other side by parity) and its Greeks (claim M6);
    * a second, independent truncated-t pricer: composite 40-node Gauss-Legendre on 400 panels (d11);
    * the Laplace closed forms (the compact cancellation-free OTM form and the two-term form; GV-06) with
      closed-form Δ, Γ and scale-vega;
    * an accurate deep-OTM Black-Scholes oracle (``log_ndtr`` · ``expm1``), a log-price implied-vol
      inversion, and the composite-GL Normal-law pricer with the absolute and the strike-relative tail
      rules (the GV-28 evidence ladder);
    * an own Merton (1976) series (Poisson window as ERRATA MS-26);
    * the raw std-t divergence demo (contract DL5), the truncation-edge share mass and ln M_Z(s) − s²/2
      diagnostics, the GV-22 demonstration and an inverse-transform truncated-t sampler.

Equations
    Law pricer (contract DL4): F = S e^{(r−q)T}, DF = e^{−rT}, s = σ√T, μ = −ln M_Z(s), X = μ + sZ,
    k = ln(K/F), z_k = (k − μ)/s;
        call = DF·K·∫_{z_k}^{z_hi} expm1(s(z − z_k)) f_Z(z) dz,
        put = DF·K·∫_{z_lo}^{z_k} −expm1(s(z − z_k)) f_Z dz;   parity C − P = DF(F − K).
    Greeks (M6): Δ_C = e^{−qT}∫_{z_k} e^{μ+sz} f_Z dz, Δ_P = Δ_C − e^{−qT}, Γ = DF·K·f_Z(z_k)/(s S²),
        scale-vega = DF·F·√T·∫_{z_k} e^{μ+sz}(z + μ'(s)) f_Z dz, μ'(s) = −M_Z'(s)/M_Z(s).
    Std-t (M9): ℓ(z) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)) − (ν+1)/2·ln(1 + z²/(ν−2));
        E|z| = 2√(ν−2)Γ((ν+1)/2)/((ν−1)Γ(ν/2)√π); excess kurtosis 6/(ν − 4) (ν > 4), +∞ otherwise.
    Truncated t: W = sc·T_ν unit variance (sc = √((ν−2)/ν)), A = a/sc, x = A²/(ν + A²);
        P(|T| < A) = I_x(½, ν/2), E[W²·1(|W| < a)] = I_x(3/2, ν/2 − 1),
        E[|T|·1(|T| < A)] = 2√ν(1 − (1−x)^{(ν−1)/2})/((ν−1)B(½, ν/2)),
        E[T⁴·1(|T| < A)] = 3ν²/((ν−2)(ν−4))·I_x(5/2, ν/2 − 2) (ν > 4), 24[ln((R + A)/2) − A/R − A³/(3R³)]
        with R = √(4 + A²) (ν = 4), quadrature otherwise.
        Reading B: a/√v(a) = c, Z = W/√v(a) given |W| ≤ a, support exactly ±c; ν = 4: a = √(c² − 3),
        v(a) = a²/(a² + 3), P(|T| < A) = A(A² + 6)/(A² + 4)^{3/2} with A = a√2.
        Reading A: a = c, Z = W/√v(c), support ±c/√v(c).
    Mixture (GV-11): Λ = λτ, p_n = Poisson(n; Λ), s² = σ_d²τ + Λ(μ_J² + δ²), m_n = (n − Λ)μ_J/s,
        v_n = (σ_d²τ + nδ²)/s²; M_Z(u) = Σ p_n e^{u m_n + u² v_n/2}; P(z<0) = Σ p_n Φ(−m_n/√v_n);
        κ⁻ = Σ p_n[(m_n² + v_n)Φ(−m_n/√v_n) − m_n√v_n φ(m_n/√v_n)];
        E|z| = Σ p_n[√v_n√(2/π) e^{−m_n²/(2v_n)} + m_n(1 − 2Φ(−m_n/√v_n))];
        skew = Λ(μ_J³ + 3μ_Jδ²)/s³; excess kurtosis = Λ(μ_J⁴ + 6μ_J²δ² + 3δ⁴)/s⁴.
    Skew-normal (test only): Y ~ SN(a), δ = a/√(1 + a²), Z = (Y − δ√(2/π))/√(1 − 2δ²/π); partial moments
        of Y to m: M₀ = Φ(m) − 2T(m, a) (Owen's T), M₁ = −2φ(m)Φ(am) + δ√(2/π)Φ(m√(1 + a²)),
        M₂ = −2mφ(m)Φ(am) + M₀ − a/(π(1 + a²))·e^{−(1+a²)m²/2}.
    Laplace (GV-06): β = s/√2, μ = ln(1 − β²); call(k ≥ μ) = DF·K·β e^{−(k−μ)/β}/(2(1 − β)),
        put(k ≤ μ) = DF·K·β e^{(k−μ)/β}/(2(1 + β)); the other side by parity.
    Deep-OTM BS: call(K ≥ F) = DF·K·N(d₂)·expm1(ln(F/K) + ln N(d₁) − ln N(d₂)),
        put(K < F) = DF·F·N(−d₁)·expm1(ln(K/F) + ln N(−d₂) − ln N(−d₁)).
    Merton: C = Σ_n e^{−λ'T}(λ'T)ⁿ/n!·BS(S, K, T, r_n, σ_n), λ' = λm, m = e^{μ_J + δ²/2},
        r_n = r − λ(m − 1) + n ln m/T, σ_n = √(σ² + nδ²/T).

Units
    Prices, strikes and spots in currency; r, q, σ decimal per ACT/365F year; T in years; Z dimensionless.
    Γ per currency unit of S; vega per 1.00 σ (scale-vega: ∂V/∂σ at fixed law shape); θ = ∂V/∂t per
    calendar year; ρ = ∂V/∂r, ε = ∂V/∂q per 1.00.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain ("G-LAWS", "G-TT", "Normal ≡ BS, mixture ≡
    Merton", "Laplace", "GV-28 deep OTM", "truncated-t prices, U9 table", "smiles, D2") and three further
    §4.4 rows ("admissibility", "labels and diagnostics", "rvs MC") to its setup, its values (computed once
    with this module at full precision on numpy 2.5.5 / scipy 1.18.1; MC entries are documentation, never
    asserted as exact), provenance label and ERRATA ids. ``tests/infra/test_p6_oracle_dist.py`` recomputes
    every deterministic value; tests compare against values these functions compute inside the test, never
    against the contract's printed digits.

Limitations
    Scalar and slow by design: the adaptive pricer evaluates the density through Python callbacks
    (measured ≈ 0.5 ms per Normal / Laplace / truncated-t price, ≈ 9 ms per mixture price with 72
    components; the GL truncated-t setup ≈ 12 ms). The quadrature is accurate to ≈ 1e-13 relative on the
    integrals; an integration whose summed error estimate exceeds 1e-9 of Σ|panel values| raises
    RuntimeError rather than returning a doubtful number. ``MixtureZ`` requires σ_d > 0 (no Dirac
    component). ``StdTZ`` has no MGF, so it is never priced. ``bs_iv`` inverts on the OTM side by brentq on
    the log price (rel 1e-12 down to OTM 1e-14·F); an ITM price is first moved to the OTM side by parity,
    which loses digits when the OTM price is tiny against the intrinsic value. ``normal_gl_otm`` with the
    absolute rule returns 0 when z_k lies beyond the absolute limit (empty interval), where reader d9
    integrated the reversed interval (its "101%" at K 30). The skew-normal is test-only and is never priced.

Sources: Phase 6 interface contract §0.3 DL1–DL8, §1.4, §4.1–§4.4, Appendix A, Appendix B;
    SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8, §3.9, §6 A9, §9.6 (claims M6, M7, M9, M13); ERRATA GV-06,
    GV-07, GV-11, GV-22, GV-28, GV-29, MS-03, MS-26.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, optimize, special, stats

__all__ = [
    # constants
    "SQRT2", "LN2PI", "SQRT_2_OVER_PI", "LAPLACE_SCALE", "QUAD_EPSREL", "M0", "SMILE_K", "TRUNCATION_SD",
    # quadrature
    "quad_panels", "quad_line",
    # laws
    "NormalZ", "LaplaceZ", "StdTZ", "TruncTZ", "MixtureZ", "SkewNormalZ",
    # moments
    "normal_moments", "laplace_moments", "std_t_scale", "std_t_eabs", "std_t_moments", "std_t_logpdf_m9",
    "std_t_logpdf_scipy", "std_t_loglik_m9", "std_normal_logpdf", "mixture_moments", "skewnorm_moments",
    "moment_quad", "moments_by_quad", "mgf_by_quad",
    # truncated t
    "t_partial_moments", "trunc_t_constants", "trunc_t_nu4_closed", "trunc_t_gl_setup", "trunc_t_gl_price",
    "trunc_t_gl_log_mgf", "trunc_t_draws",
    # Black-Scholes
    "forward", "bs", "bs_otm", "bs_greeks", "bs_iv",
    # law pricer
    "law_otm_quad", "law_price_quad", "law_greeks_quad", "law_smile",
    # Laplace
    "laplace_price", "laplace_greeks",
    # Merton
    "merton_price", "mixture_from_merton",
    # GV-28 / GV-22 / diagnostics
    "normal_gl_otm", "gv28_ladder", "gv22_demo", "raw_t_partial_mgf", "edge_share_mass", "edge_q_mass",
    "log_mgf_excess",
    # goldens
    "Golden", "GOLDENS", "APPENDIX_A_IDS",
]

SQRT2 = math.sqrt(2.0)
LN2PI = math.log(2.0 * math.pi)
SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
#: Laplace scale b with Var = 2b² = 1 (contract DL1)
LAPLACE_SCALE = 1.0 / SQRT2
#: relative tolerance of every adaptive panel integral
QUAD_EPSREL = 1e-13
_QUAD_EPSABS = 1e-300
#: default truncation c of the truncated t, in final standard deviations (contract DL3, [H])
TRUNCATION_SD = 10.0
#: contract §4.4 market M0 (F = 101.005016708417)
M0: Mapping[str, float] = MappingProxyType({"S": 100.0, "T": 0.5, "r": 0.03, "q": 0.01, "sigma": 0.2})
#: smile log-moneyness grid k = ln(K/F) of the §4.4 IV goldens
SMILE_K = (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3)


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    """Read-only (recursive) copy of a mapping."""
    return MappingProxyType({k: _ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


# --------------------------------------------------------------------------------------------------- #
# quadrature
# --------------------------------------------------------------------------------------------------- #
def _breakpoints(a: float, b: float, anchors: Iterable[float], kinks: Iterable[float], first: float,
                 growth: float) -> list[float]:
    pts = {a, b}
    for c in anchors:
        if not math.isfinite(c):
            continue
        if a < c < b:
            pts.add(c)
        for sign in (1.0, -1.0):
            d = first
            while True:
                z = c + sign * d
                if (sign > 0.0 and z >= b) or (sign < 0.0 and z <= a):
                    break
                if a < z < b:
                    pts.add(z)
                d *= growth
    for kk in kinks:
        if a < kk < b:
            pts.add(float(kk))
    return sorted(pts)


def quad_panels(f: Callable[[float], float], a: float, b: float, *, anchors: Iterable[float] = (0.0,),
                kinks: Iterable[float] = (), first: float = 0.25, growth: float = 2.0,
                epsrel: float = QUAD_EPSREL, limit: int = 200) -> float:
    """∫_a^b f(z) dz by ``scipy.integrate.quad`` on panels whose breakpoints grow geometrically away from
    each anchor (offsets 0, ±first, ±first·growth, …) plus the kinks; the panel values are summed with
    ``math.fsum``. Finite a < b only (b ≤ a gives 0). Raises RuntimeError when the summed error estimate
    exceeds 1e-9 of Σ|panel values| (no silent failure)."""
    if not (math.isfinite(a) and math.isfinite(b)):
        raise ValueError("quad_panels needs finite limits")
    if b <= a:
        return 0.0
    pts = _breakpoints(a, b, anchors, kinks, first, growth)
    vals, errs = [], []
    for lo, hi in zip(pts[:-1], pts[1:]):
        out = integrate.quad(f, lo, hi, epsabs=_QUAD_EPSABS, epsrel=epsrel, limit=limit, full_output=1)
        vals.append(out[0])
        errs.append(out[1])
    total = math.fsum(vals)
    err = math.fsum(errs)
    if not math.isfinite(total) or err > 1e-9 * math.fsum(abs(v) for v in vals) + 1e-290:
        raise RuntimeError(f"quad_panels: integral {total!r} with error estimate {err!r} on [{a}, {b}]")
    return total


def quad_line(f: Callable[[float], float], lo: float, hi: float, *, kinks: Iterable[float] = (0.0,),
              epsabs: float = 1e-15, epsrel: float = QUAD_EPSREL, limit: int = 500) -> float:
    """∫_lo^hi f by ``scipy.integrate.quad`` split at the kinks; infinite limits use QAGI (log-space
    integrands only). Used for moments and MGFs over the whole support (reader d1)."""
    pts = sorted({float(lo), float(hi)} | {float(k) for k in kinks if lo < k < hi})
    vals, errs = [], []
    for x0, x1 in zip(pts[:-1], pts[1:]):
        out = integrate.quad(f, x0, x1, epsabs=epsabs, epsrel=epsrel, limit=limit, full_output=1)
        vals.append(out[0])
        errs.append(out[1])
    total = math.fsum(vals)
    if not math.isfinite(total) or math.fsum(errs) > 1e-9 * math.fsum(abs(v) for v in vals) + 10.0 * epsabs:
        raise RuntimeError(f"quad_line: integral {total!r} with error estimate {math.fsum(errs)!r}")
    return total


# --------------------------------------------------------------------------------------------------- #
# laws (standardized shapes Z; scalar math densities for the adaptive quadrature)
# --------------------------------------------------------------------------------------------------- #
class _Law:
    """Base: ``logpdf`` (scalar, math), ``support``, ``kinks``; the MGF defaults to quadrature."""

    name = "law"
    support: tuple[float, float] = (-math.inf, math.inf)
    kinks: tuple[float, ...] = ()

    def logpdf(self, z: float) -> float:                      # pragma: no cover - abstract
        raise NotImplementedError

    def pdf(self, z: float) -> float:
        return math.exp(self.logpdf(z))

    def _integrate(self, g: Callable[[float], float]) -> float:
        lo, hi = self.support
        if math.isfinite(lo) and math.isfinite(hi):
            return quad_panels(g, lo, hi, anchors=(0.0,), kinks=self.kinks)
        return quad_line(g, lo, hi, kinks=(0.0,) + tuple(self.kinks))

    def log_mgf(self, u: float) -> float:
        return math.log(self._integrate(lambda z: math.exp(u * z + self.logpdf(z))))

    def dlog_mgf(self, u: float) -> float:
        """M_Z'(u)/M_Z(u)."""
        m1 = self._integrate(lambda z: z * math.exp(u * z + self.logpdf(z)))
        return m1 / math.exp(self.log_mgf(u))

    def hi_limit(self, s: float, zk: float) -> float:
        return self.support[1]

    def lo_limit(self, s: float, zk: float) -> float:
        return self.support[0]


class NormalZ(_Law):
    """Standard normal shape: M(u) = e^{u²/2}."""

    name = "normal"

    def logpdf(self, z: float) -> float:
        return -0.5 * z * z - 0.5 * LN2PI

    def cdf(self, z):
        return special.ndtr(np.asarray(z, dtype=float))

    def log_mgf(self, u: float) -> float:
        return 0.5 * u * u

    def dlog_mgf(self, u: float) -> float:
        return u

    def hi_limit(self, s: float, zk: float) -> float:
        return max(zk, s, 0.0) + 60.0

    def lo_limit(self, s: float, zk: float) -> float:
        return min(zk, 0.0) - 60.0


class LaplaceZ(_Law):
    """Standardized Laplace (scale b = 1/√2): f(z) = e^{−√2|z|}/√2, M(u) = 1/(1 − u²/2) for |u| < √2."""

    name = "laplace"
    kinks = (0.0,)

    def logpdf(self, z: float) -> float:
        return -SQRT2 * abs(z) - 0.5 * math.log(2.0)

    def cdf(self, z):
        z = np.asarray(z, dtype=float)
        h = 0.5 * np.exp(-SQRT2 * np.abs(z))
        return np.where(z < 0.0, h, 1.0 - h)

    def log_mgf(self, u: float) -> float:
        return -math.log1p(-0.5 * u * u) if abs(u) < SQRT2 else math.inf

    def dlog_mgf(self, u: float) -> float:
        return u / (1.0 - 0.5 * u * u)

    def hi_limit(self, s: float, zk: float) -> float:
        # the share-measure tail e^{sz}f decays at the tilted rate √2 − s (GV-06, GV-22)
        return max(zk, 0.0) + 800.0 / (SQRT2 - abs(s))

    def lo_limit(self, s: float, zk: float) -> float:
        return min(zk, 0.0) - 800.0 / SQRT2


def std_t_scale(nu: float) -> float:
    """sc = √((ν − 2)/ν): W = sc·T_ν has unit variance."""
    return math.sqrt((nu - 2.0) / nu)


def _t_logc(nu: float) -> float:
    """ln of the raw t_ν density constant Γ((ν+1)/2)/(Γ(ν/2)√(νπ))."""
    return math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu) - 0.5 * math.log(nu * math.pi)


class StdTZ(_Law):
    """Raw standardized Student t (unit variance, ν > 2). Moments only: M_Z(u) = +∞ for u ≠ 0."""

    def __init__(self, nu: float):
        if not nu > 2.0:
            raise ValueError("nu must exceed 2")
        self.nu = float(nu)
        self.sc = std_t_scale(nu)
        self._c = _t_logc(nu) - math.log(self.sc)
        self.name = "student_t"

    def logpdf(self, z: float) -> float:
        t = z / self.sc
        return self._c - 0.5 * (self.nu + 1.0) * math.log1p(t * t / self.nu)

    def cdf(self, z):
        return stats.t.cdf(np.asarray(z, dtype=float) / self.sc, self.nu)

    def log_mgf(self, u: float) -> float:
        return 0.0 if u == 0.0 else math.inf

    def dlog_mgf(self, u: float) -> float:
        if u != 0.0:
            return math.nan
        return 0.0


class TruncTZ(_Law):
    """Truncated standardized t (contract DL3). ``reading="B"``: final support exactly ±c;
    ``reading="A"``: truncate the unit-variance t at ±c, then rescale (support ±c/√v(c)).
    ``method`` ∈ {"betainc", "quad"} selects how v(a) and the partial moments are computed."""

    kinks = (0.0,)

    def __init__(self, nu: float, c: float = TRUNCATION_SD, *, reading: str = "B", method: str = "betainc"):
        self.const = trunc_t_constants(nu, c, reading=reading, method=method)
        self.nu = float(nu)
        self.c = float(c)
        self.reading = reading
        self.sc = std_t_scale(nu)
        self.rescale = self.const["rescale"]
        self.zmax = self.const["support"]
        self.support = (-self.zmax, self.zmax)
        self._c = (_t_logc(nu) - math.log(self.sc) - math.log(self.rescale) - math.log(self.const["kept_mass"]))
        self.name = "t_trunc"

    def logpdf(self, z: float) -> float:
        if abs(z) > self.zmax:
            return -math.inf
        t = z / (self.rescale * self.sc)
        return self._c - 0.5 * (self.nu + 1.0) * math.log1p(t * t / self.nu)

    def cdf(self, z):
        z = np.asarray(z, dtype=float)
        A = self.const["raw_A"]
        inner = (stats.t.cdf(np.clip(z, -self.zmax, self.zmax) / (self.rescale * self.sc), self.nu)
                 - stats.t.cdf(-A, self.nu)) / self.const["kept_mass"]
        return np.where(z <= -self.zmax, 0.0, np.where(z >= self.zmax, 1.0, inner))


class MixtureZ(_Law):
    """Standardized Poisson-normal mixture (Merton terminal law at horizon τ; ERRATA GV-11). Poisson
    window n ≤ ⌊Λ + 15√Λ + 60⌋ (MS-26); weights in log space."""

    def __init__(self, lam: float, mu_j: float, delta: float, sigma_d: float, tau: float):
        if not (lam >= 0.0 and delta >= 0.0 and sigma_d > 0.0 and tau > 0.0):
            raise ValueError("MixtureZ needs lam >= 0, delta >= 0, sigma_d > 0, tau > 0")
        self.lam, self.mu_j, self.delta, self.sigma_d, self.tau = (float(lam), float(mu_j), float(delta),
                                                                   float(sigma_d), float(tau))
        L = lam * tau
        s2 = sigma_d * sigma_d * tau + L * (mu_j * mu_j + delta * delta)
        self.s = math.sqrt(s2)
        if L == 0.0:
            n = np.zeros(1)
            self.logp = np.zeros(1)
        else:
            n = np.arange(int(L + 15.0 * math.sqrt(L) + 60.0) + 1, dtype=float)
            self.logp = -L + n * math.log(L) - special.gammaln(n + 1.0)
        self.n = n
        self.m = (n - L) * mu_j / self.s
        self.v = (sigma_d * sigma_d * tau + n * delta * delta) / s2
        self.sd = np.sqrt(self.v)
        self._lc = self.logp - np.log(self.sd) - 0.5 * LN2PI
        self._inv_sd = 1.0 / self.sd
        self.sigma_total = self.s / math.sqrt(tau)
        self.horizon = self.tau
        self.name = "poisson_normal_mixture"

    def logpdf(self, z: float) -> float:
        # a lean log-sum-exp (scipy.special.logsumexp costs ~0.1 ms per scalar call)
        a = self._lc - 0.5 * ((z - self.m) * self._inv_sd) ** 2
        mx = float(a.max())
        return mx + math.log(float(np.exp(a - mx).sum()))

    def cdf(self, z):
        z = np.asarray(z, dtype=float)
        p = np.exp(self.logp)
        return np.sum(p * special.ndtr((z[..., None] - self.m) / self.sd), axis=-1)

    def log_mgf(self, u: float) -> float:
        return float(special.logsumexp(self.logp + u * self.m + 0.5 * u * u * self.v))

    def dlog_mgf(self, u: float) -> float:
        e = self.logp + u * self.m + 0.5 * u * u * self.v
        w = np.exp(e - special.logsumexp(e))
        return float(np.sum(w * (self.m + u * self.v)))

    def hi_limit(self, s: float, zk: float) -> float:
        return max(zk, float(np.max(self.m + s * self.v))) + 60.0 * float(np.max(self.sd))

    def lo_limit(self, s: float, zk: float) -> float:
        return min(zk, float(np.min(self.m))) - 60.0 * float(np.max(self.sd))


class SkewNormalZ(_Law):
    """Standardized skew-normal(a) — test-only (ERRATA GV-07 evidence; not a P6 library law)."""

    def __init__(self, a: float):
        self.a = float(a)
        self.delta = a / math.sqrt(1.0 + a * a)
        self.mu_y = self.delta * SQRT_2_OVER_PI
        self.sd_y = math.sqrt(1.0 - self.mu_y * self.mu_y)
        self.name = "skew_normal"

    def logpdf(self, z: float) -> float:
        y = self.mu_y + self.sd_y * z
        return (math.log(self.sd_y) + math.log(2.0) - 0.5 * y * y - 0.5 * LN2PI
                + float(special.log_ndtr(self.a * y)))

    def cdf(self, z):
        y = self.mu_y + self.sd_y * np.asarray(z, dtype=float)
        return special.ndtr(y) - 2.0 * special.owens_t(y, self.a)

    def log_mgf(self, u: float) -> float:
        t = u / self.sd_y
        return (-u * self.mu_y / self.sd_y + 0.5 * t * t + math.log(2.0)
                + float(special.log_ndtr(self.delta * t)))


# --------------------------------------------------------------------------------------------------- #
# closed-form moments
# --------------------------------------------------------------------------------------------------- #
def normal_moments() -> dict[str, float]:
    return {"mean": 0.0, "var": 1.0, "skew": 0.0, "exkurt": 0.0, "eabs": SQRT_2_OVER_PI, "pneg": 0.5,
            "kneg": 0.5}


def laplace_moments() -> dict[str, float]:
    """E|z| = b = 1/√2, excess kurtosis 3, κ⁻ = P(z<0) = ½."""
    return {"mean": 0.0, "var": 1.0, "skew": 0.0, "exkurt": 3.0, "eabs": LAPLACE_SCALE, "pneg": 0.5,
            "kneg": 0.5}


def std_t_eabs(nu: float) -> float:
    """E|z| of the standardized t (spec claim M9)."""
    return (2.0 * math.sqrt(nu - 2.0) * math.exp(math.lgamma(0.5 * (nu + 1.0)) - math.lgamma(0.5 * nu))
            / ((nu - 1.0) * math.sqrt(math.pi)))


def std_t_moments(nu: float) -> dict[str, float]:
    """Standardized t: skewness 0 for ν > 3 (undefined, NaN, otherwise); excess kurtosis 6/(ν − 4) for
    ν > 4, else +∞; κ⁻ = P(z<0) = ½."""
    return {"mean": 0.0, "var": 1.0, "skew": 0.0 if nu > 3.0 else math.nan,
            "exkurt": 6.0 / (nu - 4.0) if nu > 4.0 else math.inf, "eabs": std_t_eabs(nu), "pneg": 0.5,
            "kneg": 0.5}


def std_normal_logpdf(z):
    """ln φ(z) (vectorized; floats for scalars)."""
    z = np.asarray(z, dtype=float)
    out = -0.5 * z * z - 0.5 * LN2PI
    return float(out) if out.ndim == 0 else out


def std_t_logpdf_m9(z, nu):
    """Unit-variance t log density in the M9 form (vectorized over z and ν)."""
    z, nu = np.broadcast_arrays(np.asarray(z, dtype=float), np.asarray(nu, dtype=float))
    out = (special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
           - 0.5 * (nu + 1.0) * np.log1p(z * z / (nu - 2.0)))
    return float(out) if out.ndim == 0 else out


def std_t_logpdf_scipy(z, nu):
    """The same density through ``scipy.stats.t.logpdf`` with scale √((ν−2)/ν) (independent route)."""
    z, nu = np.broadcast_arrays(np.asarray(z, dtype=float), np.asarray(nu, dtype=float))
    out = stats.t.logpdf(z, nu, scale=np.sqrt((nu - 2.0) / nu))
    return float(out) if out.ndim == 0 else out


def std_t_loglik_m9(eps, sigma2, nu):
    """Spec claim M9 log-likelihood term of ε with conditional variance σ²:
    lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)) − ½ln σ² − (ν+1)/2·ln(1 + ε²/(σ²(ν−2)))."""
    eps, sigma2, nu = np.broadcast_arrays(*(np.asarray(x, dtype=float) for x in (eps, sigma2, nu)))
    out = (special.gammaln(0.5 * (nu + 1.0)) - special.gammaln(0.5 * nu) - 0.5 * np.log(np.pi * (nu - 2.0))
           - 0.5 * np.log(sigma2) - 0.5 * (nu + 1.0) * np.log1p(eps * eps / (sigma2 * (nu - 2.0))))
    return float(out) if out.ndim == 0 else out


def mixture_moments(lam: float, mu_j: float, delta: float, sigma_d: float, tau: float) -> dict[str, float]:
    """Closed-form moments of the standardized mixture (component sums and cumulants)."""
    law = MixtureZ(lam, mu_j, delta, sigma_d, tau)
    L = lam * tau
    s = law.s
    p = np.exp(law.logp)
    m, v, sd = law.m, law.v, law.sd
    phi = np.exp(-0.5 * m * m / v) / math.sqrt(2.0 * math.pi)
    Phi_neg = special.ndtr(-m / sd)
    return {
        "s": s, "sigma_total": law.sigma_total,
        "mean": float(np.sum(p * m)), "var": float(np.sum(p * (v + m * m))),
        "skew": L * (mu_j ** 3 + 3.0 * mu_j * delta ** 2) / s ** 3,
        "exkurt": L * (mu_j ** 4 + 6.0 * mu_j ** 2 * delta ** 2 + 3.0 * delta ** 4) / s ** 4,
        "pneg": float(np.sum(p * Phi_neg)),
        "kneg": float(np.sum(p * ((m * m + v) * Phi_neg - m * sd * phi))),
        "eabs": float(np.sum(p * (sd * SQRT_2_OVER_PI * np.exp(-0.5 * m * m / v) + m * (1.0 - 2.0 * Phi_neg)))),
        "mu": -law.log_mgf(s),
    }


def skewnorm_moments(a: float) -> dict[str, float]:
    """Closed-form P(z<0), κ⁻, E|z|, skewness and excess kurtosis of the standardized skew-normal(a)."""
    law = SkewNormalZ(a)
    d, mu, sd = law.delta, law.mu_y, law.sd_y
    m = mu
    phi_m = math.exp(-0.5 * m * m) / math.sqrt(2.0 * math.pi)
    Phi_am = float(special.ndtr(a * m))
    M0 = float(special.ndtr(m)) - 2.0 * float(special.owens_t(m, a))
    M1 = -2.0 * phi_m * Phi_am + d * SQRT_2_OVER_PI * float(special.ndtr(m * math.sqrt(1.0 + a * a)))
    M2 = -2.0 * m * phi_m * Phi_am + M0 - a / (math.pi * (1.0 + a * a)) * math.exp(-0.5 * (1.0 + a * a) * m * m)
    b = d * SQRT_2_OVER_PI
    return {
        "mean": 0.0, "var": 1.0,
        "skew": 0.5 * (4.0 - math.pi) * b ** 3 / (1.0 - b * b) ** 1.5,
        "exkurt": 2.0 * (math.pi - 3.0) * b ** 4 / (1.0 - b * b) ** 2,
        "pneg": M0,
        "kneg": (M2 - 2.0 * mu * M1 + mu * mu * M0) / (sd * sd),
        "eabs": 2.0 * (mu * M0 - M1) / sd,
    }


def moment_quad(law: _Law, g: Callable[[float], float], *, lo: float | None = None,
                hi: float | None = None) -> float:
    """∫ g(z) f_Z(z) dz over the support (or [lo, hi]) in log space, split at 0 and the kinks."""
    a, b = law.support
    a = a if lo is None else max(a, lo)
    b = b if hi is None else min(b, hi)
    lp = law.logpdf

    def f(z: float) -> float:
        return g(z) * math.exp(lp(z))

    if math.isfinite(a) and math.isfinite(b):
        return quad_panels(f, a, b, anchors=(0.0,), kinks=law.kinks)
    return quad_line(f, a, b, kinks=(0.0,) + tuple(law.kinks))


def moments_by_quad(law: _Law, *, fourth: bool = True) -> dict[str, float]:
    """mass, mean, var, skew, exkurt, E|z|, P(z<0), κ⁻ by log-space quadrature (reader d1). With
    ``fourth=False`` the skewness and kurtosis are not computed (heavy-tailed t)."""
    out = {"mass": moment_quad(law, lambda z: 1.0)}
    m1 = moment_quad(law, lambda z: z)
    m2 = moment_quad(law, lambda z: z * z)
    out["mean"] = m1
    out["var"] = m2 - m1 * m1
    if fourth:
        v = out["var"]
        out["skew"] = moment_quad(law, lambda z: (z - m1) ** 3) / v ** 1.5
        out["exkurt"] = moment_quad(law, lambda z: (z - m1) ** 4) / v ** 2 - 3.0
    out["eabs"] = moment_quad(law, abs)
    out["pneg"] = moment_quad(law, lambda z: 1.0, hi=0.0)
    out["kneg"] = moment_quad(law, lambda z: z * z, hi=0.0)
    return out


def mgf_by_quad(law: _Law, u: float) -> float:
    """M_Z(u) = ∫ e^{uz} f_Z dz by log-space quadrature over the whole support."""
    lp = law.logpdf
    a, b = law.support
    if math.isfinite(a) and math.isfinite(b):
        return quad_panels(lambda z: math.exp(u * z + lp(z)), a, b, anchors=(0.0,), kinks=law.kinks)
    return quad_line(lambda z: math.exp(u * z + lp(z)), a, b, kinks=(0.0,) + tuple(law.kinks))


# --------------------------------------------------------------------------------------------------- #
# truncated t (contract DL3; readers d1, d2, d11)
# --------------------------------------------------------------------------------------------------- #
def t_partial_moments(nu: float, A: float, *, method: str = "betainc") -> dict[str, float]:
    """Raw t_ν partial moments on |T| < A: ``mass`` P(|T| < A), ``tail`` P(|T| ≥ A), ``m1`` E[|T|·1],
    ``m2`` E[T²·1], ``m4`` E[T⁴·1]. ``method="betainc"`` uses the incomplete-beta closed forms (ν = 4:
    elementary; m4 by quadrature for ν < 4); ``"quad"`` integrates the density (reader d2)."""
    if not (nu > 2.0 and A > 0.0):
        raise ValueError("t_partial_moments needs nu > 2 and A > 0")
    if method == "betainc":
        x = A * A / (nu + A * A)
        omx = nu / (nu + A * A)
        mass = float(special.betainc(0.5, 0.5 * nu, x))
        tail = float(special.betainc(0.5 * nu, 0.5, omx))
        m2 = nu / (nu - 2.0) * float(special.betainc(1.5, 0.5 * nu - 1.0, x))
        m1 = (2.0 * math.sqrt(nu) * -math.expm1(0.5 * (nu - 1.0) * math.log(omx))
              / ((nu - 1.0) * math.exp(float(special.betaln(0.5, 0.5 * nu)))))
        if nu > 4.0:
            m4 = 3.0 * nu * nu / ((nu - 2.0) * (nu - 4.0)) * float(special.betainc(2.5, 0.5 * nu - 2.0, x))
        elif nu == 4.0:
            R = math.sqrt(4.0 + A * A)
            m4 = 24.0 * (math.log(0.5 * (R + A)) - A / R - A ** 3 / (3.0 * R ** 3))
        else:
            m4 = _t_partial_quad(nu, A, lambda t: t ** 4)
        return {"mass": mass, "tail": tail, "m1": m1, "m2": m2, "m4": m4}
    if method == "quad":
        tail = 2.0 * float(stats.t.cdf(-A, nu))
        return {"mass": _t_partial_quad(nu, A, lambda t: 1.0), "tail": tail,
                "m1": _t_partial_quad(nu, A, lambda t: t), "m2": _t_partial_quad(nu, A, lambda t: t * t),
                "m4": _t_partial_quad(nu, A, lambda t: t ** 4)}
    raise ValueError("method must be 'betainc' or 'quad'")


def _t_partial_quad(nu: float, A: float, g: Callable[[float], float]) -> float:
    """2∫_0^A g(t) f_ν(t) dt (g even in |t|; raw t density)."""
    lc = _t_logc(nu)
    return 2.0 * quad_panels(lambda t: g(t) * math.exp(lc - 0.5 * (nu + 1.0) * math.log1p(t * t / nu)),
                             0.0, A, anchors=(0.0,))


def trunc_t_constants(nu: float, c: float = TRUNCATION_SD, *, reading: str = "B",
                      method: str = "betainc") -> dict[str, Any]:
    """Truncated standardized t constants. Reading B: a_pre solves a/√v(a) = c (brentq on (0, c]);
    reading A: a_pre = c. Returns a_pre (unit-variance-W units), raw_A (raw-t units), var_pre = v(a_pre),
    rescale = 1/√v, kept_mass, tail_mass_cut, support (final ±), eabs, exkurt, pneg, kneg."""
    if not nu > 2.0:
        raise ValueError("nu must exceed 2")
    if not c > math.sqrt(3.0):
        raise ValueError("c must exceed sqrt(3)")
    if reading not in ("A", "B"):
        raise ValueError("reading must be 'A' or 'B'")
    sc = std_t_scale(nu)

    def v_of(a: float) -> float:
        pm = t_partial_moments(nu, a / sc, method=method)
        return sc * sc * pm["m2"] / pm["mass"]

    if reading == "B":
        a = optimize.brentq(lambda x: x / math.sqrt(v_of(x)) - c, 1e-3, c, xtol=1e-15, rtol=1e-15, maxiter=500)
    else:
        a = float(c)
    A = a / sc
    pm = t_partial_moments(nu, A, method=method)
    var_pre = sc * sc * pm["m2"] / pm["mass"]
    rescale = 1.0 / math.sqrt(var_pre)
    m4z = rescale ** 4 * sc ** 4 * pm["m4"] / pm["mass"]
    return {"nu": float(nu), "c": float(c), "reading": reading, "method": method, "a_pre": a, "raw_A": A,
            "var_pre": var_pre, "rescale": rescale, "kept_mass": pm["mass"], "tail_mass_cut": pm["tail"],
            "support": float(c) if reading == "B" else a * rescale,
            "eabs": rescale * sc * pm["m1"] / pm["mass"], "exkurt": m4z - 3.0, "pneg": 0.5, "kneg": 0.5}


def trunc_t_nu4_closed(c: float = TRUNCATION_SD) -> dict[str, float]:
    """Reading B at ν = 4 in closed form: a = √(c² − 3), v = a²/(a² + 3), rescale = c/a, kept mass
    A(A² + 6)/(A² + 4)^{3/2} with A = a√2, tail mass e²(3 − e)/2 with e = 1 − A/R = 4/(R(R + A)),
    R = √(4 + A²) (no cancellation); E|z| and excess kurtosis from the elementary partial moments."""
    a = math.sqrt(c * c - 3.0)
    A = a * SQRT2
    R = math.sqrt(4.0 + A * A)
    mass = A * (A * A + 6.0) / R ** 3
    e = 4.0 / (R * (R + A))
    var_pre = a * a / (a * a + 3.0)
    rescale = c / a
    m1w = (1.0 - 8.0 / R ** 3) / SQRT2                       # E[|W|·1(|W| < a)], W = T/√2
    m4w = 6.0 * (math.log(0.5 * (R + A)) - A / R - A ** 3 / (3.0 * R ** 3))   # E[W⁴·1]
    return {"a_pre": a, "raw_A": A, "var_pre": var_pre, "rescale": rescale, "kept_mass": mass,
            "tail_mass_cut": 0.5 * e * e * (3.0 - e), "support": float(c), "eabs": rescale * m1w / mass,
            "exkurt": rescale ** 4 * m4w / mass - 3.0}


_XG40, _WG40 = np.polynomial.legendre.leggauss(40)


def _gl40(f: Callable[[np.ndarray], np.ndarray], a: float, b: float, n: int = 400) -> float:
    """Composite 40-node Gauss-Legendre on n uniform panels of [a, b] (reader d11)."""
    e = np.linspace(a, b, n + 1)
    h = np.diff(e)[:, None]
    z = e[:-1, None] + 0.5 * h * (_XG40 + 1.0)
    w = 0.5 * h * _WG40
    return float(np.sum(f(z) * w))


def trunc_t_gl_setup(nu: float, c: float = TRUNCATION_SD, *, reading: str = "B", panels: int = 400) -> dict:
    """Second, independent truncated-t setup (reader d11): v(a) by composite GL on [0, A] with
    ``scipy.stats.t.pdf``, reading B by brentq. Keys nu, sc, a, k (rescale), mass, zmax."""
    sc = std_t_scale(nu)

    def v(a: float) -> tuple[float, float]:
        A = a / sc
        mass = 1.0 - 2.0 * float(stats.t.cdf(-A, nu))
        m2 = 2.0 * sc * sc * _gl40(lambda t: t * t * stats.t.pdf(t, nu), 0.0, A, panels)
        return m2 / mass, mass

    if reading == "B":
        a = optimize.brentq(lambda x: x / math.sqrt(v(x)[0]) - c, 0.5, c, xtol=1e-15, rtol=1e-15, maxiter=500)
    elif reading == "A":
        a = float(c)
    else:
        raise ValueError("reading must be 'A' or 'B'")
    var, mass = v(a)
    k = 1.0 / math.sqrt(var)
    return {"nu": float(nu), "sc": sc, "a": a, "k": k, "mass": mass, "zmax": a * k, "panels": panels}


def _gl_logf(z: np.ndarray, P: Mapping[str, float]) -> np.ndarray:
    w = z / P["k"]
    return stats.t.logpdf(w / P["sc"], P["nu"]) - math.log(P["sc"]) - math.log(P["mass"]) - math.log(P["k"])


def trunc_t_gl_log_mgf(P: Mapping[str, float], u: float) -> float:
    """ln M_Z(u) of the GL setup ``P`` by composite GL on [−zmax, zmax]."""
    zm = P["zmax"]
    return math.log(_gl40(lambda z: np.exp(u * z + _gl_logf(z, P)), -zm, zm, P["panels"]))


def trunc_t_gl_price(P: Mapping[str, float], S: float, K: float, T: float, r: float, sigma: float,
                     q: float = 0.0, right: str = "call") -> float:
    """Truncated-t law price of ``right`` in payoff form by composite GL (reader d11; second method)."""
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sigma * math.sqrt(T)
    zm = P["zmax"]
    mu = -trunc_t_gl_log_mgf(P, s)
    k = math.log(K / F)
    zk = (k - mu) / s
    if right == "call":
        if zk >= zm:
            return 0.0
        return DF * K * _gl40(lambda z: np.expm1(mu + s * z - k) * np.exp(_gl_logf(z, P)), max(zk, -zm), zm,
                              P["panels"])
    if zk <= -zm:
        return 0.0
    return DF * K * _gl40(lambda z: -np.expm1(mu + s * z - k) * np.exp(_gl_logf(z, P)), -zm, min(zk, zm),
                          P["panels"])


def trunc_t_draws(nu: float, c: float, n: int, rng: np.random.Generator, *, reading: str = "B") -> np.ndarray:
    """Inverse-transform draws of the truncated standardized t (reader d4): U ~ U(F(−A), F(A)),
    Z = rescale·sc·F⁻¹(U)."""
    const = trunc_t_constants(nu, c, reading=reading)
    A = const["raw_A"]
    lo = float(stats.t.cdf(-A, nu))
    u = rng.uniform(lo, 1.0 - lo, size=n)
    return stats.t.ppf(u, nu) * std_t_scale(nu) * const["rescale"]


# --------------------------------------------------------------------------------------------------- #
# Black-Scholes (plain, accurate deep-OTM, Greeks, implied vol)
# --------------------------------------------------------------------------------------------------- #
def forward(S: float, T: float, r: float, q: float = 0.0) -> float:
    return S * math.exp((r - q) * T)


def bs(S, K, T, r, sigma, q=0.0, right="call"):
    """Black-Scholes-Merton price (vectorized; T, σ > 0)."""
    S, K, T, r, sigma, q = (np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    sT = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / sT + 0.5 * sT
    d2 = d1 - sT
    if right == "call":
        out = S * np.exp(-q * T) * special.ndtr(d1) - K * np.exp(-r * T) * special.ndtr(d2)
    elif right == "put":
        out = K * np.exp(-r * T) * special.ndtr(-d2) - S * np.exp(-q * T) * special.ndtr(-d1)
    else:
        raise ValueError("right must be 'call' or 'put'")
    return float(out) if out.ndim == 0 else out


def bs_otm(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> float:
    """Accurate OTM Black-Scholes price (reader d8): the call for K ≥ F, else the put, through
    ``log_ndtr`` and ``expm1`` (relative accuracy down to the smallest positive doubles)."""
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    if K >= F:
        ln2 = float(special.log_ndtr(d2))
        return DF * K * math.exp(ln2) * math.expm1(math.log(F / K) + float(special.log_ndtr(d1)) - ln2)
    ln1 = float(special.log_ndtr(-d1))
    return DF * F * math.exp(ln1) * math.expm1(math.log(K / F) + float(special.log_ndtr(-d2)) - ln1)


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
              right: str = "call") -> dict[str, float]:
    """Closed-form BSM Greeks: delta, gamma, vega (per 1.00 σ), theta (∂V/∂t per calendar year), rho
    (∂V/∂r), epsilon (∂V/∂q)."""
    sT = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q) * T) / sT + 0.5 * sT
    d2 = d1 - sT
    eq, er = math.exp(-q * T), math.exp(-r * T)
    pdf1 = math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
    N = special.ndtr
    gamma = eq * pdf1 / (S * sT)
    vega = S * eq * pdf1 * math.sqrt(T)
    decay = -S * eq * pdf1 * sigma / (2.0 * math.sqrt(T))
    if right == "call":
        return {"delta": eq * float(N(d1)), "gamma": gamma, "vega": vega,
                "theta": decay + q * S * eq * float(N(d1)) - r * K * er * float(N(d2)),
                "rho": K * T * er * float(N(d2)), "epsilon": -S * T * eq * float(N(d1))}
    if right == "put":
        return {"delta": -eq * float(N(-d1)), "gamma": gamma, "vega": vega,
                "theta": decay - q * S * eq * float(N(-d1)) + r * K * er * float(N(-d2)),
                "rho": -K * T * er * float(N(-d2)), "epsilon": S * T * eq * float(N(-d1))}
    raise ValueError("right must be 'call' or 'put'")


def bs_iv(price: float, S: float, K: float, T: float, r: float, q: float = 0.0, right: str = "call", *,
          lo: float = 1e-4, hi: float = 5.0) -> float:
    """Implied vol by brentq on the log of the accurate OTM price (the given price is first moved to the
    OTM side by parity). NaN for a nonpositive OTM price."""
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    otm_right = "call" if K >= F else "put"
    if right == otm_right:
        p = price
    elif right == "call":
        p = price - DF * (F - K)
    else:
        p = price + DF * (F - K)
    if not p > 0.0:
        return math.nan
    lp = math.log(p)

    def f(v: float) -> float:
        x = bs_otm(S, K, T, r, v, q)
        return (math.log(x) if x > 0.0 else -1e4) - lp

    return optimize.brentq(f, lo, hi, xtol=1e-16, rtol=1e-15, maxiter=500)


# --------------------------------------------------------------------------------------------------- #
# the adaptive-quadrature law pricer (payoff form; readers d3, d7, c2)
# --------------------------------------------------------------------------------------------------- #
def _setup(law: _Law, S: float, K: float, T: float, r: float, sigma: float, q: float):
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sigma * math.sqrt(T)
    lm = law.log_mgf(s)
    if not math.isfinite(lm):
        raise ValueError(f"inadmissible law {law.name}: M_Z(s) is not finite at s = {s!r}")
    mu = -lm
    k = math.log(K / F)
    return F, DF, s, mu, k, (k - mu) / s


def law_otm_quad(law: _Law, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
                 right: str = "call") -> float:
    """Price of ``right`` by its own payoff integral (any moneyness), no parity:
    call = DF·K·∫_{z_k} expm1(s(z − z_k)) f_Z, put = DF·K·∫^{z_k} −expm1(s(z − z_k)) f_Z."""
    F, DF, s, mu, k, zk = _setup(law, S, K, T, r, sigma, q)
    lo_s, hi_s = law.support
    lp = law.logpdf
    if right == "call":
        a = max(zk, lo_s)
        b = min(hi_s, law.hi_limit(s, zk))

        def f(z: float) -> float:
            x = s * (z - zk)
            lf = lp(z)
            if x < 1.0:
                return math.expm1(x) * math.exp(lf)
            return math.exp(x + lf) - math.exp(lf)
    elif right == "put":
        a = max(lo_s, law.lo_limit(s, zk))
        b = min(zk, hi_s)

        def f(z: float) -> float:
            return -math.expm1(s * (z - zk)) * math.exp(lp(z))
    else:
        raise ValueError("right must be 'call' or 'put'")
    if not a < b:
        return 0.0
    return DF * K * quad_panels(f, a, b, anchors=(0.0, zk), kinks=law.kinks)


def law_price_quad(law: _Law, S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
                   right: str = "call") -> float:
    """Contract DL4 recipe: the OTM side (call if K ≥ F, else put) by its payoff integral, the other side
    by parity C − P = DF(F − K)."""
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    otm_right = "call" if K >= F else "put"
    p = law_otm_quad(law, S, K, T, r, sigma, q, otm_right)
    if right == otm_right:
        return p
    if right == "call":
        return p + DF * (F - K)
    if right == "put":
        return p - DF * (F - K)
    raise ValueError("right must be 'call' or 'put'")


def law_greeks_quad(law: _Law, S: float, K: float, T: float, r: float, sigma: float,
                    q: float = 0.0) -> dict[str, float]:
    """Claim M6 Greeks by quadrature: delta_call, delta_put, gamma, vega (scale-vega at fixed shape)."""
    F, DF, s, mu, k, zk = _setup(law, S, K, T, r, sigma, q)
    lo_s, hi_s = law.support
    a = max(zk, lo_s)
    b = min(hi_s, law.hi_limit(s, zk))
    lp = law.logpdf
    mup = -law.dlog_mgf(s)
    if a < b:
        share = quad_panels(lambda z: math.exp(mu + s * z + lp(z)), a, b, anchors=(0.0, zk), kinks=law.kinks)
        vint = quad_panels(lambda z: math.exp(mu + s * z + lp(z)) * (z + mup), a, b, anchors=(0.0, zk),
                           kinks=law.kinks)
    else:
        share = vint = 0.0
    eq = math.exp(-q * T)
    return {"delta_call": eq * share, "delta_put": eq * share - eq,
            "gamma": DF * K * math.exp(lp(zk)) / (s * S * S),
            "vega": DF * F * math.sqrt(T) * vint, "mu": mu, "mu_prime": mup}


def law_smile(law: _Law | None, S: float, T: float, r: float, sigma: float, q: float = 0.0,
              ks: Sequence[float] = SMILE_K, *, pricer: Callable[..., float] | None = None) -> np.ndarray:
    """Implied vols at K = F e^k of the OTM option (call for k ≥ 0, put otherwise), priced by
    ``law_price_quad`` (or ``pricer(S, K, T, r, sigma, q, right)``) and inverted by ``bs_iv``."""
    F = S * math.exp((r - q) * T)
    out = []
    for k in ks:
        K = F * math.exp(k)
        right = "call" if k >= 0.0 else "put"
        p = (pricer(S, K, T, r, sigma, q, right) if pricer is not None
             else law_price_quad(law, S, K, T, r, sigma, q, right))
        out.append(bs_iv(p, S, K, T, r, q, right))
    return np.array(out)


# --------------------------------------------------------------------------------------------------- #
# Laplace closed forms (GV-06; readers d3, d4, d12)
# --------------------------------------------------------------------------------------------------- #
def laplace_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, right: str = "call",
                  *, form: str = "compact") -> float:
    """Laplace-law price in closed form. ``form="compact"``: the cancellation-free OTM form (call for
    k ≥ μ, put for k ≤ μ) and parity; ``"two_term"``: DF(F·I₁ − K·P(X > k)) (reader d3). s < √2."""
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    beta = sigma * math.sqrt(T) / SQRT2
    if not beta < 1.0:
        raise ValueError("Laplace price needs s = sigma*sqrt(T) < sqrt(2)")
    mu = math.log1p(-beta * beta)
    k = math.log(K / F)
    if form == "compact":
        if k >= mu:
            c = DF * K * beta * math.exp(-(k - mu) / beta) / (2.0 * (1.0 - beta))
            p = c - DF * (F - K)
        else:
            p = DF * K * beta * math.exp((k - mu) / beta) / (2.0 * (1.0 + beta))
            c = p + DF * (F - K)
    elif form == "two_term":
        if k >= mu:
            I1 = math.exp(k - (k - mu) / beta) / (2.0 * (1.0 - beta))
            Pk = 0.5 * math.exp(-(k - mu) / beta)
        else:
            I1 = 1.0 - math.exp(k + (k - mu) / beta) / (2.0 * (1.0 + beta))
            Pk = 1.0 - 0.5 * math.exp((k - mu) / beta)
        c = DF * (F * I1 - K * Pk)
        p = c - DF * (F - K)
    else:
        raise ValueError("form must be 'compact' or 'two_term'")
    if right == "call":
        return c
    if right == "put":
        return p
    raise ValueError("right must be 'call' or 'put'")


def laplace_greeks(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0) -> dict[str, float]:
    """Closed-form Laplace Greeks: Δ_C = e^{−qT}∫_k^∞ e^x f_X, Δ_P = Δ_C − e^{−qT}, Γ = DF·K·f_X(k)/S²
    (M6), and the scale-vega ∂C/∂σ (= ∂P/∂σ) from the compact form: ∂ ln C/∂β = 1/β + (k − μ)/β² −
    2/(1 − β²) + 1/(1 − β) (call side), ∂ ln P/∂β = 1/β − (k − μ)/β² + 2/(1 − β²) − 1/(1 + β) (put
    side), times ∂β/∂σ = √(T/2)."""
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    beta = sigma * math.sqrt(T) / SQRT2
    if not beta < 1.0:
        raise ValueError("Laplace Greeks need s = sigma*sqrt(T) < sqrt(2)")
    mu = math.log1p(-beta * beta)
    k = math.log(K / F)
    eq = math.exp(-q * T)
    fX = math.exp(-abs(k - mu) / beta) / (2.0 * beta)
    if k >= mu:
        I1 = math.exp(k - (k - mu) / beta) / (2.0 * (1.0 - beta))
        c = DF * K * beta * math.exp(-(k - mu) / beta) / (2.0 * (1.0 - beta))
        dlog = 1.0 / beta + (k - mu) / beta ** 2 - 2.0 / (1.0 - beta * beta) + 1.0 / (1.0 - beta)
        vega = c * dlog * math.sqrt(0.5 * T)
    else:
        I1 = 1.0 - math.exp(k + (k - mu) / beta) / (2.0 * (1.0 + beta))
        p = DF * K * beta * math.exp((k - mu) / beta) / (2.0 * (1.0 + beta))
        dlog = 1.0 / beta - (k - mu) / beta ** 2 + 2.0 / (1.0 - beta * beta) - 1.0 / (1.0 + beta)
        vega = p * dlog * math.sqrt(0.5 * T)
    return {"delta_call": eq * I1, "delta_put": eq * I1 - eq, "gamma": DF * K * fX / (S * S), "vega": vega,
            "mu": mu, "beta": beta}


# --------------------------------------------------------------------------------------------------- #
# Merton (own series; MS-03, MS-26) and the mixture built from it (GV-11)
# --------------------------------------------------------------------------------------------------- #
def merton_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0, right: str = "call", *,
                 lam: float, mu_j: float, delta: float) -> float:
    """Merton (1976) jump-diffusion price by its Poisson series of BS values with r_n, σ_n (reader d3);
    window n ≤ ⌊top + 15√top + 60⌋, top = max(λ'T, λT) (MS-26); terms summed with ``math.fsum``."""
    if lam == 0.0:
        return bs(S, K, T, r, sigma, q, right)
    mJ = math.exp(mu_j + 0.5 * delta * delta)
    lp = lam * mJ
    top = max(lp * T, lam * T)
    terms = []
    for n in range(int(top + 15.0 * math.sqrt(top) + 60.0) + 1):
        w = math.exp(-lp * T + n * math.log(lp * T) - math.lgamma(n + 1.0))
        sn = math.sqrt(sigma * sigma + n * delta * delta / T)
        rn = r - lam * (mJ - 1.0) + n * math.log(mJ) / T
        terms.append(w * bs(S, K, T, rn, sn, q, right))
    return math.fsum(terms)


def mixture_from_merton(lam: float, mu_j: float, delta: float, sigma_d: float, T: float) -> MixtureZ:
    """The standardized Merton terminal law at horizon T; price it at ``.sigma_total`` (GV-11)."""
    return MixtureZ(lam, mu_j, delta, sigma_d, T)


# --------------------------------------------------------------------------------------------------- #
# GV-28 (composite-GL Normal law, absolute vs strike-relative limits; readers d6–d9), GV-22, diagnostics
# --------------------------------------------------------------------------------------------------- #
def normal_gl_otm(S: float, K, T: float, r: float, sigma: float, q: float = 0.0, *, z_abs: float = 8.5,
                  z_rel: float | None = None, panel: float = 0.5,
                  nodes: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Normal-law OTM prices by fixed composite Gauss-Legendre in payoff form (reader d9). Limits:
    call [z_k, s + z_abs], put [−z_abs, z_k] (the absolute rule); with ``z_rel`` also
    call ≥ z_k + z_rel, put ≤ z_k − z_rel (the strike-relative rule, GV-28). Returns (otm, is_call)."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    xg, wg = np.polynomial.legendre.leggauss(nodes)
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sigma * math.sqrt(T)
    mu = -0.5 * s * s
    k = np.log(K / F)
    zk = (k - mu) / s
    call = k >= 0.0
    if z_rel is None:
        a = np.where(call, zk, -z_abs)
        b = np.where(call, s + z_abs, zk)
    else:
        a = np.where(call, zk, np.minimum(-z_abs, zk - z_rel))
        b = np.where(call, np.maximum(s + z_abs, zk + z_rel), zk)
    L = np.maximum(b - a, 0.0)
    m = np.maximum(np.ceil(L / panel).astype(int), 1)
    j = np.arange(int(m.max()))
    h = (L / m)[:, None]
    lo = a[:, None] + j[None, :] * h
    z = lo[..., None] + 0.5 * h[..., None] * (xg + 1.0)
    w = 0.5 * h[..., None] * wg
    mask = (j[None, :] < m[:, None])[..., None]
    g = np.abs(np.expm1(mu + s * z - k[:, None, None])) * np.exp(-0.5 * z * z - 0.5 * LN2PI)
    return DF * K * np.where(mask, g * w, 0.0).sum(axis=(1, 2)), call


def gv28_ladder(S: float = 100.0, T: float = 0.5, r: float = 0.03, q: float = 0.01, sigma: float = 0.2, *,
                strikes=None, floors: Sequence[float] = (1e-300, 1e-16, 1e-14, 1e-12, 1e-10),
                iv_floor: float = 1e-14) -> dict[str, Any]:
    """GV-28 evidence: max relative error of the composite-GL Normal-law OTM price against ``bs_otm``
    for OTM ≥ floor·F, with the absolute rule (z_hi = s + 8.5) and the strike-relative rule (z_rel 12),
    the smallest OTM price / F on the grid, and the strike-relative IV flatness max |IV − σ| for
    OTM ≥ iv_floor·F. Default grid linspace(30, 300, 541)."""
    K = np.linspace(30.0, 300.0, 541) if strikes is None else np.asarray(strikes, dtype=float)
    F = S * math.exp((r - q) * T)
    ref = np.array([bs_otm(S, kk, T, r, sigma, q) for kk in K])
    out: dict[str, Any] = {"min_otm_over_F": float(ref.min() / F), "n_strikes": int(K.size)}
    for rule, zr in (("absolute", None), ("relative", 12.0)):
        otm, _ = normal_gl_otm(S, K, T, r, sigma, q, z_rel=zr)
        rel = np.abs(otm - ref) / ref
        out[rule] = {f: float(rel[ref >= f * F].max()) for f in floors}
        out[rule + "_counts"] = {f: int(np.count_nonzero(ref >= f * F)) for f in floors}
        if rule == "relative":
            sel = otm >= iv_floor * F
            dev = [abs(bs_iv(p, S, kk, T, r, q, "call" if kk >= F else "put") - sigma)
                   for p, kk in zip(otm[sel], K[sel])]
            out["iv_flatness"] = float(max(dev))
            out["iv_count"] = int(np.count_nonzero(sel))
    return out


def gv22_demo(*, tail: float = 1e-16) -> dict[str, float]:
    """GV-22: Laplace at s = 1.4, r = q = 0, K = F (S 100, T 1, σ 1.4). An x_max from the f_Z tail alone
    (f_Z(z_f) = tail) truncates the share-measure integral ∫_{z_k}^{z_f} e^{μ+sz} f_Z to 0.266760, against
    the exact 0.956… of the closed form and the exact C/F 0.946621 (reader d3)."""
    law = LaplaceZ()
    s = 1.4
    mu = -law.log_mgf(s)
    zk = (0.0 - mu) / s
    b = LAPLACE_SCALE
    z_f = -math.log(2.0 * b * tail) * b
    lp = law.logpdf
    share_t = quad_panels(lambda z: math.exp(mu + s * z + lp(z)), zk, z_f, anchors=(0.0, zk), kinks=law.kinks)
    q_t = quad_panels(lambda z: math.exp(lp(z)), zk, z_f, anchors=(0.0, zk), kinks=law.kinks)
    beta = s / SQRT2
    return {"s": s, "z_f": z_f, "z_k": zk, "share_integral_truncated": share_t,
            "call_over_F_truncated": share_t - q_t,
            "share_integral_exact": math.exp(0.0 - (0.0 - mu) / beta) / (2.0 * (1.0 - beta)),
            "call_over_F_exact": laplace_price(100.0, 100.0, 1.0, 0.0, 1.4, 0.0) / 100.0}


def raw_t_partial_mgf(nu: float, s: float, L: float) -> float:
    """∫_{−L}^{L} e^{sz} f_Z(z) dz for the raw standardized t: grows without bound in L (DL5 demo)."""
    lp = StdTZ(nu).logpdf
    return quad_panels(lambda z: math.exp(s * z + lp(z)), -L, L, anchors=(0.0,))


def edge_share_mass(law: _Law, s: float, width: float = 1.0) -> float:
    """P^share(Z ∈ [z_max − width, z_max]) = ∫ e^{μ+sz} f_Z over the outermost ``width`` of a bounded law."""
    hi = law.support[1]
    if not math.isfinite(hi):
        raise ValueError("edge_share_mass needs a bounded law")
    mu = -law.log_mgf(s)
    lp = law.logpdf
    return quad_panels(lambda z: math.exp(mu + s * z + lp(z)), hi - width, hi, anchors=(hi,))


def edge_q_mass(law: _Law, width: float = 1.0) -> float:
    """P(Z ∈ [z_max − width, z_max]) under the law itself."""
    hi = law.support[1]
    lp = law.logpdf
    return quad_panels(lambda z: math.exp(lp(z)), hi - width, hi, anchors=(hi,))


def log_mgf_excess(law: _Law, s: float) -> float:
    """ln M_Z(s) − s²/2 (0 for the Normal law)."""
    return law.log_mgf(s) - 0.5 * s * s


# --------------------------------------------------------------------------------------------------- #
# goldens (contract Appendix A, this domain; values computed once with this module)
# --------------------------------------------------------------------------------------------------- #
class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed once with this module; MC entries are documentation), provenance ``label``,
    ``errata`` ids, contract section ``where``, and ``note``."""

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


#: Appendix A ids of this domain (the "perf" row is Measured library behaviour, not an oracle golden)
APPENDIX_A_IDS = ("G-LAWS", "G-TT", "Normal ≡ BS, mixture ≡ Merton", "Laplace", "GV-28 deep OTM",
                  "truncated-t prices, U9 table", "smiles, D2")

_G = [
    Golden('G-LAWS',
           {'t_nus': (2.05, 3.0, 4.0, 5.0, 8.0, 30.0),
            'mixture_a': (1.0, -0.05, 0.1, 0.2, 0.5),
            'mixture_b': (0.5, -0.2, 0.1, 0.15, 0.25),
            'mixture_order': '(lam, mu_j, delta, sigma_d, tau)',
            'skewnorm_a': -4.0,
            'loglik_z': (-3.1, -0.4, 0.0, 0.7, 2.5),
            'loglik_sigma2': 0.013,
            'loglik_nu': 5.0},
           {'normal_eabs': 0.7978845608028654,
            'laplace_eabs': 0.7071067811865475,
            'laplace_exkurt': 3.0,
            'std_t_eabs': {2.05: 0.216204284894547,
                           3.0: 0.6366197723675815,
                           4.0: 0.7071067811865479,
                           5.0: 0.7351051938957222,
                           8.0: 0.7654655446197433,
                           30.0: 0.7907937992025403},
            'std_t_exkurt': {5.0: 6.0, 8.0: 1.5, 30.0: 0.23076923076923078},
            'kappa_minus_symmetric': 0.5,
            'mixture_a': {'s': 0.16201851746019652,
                          'sigma_total': 0.229128784747792,
                          'skew': -0.19104224281020907,
                          'exkurt': 0.33106575963718815,
                          'pneg': 0.4890763906809448,
                          'kneg': 0.5237786455443506,
                          'eabs': 0.7889435098057824,
                          'mu': -0.0129987409165499},
            'mixture_b': {'s': 0.10897247358851683,
                          'sigma_total': 0.21794494717703367,
                          'skew': -1.3523453786054171,
                          'exkurt': 3.811634349030473,
                          'pneg': 0.4345591507630952,
                          'kneg': 0.6502374725944925,
                          'eabs': 0.7230966596799466,
                          'mu': -0.005666832257002305},
            'skewnorm': {'pneg': 0.4388563095592316,
                         'kneg': 0.6090867017203814,
                         'eabs': 0.7948022812154575,
                         'skew': -0.7844267553823129,
                         'exkurt': 0.6327847548211796},
            'std_t_loglik_m9': (-2.849437400337584,
                                1.3023169667964383,
                                1.4581961835885715,
                                1.0043278409498932,
                                -1.9198376049801005)},
           'R-exact (M9, GV-07) / Derived', ('GV-07', 'GV-11'), '§4.4',
           "std-t E|z| is spec claim M9 (ERRATA GV 'claims verified correct'); kappa- = E[z^2 1(z<0)] "
           '(GV-07) is 1/2 for every symmetric law; mixture moments by closed form (component sums, '
           "cumulants); skew-normal(-4) is test-only (closed form via Owen's T; quadrature agrees to "
           '1e-15); std_t_loglik_m9 at eps = z*sqrt(sigma2)'),
    Golden('G-TT',
           {'c': 10.0, 'nus': (2.05, 3.0, 4.0, 5.0), 'reading': 'B', 'method': 'betainc'},
           {2.05: {'a_pre': 3.3760049942313293,
                   'raw_A': 21.616979404257005,
                   'var_pre': 0.11397409721074872,
                   'rescale': 2.962080926150071,
                   'kept_mass': 0.9981095510625951,
                   'tail_mass_cut': 0.001890448937404955,
                   'eabs': 0.6046088696436627,
                   'exkurt': 16.25821977094917},
            3.0: {'a_pre': 9.29817670234795,
                  'raw_A': 16.10491446621989,
                  'var_pre': 0.864560899880862,
                  'rescale': 1.0754796687693435,
                  'kept_mass': 0.9994792849276405,
                  'tail_mass_cut': 0.0005207150723596869,
                  'eabs': 0.6771955005956883,
                  'exkurt': 9.195682239812994},
            4.0: {'a_pre': 9.848857801796106,
                  'raw_A': 13.92838827718412,
                  'var_pre': 0.9700000000000002,
                  'rescale': 1.0153461651336189,
                  'kept_mass': 0.9998459119106872,
                  'tail_mass_cut': 0.00015408808931282456,
                  'eabs': 0.7160069487977105,
                  'exkurt': 5.456484355371725},
            5.0: {'a_pre': 9.957824821068158,
                  'raw_A': 12.855496565482609,
                  'var_pre': 0.9915827516708108,
                  'rescale': 1.0042353806870161,
                  'kept_mass': 0.9999492883166543,
                  'tail_mass_cut': 5.071168334578828e-05,
                  'eabs': 0.7376194299587854,
                  'exkurt': 3.5297883513334263},
            'nu4_closed': {'a_pre': 9.848857801796104,
                           'raw_A': 13.92838827718412,
                           'var_pre': 0.97,
                           'rescale': 1.015346165133619,
                           'kept_mass': 0.9998459119106873,
                           'tail_mass_cut': 0.00015408808931282453,
                           'eabs': 0.7160069487977104,
                           'exkurt': 5.456484355371728},
            'reading_A_support': {2.05: 24.960588919099, 3.0: 10.697274949646275, 4.0: 10.14889156509222}},
           'Derived', (), '§4.4',
           'reading B (contract DL3; owner question 7): a_pre solves a/sqrt(v(a)) = c; nu = 4 closed form a'
           " = sqrt(c^2 - 3); 'reading_A_support' documents reading A (support c/sqrt(v(c)), 24.96 sd at nu"
           " 2.05); method='quad' agrees to 1e-15"),
    Golden('Normal ≡ BS, mixture ≡ Merton',
           {'market': 'M0 (S 100, T .5, r .03, q .01, sigma .2)',
            'K': 110.0,
            'merton': {'lam': 1.0, 'mu_j': -0.05, 'delta': 0.1, 'sigma_d': 0.2}},
           {'normal_call_K110': 2.460608286772217,
            'normal_put_K110': 11.321673723840874,
            'sigma_total': 0.229128784747792,
            'mixture_call_K110': 3.024690252559403,
            'mixture_put_K110': 11.885755689628057,
            'mixture_mu': -0.0129987409165499,
            'minus_half_s2': -0.013125000000000003,
            'bs_sigma_d_call_K110': 2.460608286772217,
            'bs_sigma_total_call_K110': 3.186512467398213},
           'R-exact (GV-11)', ('GV-11', 'MS-03', 'MS-26'), '§4.4',
           'Normal law = BS closed form; the standardized mixture priced at sigma_total = sqrt(sigma_d^2 + '
           'lam(mu_j^2 + delta^2)) equals the own Merton series; E X = mu = -ln M_Z(s) != -s^2/2; BS at '
           'sigma_d gives the wrong 2.4606 (GV-11)'),
    Golden('Laplace',
           {'m0': 'S 100, T .5, r .03, q .01, sigma .2 (s .1414, beta .1)',
            's14': 'S 100, T 1, r .03, q .01, sigma 1.4',
            'greeks_K': 110.0,
            'gv22': 'S = K = 100, T 1, r = q = 0, sigma 1.4, f_Z tail 1e-16'},
           {'m0_calls': {60.0: 40.41078498194739, 100.0: 5.470089999323306, 140.0: 0.26475376860185823},
            's14_calls': {60.0: 94.22665968468333, 100.0: 93.73924826994602, 140.0: 93.41957668749805},
            'compact': {'K40_put': 0.0001879063308511007,
                        'K110_call': 2.3198521409961628,
                        'K300_call': 0.00027790936337567055},
            'greeks_K110': {'delta_call': 0.23198521409961625,
                            'delta_put': -0.7630272650930661,
                            'gamma': 0.02087866926896546,
                            'vega': 21.605897279838803},
            'vega_fd_h1e-5': 21.6058972726918,
            'fd_error_delta': {0.01: 0.0002784407199772909,
                               0.001: 2.783828373043029e-06,
                               0.0001: 2.7838354621501082e-08},
            'fd_error_gamma': {0.01: 9.744353354729923e-06,
                               0.001: 9.743412639207083e-08,
                               0.0001: 9.415347008989716e-10},
            'gv22': {'s': 1.4,
                     'z_f': 25.805712000375213,
                     'z_k': 2.7943021467343856,
                     'share_integral_truncated': 0.2667596970449782,
                     'call_over_F_truncated': 0.2571490831178117,
                     'share_integral_exact': 0.9562318159068874,
                     'call_over_F_exact': 0.9466212019797314}},
           'R-exact (GV-06, GV-22, M6)', ('GV-06', 'GV-22'), '§4.4',
           'compact OTM closed form (two-term form agrees to 1e-14; quadrature to 6e-13 at s 1.4); Greeks '
           "closed form = quadrature (M6); 'vega_fd_h1e-5' and 'fd_error_*' are FD documentation (O(h^2)); "
           'gv22: the f_Z-only x_max truncates the share integral to 0.266760 vs the exact C/F 0.946621'),
    Golden('GV-28 deep OTM',
           {'market': 'M0',
            'strikes': 'linspace(30, 300, 541)',
            'absolute_rule': 'z_hi = s + 8.5, z_lo = -8.5',
            'relative_rule': 'also z_hi >= z_k + 12, z_lo <= z_k - 12',
            'gl': '32 nodes, panel 0.5',
            'reference': 'bs_otm (log_ndtr * expm1)'},
           {'min_otm_over_F': 3.9366326234238316e-20,
            'absolute': {1e-300: 1.0,
                         1e-16: 0.005822898159546529,
                         1e-14: 0.00017065405564677255,
                         1e-12: 2.3737984872817555e-06,
                         1e-10: 3.0730400300423376e-08},
            'relative': {1e-300: 5.808095623413231e-13,
                         1e-16: 5.808095623413231e-13,
                         1e-14: 4.4013046025567344e-13,
                         1e-12: 4.4013046025567344e-13,
                         1e-10: 3.224038327032653e-13},
            'counts': {1e-300: 541, 1e-16: 532, 1e-14: 484, 1e-12: 428, 1e-10: 370},
            'iv_flatness': 1.915134717478395e-15,
            'iv_count': 484},
           'Corrected (GV-28)', ('GV-28', 'GV-22'), '§0.4, §4.4',
           "max relative error of OTM prices >= floor*F; the 'relative' row and iv_flatness are rounding "
           "noise (assert as bounds, not values); at K 30 (z_k -8.51 < -8.5) the absolute rule's put "
           "interval is empty, so the error is 100% (the reader's 101% integrated the reversed interval)"),
    Golden('truncated-t prices, U9 table',
           {'m0_strikes': (80.0, 100.0, 120.0),
            'c': 10.0,
            'u9_market': 'S 100, T 2, r = q = 0, sigma .4 (s .5657)',
            'u9_strikes': (100.0, 200.0, 400.0)},
           {'m0_calls': {3.0: (21.061928910374206, 5.27726865089731, 1.0549460378128623),
                         4.0: (21.041198236162824, 5.537322302245702, 0.9959005246110753),
                         5.0: (21.026719131096694, 5.682348553923134, 0.9607878382869774)},
            'nu4_call_K110': 2.234134477619276,
            'u9_calls': {(3.0, 5.0): (21.51656349910769, 7.527740274831962, 2.726896138506778),
                         (3.0, 10.0): (23.136984123441433, 12.152348103337518, 8.3936012919076),
                         (3.0, 20.0): (52.131470279052216, 49.99035884720305, 48.804440020103804),
                         (4.0, 10.0): (22.40898766382847, 9.147526827327919, 5.1463216603492645)},
            'u9_log_mgf': {(3.0, 5.0): 0.17269684332167903,
                           (3.0, 10.0): 0.21924886162152818,
                           (3.0, 20.0): 0.8132747876950146,
                           (4.0, 10.0): 0.19313815180875823},
            'u9_bs': (22.270258921047848, 4.1461279075802295, 0.2553374053139963)},
           'Derived', (), '§4.4',
           'adaptive quadrature (method 1); the composite-GL pricer (method 2, d11) agrees to 6e-14; '
           'nu4_call_K110 is the quadrature side of the rvs MC row'),
    Golden('smiles, D2',
           {'market': 'M0',
            'k': (-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3),
            'otm': 'call for k >= 0, else put',
            'mixture': 'from_merton(1, -.05, .1, .2, .5) at sigma_total',
            'd2_strikes': (70.0, 85.0, 100.0, 115.0, 130.0)},
           {'iv': {'laplace': (0.23164959532540697,
                               0.21045909172237856,
                               0.1891332067335666,
                               0.17822626119333562,
                               0.1976905594868813,
                               0.22184539151114643,
                               0.24472895551724294),
                   't_trunc_nu4': (0.230477692538659,
                                   0.20487840308228988,
                                   0.18563857933631364,
                                   0.18042693034702173,
                                   0.19353099685550298,
                                   0.21896902648575256,
                                   0.2494451650486943),
                   't_trunc_nu3': (0.23721032355393662,
                                   0.20537258377556095,
                                   0.1791213202424032,
                                   0.1712422514646628,
                                   0.19080213734017598,
                                   0.2250057159100785,
                                   0.2626406660357396),
                   'mixture_sigma_total': (0.2431064595881996,
                                           0.23539281516382404,
                                           0.22933333643284187,
                                           0.22507200909077377,
                                           0.2224456118219711,
                                           0.22126887778182933,
                                           0.22148611259152318)},
            'laplace_atm_forward_iv': 0.17822626119333562,
            't_trunc_nu4_atm_forward_iv': 0.18042693034702173,
            'laplace_asymmetry_0.1': 0.008557352753314706,
            'd2_laplace_minus_bs': {70.0: 0.07107497832010855,
                                    85.0: 0.05572879254077778,
                                    100.0: -0.6200372243872527,
                                    115.0: 0.09713749340172084,
                                    130.0: 0.2793289556689964},
            'atm_iv_first_order_laplace': 0.1772453850905516},
           'Derived / Corrected (GV-29)', ('GV-29',), '§4.4, §0.4',
           'IVs by bs_iv on the OTM price (inversion noise ~1e-15); Laplace prices closed form; D2 = '
           'Laplace - BS at the same sigma (the largest absolute difference is ATM, GV-29); '
           'atm_iv_first_order_laplace = sigma E|Z|/sqrt(2/pi)'),
    Golden('admissibility',
           {'nu': 4.0, 's': '0.2*sqrt(0.5) = .1414', 'L': (10.0, 50.0, 100.0, 200.0, 400.0)},
           {'raw_t_partial_mgf': {10.0: 1.0096990844266867,
                                  50.0: 1.0104183836353482,
                                  100.0: 1.015247922252695,
                                  200.0: 157.37182320757137,
                                  400.0: 8408971545861.292},
            'laplace_log_mgf_s1.4': 3.9120230054281397},
           'Derived', ('GV-06',), '§4.4',
           'raw standardized t: int_{-L}^{L} e^{sz} f dz diverges (DL5 InadmissibleLawError); Laplace ln '
           'M_Z(1.4) = ln 50 (admissible below sqrt 2)'),
    Golden('labels and diagnostics',
           {'law': 't_trunc nu 4, c 10', 's': ('0.2*sqrt(0.5) = .1414', '0.4*sqrt(2) = .5657'), 'width': 1.0},
           {'edge_share_mass': {'s0.1414': 0.00014895524477670735, 's0.5657': 0.006942413173950628},
            'edge_q_mass': 3.9466849886095735e-05,
            'log_mgf_excess': {'s0.1414': 9.284736791540307e-05, 's0.5657': 0.033138151808758176}},
           'Derived', (), '§4.4',
           'edge_share_mass = P^share(Z in [c - 1, c]); the library warns truncation_sensitive above 1e-3'),
    Golden('rvs MC',
           {'nu': 4.0,
            'c': 10.0,
            'K': 110.0,
            'market': 'M0',
            'n': 2000000,
            'seed': 0,
            'sampler': 'trunc_t_draws (inverse transform)'},
           {'mean': 2.2385190555733603, 'stderr': 0.005757328227554168, 'quadrature': 2.234134477619276},
           'MC', (), '§4.4',
           'documentation: the MC mean is within 0.8 se of the quadrature price (reader d4)'),
]

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
