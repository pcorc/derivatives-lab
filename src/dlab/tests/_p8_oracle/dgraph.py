"""Distribution-graph, D5 and Track V references for the Phase 8 tests (sub-gate G0-dgraph; contract §1.4).

Purpose
    The independent golden source for B8 (``dlab.distributions.catalog`` / ``relationships`` / ``sampling``,
    ``viz/dgraph.py`` and ``viz/volforecast.py``). Ported from the contract reader scripts
    ``p8_design/greeks_labs/graph.py`` (the 44-edge table, exact limit distances, KS statements, discrete
    identities), ``d5_crr.py`` (own CRR / Leisen-Reimer lattices against Black-Scholes, the edge-11 exact KS)
    and ``vfig.py`` (the V2-V4 closed forms) (contract Appendix B). numpy, scipy and the standard library
    only; nothing here imports ``dlab``. Contents:

    * the relationship graph in closed form: the 21 node names of GV-13 with their kind (8 discrete, 13
      continuous), the 44 edges of GREEKS §4.1 as ``(id, source, target, type)``, type counts (transform 17,
      special 10, limit 10, closure 7) and node degrees (a self-loop counts twice: Exponential 12, Normal 10,
      ChiSquared 8), and the per-edge verification method (GV-32): exact pmf / convolution for the 7 discrete
      edges, an exact CDF distance for the 10 limit edges, a one-sample KS test for the 27 continuous edges
      (28 statements: edge 26 is "26a" mean of 5 and "26b" reciprocal);
    * exact limit distances sup_x |F_k(x) − F(x)| along the ladder k = 10, 100, 1000 (edge 7 uses the urn
      size N = 100, 1000, 10000; GV-32): discrete-discrete edges (4, 6, 7, 8) on the whole support in
      60-digit ``decimal`` arithmetic from exact integer combinatorics (own float pmfs as a second method),
      discrete-continuous edges (11, 13) at both sides of every jump (exact), continuous edges (20, 21, 24,
      29) on the reader's fine grid, plus a refined maximum (bounded scalar search around the grid argmax) as
      a second method;
    * the edge-11 exact Kolmogorov distance of Binomial(n, p) from Normal(np, np(1 − p)) without continuity
      correction (DG-G8);
    * own discrete pmfs (geometric in the trials and failures conventions, negative binomial counting failures,
      Poisson, binomial, beta-binomial, hypergeometric, discrete uniform) and the exact identities of edges
      1, 2 (sum of n trials-geometrics = NB failures shifted by n), 3, 5, 9, 10, 12;
    * the 28 KS statements: a numpy-Generator sampler (no scipy ``rvs``) and a scipy target cdf each, under
      the SciPy loc / scale convention with λ = 2 a scale (GV-31); edge 39 in its corrected form e^{−X/λ}, the
      printed form e^{−λX} as a negative control with its exact law u^{1/λ²} and exact distance (0.4724703 at
      λ 2);
    * D5: Black-Scholes, own CRR European lattice (log-binomial weights), Leisen-Reimer (Peizer-Pratt method
      2, odd n), error series and the envelope max_{n∈[N,2N]} |err| (GV-33);
    * Track V: GARCH(1,1) long-run variance, half-life and E σ²_{t+h} term structure, EWMA weights /
      truncated sum / effective window, GJR long-run variance and news-impact curve with κ⁻ = E[z²1(z<0)]
      (½ for normal innovations; GV-07), and the GV-15 / GV-23 total-variance bridge to a BS price (plus the
      A-annualized wrong route).

Conventions
    Continuous laws in the SciPy loc / scale convention: Exponential(scale λ) has mean λ; Gamma(r, scale λ)
    mean rλ; χ²(ν) = Gamma(ν/2, scale 2); Laplace(scale λ). Geometric "trials" has support 1, 2, …;
    "failures" support 0, 1, …; NegBinomial(n, p) counts failures before the n-th success. Edge 4 sets
    p = 1 − λ/n (λ = n(1 − p) = 2), edge 8 p = λ/n, edge 6 Beta-binomial(20, .3m, .7m) → Binomial(20, .3),
    edge 7 Hypergeometric(N, .3N, 10) → Binomial(10, .3), edge 11 p .5 (DG-G4), edge 13 Normal(λ, λ),
    edge 20 standardized Beta(a, a), edge 21 standardized Gamma(r, scale 2), edge 24 t(ν) → N(0, 1), edge 29
    ν₁X with X ~ F(3, ν₂) → χ²(3). D5 time in years, rates continuously compounded, σ decimal per √year.
    Track V variances are per session (decimal²); A = 252 sessions per year; T_cal ACT/365F years.

Equations
    edge 39 printed form, X ~ Exp(scale λ): P(e^{−λX} ≤ u) = u^{1/λ²}; sup_u |u^{1/λ²} − u| at
        u* = λ^{2λ²/(1 − λ²)} (λ ≠ 1), = 4^{−1/3} − 4^{−4/3} at λ 2
    CRR: u = e^{σ√Δt}, d = 1/u, p = (e^{(r−q)Δt} − d)/(u − d); price = e^{−rT} Σ_j C(n,j) p^j (1−p)^{n−j}
        (w(S u^j d^{n−j} − K))⁺
    LR: h(z, n) = ½ + sign(z)·½·√(1 − exp(−(z/(n + 1/3 + 0.1/(n + 1)))²(n + 1/6))), p = h(d2), p̄ = h(d1),
        u = e^{(r−q)Δt} p̄/p, d = (e^{(r−q)Δt} − p u)/(1 − p)
    GARCH: σ̄² = ω/(1 − α − β); E σ²_{t+h} = σ̄² + (α + β)^{h−1}(σ²_{t+1} − σ̄²); half-life ln ½ / ln(α + β)
    EWMA: w_k = (1 − λ)λ^{k−1}; Σ_{k≤K} w_k = 1 − λ^K; effective window 1/(1 − λ)
    GJR: σ̄² = ω/(1 − α − κ⁻γ − β); NIC(ε) = ω + β σ̄² + (α + γ 1(ε < 0)) ε²
    bridge: TV = Σ_{h=1}^{n} E σ²_{t+h}; σ_BS = √(TV / T_cal) (GV-15 / GV-23); wrong route √(TV·A/n)

Units
    Distances and p-values dimensionless. Prices in the currency of S and K. Variances decimal² per session;
    σ_BS decimal per √year.

Constants
    ``GOLDENS`` maps each contract §9.2 / Appendix A id of this domain with oracle values (DG-G1 … DG-G11; the
    DG-G12 figure / wiring checks and the DG-G13 AST import check carry no oracle numbers) to its setup, its
    values (computed once with this module at full precision on numpy 2.5.5 / scipy 1.18.1; the DG-G2 KS
    values are documentation, stream-dependent and never pinned), provenance label, ERRATA ids and contract
    section. ``recompute_golden(gid)`` regenerates every deterministic value; ``tests/infra/
    test_p8_oracle_dgraph.py`` checks the stored values against it (rtol ≥ 1e-11 across venvs) and the
    contract's printed digits against the stored values (documentation). Tests compare against values these
    functions compute inside the test, never against the printed digits.

Limitations
    Scalar parameters only. The continuous limit distances (20, 21, 24, 29) are fine-grid maxima (grid step
    1.2e-4 in z, 3e-4 in x for edge 29), so they sit below the true supremum by ≤ 1e-4 relative (contract
    DG-G4 tolerance); ``refine=True`` closes the gap to ~1e-12. The discrete identities compare float pmfs, so
    they agree to rounding (≤ 1e-14), not exactly. The KS statements are one-sample tests whose p-values
    depend on the numpy stream (numpy does not promise stream stability across versions); only the
    Bonferroni pass / fail is a test criterion. ``dlab``'s ``binomial.price`` cross-check (DG-G6) belongs to
    the builder's tests, not here (no dlab import).

Sources: Phase 8 interface contract §1.4, §9.1, §9.2 (DG-G1 … DG-G13), Appendix A, Appendix B; SPEC_GREEKS_
DISTRIBUTIONS_VOLFORECAST §3.8, §3.9, §3.10, §4.1, §4.5 (D5, V2-V4), §6 A10; ERRATA GV-07, GV-13, GV-15,
GV-23, GV-31, GV-32, GV-33.
"""
from __future__ import annotations

import decimal
import math
from collections import Counter
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import optimize, stats
from scipy.special import betaln, gammaln, ndtr

__all__ = [
    # graph
    "NODES", "NODE_KIND", "DISCRETE_NODES", "CONTINUOUS_NODES", "EDGE_TYPES", "EDGES", "EDGE_LABELS",
    "edge", "type_counts", "degree", "self_loops",
    "DISCRETE_EXACT_EDGES", "LIMIT_EDGES", "KS_EDGES", "KS_STATEMENTS", "edge_method",
    # limits
    "LIMIT_LADDER", "LIMIT_LAMBDA", "limit_distance", "limit_distances", "binomial_normal_sup",
    "sup_discrete_discrete", "sup_discrete_continuous",
    # discrete
    "geom_pmf_trials", "geom_pmf_failures", "nbinom_pmf_failures", "poisson_pmf", "binom_pmf",
    "betabinom_pmf", "hypergeom_pmf", "discrete_uniform_pmf", "discrete_identity",
    # KS
    "KS_LAM", "KS_SEED", "BONFERRONI_M", "ks_sample", "ks_target_cdf", "ks_statement",
    "edge39_printed_sample", "edge39_printed_cdf", "edge39_printed_distance", "edge39_printed_argmax",
    # D5
    "D5_ATM", "D5_OTM", "bs_price", "crr_price", "lr_price", "pp2", "crr_errors", "lr_errors", "crr_envelope",
    # Track V
    "garch_long_run_variance", "garch_half_life", "garch_expected_variance", "garch_expected_variance_loop",
    "ewma_weights", "ewma_weight_sum", "ewma_effective_window", "gjr_long_run_variance", "gjr_nic",
    "bridge_sigma", "bridge_call", "a_annualized_sigma", "SESSIONS_PER_YEAR",
    # goldens
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
]


# --------------------------------------------------------------------------------------------- #
# the relationship graph (GREEKS §4.1; GV-13: 21 nodes)
# --------------------------------------------------------------------------------------------- #
#: the 21 node names; StdNormal is Normal(0, 1), kept separate as in the spec's table (GV-13)
DISCRETE_NODES: tuple[str, ...] = ("Bernoulli", "BetaBinomial", "Binomial", "DiscreteUniform", "Geometric",
                                   "Hypergeometric", "NegBinomial", "Poisson")
CONTINUOUS_NODES: tuple[str, ...] = ("Beta", "Cauchy", "ChiSquared", "DoubleExponential", "Exponential", "F",
                                     "Gamma", "Lognormal", "Normal", "StdNormal", "Uniform", "Weibull", "t")
NODES: tuple[str, ...] = tuple(sorted(DISCRETE_NODES + CONTINUOUS_NODES))
NODE_KIND: Mapping[str, str] = MappingProxyType(
    {**{n: "discrete" for n in DISCRETE_NODES}, **{n: "continuous" for n in CONTINUOUS_NODES}})

EDGE_TYPES: tuple[str, ...] = ("transform", "special", "limit", "closure")

#: (id, source, target, type) for the 44 edges of GREEKS §4.1 (direction as printed)
EDGES: tuple[tuple[int, str, str, str], ...] = (
    (1, "Geometric", "Geometric", "closure"), (2, "Geometric", "NegBinomial", "transform"),
    (3, "NegBinomial", "Geometric", "special"), (4, "NegBinomial", "Poisson", "limit"),
    (5, "BetaBinomial", "DiscreteUniform", "special"), (6, "BetaBinomial", "Binomial", "limit"),
    (7, "Hypergeometric", "Binomial", "limit"), (8, "Binomial", "Poisson", "limit"),
    (9, "Bernoulli", "Binomial", "transform"), (10, "Binomial", "Bernoulli", "special"),
    (11, "Binomial", "Normal", "limit"), (12, "Poisson", "Poisson", "closure"),
    (13, "Poisson", "Normal", "limit"), (14, "Normal", "Lognormal", "transform"),
    (15, "Lognormal", "Normal", "transform"), (16, "Lognormal", "Lognormal", "closure"),
    (17, "Normal", "Normal", "closure"), (18, "Normal", "StdNormal", "transform"),
    (19, "StdNormal", "Normal", "transform"), (20, "Beta", "Normal", "limit"),
    (21, "Gamma", "Normal", "limit"), (22, "StdNormal", "Cauchy", "transform"),
    (23, "StdNormal", "ChiSquared", "transform"), (24, "t", "StdNormal", "limit"),
    (25, "t", "Cauchy", "special"), (26, "Cauchy", "Cauchy", "closure"),
    (27, "t", "F", "transform"), (28, "ChiSquared", "F", "transform"),
    (29, "F", "ChiSquared", "limit"), (30, "ChiSquared", "ChiSquared", "closure"),
    (31, "Gamma", "ChiSquared", "special"), (32, "ChiSquared", "Exponential", "special"),
    (33, "Exponential", "ChiSquared", "special"), (34, "Gamma", "Beta", "transform"),
    (35, "Gamma", "Exponential", "special"), (36, "Exponential", "Gamma", "transform"),
    (37, "Beta", "Uniform", "special"), (38, "Uniform", "Exponential", "transform"),
    (39, "Exponential", "Uniform", "transform"), (40, "Exponential", "Exponential", "closure"),
    (41, "Weibull", "Exponential", "special"), (42, "Exponential", "Weibull", "transform"),
    (43, "Exponential", "DoubleExponential", "transform"), (44, "DoubleExponential", "Exponential", "transform"),
)

#: the printed label of each edge under the SciPy scale convention (edge 39 corrected, GV-31; edge 19 μ + σX)
EDGE_LABELS: Mapping[int, str] = MappingProxyType({
    1: "min X_i", 2: "sum X_i", 3: "n = 1", 4: "lambda = n(1 - p), n -> inf", 5: "alpha = beta = 1",
    6: "p = alpha/(alpha + beta), alpha + beta -> inf", 7: "p = M/N, n = K, N -> inf", 8: "lambda = np, n -> inf",
    9: "sum X_i", 10: "n = 1", 11: "mu = np, sigma^2 = np(1 - p), n -> inf", 12: "sum X_i",
    13: "mu = sigma^2 = lambda, lambda -> inf", 14: "e^X", 15: "log X", 16: "prod X_i", 17: "sum X_i",
    18: "(X - mu)/sigma", 19: "mu + sigma X", 20: "alpha = beta -> inf", 21: "mu = r lambda, sigma^2 = r lambda^2, "
    "r -> inf", 22: "X1/X2", 23: "sum X_i^2", 24: "nu -> inf", 25: "nu = 1", 26: "sum X_i / n; 1/X", 27: "X^2",
    28: "(X1/nu1)/(X2/nu2)", 29: "nu1 X, nu2 -> inf", 30: "sum X_i", 31: "r = nu/2, lambda = 2", 32: "nu = 2",
    33: "lambda = 2", 34: "X1/(X1 + X2)", 35: "r = 1", 36: "sum X_i", 37: "alpha = beta = 1",
    38: "-lambda log X", 39: "e^{-X/lambda}", 40: "min X_i", 41: "gamma = 1", 42: "X^{1/gamma}",
    43: "X1 - X2", 44: "|X|"})


def edge(eid: int) -> tuple[int, str, str, str]:
    """The ``(id, source, target, type)`` row of edge ``eid`` (1 … 44)."""
    for e in EDGES:
        if e[0] == eid:
            return e
    raise KeyError(eid)


def type_counts() -> dict[str, int]:
    c = Counter(e[3] for e in EDGES)
    return {t: c[t] for t in EDGE_TYPES}


def degree() -> dict[str, int]:
    """Node degree, in + out; a self-loop (closure) counts twice."""
    d = Counter()
    for _, s, t, _ in EDGES:
        d[s] += 1
        d[t] += 1
    return {n: d[n] for n in NODES}


def self_loops() -> tuple[int, ...]:
    return tuple(e[0] for e in EDGES if e[1] == e[2])


DISCRETE_EXACT_EDGES: tuple[int, ...] = (1, 2, 3, 5, 9, 10, 12)
LIMIT_EDGES: tuple[int, ...] = tuple(e[0] for e in EDGES if e[3] == "limit")
KS_EDGES: tuple[int, ...] = tuple(e[0] for e in EDGES if e[0] not in DISCRETE_EXACT_EDGES + LIMIT_EDGES)
KS_STATEMENTS: tuple[str, ...] = tuple(s for e in KS_EDGES for s in ((f"{e}a", f"{e}b") if e == 26 else (str(e),)))


def edge_method(eid: int) -> str:
    """GV-32 method: "exact_pmf" (discrete edges), "exact_limit" (limit edges) or "ks" (continuous)."""
    edge(eid)
    if eid in DISCRETE_EXACT_EDGES:
        return "exact_pmf"
    if eid in LIMIT_EDGES:
        return "exact_limit"
    return "ks"


# --------------------------------------------------------------------------------------------- #
# exact limit distances (GV-32)
# --------------------------------------------------------------------------------------------- #
#: limit parameter ladder per limit edge (edge 7: urn size N; GV-32 requires N >= 10K)
LIMIT_LADDER: Mapping[int, tuple[int, ...]] = MappingProxyType(
    {e: ((100, 1000, 10000) if e == 7 else (10, 100, 1000)) for e in LIMIT_EDGES})
LIMIT_LAMBDA = 2.0          # Poisson limit mean (edges 4, 8) and Gamma scale (edge 21)
_Z = np.linspace(-12.0, 12.0, 200001)
_ZC = _Z[np.abs(_Z) < 8.0]
_X29 = np.linspace(0.0, 60.0, 200001)


def sup_discrete_discrete(F1: Sequence[float], F2: Sequence[float]) -> float:
    """max_k |F1(k) − F2(k)| over a common integer support (both CDFs step at integers)."""
    return float(np.max(np.abs(np.asarray(F1, float) - np.asarray(F2, float))))


def sup_discrete_continuous(pmf: Sequence[float], k: Sequence[float], F: Callable) -> float:
    """Exact sup_x |G(x) − F(x)| for a lattice law (pmf on support k) against a continuous cdf F: the supremum
    is attained at a jump, from one side or the other (both are evaluated)."""
    pmf = np.asarray(pmf, float)
    Fk = np.cumsum(pmf)
    Fkm = Fk - pmf
    Fc = F(np.asarray(k, float))
    return float(max(np.max(np.abs(Fk - Fc)), np.max(np.abs(Fkm - Fc))))


def binomial_normal_sup(n: int, p: float) -> float:
    """Edge 11 (DG-G8): sup_x |F_Bin(n,p)(x) − Φ((x − np)/√(np(1 − p)))|, no continuity correction."""
    k = np.arange(n + 1)
    return sup_discrete_continuous(binom_pmf(k, n, p), k,
                                   lambda x: ndtr((x - n * p) / math.sqrt(n * p * (1.0 - p))))


def _cont_pair(eid: int, k: int) -> tuple[Callable, Callable, np.ndarray]:
    """(F_k, F, grid) for the continuous limit edges."""
    if eid == 20:
        m, v = 0.5, 1.0 / (4.0 * (2 * k + 1))
        return (lambda z: stats.beta.cdf(m + math.sqrt(v) * z, k, k)), ndtr, _ZC
    if eid == 21:
        lam = LIMIT_LAMBDA
        return (lambda z: stats.gamma.cdf(k * lam + math.sqrt(k) * lam * z, k, scale=lam)), ndtr, _ZC
    if eid == 24:
        return (lambda x: stats.t.cdf(x, k)), ndtr, _Z
    if eid == 29:
        return (lambda x: stats.f.cdf(x / 3.0, 3, k)), (lambda x: stats.chi2.cdf(x, 3)), _X29
    raise KeyError(eid)


def _refine(f: Callable, grid: np.ndarray) -> float:
    vals = np.abs(f(grid))
    i = int(np.argmax(vals))
    lo, hi = grid[max(i - 1, 0)], grid[min(i + 1, grid.size - 1)]
    res = optimize.minimize_scalar(lambda x: -abs(float(f(np.array([x]))[0])), bounds=(lo, hi), method="bounded",
                                   options={"xatol": 1e-13})
    return float(max(vals[i], -res.fun))


_DEC_PREC = 60


def _dec_sup(p1: Sequence[decimal.Decimal], p2: Sequence[decimal.Decimal]) -> float:
    c1 = c2 = decimal.Decimal(0)
    best = decimal.Decimal(0)
    for a, b in zip(p1, p2):
        c1 += a
        c2 += b
        best = max(best, abs(c1 - c2))
    return float(best)


def _dec_limit_distance(eid: int, k: int) -> float:
    """Edges 4, 6, 7, 8 in 60-digit decimal arithmetic from exact integer combinatorics (the float pmfs lose
    ~1e-12 relative to log-gamma cancellation at k = 1000, more than the DG-G4 rtol 1e-10 allows)."""
    D = decimal.Decimal
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_PREC
        two = D(2)
        if eid in (4, 8):
            e2 = (-two).exp()
            pois, term = [], e2
            for j in range(200 if eid == 4 else 60):
                pois.append(term)
                term = term * two / D(j + 1)
            if eid == 4:          # NB(k, p = 1 − 2/k) failures
                p = D(k - 2) / D(k)
                pk, q = p ** k, 1 - p
                src = [D(math.comb(j + k - 1, j)) * pk * q ** j for j in range(200)]
            else:                 # Binomial(k, 2/k)
                p = two / D(k)
                src = [D(math.comb(k, j)) * p ** j * (1 - p) ** (k - j) if j <= k else D(0) for j in range(60)]
            return _dec_sup(src, pois)
        if eid == 6:              # Beta-binomial(20, 0.3m, 0.7m) with integer shape parameters
            a, b, n = round(0.3 * k), round(0.7 * k), 20
            fac = math.factorial

            def beta_int(x: int, y: int) -> Fraction:
                return Fraction(fac(x - 1) * fac(y - 1), fac(x + y - 1))

            bab = beta_int(a, b)
            src = [D(f.numerator) / D(f.denominator) for f in
                   (math.comb(n, j) * beta_int(j + a, n - j + b) / bab for j in range(n + 1))]
            p = D(3) / D(10)
            tgt = [D(math.comb(n, j)) * p ** j * (1 - p) ** (n - j) for j in range(n + 1)]
            return _dec_sup(src, tgt)
        if eid == 7:              # Hypergeometric(N = k, K = 0.3N, 10 draws) → Binomial(10, .3)
            N, K, n = k, int(0.3 * k), 10
            src = [D(math.comb(K, j) * math.comb(N - K, n - j)) / D(math.comb(N, n)) for j in range(n + 1)]
            p = D(3) / D(10)
            tgt = [D(math.comb(n, j)) * p ** j * (1 - p) ** (n - j) for j in range(n + 1)]
            return _dec_sup(src, tgt)
    raise KeyError(eid)


def limit_distance(eid: int, k: int, *, refine: bool = False, method: str = "exact") -> float:
    """Exact sup-CDF distance of limit edge ``eid`` at ladder value ``k`` (GV-32). Discrete-discrete edges
    (4, 6, 7, 8) in 60-digit decimal arithmetic (``method="float"``: the own float pmfs, a second method good
    to ~1e-12 relative); discrete-continuous edges (11, 13) exact at both sides of every jump; the continuous
    edges (20, 21, 24, 29) on the reader's fine grid (``refine=True``: a bounded scalar search around the grid
    argmax, the true supremum)."""
    k = int(k)
    lam = LIMIT_LAMBDA
    if method not in ("exact", "float"):
        raise ValueError(method)
    if eid in (4, 6, 7, 8) and method == "exact":
        return _dec_limit_distance(eid, k)
    if eid == 4:
        kk = np.arange(0, 200)
        return sup_discrete_discrete(np.cumsum(nbinom_pmf_failures(kk, k, 1.0 - lam / k)),
                                     np.cumsum(poisson_pmf(kk, lam)))
    if eid == 6:
        kk = np.arange(0, 21)
        return sup_discrete_discrete(np.cumsum(betabinom_pmf(kk, 20, 0.3 * k, 0.7 * k)),
                                     np.cumsum(binom_pmf(kk, 20, 0.3)))
    if eid == 7:
        kk = np.arange(0, 11)
        return sup_discrete_discrete(np.cumsum(hypergeom_pmf(kk, k, int(0.3 * k), 10)),
                                     np.cumsum(binom_pmf(kk, 10, 0.3)))
    if eid == 8:
        kk = np.arange(0, 60)
        return sup_discrete_discrete(np.cumsum(binom_pmf(kk, k, lam / k)), np.cumsum(poisson_pmf(kk, lam)))
    if eid == 11:
        return binomial_normal_sup(k, 0.5)
    if eid == 13:
        kk = np.arange(0, int(k + 40 * math.sqrt(k)))
        return sup_discrete_continuous(poisson_pmf(kk, float(k)), kk, lambda x: ndtr((x - k) / math.sqrt(k)))
    Fk, F, grid = _cont_pair(eid, k)
    if refine:
        return _refine(lambda x: Fk(x) - F(x), grid)
    return float(np.max(np.abs(Fk(grid) - F(grid))))


def limit_distances(eid: int, *, refine: bool = False, method: str = "exact") -> tuple[float, ...]:
    return tuple(limit_distance(eid, k, refine=refine, method=method) for k in LIMIT_LADDER[eid])


# --------------------------------------------------------------------------------------------- #
# own discrete pmfs and the exact identities (edges 1, 2, 3, 5, 9, 10, 12)
# --------------------------------------------------------------------------------------------- #
def _logcomb(n, k):
    return gammaln(np.asarray(n, float) + 1) - gammaln(np.asarray(k, float) + 1) - gammaln(
        np.asarray(n, float) - np.asarray(k, float) + 1)


def geom_pmf_trials(k, p):
    """P(X = k), k = 1, 2, … (number of trials to the first success); 0 off the support."""
    k = np.asarray(k, float)
    return np.where(k >= 1, p * (1.0 - p) ** np.maximum(k - 1, 0), 0.0)


def geom_pmf_failures(k, p):
    """P(X = k), k = 0, 1, … (failures before the first success)."""
    k = np.asarray(k, float)
    return np.where(k >= 0, p * (1.0 - p) ** np.maximum(k, 0), 0.0)


def nbinom_pmf_failures(k, n, p):
    """C(k + n − 1, k) p^n (1 − p)^k, k = 0, 1, … (failures before the n-th success; n may be real)."""
    k = np.asarray(k, float)
    return np.exp(gammaln(k + n) - gammaln(k + 1) - gammaln(n) + n * math.log(p) + k * math.log1p(-p))


def poisson_pmf(k, lam):
    k = np.asarray(k, float)
    return np.exp(k * math.log(lam) - lam - gammaln(k + 1))


def binom_pmf(k, n, p):
    """Exact integer binomial coefficients times float powers (k in 0 … n)."""
    k = np.asarray(k)
    out = np.empty(k.shape, float)
    for idx, kk in np.ndenumerate(k):
        kk = int(kk)
        out[idx] = (math.comb(n, kk) * p ** kk * (1.0 - p) ** (n - kk)) if 0 <= kk <= n else 0.0
    return out


def betabinom_pmf(k, n, a, b):
    k = np.asarray(k, float)
    return np.exp(_logcomb(n, k) + betaln(k + a, n - k + b) - betaln(a, b))


def hypergeom_pmf(k, N, K, n):
    """Draw n without replacement from an urn of N with K successes: C(K,k)C(N−K,n−k)/C(N,n)."""
    k = np.asarray(k, float)
    return np.exp(_logcomb(K, k) + _logcomb(N - K, n - k) - _logcomb(N, n))


def discrete_uniform_pmf(k, n):
    """Uniform on {0, …, n}."""
    k = np.asarray(k, float)
    return np.where((k >= 0) & (k <= n), 1.0 / (n + 1), 0.0)


def discrete_identity(eid: int, *, p: float = 0.3) -> float:
    """max |pmf difference| of the exact identity of discrete edge ``eid`` (DG-G3; ≤ 1e-14)."""
    if eid == 1:   # min of m = 3 iid Geometric(p) (trials) = Geometric(1 − (1 − p)^m), via the survival function
        m, kk = 3, np.arange(1, 60)
        sf = 1.0 - np.cumsum(geom_pmf_trials(np.arange(0, 60), p))      # P(X > j), j = 0 … 59
        pmf_min = sf[kk - 1] ** m - sf[kk] ** m
        return float(np.max(np.abs(pmf_min - geom_pmf_trials(kk, 1.0 - (1.0 - p) ** m))))
    if eid == 2:   # sum of n = 3 Geometric(p) trials = n + NB(n, p) failures (trials / failures shift)
        n, L = 3, 200
        g = geom_pmf_trials(np.arange(L), p)                            # index = value, g[0] = 0
        conv = g
        for _ in range(n - 1):
            conv = np.convolve(conv, g)[:L]
        k = np.arange(40)
        return float(np.max(np.abs(conv[k + n] - nbinom_pmf_failures(k, n, p))) + np.max(np.abs(conv[:n])))
    if eid == 3:   # NB(1, p) failures = Geometric failures
        k = np.arange(40)
        return float(np.max(np.abs(nbinom_pmf_failures(k, 1, p) - geom_pmf_failures(k, p))))
    if eid == 5:   # BetaBinomial(7, 1, 1) = DU{0..7}
        k = np.arange(8)
        return float(np.max(np.abs(betabinom_pmf(k, 7, 1.0, 1.0) - discrete_uniform_pmf(k, 7))))
    if eid == 9:   # sum of 3 Bernoulli(p) = Binomial(3, p)
        b = np.array([1.0 - p, p])
        return float(np.max(np.abs(np.convolve(np.convolve(b, b), b) - binom_pmf(np.arange(4), 3, p))))
    if eid == 10:  # Binomial(1, p) = Bernoulli(p)
        return float(np.max(np.abs(binom_pmf(np.arange(2), 1, p) - np.array([1.0 - p, p]))))
    if eid == 12:  # Poisson(2) + Poisson(3.5) = Poisson(5.5)
        k = np.arange(80)
        conv = np.convolve(poisson_pmf(k, 2.0), poisson_pmf(k, 3.5))[:40]
        return float(np.max(np.abs(conv - poisson_pmf(np.arange(40), 5.5))))
    raise KeyError(eid)


# --------------------------------------------------------------------------------------------- #
# KS statements (27 continuous edges / 28 statements; numpy Generator draws only)
# --------------------------------------------------------------------------------------------- #
KS_LAM = 2.0                # scale λ of the Exponential-family edges (λ != 1 so edge 39 is visible, GV-31)
KS_SEED = 20261129
BONFERRONI_M = 28


def ks_sample(statement: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """n transformed draws for one KS statement (source law → edge transform), numpy Generator only."""
    lam = KS_LAM
    s = str(statement)
    if s == "14":
        return np.exp(rng.normal(0.1, 0.3, n))
    if s == "15":
        return np.log(rng.lognormal(0.1, 0.3, n))
    if s == "16":
        return np.prod(rng.lognormal(0.1, 0.3, (3, n)), axis=0)
    if s == "17":
        return rng.normal(1.0, 2.0, (3, n)).sum(axis=0)
    if s == "18":
        return (rng.normal(1.0, 2.0, n) - 1.0) / 2.0
    if s == "19":
        return 1.0 + 2.0 * rng.standard_normal(n)
    if s == "22":
        return rng.standard_normal(n) / rng.standard_normal(n)
    if s == "23":
        return (rng.standard_normal((4, n)) ** 2).sum(axis=0)
    if s == "25":
        return rng.standard_t(1.0, n)
    if s == "26a":
        return rng.standard_cauchy((5, n)).mean(axis=0)
    if s == "26b":
        return 1.0 / rng.standard_cauchy(n)
    if s == "27":
        return rng.standard_t(5.0, n) ** 2
    if s == "28":
        return (rng.chisquare(3, n) / 3.0) / (rng.chisquare(7, n) / 7.0)
    if s == "30":
        return rng.chisquare(3, n) + rng.chisquare(4, n)
    if s == "31":
        return rng.gamma(2.5, 2.0, n)
    if s == "32":
        return rng.chisquare(2, n)
    if s == "33":
        return rng.exponential(2.0, n)
    if s == "34":
        a, b = rng.gamma(2.0, 1.5, n), rng.gamma(3.0, 1.5, n)
        return a / (a + b)
    if s == "35":
        return rng.gamma(1.0, lam, n)
    if s == "36":
        return rng.exponential(lam, (4, n)).sum(axis=0)
    if s == "37":
        return rng.beta(1.0, 1.0, n)
    if s == "38":
        return -lam * np.log(rng.uniform(size=n))
    if s == "39":
        return np.exp(-rng.exponential(lam, n) / lam)          # corrected form (GV-31)
    if s == "40":
        return rng.exponential(lam, (3, n)).min(axis=0)
    if s == "41":
        return lam * rng.weibull(1.0, n)
    if s == "42":
        return rng.exponential(lam, n) ** 0.5
    if s == "43":
        return rng.exponential(lam, n) - rng.exponential(lam, n)
    if s == "44":
        return np.abs(rng.laplace(0.0, lam, n))
    raise KeyError(statement)


def ks_target_cdf(statement: str) -> Callable:
    """The target law's cdf (scipy, loc / scale convention) for one KS statement."""
    lam = KS_LAM
    s = str(statement)
    table = {
        "14": stats.lognorm(s=0.3, scale=math.exp(0.1)), "15": stats.norm(0.1, 0.3),
        "16": stats.lognorm(s=0.3 * math.sqrt(3.0), scale=math.exp(0.3)), "17": stats.norm(3.0, 2.0 * math.sqrt(3.0)),
        "18": stats.norm(), "19": stats.norm(1.0, 2.0), "22": stats.cauchy(), "23": stats.chi2(4),
        "25": stats.cauchy(), "26a": stats.cauchy(), "26b": stats.cauchy(), "27": stats.f(1, 5),
        "28": stats.f(3, 7), "30": stats.chi2(7), "31": stats.chi2(5), "32": stats.expon(scale=2.0),
        "33": stats.chi2(2), "34": stats.beta(2, 3), "35": stats.expon(scale=lam), "36": stats.gamma(4, scale=lam),
        "37": stats.uniform(), "38": stats.expon(scale=lam), "39": stats.uniform(), "40": stats.expon(scale=lam / 3),
        "41": stats.expon(scale=lam), "42": stats.weibull_min(2, scale=lam ** 0.5), "43": stats.laplace(scale=lam),
        "44": stats.expon(scale=lam)}
    if s not in table:
        raise KeyError(statement)
    return table[s].cdf


def ks_statement(statement: str, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """(D, p) of the one-sample KS test of ``statement`` on n draws from ``rng``."""
    r = stats.kstest(ks_sample(statement, n, rng), ks_target_cdf(statement))
    return float(r.statistic), float(r.pvalue)


def edge39_printed_sample(n: int, rng: np.random.Generator, lam: float = KS_LAM) -> np.ndarray:
    """The printed edge-39 label e^{−λX}, X ~ Exp(scale λ) (GV-31 negative control)."""
    return np.exp(-lam * rng.exponential(lam, n))


def edge39_printed_cdf(u, lam: float = KS_LAM):
    """Exact law of the printed form: P(e^{−λX} ≤ u) = u^{1/λ²} on [0, 1]."""
    u = np.clip(np.asarray(u, float), 0.0, 1.0)
    return u ** (1.0 / lam ** 2)


def edge39_printed_argmax(lam: float = KS_LAM) -> float:
    """u* = λ^{2λ²/(1 − λ²)} maximizing u^{1/λ²} − u (λ ≠ 1)."""
    if lam == 1.0:
        raise ValueError("at lambda = 1 the printed form is exact (distance 0)")
    return float(lam ** (2.0 * lam ** 2 / (1.0 - lam ** 2)))


def edge39_printed_distance(lam: float = KS_LAM) -> float:
    """Exact KS distance sup_u |u^{1/λ²} − u| of the printed form from Uniform(0, 1) (0.4724703 at λ 2)."""
    if lam == 1.0:
        return 0.0
    u = edge39_printed_argmax(lam)
    return float(abs(u ** (1.0 / lam ** 2) - u))


# --------------------------------------------------------------------------------------------- #
# D5: CRR / Leisen-Reimer against Black-Scholes (GV-33)
# --------------------------------------------------------------------------------------------- #
D5_ATM: Mapping[str, float] = MappingProxyType({"S": 100.0, "K": 100.0, "T": 1.0, "r": 0.05, "q": 0.0,
                                                "sigma": 0.2})
D5_OTM: Mapping[str, float] = MappingProxyType({"S": 100.0, "K": 110.0, "T": 0.5, "r": 0.03, "q": 0.01,
                                                "sigma": 0.25})


def _w(right: str) -> int:
    if right not in ("call", "put"):
        raise ValueError(right)
    return 1 if right == "call" else -1


def bs_price(S, K, T, r, sigma, q=0.0, right="call") -> float:
    w = _w(right)
    sT = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sT
    d2 = d1 - sT
    return float(w * (S * math.exp(-q * T) * ndtr(w * d1) - K * math.exp(-r * T) * ndtr(w * d2)))


def _lattice(S, K, T, r, q, n, u, d, p, w) -> float:
    j = np.arange(n + 1)
    ST = S * u ** j * d ** (n - j)
    logw = gammaln(n + 1) - gammaln(j + 1) - gammaln(n - j + 1) + j * math.log(p) + (n - j) * math.log1p(-p)
    return float(math.exp(-r * T) * np.sum(np.exp(logw) * np.maximum(w * (ST - K), 0.0)))


def crr_price(S, K, T, r, sigma, q=0.0, right="call", *, n: int) -> float:
    """European CRR lattice price, n steps (terminal sum with log-binomial weights)."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    return _lattice(S, K, T, r, q, n, u, d, p, _w(right))


def pp2(z: float, n: int) -> float:
    """Peizer-Pratt inversion, method 2 (Leisen-Reimer)."""
    return 0.5 + math.copysign(0.5, z) * math.sqrt(
        1.0 - math.exp(-(z / (n + 1.0 / 3.0 + 0.1 / (n + 1))) ** 2 * (n + 1.0 / 6.0)))


def lr_price(S, K, T, r, sigma, q=0.0, right="call", *, n: int) -> float:
    """European Leisen-Reimer lattice price (n odd for the textbook second-order behaviour)."""
    dt = T / n
    sT = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sT
    d2 = d1 - sT
    p, pbar = pp2(d2, n), pp2(d1, n)
    g = math.exp((r - q) * dt)
    u = g * pbar / p
    d = (g - p * u) / (1.0 - p)
    return _lattice(S, K, T, r, q, n, u, d, p, _w(right))


def crr_errors(params: Mapping[str, float], ns: Sequence[int], right: str = "call") -> tuple[float, ...]:
    ref = bs_price(**params, right=right)
    return tuple(crr_price(**params, right=right, n=int(n)) - ref for n in ns)


def lr_errors(params: Mapping[str, float], ns: Sequence[int], right: str = "call") -> tuple[float, ...]:
    ref = bs_price(**params, right=right)
    return tuple(lr_price(**params, right=right, n=int(n)) - ref for n in ns)


def crr_envelope(params: Mapping[str, float], N: int, right: str = "call") -> float:
    """max_{n ∈ [N, 2N]} |CRR(n) − BS| (GV-33)."""
    return float(max(abs(e) for e in crr_errors(params, range(N, 2 * N + 1), right)))


# --------------------------------------------------------------------------------------------- #
# Track V closed forms (V2-V4)
# --------------------------------------------------------------------------------------------- #
SESSIONS_PER_YEAR = 252


def garch_long_run_variance(omega: float, alpha: float, beta: float) -> float:
    return float(omega / (1.0 - alpha - beta))


def garch_half_life(alpha: float, beta: float) -> float:
    """Sessions for the deviation from σ̄² to halve: ln ½ / ln(α + β)."""
    return float(math.log(0.5) / math.log(alpha + beta))


def garch_expected_variance(h, omega: float, alpha: float, beta: float, v1: float):
    """E_t σ²_{t+h} = σ̄² + (α + β)^{h−1}(σ²_{t+1} − σ̄²), h ≥ 1 (σ²_{t+1} = v1 known at t)."""
    sbar = garch_long_run_variance(omega, alpha, beta)
    h = np.asarray(h, float)
    out = sbar + (alpha + beta) ** (h - 1.0) * (v1 - sbar)
    return float(out) if out.ndim == 0 else out


def garch_expected_variance_loop(hmax: int, omega: float, alpha: float, beta: float, v1: float) -> np.ndarray:
    """Second method: the recursion E σ²_{t+h+1} = ω + (α + β) E σ²_{t+h}, h = 1 … hmax."""
    out = np.empty(hmax)
    v = v1
    for i in range(hmax):
        out[i] = v
        v = omega + (alpha + beta) * v
    return out


def ewma_weights(lam: float, k: int) -> np.ndarray:
    """w_j = (1 − λ)λ^{j−1}, j = 1 … k."""
    return (1.0 - lam) * lam ** np.arange(k, dtype=float)


def ewma_weight_sum(lam: float, k: int) -> float:
    return float(1.0 - lam ** k)


def ewma_effective_window(lam: float) -> float:
    return float(1.0 / (1.0 - lam))


def gjr_long_run_variance(omega: float, alpha: float, gamma: float, beta: float, kappa_minus: float = 0.5) -> float:
    """σ̄² = ω / (1 − α − κ⁻γ − β), κ⁻ = E[z² 1(z < 0)] (GV-07; ½ for symmetric unit-variance z)."""
    return float(omega / (1.0 - alpha - kappa_minus * gamma - beta))


def gjr_nic(eps, omega: float, alpha: float, gamma: float, beta: float, kappa_minus: float = 0.5):
    """News-impact curve at the long-run variance: ω + β σ̄² + (α + γ 1(ε < 0)) ε²."""
    sbar = gjr_long_run_variance(omega, alpha, gamma, beta, kappa_minus)
    e = np.asarray(eps, float)
    out = omega + beta * sbar + (alpha + gamma * (e < 0)) * e * e
    return float(out) if out.ndim == 0 else out


def bridge_sigma(total_variance: float, T_cal: float) -> float:
    """GV-15 / GV-23 total-variance matching: σ_BS = √(TV / T_cal)."""
    return float(math.sqrt(total_variance / T_cal))


def bridge_call(total_variance: float, T_cal: float, S: float, K: float, r: float, q: float) -> float:
    return bs_price(S, K, T_cal, r, bridge_sigma(total_variance, T_cal), q, "call")


def a_annualized_sigma(total_variance: float, n_sessions: int, A: int = SESSIONS_PER_YEAR) -> float:
    """The wrong route (GV-15): √(TV·A/n), inconsistent with a calendar T_cal."""
    return float(math.sqrt(total_variance * A / n_sessions))


# --------------------------------------------------------------------------------------------- #
# golden index (contract §9.2 / Appendix A: DG-G1 … DG-G11)
# --------------------------------------------------------------------------------------------- #
def _ro(obj: Any) -> Any:
    """Recursively read-only copy: dict → MappingProxyType, list → tuple."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _ro(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_ro(v) for v in obj)
    return obj


class Golden:
    """One contract golden of this domain: ``setup`` (inputs), ``values`` (full-precision results computed
    once with this module; stream-dependent KS values are under "documentation"), provenance ``label``,
    ``errata`` ids, contract section ``where`` and ``note``."""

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


_G6_CRR_N = (25, 50, 100, 101, 200, 400, 800, 1600)
_G6_LR_N = (101, 401)
_G7_N = (50, 100, 200, 400)
_G9 = {"omega": 1e-6, "alpha": 0.08, "beta": 0.90}
_G9_V1 = 2e-4
_G9_H = (1, 5, 22, 63, 252)
_G10 = {"omega": 1e-6, "alpha": 0.03, "gamma": 0.09, "beta": 0.90}
_G10_EPS = (-0.02, -0.01, 0.0, 0.01, 0.02)
_G11 = {"n": 22, "T_cal": 30.0 / 365.0, "S": 100.0, "K": 100.0, "r": 0.04, "q": 0.01}


def _t(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, dtype=float).ravel())


def _rc_DG_G1() -> dict:
    deg = degree()
    return {"n_nodes": len(NODES), "n_edges": len(EDGES), "type_counts": type_counts(),
            "degree_Exponential": deg["Exponential"], "degree_Normal": deg["Normal"],
            "degree_ChiSquared": deg["ChiSquared"], "n_self_loops": len(self_loops()),
            "n_ks_edges": len(KS_EDGES), "n_ks_statements": len(KS_STATEMENTS)}


def _rc_DG_G4() -> dict:
    return {str(e): _t(limit_distances(e)) for e in LIMIT_EDGES}


def _rc_DG_G5() -> dict:
    return {"printed_distance_lam2": edge39_printed_distance(2.0), "printed_argmax_lam2": edge39_printed_argmax(2.0)}


def _rc_DG_G6() -> dict:
    ref = bs_price(**D5_ATM)
    crr = [crr_price(**D5_ATM, n=n) for n in _G6_CRR_N]
    return {"bs": ref, "crr": _t(crr), "n_err_1600": 1600 * (crr[-1] - ref),
            "lr_err": _t(lr_errors(D5_ATM, _G6_LR_N))}


def _rc_DG_G7() -> dict:
    return {"bs_otm": bs_price(**D5_OTM), "envelope_otm": _t([crr_envelope(D5_OTM, N) for N in _G7_N]),
            "envelope_x_N_atm": _t([N * crr_envelope(D5_ATM, N) for N in _G7_N])}


def _rc_DG_G8() -> dict:
    return {"p0.5": _t([binomial_normal_sup(n, 0.5) for n in (10, 100, 1000)]),
            "p0.3": _t([binomial_normal_sup(n, 0.3) for n in (10, 100, 1000)])}


def _rc_DG_G9() -> dict:
    sbar = garch_long_run_variance(**_G9)
    return {"sigma_bar2": sbar, "ann_vol": math.sqrt(SESSIONS_PER_YEAR * sbar),
            "half_life": garch_half_life(_G9["alpha"], _G9["beta"]),
            "E_sigma2": _t(garch_expected_variance(_G9_H, v1=_G9_V1, **_G9)),
            "ewma_w_0.94": _t(ewma_weights(0.94, 5)), "ewma_sum100_0.94": ewma_weight_sum(0.94, 100),
            "eff_window_0.94": ewma_effective_window(0.94), "eff_window_0.97": ewma_effective_window(0.97)}


def _rc_DG_G10() -> dict:
    return {"sigma_bar2": gjr_long_run_variance(**_G10), "nic": _t(gjr_nic(_G10_EPS, **_G10)),
            "slope_ratio": (_G10["alpha"] + _G10["gamma"]) / _G10["alpha"]}


def _rc_DG_G11() -> dict:
    n, T, S, K, r, q = (_G11[k] for k in ("n", "T_cal", "S", "K", "r", "q"))
    tvs = {"garch": float(np.sum(garch_expected_variance(np.arange(1, n + 1), v1=_G9_V1, **_G9))),
           "ewma": n * 2e-4, "const": n * 0.18 ** 2 / SESSIONS_PER_YEAR}
    out = {}
    for name, tv in tvs.items():
        sa = a_annualized_sigma(tv, n)
        out[name] = {"tv": tv, "sigma_bs": bridge_sigma(tv, T), "call": bridge_call(tv, T, S, K, r, q),
                     "sigma_a_annualized": sa, "call_a_annualized": bs_price(S, K, T, r, sa, q)}
    return out


_RECOMPUTE = {"DG-G1": _rc_DG_G1, "DG-G4": _rc_DG_G4, "DG-G5": _rc_DG_G5, "DG-G6": _rc_DG_G6,
              "DG-G7": _rc_DG_G7, "DG-G8": _rc_DG_G8, "DG-G9": _rc_DG_G9, "DG-G10": _rc_DG_G10,
              "DG-G11": _rc_DG_G11}
#: ids whose deterministic values ``recompute_golden`` regenerates (DG-G2 KS: documentation; DG-G3: a bound)
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute the deterministic part of ``GOLDENS[gid].values`` (everything except "documentation")."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no deterministic values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
_STORED: dict[str, dict] = {'DG-G1': {'n_nodes': 21,
                                     'n_edges': 44,
                                     'type_counts': {'transform': 17, 'special': 10, 'limit': 10, 'closure': 7},
                                     'degree_Exponential': 12,
                                     'degree_Normal': 10,
                                     'degree_ChiSquared': 8,
                                     'n_self_loops': 7,
                                     'n_ks_edges': 27,
                                     'n_ks_statements': 28},
                           'DG-G4': {'4': (0.11833066770306346, 0.010926245591402458, 0.0010836749047520662),
                                     '6': (0.1503844598640851, 0.022982024687409116, 0.0025078014437667144),
                                     '7': (0.013683365484495346, 0.0013274204946110617, 0.0001323460387729142),
                                     '8': (0.030196211309838076, 0.002734138927833485, 0.0002709415984578668),
                                     '11': (0.123046875, 0.03979461869358941, 0.01261250908918049),
                                     '13': (0.0830397501929867, 0.026562198530024395, 0.008409367168341841),
                                     '20': (0.00674993175026839, 0.0006868902479133521, 6.881001300337863e-05),
                                     '21': (0.042113820833932725, 0.01330018267489591, 0.004205287982039341),
                                     '24': (0.015542151183620907, 0.001579644618499798, 0.0001582035944963714),
                                     '29': (0.06646085803476187, 0.007317415728742449, 0.0007393943459359509)},
                           'DG-G5': {'printed_distance_lam2': 0.4724703937105774,
                                     'printed_argmax_lam2': 0.15749013123685915},
                           'DG-G6': {'bs': 10.450583572185565,
                                     'crr': (10.52096562398391,
                                             10.41069154073255,
                                             10.43061166224881,
                                             10.467954674843632,
                                             10.440591259859765,
                                             10.445585841281153,
                                             10.448084314878047,
                                             10.449333845782139),
                                     'n_err_1600': -1.9995622454814566,
                                     'lr_err': (-3.4235619844835696e-05, -2.197549857640979e-06)},
                           'DG-G7': {'bs_otm': 3.723010045183269,
                                     'envelope_otm': (0.029083248356074343,
                                                      0.014506820201533266,
                                                      0.008194120068808264,
                                                      0.004220682890084149),
                                     'envelope_x_N_atm': (1.9946015726507227,
                                                          1.9971909936755239,
                                                          1.9984624651598892,
                                                          1.9990923617648093)},
                           'DG-G8': {'p0.5': (0.123046875, 0.03979461869358941, 0.01261250908918049),
                                     'p0.3': (0.14961071839999962, 0.0491236007687873, 0.015593519814091183)},
                           'DG-G9': {'sigma_bar2': 4.9999999999999955e-05,
                                     'ann_vol': 0.1122497216032182,
                                     'half_life': 34.309618491520645,
                                     'E_sigma2': (0.00020000000000000004,
                                                  0.000188355224,
                                                  0.00014813837184799884,
                                                  9.286550573622684e-05,
                                                  5.09415345426528e-05),
                                     'ewma_w_0.94': (0.06000000000000005,
                                                     0.05640000000000005,
                                                     0.05301600000000004,
                                                     0.04983504000000004,
                                                     0.04684493760000003),
                                     'ewma_sum100_0.94': 0.9979451252294764,
                                     'eff_window_0.94': 16.666666666666654,
                                     'eff_window_0.97': 33.33333333333331},
                           'DG-G10': {'sigma_bar2': 4.000000000000014e-05,
                                      'nic': (8.500000000000011e-05,
                                              4.900000000000012e-05,
                                              3.700000000000012e-05,
                                              4.000000000000012e-05,
                                              4.900000000000012e-05),
                                      'slope_ratio': 4.0},
                           'DG-G11': {'garch': {'tv': 0.003791219779448054,
                                                'sigma_bs': 0.21477082510578105,
                                                'call': 2.5759741004761594,
                                                'sigma_a_annualized': 0.20839073705867908,
                                                'call_a_annualized': 2.5032463944961663},
                                      'ewma': {'tv': 0.0044,
                                               'sigma_bs': 0.23137271518771038,
                                               'call': 2.765227647176175,
                                               'sigma_a_annualized': 0.22449944320643647,
                                               'call_a_annualized': 2.6868748822225754},
                                      'const': {'tv': 0.0028285714285714286,
                                                'sigma_bs': 0.18551087761715138,
                                                'call': 2.24245308229429,
                                                'sigma_a_annualized': 0.18,
                                                'call_a_annualized': 2.179643983579311}}}
#: GOLDENS_LITERALS_END


def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_READER_KS = {  # the readers' run (scipy rvs on a different stream; documentation only, never pinned)
    "14": (0.00248, 0.5676), "15": (0.00174, 0.9211), "16": (0.00256, 0.5281), "17": (0.00313, 0.2808),
    "18": (0.00185, 0.8843), "19": (0.00282, 0.4045), "22": (0.00179, 0.9045), "23": (0.00206, 0.7889),
    "25": (0.00193, 0.8488), "26a": (0.00224, 0.6945), "26b": (0.00213, 0.7535), "27": (0.00316, 0.2699),
    "lowest_p": ("43", 0.0156)}

_G: list[Golden] = [
    Golden("DG-G1", {"table": "GREEKS §4.1 (44 edges)"}, _v("DG-G1"), "spec✓ (GV-13)", ("GV-13",), "§9.2 DG-G1",
           "21 nodes (StdNormal separate), 44 edges; transform 17 / special 10 / limit 10 / closure 7; degree "
           "with self-loops counted twice: Exponential 12, Normal 10, ChiSquared 8; 7 self-loops; 27 KS edges / "
           "28 statements (edge 26: 26a mean of 5, 26b reciprocal)."),
    Golden("DG-G2", {"seed": KS_SEED, "n": 100_000, "alpha": 1e-3, "m_bonferroni": BONFERRONI_M,
                     "lam_scale": KS_LAM, "non_slow": {"n": 20_000, "edges": 5}},
           _v("DG-G2", {"reader_D_p": _READER_KS,
                        "criterion": "each statement p > 1e-3/28 (Bonferroni m = 28) on both venvs"}),
           "MC", ("GV-31", "GV-32"), "§9.2 DG-G2",
           "One-sample KS for the 27 continuous edges (28 statements); p-values depend on the numpy stream and "
           "are documentation only."),
    Golden("DG-G3", {"edges": DISCRETE_EXACT_EDGES, "p": 0.3},
           _v("DG-G3", {"bound": 1e-14, "edge2": "sum of 3 trials-geometrics = 3 + NB(3, p) failures"}),
           "own", ("GV-32",), "§9.2 DG-G3",
           "Exact pmf / convolution identities; float rounding only (max |diff| ≤ 1e-14)."),
    Golden("DG-G4", {"ladder": {str(e): LIMIT_LADDER[e] for e in LIMIT_EDGES}, "lambda": LIMIT_LAMBDA},
           _v("DG-G4"), "errata-fix (GV-32)", ("GV-32",), "§9.2 DG-G4",
           "Exact sup-CDF distances; strictly decreasing along the ladder; last-two ratio ≈ √10 for 11, 13, 21 "
           "(skewness O(k^{-1/2})) and ≈ 10 otherwise. Continuous edges are fine-grid maxima (rtol 1e-4)."),
    Golden("DG-G5", {"lam_scale": 2.0}, _v("DG-G5"), "errata-fix (GV-31)", ("GV-31",), "§9.2 DG-G5",
           "Printed e^{−λX} has law u^{1/λ²}; sup distance 4^{−1/3} − 4^{−4/3} = 0.4724703 at u* = 4^{−4/3}; the "
           "corrected e^{−X/λ} is Uniform(0, 1)."),
    Golden("DG-G6", {**D5_ATM, "crr_n": _G6_CRR_N, "lr_n": _G6_LR_N}, _v("DG-G6"), "own (GV-33)", ("GV-33",),
           "§9.2 DG-G6",
           "Own CRR (log-binomial weights) and Leisen-Reimer (Peizer-Pratt 2) against BS; even-n n·err → −2 at "
           "the money; odd / even oscillation (n 100 −2.0e-2, n 101 +1.7e-2)."),
    Golden("DG-G7", {"otm": dict(D5_OTM), "atm": dict(D5_ATM), "N": _G7_N}, _v("DG-G7"), "own (GV-33)",
           ("GV-33",), "§9.2 DG-G7",
           "Envelope max_{n∈[N,2N]} |err|: OTM slope ≈ −0.92 (fitted doubling-grid slope −0.67 is misleading); "
           "ATM envelope × N → 2."),
    Golden("DG-G8", {"n": (10, 100, 1000), "p": (0.5, 0.3)}, _v("DG-G8"), "own (GV-32)", ("GV-32",), "§9.2 DG-G8",
           "Exact Kolmogorov distance of Binomial(n, p) from its normal limit, no continuity correction."),
    Golden("DG-G9", {**_G9, "v1": _G9_V1, "h": _G9_H, "ewma_lambda": (0.94, 0.97), "A": SESSIONS_PER_YEAR},
           _v("DG-G9"), "own (closed form)", ("GV-23",), "§9.2 DG-G9",
           "GARCH term structure E σ²_{t+h} (h counted from the known σ²_{t+1}), half-life ln ½ / ln(α + β), "
           "EWMA weights and effective window."),
    Golden("DG-G10", {**_G10, "kappa_minus": 0.5, "eps": _G10_EPS}, _v("DG-G10"), "own (closed form; GV-07)",
           ("GV-07",), "§9.2 DG-G10",
           "GJR long-run variance with κ⁻ = ½ (normal innovations; GV-07), news-impact curve at σ̄², left / right "
           "slope ratio (α + γ)/α = 4."),
    Golden("DG-G11", {**_G11, "garch": dict(_G9), "v1": _G9_V1, "ewma_flat": 2e-4, "const_vol": 0.18,
                      "A": SESSIONS_PER_YEAR},
           _v("DG-G11"), "spec✓ (GV-23 / GV-15)", ("GV-15", "GV-23"), "§9.2 DG-G11",
           "Total-variance matching σ_BS = √(TV/T_cal) on T_cal 30/365; the A-annualized √(TV·A/n) is the wrong "
           "route (documented, not the bridge)."),
]

#: every id of this domain with oracle values (DG-G12 / DG-G13 are figure-wiring and AST checks)
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
