"""Graph-node samplers and the A10 verification of the 44 relationship edges [M].

Purpose
    ``sample_node`` draws from any of the 21 catalog laws through numpy ``Generator`` methods only (never
    scipy's samplers, whose algorithms differ between scipy 1.11 and 1.18; contract DG2), and ``verify_edge`` /
    ``verify_graph`` run the GREEKS §6 A10 verification with the ERRATA GV-32 methods:

    * the 27 continuous transform / special / closure edges (28 statements; closure edge 26 is 26a, the mean
      of 5 Cauchys, and 26b, 1/X): one-sample Kolmogorov-Smirnov of n transformed draws against the exact
      target CDF (``scipy.stats.kstest``), passing at p > α/m with m = 28 (Bonferroni over the statements);
    * the 7 discrete edges (1, 2, 3, 5, 9, 10, 12): the exact pmf / convolution identity
      (``relationships.discrete_identity_error`` ≤ 1e-12; no sampling, no KS — KS p-values are invalid for
      discrete targets);
    * the 10 limit edges (4, 6, 7, 8, 11, 13, 20, 21, 24, 29): the exact sup-CDF distances at the ladder
      k = 10, 100, 1000 (``relationships.limit_distance``), passing when strictly decreasing (a sampled KS
      distance cannot see the O(1/k) limit errors).

API (Phase 8 interface contract §9.1)
    sample_node(name, params, n, *, seed=DEFAULT_SEED) -> np.ndarray        (n,) draws, float64 (ints for the
                                                                             discrete laws, as float64)
    EdgeVerdict                                                             frozen, eq=False result
    verify_edge(edge_id, *, n=100_000, seed=DEFAULT_SEED, alpha=1e-3, ks=(10, 100, 1000)) -> EdgeVerdict
    verify_graph(*, n=100_000, seed=DEFAULT_SEED, alpha=1e-3) -> tuple[EdgeVerdict, ...]   (44, edge order)
    M_BONFERRONI = 28 (the KS statement count), STATEMENT_COUNT_BY_EDGE

Seeds and streams (owner decision R3; contract DG2)
    ``seed`` follows ``dlab._util.rng.make_rng`` (DEFAULT_SEED 0; None draws fresh entropy; a Generator is used
    in place). ``verify_edge`` / ``verify_graph`` record the seed actually used (``EdgeVerdict.seed``, "generator"
    for a Generator) and replay it bitwise; ``sample_node`` returns a bare array (frozen §9.1 signature), so it
    records nothing and a ``seed=None`` draw is not replayable (Limitations). ``verify_graph`` spawns one child per edge
    in ascending edge id: ``make_rng(seed)[0].spawn(44)``, child i for edge i + 1 (exact edges consume none);
    a two-statement edge (26) splits its generator with ``.spawn(2)`` (26a, 26b), in ``verify_edge`` too. Within
    a statement the sources are drawn in order, each as one ``(count, n)`` call (row-major), then transformed.
    Draws: Normal ``normal``, StdNormal ``standard_normal``, Lognormal ``lognormal(ln scale, s)``, Cauchy
    loc + scale·``standard_cauchy``, t ``standard_t``, ChiSquared ``chisquare``, F ``f``, Gamma ``gamma``,
    Exponential ``exponential``, Beta ``beta``, Uniform loc + scale·``uniform``, Weibull scale·``weibull``,
    DoubleExponential ``laplace``; Bernoulli / Binomial ``binomial``, Geometric ``geometric`` (trials),
    NegBinomial ``negative_binomial`` (failures), Poisson ``poisson``, BetaBinomial ``binomial`` at
    ``beta`` probabilities, Hypergeometric ``hypergeometric``, DiscreteUniform ``integers(low, high)``.

Verdict (``EdgeVerdict``)
    ``statistic``: KS D (the statement with the lowest p for edge 26), the max |pmf difference|, or the last
    ladder distance; ``p_value``: the KS p (NaN for exact edges); ``distances``: the ladder distances (limit
    edges; () otherwise); ``passed``: p > ``alpha``/``m_bonferroni`` (KS; edge 26 needs both statements),
    difference ≤ 1e-12 (exact_pmf), strictly decreasing finite distances (exact_limit); ``sub_verdicts``: the
    26a / 26b verdicts (edge 26), () otherwise. Edge 39's diagnostics also record the printed form e^{−λX} on
    the same draws as a negative control (``printed_form``: D, p, its own pass flag — it fails at λ = 2 — and
    the exact distance 0.4724704, ERRATA GV-31). No p-value is pinned anywhere; only pass / fail is a criterion.

Units
    Draws in the units of the law; D, p-values, pmf differences and distances dimensionless.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.10, §4.1, §6 A10; specs/COMPONENT_CATALOG.md GV.C16; Phase 8
    interface contract §0.1 R3, §0.3 DG2, §9.1, §9.2 (DG-G2 … DG-G5); ERRATA GV-31, GV-32. Tag [M] (A10
    sampling); the exact edges [R-exact].

Limitations
    * One-sample KS at a fixed seed is a statistical statement: with m = 28 statements at α = 1e-3 the
      family-wise false-failure rate of a correct graph is ≤ 1e-3; the p-values depend on the numpy stream
      (not promised stable across numpy versions), so tests assert pass / fail only.
    * ``n`` ≥ 100 for a KS edge (smaller samples carry no information at these thresholds); n is ignored by
      the exact edges (recorded).
    * The graph is measure-free (no label; contract §0.5 named exemption). Not R1: verdicts are result
      objects; ``sample_node`` returns a fixed-shape (n,) array.
    * R3 replay gap (contract conflict, reported to the lead): the frozen §9.1 signature returns a bare
      ``np.ndarray``, so ``sample_node(..., seed=None)`` cannot record the entropy it draws and that draw is
      not replayable. For a replayable draw pass an int seed or a Generator (the caller then holds the seed);
      the A10 verdicts (``verify_edge`` / ``verify_graph``) do record and replay ``seed=None``.
    * Import rule: no ``dlab.volforecast`` / ``dlab.econometrics`` / ``dlab.roughvol`` (any level).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from scipy import stats

from .._util.rng import DEFAULT_SEED, make_rng
from .catalog import node
from .relationships import (
    DEFAULT_LADDER, EDGES, EXACT_PMF_TOL, KS_SCALE, KS_STATEMENTS, discrete_identity_error, edge39_printed_distance,
    limit_distance, limit_parameter,
)

__all__ = ["M_BONFERRONI", "STATEMENT_COUNT_BY_EDGE", "sample_node", "EdgeVerdict", "verify_edge", "verify_graph"]

#: the Bonferroni family: 28 KS statements over the 27 continuous edges (contract DG2)
M_BONFERRONI = len(KS_STATEMENTS)
#: KS statements per edge (2 for edge 26, 1 for the other KS edges, 0 for exact edges)
STATEMENT_COUNT_BY_EDGE: Mapping[int, int] = MappingProxyType({e.id: len(e.ks_statements) for e in EDGES})
_MIN_KS_N = 100


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _real(x: Any, name: str) -> float:
    if _is_bool(x) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (contract §0.2 D-inf; NaN refused), got {v!r}")
    return v


def _int(x: Any, name: str, minimum: int) -> int:
    if _is_bool(x) or not isinstance(x, (int, np.integer)) or int(x) < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {x!r}")
    return int(x)


#: integer parameters and their lower bounds
_INT_PARAMS: Mapping[tuple[str, str], int | None] = MappingProxyType({
    ("BetaBinomial", "n"): 0, ("Binomial", "n"): 1, ("NegBinomial", "n"): 1, ("Hypergeometric", "M"): 1,
    ("Hypergeometric", "n"): 0, ("Hypergeometric", "N"): 0, ("DiscreteUniform", "low"): None,
    ("DiscreteUniform", "high"): None})
_POSITIVE = frozenset({"scale", "s", "df", "dfn", "dfd", "a", "b", "c", "mu"})


def _any_int(x: Any, name: str) -> int:
    if _is_bool(x) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {x!r}")
    return int(x)


def _params(name: str, params: Any) -> dict[str, Any]:
    """Validated parameters of node ``name`` (defaults filled in; ValueError naming ``params``)."""
    spec = node(name)
    if params is None:
        params = {}
    if not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping of {spec.parameters} for {name}, got {params!r}")
    try:
        full = dict(spec.params(**{str(k): v for k, v in params.items()}))
    except ValueError as exc:
        raise ValueError(f"params: {exc}") from None
    out: dict[str, Any] = {}
    for k, v in full.items():
        label = f"params[{k!r}]"
        if (name, k) in _INT_PARAMS:
            low = _INT_PARAMS[(name, k)]
            out[k] = _any_int(v, label) if low is None else _int(v, label, low)
            continue
        out[k] = _real(v, label)
        if k in _POSITIVE and not out[k] > 0.0:
            raise ValueError(f"{label} must be > 0 for {name}, got {out[k]!r}")
    if "p" in out and not 0.0 < out["p"] <= 1.0:
        raise ValueError(f"params['p'] must be in (0, 1] for {name}, got {out['p']!r}")
    if name == "Hypergeometric" and not (out["n"] <= out["M"] and out["N"] <= out["M"]):
        raise ValueError(f"params: Hypergeometric needs n <= M and N <= M, got {out}")
    if name == "DiscreteUniform" and not out["high"] > out["low"]:
        raise ValueError(f"params: DiscreteUniform needs high > low, got {out}")
    return out


# --------------------------------------------------------------------------------------------- #
# sampling (numpy Generator methods only)
# --------------------------------------------------------------------------------------------- #
def _draw(name: str, p: Mapping[str, Any], size: Any, rng: np.random.Generator) -> np.ndarray:
    if name == "Normal":
        return rng.normal(p["loc"], p["scale"], size)
    if name == "StdNormal":
        return rng.standard_normal(size)
    if name == "Lognormal":
        return rng.lognormal(math.log(p["scale"]), p["s"], size)
    if name == "Cauchy":
        return p["loc"] + p["scale"] * rng.standard_cauchy(size)
    if name == "t":
        return rng.standard_t(p["df"], size)
    if name == "ChiSquared":
        return rng.chisquare(p["df"], size)
    if name == "F":
        return rng.f(p["dfn"], p["dfd"], size)
    if name == "Gamma":
        return rng.gamma(p["a"], p["scale"], size)
    if name == "Exponential":
        return rng.exponential(p["scale"], size)
    if name == "Beta":
        return rng.beta(p["a"], p["b"], size)
    if name == "Uniform":
        return p["loc"] + p["scale"] * rng.uniform(size=size)
    if name == "Weibull":
        return p["scale"] * rng.weibull(p["c"], size)
    if name == "DoubleExponential":
        return rng.laplace(p["loc"], p["scale"], size)
    if name == "Bernoulli":
        return rng.binomial(1, p["p"], size).astype(np.float64)
    if name == "Binomial":
        return rng.binomial(p["n"], p["p"], size).astype(np.float64)
    if name == "Geometric":
        return rng.geometric(p["p"], size).astype(np.float64)
    if name == "NegBinomial":
        return rng.negative_binomial(p["n"], p["p"], size).astype(np.float64)
    if name == "Poisson":
        return rng.poisson(p["mu"], size).astype(np.float64)
    if name == "BetaBinomial":
        return rng.binomial(p["n"], rng.beta(p["a"], p["b"], size)).astype(np.float64)
    if name == "Hypergeometric":
        return rng.hypergeometric(p["n"], p["M"] - p["n"], p["N"], size).astype(np.float64)
    if name == "DiscreteUniform":
        return rng.integers(p["low"], p["high"], size).astype(np.float64)
    raise ValueError(f"name: no sampler for {name!r}")              # pragma: no cover (catalog is closed)


def sample_node(name: Any, params: Any, n: Any, *, seed: Any = DEFAULT_SEED) -> np.ndarray:
    """``n`` iid draws from catalog node ``name`` with ``params`` (a mapping of the node's SciPy parameter
    names; missing ones take the node defaults, ``None`` all defaults), through numpy ``Generator`` methods
    only (module docstring). Returns a read-only float64 array of shape (n,). ``seed``: an int (default
    DEFAULT_SEED 0) or a Generator replays bitwise; ``seed=None`` draws fresh entropy that is not recorded (the
    bare-array return of the frozen signature has nowhere to carry it), so it is not replayable (module
    Limitations, R3 replay gap). Invalid input raises ValueError naming the argument."""
    node(name)
    p = _params(name, params)
    n = _int(n, "n", 1)
    rng, _ = make_rng(seed)
    out = np.array(_draw(name, p, n, rng), dtype=np.float64)
    out.setflags(write=False)
    return out


# --------------------------------------------------------------------------------------------- #
# verdicts
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class EdgeVerdict:
    """A10 verdict of one edge (or of one KS statement, inside ``sub_verdicts``); module docstring. Read-only;
    measure-free (``measure`` None)."""

    edge_id: int
    statement: str
    method: str
    statistic: float
    p_value: float
    distances: tuple[float, ...]
    ks: tuple[int, ...]
    passed: bool
    alpha: float
    m_bonferroni: int
    threshold: float
    n: int
    sub_verdicts: tuple["EdgeVerdict", ...] = ()
    seed: Any = None
    measure: None = None
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        if self.measure is not None:
            raise ValueError("EdgeVerdict is measure-free: measure must be None")
        put(self, "edge_id", int(self.edge_id))
        put(self, "statistic", float(self.statistic))
        put(self, "p_value", float(self.p_value))
        put(self, "distances", tuple(float(d) for d in self.distances))
        put(self, "ks", tuple(int(k) for k in self.ks))
        put(self, "passed", bool(self.passed))
        put(self, "alpha", float(self.alpha))
        put(self, "m_bonferroni", int(self.m_bonferroni))
        put(self, "threshold", float(self.threshold))
        put(self, "n", int(self.n))
        put(self, "sub_verdicts", tuple(self.sub_verdicts))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.generic):
        return x.item()
    return x


def _alpha(alpha: Any) -> float:
    a = _real(alpha, "alpha")
    if not 0.0 < a < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {a!r}")
    return a


def _ladder(ks: Any) -> tuple[int, ...]:
    if isinstance(ks, (str, bytes)) or not isinstance(ks, (tuple, list, np.ndarray)) or len(ks) < 2:
        raise ValueError(f"ks must be a sequence of at least two increasing int ladder values, got {ks!r}")
    vals = tuple(_int(k, f"ks[{i}]", 1) for i, k in enumerate(ks))
    if any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"ks must be strictly increasing, got {vals}")
    return vals


def _ks_test(sample: np.ndarray, cdf: Any) -> tuple[float, float]:
    with warnings.catch_warnings(record=True), np.errstate(all="ignore"):
        warnings.simplefilter("always")
        r = stats.kstest(sample, cdf)
    return float(r.statistic), float(r.pvalue)


def _statement_sample(st: str, n: int, rng: np.random.Generator) -> np.ndarray:
    spec = KS_STATEMENTS[st]
    draws = [_draw(src, _params(src, p), (count, n), rng) for src, p, count in spec.sources]
    with np.errstate(all="ignore"):
        return np.asarray(spec.transform(draws), dtype=np.float64)


def _ks_verdict(eid: int, st: str, n: int, rng: np.random.Generator, alpha: float, seed_rec: Any,
                ladder: tuple[int, ...]) -> EdgeVerdict:
    spec = KS_STATEMENTS[st]
    sample = _statement_sample(st, n, rng)
    D, p = _ks_test(sample, spec.target_cdf())
    thr = alpha / M_BONFERRONI
    diag: dict[str, Any] = {"transform": spec.transform_text, "target": spec.target,
                            "target_params": dict(spec.target_params),
                            "sources": [(s, dict(pp), c) for s, pp, c in spec.sources],
                            "n_nonfinite": int(np.count_nonzero(~np.isfinite(sample)))}
    if eid == 39:
        x = -KS_SCALE * np.log(sample)                    # recover X = −λ log U from the corrected form
        printed = np.exp(-KS_SCALE * x)
        Dp, pp = _ks_test(printed, stats.uniform().cdf)
        diag["printed_form"] = {"statement": "e^{-lambda X} (as printed)", "lam": KS_SCALE, "statistic": Dp,
                                "p_value": pp, "passed": pp > thr,
                                "exact_distance": edge39_printed_distance(KS_SCALE),
                                "exact_law": "u^(1/lambda^2)", "errata": "GV-31"}
    return EdgeVerdict(edge_id=eid, statement=st, method="ks", statistic=D, p_value=p, distances=(), ks=ladder,
                       passed=p > thr, alpha=alpha, m_bonferroni=M_BONFERRONI, threshold=thr, n=n,
                       seed=seed_rec, diagnostics=diag)


def verify_edge(edge_id: Any, *, n: Any = 100_000, seed: Any = DEFAULT_SEED, alpha: Any = 1e-3,
                ks: Any = DEFAULT_LADDER) -> EdgeVerdict:
    """A10 verdict of edge ``edge_id`` (1..44) by its GV-32 method (module docstring): KS at ``n`` draws with
    ``seed`` (R3) and threshold ``alpha``/28 for the continuous edges; the exact pmf identity for the discrete
    edges; the exact distances along the ladder ``ks`` for the limit edges (strictly decreasing). Invalid input
    raises ValueError naming the argument."""
    from .relationships import _edge

    e = _edge(edge_id)
    n = _int(n, "n", _MIN_KS_N)
    a = _alpha(alpha)
    ladder = _ladder(ks)
    thr = a / M_BONFERRONI
    if e.method == "exact_pmf":
        err = discrete_identity_error(e.id)
        return EdgeVerdict(edge_id=e.id, statement=str(e.id), method="exact_pmf", statistic=err,
                           p_value=math.nan, distances=(), ks=ladder, passed=err <= EXACT_PMF_TOL, alpha=a,
                           m_bonferroni=M_BONFERRONI, threshold=thr, n=n, seed=None,
                           diagnostics={"tolerance": EXACT_PMF_TOL, "parameters": e.params,
                                        "note": "exact pmf / convolution identity (no sampling; GV-32)"})
    if e.method == "exact_limit":
        for k in ladder:
            limit_parameter(e.id, k)
        d = tuple(limit_distance(e.id, k) for k in ladder)
        ok = all(math.isfinite(x) for x in d) and all(b < a_ for a_, b in zip(d, d[1:]))
        ratios = tuple(d[i] / d[i + 1] if d[i + 1] > 0.0 else math.nan for i in range(len(d) - 1))
        return EdgeVerdict(edge_id=e.id, statement=str(e.id), method="exact_limit", statistic=d[-1],
                           p_value=math.nan, distances=d, ks=ladder, passed=ok, alpha=a, m_bonferroni=M_BONFERRONI,
                           threshold=thr, n=n, seed=None,
                           diagnostics={"limit_parameter": tuple(limit_parameter(e.id, k) for k in ladder),
                                        "ratios": ratios, "parameters": e.params,
                                        "criterion": "exact sup-CDF distance strictly decreasing (GV-32)"})
    rng, info = make_rng(seed)
    seed_rec = info["seed"]
    if len(e.ks_statements) == 1:
        return _ks_verdict(e.id, e.ks_statements[0], n, rng, a, seed_rec, ladder)
    children = rng.spawn(len(e.ks_statements))
    subs = tuple(_ks_verdict(e.id, st, n, g, a, seed_rec, ladder) for st, g in zip(e.ks_statements, children))
    worst = min(subs, key=lambda v: v.p_value)
    return EdgeVerdict(edge_id=e.id, statement=str(e.id), method="ks", statistic=worst.statistic,
                       p_value=worst.p_value, distances=(), ks=ladder, passed=all(v.passed for v in subs), alpha=a,
                       m_bonferroni=M_BONFERRONI, threshold=thr, n=n, sub_verdicts=subs, seed=seed_rec,
                       diagnostics={"statements": e.ks_statements, "streams": "generator.spawn(2): 26a, 26b",
                                    "reported": f"statement {worst.statement} (lowest p)"})


def verify_graph(*, n: Any = 100_000, seed: Any = DEFAULT_SEED, alpha: Any = 1e-3) -> tuple[EdgeVerdict, ...]:
    """A10 verdicts of all 44 edges in id order, each on an independent child stream:
    ``make_rng(seed)[0].spawn(44)``, child i for edge i + 1 (contract DG2); the root seed is recorded in each
    verdict's ``diagnostics["root_seed"]`` with the child index."""
    n = _int(n, "n", _MIN_KS_N)
    a = _alpha(alpha)
    root, info = make_rng(seed)
    children = root.spawn(len(EDGES))
    out = []
    for i, (e, g) in enumerate(zip(EDGES, children)):
        v = verify_edge(e.id, n=n, seed=g, alpha=a)
        diag = {**dict(v.diagnostics), "root_seed": info["seed"], "root_seed_drawn": info["seed_drawn"],
                "child_index": i}
        out.append(EdgeVerdict(edge_id=v.edge_id, statement=v.statement, method=v.method, statistic=v.statistic,
                               p_value=v.p_value, distances=v.distances, ks=v.ks, passed=v.passed, alpha=v.alpha,
                               m_bonferroni=v.m_bonferroni, threshold=v.threshold, n=v.n,
                               sub_verdicts=v.sub_verdicts, seed=info["seed"] if v.method == "ks" else None,
                               diagnostics=diag))
    return tuple(out)

