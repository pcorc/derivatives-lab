"""Track D relationship graph, D5 (binomial → normal in pricing form) and the Track D dashboard.

Purpose
    The GREEKS Phase 4 Track D figures (spec §4.1 Image 1, §4.5 D5, §8 Phase 4 "cause → effect" dashboard):

    * ``dg_graph_data``: the 21-node, 44-edge relationship graph of ``dlab.distributions.relationships`` on a
      hand-specified fixed layout (no networkx, contract DG5), nodes coloured by Track D role (spec §3.8),
      transform / special edges solid, limit edges dashed, closure edges as self-loops, each edge carrying its
      A10 verdict (``dlab.distributions.sampling.verify_graph``) when given, and a footer with the conventions
      (SciPy loc / scale, λ a scale; Geometric in trials, NegBinomial in failures; edge 39 corrected to
      e^{−X/λ}, ERRATA GV-31).
    * ``dg_d5_data``: chart edge 11 (Binomial → Normal) in pricing form: the CRR error of a European option
      against Black-Scholes vs the number of steps n (``dlab.models.binomial.price`` and
      ``dlab.greeks.bsm.price``), its odd / even oscillation, the envelope max_{n ∈ [N, 2N]} |err| and its
      log-log slope (first order, ERRATA GV-33: never a doubling-grid slope), n·err at even n (→ a constant at
      the money), Leisen-Reimer at odd n (second order), and the companion edge-11 panel: the exact Kolmogorov
      distance of Binomial(n, ½) from its normal limit (``relationships.binomial_normal_distance``).
    * ``dg_dashboard_data``: one cause → effect panel set composed from the P6 Track D builders
      (``dlab.viz.distributions.law_density_data`` D1, ``law_price_diff_data`` D2, ``law_smile_data`` D3,
      ``law_greek_profile_data`` D4) plus ``dg_d5_data`` and ``dg_graph_data``: cause = the law (graph node) /
      the edge, effects = density, price difference, smile, Greek profile, lattice convergence. No new
      computation: each panel is its builder's object, unchanged (labels and units kept).

API (Phase 8 interface contract §9.1; prefix ``dg_`` / ``Dg``)
    dg_graph_data(verdicts=None) -> DgGraphData                                                   [R-exact]
    dg_d5_data(*, S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0, right="call", steps=None,
               envelope_N=(25, 50, 100, 200), edge11_n=(10, 100, 1000), edge11_p=0.5) -> DgD5Data      [X]
    dg_dashboard_data(laws=None, *, S=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01, verdicts=None, density=None,
                      price_diff=None, smile=None, greeks=None, d5=None, graph=None) -> DgDashboardData
    plot_dg_graph(d), plot_dg_d5(d), plot_dg_dashboard(d) -> matplotlib Figure (matplotlib loaded lazily
    through ``dlab._util.compat.require_extra`` inside the call; save with ``dlab.viz.attribution.save_figure``)
    DG_LAYOUT (node -> (x, y)), DG_ROLE_ORDER.

Equations
    D5: err(n) = V_CRR(n) − V_BS; envelope E(N) = max_{n ∈ [N, 2N]} |err(n)| (every integer n of the window must
    be on the step grid); slopes = least-squares slope of ln E(N) on ln N and of ln|err_LR(n)| on ln n (odd n).
    At the money the even-n error is −c/n + o(1/n) (c ≈ 2 at S = K = 100, T 1, r .05, σ .2: n·err → −2.000).
    Edge 11: sup_x |F_{Bin(n,p)}(x) − Φ((x − np)/√(np(1 − p)))|, no continuity correction (DG-G8).

Units
    Prices and errors in currency per unit of underlying; n, N counts (lattice steps); n·err currency × steps;
    slopes dimensionless; distances and graph coordinates dimensionless.

Labels (contract §0.5)
    D5 lattice and Black-Scholes prices and their errors are ``"Q"`` (the engines' label, checked); the
    edge-11 distances and the graph are pure probability facts: no label (``DgGraphData.measures`` is empty;
    measure-free by name in the labels test). The dashboard's ``measures`` maps each panel to its component's
    labels (the union over that component's fields; the graph panel has none).

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8 (roles), §4.1 (Image 1), §4.5 (D1-D5), §6 A10, §8 Phase 4
    (dashboards; "every figure carries measure and unit labels and a source / assumption footer");
    specs/COMPONENT_CATALOG.md GV.C16; Phase 8 interface contract §0.3 DG1-DG3, DG5, FG1, §9.1, §9.2 (DG-G4 …
    DG-G8, DG-G12); ERRATA GV-13 (21 nodes), GV-31 (edge 39), GV-32 (exact limit distances), GV-33 (D5 envelope).
    Tags: graph [R-exact]; D5 envelope [X]; dashboard composition (no computation).

Limitations
    * Static matplotlib figures (no interactive graph; the clickable graph and Flask endpoints are Deferred).
      The layout approximates the published chart's structure, not its coordinates (cosmetic).
    * D5 is European only and uses one market per figure; the envelope needs the full integer window [N, 2N]
      on the step grid (the default grid is every n from 10 to 2·max N).
    * The dashboard checks that supplied D1-D4 components share the dashboard's market (S, T, r, q, σ); D5 has
      its own lattice market (stated in its caption).
    * Settings are figure settings: NaN / inf / bools raise ValueError naming the argument.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from .bs1973 import EMPTY, _freeze, _plot_kit, _require_data, _scalar, _seal, _single_axes

__all__ = [
    "DG_LAYOUT", "DG_ROLE_ORDER", "DgGraphData", "dg_graph_data", "DgD5Data", "dg_d5_data", "DgDashboardData",
    "dg_dashboard_data", "plot_dg_graph", "plot_dg_d5", "plot_dg_dashboard",
]

#: hand-specified fixed layout (x, y) approximating the structure of the published chart: discrete laws on
#: the left, the normal family in the middle, the gamma / exponential family on the right (contract DG5)
DG_LAYOUT: Mapping[str, tuple[float, float]] = MappingProxyType({
    "Geometric": (0.6, 8.0), "NegBinomial": (2.8, 8.0), "Poisson": (5.2, 8.0),
    "DiscreteUniform": (0.6, 6.5), "BetaBinomial": (2.8, 6.5), "Hypergeometric": (0.6, 5.0),
    "Binomial": (2.8, 5.0), "Bernoulli": (0.6, 3.5), "Normal": (5.2, 5.0), "Lognormal": (7.3, 6.5),
    "StdNormal": (5.2, 3.0), "Cauchy": (3.0, 2.6), "t": (3.0, 0.9), "F": (5.6, 0.6), "ChiSquared": (7.8, 1.6),
    "Beta": (7.6, 8.4), "Uniform": (10.0, 8.4), "Gamma": (7.9, 4.0), "Exponential": (10.0, 5.2),
    "Weibull": (11.8, 7.0), "DoubleExponential": (11.8, 3.0),
})
#: Track D roles in colour-slot order (catalog.TRACK_D_ROLES; "standardized shape" and "catalog only" are inks)
DG_ROLE_ORDER: tuple[str, ...] = ("log-return law", "lattice", "terminal price law", "jump count", "component",
                                  "inference", "sampling source", "inadmissible")
_INK_ROLES = ("standardized shape", "catalog only")
_STATUSES = ("pass", "fail", "not run")
_ARC = 0.16                                  # arc3 curvature of the graph edges
_PRICE = "currency per unit of underlying"


# --------------------------------------------------------------------------------------------- #
# the relationship graph
# --------------------------------------------------------------------------------------------- #
_GRAPH_UNITS: Mapping[str, str] = MappingProxyType({
    "node_xy": "dimensionless layout coordinates (x, y) per node (fixed, hand-specified)",
    "edge_ids": "edge id 1..44 (spec §4.1 table order)",
    "edge_source": "index into node_names of each edge's source",
    "edge_target": "index into node_names of each edge's target",
    "edge_statistic": "dimensionless: the verdict statistic (KS D, max |pmf difference| or the last ladder "
                      "distance); NaN when not run",
    "edge_p_value": "dimensionless: KS p-value (NaN for exact edges or not run)",
    "n_nodes": "count", "n_edges": "count",
    "type_counts": "count of edges per type",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class DgGraphData:
    """The relationship graph as plot data: nodes (names, kinds, Track D roles, fixed coordinates ``node_xy``
    (21, 2)), edges (44: ids, source / target indices, type, drawing style "solid" | "dashed" | "loop", the
    convention statement and the printed one, method, A10 status "pass" | "fail" | "not run", statistic and
    p-value), type counts, ``footer`` (conventions; edge-39 note) and ``caption``. Measure-free (``measures``
    empty). Read-only."""

    node_names: tuple[str, ...]
    node_kinds: tuple[str, ...]
    node_roles: tuple[str, ...]
    node_xy: np.ndarray
    edge_ids: np.ndarray
    edge_source: np.ndarray
    edge_target: np.ndarray
    edge_types: tuple[str, ...]
    edge_styles: tuple[str, ...]
    edge_labels: tuple[str, ...]
    edge_printed: tuple[str, ...]
    edge_methods: tuple[str, ...]
    edge_status: tuple[str, ...]
    edge_statistic: np.ndarray
    edge_p_value: np.ndarray
    n_nodes: int
    n_edges: int
    type_counts: Mapping[str, int]
    footer: str
    caption: str
    measures: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: EMPTY)
    units: Mapping[str, str] = field(default_factory=lambda: _GRAPH_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        for f in ("node_names", "node_kinds", "node_roles", "edge_types", "edge_styles", "edge_labels",
                  "edge_printed", "edge_methods", "edge_status"):
            object.__setattr__(self, f, tuple(str(x) for x in getattr(self, f)))
        object.__setattr__(self, "type_counts", MappingProxyType({k: int(v) for k, v in self.type_counts.items()}))
        if dict(self.measures):
            raise ValueError("DgGraphData is measure-free (pure probability facts): measures must be empty")
        _seal(self, ("node_xy", "edge_statistic", "edge_p_value"), (), ("n_nodes", "n_edges"),
              int_arrays=("edge_ids", "edge_source", "edge_target"))
        V, E = len(self.node_names), self.edge_ids.size
        if self.node_xy.shape != (V, 2) or any(len(getattr(self, f)) != V for f in ("node_kinds", "node_roles")):
            raise ValueError(f"DgGraphData: node_xy (V, 2) and per-node tuples needed for V = {V}")
        per_edge = ("edge_source", "edge_target", "edge_statistic", "edge_p_value")
        if any(getattr(self, f).shape != (E,) for f in per_edge) or any(
                len(getattr(self, f)) != E for f in ("edge_types", "edge_styles", "edge_labels", "edge_printed",
                                                     "edge_methods", "edge_status")):
            raise ValueError(f"DgGraphData: per-edge arrays / tuples of length E = {E} needed")
        if not set(self.edge_status) <= set(_STATUSES):
            raise ValueError(f"DgGraphData.edge_status must use {_STATUSES}")


def _verdict_map(verdicts: Any) -> dict[int, Any]:
    if verdicts is None:
        return {}
    from ..distributions.sampling import EdgeVerdict

    if isinstance(verdicts, (str, bytes)) or not isinstance(verdicts, Sequence):
        raise ValueError(f"verdicts must be None or a sequence of EdgeVerdict (verify_graph / verify_edge), "
                         f"got {type(verdicts).__name__}")
    out: dict[int, Any] = {}
    for i, v in enumerate(verdicts):
        if not isinstance(v, EdgeVerdict):
            raise ValueError(f"verdicts[{i}] must be an EdgeVerdict, got {type(v).__name__}")
        if v.edge_id in out:
            raise ValueError(f"verdicts: edge {v.edge_id} appears more than once")
        out[v.edge_id] = v
    return out


def dg_graph_data(verdicts=None) -> DgGraphData:
    """Plot data of the relationship graph (``relationships.relationship_graph()``) on ``DG_LAYOUT``.
    ``verdicts`` (optional): EdgeVerdicts of ``verify_graph`` / ``verify_edge`` (any subset, each edge at most
    once); edges without one are "not run". Raises ValueError for anything else."""
    from ..distributions.relationships import relationship_graph

    g = relationship_graph()
    vmap = _verdict_map(verdicts)
    names = tuple(g.nodes)
    index = {n: i for i, n in enumerate(names)}
    xy = np.array([DG_LAYOUT[n] for n in names], dtype=np.float64)
    status, stat, pval = [], [], []
    for e in g.edges:
        v = vmap.get(e.id)
        status.append("not run" if v is None else ("pass" if v.passed else "fail"))
        stat.append(math.nan if v is None else v.statistic)
        pval.append(math.nan if v is None else v.p_value)
    styles = tuple("loop" if e.self_loop else ("dashed" if e.type == "limit" else "solid") for e in g.edges)
    counts = {s: status.count(s) for s in _STATUSES}
    run = [v for v in vmap.values()]
    ks_runs = [v for v in run if v.method == "ks"]
    n_ks = sum(len(v.sub_verdicts) or 1 for v in ks_runs)
    footer = (
        "Conventions: SciPy loc / scale throughout (λ is a scale: Exponential(λ) has mean λ; χ²(ν) = Gamma(ν/2, "
        "scale 2)); Geometric counts trials (support 1, 2, …), NegBinomial counts failures (edge 2 carries the "
        "shift n); edge 39 is drawn as e^{−X/λ} (printed e^{−λX} is wrong under the scale convention, ERRATA "
        "GV-31); edge 19 printed μ + αX read as μ + σX. Verification (ERRATA GV-32): discrete edges by exact pmf "
        "identities, limit edges by exact sup-CDF distances at k = 10, 100, 1000 (edge 7: urn N = 10k), "
        "continuous edges by one-sample KS (28 statements, Bonferroni m = 28). 21 nodes, not 28 (ERRATA GV-13). "
        "Source: SPEC_GREEKS §4.1 (Image 1, edge table as read); layout hand-specified (cosmetic).")
    caption = (
        f"Track D relationship graph (Image 1): {len(names)} nodes, {len(g.edges)} edges "
        f"(transform {g.type_counts['transform']}, special case {g.type_counts['special']}, limit "
        f"{g.type_counts['limit']} dashed, closure {g.type_counts['closure']} as self-loops); nodes coloured by "
        f"Track D role (spec §3.8); A10 verdicts: {counts['pass']} pass, {counts['fail']} fail, "
        f"{counts['not run']} not run"
        + (f" (KS statements run {n_ks}, n {ks_runs[0].n}, threshold α/m = {ks_runs[0].threshold:.3g})"
           if ks_runs else "")
        + ". " + footer)
    diagnostics = {
        "graph": "dlab.distributions.relationships.relationship_graph()",
        "degree": dict(g.degree), "methods": dict(g.methods), "status_counts": counts,
        "verdict_source": "caller (EdgeVerdict)" if vmap else "none",
        "layout": "hand-specified DG_LAYOUT (no networkx; contract DG5)",
        "tag": "R-exact (graph facts)",
    }
    return DgGraphData(
        node_names=names, node_kinds=tuple(g.nodes[n].kind for n in names),
        node_roles=tuple(g.nodes[n].track_d_role for n in names), node_xy=xy,
        edge_ids=np.array([e.id for e in g.edges]), edge_source=np.array([index[e.source] for e in g.edges]),
        edge_target=np.array([index[e.target] for e in g.edges]), edge_types=tuple(e.type for e in g.edges),
        edge_styles=styles, edge_labels=tuple(e.statement for e in g.edges),
        edge_printed=tuple(e.printed_statement for e in g.edges), edge_methods=tuple(e.method for e in g.edges),
        edge_status=tuple(status), edge_statistic=np.array(stat, dtype=np.float64),
        edge_p_value=np.array(pval, dtype=np.float64), n_nodes=len(names), n_edges=len(g.edges),
        type_counts=dict(g.type_counts), footer=footer, caption=caption, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# D5: CRR / LR convergence (chart edge 11 in pricing form)
# --------------------------------------------------------------------------------------------- #
_D5_UNITS: Mapping[str, str] = MappingProxyType({
    "S": "currency (spot)", "K": "currency (strike)", "T": "years to expiry (ACT/365F)",
    "r": "continuous rate, decimal per year", "q": "continuous dividend yield, decimal per year",
    "sigma": "Black-Scholes volatility, decimal per year^0.5",
    "steps": "lattice steps n (every integer of the grid)",
    "crr": f"{_PRICE}: CRR European value at n steps",
    "crr_error": f"{_PRICE}: V_CRR(n) − V_BS",
    "n_error": f"{_PRICE} × steps: n·(V_CRR(n) − V_BS)",
    "even": "bool mask: n even",
    "bs": f"{_PRICE}: Black-Scholes closed form",
    "lr_steps": "odd lattice steps n of the Leisen-Reimer series",
    "lr": f"{_PRICE}: Leisen-Reimer (Peizer-Pratt 2) European value at odd n",
    "lr_error": f"{_PRICE}: V_LR(n) − V_BS",
    "envelope_N": "window starts N (count)",
    "envelope": f"{_PRICE}: max over n in [N, 2N] of |V_CRR(n) − V_BS| (ERRATA GV-33)",
    "envelope_slope": "dimensionless: least-squares slope of ln envelope on ln N (≈ −1, first order)",
    "lr_slope": "dimensionless: least-squares slope of ln|LR error| on ln n over odd n (≈ −2)",
    "even_n_error_last": f"{_PRICE} × steps: n·err at the largest even n of the grid",
    "edge11_n": "Binomial trials n (edge-11 companion panel)",
    "edge11_distance": "dimensionless: exact Kolmogorov distance of Binomial(n, p) from Normal(np, np(1 − p))",
    "edge11_p": "dimensionless: success probability of the edge-11 panel",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class DgD5Data:
    """D5 plot data (module docstring): CRR series on every n of ``steps`` (prices, errors, n·err, the even
    mask), LR at the odd n (``lr_steps``), the envelope per window start N and the two slopes, the Black-Scholes
    reference, and the edge-11 companion distances. Price fields labelled "Q" (``measures``); the edge-11
    distances are measure-free. Read-only."""

    steps: np.ndarray
    crr: np.ndarray
    crr_error: np.ndarray
    n_error: np.ndarray
    even: np.ndarray
    bs: float
    lr_steps: np.ndarray
    lr: np.ndarray
    lr_error: np.ndarray
    envelope_N: np.ndarray
    envelope: np.ndarray
    envelope_slope: float
    lr_slope: float
    even_n_error_last: float
    edge11_n: np.ndarray
    edge11_distance: np.ndarray
    edge11_p: float
    S: float
    K: float
    T: float
    r: float
    q: float
    sigma: float
    right: str
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _D5_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "even", np.array(self.even, dtype=bool, copy=True))
        self.even.setflags(write=False)
        _seal(self, ("crr", "crr_error", "n_error", "lr", "lr_error", "envelope", "edge11_distance"),
              ("bs", "envelope_slope", "lr_slope", "even_n_error_last", "edge11_p", "S", "K", "T", "r", "q",
               "sigma"), int_arrays=("steps", "lr_steps", "envelope_N", "edge11_n"))
        n, m = self.steps.size, self.lr_steps.size
        if any(getattr(self, f).shape != (n,) for f in ("crr", "crr_error", "n_error", "even")) or any(
                getattr(self, f).shape != (m,) for f in ("lr", "lr_error")) or \
                self.envelope.shape != self.envelope_N.shape or self.edge11_distance.shape != self.edge11_n.shape:
            raise ValueError("DgD5Data: inconsistent array shapes")


def _int_tuple(x: Any, name: str, minimum: int) -> np.ndarray:
    if isinstance(x, (str, bytes)) or np.ndim(x) != 1 or len(x) == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence of ints >= {minimum}, got {x!r}")
    vals = []
    for i, v in enumerate(list(x)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or int(v) < minimum:
            raise ValueError(f"{name}[{i}] must be an int >= {minimum}, got {v!r}")
        vals.append(int(v))
    if any(b <= a for a, b in zip(vals, vals[1:])):
        raise ValueError(f"{name} must be strictly increasing, got {vals}")
    return np.array(vals, dtype=np.int64)


def _slope(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(y) & (np.abs(y) > 0.0)
    if np.count_nonzero(ok) < 2:
        return math.nan
    return float(np.polyfit(np.log(x[ok].astype(np.float64)), np.log(np.abs(y[ok])), 1)[0])


def dg_d5_data(*, S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0, right="call", steps=None,
               envelope_N=(25, 50, 100, 200), edge11_n=(10, 100, 1000), edge11_p=0.5) -> DgD5Data:
    """D5 plot data: CRR (every n of ``steps``) and Leisen-Reimer (odd n) European values against Black-Scholes,
    the envelope max_{n ∈ [N, 2N]} |err| per ``envelope_N`` with its log-log slope (GV-33), and the edge-11
    exact Kolmogorov distances at ``edge11_n`` (p ``edge11_p``). ``steps=None`` uses every n from 10 to
    2·max(envelope_N); a caller grid must be strictly increasing ints ≥ 2 and contain every integer of each
    window [N, 2N]. Raises ValueError naming the argument."""
    from ..distributions.relationships import binomial_normal_distance
    from ..greeks import bsm
    from ..models import binomial

    S, K, T = (_scalar(S, "S", positive=True), _scalar(K, "K", positive=True), _scalar(T, "T", positive=True))
    r, q, sigma = _scalar(r, "r"), _scalar(q, "q"), _scalar(sigma, "sigma", positive=True)
    if not (isinstance(right, str) and right in ("call", "put")):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    Ns = _int_tuple(envelope_N, "envelope_N", 2)
    n = (np.arange(10, 2 * int(Ns[-1]) + 1, dtype=np.int64) if steps is None
         else _int_tuple(steps, "steps", 2))
    have = set(n.tolist())
    for N in Ns.tolist():
        if not set(range(N, 2 * N + 1)) <= have:
            raise ValueError(f"steps must contain every integer n in [N, 2N] for each envelope_N (missing part of "
                             f"[{N}, {2 * N}])")
    en = _int_tuple(edge11_n, "edge11_n", 1)
    p11 = _scalar(edge11_p, "edge11_p")
    if not 0.0 < p11 < 1.0:
        raise ValueError(f"edge11_p must be in (0, 1), got {p11!r}")
    ref = bsm.price(S, K, T, r, sigma, q, right)
    crr_res = [binomial.price(S, K, T, r, sigma, q, right, style="european", steps=int(k), method="crr")
               for k in n]
    lr_n = n[n % 2 == 1]
    lr_res = [binomial.price(S, K, T, r, sigma, q, right, style="european", steps=int(k), method="lr")
              for k in lr_n]
    labels = {ref.measure, *(x.measure for x in crr_res), *(x.measure for x in lr_res)}
    if len(labels) != 1:
        raise ValueError(f"D5 engines disagree on the measure label: {sorted(labels)}")
    measure = validate_measure(ref.measure)
    bs = float(ref.price)
    crr = np.array([float(x.price) for x in crr_res])
    err = crr - bs
    lr = np.array([float(x.price) for x in lr_res])
    lr_err = lr - bs
    pos = {int(k): i for i, k in enumerate(n.tolist())}
    env = np.array([float(np.max(np.abs(err[[pos[k] for k in range(N, 2 * N + 1)]]))) for N in Ns.tolist()])
    env_slope = _slope(Ns, env)
    lr_slope = _slope(lr_n, lr_err) if lr_n.size >= 2 else math.nan
    even = n % 2 == 0
    n_err = n.astype(np.float64) * err
    last_even = float(n_err[np.flatnonzero(even)[-1]]) if even.any() else math.nan
    dist11 = np.array([binomial_normal_distance(int(k), p11) for k in en])
    odd_last = float(n_err[np.flatnonzero(~even)[-1]]) if (~even).any() else math.nan
    caption = (
        f"D5 (chart edge 11 in pricing form): CRR European {right} error vs Black-Scholes for every n in "
        f"[{int(n[0])}, {int(n[-1])}], S {S:g}, K {K:g}, T {T:g} y, r {r:g}, q {q:g}, σ {sigma:g} (BS "
        f"{bs:.10g}); the error oscillates between odd and even n (n·err at the largest even n {last_even:+.4f}, "
        f"odd {odd_last:+.4f}); envelope max_(n∈[N,2N]) |err| at N "
        f"{', '.join(str(int(x)) for x in Ns)}: {', '.join(f'{x:.4g}' for x in env)} (log-log slope "
        f"{env_slope:.3f}, first order; ERRATA GV-33: a fitted doubling-grid slope is misleading off the money); "
        f"Leisen-Reimer at odd n slope {lr_slope:.3f} (second order); companion edge-11 panel: exact "
        f"Kolmogorov distance of Binomial(n, {p11:g}) from its normal limit at n "
        f"{', '.join(str(int(x)) for x in en)}: {', '.join(f'{x:.6g}' for x in dist11)} (no continuity "
        f"correction). Labels: prices and errors {measure}; distances are measure-free.")
    diagnostics = {
        "engines": {"bs": "dlab.greeks.bsm.price",
                    "crr": "dlab.models.binomial.price(style='european', method='crr')",
                    "lr": "dlab.models.binomial.price(style='european', method='lr'), odd n",
                    "edge11": "dlab.distributions.relationships.binomial_normal_distance"},
        "model_ids": {"bs": ref.model_id, "crr": crr_res[0].model_id,
                      "lr": lr_res[0].model_id if lr_res else None},
        "step_grid": "default: every n in [10, 2 max N]" if steps is None else "caller",
        "envelope_rule": "max over every integer n in [N, 2N] (GV-33)",
        "slope_fit": "numpy.polyfit on logs",
        "tag": "X (D5 envelope)",
    }
    prices = ("crr", "crr_error", "n_error", "bs", "lr", "lr_error", "envelope", "even_n_error_last")
    return DgD5Data(
        steps=n, crr=crr, crr_error=err, n_error=n_err, even=even, bs=bs, lr_steps=lr_n, lr=lr, lr_error=lr_err,
        envelope_N=Ns, envelope=env, envelope_slope=env_slope, lr_slope=lr_slope, even_n_error_last=last_even,
        edge11_n=en, edge11_distance=dist11, edge11_p=p11, S=S, K=K, T=T, r=r, q=q, sigma=sigma, right=right,
        caption=caption, measures={f: (measure,) for f in prices}, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# the Track D dashboard (composition only)
# --------------------------------------------------------------------------------------------- #
#: panel name -> (component class name, builder, cause -> effect text)
_DG_PANELS: tuple[tuple[str, str, str], ...] = (
    ("graph", "dg_graph_data", "cause: the law and its edges (Image 1; role colours)"),
    ("density", "law_density_data", "D1 cause: variance-matched densities of X = ln(S_T/F)"),
    ("price_diff", "law_price_diff_data", "D2 effect 1: OTM price difference vs Black-Scholes"),
    ("smile", "law_smile_data", "D3 effect 2: implied-vol smile"),
    ("greeks", "law_greek_profile_data", "D4 effect 3: Greek profiles"),
    ("d5", "dg_d5_data", "D5 effect: lattice (Binomial) → Black-Scholes (Normal) convergence, edge 11"),
)


@dataclass(frozen=True, kw_only=True, eq=False)
class DgDashboardData:
    """The Track D cause → effect dashboard: the component plot-data objects unchanged (``graph`` DgGraphData,
    ``density`` LawDensityData, ``price_diff`` LawPriceDiffData, ``smile`` LawSmileData, ``greeks``
    LawGreekProfileData, ``d5`` DgD5Data), ``panels`` (order), ``cause_effect`` (panel -> text), ``measures``
    (panel -> the union of its component's labels; the graph has none), ``units`` (panel -> where its units
    live), ``footer`` (sources / assumptions) and ``caption``. Read-only."""

    graph: Any
    density: Any
    price_diff: Any
    smile: Any
    greeks: Any
    d5: Any
    panels: tuple[str, ...]
    cause_effect: Mapping[str, str]
    footer: str
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "panels", tuple(self.panels))
        put(self, "cause_effect", MappingProxyType(dict(self.cause_effect)))
        names = {f.name for f in fields(self)}
        ms: dict[str, tuple[str, ...]] = {}
        for k, labs in dict(self.measures).items():
            if k not in names:
                raise ValueError(f"DgDashboardData.measures key {k!r} names no field")
            ms[k] = tuple(validate_measure(x) for x in labs)
        put(self, "measures", MappingProxyType(ms))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _labels_of(obj: Any) -> tuple[str, ...]:
    """Union (first-seen order) of a plot-data object's labels: ``measures`` values or its ``measure``."""
    ms = getattr(obj, "measures", None)
    if ms is not None:
        return tuple(dict.fromkeys(lab for labs in ms.values() for lab in labs))
    m = getattr(obj, "measure", None)
    return (m,) if m else ()


def _same(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)


def dg_dashboard_data(laws=None, *, S=100.0, T=0.5, r=0.03, sigma=0.2, q=0.01, verdicts=None, density=None,
                      price_diff=None, smile=None, greeks=None, d5=None, graph=None) -> DgDashboardData:
    """Compose the Track D dashboard (module docstring). Missing components are built with their own
    builders at the dashboard market (D1-D3 ``laws`` at S, T, r, σ, q; D4 at K = S; D5 ``dg_d5_data()``
    defaults; graph ``dg_graph_data(verdicts)``); supplied components must be the right type and the D1-D4 ones
    must share the market (ValueError naming the component). No computation beyond the builders."""
    from . import distributions as vd

    S, T = _scalar(S, "S", positive=True), _scalar(T, "T", positive=True)
    r, q, sigma = _scalar(r, "r"), _scalar(q, "q"), _scalar(sigma, "sigma", positive=True)
    built: list[str] = []
    if graph is None:
        graph = dg_graph_data(verdicts)
        built.append("graph")
    else:
        _require_data(graph, DgGraphData, "dg_graph_data", "graph")
        if verdicts is not None:
            raise ValueError("verdicts: give verdicts or a prebuilt graph, not both")
    comps = {"density": (density, vd.LawDensityData, "law_density_data"),
             "price_diff": (price_diff, vd.LawPriceDiffData, "law_price_diff_data"),
             "smile": (smile, vd.LawSmileData, "law_smile_data"),
             "greeks": (greeks, vd.LawGreekProfileData, "law_greek_profile_data")}
    out: dict[str, Any] = {}
    for name, (obj, cls, maker) in comps.items():
        if obj is None:
            if name == "greeks":
                obj = vd.law_greek_profile_data(laws, K=S, T=T, r=r, sigma=sigma, q=q)
            else:
                obj = getattr(vd, maker)(laws, S=S, T=T, r=r, sigma=sigma, q=q)
            built.append(name)
        else:
            _require_data(obj, cls, maker, name)
        market = {"T": T, "r": r, "q": q, "sigma": sigma, **({} if name == "greeks" else {"S": S})}
        bad = [k for k, v in market.items() if not _same(float(getattr(obj, k)), v)]
        if bad:
            raise ValueError(f"{name}: component market differs from the dashboard's in {bad} "
                             f"({ {k: float(getattr(obj, k)) for k in bad} } vs { {k: market[k] for k in bad} })")
        out[name] = obj
    if d5 is None:
        d5 = dg_d5_data()
        built.append("d5")
    else:
        _require_data(d5, DgD5Data, "dg_d5_data", "d5")
    law_names = [tuple(o.law_names) for o in out.values()]
    if len(set(law_names)) != 1:
        raise ValueError(f"density / price_diff / smile / greeks must hold the same laws, got {law_names}")
    panels = tuple(p for p, _, _ in _DG_PANELS)
    objs = {"graph": graph, **out, "d5": d5}
    measures = {p: _labels_of(objs[p]) for p in panels if _labels_of(objs[p])}
    units = {p: f"{type(objs[p]).__name__}.units (unchanged)" for p in panels}
    footer = (
        "Sources: SPEC_GREEKS §4.1 (Image 1), §4.5 (D1-D5), §8 Phase 4; builders dlab.viz.distributions "
        "(law_density_data, law_price_diff_data, law_smile_data, law_greek_profile_data), dlab.viz.dgraph "
        "(dg_d5_data, dg_graph_data). Assumptions: every law priced at the common σ (variance-matched, shape "
        f"only), market S {S:g}, T {T:g} y, r {r:g}, q {q:g}, σ {sigma:g}; D5 on its own lattice market (S "
        f"{d5.S:g}, K {d5.K:g}, T {d5.T:g}, r {d5.r:g}, q {d5.q:g}, σ {d5.sigma:g}); graph conventions in its "
        "footer (SciPy scale, edge 39 e^{−X/λ}, ERRATA GV-31). Labels per panel are the builders'.")
    caption = (
        f"Track D cause → effect dashboard: the law (graph node, role colour) and its edges are the cause; the "
        f"effects are the density (D1), the price difference vs Black-Scholes (D2), the smile (D3), the Greek "
        f"profile (D4) and, for the Binomial → Normal edge, the lattice convergence (D5). Laws: "
        f"{', '.join(out['density'].law_names)}. Panel labels: "
        + "; ".join(f"{p} {', '.join(v)}" for p, v in measures.items()) + ". " + footer)
    return DgDashboardData(
        graph=graph, density=out["density"], price_diff=out["price_diff"], smile=out["smile"],
        greeks=out["greeks"], d5=d5, panels=panels, cause_effect={p: t for p, _, t in _DG_PANELS},
        footer=footer, caption=caption, measures=measures, units=units,
        diagnostics={"built": tuple(built), "builders": {p: b for p, b, _ in _DG_PANELS},
                     "composition": "no new computation (contract §9.1)"})


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def _role_colors(PALETTE: Sequence[str], INK: Mapping[str, str]) -> dict[str, str]:
    out = {role: PALETTE[i] for i, role in enumerate(DG_ROLE_ORDER)}
    out["standardized shape"] = INK["secondary"]
    out["catalog only"] = INK["neutral"]
    return out


def _status_color(status: str, PALETTE: Sequence[str], INK: Mapping[str, str]) -> str:
    return {"pass": INK["secondary"], "fail": PALETTE[7], "not run": INK["muted"]}[status]


def _draw_graph(ax: Any, d: DgGraphData, PALETTE: Sequence[str], INK: Mapping[str, str], *,
                labels: bool = True) -> None:
    from .._util.compat import require_extra

    patches = require_extra("matplotlib.patches")
    roles = _role_colors(PALETTE, INK)
    xy = d.node_xy
    for j in range(d.n_edges):
        s, t = int(d.edge_source[j]), int(d.edge_target[j])
        color = _status_color(d.edge_status[j], PALETTE, INK)
        lw = 1.8 if d.edge_status[j] == "fail" else 1.0
        if d.edge_styles[j] == "loop":
            x, y = xy[s]
            ax.add_patch(patches.Circle((x + 0.28, y + 0.42), 0.22, fill=False, edgecolor=color, lw=lw,
                                        zorder=1, gid=f"edge:{int(d.edge_ids[j])}"))
            mid = (x + 0.28, y + 0.72)
        else:
            # one curvature sign for every edge: a reversed pair (e.g. 14 / 15) bends to opposite sides
            ax.annotate("", xy=tuple(xy[t]), xytext=tuple(xy[s]), zorder=1,
                        arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "shrinkA": 13, "shrinkB": 13,
                                    "linestyle": (0, (4, 3)) if d.edge_styles[j] == "dashed" else "-",
                                    "connectionstyle": f"arc3,rad={_ARC}"}, gid=f"edge:{int(d.edge_ids[j])}")
            dx, dy = xy[t] - xy[s]
            mid = tuple((xy[s] + xy[t]) / 2.0 + 0.5 * _ARC * np.array([dy, -dx]))   # arc3 Bézier midpoint
        if labels:
            ax.text(mid[0], mid[1], str(int(d.edge_ids[j])), fontsize=6.0, color=INK["muted"], ha="center",
                    va="center", zorder=3, gid=f"label:edge:{int(d.edge_ids[j])}",
                    bbox={"boxstyle": "round,pad=0.12", "fc": INK["surface"], "ec": "none", "alpha": 0.85})
    for i, name in enumerate(d.node_names):
        x, y = xy[i]
        ax.scatter([x], [y], s=380, color=roles[d.node_roles[i]], edgecolors=INK["secondary"], linewidths=0.8,
                   zorder=4, marker="s" if d.node_kinds[i] == "discrete" else "o", gid=f"node:{name}")
        ax.text(x, y - 0.42, name, ha="center", va="top", fontsize=7.0 if labels else 6.0, color=INK["primary"],
                zorder=5, gid=f"label:node:{name}")
    ax.set_xlim(-0.4, 12.8)
    ax.set_ylim(-0.2, 9.1)
    ax.set_aspect("auto")
    ax.axis("off")


def _graph_legend(ax: Any, d: DgGraphData, PALETTE: Sequence[str], INK: Mapping[str, str]) -> None:
    from .._util.compat import require_extra

    lines = require_extra("matplotlib.lines")
    roles = _role_colors(PALETTE, INK)
    present = [r for r in (*DG_ROLE_ORDER, *_INK_ROLES) if r in d.node_roles]
    handles = [lines.Line2D([], [], marker="o", ls="", markersize=8, markerfacecolor=roles[r],
                            markeredgecolor=INK["secondary"], label=r) for r in present]
    handles += [lines.Line2D([], [], color=INK["secondary"], lw=1.0, label="transform / special (solid)"),
                lines.Line2D([], [], color=INK["secondary"], lw=1.0, ls=(0, (4, 3)), label="limit (dashed)"),
                lines.Line2D([], [], color=PALETTE[7], lw=1.8, label="A10 fail"),
                lines.Line2D([], [], color=INK["muted"], lw=1.0, label="not run"),
                lines.Line2D([], [], marker="s", ls="", markersize=7, markerfacecolor=INK["surface"],
                             markeredgecolor=INK["secondary"], label="discrete (square)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=7.0)


def plot_dg_graph(d):
    """Draw the relationship graph on its fixed layout: nodes by Track D role (square = discrete), solid
    transform / special edges, dashed limit edges, self-loop circles for closures, edges in secondary ink when
    they pass A10, red when they fail, muted when not run; edge ids as direct labels. Returns the captioned
    Figure (the caption carries the footer)."""
    _require_data(d, DgGraphData, "dg_graph_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 11.0, 7.2, d.caption)
        ax = main.add_subplot()
        _draw_graph(ax, d, PALETTE, INK)
        _graph_legend(ax, d, PALETTE, INK)
        ax.set_title("Relationships among common distributions (21 nodes, 44 edges; A10 verdicts)", loc="left")
    return fig


def _draw_d5_error(ax: Any, d: DgD5Data, PALETTE: Sequence[str], INK: Mapping[str, str]) -> None:
    ev, od = d.even, ~d.even
    ax.loglog(d.steps[od], np.abs(d.crr_error[od]), ls="", marker=".", ms=3.0, color=PALETTE[0],
              label="CRR |err|, odd n", gid="line:crr_odd")
    ax.loglog(d.steps[ev], np.abs(d.crr_error[ev]), ls="", marker=".", ms=3.0, color=PALETTE[1],
              label="CRR |err|, even n", gid="line:crr_even")
    ax.loglog(d.envelope_N, d.envelope, marker="D", ms=5.0, lw=1.6, color=INK["secondary"],
              label=f"envelope max_[N,2N] |err| (slope {d.envelope_slope:.2f})", gid="line:envelope")
    if d.lr_steps.size:
        ax.loglog(d.lr_steps, np.abs(d.lr_error), lw=1.6, color=PALETTE[2],
                  label=f"Leisen-Reimer |err|, odd n (slope {d.lr_slope:.2f})", gid="line:lr")
    ax.set_xlabel("lattice steps n")
    ax.set_ylabel("|V_tree − V_BS|\n(currency per unit; Q)")


def plot_dg_d5(d):
    """Draw D5: (left) |CRR error| at odd / even n, the envelope and Leisen-Reimer on log-log axes; (middle)
    n·err at odd and even n (the oscillation; even n → a constant at the money); (right) the edge-11 exact
    Kolmogorov distances vs n. Returns the captioned Figure."""
    _require_data(d, DgD5Data, "dg_d5_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 12.0, 4.4, d.caption)
        a1, a2, a3 = main.subplots(1, 3)
        _draw_d5_error(a1, d, PALETTE, INK)
        a1.set_title("D5 · CRR / LR error vs n", loc="left")
        a1.legend(loc="lower left", fontsize=7.0)
        ev, od = d.even, ~d.even
        a2.axhline(0.0, color=INK["baseline"], lw=0.8)
        a2.plot(d.steps[od], d.n_error[od], lw=1.2, color=PALETTE[0], label="odd n", gid="line:nerr_odd")
        a2.plot(d.steps[ev], d.n_error[ev], lw=1.2, color=PALETTE[1], label="even n", gid="line:nerr_even")
        a2.set_xlabel("lattice steps n")
        a2.set_ylabel("n · (V_CRR − V_BS)\n(currency per unit × steps; Q)")
        a2.set_title("odd / even oscillation", loc="left")
        a2.legend(loc="best", fontsize=7.0)
        a3.loglog(d.edge11_n, d.edge11_distance, marker="o", lw=1.6, color=INK["secondary"], gid="line:edge11")
        for x, y in zip(d.edge11_n, d.edge11_distance):
            a3.annotate(f"{y:.4g}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7.0,
                        color=INK["secondary"])
        a3.set_xlabel("Binomial trials n")
        a3.set_ylabel("sup |F_Bin − Φ| (exact; dimensionless)")
        a3.set_title(f"edge 11 · Binomial(n, {d.edge11_p:g}) → Normal", loc="left")
    return fig


def plot_dg_dashboard(d):
    """Draw the Track D dashboard: the graph (cause) across the top, then D1 densities, D2 price difference,
    D3 smiles, the D4 Γ profile and the D5 convergence (effects), each from its component object unchanged.
    Returns the captioned Figure (caption = composition, labels per panel, footer)."""
    _require_data(d, DgDashboardData, "dg_dashboard_data")
    from . import distributions as vd

    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 14.0, 11.0, d.caption)
        top, bottom = main.subfigures(2, 1, height_ratios=[1.15, 1.0])
        g_ax = top.add_subplot()
        _draw_graph(g_ax, d.graph, PALETTE, INK, labels=False)
        g_ax.set_title("cause · the law and its edges (Image 1)", loc="left")
        axes = bottom.subplots(2, 3)
        vd.plot_law_densities(d.density, ax=axes[0, 0])
        axes[0, 0].set_title("D1 · densities (cause)", loc="left", fontsize=9.0)
        axes[0, 0].legend(fontsize=6.0)
        colors = vd._row_colors(d.price_diff.law_names, PALETTE, INK)
        axes[0, 1].axhline(0.0, color=INK["baseline"], lw=0.8)
        for j, row in enumerate(d.price_diff.price_diff):
            axes[0, 1].plot(d.price_diff.strikes, row, color=colors[j], lw=1.4, gid=f"line:dash_diff:{j}")
        axes[0, 1].set_title("D2 · OTM price − BS (effect 1)", loc="left", fontsize=9.0)
        axes[0, 1].set_xlabel("strike K")
        axes[0, 1].set_ylabel("OTM_law − OTM_BS\n(currency per unit; Q-model / Q)")
        vd.plot_law_smiles(d.smile, ax=axes[0, 2])
        axes[0, 2].set_title("D3 · smiles (effect 2)", loc="left", fontsize=9.0)
        axes[0, 2].get_legend().remove()
        gcol = vd._row_colors(d.greeks.law_names, PALETTE, INK)
        for j, row in enumerate(d.greeks.gamma):
            axes[1, 0].plot(d.greeks.S, row, color=gcol[j], lw=1.4, gid=f"line:dash_gamma:{j}")
        axes[1, 0].set_title("D4 · Γ profile (effect 3)", loc="left", fontsize=9.0)
        axes[1, 0].set_xlabel("spot S")
        axes[1, 0].set_ylabel("Γ = ∂²V/∂S²\n(price per spot², raw)")
        _draw_d5_error(axes[1, 1], d.d5, PALETTE, INK)
        axes[1, 1].set_title("D5 · lattice → BS (edge 11)", loc="left", fontsize=9.0)
        axes[1, 1].legend(fontsize=6.0, loc="lower left")
        a = axes[1, 2]
        a.loglog(d.d5.edge11_n, d.d5.edge11_distance, marker="o", lw=1.6, color=INK["secondary"])
        a.set_title("edge 11 · exact distance", loc="left", fontsize=9.0)
        a.set_xlabel("Binomial trials n")
        a.set_ylabel("sup |F_Bin − Φ| (dimensionless)")
        main.suptitle("Track D · cause → effect", x=0.01, ha="left", fontsize=12.0, color=INK["primary"])
    return fig
