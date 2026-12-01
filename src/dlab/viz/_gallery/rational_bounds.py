"""No-arbitrage bounds check of an option chain (M03 gallery chart ``rational_bounds``; tab "variance").

A synthetic European chain on one expiry: calls and puts at ``n_strikes`` strikes evenly spaced on
[k_low, k_high], priced by ``dlab.models.black_scholes.price`` (measure ``Q-model:bs``). Optionally one quote is
corrupted: the call (or put) at ``violation_index`` is set to ``violation_size`` below its Merton (1973) lower
bound. The chain is then run through the library's bounds battery ``dlab.diagnostics.rational_bounds.check_chain``
(European style, flat r and q, model tolerance policy) and through the legacy ladder report
``rational_bounds_report``. The chart shows each ladder inside its model-free rational bounds (measure
``Q-model-free``), with A = S e^{-qT} and B(K) = K e^{-rT} (carry-aware, ERRATA ME-15):

    calls  max(0, A - B(K)) <= C(K) <= A          (Theorem 1 with carry, Eq. 7)
    puts   max(0, B(K) - A) <= P(K) <= B(K)       (Theorem 1 / Section 4, Corollary 1)

Quotes named by any finding of the battery are highlighted, and the battery's check list is shown as passed
or failed (a check fails when it has at least one finding). Pushing one quote below its lower bound also breaks
put-call parity (B16) and usually the convexity / slope checks of its neighbours; every such finding names the
corrupted strike among its legs.

Sources: SPEC_MERTON_1973 §1.4, §5, §6.2; Merton (1973) Theorem 1, Eq. 7, Corollary 1, Theorem 12;
ERRATA ME-11, ME-15; docs/milestones/M03_visualization-complete/PLAN.md (chart 19, coverage of
``diagnostics``); docs/conventions.md §4.

Limitations: one expiry, European style, flat rate and yield, no bid / ask bands (model tolerance floor
1e-10 S); only one quote is corrupted at a time and only downward (a lower-bound breach). The corrupted quote is
set to ``lower bound - violation_size``, so any size > 0 moves it from its Black-Scholes value to below the bound
(the change at 0 is discontinuous by design). Where the lower bound is 0 (out-of-the-money strikes) the quote
goes negative and the battery reports it as ``B1.nonneg`` rather than ``B3.*_lower``. The quote arrays keep
the ``Q-model:bs`` label although the one corrupted entry is no longer a model price.
"""
from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlRationalBoundsData", "gl_rational_bounds_data", "plot_gl_rational_bounds"]

_CUR = "currency per share"
_UNITS = MappingProxyType({
    "strikes": _CUR, "calls": _CUR, "puts": _CUR, "call_lower": _CUR, "call_upper": _CUR,
    "put_lower": _CUR, "put_upper": _CUR, "call_flagged": "boolean mask over strikes",
    "put_flagged": "boolean mask over strikes", "S": _CUR, "T": "years (ACT/365F)",
    "r": "decimal per year, continuous", "q": "decimal per year, continuous", "sigma": "decimal per sqrt(year)",
    "violation_size": _CUR + " below the lower bound", "violation_index": "index into strikes",
    "n_findings": "count of findings", "n_strikes": "count of strikes",
    "passed": "boolean (True when the battery has no findings)",
})
_MEASURES = MappingProxyType({
    "calls": "Q-model:bs", "puts": "Q-model:bs", "call_lower": "Q-model-free", "call_upper": "Q-model-free",
    "put_lower": "Q-model-free", "put_upper": "Q-model-free", "call_flagged": "Q-model-free",
    "put_flagged": "Q-model-free",
})


def _plt():
    from dlab._util.compat import require_extra
    return require_extra("matplotlib.pyplot")


@dataclass(frozen=True, kw_only=True, eq=False)
class GlRationalBoundsData:
    """A call / put chain, its Merton (1973) bounds, and the bounds battery's verdict per check and per quote."""

    strikes: np.ndarray
    calls: np.ndarray
    puts: np.ndarray
    call_lower: np.ndarray
    call_upper: np.ndarray
    put_lower: np.ndarray
    put_upper: np.ndarray
    call_flagged: np.ndarray
    put_flagged: np.ndarray
    checks_run: tuple[str, ...]
    checks_passed: tuple[str, ...]
    checks_failed: tuple[str, ...]
    checks_skipped: tuple[str, ...]
    findings: tuple[str, ...]
    passed: bool
    n_findings: int
    S: float
    T: float
    r: float
    q: float
    sigma: float
    violation_size: float
    violation_index: int
    violation_right: str
    n_strikes: int
    caption: str
    measures: Mapping[str, Any] = field(default_factory=lambda: _MEASURES)
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("strikes", "calls", "puts", "call_lower", "call_upper", "put_lower", "put_upper"),
              ("S", "T", "r", "q", "sigma", "violation_size"), ("violation_index", "n_findings", "n_strikes"))
        for name in ("call_flagged", "put_flagged"):
            a = np.array(getattr(self, name), dtype=bool)
            a.setflags(write=False)
            object.__setattr__(self, name, a)


def _finite(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite number, got {x!r}")
    return float(x)


def gl_rational_bounds_data(*, S: float = 100.0, T: float = 0.5, r: float = 0.03, q: float = 0.01,
                            sigma: float = 0.2, k_low: float = 70.0, k_high: float = 130.0, n_strikes: int = 13,
                            violation_size: float = 0.5, violation_index: int = 2,
                            violation_right: str = "call") -> GlRationalBoundsData:
    """Black-Scholes chain, optionally with one quote ``violation_size`` below its lower bound, checked by
    ``check_chain`` against the Merton (1973) rational bounds. ``violation_size = 0`` gives the clean chain."""
    from dlab.diagnostics.rational_bounds import check_chain, rational_bounds_report
    from dlab.models import black_scholes

    S, T, r, q, sigma = (_finite(v, n) for v, n in ((S, "S"), (T, "T"), (r, "r"), (q, "q"), (sigma, "sigma")))
    k_low, k_high = _finite(k_low, "k_low"), _finite(k_high, "k_high")
    violation_size = _finite(violation_size, "violation_size")
    if S <= 0.0 or T <= 0.0 or sigma <= 0.0:
        raise ValueError(f"S, T and sigma must be > 0, got S={S!r}, T={T!r}, sigma={sigma!r}")
    if not 0.0 < k_low < k_high:
        raise ValueError(f"need 0 < k_low < k_high, got k_low={k_low!r}, k_high={k_high!r}")
    if isinstance(n_strikes, bool) or not isinstance(n_strikes, (int, np.integer)) or n_strikes < 3:
        raise ValueError(f"n_strikes must be an int >= 3, got {n_strikes!r}")
    if isinstance(violation_index, bool) or not isinstance(violation_index, (int, np.integer)) \
            or not 0 <= violation_index < n_strikes:
        raise ValueError(f"violation_index must be an int in [0, n_strikes), got {violation_index!r}")
    if violation_size < 0.0:
        raise ValueError(f"violation_size must be >= 0, got {violation_size!r}")
    if violation_right not in ("call", "put"):
        raise ValueError(f"violation_right must be 'call' or 'put', got {violation_right!r}")
    n, i = int(n_strikes), int(violation_index)

    K = np.linspace(k_low, k_high, n)
    A, B = S * math.exp(-q * T), K * math.exp(-r * T)
    call_lower, call_upper = np.maximum(A - B, 0.0), np.full(n, A)
    put_lower, put_upper = np.maximum(B - A, 0.0), B
    calls = np.asarray(black_scholes.price(S, K, T, r, sigma, q, "call").price, dtype=float).copy()
    puts = np.asarray(black_scholes.price(S, K, T, r, sigma, q, "put").price, dtype=float).copy()
    if violation_size > 0.0:
        if violation_right == "call":
            calls[i] = call_lower[i] - violation_size
        else:
            puts[i] = put_lower[i] - violation_size

    rep = check_chain(S, K, T, calls, puts, r=r, q=q, style="european", measure="Q-model:bs")
    legacy = rational_bounds_report(K, calls, puts, S=S, T=T, r=r, q=q)

    failed = tuple(dict.fromkeys(f.check_id for f in rep.findings))
    passed_ids = tuple(c for c in rep.checks_run if c not in failed)
    flagged = np.zeros(n, dtype=bool)
    for f in rep.findings:
        flagged[list(f.strike_indices)] = True
    # A finding's legs are strikes; attribute them to the ladder(s) the check reads.
    call_flag, put_flag = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for f in rep.findings:
        idx = list(f.strike_indices)
        if ".call" in f.check_id or f.check_id == "B16.parity":
            call_flag[idx] = True
        if ".put" in f.check_id or f.check_id == "B16.parity":
            put_flag[idx] = True
        if not (".call" in f.check_id or ".put" in f.check_id or f.check_id == "B16.parity"):
            # ladder-agnostic checks (B1.nonneg): mark the ladder whose quote is negative, else both
            neg_c, neg_p = calls[idx] < 0.0, puts[idx] < 0.0
            if f.check_id == "B1.nonneg" and (neg_c.any() or neg_p.any()):
                call_flag[np.asarray(idx)[neg_c]] = True
                put_flag[np.asarray(idx)[neg_p]] = True
            else:
                call_flag[idx] = put_flag[idx] = True
    findings = tuple(f"{f.check_id} at K={', '.join(f'{K[j]:g}' for j in f.strike_indices)}: "
                     f"{f.magnitude:.4g} {f.unit} > tol {f.tol_used:.2g} ({f.severity})" for f in rep.findings)
    verdict = "passes every check" if rep.passed else f"fails {len(failed)} of {len(rep.checks_run)} checks"
    inj = (f"{violation_right} at K={K[i]:g} set {violation_size:g} below its lower bound"
           if violation_size > 0.0 else "no quote corrupted")
    return GlRationalBoundsData(
        strikes=K, calls=calls, puts=puts, call_lower=call_lower, call_upper=call_upper, put_lower=put_lower,
        put_upper=put_upper, call_flagged=call_flag, put_flagged=put_flag, checks_run=tuple(rep.checks_run),
        checks_passed=passed_ids,
        checks_failed=failed, checks_skipped=tuple(c for c, _ in rep.checks_skipped), findings=findings,
        passed=rep.passed, n_findings=len(rep.findings), S=S, T=T, r=r, q=q, sigma=sigma,
        violation_size=violation_size, violation_index=i, violation_right=violation_right, n_strikes=n,
        caption=(f"Black-Scholes chain (Q-model:bs) S {S:g}, T {T:g} y, r {r:g}, q {q:g}, sigma {sigma:g}; {inj}. "
                 f"Merton (1973) bounds are model-free (A = S e^-qT, B = K e^-rT). Battery: {verdict}; "
                 f"legacy ladder report: {'passed' if legacy['passed'] else 'failed'}."),
        diagnostics={"n_errors": rep.n_errors, "n_warnings": rep.n_warnings,
                     "strikes_flagged": [int(j) for j in np.flatnonzero(flagged)],
                     "legacy_checks_run": list(legacy["checks_run"]),
                     "legacy_violations": list(legacy["violations"]),
                     "report_measure": rep.measure, "policy_mode": rep.policy.mode})


def plot_gl_rational_bounds(d: GlRationalBoundsData):
    plt = _plt()
    fig = plt.figure(figsize=(11.0, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=(1.0, 1.0, 0.85))
    K = d.strikes
    for col, (name, V, lo, hi, flag, c) in enumerate((
            ("Calls", d.calls, d.call_lower, d.call_upper, d.call_flagged, "#4c72b0"),
            ("Puts", d.puts, d.put_lower, d.put_upper, d.put_flagged, "#55a868"))):
        ax = fig.add_subplot(gs[0, col])
        ax.fill_between(K, lo, hi, color="#cccccc", alpha=0.4, label="rational bounds (model-free)")
        ax.plot(K, lo, color="#333333", lw=1, label="lower bound")
        ax.plot(K, hi, color="#333333", lw=1, ls="--", label="upper bound")
        ax.plot(K[~flag], V[~flag], "o", color=c, ms=4, label="quote (Q-model:bs)")
        if flag.any():
            ax.plot(K[flag], V[flag], "x", color="#c44e52", ms=9, mew=2, label="flagged by a check")
        out = (V < lo - 1e-10 * d.S) | (V > hi + 1e-10 * d.S)
        if out.any():
            ax.plot(K[out], V[out], "o", mfc="none", mec="#000000", ms=13, mew=1.5, label="outside its bounds")
        ax.set_xlabel("strike K (currency per share)")
        ax.set_ylabel(f"{name[:-1].lower()} price (currency per share)")
        ax.set_title(f"{name} inside Merton (1973) bounds", fontsize=10)
        ax.legend(fontsize=7, loc="center right" if name == "Calls" else "upper left")
    ax = fig.add_subplot(gs[0, 2])
    rows = [(c, c not in d.checks_failed) for c in d.checks_run]
    y = np.arange(len(rows))
    ax.barh(y, np.ones(len(rows)), color=["#55a868" if ok else "#c44e52" for _, ok in rows])
    ax.set_yticks(y, [c for c, _ in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.set_xlabel("pass (green) / fail (red), unitless")
    ax.set_ylabel("check id (CHECK_IDS)")
    ax.set_title(f"Bounds battery: {len(d.checks_failed)} of {len(rows)} failed", fontsize=10)
    fig.text(0.01, 0.01, textwrap.fill(d.caption, 190), fontsize=7, va="bottom")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig
