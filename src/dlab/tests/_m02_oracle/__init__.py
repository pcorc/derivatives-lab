"""Independent reference implementations for the M02 statistics layer (``dlab.analytics``).

Plain Python loops and the standard library (``statistics``, ``math``), plus scipy distributions for closed
forms. Never imports dlab. Each function follows docs/conventions.md section 14 literally and is checked
against hand-computed numbers in ``test_oracle_self_check.py``.
"""
from __future__ import annotations

import math
import statistics

from scipy import integrate, stats


def wealth(returns):
    w, out = 1.0, []
    for r in returns:
        w *= 1.0 + r
        out.append(w)
    return out


def drawdowns(returns):
    peak, out = 1.0, []
    for w in wealth(returns):
        peak = max(peak, w)
        out.append(1.0 - w / peak)
    return out


def max_drawdown(returns):
    return max(drawdowns(returns))


def longest_underwater(dd):
    best = run = 0
    for d in dd:
        run = run + 1 if d > 0 else 0
        best = max(best, run)
    return best


def sharpe(returns, rf, periods_per_year):
    return math.sqrt(periods_per_year) * (statistics.fmean(returns) - rf) / statistics.stdev(returns)


def sortino(returns, target, periods_per_year):
    dd = math.sqrt(sum(min(r - target, 0.0) ** 2 for r in returns) / len(returns))
    return math.sqrt(periods_per_year) * (statistics.fmean(returns) - target) / dd


def cagr(returns, periods_per_year):
    return wealth(returns)[-1] ** (periods_per_year / len(returns)) - 1.0


def pnl_drawdown(pnl):
    c = peak = 0.0
    worst = 0.0
    for x in pnl:
        c += x
        peak = max(peak, c)
        worst = max(worst, peak - c)
    return worst


def turnover_two_way(rows):
    per = [sum(abs(a - b) for a, b in zip(rows[t], rows[t - 1])) for t in range(1, len(rows))]
    return sum(per) / len(per)


def normal_var_es(mu, sigma, alpha):
    z = stats.norm.ppf(alpha)
    return -(mu + sigma * z), -mu + sigma * stats.norm.pdf(z) / alpha


def cornish_fisher_z(z, s, k):
    return z + (z * z - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s * s / 36


def cornish_fisher_var_es(mu, sigma, s, k, alpha):
    q = lambda u: mu + sigma * cornish_fisher_z(stats.norm.ppf(u), s, k)  # noqa: E731
    var = -q(alpha)
    tail, _ = integrate.quad(q, 0.0, alpha, limit=200, points=[alpha * 1e-6, alpha * 1e-3])
    return var, -tail / alpha


def student_t_var_es(nu, alpha):
    """Closed-form VaR / ES (losses positive) of a standard Student-t P&L."""
    t = stats.t.ppf(alpha, nu)
    es = (nu + t * t) / (nu - 1) * stats.t.pdf(t, nu) / alpha
    return -t, es
