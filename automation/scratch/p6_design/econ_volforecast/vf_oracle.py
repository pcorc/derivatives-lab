"""Independent numpy/scipy oracle for ARCH(1) / GARCH(1,1) / GJR(1,1) / EWMA / GARCH(p,q) QMLE.
Conventions written to match the arch package (K. Sheppard) so a later [stats] oracle test can compare:
  * backcast bc = sum_{i<tau} w_i eps_{i+1}^2, w_i = 0.94^i / sum, tau = min(75, n)
  * pre-sample eps^2 = sigma^2 = bc; pre-sample eps^2 1(eps<0) = bc/2
  * GARCH(p,q) in the arch convention: p = number of ARCH (eps^2) lags, q = number of GARCH (sigma^2) lags
Nothing here imports dlab."""
from __future__ import annotations

import numpy as np
from scipy import optimize, signal
from scipy.special import gammaln

LN2PI = np.log(2.0 * np.pi)


def backcast(eps):
    eps = np.asarray(eps, float)
    tau = min(75, eps.size)
    w = 0.94 ** np.arange(tau)
    w = w / w.sum()
    return float(np.sum(eps[:tau] ** 2 * w))


# ----------------------------------------------------------------------- recursions
def filter_garch11(eps, omega, alpha, beta, bc=None):
    eps = np.asarray(eps, float)
    bc = backcast(eps) if bc is None else bc
    e2lag = np.concatenate([[bc], eps[:-1] ** 2])
    x = omega + alpha * e2lag
    s2, _ = signal.lfilter([1.0], [1.0, -beta], x, zi=[beta * bc])
    return s2


def filter_gjr11(eps, omega, alpha, gamma, beta, bc=None):
    eps = np.asarray(eps, float)
    bc = backcast(eps) if bc is None else bc
    e2lag = np.concatenate([[bc], eps[:-1] ** 2])
    neg = np.concatenate([[0.5 * bc], (eps[:-1] ** 2) * (eps[:-1] < 0)])
    x = omega + alpha * e2lag + gamma * neg
    s2, _ = signal.lfilter([1.0], [1.0, -beta], x, zi=[beta * bc])
    return s2


def filter_ewma(eps, lam, bc=None):
    return filter_garch11(eps, 0.0, 1.0 - lam, lam, bc)


def filter_garch_pq(eps, omega, alphas, betas, bc=None):
    """Loop reference (any p, q), arch convention."""
    eps = np.asarray(eps, float)
    bc = backcast(eps) if bc is None else bc
    n = eps.size
    s2 = np.empty(n)
    e2 = eps ** 2
    for t in range(n):
        v = omega
        for j, a in enumerate(alphas):
            v += a * (bc if t - 1 - j < 0 else e2[t - 1 - j])
        for j, b in enumerate(betas):
            v += b * (bc if t - 1 - j < 0 else s2[t - 1 - j])
        s2[t] = v
    return s2


def filter_gjr_loop(eps, omega, alpha, gamma, beta, bc=None):
    eps = np.asarray(eps, float)
    bc = backcast(eps) if bc is None else bc
    s2 = np.empty(eps.size)
    for t in range(eps.size):
        if t == 0:
            s2[t] = omega + alpha * bc + gamma * 0.5 * bc + beta * bc
        else:
            e = eps[t - 1]
            s2[t] = omega + (alpha + gamma * (e < 0)) * e * e + beta * s2[t - 1]
    return s2


# ----------------------------------------------------------------------- likelihoods
def ll_normal_terms(eps, s2):
    return -0.5 * (LN2PI + np.log(s2) + eps ** 2 / s2)


def ll_t_terms(eps, s2, nu):
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
            - 0.5 * np.log(s2) - (nu + 1) / 2 * np.log1p(eps ** 2 / (s2 * (nu - 2))))


# ----------------------------------------------------------------------- model table
class Spec:
    def __init__(self, model, dist="normal", mean="zero", p=1, q=1):
        self.model, self.dist, self.mean, self.p, self.q = model, dist, mean, p, q

    def names(self):
        nm = ["mu"] if self.mean == "constant" else []
        if self.model == "garch11":
            nm += ["omega", "alpha", "beta"]
        elif self.model == "arch1":
            nm += ["omega", "alpha"]
        elif self.model == "gjr11":
            nm += ["omega", "alpha", "gamma", "beta"]
        elif self.model == "garchpq":
            nm += ["omega"] + [f"alpha{i+1}" for i in range(self.p)] + [f"beta{j+1}" for j in range(self.q)]
        if self.dist == "t":
            nm += ["nu"]
        return nm

    def unpack(self, th):
        d = dict(zip(self.names(), th))
        return d

    def sigma2(self, eps, d):
        m = self.model
        if m == "garch11":
            return filter_garch11(eps, d["omega"], d["alpha"], d["beta"])
        if m == "arch1":
            return filter_garch11(eps, d["omega"], d["alpha"], 0.0)
        if m == "gjr11":
            return filter_gjr11(eps, d["omega"], d["alpha"], d["gamma"], d["beta"])
        if m == "garchpq":
            al = [d[f"alpha{i+1}"] for i in range(self.p)]
            be = [d[f"beta{j+1}"] for j in range(self.q)]
            if self.q <= 1 and self.p <= 1:
                return filter_garch11(eps, d["omega"], al[0] if al else 0.0, be[0] if be else 0.0)
            return filter_garch_pq(eps, d["omega"], al, be)
        raise ValueError(m)

    def loglik_terms(self, r, th):
        d = self.unpack(th)
        eps = r - d["mu"] if self.mean == "constant" else r
        s2 = self.sigma2(eps, d)
        if self.dist == "normal":
            return ll_normal_terms(eps, s2)
        return ll_t_terms(eps, s2, d["nu"])

    def persistence(self, d, kappa_minus=0.5):
        if self.model == "garch11":
            return d["alpha"] + d["beta"]
        if self.model == "arch1":
            return d["alpha"]
        if self.model == "gjr11":
            return d["alpha"] + kappa_minus * d["gamma"] + d["beta"]
        if self.model == "garchpq":
            return sum(d[f"alpha{i+1}"] for i in range(self.p)) + sum(d[f"beta{j+1}"] for j in range(self.q))


def fit(r, spec: Spec, *, starts=None, scale=True):
    """QMLE by SLSQP in the natural parameterization on standardized data x = r / s (s = RMS of the
    demeaned data); omega is mapped back by s^2 and mu by s. Returns dict."""
    r = np.asarray(r, float)
    n = r.size
    s = float(np.sqrt(np.mean((r - (r.mean() if spec.mean == "constant" else 0.0)) ** 2))) if scale else 1.0
    x = r / s
    names = spec.names()

    def nll(th):
        v = spec.loglik_terms(x, th)
        if not np.all(np.isfinite(v)):
            return 1e10
        return -np.sum(v)

    bounds, cons = [], []
    for nm in names:
        if nm == "mu":
            bounds.append((-10, 10))
        elif nm == "omega":
            bounds.append((1e-10, 10.0))
        elif nm == "nu":
            bounds.append((2.05, 500.0))
        elif nm == "gamma":
            bounds.append((-1.0, 2.0))
        else:
            bounds.append((0.0, 1.0))
    iw = names.index("omega")

    def pers(th):
        d = dict(zip(names, th))
        return spec.persistence(d)

    cons.append({"type": "ineq", "fun": lambda th: 1.0 - 1e-6 - pers(th)})
    if spec.model == "gjr11":
        ia, ig = names.index("alpha"), names.index("gamma")
        cons.append({"type": "ineq", "fun": lambda th: th[ia] + th[ig]})
    if starts is None:
        starts = []
        for a, b in ((0.05, 0.90), (0.10, 0.85), (0.03, 0.95), (0.2, 0.7)):
            th = []
            for nm in names:
                if nm == "mu":
                    th.append(np.mean(x))
                elif nm == "omega":
                    pe = a + (b if spec.model not in ("arch1",) else 0.0)
                    if spec.model == "garchpq":
                        pe = min(0.99, a * spec.p + (b * spec.q if spec.q else 0.0))
                    th.append(max(1e-4, 1.0 - min(pe, 0.99)))
                elif nm.startswith("alpha"):
                    th.append(a / max(1, spec.p) if spec.model == "garchpq" else a)
                elif nm.startswith("beta"):
                    th.append(b / max(1, spec.q) if spec.model == "garchpq" else b)
                elif nm == "gamma":
                    th.append(0.05)
                elif nm == "nu":
                    th.append(8.0)
            starts.append(np.array(th))
    best = None
    for th0 in starts:
        res = optimize.minimize(nll, th0, method="SLSQP", bounds=bounds, constraints=cons,
                                options={"ftol": 1e-12, "maxiter": 1000})
        if best is None or res.fun < best.fun:
            best = res
    th = best.x.copy()
    th_nat = th.copy()
    th_nat[iw] *= s * s
    if spec.mean == "constant":
        th_nat[names.index("mu")] *= s
    ll = float(np.sum(spec.loglik_terms(r, th_nat)))
    k = len(names)
    return dict(params=dict(zip(names, th_nat)), theta=th_nat, loglik=ll, scale=s, converged=bool(best.success),
                aic=-2 * ll + 2 * k, bic=-2 * ll + k * np.log(n), k=k, n=n, theta_scaled=th, msg=best.message)


def num_hessian(f, th, rel=1e-4):
    th = np.asarray(th, float)
    k = th.size
    h = rel * np.maximum(np.abs(th), 1e-3)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ei[i] = h[i]
            ej = np.zeros(k); ej[j] = h[j]
            v = (f(th + ei + ej) - f(th + ei - ej) - f(th - ei + ej) + f(th - ei - ej)) / (4 * h[i] * h[j])
            H[i, j] = H[j, i] = v
    return H


def num_scores(fterms, th, rel=1e-5):
    th = np.asarray(th, float)
    k = th.size
    h = rel * np.maximum(np.abs(th), 1e-3)
    cols = []
    for i in range(k):
        e = np.zeros(k); e[i] = h[i]
        cols.append((fterms(th + e) - fterms(th - e)) / (2 * h[i]))
    return np.column_stack(cols)


def standard_errors(r, spec, fitres):
    """Non-robust (inverse observed information) and Bollerslev-Wooldridge sandwich SEs, computed
    on the scaled problem and mapped back (omega by s^2, mu by s)."""
    s = fitres["scale"]
    x = np.asarray(r, float) / s
    th = fitres["theta_scaled"]
    f = lambda t: np.sum(spec.loglik_terms(x, t))
    H = num_hessian(f, th)
    Hi = np.linalg.inv(-H)
    G = num_scores(lambda t: spec.loglik_terms(x, t), th)
    J = G.T @ G
    Vr = Hi @ J @ Hi
    names = spec.names()
    D = np.ones(len(names))
    D[names.index("omega")] = s * s
    if "mu" in names:
        D[names.index("mu")] = s
    se_nr = np.sqrt(np.diag(Hi)) * D
    se_r = np.sqrt(np.diag(Vr)) * D
    return dict(zip(names, se_nr)), dict(zip(names, se_r))


# ----------------------------------------------------------------------- simulation
def simulate_garch11(omega, alpha, beta, n, rng, burn=500, z=None):
    tot = n + burn
    z = rng.standard_normal(tot) if z is None else z
    s2 = np.empty(tot)
    eps = np.empty(tot)
    s2[0] = omega / (1 - alpha - beta)
    eps[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, tot):
        s2[t] = omega + alpha * eps[t - 1] ** 2 + beta * s2[t - 1]
        eps[t] = np.sqrt(s2[t]) * z[t]
    return eps[burn:], s2[burn:]


def std_t(rng, nu, size):
    return rng.standard_t(nu, size) * np.sqrt((nu - 2) / nu)
