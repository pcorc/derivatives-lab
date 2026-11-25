"""Simulated horse race (spec 8 Phase 3 acceptance; ERRATA RV-11, RV-16): P ratios of RFSV / AR5 / AR10 / HAR.

Data per seed (H=.14, nu=.3, m=X0=-5, alpha=5e-4, N=3500 days):
  'point' : s_t = log sigma_t^2 sampled once a day (steps_per_day=1)
  'avg8'  : s_t = log( mean of sigma^2 over 8 intraday steps )  (steps_per_day=8, full-day average)
Models (rolling origin, 500-day window, training targets <= origin; no look-ahead except ybar):
  RFSV left-bucket kernel, K=1000, renormalized under short history; H = true H, and whole-sample H_hat
  AR(p) direct OLS (p lags incl. today), AR(p) iterated Yule-Walker (Levinson on window), HAR paper-literal (OLS)
P = sum_{k=500..N-D} (y_{k+D}-yhat)^2 / sum (y_{k+D}-ybar)^2, ybar the whole-period mean.
"""
import sys, time
import numpy as np
from scipy import linalg
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import fou_paths, kernel_left, fit_H, cH  # noqa: E402

W0 = 500
HOR = (1, 5, 20)


def feats_ar(y, p):
    N = y.size
    F = np.full((N, p + 1), np.nan)
    F[:, 0] = 1.0
    for i in range(p):
        F[i:, i + 1] = y[: N - i]
    return F


def feats_har(y, conv="paper"):
    n5, n20 = (6, 21) if conv == "paper" else (5, 22)
    N = y.size
    cs = np.concatenate([[0.0], np.cumsum(y)])
    F = np.full((N, 4), np.nan)
    F[:, 0] = 1.0
    F[:, 1] = y
    t = np.arange(N)
    ok5 = t >= n5 - 1
    F[ok5, 2] = (cs[t[ok5] + 1] - cs[t[ok5] + 1 - n5]) / n5
    ok20 = t >= n20 - 1
    F[ok20, 3] = (cs[t[ok20] + 1] - cs[t[ok20] + 1 - n20]) / n20
    return F


def rolling_direct(y, F, D, lag_need):
    """At origin k: OLS of y_{t+D} on F_t for t in [k-W0+1+lag_need, k-D]; forecast F_k b."""
    N = y.size
    pred = np.full(N, np.nan)
    for k in range(W0 - 1, N - D):
        lo = k - W0 + 1 + lag_need
        hi = k - D
        X = F[lo: hi + 1]
        Y = y[lo + D: hi + D + 1]
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        pred[k + D] = F[k] @ b
    return pred


def rolling_yw(y, p, D):
    N = y.size
    pred = np.full(N, np.nan)
    for k in range(W0 - 1, N - D):
        w = y[k - W0 + 1: k + 1]
        mu = w.mean()
        z = w - mu
        r = np.array([z[: W0 - j] @ z[j:] for j in range(p + 1)]) / W0
        phi = linalg.solve_toeplitz(r[:p], r[1: p + 1])
        hist = list(z[-p:][::-1])  # most recent first
        for _ in range(D):
            nxt = float(np.dot(phi, hist[:p]))
            hist.insert(0, nxt)
        pred[k + D] = mu + hist[0]
    return pred


def rfsv_pred(s, H, D, K=1000):
    w = kernel_left(H, D, K)          # normalized to 1 over K lags
    conv = np.convolve(s, w)[: s.size]  # conv[k] = sum_{j<=min(k,K-1)} w_j s_{k-j}
    cw = np.cumsum(w)
    k = np.arange(s.size)
    norm = cw[np.minimum(k, K - 1)]
    out = np.full(s.size, np.nan)
    out[D:] = (conv / norm)[: s.size - D]
    return out


def p_ratio(y, pred, D):
    N = y.size
    idx = np.arange(W0 - 1 + D, N)      # targets k+D for origins k = W0-1..N-1-D
    ybar = y.mean()
    e = y[idx] - pred[idx]
    return np.sum(e ** 2) / np.sum((y[idx] - ybar) ** 2)


H, nu, mlev, alpha, N = 0.14, 0.3, -5.0, 5e-4, 3500
n_seeds = 8
t0 = time.time()
summary = {}
for kind, spd in (("point", 1), ("avg8", 8)):
    wins = {D: {"rfsv_best": 0, "har_lt_ar": 0, "rfsv_worst": 0} for D in HOR}
    rows = []
    for sd in range(n_seeds):
        rng = np.random.default_rng(31000 + sd)
        X = fou_paths(N, H, nu, mlev, alpha, mlev, rng, steps_per_day=spd)[0][1:]
        v = np.exp(2 * X).reshape(N, spd).mean(1)
        s = np.log(v)
        Hhat, nuhat = fit_H(0.5 * s)
        row = {"Hhat": Hhat, "nuhat": nuhat}
        for D in HOR:
            preds = {
                "RFSV(H)": rfsv_pred(s, H, D),
                "RFSV(Hhat)": rfsv_pred(s, Hhat, D),
                "AR5": rolling_direct(s, feats_ar(s, 5), D, 4),
                "AR10": rolling_direct(s, feats_ar(s, 10), D, 9),
                "AR5yw": rolling_yw(s, 5, D),
                "AR10yw": rolling_yw(s, 10, D),
                "HAR": rolling_direct(s, feats_har(s), D, 20),
            }
            P = {m: p_ratio(s, pr, D) for m, pr in preds.items()}
            row[D] = P
            ar = min(P["AR5"], P["AR10"], P["AR5yw"], P["AR10yw"])
            r = P["RFSV(Hhat)"]
            if r < min(ar, P["HAR"]):
                wins[D]["rfsv_best"] += 1
            if P["HAR"] < ar:
                wins[D]["har_lt_ar"] += 1
            if r > max(ar, P["HAR"]):
                wins[D]["rfsv_worst"] += 1
        rows.append(row)
        print(f"[{kind}] seed {sd}: Hhat={Hhat:.4f} nuhat={nuhat:.4f} " +
              " | ".join(f"D={D}: " + " ".join(f"{m}={row[D][m]:.3f}" for m in row[D]) for D in HOR), flush=True)
    print(f"[{kind}] tallies over {n_seeds} seeds (RFSV with whole-sample Hhat; AR = best of 4 AR variants): {wins}")
    for D in HOR:
        mean = {m: np.mean([r[D][m] for r in rows]) for m in rows[0][D]}
        print(f"[{kind}] D={D} mean P: " + " ".join(f"{m}={v:.4f}" for m, v in mean.items()))
print(f"elapsed {time.time()-t0:.1f}s")
