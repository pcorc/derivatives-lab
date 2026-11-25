"""Bias closed loop: lognormal RFSV (fOU on log sigma), steps_per_day=24, daily proxies; plus RV-noise bias.

Reference parameters (spec 3.10): H=.14, nu=.3, m=X0=-5, alpha=5e-4 per day; T=3500 days.
Proxies: point (one step per day), 8h window (last 8 of 24 steps), full day (24 steps); each RV_d is the
mean of sigma^2 over the window's step values. log sigma_hat = 1/2 log RV_d. Estimator: offset-averaged
m(2,D), OLS on D=1..30 and on D=1..100.  Noise: RV_d * chi2_M/M (M=78) applied to the 8h-window proxy.
"""
import sys, time
import numpy as np
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import fou_paths, fit_H  # noqa: E402

H, nu, mlev, alpha = 0.14, 0.3, -5.0, 5e-4
T, spd, n_seeds = 3500, 24, 20
res = {k: [] for k in ("point", "w8", "day", "w8_noise78", "day_noise78")}
t0 = time.time()
for s in range(n_seeds):
    rng = np.random.default_rng(7000 + s)
    X = fou_paths(T, H, nu, mlev, alpha, mlev, rng, steps_per_day=spd)[0][1:]   # T*spd values
    v = np.exp(2 * X).reshape(T, spd)
    prox = {"point": v[:, -1], "w8": v[:, -8:].mean(1), "day": v.mean(1)}
    nrng = np.random.default_rng(90000 + s)
    prox["w8_noise78"] = prox["w8"] * nrng.chisquare(78, T) / 78
    prox["day_noise78"] = prox["day"] * nrng.chisquare(78, T) / 78
    for k, rv in prox.items():
        ls = 0.5 * np.log(rv)
        h30, n30 = fit_H(ls, range(1, 31))
        h100, n100 = fit_H(ls, range(1, 101))
        res[k].append((h30, n30, h100, n100))
print(f"elapsed {time.time()-t0:.1f}s; {n_seeds} seeds, T={T}, steps_per_day={spd}")
for k, v in res.items():
    a = np.array(v)
    m = a.mean(0); se = a.std(0, ddof=1) / np.sqrt(len(a))
    print(f"{k:12s}: H bias 1..30 {m[0]-H:+.4f} (SE {se[0]:.4f}, sd {a[:,0].std(ddof=1):.4f}); nu_hat 1..30 {m[1]:.4f}; "
          f"H bias 1..100 {m[2]-H:+.4f} (SE {se[2]:.4f}); nu_hat 1..100 {m[3]:.4f}")
