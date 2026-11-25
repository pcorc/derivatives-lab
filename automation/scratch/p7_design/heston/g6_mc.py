"""G6: Heston full-truncation Euler MC - SE ladder (plain, S_T control variate, conditional/mixing) and step bias.
Reference price from the independent CF pricer.
"""
import math
import numpy as np
from hlib import heston_call_gl, bs_call

S0, K, T, r, q = 100.0, 100.0, 1.0, 0.03, 0.0
SETS = {
    "Feller-boundary k2 th.04 xi.4 rho-.7 v0.04": dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04),
    "Feller-violated k1 th.04 xi.8 rho-.7 v0.04": dict(kappa=1.0, theta=0.04, xi=0.8, rho=-0.7, v0=0.04),
}


def sim(p, n_paths, n_steps, seed):
    rng = np.random.default_rng(seed)
    kap, th, xi, rho, v0 = p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"]
    dt = T / n_steps; sq = math.sqrt(dt)
    x = np.full(n_paths, math.log(S0)); v = np.full(n_paths, v0)
    iv = np.zeros(n_paths); iw2 = np.zeros(n_paths)
    for _ in range(n_steps):
        vp = np.maximum(v, 0.0)
        z1 = rng.standard_normal(n_paths); zp = rng.standard_normal(n_paths)
        z2 = rho * z1 + math.sqrt(1 - rho * rho) * zp
        x += (r - q - 0.5 * vp) * dt + np.sqrt(vp) * sq * z1
        v += kap * (th - vp) * dt + xi * np.sqrt(vp) * sq * z2
        iv += vp * dt
        iw2 += np.sqrt(vp) * sq * z2
    return np.exp(x), iv, iw2


for name, p in SETS.items():
    ref = float(heston_call_gl(S0, np.array([K]), T, r, q, **p)[0])
    print(f"\n{name}: CF reference {ref:.10f}")
    n = 50_000
    ST, IV, IW2 = sim(p, n, 64, seed=7)
    disc = math.exp(-r * T)
    pay = disc * np.maximum(ST - K, 0.0)
    se_plain = pay.std(ddof=1) / math.sqrt(n)
    # control variate: discounted S_T, E = S0 e^{-qT}
    cv = disc * ST
    b = np.cov(pay, cv)[0, 1] / cv.var(ddof=1)
    adj = pay - b * (cv - S0 * math.exp(-q * T))
    se_cv = adj.std(ddof=1) / math.sqrt(n)
    # conditional (mixing): ln S_T | v ~ N(ln S0 + (r-q)T - IV/2 + rho*IW2, (1 - rho^2) IV)
    rho = p["rho"]
    Seff = S0 * np.exp(rho * IW2 - 0.5 * rho * rho * IV)
    sig_eff = np.sqrt(np.maximum((1 - rho * rho) * IV, 1e-300) / T)
    cond = bs_call(Seff, K, T, r, q, sig_eff)
    se_cond = cond.std(ddof=1) / math.sqrt(n)
    # conditional + CV on Seff (E[Seff] = S0 under the exact model; under the scheme too, as a martingale sum)
    cv2 = Seff
    b2 = np.cov(cond, cv2)[0, 1] / cv2.var(ddof=1)
    adj2 = cond - b2 * (cv2 - S0)
    se_cc = adj2.std(ddof=1) / math.sqrt(n)
    print(f"  n=50k, 64 steps: plain {pay.mean():.5f} (SE {se_plain:.5f}); CV(S_T) {adj.mean():.5f} (SE {se_cv:.5f}); "
          f"conditional {cond.mean():.5f} (SE {se_cond:.5f}); cond+CV {adj2.mean():.5f} (SE {se_cc:.6f})")
    print(f"  variance-reduction factors vs plain: CV {se_plain**2/se_cv**2:.1f}x  cond {se_plain**2/se_cond**2:.1f}x  "
          f"cond+CV {se_plain**2/se_cc**2:.1f}x")
    # step-bias ladder with the conditional estimator (low noise)
    print("  step-bias ladder (conditional+CV estimator, 100k paths):")
    for ns in (4, 8, 16, 32, 64, 128):
        ST, IV, IW2 = sim(p, 100_000, ns, seed=100 + ns)
        Seff = S0 * np.exp(rho * IW2 - 0.5 * rho * rho * IV)
        cond = bs_call(Seff, K, T, r, q, np.sqrt(np.maximum((1 - rho * rho) * IV, 1e-300) / T))
        b2 = np.cov(cond, Seff)[0, 1] / Seff.var(ddof=1)
        est = cond - b2 * (Seff - S0)
        m, se = est.mean(), est.std(ddof=1) / math.sqrt(est.size)
        print(f"    n_steps {ns:4d}: {m:.5f} +- {se:.5f}   bias {m - ref:+.5f}  ({(m-ref)/se:+.1f} SE)")
