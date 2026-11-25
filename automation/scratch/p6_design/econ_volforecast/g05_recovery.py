"""G05: QMLE parameter recovery (spec §9.5: GARCH(1,1) (1e-6, .08, .90), n = 5000), SE coverage over seeds,
std-t and GJR recovery, BIC spec search on simulated data, timing. Oracle: vf_oracle (no dlab)."""
import time
import numpy as np
from scipy import stats
from vf_oracle import Spec, fit, standard_errors, simulate_garch11, std_t, filter_gjr11

true = dict(omega=1e-6, alpha=0.08, beta=0.90)
sp = Spec("garch11")
print("=== GARCH(1,1) normal, n=5000, seeds 0..K ===")
K = 60
zs = []
t0 = time.time()
for seed in range(K):
    rng = np.random.default_rng(seed)
    r, _ = simulate_garch11(1e-6, 0.08, 0.90, 5000, rng)
    fr = fit(r, sp)
    se_nr, se_r = standard_errors(r, sp, fr)
    z = [(fr["params"][k] - true[k]) / se_nr[k] for k in ("omega", "alpha", "beta")]
    zr = [(fr["params"][k] - true[k]) / se_r[k] for k in ("omega", "alpha", "beta")]
    zs.append((z, zr))
    if seed < 3:
        print(f"seed {seed}: params {fr['params']} conv {fr['converged']} ll {fr['loglik']:.4f}")
        print(f"   SE nonrobust {se_nr}\n   SE robust    {se_r}\n   z nonrobust {np.round(z,3)} z robust {np.round(zr,3)}")
el = time.time() - t0
Z = np.array([a for a, _ in zs]); ZR = np.array([b for _, b in zs])
print(f"{K} fits+SEs in {el:.1f}s ({el/K:.2f}s each)")
for nm, col in zip(("omega", "alpha", "beta"), range(3)):
    print(f"  {nm}: frac |z|<=2 nonrobust {np.mean(np.abs(Z[:,col])<=2):.3f}  robust {np.mean(np.abs(ZR[:,col])<=2):.3f}"
          f"  mean z {Z[:,col].mean():+.3f} sd z {Z[:,col].std():.3f}")
zb = stats.norm.ppf(1 - 0.01 / (2 * 3))
allin = np.all(np.abs(Z) <= 2, axis=1).mean()
allinB = np.all(np.abs(Z) <= zb, axis=1).mean()
print(f"  all three within 2 SE: {allin:.3f}; within z_B(3,.01)={zb:.3f}: {allinB:.3f}")
print("  seeds failing the spec's 2-SE rule:", [i for i in range(K) if not np.all(np.abs(Z[i]) <= 2)])

print("\n=== std-t(nu=6) GARCH(1,1), n=5000, seed 0..2 ===")
spt = Spec("garch11", dist="t")
for seed in range(3):
    rng = np.random.default_rng([seed, 66])
    z = std_t(rng, 6.0, 5500)
    r, _ = simulate_garch11(1e-6, 0.08, 0.90, 5000, rng, z=z)
    fr = fit(r, spt)
    se_nr, se_r = standard_errors(r, spt, fr)
    print(f"seed {seed}: {{{', '.join(f'{k}: {v:.6g}' for k,v in fr['params'].items())}}}")
    print("   z:", {k: round((fr['params'][k] - v) / se_nr[k], 2) for k, v in dict(true, nu=6.0).items()})

print("\n=== GJR(1,1) normal (w=1e-6, a=.03, g=.09, b=.90), n=5000 ===")
spg = Spec("gjr11")
tg = dict(omega=1e-6, alpha=0.03, gamma=0.09, beta=0.90)
for seed in range(3):
    rng = np.random.default_rng([seed, 77])
    n, burn = 5000, 500
    zz = rng.standard_normal(n + burn)
    s2 = np.empty(n + burn); e = np.empty(n + burn)
    s2[0] = 1e-6 / (1 - 0.975); e[0] = np.sqrt(s2[0]) * zz[0]
    for t in range(1, n + burn):
        s2[t] = 1e-6 + (0.03 + 0.09 * (e[t-1] < 0)) * e[t-1] ** 2 + 0.90 * s2[t-1]
        e[t] = np.sqrt(s2[t]) * zz[t]
    r = e[burn:]
    fr = fit(r, spg)
    se_nr, se_r = standard_errors(r, spg, fr)
    print(f"seed {seed}: {{{', '.join(f'{k}: {v:.6g}' for k,v in fr['params'].items())}}} conv {fr['converged']}")
    print("   z:", {k: round((fr['params'][k] - v) / se_nr[k], 2) for k, v in tg.items()})

print("\n=== BIC spec search on simulated GARCH(1,1) n=5000 (arch convention p=ARCH lags, q=GARCH lags) ===")
rng = np.random.default_rng(0)
r, _ = simulate_garch11(1e-6, 0.08, 0.90, 5000, rng)
t0 = time.time()
table = {}
for p in (1, 2):
    for q in (0, 1, 2):
        s = Spec("garchpq", p=p, q=q)
        fr = fit(r, s)
        table[(p, q)] = (fr["bic"], fr["loglik"], fr["k"])
for kq, v in sorted(table.items()):
    print(f"  GARCH(p={kq[0]},q={kq[1]}): BIC {v[0]:.3f}  ll {v[1]:.3f} k {v[2]}  (BIC on x100 returns: {v[0] + 2*5000*np.log(100):.3f})")
best = min(table, key=lambda k: table[k][0])
print("  argmin BIC:", best, f"({time.time()-t0:.1f}s)")

print("\n=== ARCH(1) recovery (w=2e-5, a=0.5), n=5000 ===")
spa = Spec("arch1")
rng = np.random.default_rng(3)
r, _ = simulate_garch11(2e-5, 0.5, 0.0, 5000, rng)
fr = fit(r, spa)
se_nr, _ = standard_errors(r, spa, fr)
print("  ", fr["params"], {k: round((fr['params'][k] - v) / se_nr[k], 2) for k, v in dict(omega=2e-5, alpha=0.5).items()})
