"""G09: general GARCH(p,q) via scipy.signal.lfilter + lfiltic vs the loop reference; general h-step
forecast recursion vs MC; backcast in-window look-ahead magnitude; fit timings."""
import time
import numpy as np
from scipy import signal
from vf_oracle import filter_garch_pq, backcast, simulate_garch11, Spec, fit


def filter_pq_lfilter(eps, omega, alphas, betas):
    eps = np.asarray(eps, float)
    bc = backcast(eps)
    n = eps.size
    e2 = eps ** 2
    x = np.full(n, omega)
    for i, a in enumerate(alphas, start=1):
        lagged = np.concatenate([np.full(i, bc), e2[:-i]])[:n]
        x += a * lagged
    q = len(betas)
    if q == 0:
        return x
    a_coef = np.concatenate([[1.0], -np.asarray(betas, float)])
    zi = signal.lfiltic([1.0], a_coef, y=[bc] * q)
    y, _ = signal.lfilter([1.0], a_coef, x, zi=zi)
    return y


rng = np.random.default_rng(5)
r, _ = simulate_garch11(1e-6, 0.08, 0.90, 3000, rng)
for al, be in (([0.05, 0.03], [0.9]), ([0.08], [0.5, 0.4]), ([0.04, 0.02, 0.02], [0.45, 0.45]), ([0.3, 0.2], [])):
    a = filter_pq_lfilter(r, 1e-6, al, be)
    b = filter_garch_pq(r, 1e-6, al, be)
    print(f"alphas {al} betas {be}: max rel diff lfilter vs loop {np.max(np.abs(a-b)/b):.2e}")

# general forecast recursion vs MC for GARCH(2,2) (arch convention)
w, al, be = 1e-6, [0.05, 0.03], [0.5, 0.4]
P = sum(al) + sum(be)
vbar = w / (1 - P)
hist_e2 = [3e-5, 8e-5]           # eps_t^2, eps_{t-1}^2  (most recent first)
hist_s2 = [6e-5, 5e-5]           # sigma_t^2, sigma_{t-1}^2
H = 40


def fc_path(w, al, be, he2, hs2, H):
    # E_t sigma^2_{t+h}, h=1..H; E_t eps^2_{t+k} = E_t sigma^2_{t+k} for k>=1
    e2 = list(he2)[::-1]   # chronological ... eps_{t-1}^2, eps_t^2
    s2 = list(hs2)[::-1]
    out = []
    for h in range(H):
        v = w + sum(a * e2[-1 - i] for i, a in enumerate(al)) + sum(b * s2[-1 - j] for j, b in enumerate(be))
        out.append(v)
        e2.append(v)
        s2.append(v)
    return np.array(out)


f = fc_path(w, al, be, hist_e2, hist_s2, H)
M = 200_000
rng = np.random.default_rng([2026, 9])
E2 = np.tile(np.array(hist_e2[::-1])[:, None], (1, M)).tolist()
S2 = np.tile(np.array(hist_s2[::-1])[:, None], (1, M)).tolist()
e2l = [np.full(M, hist_e2[1]), np.full(M, hist_e2[0])]
s2l = [np.full(M, hist_s2[1]), np.full(M, hist_s2[0])]
acc = np.empty((H, M))
for h in range(H):
    v = w + al[0] * e2l[-1] + al[1] * e2l[-2] + be[0] * s2l[-1] + be[1] * s2l[-2]
    acc[h] = v
    z = rng.standard_normal(M)
    e2l.append(v * z * z)
    s2l.append(v)
mc = acc.mean(1)
se = acc.std(1, ddof=1) / np.sqrt(M)
for h in (1, 2, 3, 10, 40):
    z = (mc[h - 1] - f[h - 1]) / se[h - 1] if se[h - 1] > 0 else 0.0
    print(f"GARCH(2,2) h={h}: recursion {f[h-1]:.8e} MC {mc[h-1]:.8e} z {z:+.2f}")
print("limit vbar", vbar)

# backcast in-window look-ahead: sigma2_t for t < 75 depends on eps after t
rng = np.random.default_rng(12)
r, _ = simulate_garch11(1e-6, 0.08, 0.90, 500, rng)
base = filter_pq_lfilter(r, 1e-6, [0.08], [0.90])
r2 = r.copy()
r2[60] *= 3.0                                  # perturb a single return at index 60
pert = filter_pq_lfilter(r2, 1e-6, [0.08], [0.90])
rel = np.abs(pert - base) / base
print("perturb eps_60 x3: rel change of sigma2_t at t=0,10,40,60 (should be 0 if point in time):",
      rel[[0, 10, 40, 60]], " first changed index", int(np.argmax(rel > 0)))
r3 = r.copy(); r3[100] *= 3.0
pert3 = filter_pq_lfilter(r3, 1e-6, [0.08], [0.90])
print("perturb eps_100 (beyond backcast window 75): max rel change of sigma2_{0..100}",
      np.max(np.abs(pert3[:101] - base[:101]) / base[:101]))

# timings
rng = np.random.default_rng(0)
r, _ = simulate_garch11(1e-6, 0.08, 0.90, 5000, rng)
for spec in (Spec("garch11"), Spec("gjr11"), Spec("garch11", dist="t"), Spec("arch1")):
    t0 = time.time()
    fr = fit(r, spec)
    print(f"fit {spec.model}-{spec.dist}: {time.time()-t0:.3f}s ll {fr['loglik']:.4f} conv {fr['converged']}")
