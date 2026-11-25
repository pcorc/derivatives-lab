"""G11: partial R^2 identity (t^2/(t^2+df) vs restricted-SSR route) on the g01 example; Parkinson range
proxy E[(ln H/L)^2] = 4 ln2 sigma^2 dt by MC with Brownian-bridge extremes per step."""
import numpy as np

n = 20
t = np.arange(1, n + 1, dtype=float)
x1, x2 = t / 10.0, np.cos(t)
e = 0.4 * np.sin(2.3 * t) + 0.1 * (-1.0) ** t
y = 1.0 + 0.5 * x1 - 0.3 * x2 + e
X = np.column_stack([np.ones(n), x1, x2])
k = 3
b, *_ = np.linalg.lstsq(X, y, rcond=None)
u = y - X @ b
ssr = u @ u
s2 = ssr / (n - k)
se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
for j, name in ((1, "x1"), (2, "x2")):
    tj = b[j] / se[j]
    Xr = np.delete(X, j, axis=1)
    br, *_ = np.linalg.lstsq(Xr, y, rcond=None)
    ur = y - Xr @ br
    pr2 = (ur @ ur - ssr) / (ur @ ur)
    print(f"partial R2 {name}: SSR route {pr2:.15f}  t^2/(t^2+df) {tj**2/(tj**2 + n - k):.15f}  t {tj:.12f}")

rng = np.random.default_rng([2026, 11])
M, m = 200_000, 200
dt = 1.0 / m
ln2x4 = 4 * np.log(2)
acc = np.zeros(M)
w = np.zeros(M)
hi = np.zeros(M)
lo = np.zeros(M)
hi_d = np.zeros(M)
lo_d = np.zeros(M)
for i in range(m):
    dw = rng.standard_normal(M) * np.sqrt(dt)
    a, bnd = w, w + dw
    u1, u2 = rng.random(M), rng.random(M)
    mx = 0.5 * (a + bnd + np.sqrt((bnd - a) ** 2 - 2 * dt * np.log(u1)))
    mn = 0.5 * (a + bnd - np.sqrt((bnd - a) ** 2 - 2 * dt * np.log(u2)))
    hi = np.maximum(hi, mx)
    lo = np.minimum(lo, mn)
    w = bnd
    hi_d = np.maximum(hi_d, w)
    lo_d = np.minimum(lo_d, w)
r2 = (hi - lo) ** 2
r2d = (hi_d - lo_d) ** 2
print(f"Parkinson: E[range^2] bridge-extremes {r2.mean():.5f} (se {r2.std()/np.sqrt(M):.5f}) vs 4 ln 2 = {ln2x4:.5f};"
      f" discrete-grid ({m} steps) {r2d.mean():.5f} (bias {r2d.mean()/ln2x4-1:+.2%})")
