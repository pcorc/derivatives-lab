"""Hand-written PCHIP (Fritsch-Butland weighted harmonic mean; scipy's endpoint rule) as an
independent oracle for the ladder goldens; compared with scipy.interpolate.PchipInterpolator."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import bsm_oracle as O


def pchip_derivs(x, y):
    h = np.diff(x)
    d = np.diff(y) / h
    n = x.size
    m = np.zeros(n)
    for k in range(1, n - 1):
        if d[k - 1] * d[k] <= 0:
            m[k] = 0.0
        else:
            w1 = 2 * h[k] + h[k - 1]
            w2 = h[k] + 2 * h[k - 1]
            m[k] = (w1 + w2) / (w1 / d[k - 1] + w2 / d[k])

    def edge(h0, h1, d0, d1):
        e = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if np.sign(e) != np.sign(d0):
            return 0.0
        if np.sign(d0) != np.sign(d1) and abs(e) > 3 * abs(d0):
            return 3 * d0
        return e
    m[0] = edge(h[0], h[1], d[0], d[1])
    m[-1] = edge(h[-1], h[-2], d[-1], d[-2])
    return m


class OwnPchip:
    def __init__(self, x, y):
        self.x, self.y = np.asarray(x, float), np.asarray(y, float)
        self.m = pchip_derivs(self.x, self.y)

    def _seg(self, t):
        i = np.clip(np.searchsorted(self.x, t, side="right") - 1, 0, self.x.size - 2)
        return i

    def __call__(self, t):
        t = np.asarray(t, float)
        if np.any((t < self.x[0]) | (t > self.x[-1])):
            raise ValueError("outside the quoted range")
        i = self._seg(t)
        h = self.x[i + 1] - self.x[i]
        s = (t - self.x[i]) / h
        h00 = 2 * s ** 3 - 3 * s ** 2 + 1
        h10 = s ** 3 - 2 * s ** 2 + s
        h01 = -2 * s ** 3 + 3 * s ** 2
        h11 = s ** 3 - s ** 2
        return h00 * self.y[i] + h10 * h * self.m[i] + h01 * self.y[i + 1] + h11 * h * self.m[i + 1]

    def curvature_ends(self):
        h = np.diff(self.x)
        d = np.diff(self.y) / h
        left = (6 * d - 4 * self.m[:-1] - 2 * self.m[1:]) / h
        right = (-6 * d + 2 * self.m[:-1] + 4 * self.m[1:]) / h
        return left, right


S0, r, q, T, m = 745.38, 0.042, 0.0118, 1.0, 0.9889
L = ref = S0
F = S0 * np.exp((r - q) * T)
DF, DQ = np.exp(-r * T), np.exp(-q * T)
skew = lambda K: np.maximum(0.16 - 0.55 * np.log(K / F) * 0.16, 0.09)
C_bs = lambda K: O.bs(S0, K, T, r, skew(K), q, 1)
FI = S0 * DQ - 0.01 * L * DF

for step in (0.10, 0.05, 0.025):
    ratios = np.round(np.arange(0.70, 1.50 + 1e-9, step), 10)
    K = ratios * L
    C = C_bs(K)
    own = OwnPchip(K, C)
    sp = PchipInterpolator(K, C, extrapolate=False)
    kk = np.linspace(K[0], K[-1], 100001)
    diff = np.max(np.abs(own(kk) - sp(kk)))
    lf, rt = own.curvature_ends()
    fmin = min(lf.min(), rt.min())
    i = int(np.argmin(np.minimum(lf, rt)))
    h = K[1] - K[0]
    Pl = lambda k: float(own(k)) - S0 * DQ + k * DF
    fixed = FI + Pl(L) - Pl(0.9 * L)
    plug = brentq(lambda k: fixed - float(own(k)) - m * ref, 1.01 * L, K[-1], xtol=1e-13)
    print(f"step {step}: max|own - scipy| {diff:.2e}; min f'' {fmin:+.6e} on [{K[i]:.3f},{K[i+1]:.3f}] "
          f"(x h^2 = {fmin * h * h:+.6e} currency); plug {plug:.10f} cap {plug / L - 1:.12f}")
    # known-plug recovery (planted at the 1.15 L node and between nodes at 1.17 L)
    for kst in (1.15 * L, 1.17 * L):
        mstar = (fixed - float(own(kst))) / ref
        rec = brentq(lambda k: fixed - float(own(k)) - mstar * ref, 1.01 * L, K[-1], xtol=1e-13)
        print(f"    plant K*={kst:.6f}: m*={mstar:.10f} recovered {rec:.10f}")
