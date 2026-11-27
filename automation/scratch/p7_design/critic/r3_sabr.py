"""Round-3 critic: independent SABR checks of SB-G11, SB-G13, SB-G14, SB-G15 (numpy/scipy only)."""
import warnings
import numpy as np
from scipy.optimize import least_squares, brentq
from scipy.stats import norm

warnings.filterwarnings("ignore")


def zx(z, rho):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    small = np.abs(z) < 1e-6
    zs = z[small]
    out[small] = 1 - rho * zs / 2 + (2 - 3 * rho**2) * zs**2 / 12
    zl = z[~small]
    s = np.sqrt(1 - 2 * rho * zl + zl**2)
    x = np.where(zl < -1, np.log((1 + rho) / (s - zl + rho)),
                 np.log1p(((zl**2 - 2 * rho * zl) / (s + 1) + zl) / (1 - rho)))
    out[~small] = zl / x
    return out


def hagan(K, f, T, a, b, rho, nu):
    K = np.atleast_1d(np.asarray(K, dtype=float))
    lf = np.log(f / K)
    omb = 1 - b
    fk = (f * K) ** (omb / 2)
    den = fk * (1 + omb**2 / 24 * lf**2 + omb**4 / 1920 * lf**4)
    z = nu / a * fk * lf
    corr = 1 + (omb**2 / 24 * a**2 / fk**2 + rho * b * nu * a / (4 * fk) + (2 - 3 * rho**2) / 24 * nu**2) * T
    return a / den * zx(z, rho) * corr


def atm(f, T, a, b, rho, nu):
    return hagan(np.array([f]), f, T, a, b, rho, nu)[0]


def alpha_from_atm(s, f, T, b, rho, nu):
    omb = 1 - b
    c3 = omb**2 * T / (24 * f ** (2 * omb))
    c2 = rho * b * nu * T / (4 * f**omb)
    c1 = 1 + (2 - 3 * rho**2) * nu**2 * T / 24
    c0 = -s * f**omb
    r = np.roots([c3, c2, c1, c0]) if c3 != 0 else (np.roots([c2, c1, c0]) if c2 != 0 else np.array([-c0 / c1]))
    r = r[np.abs(r.imag) <= 1e-10 * np.abs(r)].real
    r = r[r > 0]
    return r.min() if r.size else np.nan


def black(F, K, T, sig, DF=1.0):
    d1 = (np.log(F / K) + 0.5 * sig**2 * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    return DF * (F * norm.cdf(d1) - K * norm.cdf(d2)), DF * F * norm.pdf(d1) * np.sqrt(T)


# ---------------- SB-G13: beta non-identifiability, weights matter ----------------
f, T, a, b, rho, nu = 0.05, 2.0, 0.03, 0.5, -0.3, 0.4
satm = atm(f, T, a, b, rho, nu)
print("S2 sigma_atm", repr(satm))


def fit_atm_mode(K, vols, bfit, w):
    def res(p):
        rr, nn = p
        al = alpha_from_atm(satm, f, T, bfit, rr, nn)
        if not np.isfinite(al):
            return np.sqrt(w) * 1.0
        return np.sqrt(w) * (hagan(K, f, T, al, bfit, rr, nn) - vols)
    sol = least_squares(res, (0.0, 0.5), bounds=([-0.999, 0.0], [0.999, 5.0]), method="trf", x_scale="jac",
                        ftol=1e-15, xtol=1e-15, gtol=1e-15)
    al = alpha_from_atm(satm, f, T, bfit, *sol.x)
    return sol.x, np.abs(hagan(K, f, T, al, bfit, *sol.x) - vols).max()


grids = {"5 strikes .8,.9,1,1.1,1.25": f * np.array([0.8, 0.9, 1.0, 1.1, 1.25]),
         "linspace(.8,1.25,10)": f * np.linspace(0.8, 1.25, 10),
         "11 wide .5..2": f * np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 2.0])}
for name, K in grids.items():
    vols = hagan(K, f, T, a, b, rho, nu)
    vega = black(f, K, T, vols)[1]
    for wname, w in (("unit", np.ones_like(K) / K.size), ("vega", vega / vega.sum())):
        for bfit in (0.0, 1.0):
            x, mx = fit_atm_mode(K, vols, bfit, w)
            print(f"SB-G13 {name:28s} w={wname:4s} beta {bfit}: rho {x[0]:+.4f} nu {x[1]:.4f} max|dIV| {mx*1e4:.2f} bp")

# ---------------- SB-G14: SEs, classical unit vs HC1 vega ----------------
K = f * np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 2.0])
vols = hagan(K, f, T, a, b, rho, nu)
rng = np.random.default_rng(0)
noisy = vols + 1e-4 * rng.standard_normal(K.size)
vega = black(f, K, T, noisy)[1]


def fit_free(w):
    def res(p):
        return np.sqrt(w) * (hagan(K, f, T, *p[:1], b, *p[1:]) - noisy)
    sol = least_squares(res, (a, rho, nu), bounds=([1e-8, -0.999, 0.0], [np.inf, 0.999, 5.0]), x_scale="jac",
                        ftol=1e-15, xtol=1e-15, gtol=1e-15)
    x = sol.x
    J = np.empty((K.size, 3))
    for j in range(3):
        h = 1e-5 * max(abs(x[j]), 1e-3)
        xp, xm = x.copy(), x.copy(); xp[j] += h; xm[j] -= h
        J[:, j] = (res(xp) - res(xm)) / (2 * h)
    r = res(x)
    n, p = K.size, 3
    A = np.linalg.inv(J.T @ J)
    cl = (r @ r) / (n - p) * A
    hc0 = A @ J.T @ np.diag(r**2) @ J @ A
    hc1 = hc0 * n / (n - p)
    return x, np.sqrt(np.diag(cl)), np.sqrt(np.diag(hc1)), cl, hc1


for wname, w in (("unit(1/n)", np.ones_like(K) / K.size), ("vega", vega / vega.sum())):
    x, se_c, se_h, cl, hc1 = fit_free(w)
    corr_c = cl[0, 2] / np.sqrt(cl[0, 0] * cl[2, 2]); corr_h = hc1[0, 2] / np.sqrt(hc1[0, 0] * hc1[2, 2])
    print(f"SB-G14 w={wname}: est {x}  SE classical {se_c} corr(a,nu) {corr_c:+.3f} | SE HC1 {se_h} corr {corr_h:+.3f}")

# ---------------- SB-G11: density check case ----------------
f, T, a, b, rho, nu = 0.0325, 10.0, 0.0873, 0.7, -0.48, 0.47
print("SB-G11 sigma_atm", repr(atm(f, T, a, b, rho, nu)))
s = atm(f, T, a, b, rho, nu) * np.sqrt(T)


def dens(K, h=1e-4):
    Ku, Kd = K * (1 + h), K * (1 - h)
    c = lambda k: black(f, k, T, hagan(k, f, T, a, b, rho, nu))[0]
    return (c(Ku) - 2 * c(K) + c(Kd)) / (K * h) ** 2


for n in (401, 2001):
    Kg = f * np.exp(np.linspace(-6 * s, 6 * s, n))
    d = dens(Kg)
    neg = Kg[d < 0]
    print(f"SB-G11 n={n}: neg K from {neg.min() if neg.size else None} to {neg.max() if neg.size else None}; first pos {Kg[d>0].min()}")
Kstar = brentq(lambda k: dens(np.array([k]))[0], 0.005, 0.012, xtol=1e-14)
print("SB-G11 K* (root of FD density)", repr(Kstar), " density at f", dens(np.array([f]))[0])

# ---------------- SB-G15 backbone ----------------
for btrue in (0.0, 0.5):
    F = np.linspace(0.03, 0.07, 41)
    sa = np.array([atm(Fi, 2.0, 0.03, btrue, -0.3, 0.4) for Fi in F])
    X = np.column_stack([np.ones_like(F), np.log(F)])
    coef = np.linalg.lstsq(X, np.log(sa), rcond=None)[0]
    print(f"SB-G15 beta true {btrue}: beta_hat {1 + coef[1]:.6f}")
