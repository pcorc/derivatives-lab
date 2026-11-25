"""Critic probe (numpy/scipy only): HE-G10 variance-reduction floors were measured on ATM CALLS; do they
hold for ATM PUTS ("calls and puts" in the acceptance row)?  Full-truncation Euler, Z_v primary,
Z_s = rho Z_v + sqrt(1-rho^2) Z_perp, 50k paths, 64 steps, S=K=100, T 1, r 3%, q 0."""
import numpy as np
from scipy.stats import norm
def bs(S, K, T, r, sig, q, call):
    sig = np.maximum(sig, 1e-300); sd = sig*np.sqrt(T)
    d1 = (np.log(S/K) + (r - q + 0.5*sig*sig)*T)/sd; d2 = d1 - sd
    c = S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
    return c if call else c - S*np.exp(-q*T) + K*np.exp(-r*T)
def run(kappa, theta, xi, rho, v0, seed, M=50_000, N=64, S=100., K=100., T=1., r=0.03, q=0.0):
    g = np.random.default_rng(seed); cv, cp = g.spawn(2)
    dt = T/N; v = np.full(M, v0); x = np.full(M, np.log(S)); Iv = np.zeros(M); IW = np.zeros(M)
    for _ in range(N):
        zv = cv.standard_normal(M); zp = cp.standard_normal(M); vp = np.maximum(v, 0.0)
        a = np.sqrt(vp*dt)
        x += (r - q - 0.5*vp)*dt + a*(rho*zv + np.sqrt(1-rho*rho)*zp)
        Iv += vp*dt; IW += a*zv
        v = v + kappa*(theta - vp)*dt + xi*a*zv
    ST = np.exp(x); disc = np.exp(-r*T)
    out = {}
    for call in (True, False):
        pay = disc*np.maximum((ST-K) if call else (K-ST), 0.0)
        # terminal CV: e^{-rT} S_T, mean S e^{-qT}
        c = disc*ST; b = np.cov(pay, c)[0, 1]/np.var(c, ddof=1); y1 = pay - b*(c - S*np.exp(-q*T))
        Seff = S*np.exp(rho*IW - 0.5*rho*rho*Iv); seff = np.sqrt((1-rho*rho)*Iv/T)
        y2 = bs(Seff, K, T, r, seff, q, call)
        c3 = Seff - S; b3 = np.cov(y2, c3)[0, 1]/np.var(c3, ddof=1); y3 = y2 - b3*c3
        vp_ = np.var(pay, ddof=1)
        out["call" if call else "put"] = [vp_/np.var(y, ddof=1) for y in (y1, y2, y3)]
    return out
for name, prm, floors in [("feller-boundary", (2.0, 0.04, 0.4, -0.7, 0.04), (2, 2, 10)),
                          ("feller-violated", (1.0, 0.04, 0.8, -0.7, 0.04), (1.5, 5, 20))]:
    o = run(*prm, seed=12345)
    for right, vr in o.items():
        flag = ["ok" if v >= f else "BELOW" for v, f in zip(vr, floors)]
        print("%-16s %-4s VR cv_terminal %.2f  conditional %.2f  conditional_cv %.2f  floors %s -> %s" % (name, right, *vr, floors, flag))
