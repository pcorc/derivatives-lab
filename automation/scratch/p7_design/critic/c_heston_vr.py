import numpy as np
from math import exp, sqrt, log
from scipy.special import ndtr
def bs(S, K, T, r, s, q, right):
    d1 = (np.log(S/K) + (r - q + .5*s*s)*T)/(s*sqrt(T)); d2 = d1 - s*np.sqrt(T)
    c = S*exp(-q*T)*ndtr(d1) - K*exp(-r*T)*ndtr(d2)
    return c if right == "call" else c - S*exp(-q*T) + K*exp(-r*T)
def bs_vec(Se, K, T, r, sig, q, right):
    sig = np.maximum(sig, 1e-300)
    d1 = (np.log(Se/K) + (r - q + .5*sig*sig)*T)/(sig*sqrt(T)); d2 = d1 - sig*sqrt(T)
    c = Se*exp(-q*T)*ndtr(d1) - K*exp(-r*T)*ndtr(d2)
    return c if right == "call" else c - Se*exp(-q*T) + K*exp(-r*T)
S, K, T, r, q = 100., 100., 1., .03, 0.
M, N = 50_000, 64
dt = T/N
for (ka, th, xi, rho, v0) in ((2., .04, .4, -.7, .04), (1., .04, .8, -.7, .04)):
    rng = np.random.default_rng(2024)
    Zv = rng.standard_normal((M, N)); Zp = rng.standard_normal((M, N))
    v = np.full(M, v0); lnS = np.full(M, log(S)); Iv = np.zeros(M); IW = np.zeros(M)
    for k in range(N):
        vp = np.maximum(v, 0); a = np.sqrt(vp*dt)
        Zs = rho*Zv[:, k] + sqrt(1 - rho*rho)*Zp[:, k]
        lnS += (r - q - .5*vp)*dt + a*Zs
        Iv += vp*dt; IW += a*Zv[:, k]
        v = v + ka*(th - vp)*dt + xi*a*Zv[:, k]
    ST = np.exp(lnS); disc = exp(-r*T)
    for right in ("call", "put"):
        pay = disc*(np.maximum(ST - K, 0) if right == "call" else np.maximum(K - ST, 0))
        X = disc*ST; c = np.cov(pay, X); b = c[0, 1]/c[1, 1]
        y_cvt = pay - b*(X - S*exp(-q*T))
        Seff = S*np.exp(rho*IW - .5*rho*rho*Iv); sig = np.sqrt((1 - rho*rho)*Iv/T)
        y_cond = bs_vec(Seff, K, T, r, sig, q, right)
        c2 = np.cov(y_cond, Seff); b2 = c2[0, 1]/c2[1, 1]
        y_ccv = y_cond - b2*(Seff - S)
        v_pl = pay.var()
        print(f"{(ka,xi)} {right}: VR cv_terminal {v_pl/y_cvt.var():.2f}  conditional {v_pl/y_cond.var():.2f}  conditional_cv {v_pl/y_ccv.var():.2f}  mean {y_ccv.mean():.4f}")
