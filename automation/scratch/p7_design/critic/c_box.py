import numpy as np
from math import exp, log, sqrt
from scipy.special import ndtr
r = .05
for days in (30, 91, 182, 365, 730):
    tau = days/365; df = exp(-r*tau)
    simple360 = (1/df - 1)*360/days
    print(f"{days}d ACT/360 simple {simple360:.8f} ({(simple360 - r)*1e4:+.3f} bp)")
semi = 2*(exp(r/2) - 1); print("semiannual", semi, (semi - r)*1e4)
def bs(S, K, T, r, s, q, right):
    d1 = (log(S/K) + (r - q + .5*s*s)*T)/(s*sqrt(T)); d2 = d1 - s*sqrt(T)
    c = S*exp(-q*T)*ndtr(d1) - K*exp(-r*T)*ndtr(d2)
    return c if right == "c" else c - S*exp(-q*T) + K*exp(-r*T)
S, T, r2, q, s = 100., .5, .045, .015, .2
C1, C2, P1, P2 = bs(S, 90, T, r2, s, q, "c"), bs(S, 110, T, r2, s, q, "c"), bs(S, 90, T, r2, s, q, "p"), bs(S, 110, T, r2, s, q, "p")
print("legs", C1, C2, P1, P2, "mid", C1 - C2 - P1 + P2, 20*exp(-r2*T))
mid = C1 - C2 - P1 + P2
print("ask", mid + .2, "lend", -log((mid + .2)/20)/T, "bid", mid - .2, "borrow", -log((mid - .2)/20)/T)
for days in (30, 91, 365):
    tau = days/365; m = 20*exp(-.045*tau)
    print(days, "width bp", 1e4*log((m + .2)/(m - .2))/tau)
# HP-29
for B in (20.05, 20.0, 19.999):
    print("B", B, -log(B/20)/.5)
print("B at -0.5%", 20*exp(.005*.5))
# American CRR box (K 90/110, T 1, r 5%, q 2%, sigma 20%) with 4000 steps
def crr(S, K, T, r, q, s, right, n, american):
    dt = T/n; u = exp(s*sqrt(dt)); d = 1/u; p = (exp((r - q)*dt) - d)/(u - d); disc = exp(-r*dt)
    j = np.arange(n + 1); ST = S*u**(n - 2*j)  # j down moves
    V = np.maximum(ST - K, 0) if right == "c" else np.maximum(K - ST, 0)
    for i in range(n - 1, -1, -1):
        V = disc*(p*V[:-1] + (1 - p)*V[1:])
        if american:
            Si = S*u**(i - 2*np.arange(i + 1))
            V = np.maximum(V, (Si - K) if right == "c" else (K - Si))
    return V[0]
for (K1, K2, T, r, q) in ((90, 110, 1., .05, .02), (95, 105, .25, .05, 0.)):
    am = crr(100, K1, T, r, q, .2, "c", 4000, True) - crr(100, K2, T, r, q, .2, "c", 4000, True) - crr(100, K1, T, r, q, .2, "p", 4000, True) + crr(100, K2, T, r, q, .2, "p", 4000, True)
    eu = (K2 - K1)*exp(-r*T)
    print("American box", K1, K2, T, am, "European", eu, "rate bias bp", 1e4*(-log(am/(K2 - K1))/T - r))
