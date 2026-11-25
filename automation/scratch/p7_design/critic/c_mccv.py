import numpy as np
from math import exp, log, sqrt
from scipy.special import ndtr
S0, K, T, r, q, s = 100., 100., 1., .08, .03, .25
b = r - q
def greeks(t, S, right):
    tau = T - t
    d1 = (np.log(S/K) + (b + .5*s*s)*tau)/(s*sqrt(tau))
    D = exp(-q*tau)*(ndtr(d1) if right == "c" else ndtr(d1) - 1)
    G = exp(-q*tau)*np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)/(S*s*sqrt(tau))
    return D, G
rng = np.random.default_rng(12345)
M = 100_000
for N in (4, 12, 52):
    dt = T/N
    Z = rng.standard_normal((M, N))
    S = np.empty((M, N + 1)); S[:, 0] = S0
    S[:, 1:] = S0*np.exp(np.cumsum((b - .5*s*s)*dt + s*sqrt(dt)*Z, axis=1))
    for right in ("c", "p"):
        pay = np.maximum(S[:, -1] - K, 0) if right == "c" else np.maximum(K - S[:, -1], 0)
        cv1 = np.zeros(M); cv2 = np.zeros(M)
        for i in range(N):
            t = i*dt; D, G = greeks(t, S[:, i], right); f = exp(r*(T - (i + 1)*dt))
            dS = S[:, i + 1] - S[:, i]
            cv1 += D*(S[:, i + 1] - S[:, i]*exp(b*dt))*f
            cv2 += G*(dS*dS - S[:, i]**2*(exp((2*b + s*s)*dt) - 2*exp(b*dt) + 1))*f
        disc = exp(-r*T)
        Yp = disc*pay; Yd = disc*(pay - cv1); Yg = disc*(pay - cv1 - .5*cv2); Ylit = disc*pay - cv1
        print(f"N {N} {right}: plain {Yp.std():.4f} dCV {Yd.std():.4f} d+g {Yg.std():.4f} literal {Ylit.std():.4f} "
              f"means {Yp.mean():.4f} {Yd.mean():.4f} {Yg.mean():.4f}")
