"""Extra box checks: narrow near-ATM American box; AM vs PM settlement tau error; leg-combined width at 30d."""
import math, numpy as np
def crr(S, K, T, r, q, sig, right, n, american):
    dt = T / n; u = math.exp(sig*math.sqrt(dt)); d = 1/u
    p = (math.exp((r-q)*dt)-d)/(u-d); disc = math.exp(-r*dt); w = 1.0 if right=="call" else -1.0
    s = S*u**(n-2*np.arange(n+1)); v = np.maximum(w*(s-K), 0.0)
    for i in range(n-1, -1, -1):
        v = disc*(p*v[:-1]+(1-p)*v[1:])
        if american:
            s = S*u**(i-2*np.arange(i+1)); v = np.maximum(v, w*(s-K))
    return v[0]
for (S,K1,K2,T,r,q,sig) in [(100,95,105,0.25,0.05,0.0,0.2),(100,95,105,0.25,0.05,0.02,0.2),(100,95,105,1.0,0.0,0.0,0.2)]:
    D=K2-K1
    am = sum(sg*crr(S,K,T,r,q,sig,rt,4000,True) for sg,K,rt in [(1,K1,"call"),(-1,K2,"call"),(-1,K1,"put"),(1,K2,"put")])
    ra = -math.log(am/D)/T if am < D else float('nan')
    print(f"S{S} K{K1}/{K2} T{T} r{r} q{q}: Am-leg box {am:.8f} (Eu {D*math.exp(-r*T):.8f}) r_am {ra:.6f} bias {(ra-r)*1e4:+.2f}bp")
r=0.05; tau_used=30/365; tau_true=(30-6.5/24)/365
print(f"AM (09:30) vs PM (16:00) settlement on a 30d box at 5%: rate error {(r*tau_true/tau_used-r)*1e4:+.4f}bp")
for days in (30, 91, 365):
    tau=days/365; D=20.0; B=D*math.exp(-0.045*tau); hs=0.05
    w=(-math.log((B-4*hs)/D)+math.log((B+4*hs)/D))/tau
    print(f"leg-combined width, D 20, 4 legs x half-spread 0.05, {days}d: {w*1e4:.1f}bp")
