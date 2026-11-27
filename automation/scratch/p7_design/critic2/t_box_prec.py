import numpy as np
from scipy.special import ndtr
def bs(S,K,T,r,q,s,call):
    d1=(np.log(S/K)+(r-q+.5*s*s)*T)/(s*np.sqrt(T)); d2=d1-s*np.sqrt(T)
    if call: return S*np.exp(-q*T)*ndtr(d1)-K*np.exp(-r*T)*ndtr(d2)
    return K*np.exp(-r*T)*ndtr(-d2)-S*np.exp(-q*T)*ndtr(-d1)
S,r,q,s=100.,.045,.015,.2
asof=np.datetime64("2026-01-02T21:00:00","us")
for days in (1,2,7,30,91,365):
    T=days/365
    worst=0; worst_us=0
    for (k1,k2) in ((90,110),(99,101),(50,150)):
        B=bs(S,k1,T,r,q,s,1)-bs(S,k2,T,r,q,s,1)-bs(S,k1,T,r,q,s,0)+bs(S,k2,T,r,q,s,0)
        rb=-np.log(B/(k2-k1))/T
        worst=max(worst,abs(rb-r))
    # tau via datetime round trip in us with a non-integer tau (e.g. 7.3 days)
    for Tf in (T*1.0000001234,):
        sett = asof + np.timedelta64(int(round(Tf*365*86400*1e6)),"us")
        tau_rt = (sett-asof).astype(np.int64)/1e6/86400/365
        worst_us=max(worst_us, abs(tau_rt/Tf-1)*r)
    print(f"{days:4d} d: max |r_box-r| {worst:.2e}; us-rounding rate error {worst_us:.2e}")
