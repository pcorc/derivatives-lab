import sys, numpy as np, math
sys.path.insert(0, r"<scratch>\p7_inventory\tree\src")
from dlab.models import heston
S,T,r,q=100.,.75,.04,.015; K=np.array([80.,100.,120.])
p=dict(kappa=2.0,theta=0.04,xi=0.5,rho=-0.7,v0=0.03)
V=heston.price(S,K,T,r,q,"call",**p).price
print(V)
scale=S*math.exp(-q*T)+K*np.exp(-r*T)
for c in (0.25,3.0,4.0,12.0,0.1,30.0):
    pc=dict(kappa=p["kappa"]/c,theta=p["theta"]/c,xi=p["xi"]/c,rho=p["rho"],v0=p["v0"]/c)
    Vc=heston.price(S,K,c*T,r/c,q/c,"call",**pc).price
    print(c, np.abs(Vc-V)/scale)
