import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"<scratch>\p7_design\sabr_merton")
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr
from sabr_ref import hagan, hagan_atm, alpha_from_atm
def bvega(F,K,T,s):
    d1=(np.log(F/K)+.5*s*s*T)/(s*np.sqrt(T)); return F*np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)*np.sqrt(T)
f,T,a,b,rho,nu=0.05,2.0,0.03,0.5,-0.3,0.4
satm=hagan_atm(f,T,a,b,rho,nu)
def fit(K,vols,beta,w):
    def res(p):
        r_,n_=p; al,_=alpha_from_atm(satm,f,T,beta,r_,n_)
        if not np.isfinite(al): return np.full(K.shape,1.0)
        return np.sqrt(w)*(hagan(K,f,T,al,beta,r_,n_)-vols)
    s=least_squares(res,(0.0,0.5),bounds=([-0.999,1e-6],[0.999,5.0]),xtol=1e-15,ftol=1e-15,gtol=1e-15,method="trf",x_scale="jac")
    return s.x
for name,K in (("5 strikes",f*np.array([.8,.9,1,1.1,1.25])),("11 strikes in [.8,1.25]",f*np.linspace(.8,1.25,11)),("41 strikes",f*np.linspace(.8,1.25,41))):
    v=hagan(K,f,T,a,b,rho,nu); vg=bvega(f,K,T,v); 
    for beta in (0.0,1.0):
        xu=fit(K,v,beta,np.ones_like(K)); xv=fit(K,v,beta,vg/vg.sum())
        print(f"{name}, beta {beta}: unit rho {xu[0]:+.4f} nu {xu[1]:.4f} | vega rho {xv[0]:+.4f} nu {xv[1]:.4f}")
# SB-G14: classical unit vs vega-weighted HC1
K=f*np.array([0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.25,1.4,1.6,2.0]); vols=hagan(K,f,T,a,b,rho,nu)
rng=np.random.default_rng(0); noisy=vols+1e-4*rng.standard_normal(K.size)
vg=bvega(f,K,T,vols); 
for wname,w in (("unit",np.ones_like(K)),("vega",vg/vg.sum())):
    def res(p): return np.sqrt(w)*(hagan(K,f,T,*p[:1],b,*p[1:])-noisy)
    s=least_squares(res,(a,rho,nu),bounds=([1e-8,-.999,1e-6],[np.inf,.999,5.]),xtol=1e-15,ftol=1e-15,gtol=1e-15,x_scale="jac",method="trf")
    J=s.jac; n,p=J.shape; e=s.fun
    s2=e@e/(n-p); cl=np.sqrt(np.diag(s2*np.linalg.inv(J.T@J)))
    B=np.linalg.inv(J.T@J); hc0=B@(J.T*(e**2))@J@B; hc1=np.sqrt(np.diag(hc0*n/(n-p)))
    print(wname,"classical",cl,"HC1",hc1)
