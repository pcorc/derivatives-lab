import sys, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, r"<scratch>\p7_design\sabr_merton")
import numpy as np
from sabr_ref import hagan, hagan_atm, alpha_from_atm
def condn(J):
    D=np.linalg.norm(J,axis=0); s=np.linalg.svd(J/D,compute_uv=False); return s[0]/s[-1]
def jac(fun,x,h=1e-6):
    x=np.asarray(x,float); f0=fun(x); J=np.empty((f0.size,x.size))
    for j in range(x.size):
        e=np.zeros_like(x); e[j]=h*max(abs(x[j]),1e-3); J[:,j]=(fun(x+e)-fun(x-e))/(2*e[j])
    return J
for name,(f,T,a,b,rho,nu,Kr) in {"MS-09 11 strikes":(0.05,2.0,0.03,0.5,-0.3,0.4,[.5,.6,.7,.8,.9,1,1.1,1.25,1.4,1.6,2]),
    "MS-09 5 strikes":(0.05,2.0,0.03,0.5,-0.3,0.4,[.8,.9,1,1.1,1.25]),
    "equity b1":(100.,0.5,0.2,1.0,-0.6,0.8,[.7,.8,.9,.95,1,1.05,1.1,1.2,1.3])}.items():
    K=f*np.array(Kr)
    J3=jac(lambda p: hagan(K,f,T,p[0],b,p[1],p[2]),[a,rho,nu])
    satm=hagan_atm(f,T,a,b,rho,nu)
    J2=jac(lambda p: hagan(K,f,T,alpha_from_atm(satm,f,T,b,p[0],p[1])[0],b,p[0],p[1]),[rho,nu])
    print(f"{name}: cond_n free(a,rho,nu) {condn(J3):.1f}; atm(rho,nu) {condn(J2):.1f}")
