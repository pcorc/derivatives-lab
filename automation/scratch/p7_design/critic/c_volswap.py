import numpy as np, warnings
from math import exp, sqrt, pi
from scipy import integrate
from scipy.special import gammaln
def logL(s, ka, th, xi, v0, T):
    """ln E[exp(-s int_0^T v dt)] for CIR (complex s allowed); standard affine form with decaying exponential."""
    g = np.sqrt(ka*ka + 2*xi*xi*s)
    e = np.exp(-g*T)
    B = 2*s*(1 - e)/((g + ka) + (g - ka)*e)
    lnA = 2*ka*th/xi**2*(np.log(2*g/((g + ka) + (g - ka)*e)) + (ka - g)*T/2)
    return lnA - B*v0
def moments(ka, th, xi, v0, T):
    e = exp(-ka*T)
    m = th*T + (v0 - th)*(1 - e)/ka
    # Var via numerical double integral of Cov(v_s, v_t)
    def cov(s, t):  # s <= t
        a = min(s, t); b = max(s, t)
        var_a = v0*xi**2/ka*(exp(-ka*a) - exp(-2*ka*a)) + th*xi**2/(2*ka)*(1 - exp(-ka*a))**2
        return exp(-ka*(b - a))*var_a
    V = integrate.dblquad(lambda t, s: cov(s, t), 0, T, 0, T, epsabs=1e-15, epsrel=1e-12)[0]
    return m, V
def e_sqrt_X(ka, th, xi, v0, T):
    # E sqrt(Y) = (1/(2 sqrt(pi))) int_0^inf (1 - L(s)) s^{-3/2} ds, Y = int v; X = Y/T
    f = lambda u: -np.expm1(logL(u*u, ka, th, xi, v0, T)).real/(u*u)  # s = u^2, ds = 2u du
    I1 = integrate.quad(f, 0, 1, epsabs=0, epsrel=1e-13, limit=500)[0]
    I2 = integrate.quad(f, 1, np.inf, epsabs=0, epsrel=1e-13, limit=500)[0]
    EY = (I1 + I2)/sqrt(pi)
    return EY/sqrt(T)
if __name__ == "__main__":
    ka, th, v0, T = 2.0, .04, .04, 1.0
    print("K_var", 100*sqrt((th*T + (v0 - th)*(1 - exp(-ka*T))/ka)/T))
    for xi in (.05, .1, .2, .4, .6, .8, 1.0, 1.2):
        kv = 100*e_sqrt_X(ka, th, xi, v0, T)
        m, V = moments(ka, th, xi, v0, T)
        kvar = 100*sqrt(m/T); var_pts2 = 1e8*V/T**2
        bl = kvar - var_pts2/(8*kvar**3)
        print(f"xi {xi}: K_vol {kv:.9f}  BL {bl:.6f}  sd/mean {sqrt(V)/m:.4f}  Var int v {V:.13e}")
    m, V = moments(2., .04, .4, .09, 1.); print("v0 .09 Var", repr(V), "K_var", 100*sqrt(m))
    for xi in (.1, .4, .8, 1.2): print(" v0 .09 xi", xi, 100*e_sqrt_X(2., .04, xi, .09, 1.))
    for xi in (.1, .4, .8, 1.2): print(" T .25 xi", xi, 100*e_sqrt_X(2., .04, xi, .04, .25))
    for xi in (.4, .8): print(" kappa 1 xi", xi, 100*e_sqrt_X(1., .04, xi, .04, 1.))
    for N in (21, 63, 252):
        rat = sqrt(2/N)*exp(gammaln((N+1)/2) - gammaln(N/2)); print("chi ratio", N, repr(rat), "gap", 20*(1-rat), "BL", 20 - 2*400**2/N/(8*20**3))
    # capped: E[(X - c)+] by Bromwich: E[(c - X)+] = (1/pi) int_0^inf Re[L(z/T) e^{zc}/z^2] du, z = a + iu ; X = Y/T
    def cap(ka, th, xi, v0, T, c, a=None):
        a = 2.0/c if a is None else a
        def f(u):
            z = a + 1j*u
            return (np.exp(logL(z/T, ka, th, xi, v0, T) + z*c)/(z*z)).real
        I = integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-16, epsrel=1e-12)[0]
        put = I/pi
        EX = (th*T + (v0 - th)*(1 - exp(-ka*T))/ka)/T
        emin = c - put
        return EX - emin, emin
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for xi in (.4, .8, 1.2):
            cv, em = cap(2., .04, xi, .04, 1., .25); print("cap .25 xi", xi, "cap value", repr(cv), "E min", repr(em))
            for a in (1, 2, 5):
                print("    contour", a, cap(2., .04, xi, .04, 1., .25, a/.25)[0])
        for xi in (.4, .8, 1.2):
            print("cap .04 xi", xi, "E min", repr(cap(2., .04, xi, .04, 1., .04)[1]))
