"""P6 smiles, Greeks, parity, truncation sensitivity, raw-t divergence, MC check (numpy/scipy only)."""
import math
import numpy as np
from scipy import integrate, optimize, special, stats

from d3_pricing import (Laplace, Mixture, Normal, TruncT, bs, laplace_price, law_price, merton, quad)

S, T, r, q = 100.0, 0.5, 0.03, 0.01


def iv(price, K, right="call", S=S, T=T, r=r, q=q):
    f = lambda v: bs(S, K, T, r, v, q, right) - price
    return optimize.brentq(f, 1e-6, 5.0, xtol=1e-15, rtol=1e-15, maxiter=500)


print("=== Smiles (S=100, T=.5, r=.03, q=.01, sigma=.2); k = ln(K/F) ===")
F = S * math.exp((r - q) * T)
ks = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
laws = [("normal", Normal()), ("laplace", Laplace()), ("t_trunc nu=4 c=10", TruncT(4.0, 10.0)),
        ("t_trunc nu=3 c=10", TruncT(3.0, 10.0))]
mix = Mixture(1.0, -0.05, 0.1, 0.2, 0.5)
for name, law in laws:
    out = []
    for k in ks:
        K = F * math.exp(k)
        right = "call" if k >= 0 else "put"
        p = law_price(law, S, K, T, r, 0.2, q, right)
        out.append(iv(p, K, right))
    print(f"  {name:20s} IV(k) =", np.round(out, 10))
# mixture at its total sigma
sig_tot = mix.s_nat / math.sqrt(T)
out = []
for k in ks:
    K = F * math.exp(k)
    right = "call" if k >= 0 else "put"
    p = law_price(mix, S, K, T, r, sig_tot, q, right)
    out.append(iv(p, K, right))
print(f"  {'mixture(sig_tot=%.6f)' % sig_tot:20s} IV(k) =", np.round(out, 10))
# Normal-law flatness on a dense grid
dev = 0.0
for K in np.linspace(60, 160, 41):
    right = "call" if K >= F else "put"
    p = law_price(Normal(), S, K, T, r, 0.2, q, right)
    dev = max(dev, abs(iv(p, K, right) - 0.2))
print("  Normal-law smile max |IV - sigma| on K in [60,160] (41 strikes):", dev)

print("=== Laplace: asymmetry of the smile in k for a symmetric Z (closed-form prices) ===")
for k in (0.1, 0.2, 0.3):
    Kp, Km = F * math.exp(k), F * math.exp(-k)
    ivp = iv(laplace_price(S, Kp, T, r, 0.2, q, "call"), Kp, "call")
    ivm = iv(laplace_price(S, Km, T, r, 0.2, q, "put"), Km, "put")
    print(f"  k=+-{k}: IV(+k)={ivp:.12f} IV(-k)={ivm:.12f} diff={ivp-ivm:.3e}")
print("  ATM-forward Laplace IV:", iv(laplace_price(S, F, T, r, 0.2, q, "call"), F, "call"))

print("=== Price differences vs BS (D2): Laplace, call side ===")
for K in (70, 85, 100, 115, 130):
    right = "call" if K >= F else "put"
    a = laplace_price(S, K, T, r, 0.2, q, right)
    b = bs(S, K, T, r, 0.2, q, right)
    print(f"  K={K} {right}: laplace={a:.12f} bs={b:.12f} diff={a-b:+.6f} rel={(a-b)/b:+.4f}")

print("=== Put-call parity / cancellation: deep OTM put, Normal law (K=40) ===")
K = 40.0
DF = math.exp(-r * T)
c = law_price(Normal(), S, K, T, r, 0.2, q, "call")
p_direct = law_price(Normal(), S, K, T, r, 0.2, q, "put")
p_parity = c - DF * (F - K)
p_bs = bs(S, K, T, r, 0.2, q, "put")
print(f"  BS put={p_bs:.6e} direct={p_direct:.6e} via parity={p_parity:.6e}")
print(f"  parity residual of direct pair: {c - p_direct - DF*(F-K):.3e}")

print("=== Greeks: Laplace closed form, S=100,K=110,T=.5,r=.03,q=.01,sigma=.2 ===")
lap = Laplace()
K = 110.0
s = 0.2 * math.sqrt(T)
beta = s / math.sqrt(2)
mu = math.log1p(-beta**2)
k = math.log(K / F)
fX = math.exp(-abs(k - mu) / beta) / (2 * beta)
Gamma = DF * K * fX / S**2
I1 = math.exp(k - (k - mu) / beta) / (2 * (1 - beta)) if k >= mu else None
Delta = math.exp(-q * T) * I1
h = 1e-3 * S
C0 = laplace_price(S, K, T, r, 0.2, q)
Cp = laplace_price(S + h, K, T, r, 0.2, q)
Cm = laplace_price(S - h, K, T, r, 0.2, q)
print(f"  Delta formula={Delta:.12f} FD={(Cp-Cm)/(2*h):.12f}")
print(f"  Gamma formula={Gamma:.12f} FD={(Cp-2*C0+Cm)/h**2:.12f}")
# homogeneity S^2 Gamma = K^2 C_KK
hk = 1e-3 * K
CKK = (laplace_price(S, K + hk, T, r, 0.2, q) - 2 * C0 + laplace_price(S, K - hk, T, r, 0.2, q)) / hk**2
print(f"  S^2 Gamma={S*S*Gamma:.10f}  K^2 C_KK(FD)={K*K*CKK:.10f}")
# scale-vega: analytic nu = DF F sqrt(T) int_{zk}^inf e^{mu+sz}(z + mu'(s)) f_Z dz,  mu'(s) = -M'(s)/M(s)
mup = -s / (1 - s * s / 2)  # d/ds ln(1 - s^2/2)
zk = (k - mu) / s
vega_an = DF * F * math.sqrt(T) * quad(lambda z: math.exp(mu + s * z + lap.logpdf(z)) * (z + mup), zk, 60.0, points=None)
hs = 1e-5
vega_fd = (laplace_price(S, K, T, r, 0.2 + hs, q) - laplace_price(S, K, T, r, 0.2 - hs, q)) / (2 * hs)
print(f"  scale-vega analytic={vega_an:.12f} FD={vega_fd:.12f}; BS vega at sigma=.2: "
      f"{S*math.exp(-q*T)*stats.norm.pdf((math.log(F/K)+0.02*T/2*2)/s)*math.sqrt(T):.6f}")
# Normal law: analytic vega formula reduces to BS vega
nl = Normal()
mu_n = -0.5 * s * s
zk_n = (k - mu_n) / s
vega_n = DF * F * math.sqrt(T) * quad(lambda z: math.exp(mu_n + s * z + nl.logpdf(z)) * (z - s), zk_n, 60.0)
d1 = (math.log(F / K) + 0.5 * s * s) / s
print(f"  Normal-law analytic vega={vega_n:.14f} BS vega={DF*F*stats.norm.pdf(d1)*math.sqrt(T):.14f}")

print("=== E[S_T] = F and mass by quadrature (truncated t nu=3, c=10; Laplace s=1.3) ===")
tt = TruncT(3.0, 10.0)
s = 0.2 * math.sqrt(T)
mu = -tt.logmgf(s)
print("  t_trunc: mass", quad(lambda z: math.exp(tt.logpdf(z)), -10, 10, points=[0.0]),
      " E[e^X]", quad(lambda z: math.exp(mu + s * z + tt.logpdf(z)), -10, 10, points=[0.0]))
print("  t_trunc nu=3 c=10 internals: a_pre=", tt.a, " rescale k=", tt.k, " M_Z(s=0.1414)=", math.exp(tt.logmgf(s)),
      " vs normal e^{s^2/2}=", math.exp(s * s / 2))

print("=== Truncation sensitivity (U9): S=100, r=q=0, T=2, sigma=0.4 (s=0.566); reading B ===")
for nu in (3.0, 4.0):
    for c in (5.0, 10.0, 20.0):
        law = TruncT(nu, c)
        vals = [law_price(law, 100, K, 2.0, 0.0, 0.4, 0.0, "call") for K in (100, 200, 400)]
        print(f"  nu={nu} c={c}: C(K=100,200,400) = {np.round(vals, 10)}  ln M_Z(s)={law.logmgf(0.4*math.sqrt(2)):.10f}")
print("  BS:", [round(bs(100, K, 2.0, 0.0, 0.4, 0.0), 10) for K in (100, 200, 400)])

print("=== Raw standardized t: E[e^{sZ}] over [-L, L] diverges (nu=4, s=0.1414) ===")
nu = 4.0
sc = math.sqrt((nu - 2) / nu)
lp = lambda z: stats.t.logpdf(z / sc, nu) - math.log(sc)
for L in (10, 50, 100, 200, 400):
    val = quad(lambda z: math.exp(s * z + lp(z)), -L, L, points=[0.0])
    print(f"  L={L}: {val:.6e}")

print("=== Monte Carlo check of the truncated-t price via inverse-transform sampling, seed 0 ===")
rng = np.random.default_rng(0)
tt = TruncT(4.0, 10.0)
n = 2_000_000
Fm = stats.t.cdf(-tt.a / tt.sc, 4.0)
u = rng.uniform(Fm, 1 - Fm, size=n)
z = stats.t.ppf(u, 4.0) * tt.sc * tt.k
print("  sample mean, var, max|z|:", z.mean(), z.var(), np.abs(z).max())
s = 0.2 * math.sqrt(T)
mu = -tt.logmgf(s)
ST = F * np.exp(mu + s * z)
pay = math.exp(-r * T) * np.maximum(ST - 110.0, 0.0)
print(f"  MC call K=110: {pay.mean():.6f} +- {pay.std(ddof=1)/math.sqrt(n):.6f}; quad: {law_price(tt, S, 110.0, T, r, 0.2, q):.10f}")
print(f"  MC E[S_T]/F - 1: {ST.mean()/F - 1:.2e} +- {ST.std(ddof=1)/math.sqrt(n)/F:.2e}")
