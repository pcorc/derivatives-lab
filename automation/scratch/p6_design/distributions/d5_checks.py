"""Δ/Γ formula convergence, deep-OTM relative accuracy, truncation-edge diagnostics (numpy/scipy only)."""
import math
import numpy as np
from scipy import stats

from d3_pricing import (Laplace, Mixture, Normal, TruncT, bs, laplace_price, law_price, quad)

S, T, r, q, sig, K = 100.0, 0.5, 0.03, 0.01, 0.2, 110.0
F = S * math.exp((r - q) * T)
DF = math.exp(-r * T)
s = sig * math.sqrt(T)

print("=== Laplace Delta / Gamma vs FD with shrinking h (closed-form prices) ===")
beta = s / math.sqrt(2)
mu = math.log1p(-beta**2)
k = math.log(K / F)
I1 = math.exp(k - (k - mu) / beta) / (2 * (1 - beta))
Delta = math.exp(-q * T) * I1
fX = math.exp(-abs(k - mu) / beta) / (2 * beta)
Gamma = DF * K * fX / S**2
for rel in (1e-2, 1e-3, 1e-4):
    h = rel * S
    Cp, C0, Cm = (laplace_price(S + h, K, T, r, sig, q), laplace_price(S, K, T, r, sig, q),
                  laplace_price(S - h, K, T, r, sig, q))
    print(f"  h={rel:g}S: dDelta={(Cp-Cm)/(2*h)-Delta:+.3e}  dGamma={(Cp-2*C0+Cm)/h**2-Gamma:+.3e}")
print(f"  Delta={Delta:.15f} Gamma={Gamma:.15f}")

print("=== Mixture Gamma formula vs FD (law price; shape fixed) ===")
mix = Mixture(1.0, -0.05, 0.1, 0.2, 0.5)
st = mix.s_nat / math.sqrt(T)
mu_m = -mix.logmgf(mix.s_nat)
k = math.log(K / F)
fXm = math.exp(mix.logpdf((k - mu_m) / mix.s_nat)) / mix.s_nat
G = DF * K * fXm / S**2
h = 1e-3 * S
C = [law_price(mix, S + j * h, K, T, r, st, q) for j in (-1, 0, 1)]
print(f"  Gamma formula={G:.12f} FD(h=1e-3 S)={(C[0]-2*C[1]+C[2])/h**2:.12f}")

print("=== Deep-OTM relative accuracy of direct quadrature (Normal law) vs BS ===")
for K_, right in ((30.0, "put"), (40.0, "put"), (50.0, "put"), (200.0, "call"), (250.0, "call"), (300.0, "call")):
    a = law_price(Normal(), S, K_, T, r, sig, q, right)
    b = bs(S, K_, T, r, sig, q, right)
    print(f"  K={K_} {right}: bs={b:.6e} law={a:.6e} rel err={(a-b)/b if b else float('nan'):+.2e}")

print("=== Truncation edge diagnostic: share-measure mass of the outermost sd, P^share(Z in [c-1, c]) ===")
for (nu, c, sigma, TT) in ((4.0, 10.0, 0.2, 0.5), (3.0, 10.0, 0.2, 0.5), (4.0, 10.0, 0.4, 2.0), (3.0, 10.0, 0.4, 2.0),
                           (3.0, 20.0, 0.4, 2.0), (2.05, 10.0, 0.2, 0.5)):
    law = TruncT(nu, c)
    ss = sigma * math.sqrt(TT)
    m = -law.logmgf(ss)
    edge = quad(lambda z: math.exp(m + ss * z + law.logpdf(z)), c - 1.0, c)
    qedge = quad(lambda z: math.exp(law.logpdf(z)), c - 1.0, c)
    print(f"  nu={nu} c={c} s={ss:.4f}: P^share(edge sd)={edge:.3e}  P^Q(edge sd)={qedge:.3e}  lnM_Z(s)-s^2/2={-m - ss*ss/2:+.3e}")
