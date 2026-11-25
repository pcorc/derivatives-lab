"""Compact cancellation-free Laplace OTM forms vs the two-term closed form; Lee wing check (numpy only)."""
import math
from d3_pricing import laplace_price
S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
F = S * math.exp((r - q) * T); DF = math.exp(-r * T); s = sig * math.sqrt(T)
beta = s / math.sqrt(2); mu = math.log1p(-beta * beta)
for K in (40.0, 70.0, 99.0, 101.0, 110.0, 130.0, 300.0):
    k = math.log(K / F)
    if k >= mu:
        c = DF * K * beta * math.exp(-(k - mu) / beta) / (2 * (1 - beta)); p = c - DF * (F - K)
    else:
        p = DF * K * beta * math.exp((k - mu) / beta) / (2 * (1 + beta)); c = p + DF * (F - K)
    c2, p2 = laplace_price(S, K, T, r, sig, q, "call"), laplace_price(S, K, T, r, sig, q, "put")
    print(f"K={K}: compact call={c:.15e} put={p:.15e} | two-term call={c2:.15e} put={p2:.15e}")
print("mu =", mu, " beta =", beta, " p* (right Lee) =", 1 / beta - 1, " q* (left) =", 1 / beta)
pst, qst = 1 / beta - 1, 1 / beta
print("Lee right-wing slope limit sigma^2 T/k:", 2 - 4 * (math.sqrt(pst * pst + pst) - pst),
      " left:", 2 - 4 * (math.sqrt(qst * qst + qst) - qst))
