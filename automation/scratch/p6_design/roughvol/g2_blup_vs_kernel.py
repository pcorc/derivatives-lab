"""Exact prediction-error variance of the E11 bucket kernel vs the discrete BLUP (Gaussian log-vol, nu=1).

Variogram form: for level weights w (sum 1) predicting Y_{t+D} from Y_t..Y_{t-K+1},
  Var(e) = sum_j w_j G(D+j) - 1/2 sum_j sum_k w_j w_k G(|j-k|),   G(n) = E[(Y_{s+n}-Y_s)^2].
Point-sampled fBM: G(n) = n^{2H}.  Daily-averaged fBM: G(n) = g(n+1)-2g(n)+g(n-1) - 2 g(1),
  g(x) = |x|^{2H+2}/((2H+1)(2H+2)).
BLUP: increments are stationary with c(m) = 1/2[G(m+1)+G(|m-1|)-2G(m)]; predict the sum of the next D
increments from the last L; MSE = G(D) - b' C^{-1} b (Levinson via scipy.linalg.solve_toeplitz).
"""
import numpy as np
from scipy import special as sp, linalg

def G_point(n, H):
    return np.abs(np.asarray(n, float)) ** (2 * H)

def G_avg(n, H):
    n = np.abs(np.asarray(n, float))
    g = lambda x: np.abs(x) ** (2 * H + 2) / ((2 * H + 1) * (2 * H + 2))
    out = g(n + 1) - 2 * g(n) + g(n - 1) - 2 * g(1.0)
    return np.where(n == 0, 0.0, out)

def W(x, H):
    return sp.betainc(0.5 - H, 0.5 + H, x / (1 + x))

def Wc(x, H):
    return sp.betainc(0.5 + H, 0.5 - H, 1 / (1 + np.asarray(x, float)))

def kernel_left(H, D, K):
    k = np.arange(K)
    w = Wc(k / D, H) - Wc((k + 1) / D, H)
    return w / w.sum()

def kernel_centered(H, D, K):
    # bucket k covers u in [(k-1/2)/D, (k+1/2)/D), bucket 0 = [0, 1/(2D))
    k = np.arange(K)
    lo = np.maximum((k - 0.5) / D, 0.0)
    hi = (k + 0.5) / D
    w = Wc(lo, H) - Wc(hi, H)
    return w / w.sum()

def mse_weights(w, D, G, H):
    K = w.size
    j = np.arange(K)
    t1 = np.sum(w * G(D + j, H))
    col = G(j, H)
    Tw = linalg.matmul_toeplitz((col, col), w)
    return t1 - 0.5 * w @ Tw

def mse_blup(D, L, G, H):
    m = np.arange(L + D + 2)
    Gm = G(m, H)
    def c(mm):
        mm = np.abs(mm)
        return 0.5 * (G(mm + 1, H) + G(np.abs(mm - 1), H) - 2 * G(mm, H))
    col = c(np.arange(L))
    # b_m = sum_{i=1..D} Cov(incr_{t+i}, incr_{t-m}) = sum_i c(i+m)
    b = np.zeros(L)
    for i in range(1, D + 1):
        b += c(np.arange(L) + i)
    a = linalg.solve_toeplitz((col, col), b)
    return G(D, H) - b @ a

H = 0.14
print("H=0.14, nu=1. MSE/D^{2H} for point-sampled fBM (paper's E11 on daily point values)")
for D in (1, 5, 20):
    s = D ** (2 * H)
    out = [f"D={D}:"]
    for L in (1000, 8000):
        out.append(f"BLUP L={L}: {mse_blup(D, L, G_point, H)/s:.4f}")
    for K in (500, 1000, 8000):
        out.append(f"left K={K}: {mse_weights(kernel_left(H, D, K), D, G_point, H)/s:.4f}")
    out.append(f"centered K=1000: {mse_weights(kernel_centered(H, D, 1000), D, G_point, H)/s:.4f}")
    print("  ".join(out))
print(f"c(H)={np.exp(sp.gammaln(1.5-H)-sp.gammaln(H+.5)-sp.gammaln(2-2*H)):.4f}")

print("\nDaily-averaged fBM proxy (Gaussian analogue of steps_per_day>1 with a full-day average): raw MSE and ratio to BLUP")
for D in (1, 5, 20):
    bl = mse_blup(D, 8000, G_avg, H)
    lk = mse_weights(kernel_left(H, D, 1000), D, G_avg, H)
    ck = mse_weights(kernel_centered(H, D, 1000), D, G_avg, H)
    lk8 = mse_weights(kernel_left(H, D, 8000), D, G_avg, H)
    print(f"D={D}: BLUP L=8000 {bl:.5f}; left K=1000 {lk:.5f} (x{lk/bl:.4f}); left K=8000 {lk8:.5f} (x{lk8/bl:.4f}); centered K=1000 {ck:.5f} (x{ck/bl:.4f})")
print("\nPoint-sampled, same raw-MSE view:")
for D in (1, 5, 20):
    bl = mse_blup(D, 8000, G_point, H)
    lk = mse_weights(kernel_left(H, D, 1000), D, G_point, H)
    print(f"D={D}: BLUP {bl:.5f}; left K=1000 {lk:.5f} (x{lk/bl:.4f})")
# H=0.10
H = 0.10
print("\nH=0.10 point-sampled MSE/D^{2H}:")
for D in (1, 5, 20):
    s = D ** (2 * H)
    print(f"D={D}: BLUP L=8000 {mse_blup(D, 8000, G_point, H)/s:.4f}  left K=1000 {mse_weights(kernel_left(H, D, 1000), D, G_point, H)/s:.4f}  c={np.exp(sp.gammaln(1.5-H)-sp.gammaln(H+.5)-sp.gammaln(2-2*H)):.4f}")
