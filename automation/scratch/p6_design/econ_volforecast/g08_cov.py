"""G08: covariance goldens: sample cov (loop vs matrix), EWMA covariance recursion (diagonal == univariate
EWMA), eigen-clip PSD repair, Bartlett long-run covariance (vector) vs scalar DM/KPSS forms."""
import numpy as np

np.set_printoptions(precision=12, suppress=False)
t = np.arange(1, 31, dtype=float)
R = np.column_stack([0.01 * np.sin(0.7 * t), 0.008 * np.cos(1.3 * t) + 0.002 * np.sin(0.3 * t),
                     0.012 * np.sin(0.7 * t + 0.5) - 0.003 * np.cos(2.1 * t)])
n, N = R.shape
m = R.mean(0)
S_loop = np.zeros((N, N))
for i in range(n):
    d = R[i] - m
    S_loop += np.outer(d, d)
S1 = S_loop / (n - 1)
print("sample cov ddof=1:\n", S1)
print("max |loop - np.cov|:", np.max(np.abs(S1 - np.cov(R.T, ddof=1))))
C = S1 / np.sqrt(np.outer(np.diag(S1), np.diag(S1)))
print("corr:\n", C)

# EWMA covariance: Sigma_{t+1|t} = lam Sigma_{t|t-1} + (1-lam) r_t r_t', Sigma_{1|0} = backcast matrix
lam = 0.94
tau = min(75, n)
w = lam ** np.arange(tau); w /= w.sum()
B = (R[:tau] * w[:, None]).T @ R[:tau]
Sig = B.copy()
for i in range(n):
    Sig = lam * Sig + (1 - lam) * np.outer(R[i], R[i])
print("EWMA cov forecast for t = n+1 (zero mean, backcast init):\n", Sig)
# univariate EWMA on column 0 with the same convention
s2 = B[0, 0]
for i in range(n):
    s2 = lam * s2 + (1 - lam) * R[i, 0] ** 2
print("diag[0] vs univariate EWMA:", Sig[0, 0], s2, " diff", Sig[0, 0] - s2)

# PSD repair: an invalid 'correlation' matrix
A = np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])
ev, V = np.linalg.eigh(A)
print("eigvals of A:", ev)
floor = 0.0
evc = np.maximum(ev, floor)
Ar = (V * evc) @ V.T
print("clip at 0 -> eigs", np.linalg.eigvalsh(Ar), " max |dA|", np.max(np.abs(Ar - A)), " sum clipped", np.sum(evc - ev))
dd = np.sqrt(np.diag(Ar))
Arc = Ar / np.outer(dd, dd)
print("clipped then rescaled to unit diagonal:\n", Arc, "\n eigs", np.linalg.eigvalsh(Arc))
fl = 1e-12 * np.trace(A) / 3
print("MK.C03 floor 1e-12*trace/N =", fl)


# long-run covariance, Bartlett, divide by n, demeaned
def lrcov(X, L, demean=True):
    X = np.atleast_2d(np.asarray(X, float).T).T if np.ndim(X) == 1 else np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n = X.shape[0]
    Z = X - X.mean(0) if demean else X
    Om = Z.T @ Z / n
    for l in range(1, L + 1):
        G = Z[l:].T @ Z[:-l] / n
        Om += (1 - l / (L + 1)) * (G + G.T)
    return Om


Om = lrcov(R, 3)
print("long-run cov (Bartlett L=3, /n, demeaned):\n", Om)
d = R[:, 0] - R[:, 1]
print("scalar lrv of d (L=3):", lrcov(d[:, None], 3)[0, 0], " = Om00+Om11-2Om01:", Om[0, 0] + Om[1, 1] - 2 * Om[0, 1])
