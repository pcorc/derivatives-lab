"""G01: OLS, classical / HC0 / HC1 / Newey-West HAC / cluster SEs on a deterministic hand example.
Two independent implementations (explicit loops vs matrix algebra). numpy/scipy only, no dlab."""
import numpy as np

np.set_printoptions(precision=12)

n = 20
t = np.arange(1, n + 1, dtype=float)
x1 = t / 10.0
x2 = np.cos(t)
e = 0.4 * np.sin(2.3 * t) + 0.1 * (-1.0) ** t
y = 1.0 + 0.5 * x1 - 0.3 * x2 + e
X = np.column_stack([np.ones(n), x1, x2])
k = X.shape[1]

# ---- implementation A: matrix
XtX = X.T @ X
XtXi = np.linalg.inv(XtX)
b = XtXi @ X.T @ y
u = y - X @ b
s2 = u @ u / (n - k)
V_cl = s2 * XtXi
Xu = X * u[:, None]
S0 = Xu.T @ Xu
V_hc0 = XtXi @ S0 @ XtXi
V_hc1 = V_hc0 * n / (n - k)


def nw_matrix(L):
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        G = Xu[l:].T @ Xu[:-l]
        S = S + w * (G + G.T)
    return XtXi @ S @ XtXi


# ---- implementation B: loops, scalar
def nw_loop(L):
    S = np.zeros((k, k))
    for i in range(n):
        for j in range(n):
            lag = abs(i - j)
            if lag <= L:
                w = 1.0 - lag / (L + 1.0)
                S += w * np.outer(X[i] * u[i], X[j] * u[j])
    return XtXi @ S @ XtXi


# cluster: groups of 4 consecutive obs -> G = 5
g = np.repeat(np.arange(5), 4)
G = 5


def cluster_matrix():
    S = np.zeros((k, k))
    for c in range(G):
        m = g == c
        sc = X[m].T @ u[m]
        S += np.outer(sc, sc)
    V = XtXi @ S @ XtXi
    corr = G / (G - 1.0) * (n - 1.0) / (n - k)
    return V, V * corr


def cluster_loop():
    S = np.zeros((k, k))
    for i in range(n):
        for j in range(n):
            if g[i] == g[j]:
                S += u[i] * u[j] * np.outer(X[i], X[j])
    return XtXi @ S @ XtXi


print("beta", b)
print("SE classical", np.sqrt(np.diag(V_cl)))
print("SE HC0", np.sqrt(np.diag(V_hc0)))
print("SE HC1", np.sqrt(np.diag(V_hc1)))
for L in (0, 1, 2, 3):
    A = nw_matrix(L)
    B = nw_loop(L)
    print(f"NW L={L} SE", np.sqrt(np.diag(A)), " max|A-B|/max|A|", np.max(np.abs(A - B)) / np.max(np.abs(A)))
    print(f"   with n/(n-k) corr SE", np.sqrt(np.diag(A * n / (n - k))))
Vc_raw, Vc = cluster_matrix()
print("cluster raw SE", np.sqrt(np.diag(Vc_raw)), "loop diff", np.max(np.abs(Vc_raw - cluster_loop())))
print("cluster CR1 (G/(G-1)(n-1)/(n-k)) SE", np.sqrt(np.diag(Vc)))
print("NW(0) == HC0 ?", np.max(np.abs(nw_matrix(0) - V_hc0)))
R2 = 1 - u @ u / np.sum((y - y.mean()) ** 2)
print("R2", R2, "adj R2", 1 - (1 - R2) * (n - 1) / (n - k))

# VIF of x1, x2 (auxiliary regressions on the other regressors with a constant)
for j, name in ((1, "x1"), (2, "x2")):
    others = [c for c in range(k) if c != j]
    bj, *_ = np.linalg.lstsq(X[:, others], X[:, j], rcond=None)
    r = X[:, j] - X[:, others] @ bj
    R2j = 1 - r @ r / np.sum((X[:, j] - X[:, j].mean()) ** 2)
    print("VIF", name, 1 / (1 - R2j))
# condition numbers
ev = np.linalg.eigvalsh(XtX)
print("cond(X'X)^(1/2) unscaled (statsmodels condition_number)", np.sqrt(ev.max() / ev.min()))
Xs = X / np.linalg.norm(X, axis=0)
sv = np.linalg.svd(Xs, compute_uv=False)
print("Belsley scaled cond", sv.max() / sv.min())

# NW lag rules
for nn in (20, 100, 250, 252, 500, 1000, 2500, 5000):
    print(nn, "NW94 floor(4(n/100)^(2/9))=", int(np.floor(4 * (nn / 100) ** (2 / 9))),
          " SW floor(0.75 n^(1/3))=", int(np.floor(0.75 * nn ** (1 / 3))),
          " Schwert floor(12(n/100)^(1/4))=", int(np.floor(12 * (nn / 100) ** 0.25)))
