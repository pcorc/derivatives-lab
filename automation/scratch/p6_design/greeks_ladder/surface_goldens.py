"""GreekSurface goldens: Helvia trio magnitudes (GV-08), tau_min in ACT/365F minutes, GV-03 scalings,
package aggregation (Ticket-A mock structure) at a grid cell. numpy/scipy only."""
import numpy as np
from scipy.optimize import minimize_scalar
import bsm_oracle as O

# ---------------- tau_min
TAU_MIN_1MIN = 1.0 / (365.0 * 24 * 60)
print("tau_min (1 minute, ACT/365F) =", repr(TAU_MIN_1MIN))
print("one trading-session hour 1/(252*6.5) =", 1 / (252 * 6.5), " 1 calendar hour =", 1 / 8760)

# ---------------- Helvia: short 1000, K 7500, sigma .18, r = b = 0, m_o 100, m_f 50, A 252
K, sig, r, q = 7500.0, 0.18, 0.0, 0.0
n, mo, mf, A = -1000.0, 100.0, 50.0, 252.0
N = n * mo
S = np.linspace(7200, 7800, 241)
for nt in (120, 240):
    sess = np.geomspace(1, 60, nt)
    SS, NS = np.meshgrid(S, sess, indexing="ij")
    tau = NS / A                          # trading-time tau (GV-08 convention)
    g = O.greeks(SS, K, tau, r, sig, q, 1)
    volga_k = N * g["volga"] * 0.01 * 0.01 / 1000.0         # $k per vol point
    vanna_es = N * g["vanna"] * 0.01 / mf                   # ES per vol point
    charm_es = N * g["charm"] / A / mf                      # ES per session
    i, j = np.unravel_index(np.argmin(volga_k), volga_k.shape)
    print(f"grid 241x{nt}: volga min {volga_k.min():.4f} $k at S={SS[i, j]:.1f}, sessions={NS[i, j]:.3f}; "
          f"vanna [{vanna_es.min():.4f}, {vanna_es.max():.4f}] ES/vp; "
          f"charm@1 session [{charm_es[:, 0].min():.3f}, {charm_es[:, 0].max():.3f}] ES/session")
# continuous optimum of volga at S=7800 over sessions in [1,60]
f = lambda s: float(N * O.greeks(7800.0, K, s / A, r, sig, q, 1)["volga"] * 1e-4 / 1000)
res = minimize_scalar(f, bounds=(1, 60), method="bounded", options={"xatol": 1e-10})
print("continuous volga min at S=7800:", res.fun, "at sessions", res.x)
# unbounded-S volga extreme vs sessions (GV-08/GV-17)
for s_ in (1, 5, 10, 20, 60):
    fS = lambda x: float(N * O.greeks(x, K, s_ / A, r, sig, q, 1)["volga"] * 1e-4 / 1000)
    rr = minimize_scalar(fS, bounds=(K, K * 1.5), method="bounded", options={"xatol": 1e-8})
    print(f"  sessions {s_}: volga extreme {rr.fun:.3f} $k at S={rr.x:.1f}")

# ---------------- GV-03: vanna bounded, charm max grows like 1/tau
for s_ in (1.0, 0.1, 0.01):
    tau = s_ / A
    Sg = np.linspace(7000, 8000, 400001)
    g = O.greeks(Sg, K, tau, r, sig, q, 1)
    gk = O.greeks(K, K, tau, r, sig, q, 1)
    print(f"sessions {s_}: max|vanna| {np.abs(g['vanna']).max():.4f} (phi(1)/sigma={0.24197072451914337/sig:.4f}); "
          f"vanna(S=K) {float(gk['vanna']):.5f}; charm(S=K) {float(gk['charm']):.4f}; max|charm| {np.abs(g['charm']).max():.2f}; "
          f"gamma(S=K) {float(gk['gamma']):.6f}")

# ---------------- tau_min clamp at the Helvia ATM: values at tau_min (1 minute)
for tmin in (TAU_MIN_1MIN, 1 / (252 * 6.5 * 60)):
    gk = O.greeks(K, K, tmin, r, sig, q, 1)
    print(f"tau={tmin:.6e}: at S=K gamma {float(gk['gamma']):.6e}, charm {float(gk['charm']):.6e}, "
          f"color {float(gk['color']):.6e}, vanna {float(gk['vanna']):.6e}, speed {float(gk['speed']):.6e}")
    # off-strike: 1% away
    g1 = O.greeks(K * 1.01, K, tmin, r, sig, q, 1)
    print(f"    S=1.01K gamma {float(g1['gamma']):.3e} (d1={float(g1['d1']):.1f})")
