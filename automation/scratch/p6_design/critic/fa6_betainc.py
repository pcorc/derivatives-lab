"""RF5 kernel masses via betainc on both scipy versions vs the contract goldens (G09/G10, rel 1e-12)."""
import numpy as np, scipy
from scipy.special import betainc
print("scipy", scipy.__version__)
def w(H, D, K):
    k = np.arange(K + 1)
    Wc = betainc(0.5 + H, 0.5 - H, 1.0 / (1.0 + k / D))
    return Wc[:-1] - Wc[1:]
G09 = {1: [0.6613144501, 0.0933234174, 0.0467125117, 0.0290299012, 0.0201410559, 0.0149558043],
       5: [0.4268852787, 0.0984686647, 0.0605337810, 0.0428531669, 0.0325735587, 0.0258878494],
       20: [0.2686075081, 0.0718774426, 0.0488412155, 0.0375591124, 0.0306243211, 0.0258555477]}
G10 = {(0.14, 1): 0.9945916309, (0.14, 5): 0.9848737620, (0.14, 20): 0.9634797408,
       (0.10, 1): 0.9920064000, (0.10, 5): 0.9790359764, (0.10, 20): 0.9521046302}
for D, g in G09.items():
    v = w(0.14, D, 6)
    print("G09 D", D, "max rel err vs 10-dp golden:", float(np.max(np.abs(v / np.array(g) - 1))))
for (H, D), g in G10.items():
    raw = betainc(0.5 - H, 0.5 + H, (1000 / D) / (1 + 1000 / D))
    tele = w(H, D, 1000).sum()
    print(f"G10 H {H} D {D}: raw {raw:.12f} telescoped {tele:.12f} rel(raw/golden-1) {raw/g-1:+.1e} rel(tele/raw-1) {tele/raw-1:+.1e}")
np.save(f"fa6_w_{scipy.__version__}.npy", np.concatenate([w(0.14, D, 1000) for D in (1, 5, 20)] + [w(0.10, D, 1000) for D in (1, 5, 20)]))
