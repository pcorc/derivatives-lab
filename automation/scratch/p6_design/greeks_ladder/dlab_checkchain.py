"""Read-only: Phase 5 check_chain on the 5% / 10% ladders and the injected variants (labelled dlab)."""
import numpy as np
import bsm_oracle as O
from dlab.diagnostics import check_chain, TolerancePolicy
S0, r, q, T = 745.38, 0.042, 0.0118, 1.0
L = S0; F = S0*np.exp((r-q)*T)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
def run(K, C, tag):
    rep = check_chain(S0, K, T, calls=C, r=r, q=q, policy=TolerancePolicy(mode="market"), measure="traded")
    bad = [(f.check_id, f.severity, getattr(f, "magnitude", None)) for f in rep.findings if f.severity != "pass"] if hasattr(rep, "findings") else rep
    print(tag, "passed" if not bad else bad[:6])
for step in (0.10, 0.05):
    K = np.round(np.arange(0.70, 1.50+1e-9, step), 10)*L; C = O.bs(S0, K, T, r, skew(K), q, 1)
    run(K, C, f"step {step}:")
K = np.round(np.arange(0.70, 1.50+1e-9, 0.05), 10)*L; C = O.bs(S0, K, T, r, skew(K), q, 1)
j = int(np.argmin(np.abs(K/L - 1.10))); Cb = C.copy(); Cb[j] += 3.0; run(K, Cb, "butterfly +3 @1.10L:")
k2 = int(np.argmin(np.abs(K/L - 1.20))); Cs = C.copy(); Cs[k2] = C[k2-1] + 0.5; run(K, Cs, "call spread @1.20L:")
