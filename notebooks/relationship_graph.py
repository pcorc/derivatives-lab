# %% [markdown]
# # Track D relationship graph, A10 verification, D5 and the Track D dashboard
#
# A `# %%` script (VS Code / Jupytext "percent" cells) that runs top to bottom headless and builds the GREEKS
# Phase 4 Track D figures from `dlab.distributions` (catalog, relationships, sampling) and `dlab.viz.dgraph`:
#
# 1. the A10 verification of all 44 edges of the relationship graph (ERRATA GV-32 methods: exact pmf identities
#    for the 7 discrete edges, exact sup-CDF distances along k = 10, 100, 1000 for the 10 limit edges, one-sample
#    KS for the 27 continuous edges / 28 statements at Bonferroni m = 28), with the edge-39 negative control
#    (the printed e^{−λX} fails at λ = 2, ERRATA GV-31);
# 2. the graph (Image 1) on its fixed layout with the verdicts: `dg_graph.png`;
# 3. D5, chart edge 11 in pricing form: CRR vs Black-Scholes at the money (`dg_d5.png`) and off the money with
#    the envelope (`dg_d5_otm.png`; ERRATA GV-33), plus the exact edge-11 Kolmogorov distances;
# 4. the Track D cause → effect dashboard (`dg_dashboard.png`): the law and its edges → D1 densities, D2 price
#    differences, D3 smiles, D4 Greek profiles, D5 convergence.
#
# Figures go to `$DLAB_FIGURE_DIR`, or `docs/figures/distributions/` by default (shared with the Phase 6
# `distributions_lab.py` notebook: every file written here starts with `dg_`; nothing is ever deleted).
# `DLAB_RELATIONSHIP_GRAPH_QUICK=1` runs reduced sizes (the non-slow smoke test). Every number printed comes from
# `dlab` at run time. Needs the [plot] extra (matplotlib).
#
# Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8, §3.10, §4.1, §4.5 (D1-D5), §6 A10, §8 Phase 4; Phase 8
# interface contract §0.3 DG1-DG3, DG5, FG2, §9; specs/COMPONENT_CATALOG.md GV.C16; ERRATA GV-13, GV-31, GV-32,
# GV-33.

# %%
from __future__ import annotations

import os
import pathlib
import sys
import time

try:                                   # a Windows cp1252 console cannot encode σ, λ, Δ, Γ
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, ValueError, OSError):
    pass

import matplotlib

matplotlib.use("Agg")                  # headless

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from dlab.distributions import relationships as rel  # noqa: E402
from dlab.distributions.sampling import verify_graph  # noqa: E402
from dlab.viz import dgraph as vg  # noqa: E402
from dlab.viz import distributions as vd  # noqa: E402
from dlab.viz.attribution import save_figure  # noqa: E402


def _repo_root() -> pathlib.Path:
    try:
        return pathlib.Path(__file__).resolve().parents[1]
    except NameError:                  # run cell by cell in an interactive window
        cwd = pathlib.Path.cwd()
        return cwd.parent if cwd.name == "notebooks" else cwd


OUT = pathlib.Path(os.environ.get("DLAB_FIGURE_DIR")
                   or _repo_root() / "docs" / "figures" / "distributions")
QUICK = os.environ.get("DLAB_RELATIONSHIP_GRAPH_QUICK", "").strip() not in ("", "0")
SEED = 20261129
N_KS = 20_000 if QUICK else 100_000
D5_ATM_N = (10, 20, 40) if QUICK else (25, 50, 100, 200)
D5_OTM_N = (25, 50, 100) if QUICK else (50, 100, 200, 400)
T0 = time.perf_counter()


def rule(title: str) -> None:
    print()
    print(title)
    print("=" * len(title))


def save(fig, name: str) -> None:
    path = save_figure(fig, OUT / name)
    plt.close(fig)
    print(f"wrote {name} ({path.stat().st_size:,} bytes)")


print(f"mode: {'quick (reduced sizes)' if QUICK else 'full'}; KS n {N_KS}, seed {SEED}")

# %% [markdown]
# ## 1. A10: the 44 edges
#
# Graph facts first (ERRATA GV-13: 21 nodes, 44 edges), then one verdict per edge on independent child streams
# `make_rng(seed).spawn(44)` (contract DG2).

# %%
rule("graph")
g = rel.relationship_graph()
print(f"nodes {len(g.nodes)}, edges {len(g.edges)}; types {dict(g.type_counts)}; methods {dict(g.methods)}")
print(f"degree Exponential {g.degree['Exponential']}, Normal {g.degree['Normal']}, "
      f"ChiSquared {g.degree['ChiSquared']} (self-loops count twice)")

rule("A10 verification")
verdicts = verify_graph(n=N_KS, seed=SEED)
print(f"{'edge':>4}  {'type':<9} {'method':<11} {'statistic':>12} {'p-value':>9}  verdict  statement")
for v in verdicts:
    e = rel.EDGES[v.edge_id - 1]
    p = "" if np.isnan(v.p_value) else f"{v.p_value:9.4f}"
    print(f"{v.edge_id:>4}  {e.type:<9} {v.method:<11} {v.statistic:12.4e} {p:>9}  "
          f"{'pass' if v.passed else 'FAIL':<7}  {e.source} → {e.target}: {e.statement}")
n_pass = sum(v.passed for v in verdicts)
ks_n = sum(len(v.sub_verdicts) or 1 for v in verdicts if v.method == "ks")
print(f"passed {n_pass} / {len(verdicts)}; KS statements {ks_n}; threshold α/m = {verdicts[13].threshold:.4g}")

rule("limit ladders (exact sup-CDF distances, k = 10, 100, 1000)")
for v in verdicts:
    if v.method == "exact_limit":
        print(f"edge {v.edge_id:>2}: " + ", ".join(f"{x:.6e}" for x in v.distances)
              + f"  (last ratio {v.distances[-2] / v.distances[-1]:.3f})")

rule("edge 39 negative control (ERRATA GV-31)")
pf = verdicts[38].diagnostics["printed_form"]
print(f"corrected e^(−X/λ), λ {pf['lam']:g}: D {verdicts[38].statistic:.5f}, p {verdicts[38].p_value:.4f} "
      f"({'pass' if verdicts[38].passed else 'FAIL'})")
print(f"printed e^(−λX): D {pf['statistic']:.5f}, p {pf['p_value']:.3g} ({'pass' if pf['passed'] else 'fail'}); "
      f"exact distance {pf['exact_distance']:.7f}")

# %% [markdown]
# ## 2. The graph (Image 1)

# %%
rule("graph figure")
G = vg.dg_graph_data(verdicts)
print(G.caption)
save(vg.plot_dg_graph(G), "dg_graph.png")

# %% [markdown]
# ## 3. D5: chart edge 11 in pricing form (ERRATA GV-33)

# %%
rule("D5 at the money")
D5 = vg.dg_d5_data(envelope_N=D5_ATM_N)
print(D5.caption)
print("envelope × N: " + ", ".join(f"{e * n:.4f}" for e, n in zip(D5.envelope, D5.envelope_N)))
save(vg.plot_dg_d5(D5), "dg_d5.png")

rule("D5 off the money")
D5_OTM = vg.dg_d5_data(S=100.0, K=110.0, T=0.5, r=0.03, q=0.01, sigma=0.25, envelope_N=D5_OTM_N)
print(D5_OTM.caption)
print(f"envelope slope {D5_OTM.envelope_slope:.4f}; Leisen-Reimer slope {D5_OTM.lr_slope:.4f}")
save(vg.plot_dg_d5(D5_OTM), "dg_d5_otm.png")

# %% [markdown]
# ## 4. The Track D cause → effect dashboard

# %%
rule("Track D dashboard")
M = {"S": 100.0, "T": 0.5, "r": 0.03, "sigma": 0.2, "q": 0.01}
if QUICK:
    DASH = vg.dg_dashboard_data(
        **M, graph=G, d5=D5, density=vd.law_density_data(points=101, **M),
        price_diff=vd.law_price_diff_data(K=np.linspace(70.0, 130.0, 13), **M),
        smile=vd.law_smile_data(K=100.0 * np.exp(np.linspace(-0.3, 0.3, 13)), **M),
        greeks=vd.law_greek_profile_data(S=np.linspace(80.0, 120.0, 9), K=100.0, T=0.5, r=0.03, sigma=0.2,
                                         q=0.01))
else:
    DASH = vg.dg_dashboard_data(**M, graph=G, d5=D5)
print(DASH.caption)
for p in DASH.panels:
    print(f"panel {p}: {DASH.cause_effect[p]}; labels {', '.join(DASH.measures.get(p, ('measure-free',)))}")
save(vg.plot_dg_dashboard(DASH), "dg_dashboard.png")

print()
print(f"done in {time.perf_counter() - T0:.1f} s")
