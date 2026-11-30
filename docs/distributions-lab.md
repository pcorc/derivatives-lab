# Distributions lab (Track D): terminal laws, the relationship graph and lattice convergence

> **Status:** v1.0 (2026-11-30), a GREEKS Phase 4 living doc written at the Phase 8 close-out from the builders'
> reports and the module docstrings. Keep it current with the code: a change to the modules below updates this page
> and `CHANGELOG.md`.
> **Code:** `dlab.distributions.laws`, `pricing`, `smile` (P6: terminal laws, the law pricer, smiles);
> `dlab.distributions.catalog`, `relationships`, `sampling` (P8: the 21-node graph and its A10 verification);
> `dlab.viz.distributions` (D1–D4, P6), `dlab.viz.dgraph` (graph, D5, dashboard, P8); notebooks
> `distributions_lab.py` (P6) and `relationship_graph.py` (P8) → `docs/figures/distributions/`.
> **Companions:** `docs/conventions.md` §11 and §13 · `docs/higher-order-greeks.md` · `docs/TRACEABILITY.md`
> TR-P6-08 … TR-P6-11, TR-P8-37, TR-P8-38, TR-P8-40 · `specs/ERRATA.md` GV-13, GV-21, GV-31, GV-32, GV-33.

---

## 1. Executive summary

- Track D asks what happens to option prices, smiles and Greeks when the terminal law of the underlying is not
  lognormal. Phase 6 built the law pricer and figures D1–D4; Phase 8 adds the map of how the classical distributions
  are related (Track D's "Image 1"), a statistical check of every arrow on that map (A10), the lattice-convergence
  figure D5 and a one-page cause → effect dashboard.
- The graph has exactly **21 nodes and 44 edges** (ERRATA GV-13): 17 transforms, 10 special cases, 10 limits and
  7 closure self-loops. One printed edge label is wrong under the scale convention the spec adopts: edge 39
  (Exponential → Uniform) is e^{−X/λ}, not e^{−λX} (ERRATA GV-31); the printed form fails the check at λ = 2.
- Every edge is verified with a method that can actually see an error (ERRATA GV-32): Kolmogorov-Smirnov tests for
  the 27 continuous edges (28 statements) with a Bonferroni threshold, exact identities for the 7 discrete edges,
  exact distribution distances for the 10 limit edges. All pass on both numpy stacks.
- D5 shows that a binomial tree's price error against Black-Scholes is first order in the number of steps but
  oscillates, so its order must be read from an envelope, not from a fit on a doubling grid (ERRATA GV-33).

## 2. Plain English

A **terminal law** is the distribution of the underlying at expiry. Black-Scholes assumes a lognormal one; the lab
swaps in fatter-tailed or skewed laws (Laplace, Student t, a Poisson-normal mixture, …), prices European options under
each with the same mean and variance, and shows the effect on prices (D2), the implied-vol smile (D3) and the Greeks
(D4). The prices are model prices under an assumed law, labelled `"Q-model:law:<name>"`.

The **relationship graph** is the familiar chart linking distributions: the sum of Bernoullis is a Binomial, a
Binomial with many trials and a small success probability is close to a Poisson, the ratio of two scaled chi-squares
is an F, and so on. The library encodes each node with its SciPy parameterization and each edge with its statement,
type and a method to test it. Conventions matter: a Geometric variable counts **trials** (support 1, 2, …) and a
Negative Binomial counts **failures** (support 0, 1, …), so edge 2 needs an explicit shift; λ is a **scale**
parameter, which is why edge 39 reads e^{−X/λ}.

**A10** is the test of the whole chart. For continuous edges the library draws 100,000 samples of the transformed
variable and runs a one-sample KS test against the exact target distribution; because 28 statements are tested
together, each must pass at p > α/28 (α = 0.001). Sampling cannot detect the O(1/k) error of a limit edge at k = 1000
(the KS noise at n = 1e5 is about 2.7e-3), so limit edges are checked by computing the exact distance between the
two distributions at k = 10, 100, 1000 and requiring it to shrink. Discrete edges are exact identities of
probability mass functions.

**D5** charts the Binomial → Normal edge in pricing form: the CRR tree price converges to Black-Scholes as the
number of steps grows, with an odd / even zigzag. At the money the even-step error times n tends to a constant (−2
in the default market); off the money the error is not monotone, so the slope of a fit on n = 25, 50, 100, … is
misleading (−0.67 in the GV-33 example) while the envelope max over [N, 2N] has slope about −0.93.

## 3. Equations

- **A10 continuous edges:** D_n = sup_x abs(F̂_n(x) − F(x)) for n = 1e5 draws from a fixed seed; pass when the KS p-value
  exceeds α/m with α = 1e-3, m = 28. Edge 26 (closure of the Cauchy) has two statements: the mean of Cauchys is
  Cauchy, and 1/X of a Cauchy is Cauchy.
- **A10 limit edges** (edges 4, 6, 7, 8, 11, 13, 20, 21, 24, 29): d(k) = sup_x abs(F_k(x) − F_∞(x)) computed exactly
  (decimal arithmetic for the discrete ones, a refined grid supremum for the continuous ones) at k = 10, 100, 1000,
  strictly decreasing. The ratio per decade is about √10 for edges 11, 13 and 21 (CLT-type, O(1/√k)) and about 10
  for the others (O(1/k)). The hypergeometric edge uses an urn of N = 10·k (with n = K = 10 the urn is degenerate).
- **A10 discrete edges** (1, 2, 3, 5, 9, 10, 12): the pmf identity or convolution holds to ≤ 1e-14.
- **Edge 39:** X ~ Exponential(scale λ) ⇒ e^{−X/λ} ~ Uniform(0, 1). The printed e^{−λX} gives U^{1/λ²}, whose
  KS distance from the uniform is sup abs(u^{1/λ²} − u) = 0.4724704 at λ = 2.
- **D5:** err(n) = V_CRR(n) − V_BS; envelope E(N) = max_{n∈[N,2N]} abs(err(n)); order = least-squares slope of ln E(N)
  on ln N (about −0.92 off the money in the default run); Leisen-Reimer at odd n is second order (slope about −1.98).
  Edge-11 companion panel: sup_x abs(F_{Bin(n,p)}(x) − Φ((x − np)/√(np(1 − p)))), no continuity correction.

## 4. Walkthrough

```python
from dlab.distributions import relationship_graph, node, sample_node, verify_edge, verify_graph
from dlab.viz import dgraph

g = relationship_graph()                 # 21 nodes, 44 edges; measure=None (probability facts, no measure label)
g.edge(39).statement                     # 'e^{−X/λ}' (the printed form is kept as edge.printed_statement)
x = sample_node("Gamma", {"a": 2.0}, 10_000, seed=7)   # read-only float64 draws, numpy Generator methods only
v = verify_edge(11)                      # a limit edge: exact distances at k = 10, 100, 1000
report = verify_graph()                  # every edge, one spawned child stream per edge (about 1 s)
d5 = dgraph.dg_d5_data()                 # CRR / LR errors, envelope slopes, edge-11 panel; label "Q"
dash = dgraph.dg_dashboard_data()        # D1–D5 and the graph composed, labels kept per panel
```

`notebooks/relationship_graph.py` writes `dg_graph.png`, `dg_d5.png`, `dg_d5_otm.png` and `dg_dashboard.png` into
`docs/figures/distributions/`, next to the Phase 6 `D1_*` … `D4_*` files (it only ever writes `dg_*` names and never
clears the directory); `DLAB_RELATIONSHIP_GRAPH_QUICK=1` is the reduced run. The graph colours each edge by its A10
verdict when verdicts are passed.

## 5. Limits and open points

- KS p-values depend on the numpy stream, so tests assert pass / fail only; the family-wise false-failure rate of a
  correct graph is at most 1e-3.
- `sample_node(..., seed=None)` draws fresh entropy, but its frozen signature returns a bare array, so that seed is
  not recorded and the draw cannot be replayed (documented gap; open owner question in `CHANGELOG.md` v0.9.0).
- Continuous limit distances are a refined grid supremum over fixed ranges, not a proof.
- D5 is European only, one market per figure. The graph layout is hand-specified and cosmetic; the interactive,
  clickable graph and Flask endpoints are deferred.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §2.1 S1, §3.8, §4.1, §4.5, §6 A10, §8 Phase 4; catalog GV.C16; Phase 8
contract §0.3 DG1–DG5, §9 (`docs/contracts/phase8_contract.md`).
