# SPEC_markowitz_1952.md — Technical Implementation Specification
## Mean-Variance Portfolio Selection (Markowitz 1952) for the `dlab` Library

**Status:** Draft — pending human sign-off on open design decisions (Section 7 / Section 10)
**Target repository:** `derivatives-lab` (package `dlab`), Python 3.11+
**Audience:** AI coding agent operating in VS Code. This document is self-contained; the agent does not have access to the originating conversation.
**Companion reference file:** `quant_finance_papers_reference.md` (layered summary of the paper: high-level, elementary, labeled equations, section walkthrough, assumptions deep-dive, model-selection guide). This spec supersedes nothing in that file; it operationalizes it.

---

## 1. Project Objective

### 1.1 Problem being solved
Implement the mean-variance (E-V) portfolio framework of Markowitz (1952) as a foundational subpackage of `dlab`. The library is built systematically from primary academic sources (Bachelier, Markowitz, Black-Scholes, Merton, Heston, SABR, rough volatility) and serves as both an academic reference architecture and a practical pricing/exposure engine for defined-outcome (buffer/cap) ETF operations. Markowitz (1952) is the foundational **P-measure** paper in that registry: it defines the covariance matrix as the central object of portfolio risk and the efficient frontier as the canonical risk/return menu.

This subpackage sits on the **P-measure pillar** of the library's two-pillar architecture (Q-measure derivatives pricing is handled by the existing `dlab` pricing modules; P-measure return/risk modeling is this pillar). It is upstream of two planned phases:
- **Phase 3 (exposure engine):** covariance-based aggregation is the conceptual ancestor of dollar-Greek aggregation across the equity + options book.
- **Phase 3.5 (statistical arbitrage):** Avellaneda-Lee eigenportfolios are the eigenvectors of exactly the correlation matrix this subpackage estimates; PCA on that matrix is a direct consumer.

### 1.2 Underlying theory (one paragraph)
Markowitz rejects the rule "maximize discounted expected return" because it never implies diversification (it concentrates all capital in the single highest-μ security), and rejects the law-of-large-numbers defense of naive diversification because security returns are too intercorrelated — diversification cannot eliminate all variance. He proposes instead that investors do (and should) treat expected return E as desirable and variance of return V as undesirable, selecting **efficient portfolios**: minimum V for given E or more, maximum E for given V or less. Portfolio variance is quadratic in the weights through the covariance matrix, so the *quality* of diversification is governed by covariances, not by the count of holdings. The efficient set under the paper's constraints (fully invested, long-only) is a connected series of line segments in weight space running from the global minimum-variance portfolio to the maximum-return portfolio, traced by the "critical line."

### 1.3 What the Python implementation should accomplish
1. Compute portfolio statistics (E, V, σ, risk contributions) from weights, a mean vector, and a covariance matrix.
2. Estimate (μ, Σ) from a panel of historical returns, with positive-semidefiniteness (PSD) handling and hooks for later shrinkage/factor estimators.
3. Solve for the global minimum-variance portfolio and the full efficient frontier under configurable constraint sets, with the paper's constraints (ΣXᵢ = 1, Xᵢ ≥ 0) as the baseline.
4. Provide closed-form analytic results (two-asset case; unconstrained frontier) as validation oracles for the numerical solver.
5. Reproduce the paper's three-security geometry (isomean lines, isovariance ellipses, critical line, efficient segment path) for pedagogy and plots.
6. Reproduce the paper's figures qualitatively (they are schematic; see Section 4).
7. Expose diversification analytics that make the paper's "right kind of diversification" argument measurable (risk contributions, effective number of bets, marginal variance).

### 1.4 Intended users, inputs, outputs
- **Users:** the fund team (desk lead + small team); downstream `dlab` modules (stat-arb, exposure engine); the reference/teaching layer of the library.
- **Inputs:** either (a) a returns panel `pd.DataFrame` (dates × assets, simple arithmetic returns at a single frequency), or (b) a precomputed `(μ, Σ)` pair (`pd.Series`, `pd.DataFrame` with matching asset index).
- **Outputs:** weight vectors (`pd.Series`), `FrontierResult` objects (grids of target returns, achieved E/V/σ, weight matrix, solver status, corner-portfolio flags), diagnostic dicts, matplotlib figures.
- **Explicit non-goal:** option positions are **out of scope** for this subpackage's optimization machinery (see A4 in Section 7). The options sleeve of the book is handled by Greeks-based aggregation and scenario/full-revaluation methods in the Phase 3 exposure engine, with CVaR-type objectives if optimizing. This spec establishes that design boundary; it does not implement the options side.

---

## 2. Research and Source Material

### 2.1 Primary source — reviewed in full in the originating conversation
- **Markowitz, Harry (1952). "Portfolio Selection."** *The Journal of Finance*, Vol. 7, No. 1 (March 1952), pp. 77–91. The Rand Corporation; work done at the Cowles Commission. Stable URL (JSTOR): `http://links.jstor.org/sici?sici=0022-1082%28195203%297%3A1%3C77%3APS%3E2.0.CO%3B2-1`
- Every equation in Section 3 labeled E1–E6, P1–P5, G1–G2, S1, and the footnote-8 variance polynomial, is taken directly from this paper. Page references in Section 4 refer to the journal pagination (77–91).

### 2.2 Sources discussed by name but NOT reviewed in the conversation
The following were cited in the model-comparison discussion to explain why successor models exist. **Their contents were not read; do not treat any detail about them as verified.** They are context, not implementation targets.
- Black, F. & Litterman, R. (1992) — equilibrium-implied returns tilted by investor views (attacks the known-μ assumption).
- DeMiguel, Garlappi & Uppal (2009), "Optimal Versus Naive Diversification" — 1/N is hard to beat out of sample (motivates μ-free allocation).
- Rockafellar & Uryasev (2000) — CVaR optimization (attacks mean-variance sufficiency for asymmetric books).
- Merton — intertemporal portfolio choice / continuous time (attacks the single-period assumption).
- Sharpe (1964) CAPM; Fama & French (1993) — equilibrium and factor layers built on top of Markowitz.
- Ledoit & Wolf — covariance shrinkage (Phase 3 estimator hook).
- Markowitz (1959) — semivariance proposal (downside risk).
- Avellaneda & Lee — eigenportfolio statistical arbitrage (downstream consumer of the correlation matrix).

### 2.3 Established findings vs. our interpretations
**Established (in the 1952 paper):** the rejection arguments; the E-V rule; equations E1–E6, P1–P5, G1–G2, S1; the geometric structure (isomean lines parallel, isovariance curves concentric ellipses, critical line straight, efficient set = connected segments, frontier = connected parabola segments); diversification-quality-via-covariance argument; footnote 12 (combining two portfolios never increases variance; unchanged only under perfect correlation); footnote 9 (equal-means degeneracy); footnote 4 (unbounded position under the naive rule if shorting allowed); footnote 10 (subspace/critical-line sketch, ancestor of the critical line algorithm).

**Standard textbook extensions (not in the 1952 paper, used here as validation oracles):** matrix notation V = xᵀΣx; the unconstrained analytic frontier via A/B/C/D scalars (Section 3.5); the two-asset closed forms (Section 3.6). These are mathematically routine consequences of P2–P4 but must be labeled as extensions in docstrings.

**Our interpretations / project decisions (from the conversation, confirmed by the user):**
1. The linear-weights assumption (A4) is the precise reason mean-variance machinery does not transfer to the options sleeve; delta-adjustment is only a local linearization (drops gamma/vega).
2. Design boundary: Markowitz-style covariance thinking on the equity sleeve; Greeks aggregation + scenario/full-revaluation + CVaR-type objectives on the options sleeve.
3. Long-only + fully-invested is the baseline (fidelity to the paper); long/short is an extension, not the default.
4. Raw sample (μ, Σ) is an error-maximizer input; shrinkage/factor estimators are deferred hooks, not Phase 1 work.

---

## 3. Mathematical Framework

### 3.1 Conventions
- **Returns:** simple arithmetic returns per holding period, in decimal (0.05 = 5%). One period = one row of the input panel. μ and Σ carry the periodicity of the input; no silent annualization (annualization is an explicit, documented transform — see Proposed assumptions).
- **Timing:** single static period (A1). Weights Xᵢ are chosen at t=0 and are non-random constants.
- **Dimensions:** N assets; T observations. μ ∈ ℝᴺ, Σ ∈ ℝᴺˣᴺ symmetric PSD, x ∈ ℝᴺ.
- **Notation:** bold not required; `x` is the weight vector (the paper's Xᵢ), `1` the ones vector, Σ the covariance matrix (entries σᵢⱼ), ρᵢⱼ correlation.

### 3.2 Statistical preliminaries (paper pp. 79–81)
- **(E1) Expected value** of discrete Y with outcomes yᵢ, probabilities pᵢ:  E = Σᵢ pᵢ yᵢ
- **(E2) Variance:**  V = Σᵢ pᵢ (yᵢ − E)² ;  standard deviation σ = √V; coefficient of variation σ/E.
- **(E3) Linearity of expectation** for R = Σᵢ aᵢRᵢ:  E(R) = Σᵢ aᵢ E(Rᵢ)
- **(E4) Covariance:**  σᵢⱼ = E{ [Rᵢ − E(Rᵢ)] [Rⱼ − E(Rⱼ)] }
- **(E5) Correlation form:**  σᵢⱼ = ρᵢⱼ σᵢ σⱼ
- **(E6) Variance of a weighted sum:**
  V(R) = Σᵢ aᵢ² V(Rᵢ) + 2 Σᵢ Σ_{j>i} aᵢ aⱼ σᵢⱼ  =  Σᵢ Σⱼ aᵢ aⱼ σᵢⱼ  =  xᵀ Σ x  (matrix form; standard extension)

### 3.3 The portfolio model (paper pp. 81–82)
With μᵢ = E(Rᵢ), σᵢⱼ as above, Xᵢ = fraction of assets in security i:
- **(P1)** Portfolio return: R = Σᵢ Rᵢ Xᵢ (random; weights fixed by the investor)
- **(P2)** Portfolio expected return: E = Σᵢ Xᵢ μᵢ = μᵀx
- **(P3)** Portfolio variance: V = Σᵢ Σⱼ σᵢⱼ Xᵢ Xⱼ = xᵀΣx
- **(P4)** Budget constraint: Σᵢ Xᵢ = 1  (1ᵀx = 1)
- **(P5)** Long-only constraint: Xᵢ ≥ 0 ∀i (paper baseline; footnote 4 motivates it)

**E-V rule / efficiency.** A portfolio x is efficient iff no feasible portfolio has (V' ≤ V and E' ≥ E) with at least one strict. The **efficient frontier** is the image of the efficient set in (E, V) space; the paper shows it is a series of connected parabola segments (V vs E), convex, running from the global minimum-variance portfolio (GMV) to the maximum-E portfolio. Under P4–P5 with a unique argmax μᵢ, the maximum-E portfolio is 100% in that single asset (this is exactly the paper's naive-rule analysis and is a test invariant).

**Optimization problems to implement:**
- **GMV:** minimize xᵀΣx subject to 1ᵀx = 1 (+ x ≥ 0 in baseline).
- **Frontier point (target-return form):** minimize xᵀΣx subject to 1ᵀx = 1, μᵀx = E_target (+ x ≥ 0). Feasible E_target range under P5: [min reachable E, max μᵢ]; the efficient branch is E_target ∈ [E_GMV, max μᵢ].

### 3.4 Three-security geometry (paper pp. 83–87) — pedagogical module
Eliminate X₃ via the budget constraint:
- **(G1)** X₃ = 1 − X₁ − X₂; attainable set = triangle {X₁ ≥ 0, X₂ ≥ 0, 1 − X₁ − X₂ ≥ 0} in the (X₁, X₂) plane.
- **(G2)** E = μ₃ + X₁(μ₁ − μ₃) + X₂(μ₂ − μ₃)
- **Isomean lines** (constant E): parallel straight lines. For E = E₀ and μ₂ ≠ μ₃: X₂ = (E₀ − μ₃)/(μ₂ − μ₃) − [(μ₁ − μ₃)/(μ₂ − μ₃)]·X₁, i.e. slope −(μ₁−μ₃)/(μ₂−μ₃), intercept (E₀−μ₃)/(μ₂−μ₃). Degenerate case (footnote 9): μ₁ = μ₂ = μ₃ ⇒ all portfolios share one E; the investor picks the minimum-variance portfolio.
- **Isovariance curves** (constant V): concentric ellipses centered at the unconstrained-in-the-plane minimizer X̄ (requires no two distinct portfolios perfectly correlated — footnote 12 condition). Explicit polynomial (paper footnote 8):
  V(X₁, X₂) = X₁²(σ₁₁ − 2σ₁₃ + σ₃₃) + X₂²(σ₂₂ − 2σ₂₃ + σ₃₃) + 2X₁X₂(σ₁₂ − σ₁₃ − σ₂₃ + σ₃₃) + 2X₁(σ₁₃ − σ₃₃) + 2X₂(σ₂₃ − σ₃₃) + σ₃₃
- **Critical line l:** locus of tangency between isomean lines and isovariance ellipses = minimizer of V at each E. It is a straight line through X̄. Computationally: solve the equality-constrained QP min V(X₁,X₂) s.t. E(X₁,X₂) = E₀ for a sweep of E₀ (2×2 KKT system; closed form available by differentiating the footnote-8 polynomial).
- **Efficient set:** start at the attainable minimum-variance point; follow the critical line while inside the triangle; on hitting a boundary, continue along boundary segments toward the maximum-E vertex. Connected line segments; kinks = **corner portfolios** (active-set changes). Same structure for N assets (footnote 10's subspace construction — the ancestor of the critical line algorithm).

### 3.5 Unconstrained analytic frontier (standard extension; validation oracle)
Drop P5, keep P4. With Σ invertible, define scalars:
  A = 1ᵀΣ⁻¹1,  B = 1ᵀΣ⁻¹μ,  C = μᵀΣ⁻¹μ,  D = AC − B²  (D > 0 when μ is not proportional to 1)
Then:
- GMV weights: x_gmv = Σ⁻¹1 / A;  E_gmv = B/A;  V_gmv = 1/A
- Frontier (minimum variance at target E): V(E) = (A·E² − 2B·E + C) / D  — a parabola in (E, V), matching the paper's Fig. 6 shape.
- Frontier weights: x(E) = λ Σ⁻¹1 + γ Σ⁻¹μ with λ = (C − B·E)/D, γ = (A·E − B)/D.
These serve as oracles: whenever the numerical long-only solution has all weights strictly positive, it must match the analytic solution to tight tolerance.

### 3.6 Two-asset closed forms (standard extension; unit-test oracle)
For weights (w, 1−w):
  σ_p² = w²σ₁² + (1−w)²σ₂² + 2w(1−w)ρσ₁σ₂
  GMV weight: w* = (σ₂² − ρσ₁σ₂) / (σ₁² + σ₂² − 2ρσ₁σ₂)
Special cases: ρ = 1 ⇒ σ_p = |wσ₁ + (1−w)σ₂| (no diversification benefit; footnote 12); ρ = −1 ⇒ a riskless combination exists at w = σ₂/(σ₁+σ₂).

### 3.7 Investment vs. speculation (paper pp. 90–91) — diagnostics only
- **(S1) Third moment:** M₃ = Σᵢ pᵢ (rᵢ − E)³ (sample analogue over the returns panel). If U = U(E, V) with ∂U/∂E > 0, ∂U/∂V < 0, the investor never accepts an actuarially fair bet; dependence on M₃ (∂U/∂M₃ ≠ 0) is the speculative signature. Implement only as a reported sample statistic (per-asset and portfolio skewness) — no optimization over M₃.

### 3.8 Scope-boundary mathematics (our decision; NOT implemented here)
Option one-period P&L is not linear in a fixed weight: ΔP&L ≈ δ·ΔS + ½γ·(ΔS)² + ν·Δσ + θ·Δt. The gamma term makes payoff quadratic in the underlying, so an option book has no fixed linear-weight representation and P1–P3 do not apply globally. This expansion is recorded here solely to justify the boundary in §1.4; it belongs to the Phase 3 exposure engine, not this subpackage.

### 3.9 Numerical methods required
1. **Quadratic programming** with linear equality + inequality (bound) constraints. Baseline: `scipy.optimize.minimize(method="SLSQP")` with analytic gradient (2Σx) — no new hard dependency. Optional backend: `cvxpy` (cleaner QP semantics) behind a thin solver interface. **Open decision — human review (D1).**
2. **Equality-only QP** (unconstrained-in-sign frontier, critical line in the 3-asset plane): direct KKT linear solve via `numpy.linalg.solve` — no iterative solver.
3. **Covariance hygiene:** symmetrize (Σ + Σᵀ)/2; eigenvalue clip at ≥ floor (default 0; configurable small positive floor, e.g. 1e-12·trace/N) to repair numerical non-PSD; warn (never silently) when clipping changes any eigenvalue by more than tolerance; detect T < N singularity and report rank.
4. **Frontier sweep:** grid of E_target over the efficient branch; warm-start each solve from the previous solution; mark solver status per point; detect corner portfolios via active-set changes (support of x within tolerance).
5. **Conditioning:** report condition number of Σ; refuse (raise) Σ⁻¹-based analytic formulas when cond(Σ) exceeds a configurable threshold, directing the caller to the regularized/numerical path.

---

## 4. Figures, Charts, and Graphics

All seven figures in Markowitz (1952) are **schematic illustrations with no numerical data** — axes are unlabeled in value, curves are drawn to convey shape. **None can be replicated exactly; all can be reproduced qualitatively** by choosing synthetic (μ, Σ) inputs that produce the depicted configuration. Do not invent data or imply the paper provides numerical observations.

| Fig. | Page | What it demonstrates | Variables / relationships | Programmatic reproduction |
|---|---|---|---|---|
| 1 | 82 | Attainable set of (E, V) combinations as a blob; efficient combinations as its lower-right boundary | E (x-axis) vs V (y-axis); efficiency = min V for given E / max E for given V | Monte Carlo sample of random feasible weight vectors (Dirichlet) → scatter of (E, V); overlay computed frontier. Inputs: any 3–5 asset (μ, Σ) |
| 2 | 85 | Three-security geometry, GMV point X̄ **inside** the attainable triangle: isomean dashed lines, isovariance ellipses, critical line l, efficient path (X̄ → along l → boundary → max-E vertex b) | (X₁, X₂) plane; triangle abc; parallel lines (G2); concentric ellipses (footnote-8 polynomial); piecewise-linear efficient set | `geometry` module: contour plot of V(X₁,X₂), line plot of isomeans, computed critical line, computed efficient path. Inputs: synthetic 3-asset (μ, Σ) chosen so X̄ lands inside the triangle |
| 3 | 86 | Same apparatus with X̄ **outside** the admissible area but critical line cutting it; efficient line starts at the attainable min-variance point on a boundary | Same as Fig. 2, different parameter regime | Same code path; choose (μ, Σ) placing X̄ outside the triangle. Acceptance: efficient path begins on a boundary, follows l where admissible |
| 4 | 86 | Four-security case: attainable set = tetrahedron in 3-space after eliminating X₄; efficient set = connected segments along critical lines l₁₂₃₄, l₁₂₄, l₂₃₄ of subspaces | Weight simplex in 3D; subspace critical lines (footnote 10) | Optional (Phase 4): 3D plot of the simplex with the computed efficient path from the N-asset frontier solver with N=4; corner portfolios as vertices of the path |
| 5 | 88 | Over the efficient portfolio set, E is a plane and V a paraboloid; their sections over the efficient path are connected line / parabola segments | E = a₀ + a₁X₁ + a₂X₂ (plane); V = b₀ + b₁X₁ + b₂X₂ + b₁₂X₁X₂ + b₁₁X₁² + b₂₂X₂² (paraboloid) | Optional (Phase 4): 3D surface + path overlay. Low priority; pedagogical only |
| 6 | 88 | The efficient frontier in (E, V): connected parabola segments, increasing and convex | V(E) along the efficient set | Direct output of the frontier solver: plot achieved V vs achieved E; verify piecewise-parabola against analytic §3.5 on the all-positive stretch |
| 7 | 90 | Combining two portfolios P′, P″ with equal variance: the connecting segment P = λP′ + (1−λ)P″ cuts **inside** the isovariance ellipse ⇒ lower variance (footnote 12: never higher; equal only under perfect correlation) | Line segment in (X₁, X₂) crossing ellipse contours | Plot two chosen equal-variance portfolios on the V contour map; compute V along λ ∈ [0,1]; assert V(λ) ≤ V(P′) with strict inequality unless returns perfectly correlated |

**Graphics that cannot be replicated without additional data:** none require external data; all require only synthetic (μ, Σ). The constraint is that the paper fixes no numbers, so regression-style "match the printed chart" validation is impossible — validation is structural (shapes, tangencies, monotonicity, convexity).

---

## 5. Proposed Python Architecture

### 5.1 Placement and naming
New subpackage `dlab/meanvar/` on the P-measure pillar. (Alternative name `dlab/portfolio/` reserved for a broader future umbrella; **naming = open decision D2**.) Follows existing repo conventions: Python 3.11+, `pip install -e .`, tests run via `python -m pytest` (not bare `pytest`), exploratory scripts in git-ignored `sandbox/` using `#%%` cells.

### 5.2 Module layout
```
dlab/meanvar/
    __init__.py          # public API re-exports
    types.py             # dataclasses: MeanVarInputs, PortfolioStats, FrontierPoint, FrontierResult, GeometryResult
    estimators.py        # returns panel -> (mu, Sigma); sample estimators; PSD repair; diagnostics; hooks for shrinkage/factor (stubs)
    portfolio.py         # E, V, sigma, risk contributions, marginal variance, effective N, sample skewness (S1 diagnostic)
    frontier.py          # GMV + target-return QP sweep; corner-portfolio detection; constraint config (long-only default)
    analytic.py          # §3.5 A/B/C/D closed forms; §3.6 two-asset closed forms; clearly docstring-labeled as post-1952 extensions
    geometry.py          # 3-asset module: footnote-8 polynomial, isomean lines, isovariance ellipses, critical line, efficient path
    solvers.py           # thin solver interface: SLSQP backend (baseline), optional cvxpy backend behind feature flag
    plots.py             # Figs 1, 2/3, 6, 7 qualitative reproductions; matplotlib only, return Figure objects
tests/meanvar/
    test_portfolio.py test_estimators.py test_frontier.py test_analytic.py test_geometry.py test_invariants.py
```

### 5.3 Core types and signatures (contract level)
- `MeanVarInputs`: `mu: pd.Series`, `sigma: pd.DataFrame`, `periodicity: str | None`, `meta: dict`. Constructor validates: matching sorted index, symmetry, PSD (after repair policy), finite values. Factory: `MeanVarInputs.from_returns(panel: pd.DataFrame, *, ddof=1, psd_policy="clip_warn") -> MeanVarInputs`.
- `portfolio_stats(x: pd.Series, inputs: MeanVarInputs) -> PortfolioStats` → fields: `e, v, sigma, risk_contributions (xᵢ·(Σx)ᵢ, sums to V), pct_risk_contributions, marginal_variance (2Σx), herfindahl, effective_n (1/Σxᵢ²)`.
- `gmv(inputs, constraints=LongOnlyFullInvest()) -> FrontierPoint`
- `efficient_frontier(inputs, n_points=50, constraints=..., e_grid=None) -> FrontierResult` → fields: `points: list[FrontierPoint]`, `weights: pd.DataFrame`, `corner_indices: list[int]`, `statuses`, `inputs_ref`.
- `ConstraintSet` dataclass: `full_investment: bool = True`, `long_only: bool = True`, `bounds: optional per-asset (lo, hi)`. Long/short = `long_only=False` (extension path; Phase 3).
- `analytic.unconstrained_frontier(inputs, e_grid) -> FrontierResult` and `analytic.two_asset(...)` oracles.
- `geometry.three_asset(inputs3) -> GeometryResult` → isomean line params (slope/intercept per E₀), ellipse center X̄, critical-line params, efficient path vertices (corner portfolios), classification {X̄ inside | outside attainable triangle} (Fig. 2 vs Fig. 3 regime).

### 5.4 Libraries
Required: `numpy`, `pandas`, `scipy` (optimize, linalg), `matplotlib`, `pytest`. Optional (feature-flagged, D1): `cvxpy`. Optional for property tests: `hypothesis`. No Flask/SQL coupling in this subpackage — it must stay importable standalone; the exposure engine consumes it later.

### 5.5 Reusable components for future projects
- `estimators.py` PSD repair + covariance diagnostics → reused by stat-arb (eigenportfolios) and any factor-model work.
- `solvers.py` QP interface → reused by CVaR optimization (LP/QP) later.
- `FrontierResult` plotting conventions → template for later risk/return visuals.
- Correlation matrix accessor (`inputs.corr()`) → direct feed to Avellaneda-Lee PCA in Phase 3.5.

---

## 6. Implementation Logic

### Algorithm A — Input estimation (`estimators.py`)
**Inputs:** returns panel (T × N, simple returns, one frequency), `ddof`, `psd_policy`.
**Process:** drop/flag missing data policy (require explicit `dropna` choice; never silent); μ = column means; Σ = sample covariance (ddof configurable); symmetrize; eigendecompose; apply PSD policy (`"clip_warn"` default: clip negatives to floor, emit warning with magnitude; `"raise"`: error); compute diagnostics (rank, cond number, min eigenvalue, T, N, T<N flag).
**Outputs:** `MeanVarInputs` + diagnostics dict.
**Edge cases:** T < N (singular — allowed for stats/QP with regularized path, forbidden for Σ⁻¹ analytics); constant-return column (zero variance row/col — flag; GMV will concentrate there); duplicate/perfectly-correlated columns (rank deficiency — flag; isovariance ellipses degenerate per footnote 12 condition); single asset (trivial frontier).
**Validation:** against `np.cov` on random panels; PSD repair changes eigenvalues by ≤ reported amount.

### Algorithm B — Portfolio statistics (`portfolio.py`)
**Inputs:** weights x (aligned to asset index), `MeanVarInputs`.
**Process:** E = μᵀx (P2); V = xᵀΣx (P3, via Σx intermediate reused for marginal variance); risk contribution RCᵢ = xᵢ·(Σx)ᵢ; Σᵢ RCᵢ ≡ V (Euler identity — assert in debug); effective N = 1/Σxᵢ²; sample skewness per S1 as diagnostic only.
**Outputs:** `PortfolioStats`.
**Edge cases:** weights not summing to 1 (warn + report raw; do not renormalize silently); negative weights allowed in stats (stats are constraint-free; constraints live in the optimizer).
**Numerical:** symmetric Σ guaranteed upstream ⇒ V ≥ −tol always; clamp tiny negative V (|V| < tol) to 0 with debug log, raise beyond tol.
**Validation:** E6 two-term vs double-sum vs matrix forms agree to 1e-12 on random inputs.

### Algorithm C — GMV and frontier (`frontier.py` + `solvers.py`)
**Inputs:** `MeanVarInputs`, `ConstraintSet`, E-grid or n_points.
**Process:** (1) GMV solve: min xᵀΣx s.t. 1ᵀx=1 (+ bounds). SLSQP with jac = 2Σx, start x₀ = equal weight. (2) Determine efficient E-range: [E_GMV, max feasible E] (long-only: max μᵢ; with bounds: solve max μᵀx LP-style via `scipy.optimize.linprog` or closed form for box+budget). (3) Sweep E_targets ascending; each solve adds equality μᵀx = E_target; warm-start from previous x. (4) Record status; retry failed points from fresh starts (equal weight, previous corner) before marking failed. (5) Corner detection: compare active sets (supp(x) with |xᵢ| > w_tol) between consecutive points; change ⇒ corner between them; optionally bisect on E to localize corner to tolerance. (6) Assemble `FrontierResult`.
**Outputs:** `FrontierResult`.
**Edge cases:** E_target infeasible (outside range — raise with range in message); equal-μ degeneracy (footnote 9: E-range collapses to a point ⇒ frontier = GMV only; return single point, documented); all-corner cases (2 assets); non-unique max-μ asset (paper p.78: any mix of the argmax set is max-E; report the solver's vertex and note the tie in diagnostics); solver non-convergence on ill-conditioned Σ ⇒ instruct caller toward PSD floor/regularization.
**Performance:** N up to a few hundred is fine for SLSQP with warm starts; beyond that, flag cvxpy/OSQP backend (D1). Frontier sweep is embarrassingly parallel but keep serial for warm-start benefit; not a bottleneck at target scale.
**Validation:** Section 9 invariants; agreement with `analytic.py` wherever the long-only solution is strictly interior.

### Algorithm D — Unconstrained analytic frontier (`analytic.py`)
**Inputs:** `MeanVarInputs` with invertible, well-conditioned Σ (guard per §3.9.5); E-grid.
**Process:** Cholesky-solve for Σ⁻¹1 and Σ⁻¹μ (never form Σ⁻¹ explicitly); scalars A, B, C, D; weights x(E) = λΣ⁻¹1 + γΣ⁻¹μ; V(E) = (AE² − 2BE + C)/D.
**Edge cases:** D ≤ tol (μ ∝ 1 ⇒ frontier degenerates to GMV — matches footnote 9 logic); cond(Σ) above threshold ⇒ raise.
**Validation:** V(E_GMV) = 1/A; dV/dE = 0 at E_GMV; parabola symmetric about E_GMV.

### Algorithm E — Three-asset geometry (`geometry.py`)
**Inputs:** 3-asset `MeanVarInputs`.
**Process:** build footnote-8 quadratic coefficients from σᵢⱼ; X̄ = argmin of the quadratic (2×2 linear solve); classify X̄ vs triangle; isomean slope/intercept from G2 (guard μ₂ = μ₃: isomean lines parallel to an axis — handle by swapping the eliminated asset, or report vertical-line form); critical line by equality-constrained minimization at each E (closed-form 3×3 KKT or direct substitution); efficient path: clip critical line to triangle, then walk boundary edges toward the max-E vertex, emitting segment endpoints (corner portfolios).
**Outputs:** `GeometryResult` consumed by `plots.py` for Figs 2/3/7.
**Validation:** critical line passes through X̄; path endpoints: attainable min-variance point and max-E vertex; path V monotone non-decreasing in E along the efficient direction; cross-check path against the N=3 numerical frontier (Algorithm C) point-by-point.

### Established vs. heuristic, by algorithm
Mathematically established: A (standard estimation), B (P2/P3/E6; Euler decomposition is standard), C's objective/constraints (paper), D (standard algebra), E (paper geometry). **Heuristics requiring judgment:** PSD clip floor choice; w_tol for active sets; corner bisection tolerance; warm-start/retry policy; cond-number threshold. Each heuristic must be a named, documented default — never buried.


---

## 7. Assumptions and Open Questions

### Confirmed (established in the conversation and/or the paper)
1. Single static period; no rebalancing modeled (paper A1).
2. Mean-variance sufficiency is adopted *as the paper's framework*, with its validity conditions (quadratic utility or elliptical returns) documented, not asserted (A2). Skewness (S1) is reported as a diagnostic only.
3. Baseline constraints are the paper's: full investment (P4) + long-only (P5). Long/short is an extension, not the default (A5).
4. Simple arithmetic returns, decimal units, single input frequency; μ, Σ carry input periodicity.
5. **Options are out of scope for this subpackage's optimizer** (A4): no fixed linear-weight representation exists for option P&L (δ/γ/ν/θ expansion, §3.8). Boundary decision: equity sleeve → this machinery; options sleeve → Greeks aggregation + scenario/full revaluation + CVaR-type objectives in the Phase 3 exposure engine.
6. Raw sample (μ, Σ) is an error-maximizer input (A3); the subpackage must expose estimator hooks but ships only the sample estimator now; shrinkage (Ledoit-Wolf-style) and factor covariance are deferred.
7. The paper's figures contain no numerical data; figure validation is structural/qualitative only.
8. Repo conventions: Python 3.11+, `python -m pytest`, editable install, sandbox/ with `#%%` cells, persistent markdown reference files with changelog discipline.

### Proposed (reasonable design choices requiring validation at sign-off)
1. **D1 — Solver backend:** SLSQP (scipy) baseline with analytic gradient; optional cvxpy behind a flag. Proposed to avoid a new hard dependency; revisit if N grows or SLSQP convergence disappoints.
2. **D2 — Subpackage name:** `dlab/meanvar` (vs `dlab/portfolio` as a future umbrella).
3. **D3 — PSD policy default:** `clip_warn` with floor 0 (option for 1e-12·trace/N); `raise` available.
4. **D4 — Annualization:** provided as an explicit utility (`annualize(mu, sigma, periods_per_year)` scaling μ by k and Σ by k under i.i.d.), never applied implicitly.
5. **D5 — Corner localization:** active-set change detection with optional bisection refinement; tolerance defaults (w_tol = 1e-8 absolute weight) to be tuned in Phase 2.
6. **D6 — Missing data:** require caller to choose a dropna/align policy; no imputation in v1.
7. **D7 — Frontier grid:** 50 points default, linear in E over the efficient branch.

### Unresolved (missing information that could materially change implementation)
1. **Data source and schema for real inputs.** The practical book lives in a Flask/SQL backend; the returns-panel schema (tickers/fund legs, frequency, corporate-action handling) for feeding `from_returns` is not specified. Affects `estimators.py` I/O only (by design), but Phase 4 reporting needs it.
2. **Universe definition and size N** for first real use (fund underlyings? SPY sector sleeve? CEF list?). Affects solver-backend urgency (D1).
3. **Whether a long/short variant is needed near-term** (e.g., for Synthetic Borrow books). If yes, promote `long_only=False` + bound handling from Phase 3 to Phase 1 acceptance.
4. **Return frequency convention** for desk use (daily vs monthly) and the annualization convention the desk reports in.
5. **Integration contract with the Phase 3 exposure engine** (how equity-sleeve weights/covariances will be joined with dollar-Greek aggregates). Out of scope here but shapes `FrontierResult` serialization.
6. **Benchmark/validation dataset:** no numeric dataset exists in the paper; choose and freeze a seeded synthetic suite (and optionally a small public real panel) as the regression baseline.

Do not silently fill these gaps; raise them at handoff review.

---

## 8. Implementation Priorities

### Phase 1 — Minimal working implementation
**Deliverables:** `types.py`, `estimators.py` (sample estimator + PSD repair + diagnostics), `portfolio.py`, `solvers.py` (SLSQP), `frontier.py` (GMV + long-only frontier sweep, corner flags), package wiring, smoke tests on a seeded 4-asset synthetic (μ, Σ).
**Acceptance:** `from_returns` → `efficient_frontier` round-trip runs clean; GMV variance ≤ every random feasible portfolio's variance (10k Dirichlet draws); max-E frontier endpoint = 100% in argmax μᵢ; all solver statuses OK on the synthetic suite; `python -m pytest` green.

### Phase 2 — Mathematical and statistical validation
**Deliverables:** `analytic.py` (A/B/C/D frontier, two-asset closed forms), full invariant test suite (Section 9), property-based tests (hypothesis, if adopted), tolerance tuning for D5, equal-μ and degenerate-case handling proven by tests.
**Acceptance:** constrained solver matches analytic oracle to ≤1e-8 (V) wherever the long-only solution is strictly interior; two-asset formulas matched exactly; footnote-12 and footnote-9 invariants pass; frontier convexity/monotonicity checks pass across 100 random seeded universes.

### Phase 3 — Extensions, optimizations, advanced features
**Deliverables:** `ConstraintSet` generalization (long/short via bounds; per-asset box bounds); estimator hooks wired for shrinkage/factor covariance (interfaces + stub implementations); optional cvxpy backend (if D1 approved); comparison allocators for context (equal-weight 1/N, GMV-only, inverse-variance) as thin utilities; performance pass for N ~ few hundred.
**Acceptance:** long/short frontier dominates (weakly) the long-only frontier pointwise in V at each E on test universes; backends agree to tolerance; extension tests green.

### Phase 4 — Research replication, visualization, reporting
**Deliverables:** `plots.py` qualitative reproductions of Figs 1, 2, 3, 6, 7 (Figs 4–5 optional 3D); `geometry.py` (if not pulled earlier for Fig 2/3); a `sandbox/` walkthrough script (`#%%` cells) narrating the paper end-to-end with the library; an update to `quant_finance_papers_reference.md` noting implementation status + CHANGELOG entry.
**Acceptance:** figure scripts run headless and emit the five figures with the paper's qualitative features (parallel isomeans, concentric ellipses, straight critical line through X̄, piecewise-linear efficient path, convex frontier, interior combination segment in Fig 7); geometry path matches numerical N=3 frontier.

---

## 9. Verification and Testing

### 9.1 Unit tests (selection)
- E6 equivalence: two-term form = double sum = xᵀΣx (random a, Σ; 1e-12).
- Risk contributions sum to V (Euler identity), pct contributions sum to 1.
- `from_returns` matches `np.cov`/means; ddof honored; index alignment enforced (shuffled columns give identical results after alignment).
- PSD repair: constructed near-PSD matrix (tiny negative eigenvalue) repaired with warning; large violation raises under `raise` policy.
- Two-asset: σ_p² formula; GMV weight w*; ρ=1 linear-σ case; ρ=−1 riskless point.
- Infeasible E_target raises with the feasible range in the message.

### 9.2 Numerical sanity checks
- V ≥ 0 for all computed portfolios (post-clamp tolerance 1e-12).
- cond(Σ) and min-eigenvalue reported in diagnostics on every estimation.
- Frontier sweep statuses all "converged" on the seeded suite; any retry logged.

### 9.3 Invariants and mathematical identities (paper-anchored)
1. **Footnote 12:** for any two feasible portfolios with equal V, V(λP′ + (1−λ)P″) ≤ V for λ∈(0,1); equality iff their returns are perfectly correlated. Test both branches (generic Σ; and a rank-1 "perfect correlation" Σ).
2. **Footnote 9 / equal means:** μᵢ all equal ⇒ frontier collapses to GMV; implementation returns the single point and flags degeneracy.
3. **Naive-rule endpoint (pp. 77–78):** long-only max-E portfolio = vertex at argmax μᵢ (unique case); tie case returns a maximizing vertex and flags the tie.
4. **GMV optimality:** V_GMV ≤ V(x) for 10k random feasible x per universe.
5. **Frontier shape (Fig. 6):** achieved V strictly increasing in E above E_GMV; discrete convexity (second differences ≥ −tol); on any stretch with constant active set, (E, V) points fit a single parabola to tolerance (connected-parabola-segments property).
6. **Critical line (p. 85):** in the 3-asset module, the computed tangency locus is affine (R² of linear fit = 1 to tolerance) and passes through X̄.
7. **Diversification direction:** adding an uncorrelated finite-variance asset to a universe never increases V_GMV.

### 9.4 Benchmarks and validation targets
- **Analytic oracle:** §3.5 formulas vs constrained solver on interior solutions (primary benchmark).
- **Cross-check:** N=3 numerical frontier vs geometry-module path.
- **Frozen regression suite:** seeded synthetic universes (store expected GMV weights/V to 1e-10 in test fixtures).
- **Research-results caveat:** the 1952 paper publishes **no numeric portfolio results**; exact replication is impossible by construction. The only paper-faithful targets are the structural invariants above and the qualitative figures. State this in the test-suite README so the absence of "match the paper's numbers" tests is understood as a property of the source, not a gap.

### 9.5 Situations where replication is impossible / out of scope
- Figures: schematic only (Section 4).
- Stage-1 belief formation (how μ, Σ "should" be formed): explicitly deferred by Markowitz; we ship sample estimators + hooks, nothing more.
- Any option-position behavior: excluded by the A4 boundary; tests must not smuggle option payoffs into this subpackage.

---

## 10. Coding Agent Handoff

### 10.1 Recommended execution order
1. Read `quant_finance_papers_reference.md` (context) and this spec in full.
2. Scaffold `dlab/meanvar/` + `tests/meanvar/`; wire packaging; confirm `python -m pytest` runs in the repo environment.
3. `types.py` → `estimators.py` (+ tests) → `portfolio.py` (+ tests).
4. `solvers.py` SLSQP backend → `frontier.py` GMV → frontier sweep → corner detection (+ tests at each step).
5. `analytic.py` + invariant suite (Phase 2 gate).
6. `geometry.py` → `plots.py` → sandbox walkthrough.
7. Phase 3 extensions only after Phase 2 gate is green and open decisions D1–D7 are resolved.

### 10.2 Critical dependencies
- numpy / pandas / scipy / matplotlib / pytest (existing stack). cvxpy and hypothesis are optional and must not become import-time requirements.
- No database, Flask, or network access required or permitted in this subpackage.

### 10.3 Major technical risks
1. **Error maximization (A3):** with real data, the optimizer will chase estimation noise. Mitigation in-scope: loud diagnostics (cond number, T<N), estimator hooks, documentation; full mitigation (shrinkage/BL) is future work — do not improvise it.
2. **Ill-conditioned Σ:** SLSQP convergence degrades; guard rails (cond threshold, PSD floor, retries) must be exercised by tests, not just written.
3. **Corner-detection false positives/negatives** from weight tolerance choices; tune via the bisection refinement in Phase 2.
4. **Silent convention drift** (periodicity, decimal vs percent, ddof): every public function must state conventions in its docstring; add a round-trip test that mixes percent-scaled inputs to confirm loud failure or correct handling.
5. **Scope creep into options:** the A4 boundary is a design decision, not an oversight. Reject any temptation to "support" option positions via delta weights inside this subpackage.

### 10.4 Decisions requiring human review before/at implementation
- D1 solver backend (scipy-only vs optional cvxpy) — affects dependencies.
- D2 subpackage name.
- D3 PSD policy default and floor.
- D4 annualization utility semantics.
- U3 whether long/short promotes to Phase 1 (Synthetic Borrow relevance).
- U1/U2 real-data universe + schema (needed before any non-synthetic demo).
- Any deviation from this spec discovered necessary during implementation: stop and surface it; do not silently re-design.

### 10.5 Definition of completion
All of: Phases 1–2 deliverables merged with `python -m pytest` fully green including the Section 9.3 invariant suite; frozen regression fixtures committed; public API documented with convention-stating docstrings and labeled provenance (paper equation IDs E/P/G/S vs "standard extension"); Phase 4 figure scripts reproduce Figs 1, 2, 3, 6, 7 qualitatively; `quant_finance_papers_reference.md` updated with implementation status and a CHANGELOG entry; open decisions D1–D7 and unresolved items U1–U6 each explicitly resolved or formally deferred in writing. The final Python implementation itself is deliberately **not** part of this document.

---

*Spec drafted 2026-11-22 from the Markowitz (1952) study conversation (paper read in full; summaries, assumptions deep-dive A1–A8, and model-selection guide recorded in `quant_finance_papers_reference.md`).*
