# Paper Reference: Markowitz (1952), "Portfolio Selection"

> One paper per file. Registry, reading order, and the cross-paper concept index live in [`INDEX.md`](INDEX.md). Structure: TL;DR → (1) high-level summary, (2) elementary-concepts explanation, (3) labeled key equations, (4) section-by-section walkthrough, (5) relevance to our fund exposure work (equity + options).
> **Consolidation note (2026-07-13):** formerly `quant_finance_papers_reference.md`; content unchanged; TL;DR added to match the standard template.

---

## 0. TL;DR

Markowitz replaces "maximize expected return" with the **E-V rule**: treat expected return as desirable and variance as undesirable, and choose only from **efficient portfolios** — minimum variance for a given expected return. Because portfolio variance is quadratic in the weights and dominated by **covariances**, diversification works through *how holdings co-move*, not how many there are. The paper founds mean-variance optimization, the efficient frontier, and (via the critical-line geometry) the ancestor of every quadratic-programming portfolio optimizer. For our project it is the mathematical basis of linear exposure aggregation on the equity sleeve — and the framework whose linear-weights assumption *breaks* where options live.

---

# Markowitz (1952), "Portfolio Selection"

**Citation:** Harry Markowitz, *The Journal of Finance*, Vol. 7, No. 1 (Mar. 1952), pp. 77–91.
**Affiliation at time:** The RAND Corporation (work done at the Cowles Commission).
**Why it matters:** The founding paper of Modern Portfolio Theory (MPT). Introduces mean-variance optimization and the efficient frontier. Nearly everything in institutional portfolio construction — risk models, covariance matrices, optimizers, risk budgeting — descends from this paper.

---

## 1. High-Level Summary

Markowitz splits portfolio selection into two stages:

1. **Stage 1:** Observation and experience → beliefs about future security performance (forming μ and σ estimates). *Not covered in this paper.*
2. **Stage 2:** Beliefs → choice of portfolio. *This paper's subject.*

His argument proceeds in three moves:

**Move 1 — Reject the naive rule.** The rule "maximize discounted expected return" must be rejected as both a descriptive hypothesis and a normative maxim, because it *never* implies that a diversified portfolio is preferable to an undiversified one. Under that rule, the investor puts 100% of funds into the single security with the highest discounted expected return. Since diversification is both observed in practice and sensible, any rule that can't produce it is wrong.

**Move 2 — Reject the "diversify across max-return securities" fix.** One might patch the naive rule by diversifying across all securities with maximum expected return and relying on the law of large numbers to make actual yield ≈ expected yield. Markowitz rejects this too: security returns are too intercorrelated for the law of large numbers to apply. **Diversification cannot eliminate all variance.**

**Move 3 — Propose the E-V rule.** The investor does (and should) treat expected return (E) as desirable and variance of return (V) as undesirable. This produces:

- A set of **efficient portfolios**: those with minimum V for a given E (or better), and maximum E for a given V (or less).
- The **efficient frontier**: the curve of efficient (E, V) combinations. There's a rate at which the investor can trade expected return for variance.
- A rationale for the **"right kind" of diversification**: it's not the *number* of holdings that matters, but their *covariances*. Sixty railway stocks are worse-diversified than a same-size portfolio spread across railroads, utilities, mining, and manufacturing, because same-industry firms tend to do poorly together.

He demonstrates the geometry of the efficient set for 3–4 securities (isomean lines, isovariance ellipses, the critical line), shows the efficient set is a series of connected line segments running from the minimum-variance portfolio to the maximum-return portfolio, and closes with practical remarks: statistical estimates of μ and σ should be a *starting point*, adjusted by judgment, and observed historical values are only a tentative first suggestion.

He also distinguishes **investment vs. speculation**: E-V describes investing. A taste for gambling shows up in preferences over the third moment (skewness) of returns — an investor whose utility depends only on E and V never accepts an actuarially fair bet.

**Stated limitations (by Markowitz himself):** results are shown geometrically for 3–4 securities rather than derived analytically for N; probability beliefs are static; short sales are excluded; and the question of how beliefs are formed is deferred.

---

## 2. Elementary Concepts Explanation

*Plain-English version — the intuition without the math.*

**The problem.** You have money to spread across several investments. Each has some expected payoff, but payoffs are uncertain. How should you split your money?

**Bad answer #1: "Put it all in the best one."** If you only care about expected return, you'd bet everything on the single asset with the highest expectation. Nobody sane does this — real investors diversify. So expected return alone can't be the whole story.

**Bad answer #2: "Spread it around and averages will save you."** Rolling one die is risky; averaging 1,000 dice rolls is very predictable. Why not do that with stocks? Because dice rolls are independent and stock returns are not. When the market falls, most stocks fall together. Diversification helps, but correlation puts a floor under how much risk you can wash out.

**The key insight: risk lives in pairs.** A portfolio's riskiness is not just the sum of each holding's individual riskiness — it depends heavily on how the holdings move *together* (covariance). Two individually volatile assets that move opposite to each other can combine into a calm portfolio. Two "safe" assets that always move together give you less diversification than they appear to.

**Consequence: quality of diversification > quantity.** Owning 60 stocks in one industry is fake diversification. Owning fewer stocks across genuinely different industries is real diversification, because dissimilar businesses are less likely to suffer at the same time.

**The trade-off menu (efficient frontier).** For any level of expected return, there is one portfolio mix that achieves it with the least possible risk. Collect those best-possible mixes across all return levels and you get a menu — the efficient frontier. Any portfolio not on that menu is wasteful: you could get more return for the same risk, or the same return for less risk. The investor's only remaining job is picking *where on the menu* to sit, which depends on personal risk appetite. The math can't decide that for you; it can only remove the dominated choices.

**Investing vs. gambling.** An investor trades expected return against risk. A gambler additionally likes long-shot payoffs (positive skew) even at fair or unfair odds. Markowitz's rule describes the investor, not the gambler.

**Garbage in, garbage out.** The whole machine runs on estimated expected returns and covariances. Markowitz is explicit that historical averages are only a crude starting point and should be adjusted with judgment. (This remains the hardest practical problem in portfolio construction today.)

---

## 3. Key Equations (Labeled)

### 3.1 Statistical preliminaries

**(E1) Expected value of a discrete random variable Y** taking values y₁…y_N with probabilities p₁…p_N:

    E = p₁y₁ + p₂y₂ + … + p_N y_N

**(E2) Variance of Y** (average squared deviation from the mean):

    V = p₁(y₁ − E)² + p₂(y₂ − E)² + … + p_N(y_N − E)²

Related dispersion measures: standard deviation σ = √V, coefficient of variation σ/E.

**(E3) Expected value of a weighted sum** R = a₁R₁ + … + a_nR_n:

    E(R) = a₁E(R₁) + a₂E(R₂) + … + a_nE(R_n)

Expectation is linear — weights pass straight through.

**(E4) Covariance between R_i and R_j:**

    σᵢⱼ = E{ [Rᵢ − E(Rᵢ)] [Rⱼ − E(Rⱼ)] }

**(E5) Covariance in terms of correlation:**

    σᵢⱼ = ρᵢⱼ σᵢ σⱼ

**(E6) Variance of a weighted sum** (the equation that makes diversification math work):

    V(R) = Σᵢ aᵢ² V(Rᵢ) + 2 Σᵢ Σ_{j>i} aᵢaⱼ σᵢⱼ

Equivalently, using σᵢᵢ = V(Rᵢ):

    V(R) = Σᵢ Σⱼ aᵢaⱼ σᵢⱼ

In matrix form (modern notation): V = **xᵀ Σ x**, where Σ is the covariance matrix. Variance is *quadratic* in the weights and the cross terms (covariances) matter as much as the diagonal.

### 3.2 The portfolio model

Let μᵢ = E(Rᵢ), σᵢⱼ = covariance, Xᵢ = fraction of assets in security i.

**(P1) Portfolio return** (a weighted sum of random variables; weights chosen by the investor):

    R = Σᵢ Rᵢ Xᵢ

**(P2) Portfolio expected return:**

    E = Σᵢ Xᵢ μᵢ

**(P3) Portfolio variance:**

    V = Σᵢ Σⱼ σᵢⱼ Xᵢ Xⱼ

**(P4) Budget constraint:**

    Σᵢ Xᵢ = 1

**(P5) No-short-sales constraint:**

    Xᵢ ≥ 0  for all i

*(Footnote 4 of the paper: if short sales were allowed under the naive expected-return rule, an infinite amount would be placed in the highest-return security — one reason the constraint is imposed.)*

**The E-V rule:** among all (E, V) pairs attainable under (P4)–(P5), select a portfolio that is **efficient** — minimum V for given E or more, maximum E for given V or less.

### 3.3 Three-security geometry (the worked case)

Using (P4) to eliminate X₃:

**(G1)**  X₃ = 1 − X₁ − X₂

Substituting into E gives expected return as a plane over (X₁, X₂):

**(G2)**  E = μ₃ + X₁(μ₁ − μ₃) + X₂(μ₂ − μ₃)

Attainable set: the triangle X₁ ≥ 0, X₂ ≥ 0, 1 − X₁ − X₂ ≥ 0.

Geometric objects defined:
- **Isomean curves** — sets of portfolios with equal E. These are parallel straight lines; solving (G2) for X₂ at E = E₀ gives slope −(μ₁−μ₃)/(μ₂−μ₃) and intercept (E₀−μ₃)/(μ₂−μ₃).
- **Isovariance curves** — sets of portfolios with equal V. These are concentric ellipses centered on the global minimum-variance point (labeled **X** in the paper).
- **Critical line (l)** — for each E, the point where the isomean line is tangent to an isovariance ellipse (i.e., minimum V for that E). Varying E traces a straight line through the minimum-variance point.
- **Efficient set** — a series of connected line segments: follow the critical line where it lies inside the attainable set, then run along boundaries, ending at the maximum-E corner portfolio. Same connected-segments structure holds for 4 securities and for general N. Plotting V against E over the efficient set yields connected parabola segments (the frontier).

### 3.4 Investment vs. speculation

**(S1) Third moment (skewness numerator):**

    M₃ = Σᵢ pᵢ (rᵢ − E)³

If utility is U(E, V) with ∂U/∂E > 0 and ∂U/∂V < 0, the investor never accepts an actuarially fair bet. If U = U(E, V, M₃) with ∂U/∂M₃ ≠ 0, some fair bets are accepted — the signature of speculative (gambling) preference.

---

## 4. Section-by-Section Walkthrough

| Paper section (pp.) | Content |
|---|---|
| pp. 77–79 | Two-stage framing; rejection of the discounted-expected-return rule (analytic demonstration that it concentrates all funds in one security); rejection of the law-of-large-numbers defense of diversification; statement of the E-V rule and the paper's methodological limits (geometric, static beliefs). |
| pp. 79–81 | Statistical toolkit: expectation, variance, covariance, correlation, mean and variance of weighted sums. Definition of the portfolio model: R = ΣRᵢXᵢ, E = ΣXᵢμᵢ, V = ΣΣσᵢⱼXᵢXⱼ, with ΣXᵢ=1, Xᵢ≥0. Footnote 7: investors are modeled as acting on (possibly subjective but roughly consistent) probability beliefs. |
| pp. 82–83 | The attainable (E,V) set and definition of efficiency (Fig. 1). Practicality requires (a) investors wanting to act on E-V and (b) reasonable μ, σ estimates. Three-security reduction to two-dimensional geometry. |
| pp. 84–87 | Isomean lines, isovariance ellipses, critical line; construction of the efficient set for the cases where the minimum-variance point falls inside/outside the attainable set (Figs. 2–4); extension to 4 and N securities via subspaces and critical lines (footnote 10 sketches what became the **critical line algorithm**); the frontier as connected parabola segments (Figs. 5–6). |
| pp. 89–90 | Implications: E-V implies diversification for a wide range of inputs, and specifically the *right kind* — across low-covariance industries. Replacing variance with standard deviation or σ/E leaves the efficient set choice intact. Combining two equal-variance portfolios typically reduces variance (Fig. 7; variance is never increased, and is unchanged only under perfect correlation — footnote 12). |
| pp. 90–91 | Investment vs. speculation via the third moment; E-V as a working hypothesis/maxim for institutions that like yield, dislike risk, and avoid gambling. Two uses: theoretical analysis and actual selection. On inputs: combine statistical computation with practitioner judgment; observed historical μ, σ are only a tentative starting point; a "probabilistic reformulation of security analysis" is needed (deferred). Stage 1 (belief formation) left open. |

---

## 5. Relevance to Our Project (fund exposures, equity + options)

Notes connecting the paper to our working context — flagging where the 1952 framework applies directly and where it strains:

1. **The covariance matrix is the risk engine.** (P3) is the ancestor of every factor risk model. For our exposure calculations, the practical question Markowitz defers — estimating σᵢⱼ — is where the real work lives (sample covariance is noisy for large N; shrinkage/factor models are the modern fixes).
2. **Linear weights assumption breaks for options.** Markowitz's Xᵢ are static, non-negative fractions of capital and R is linear in them. Option positions have non-linear, path-dependent payoffs; a delta-adjusted equity-equivalent exposure linearizes them locally but understates tail behavior (gamma, vega). If we run mean-variance on a book containing options, we're implicitly working with a local approximation — worth being explicit about when we design the exposure schema.
3. **No short sales (P5) is a modeling choice, not a law.** Long/short books drop Xᵢ ≥ 0, which changes the geometry (the attainable set is no longer a simplex) but not the machinery. Footnote 4 explains why the constraint exists in the naive-rule discussion.
4. **The critical line foreshadows the optimizer.** Footnote 10's subspace/critical-line construction is essentially the critical line algorithm Markowitz later formalized; today we'd hand (P2)–(P5) to a quadratic programming solver. The structure — efficient set as connected segments between "corner portfolios" — is still how constrained frontiers behave.
5. **Diversification quality = covariance structure.** The railway-stocks passage maps directly onto sector/industry exposure aggregation: measuring concentration by *count* of positions is exactly the mistake the paper warns against.
6. **Variance is one choice of risk measure.** Markowitz notes σ or σ/E give the same efficient set. Downside measures (semivariance — which he explored later — VaR, CVaR) do not, which matters for option-heavy books with asymmetric payoffs (his own third-moment discussion, S1, anticipates this).

---

## 6. Successors

*The paper queue has moved to the central registry in [`INDEX.md`](INDEX.md).* Direct descendants worth flagging from here: Sharpe (1964) CAPM (equilibrium consequence of E-V), Markowitz (1959) semivariance, and factor risk models (the practical answer to the σᵢⱼ estimation problem this paper defers).

---

*Last updated: 2026-07-13 — consolidated into `docs/papers/`; originally added 2026-07-10.*
