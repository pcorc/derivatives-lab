# COMPONENT CATALOG — every component requested by the specifications

Generated 2026-11-23 from the Phase-0 review (independent full reads of each spec, gap-checked against `src/dlab` at commit `70101d3`). Each entry records purpose, inputs, outputs, core equations, dependencies, status in the existing code, and acceptance criteria as the spec states them. **Equations and acceptance values are as written in the spec — check `specs/ERRATA.md` before implementing.** The plan phase that schedules each component is in `IMPLEMENTATION_PLAN.md` §4; `docs/TRACEABILITY.md` tracks implementation.

Status legend: `implemented` · `partial` · `missing` · `conflicts_with_existing`. Kind legend: paper_replication · established_method · project_extension · heuristic · infrastructure · visualization.

## DO — Defined-Outcome Structures

Spec: `specs/SPEC_DEFINED_OUTCOME_STRUCTURES.md` · Plan phase(s): P4

Specifies a new subpackage dlab.structures for four-leg European cash-settled FLEX buffer/cap structures on SPY: long ~1%-strike deep call (synthetic equity), long 100% put, short 90% put (10% buffer), short OTM call whose strike is solved (the plug) so that the package cost equals multiplier x reference. The remaining (1-m) x reference is a cash sleeve. Four jobs: (A) the roll plug solve with brentq on a strictly monotone objective, where the smile is re-queried at each trial strike; (B) a daily mark giving per-leg blotter, package value, fund NAV per reference share, dollar Greeks (sticky-strike) and outcome status; (C) engine comparison that separates numerical-method effects (lattice/FDM vs BS, which must be about 1bp) from model/smile effects (Merton, Heston); (D) cap sensitivities by re-solving (vol level, slope, rate, multiplier, per-leg +1 vol pt Jacobian). Nothing in src/dlab implements any of it. All engines it wraps already exist (BS, CRR/LR, FDM, Merton, Heston, implied vol, rational bounds). All regression anchors (T1/T2, F1/F2) come from absent sandbox prototypes run on mock parameters. I reproduced T1/T2/F1/F2 exactly with the existing library. However, the T1 Heston row (cap 23.6158%) is a numerical artifact: with the default 160-node quadrature the library's Heston CF underprices the 1%-strike deep call by 8.03/share, and the correct Heston cap is 13.81%. Only the Ticket-B reconciliation needs real data. Everything else runs on synthetic inputs.

### DO.C01 definitions.py data layer (Leg, BufferCapTerms, SetStructure, LegRow, RollResult, MarkResult)

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/structures/definitions.py`
- **Purpose:** Ticket terms in ratio and dollar strike conventions; result schemas
- **Inputs:** reference, multiplier, expiry\|term_years, ratios or dollar strikes, contracts, sides
- **Outputs:** Leg lists in dollars; typed result containers
- **Core equations / algorithm:** K_d=deep_ratio*L, K_a=buffer_start*L, K_b=buffer_end*L (L = strike-setting level, default reference S0); side BYO=+1, SLO=-1; contract=100 shares; T=ACT/365(valuation,expiry)
- **Depends on:** day-count/date utilities
- **Existing code:** Closest: src/dlab/core/instruments.py:13 Option(right,strike,expiry[years float],style,multiplier=100); :33 Position(quantity,instrument); src/dlab/core/result.py:24 GreekVector, :37 PricingResult. No structures/ package exists (grep for plug/buffer/structures in src: none).
- **Gap:** Create all dataclasses. BufferCapTerms as listed (contracts and strike_convention without defaults after defaulted fields) is invalid dataclass ordering unless kw_only=True. Need an ACT/365 date->T utility (none in repo; Option.expiry is years). Leg side Literal[+1,-1]: use int with validation. Must carry three distinct levels: execution spot, budget reference, strike-setting level.
- **Acceptance (as written in spec):** fixed_legs() returns dollar strikes 0.01/1.00/0.90 x level; Ticket B dollar strikes round-trip to ratios

### DO.C02 marks.py VolMarks protocol + FlatVol, LogMoneynessSkew, PerLegMarks

- **Status / kind:** `missing` · heuristic · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/structures/marks.py`
- **Purpose:** Strike-dependent vol function queried at every priced strike (smile enters as a function)
- **Inputs:** atm, slope, floor, forward; or leg->vol mapping
- **Outputs:** sigma(K) array
- **Core equations / algorithm:** F=S0 e^{(r-q)T}; sigma(K)=max(sigma_ATM - s*ln(K/F)*sigma_ATM, floor); prototype (0.16,0.55,0.09) roll, sigma_ATM=0.155 daily
- **Depends on:** definitions
- **Existing code:** None. core/market.py:10 Market.sigma is scalar/array only, no strike function.
- **Gap:** Implement protocol __call__(K)->sigma. LogMoneynessSkew must hold its forward fixed under spot bumps (true sticky-strike); the spec does not say whether F re-anchors under spot/rate bumps. PerLegMarks needs a specified interpolator/extrapolator for the moving plug strike. Optional clamp for the 1% strike (extrapolated sigma=0.568, harmless).
- **Acceptance (as written in spec):** sigma(0.9S0)=0.1719, sigma(S0)=0.1627, sigma(1.1568S0)=0.1498 under mock params; s=0 reproduces FlatVol cap 16.2182%

### DO.C03 marks.py QuoteLadder (PCHIP on call prices) + CalibratedSurfaceAdapter stub

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/structures/marks.py`
- **Purpose:** Model-free plug solve off dealer quote ladders; seam for Phase-2 calibrated surfaces
- **Inputs:** strike ladder, call quotes, S, r, q, T
- **Outputs:** price(K) per share
- **Core equations / algorithm:** C(K)=PCHIP(K_i,C_i); P(K)=C(K)-S e^{-qT}+K e^{-rT}; refuse K outside [K_min,K_max]
- **Depends on:** chain snapshot data model, rational bounds checker
- **Existing code:** scipy available (pyproject.toml:10). No interpolation code in repo.
- **Gap:** Signature QuoteLadder(strikes, call_quotes, r, q, T) lacks spot/forward, which put-via-parity needs. PCHIP preserves monotonicity but NOT convexity, so the interpolant can violate butterfly between nodes even when nodes pass. The no-extrapolation rule makes the 1% deep leg unpriceable from a ladder: it needs a forward-intrinsic/parity rule. Stub raises NotImplementedError.
- **Acceptance (as written in spec):** extrapolation raises; injected butterfly violation refused

### DO.C04 pricing.py PackagePricer protocol + BSMarksPricer

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/structures/pricing.py`
- **Purpose:** Per-strike European leg pricing under BS with marks(K)
- **Inputs:** spot, r, q, T, VolMarks
- **Outputs:** per-share price (+Greeks)
- **Core equations / algorithm:** C=S e^{-qT}N(d1)-K e^{-rT}N(d2); P=K e^{-rT}N(-d2)-S e^{-qT}N(-d1); d1=[ln(S/K)+(b+sigma^2/2)T]/(sigma sqrtT), b=r-q; sigma=marks(K)
- **Depends on:** marks, dlab.models.black_scholes
- **Existing code:** src/dlab/models/black_scholes.py:37 price(S,K,T,r,sigma,q,right,greeks) vectorized, analytic Greeks :71-100; degenerate T<=1e-12 -> plain intrinsic :65-67
- **Gap:** Adapter layer missing. Protocol price(K,right)->float has no Greeks path, but RollResult/MarkResult need a GreekVector. Add price_with_greeks or return PricingResult. Add name/kind labels.
- **Acceptance (as written in spec):** parity C-P=S e^{-qT}-K e^{-rT} per leg

### DO.C05 pricing.py LatticePricer, FDMPricer (method checks)

- **Status / kind:** `partial` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/structures/pricing.py`
- **Purpose:** Show numerical method does not move the cap
- **Inputs:** flat sigma, steps / grid
- **Outputs:** price(K)
- **Core equations / algorithm:** CRR u=e^{sigma sqrt dt}; FDM log-space theta-scheme; halfwidth=max(5 sigma sqrtT,\|ln(K/S)\|+3 sigma sqrtT)
- **Depends on:** dlab.models.binomial, dlab.models.finite_difference
- **Existing code:** binomial.py:102 price(...,steps=501,method='crr'); LR forces odd steps :70; finite_difference.py:31 price(...,n_space=401,n_time=200, CN+Rannacher), vol-aware domain :63
- **Gap:** Adapters missing. T1 binomial row = CRR (library default), not LR: LR-801 gives 16.2182% = BS exactly. T1 FDM row needs n_space=301 (library default is 401, giving 16.2202%). FDMPricer must price strikes one at a time: chain-vectorizing with the 1% strike widens the shared grid and gives put errors of -0.25/-0.097.
- **Acceptance (as written in spec):** CRR-801 cap 16.2088%, FDM(301x200) cap 16.2198%, within 5bp of BS-flat 16.2182%

### DO.C06 pricing.py MertonPricer, HestonPricer (model engines)

- **Status / kind:** `conflicts_with_existing` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/structures/pricing.py`
- **Purpose:** Alternative-dynamics cap comparison
- **Inputs:** model params (risk-neutral)
- **Outputs:** price(K)
- **Core equations / algorithm:** Merton: w_k=w_{k-1} lam' T/k, lam'=lam m_J, m_J=e^{mu_J+delta^2/2}, sigma_k=sqrt(sigma^2+k delta^2/T), r_k=r-lam(m_J-1)+k ln m_J/T; sigma_diff=sqrt(max(sigma_ATM^2-lam(mu_J^2+delta^2),eps)). Heston trap-free CF per §3.7 (matches heston.py:44-55)
- **Depends on:** dlab.models.merton, dlab.models.heston, Heston CF quadrature robustness
- **Existing code:** merton.py:57 price(...,lam,mu_j,delta) recursive weights :45-54, mass 1-1e-12 cap 400 :31-32; heston.py:75 price(S,K,T,r,q,...,n_nodes=160,u_max=200) :40-41
- **Gap:** Adapters missing. The existing Heston CF with default 160 GL nodes on (0,200] under-resolves exp(-iu lnK) at K=0.01S: deep call 721.454 vs forward intrinsic 729.489 (err -8.03). Error is -0.0018 at 0.05S and <1e-8 at >=0.1S. Fix: n_nodes>=400, or price the deep leg by forward intrinsic/parity. With the fix, the Heston cap becomes 13.81% (plug 848.31), not 23.6158%. Merton deep leg is accurate (err 1e-10).
- **Acceptance (as written in spec):** Merton cap 15.7565% (sigma_diff=0.105594); Heston row must be re-baselined after quadrature fix

### DO.C07 pricing.py LadderPricer

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/structures/pricing.py`
- **Purpose:** Quote-driven (model-free) pricer
- **Inputs:** QuoteLadder
- **Outputs:** price(K)
- **Core equations / algorithm:** as QuoteLadder
- **Depends on:** QuoteLadder, rational bounds checker
- **Existing code:** diagnostics.py:12 rational_bounds_report (needs S,T; default NaN would flag violations)
- **Gap:** Needs a rule for the deep leg, run the no-arb pre-check on nodes, and refuse extrapolation
- **Acceptance (as written in spec):** refuses out-of-range K; refuses arbitrageable ladder

### DO.C08 roll.py solve_plug

- **Status / kind:** `missing` · project_extension · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/structures/roll.py`
- **Purpose:** Solve short-call strike so package cost = m x reference; cap = K/S0-1
- **Inputs:** BufferCapTerms, PackagePricer, bracket, xtol
- **Outputs:** RollResult{plug_strike, cap, required_credit, fixed_cost, budget, blotter, greeks, dollar_greeks, diagnostics}
- **Core equations / algorithm:** Pi(K_c)=C(K_d)+P(K_a)-P(K_b)-C(K_c); fixed=C(K_d)+P(K_a)-P(K_b); c*=fixed-mS0; g(K)=fixed-C(K)-mS0 increasing; brentq on [1.01S0,3S0], upper x2 up to 10S0 if g(hi)<0; xtol<=1e-6; post-check \|Pi(K)-mS0\|<=1e-8 S0; cap=K_plug/S0-1
- **Depends on:** definitions, pricing, exposure aggregation
- **Existing code:** scipy.optimize.brentq already used in vol/implied.py:11
- **Gap:** Entire algorithm. Signature lacks the strike-setting-level argument that §6.1/§7 require. Pricer spot vs terms.reference consistency is not enforced. Existence pre-check should separate 'root below K_lo (cap<1%)' from 'no root' (global existence is 0<c*<S e^{-qT}). Greeks/dollar Greeks for the blotter.
- **Acceptance (as written in spec):** skew marks: plug 862.2231, cap 15.6756%; flat 16%: plug 866.2671, cap 16.2182%; budget residual <=1e-8 S0 (observed 7.7e-10); c*<=0 and c*>=C(K_lo) raise diagnostic errors

### DO.C09 mark.py mark_structure (daily mark, NAV, outcome)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/structures/mark.py`
- **Purpose:** Revalue set structure: blotter, package value, NAV, dollar Greeks, outcome stats
- **Inputs:** SetStructure, valuation date\|T, spot, r, q, VolMarks
- **Outputs:** MarkResult
- **Core equations / algorithm:** package=sum eps_i V_i; options_nav_usd=package*contracts*100; cash_sleeve_usd=(1-m)*reference*contracts*100; NAV/ref share=Pi_mark+(1-m)S0 (=S0 at inception); cap_remaining_vs_spot=K_cap/spot-1; buffer_start_distance=K_a/spot-1; spot_vs_reference
- **Depends on:** definitions, marks, pricing, exposure aggregation, day-count/date utilities
- **Existing code:** BS Greeks black_scholes.py:71-100; GreekVector result.py:24
- **Gap:** Entire function. Blotter IV for the deep leg is ill-posed: implied_vol returns 0.0 at the lower bound, so report None. Spec records no prototype blotter numbers for the Phase-1 acceptance. Cash sleeve earns no interest and carries no fees.
- **Acceptance (as written in spec):** inception identity package=mS0, NAV=S0 to 1e-8 S0; F5 check (my computation): Ticket-B legs at spot 745.38, T=307/365, sigma_ATM 0.155, F off spot: package 741.508, delta 0.584

### DO.C10 Dollar-Greek aggregation

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/structures/mark.py (lift later to exposures/)`
- **Purpose:** Desk dollarization of package Greeks (prototype for Phase-3 exposure engine)
- **Inputs:** leg GreekVectors, sides, spot, contracts
- **Outputs:** {delta_usd, gamma_usd_1pct, vega_usd_pt, theta_usd_day}
- **Core equations / algorithm:** M=contracts*100; Delta$=Delta*S*M; Gamma$_1%=0.5*Gamma*(0.01S)^2*M; vega$_pt=vega/100*M; Theta$_day=theta/365*M; theta=dV/dt (calendar)
- **Depends on:** exposure aggregation
- **Existing code:** Documented only: docs/core-concepts.md:100, docs/option-pricing-models.md:466-480 (same formulas). No code.
- **Gap:** Pure function of legs+market. Mixed engine conventions break aggregation: Heston vega=dV/d sqrt(v0) (heston.py:127-130), LR theta by bump, Merton vega wrt diffusion sigma. Vega must be labeled per engine.
- **Acceptance (as written in spec):** exact vs hand arithmetic; package delta at inception ~0.546 (band 0.3-0.8)

### DO.C11 sensitivity.py cap_curve / leg_bump_jacobian / compare_engines

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/structures/sensitivity.py`
- **Purpose:** Cap vs atm/slope/rate/multiplier; per-leg +1 vol pt Jacobian; multi-engine table with method-check assertion
- **Inputs:** terms, pricer factory, grids
- **Outputs:** tables/curves
- **Core equations / algorithm:** cap(theta+h) via full re-solve; Jacobian Δcap_i=cap(marks+0.01 at leg i)-cap(base); method check \|Δcap\|<5bp or \|ΔK\|<0.5
- **Depends on:** roll, implied vol solver
- **Existing code:** vol/implied.py:17 implied_vol for engine smiles (scalar S/T/r/q)
- **Gap:** All missing. leg_bump_jacobian(terms, marks, bump) lacks spot/r/q/T. Bump semantics needed to hit T2: fixed legs bumped at their own strike only, plug leg bumped as a parallel shift of the call wing for every trial K. Rate curve: say whether the skew forward re-anchors (r=2%: 11.0913% vs 11.2732%).
- **Acceptance (as written in spec):** T2: deep +0.0000, long put 14.0154 (-1.6602), short put 17.0251 (+1.3495), short call 17.1439 (+1.4682); cap increasing in sigma_ATM, r, m; Jacobian loop <10s

### DO.C12 scenarios.py spot x vol grid (sticky-strike)

- **Status / kind:** `partial` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/structures/scenarios.py`
- **Purpose:** Scenario P&L grid T3
- **Inputs:** SetStructure, marks, grids
- **Outputs:** P&L matrix
- **Core equations / algorithm:** P&L(ds,dv)=M*sum eps_i[V_i(S(1+ds), sigma(K_i)+dv)-V_i(S,sigma(K_i))]; ds∈{-10,-5,-2,0,2,5,10}%, dv∈{-3,0,3}pts
- **Depends on:** mark
- **Existing code:** core/market.py:23 scenario_grid(spot, sigma scalar, shifts) -> meshgrid
- **Gap:** Existing helper uses a scalar sigma. Need a per-leg strike vol plus a parallel shift with an explicit sticky-strike flag (skew forward frozen) and dollar P&L vs base.
- **Acceptance (as written in spec):** no anchored numbers; qualitative corners only

### DO.C13 Expiry payoff / defined-outcome profile

- **Status / kind:** `missing` · project_extension · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/structures/mark.py or scenarios.py`
- **Purpose:** nav_T(S_T) and payoff invariants (F4/F5)
- **Inputs:** legs, m, S0
- **Outputs:** payoff curve
- **Core equations / algorithm:** nav_T=sum eps_i max(phi_i(S_T-K_i),0)+(1-m)S0; slope∈{0,1}
- **Depends on:** definitions
- **Existing code:** none
- **Gap:** Implement. Note the correct upside bound is cap+(1-m)-K_d/S0, not cap+(1-m).
- **Acceptance (as written in spec):** slope in {0,1}; buffer region fund return = (1-m)-deep_ratio = +0.11% under mock

### DO.C14 Quote-ladder no-arb integration

- **Status / kind:** `partial` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/structures/marks.py / pricing.py`
- **Purpose:** Run rational bounds before solving on user ladders
- **Inputs:** K, call quotes, S,T,r,q
- **Outputs:** pass/violations
- **Core equations / algorithm:** Merton-1973 Part I bounds; second difference >= 0
- **Depends on:** rational bounds checker
- **Existing code:** src/dlab/diagnostics.py:12-67 rational_bounds_report (bounds, monotone, slope, convexity, parity)
- **Gap:** Wire it in. It checks nodes only, not the PCHIP interpolant, and needs S,T passed (defaults NaN).
- **Acceptance (as written in spec):** injected butterfly refused

### DO.C15 test_structures.py invariant battery + regression anchors

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/tests/test_structures.py`
- **Purpose:** Phase-2 validation
- **Inputs:** mock params §4
- **Outputs:** pytest suite
- **Core equations / algorithm:** see §9 list
- **Depends on:** roll, mark, sensitivity
- **Existing code:** tests dir has 3 files, 43 collected tests (22+1 parametrized, 13, 7); 4 measures tests fail on numpy 1.26 (np.trapezoid at measures.py:92,93,158)
- **Gap:** All 11 items. Item 7 (T=1e-6, tol 1e-6) fails as written. Heston T1 anchor must not be pinned at 23.6158%. The baseline '43 passed' is not true in the current env.
- **Acceptance (as written in spec):** all invariants pass; original suite green

### DO.C16 Ticket-B reconciliation harness

- **Status / kind:** `missing` · project_extension · spec priority: Phase 2 (skipped until data)
- **Proposed path (spec):** `src/dlab/tests/test_structures.py (skipped) + runbook`
- **Purpose:** Research-grade target: solved plug vs realized 865.49
- **Inputs:** execution-day spot, r, q/dividends, per-leg fills/IVs
- **Outputs:** residual report
- **Core equations / algorithm:** \|K_plug_model-865.49\|<=tol; residual decomposition (mid-vs-fill, skew)
- **Depends on:** roll, QuoteLadder
- **Existing code:** none
- **Gap:** Skipped parameterized test + runbook. Target ambiguous: 17.83% vs printed reference 734.53, but 17.09% vs strike-setting level 739.17.
- **Acceptance (as written in spec):** ships skipped with runbook

### DO.C17 io.py ticket ingestion (optional)

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 3 (only if decided)
- **Proposed path (spec):** `src/dlab/structures/io.py`
- **Purpose:** Excel/SQL ticket ingestion
- **Inputs:** Excel tickets / SQL
- **Outputs:** BufferCapTerms/SetStructure
- **Core equations / algorithm:** schema: symbol, exercise_style, settlement, trade_date, expiry, type, strike_or_ratio, strike_convention, qty, side, reference, multiplier
- **Depends on:** chain snapshot data model
- **Existing code:** pyproject.toml has only [test] extra; distribution name is 'dlab' not 'derivatives-lab'
- **Gap:** Blocked on human decision §7-6. pandas/openpyxl only behind an [io] extra.
- **Acceptance (as written in spec):** decision recorded first

### DO.C18 Reporting layer F1-F8, T1-T3

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `examples/ (matplotlib behind [viz] extra)`
- **Purpose:** Regenerate figures/tables, one command each
- **Inputs:** mock params
- **Outputs:** PNG/tables
- **Core equations / algorithm:** see figures
- **Depends on:** plotting layer, sensitivity, scenarios
- **Existing code:** no examples/, notebooks/; matplotlib not a dependency
- **Gap:** All. Need a viz extra in pyproject.toml. F2 and F8 parameters are incompletely stated.
- **Acceptance (as written in spec):** anchors match where recorded

### DO.C19 Algorithm E measures pipeline on fund chain

- **Status / kind:** `partial` · established_method · spec priority: Phase 4 optional
- **Proposed path (spec):** `reuse src/dlab/measures.py`
- **Purpose:** BL density, MFIV, fear ratio on structure's chain
- **Inputs:** dense call strip, P-side drift/vol
- **Outputs:** density diagnostics, MFIV
- **Core equations / algorithm:** q(K)=e^{rT} d2C/dK2; sigma2_MF=(2/T)sum dK_i/K_i^2 e^{rT}Q(K_i)-(1/T)(F/K0-1)^2
- **Depends on:** model-free implied variance, chain snapshot data model
- **Existing code:** measures.py:51 q_density_from_calls, :106 p_density_lognormal, :133 fear_ratio, :174 model_free_implied_variance, :235 variance_risk_premium, :272/:294 Heston Eq.27
- **Gap:** Functions exist but use np.trapezoid (numpy>=2), which conflicts with the numpy>=1.26 floor. Pipeline glue missing.
- **Acceptance (as written in spec):** BL mass~1, mean~forward

### DO open questions recorded by the spec

- [high] Execution-day market data for Ticket B (spot at fill, funding rate, dividend assumption, per-leg traded IVs/prices) — *spec default:* Reconciliation harness parameterized, shipped skipped with runbook
- [high] Strike-setting level vs reference: which level do 1.00/0.90 ratios apply to; is budget m x reference or m x that level? (Ticket B strikes are exact ratios of 739.17, not 734.53) — *spec default:* solve_plug accepts optional strike-setting level distinct from budget reference; budget = m x reference
- [high] Dividend treatment for FLEX pricing: continuous yield vs discrete schedule (drives deep-leg value) — *spec default:* continuous yield q
- [medium] Fees/expenses inside (1-m): pure cash or amortized expenses; does the sleeve accrue interest? — *spec default:* pure cash; NAV per ref share = S0 at inception
- [medium] Day-count and settlement conventions for FLEX valuation/expiry — *spec default:* ACT/365
- [medium] Marks data source/schema; build io.py for Excel ticket ingestion? — *spec default:* do not build io.py until decided; pandas/openpyxl only behind [io] extra
- [low] Multi-fund rollup hooks now or defer to Phase 3 — *spec default:* none stated (lean defer)
- [low] Bjerksund-Stensland 2002 primary-source check (inherited) — *spec default:* non-blocking; legs European
- [medium] Mock skew form/params (0.16/0.55/0.09), mock r=4.2%, q=1.18% — *spec default:* placeholder marks only
- [medium] Sticky-strike for scenarios and Greeks; does LogMoneynessSkew forward stay frozen under spot/rate bumps? — *spec default:* sticky-strike (forward behaviour unstated)
- [low] Brentq bracket [1.01S0,3S0] with doubling to 10S0; tolerance 1e-8 S0 — *spec default:* as stated
- [low] Merton variance-matching recipe and Heston textbook params for engine comparison — *spec default:* heuristic, report without assertion
- [high] (Added) T1 Heston anchor: re-baseline after fixing CF quadrature for the 1% strike (13.81% vs recorded 23.62%)? — *spec default:* spec treats 23.6158% as valid anchor
- [medium] (Added) Method-check engine identity: CRR vs LR at 801 steps, FDM grid 301x200 vs library default 401 — *spec default:* unstated; anchors imply CRR + 301x200
- [medium] (Added) Deep-leg pricing for LadderPricer (no extrapolation allowed) and blotter IV for deep leg — *spec default:* unstated
- [high] Final merge sign-off — *spec default:* mandatory human sign-off before merge

**DO Data requirements:**

- Ticket A/B fields: transcribed in spec §2.1; the Excel tickets themselves are not in repo
- Ticket B execution-day (2026-05-19) SPY spot at fill, ~1y funding rate (SOFR/Treasury/box-implied), SPY dividend yield or discrete schedule, per-leg FLEX fill prices/IVs (needed only for reconciliation)
- FLEX dealer quote ladders / SPY listed chain around roll and valuation dates (strikes ~85-130% of spot, ~1y expiry) for QuoteLadder/PerLegMarks
- Custodian/accountant marks for a chosen date (mark_structure comparison)
- Strike-setting level source (prior close / inception NAV), e.g. 739.17 for Ticket B
- Synthetic data suffices for Phases 1, 3, 4 and all T1/T2/F1/F2 anchors (fully stated mock params, deterministic). Only the reconciliation and custodian comparison need real data

**DO Packages:**

- scipy.optimize.brentq (existing dep)
- scipy.interpolate.PchipInterpolator (existing dep)
- datetime (stdlib) for ACT/365
- matplotlib: optional [viz] extra, Phase 4 only
- pandas, openpyxl: optional [io] extra, only if io.py approved
- pytest (existing [test] extra)

**DO Figures:**

- F1 CRR vs LR convergence \|V_tree(n)-V_BS\|, n odd 11..401, S=100,K=105,T=0.5,r=.05,q=.01,sigma=.22 (LR(201) err 7.41e-6 measured)
- F2 IV curves 70-130% for flat 22%, Merton(0.75,-0.10,0.25), Heston(2,0.05,0.6,-0.7,0.22^2); implicit S=K=100,T=0.5,r=.05,q=.01
- F3 package cost fixed-C(K) vs K/S0 in [1.02,1.5] with budget line mS0
- F4 fund return at expiry vs SPY return incl. sleeve, buffer band, cap marked (cap 15.68%)
- F5 current mark across spot vs payoff, Ticket-B strikes, valuation 2026-07-18, spot 745.38, T=307/365, sigma_ATM 0.155
- F6 smile per engine with structure strikes and plug zone 112-122% (Heston smile affected by quadrature caveat only at 1% strike)
- F7 cap vs sigma_ATM [0.10,0.25] and vs slope [0,1]
- T1 caps by engine; T2 per-leg Jacobian; T3 spot x vol P&L grid (no anchored numbers)
- F8 American panel (peripheral; strike grid unspecified, not reproducible)
- Proposed reconciliation figure (model cap vs 865.49), needs real data

**DO Strategy / backtest risks:**

- Not a backtest; no look-ahead/survivorship exposure in the core math. Reconciliation risk: tuning r/q/vol to hit 865.49 would overfit. The spec mitigates by requiring residual decomposition rather than calibration
- Timing: strike-setting level (likely prior close/inception NAV, 739.17) vs printed reference (734.53) vs execution spot are distinct timestamps. The spec flags this as interpretation and adds an optional level argument, but solve_plug's signature omits it
- Execution: mid vs fill and bid/ask on FLEX legs are unmodeled. Plug solved off marks is not a tradable zero-cost cap (acknowledged for the frozen-vol bias, partially for mid-vs-fill)
- Transaction costs and fund fees are not modeled. The sleeve (1-m)S0 is treated as non-accruing cash, so the NAV path and payoff offsets ignore interest and expense accrual (open item 4)
- Discrete dividends vs continuous q shifts the carry-driven deep leg and can move the cap more than the model effects (risk (a), acknowledged)
- Day count: mock uses T=1.0 while ACT/365 for Ticket A gives 0.99726; a small but systematic cap shift
- Numerical risk not addressed: Heston CF quadrature fails at 1% strike, and FDM chain-vectorization with the deep strike degrades put accuracy. Both silently distort cap comparisons
- Sticky-strike scenarios ignore smile dynamics (sticky-delta/local-vol delta). Spec requires naming the convention but does not quantify the difference

**DO Conventions:**

- T in years ACT/365 valuation->expiry (proposed; prototypes used T=1.0 even though Ticket A dates give 364/365=0.99726)
- r continuously compounded; q continuous dividend yield; b=r-q; DF e^{-rT}, e^{-qT}
- vols annualized decimals; prices per share; 1 contract=100 shares; BYO=+1, SLO=-1
- Greeks raw calculus: vega per 1.00 vol, theta=dV/dt calendar (negative for long), rho per 1.00 rate; opt-in greeks=True, else None
- Dollarization: Delta$=Delta*S*M; Gamma$ per 1%=0.5*Gamma*(0.01S)^2*M; vega$ per pt=vega/100*M; Theta$ per day=theta/365*M; M=contracts*100 (matches docs/core-concepts.md:100)
- Sticky-strike for spot scenarios and Greeks: each leg's IV fixed at its strike; must be named. LogMoneynessSkew forward must stay frozen for this to hold
- All measures Q (risk-neutral); Heston params starred (risk-neutral); P only in optional Algorithm E with provenance labels
- Cap = K_plug/S0 - 1 relative to budget reference S0 (ambiguous vs strike-setting level)
- Budget = m*S0 per share; cash sleeve (1-m)*S0, no interest accrual, no fees
- Heston 'vega' = dV/d sqrt(v0) in library, not dV/dsigma: label it when aggregating

**DO Validation targets:**

- T1 to 4dp: BS flat 16.2182% (866.2671), CRR-801 16.2088%, FDM 301x200 16.2198%, BS+skew 15.6756% (862.2231), Merton 15.7565%; Heston row re-baselined (13.8086% with n_nodes>=400)
- T2 Jacobian: 0.0000 / -1.6602 / +1.3495 / +1.4682 cap pts
- Method-check rows within 5bp of BS-flat (observed 0.94bp CRR, 0.16bp FDM)
- Budget identity <=1e-8 S0 every pricer
- Inception identity: package = mS0, NAV/ref share = S0
- Payoff slope in {0,1}; plateau = cap+(1-m)-deep_ratio
- Cap strictly increasing in sigma_ATM, r, m
- Deep-leg \|Δcap\|<1e-6 under vol bump; deep-leg vega≈0
- Package delta at inception ~0.546 in (0.3,0.8)
- Quote ladder: butterfly violation refused; extrapolation raises
- F1: \|LR(201)-BS\|<1e-5; F2 ATM 7.1433/9.1557/6.7993
- Library anchors: Hull call 4.759422; MFIV=sigma^2 to 5e-5; BL mass~1, mean~forward; Heston Eq.27 round trip
- Ticket-B plug within tolerance of 865.49 (skipped until data)
- Additional: Heston deep call equals forward intrinsic to 1e-6 (regression guard for quadrature)

## GP — Greek P&L Attribution

Spec: `specs/SPEC_GREEK_PNL_ATTRIBUTION.md` · Plan phase(s): P3

Proposes a Greek exposure and P&L attribution engine (new dlab packages greeks/, exposure/, attribution/, examples/, viz/), built from one infographic (greek_attribution_template.png, not in the repo) plus standard BSM maths and existing project docs. Scope: analytic BSM Greeks up to second order (adds vanna, volga, charm, dV/dq), a single ConventionSet/to_display layer (raw Greeks inside, display scaling only at the edge), aggregation from position to underlying, structure and fund (options plus equity), Taylor attribution (Level A = the infographic's four terms; Level B adds rho, vanna, volga and charm) with a residual, full revaluation, step-wise and Shapley revaluation that leave no residual, a gamma–theta (realized minus implied variance) decomposition, scenario grids, and reproduction of every infographic number as golden test values. Nothing in this spec is implemented yet. What exists: first-order analytic BS Greeks, GreekVector/PricingResult, the dlab.price dispatcher, a scalar implied-vol solver, a basic spot×vol meshgrid helper, and per-model bump Greeks. I checked the arithmetic myself. The higher-order Greek formulas, put–call identities, Hull benchmark, §4.7 step-1 inference and §9.4 golden values all hold. Problems found: the §4.7 cross-check σ (0.529 should be 0.525); the §9.6 'Level B' column leaves out charm, which contradicts the §3.6 definition; and the §9.2 theta finite-difference tolerance can't be met with the stated one-day one-sided bump. The spec also clashes with the existing core schemas (Option/Position/Market), the test location, and the parallel greeks/attribution/exposure layouts proposed by GREEKS_DISTRIBUTIONS_VOLFORECAST, DERIVATIVES_LAB and black_scholes_1973.

### GP.C01 BSM higher-order Greeks (vanna, volga, charm, dV/dq)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/greeks/bsm_higher_order.py or models/black_scholes.py`
- **Purpose:** Second-order/cross terms for Level B Taylor and display
- **Inputs:** right,S,K,tau,r,q,sigma broadcastable
- **Outputs:** GreekVector raw units
- **Core equations / algorithm:** d1=[ln(S/K)+(b+σ²/2)τ]/(σ√τ), d2=d1−σ√τ; Vanna=−e^{−qτ}φ(d1)d2/σ; Volga=ν d1 d2/σ; Charm_C=q e^{−qτ}N(d1)−e^{−qτ}φ(d1)(2bτ−d2σ√τ)/(2τσ√τ); Charm_P=−q e^{−qτ}N(−d1)−same; dV/dq: C −Sτe^{−qτ}N(d1), P +Sτe^{−qτ}N(−d1). Charm=∂Δ/∂t per year (calendar forward).
- **Depends on:** higher-order BSM Greeks (shared)
- **Existing code:** src/dlab/models/black_scholes.py:71-100 (first-order only: delta,gamma,vega,theta,rho); no vanna/volga/charm anywhere in src (grep)
- **Gap:** Add closed forms (in black_scholes.py or greeks/bsm_higher_order.py) with degenerate handling; all four formulas verified vs central FD here at 4 parameter points, call and put. Same capability also wanted by GREEKS_DISTRIBUTIONS (adds veta/speed/zomma/color/ultima): single owner needed.
- **Acceptance (as written in spec):** FD agreement <1e-3 rel (second order); Vanna_C=Vanna_P, Volga_C=Volga_P; charm_C−charm_P=q e^{−qτ}; vectorized == scalar loop

### GP.C02 GreekVector extension

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/core/result.py`
- **Purpose:** Optional raw fields vanna, volga, charm, dV_dq + model_id, convention_tag, measure='Q'
- **Existing code:** src/dlab/core/result.py:23-33 GreekVector(delta,gamma,vega,theta,rho, extras dict), @dataclass(slots=True) NOT frozen; no measure/model_id fields; PricingResult.diagnostics['model'] at black_scholes.py:101
- **Gap:** Add optional fields with None defaults (or use extras), keep backward compatibility; spec §5.2 says all dataclasses frozen=True, but the existing class isn't frozen. Add measure label.
- **Acceptance (as written in spec):** existing tests unchanged; None propagates as missing in aggregation

### GP.C03 ConventionSet + to_display / DisplayGreeks

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/greeks/conventions.py, src/dlab/exposure/dollar_greeks.py`
- **Purpose:** Single raw→display/dollar conversion layer
- **Inputs:** GreekVector, N, S, ConventionSet(day_count ACT/365, theta_basis calendar, vega_unit vol_point, rho_unit pct, gamma_dollar half_gamma_1pct, vol_move sticky_strike, greek_eval t0, taylor_level B)
- **Outputs:** DisplayGreeks with unit strings
- **Core equations / algorithm:** DeltaDollars=NΔS; GammaDollars1%=N·½Γ(0.01S)² (alt 1%-gamma NΓS²/100); Vega$/volpt=Nν/100; Theta$/day=NΘ/365 (or /252); Rho$/1%=Nρ/100; N=nM
- **Existing code:** Docs only: docs/option-pricing-models.md:102-105 (Θ/365, ρ/100), :470-483 (dollar Greeks, never persist display); no code
- **Gap:** New module; trading-day basis needs holiday calendar (unresolved). Competes with GREEKS spec greeks/units.py ContractSpec (sessions_per_year=252 default) and black_scholes_1973 exposure/translate.py.
- **Acceptance (as written in spec):** raw→display→raw round trip; per-day theta = annual/365; vega/pt = raw×0.01; infographic F2 numbers

### GP.C04 Instrument/Equity/Position schema

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 1 (Equity), Phase 3 (ids/hierarchy)
- **Proposed path (spec):** `src/dlab/core/instruments.py`
- **Purpose:** IDs (instrument_id, underlying_id, fund_id, structure_id), kind equity/option, expiry date, multiplier
- **Depends on:** position/instrument data model
- **Existing code:** src/dlab/core/instruments.py:13-38: Option(right 'call'/'put', strike, expiry float YEARS, style, multiplier=100.0); Position(quantity, instrument: Option\|None — None means shares)
- **Gap:** Spec uses right 'C'/'P', expiry as date, string IDs, frozen Position with fund/structure ids and as_of; says 'Option gains multiplier' but multiplier already exists. Need adapter or extension without breaking dlab.price (which reads option.expiry as τ). Equity can map to existing instrument=None convention.

### GP.C05 MarketSnapshot

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/core/market.py`
- **Purpose:** Timestamped multi-underlying state: spots, flat r, q per underlying, per-contract marks & IVs, source, measure='Q'
- **Depends on:** chain snapshot data model
- **Existing code:** src/dlab/core/market.py:9-20 Market(spot, rate, div_yield, sigma) single underlying, single sigma; carry b=r−q property
- **Gap:** New dataclass with dicts keyed by underlying/instrument, tz-aware as_of; day-count Δt from timestamps (no date layer exists).

### GP.C06 Aggregation (position→underlying→structure→fund)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1 (one underlying/fund); Phase 3 (multi)
- **Proposed path (spec):** `src/dlab/exposure/aggregation.py`
- **Purpose:** Linear rollups; raw within underlying, dollar Greeks across underlyings; equity contributes E_u to delta
- **Core equations / algorithm:** Δ_u=E_u+Σ N_iΔ_i; Γ_u=ΣN_iΓ_i; ν_u=ΣN_iν_i; Θ_u=ΣN_iΘ_i
- **Depends on:** exposure aggregation
- **Existing code:** none (Position exists, no aggregation code); ROADMAP.md:27-30 Phase 3
- **Gap:** New pure-numpy rollup with missing-value propagation, mixed multipliers, vega bucketing by expiry (Phase 3). Competes with DERIVATIVES_LAB exposures/aggregate.py and black_scholes_1973 exposure/translate.py.
- **Acceptance (as written in spec):** linearity; sum of parts = total; equity delta = share count; structure total = leg sum

### GP.C07 Taylor attribution Level A/B, t0/avg modes, residual

- **Status / kind:** `missing` · established_method · spec priority: Phase 1 (A/B, t0); Phase 2 (avg)
- **Proposed path (spec):** `src/dlab/attribution/taylor.py`
- **Purpose:** Risk-based P&L explain with unexplained residual
- **Inputs:** AttributionInput(positions, snap0, snap1, ConventionSet, method, step_order, actual_source∈{marks,model}), g0, g1
- **Outputs:** AttributionResult long format (component∈{delta,gamma,vega,theta,rho,vanna,volga,charm,carry,residual,actual})
- **Core equations / algorithm:** A: N[ΔΔS+½Γ(ΔS)²+νΔσ+ΘΔt]; B: A+N[ρΔr+VannaΔSΔσ+½Volga(Δσ)²+CharmΔSΔt]; ε=ΔV_actual−Σ; avg mode: first-order Greeks ½(g0+g1), gamma term omitted
- **Depends on:** higher-order BSM Greeks, ConventionSet, MarketSnapshot, implied vol solver
- **Existing code:** none
- **Gap:** New module; expiry-in-period exclusion + flags; avg-mode no-double-count rule must also cover vanna/charm (Δ1 contains them).
- **Acceptance (as written in spec):** zero-move ⇒ theta only; linearity, short=−long; residual ratio ≈8 when halving ΔS; infographic fixture

### GP.C08 Full revaluation + self-consistent IV

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/attribution/revaluation.py`
- **Purpose:** Model ΔV between snapshots; IVs backed out of marks so model reval = mark change
- **Core equations / algorithm:** ΔV_model=N[V(S1,σ1,t1,r1,q1)−V(S0,σ0,t0,r0,q0)]
- **Depends on:** implied vol solver, MarketSnapshot
- **Existing code:** src/dlab/api.py:25-67 dlab.price(option, market, model, greeks, **params); src/dlab/vol/implied.py:17-53 implied_vol (scalar S,T,r,q; per-element Brent loop; NaN outside bounds; 0.0 at lower bound)
- **Gap:** Batch over positions with differing τ/underlyings; τ1 from dates; IV solver not vectorized over S/T (loop per expiry); failure flags/fallback.
- **Acceptance (as written in spec):** with self-consistent IV equals mark change to ~1e-8 rel

### GP.C09 Step-wise (sequential) revaluation

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/attribution/revaluation.py`
- **Purpose:** Residual-free attribution by moving factors one at a time
- **Core equations / algorithm:** Theta_rv=V(S0,σ0,t1,r0)−V(S0,σ0,t0,r0); Spot_rv=V(S1,σ0,t1,r0)−V(S0,σ0,t1,r0); Vol_rv=V(S1,σ1,t1,r0)−V(S1,σ0,t1,r0); Rate_rv=V(S1,σ1,t1,r1)−V(S1,σ1,t1,r0); default order t→S→σ→r
- **Existing code:** none
- **Gap:** New; q is missing from the factor list, so the components don't telescope to §3.7 full revaluation when q moves.
- **Acceptance (as written in spec):** sum = full reval to 1e-10 rel; permutation changes components not total

### GP.C10 Shapley revaluation

- **Status / kind:** `missing` · heuristic · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/attribution/revaluation.py`
- **Purpose:** Order-independent residual-free attribution
- **Core equations / algorithm:** φ_i=Σ_{A⊆F\{i}} \|A\|!(k−\|A\|−1)!/k! [V(A∪{i})−V(A)]; 2^k pricings (k=4→16)
- **Existing code:** none
- **Gap:** New; batch (2^k, n_pos) pricing; k≤5.
- **Acceptance (as written in spec):** efficiency; symmetry; null factor → 0; ≈Taylor for small moves

### GP.C11 Gamma–theta (realized vs implied variance) decomposition

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/attribution/variance.py`
- **Purpose:** Bridge to variance-swap material; delta-hedged P&L
- **Core equations / algorithm:** r=q=0: ½Γ(ΔS)²+ΘΔt = ½ΓS0²[(ΔS/S0)²−σ0²Δt] (exact given BS Θ=−½σ²S²Γ); general: add (rV−bSΔ)Δt from PDE
- **Existing code:** none (dlab.measures has VRP/model-free variance but not this)
- **Gap:** New; spec does not state sign of carry terms explicitly; label as delta-hedged quantity.
- **Acceptance (as written in spec):** identity to 1e-12 when r=q=0

### GP.C12 numerical_greeks (model-agnostic bump engine)

- **Status / kind:** `partial` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/greeks/numerical.py`
- **Purpose:** Greeks for Heston/Merton/American via the price() contract
- **Core equations / algorithm:** central diffs: h_S=1e-4 S, h_σ=1e-4, h_t=1 day (one-sided forward in t), h_r=1e-4; mixed differences for vanna/volga/charm
- **Depends on:** calibration harness (for model params)
- **Existing code:** per-model bump code only: models/binomial.py:173-178 (_bump_vega_rho), approximations.py:169 (relative 1e-4 S), merton.py:20, monte_carlo.py:114 (CRN), heston.py:26-27,127 (vega = dV/d√v0)
- **Gap:** Generic engine over dlab.price; theta bump scheme must change to meet tolerance; Heston 'vega' is ∂V/∂√v0, not the implied-vol vega, so it can't be multiplied by a sticky-strike Δσ.

### GP.C13 Scenario grid with Taylor-error surface

- **Status / kind:** `partial` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/exposure/scenarios.py`
- **Purpose:** Spot×vol full revaluation vs Taylor
- **Existing code:** src/dlab/core/market.py:23-34 scenario_grid(spot, sigma, spot_shifts, vol_shifts) → meshgrid only
- **Gap:** Book-level revaluation + Taylor comparison; the spec's function is also named scenario_grid but has a different signature, so the names collide.
- **Acceptance (as written in spec):** centre cell 0; Taylor error O(3) near centre

### GP.C14 Edge-case handling/routing

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 1-2
- **Purpose:** τ≤0, tiny τ, σ→0, expiry in period, IV failure → flags/revaluation fallback
- **Existing code:** src/dlab/models/black_scholes.py:55-68,81,90,95-99: degenerate ⇒ theta=0, rho=0, delta by SPOT moneyness ×e^{−qτ}
- **Gap:** Spec wants Θ=NaN+flag at τ≤0 (existing returns 0). At σ→0 the existing code is wrong: S=99.5,K=100,r=5%,τ=1 gives price 4.377 but delta 0, theta 0, rho 0 (the true limit is 1, −4.756, 95.12). That breaks the PDE identity and the spec's forward-moneyness rule. Need a short_dated flag and an expired_in_period route.

### GP.C15 Infographic fixture + reproduce_infographic

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/examples/infographic.py`
- **Purpose:** Reproduce every printed number (F1/F2) with M=1, display units
- **Core equations / algorithm:** §9.4 table: 50, ±50, 0.52, 52, 15, ±15, −8, +51, −49, +58, raw vega 15, trap 0.15
- **Existing code:** none
- **Gap:** New fixture; must explicitly set multiplier=1 (existing Option default 100).
- **Acceptance (as written in spec):** exact equality with §9.4; literal-units trap asserted

### GP.C16 Parameter inference diagnostic (A11)

- **Status / kind:** `missing` · heuristic · spec priority: unspecified (A11)
- **Purpose:** Back out σ, τ from quoted display Greeks to catch unit errors
- **Core equations / algorithm:** σ²=−2Θ_annual/(S²Γ); τ=ν_raw/(S²σΓ); joint solve Γ,ν; implied delta vs quoted
- **Existing code:** none
- **Gap:** Diagnostic only

### GP.C17 Attribution diagnostics

- **Status / kind:** `missing` · heuristic · spec priority: Phase 2-3
- **Proposed path (spec):** `src/dlab/attribution/diagnostics.py`
- **Purpose:** Residual stats, explained ratio, outlier flags, optional FRTB-style tests
- **Existing code:** none (dlab/diagnostics.py is rational bounds only)
- **Gap:** New; thresholds \|ε\|≤max($X,5%\|actual\|) to be calibrated

### GP.C18 Visualizations F3/F4/F5 + heat maps

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `src/dlab/viz/{greek_curves,waterfall,heatmaps}.py`
- **Purpose:** Sign table, value curve with tangent deltas, waterfall, Taylor-vs-reval heat map, residual series, scatter
- **Depends on:** plotting layer
- **Existing code:** none; matplotlib not a dependency (pyproject.toml deps numpy, scipy)
- **Gap:** viz/ package + optional extra

### GP.C19 Historical backtest of attribution

- **Status / kind:** `missing` · project_extension · spec priority: Phase 2 (conditional)
- **Purpose:** Daily attribution on real fund data; explained-ratio statistics
- **Depends on:** chain snapshot data model, rates source, dividend schedule
- **Existing code:** none; no data/
- **Gap:** Requires owner data and §7.3 decisions

### GP.C20 Phase 3 extensions: events buckets, sticky-delta, recalibration decomposition, vega bucketing, SQL/Flask

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Purpose:** Production exposure engine
- **Depends on:** calibration harness, exposure aggregation, SQL schema
- **Existing code:** ROADMAP.md:27-30; docs/p-vs-q-measures.md:294 (recalibration decomposition)
- **Gap:** Depends on Phase 2 calibration and app-layer schema

### GP.C21 Living reference doc + CHANGELOG

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 4
- **Purpose:** docs/greek-attribution-reference.md
- **Existing code:** none
- **Gap:** New doc; GREEKS spec proposes greek-pnl-identification.md (overlap)

### GP open questions recorded by the spec

- [high] Default theta basis (calendar /365 vs trading /252) and weekend/holiday treatment — *spec default:* ACT/365 calendar; 3-day Δt over weekends implied
- [high] Default vol-move convention (sticky-strike vs sticky-delta/model-consistent delta) — *spec default:* sticky-strike per-contract IV change
- [high] Default attribution method for reports — *spec default:* Taylor Level B at t0 + Shapley as residual-free cross-check
- [medium] Gamma dollar convention shown to users — *spec default:* half_gamma_1pct = N·½Γ(0.01S)² (but §7.1 #4 lists it as confirmed)
- [high] Source of marks/IVs for FLEX (vendor vs dlab-implied; mid vs close vs model marks) — *spec default:* self-consistent IV backed out of marks with the same pricer
- [high] Contract multiplier for SPY FLEX — *spec default:* assumed 100; fixture uses 1
- [high] Dividend treatment (continuous q vs discrete SPY schedule; ex-date attribution) — *spec default:* continuous q (shows up as delta + residual)
- [medium] Rates input/curve (flat vs curve; Treasury/OIS/box rates) — *spec default:* flat rate in Phase 1
- [medium] Residual tolerance thresholds for 'explained' — *spec default:* \|ε\| ≤ max($X, 5%\|actual\|), set from historical data
- [medium] Reporting hierarchy (leg/structure/fund/NAV share); include cash, fees, financing?
- [low] File naming/location of the spec and docs — *spec default:* docs/specs/SPEC_GREEK_PNL_ATTRIBUTION.md
- [high] Attribution frequency and timestamps (EOD vs intraday; 4:00 vs 4:15 close)
- [high] Intra-period events: trades, expiries/rolls, outcome-period resets, assignments, corporate actions — *spec default:* Phase 1: only positions held over the whole period; expiring options routed to revaluation
- [high] Model for FLEX Greeks: BS per-contract IV vs calibrated Heston/SABR (then recalibration decomposition mandatory) — *spec default:* BS with per-contract IV
- [medium] Existing SQL schema/driver for positions and marks — *spec default:* follow existing service
- [low] Performance target for full-book daily attribution
- [low] Holiday calendar for trading-day theta — *spec default:* avoid by calendar basis
- [low] Step-wise ordering — *spec default:* time→spot→vol→rate
- [low] Charm formula acceptance (pending FD) — *spec default:* as derived in §3.3 (verified correct here)
- [high] Where higher-order Greeks, units layer, and Taylor explain live given GREEKS_DISTRIBUTIONS Track G/A proposes greeks/bsm_analytic.py, greeks/units.py, greeks/taylor.py (not raised by spec)
- [high] How to reconcile spec Instrument/Position/MarketSnapshot schemas with the existing Option/Position/Market (right encoding, expiry as date vs years) (spec defers to repo inspection)

**GP Data requirements:**

- None in the repo (no data/, no PNG). Synthetic BS books plus the transcribed infographic values are enough for Phases 1–2 and every identity, golden-value and figure test.
- Infographic values are already transcribed in spec §4.1/§9.4; the PNG isn't needed.
- For real validation (Phase 2 backtest / Phase 3): FLEX positions (signed contracts, multiplier, fund_id, structure_id), daily option marks (mid/close/vendor model), implied vols, SPY spot at a consistent timestamp, rates curve (Treasury/OIS/box), discrete dividend schedule, trade/expiry/roll/reset events, SQL schema.
- Holiday calendar if a trading-day theta basis is chosen.
- Hull textbook (Greek letters chapter) to confirm §9.5 golden values; recomputation already matches.

**GP Packages:**

- numpy, scipy (core; already required)
- pytest (+ optional hypothesis) for tests
- matplotlib (viz/ only; not currently a dependency, so it needs an optional extra)
- pandas (app layer or dlab.io to_frame only; DESIGN.md disallows it in models; spec extends the ban to greeks/exposure/attribution)
- Flask + SQL driver (SQLAlchemy/pyodbc unresolved): app layer, outside dlab

**GP Figures:**

- F1 'Real Portfolio Setup' table: static fixture (Long 100 calls, K=S=100, Δ 0.50, Γ 0.02, ν 0.15, Θ −0.08 per option)
- F2 four Greek panels: reproduce the arithmetic (50, ±$50, 0.52/52, 15, ±$15, −8/day) plus the inferred +51/−49
- F3 'Greeks at a Glance' sign table: generated from computed BS Greeks over a moneyness×maturity grid (typical-region caveat: deep-ITM call with large q, or ITM put, can have Θ>0)
- F4 'Delta & Gamma in Action': BS call value vs S over [0.6K, 1.4K] with tangent deltas at 3 spots, optional Δ(S)/Γ(S) panel; qualitative only, using the illustrative inferred parameters
- F5 'Combined P&L Approximation': attribution waterfall (delta, gamma, vega, theta, [rho, cross], residual, total) in the infographic's four colors
- Taylor-vs-revaluation error heat map over spot×vol
- Residual time series; explained-vs-actual scatter (Phase 4)

**GP Strategy / backtest risks:**

- Timestamp alignment: close choice (4:00 vs 4:15) is unresolved (§7.3 #3). Asynchronous spot vs option marks inflate the residual, which the spec doesn't explicitly address.
- Mark source circularity: FLEX marks may come from a vendor model, so the residual contains vendor-model differences. Acknowledged in §9.7; mitigation is the self-consistent IV option.
- Look-ahead: 'avg' mode and t1 Greeks are fine for ex-post attribution but must not feed ex-ante exposure. The explained-thresholds are calibrated on the same historical window they're evaluated on (in-sample), and the spec doesn't separate the two.
- Selection/survivorship: Phase 1 attributes only positions held over the whole period, and expiring options are routed out of Taylor. Explained-ratio statistics are biased toward clean positions; the spec acknowledges the scope but not the bias.
- Recalibration noise: model Greeks from daily refits mix calibration moves into the components. Flagged (§10.3 #6) and deferred to Phase 3.
- Execution/transaction costs, fees, financing and cash are unaddressed (§7.3 #10 unresolved). New-trade and closed-trade buckets are deferred to Phase 3.
- Dividends: continuous q vs discrete ex-dates mis-attributes the ex-date drop to delta/residual. Unresolved.
- Weekend/holiday theta: calendar vs trading basis changes Monday theta by 3x. Unresolved.
- Bid-ask noise in marks dominates short-horizon residuals. Not addressed here (GREEKS spec covers horizon/noise floors).
- Step-wise order dependence can be misread as economic meaning. Acknowledged; Shapley is the mitigation.
- The historical backtest is conditional on owner data; there's no strategy P&L or execution simulation in scope.

**GP Conventions:**

- Internal Greeks are raw calculus values: delta per $1, gamma per $1², vega per 1.00 σ, theta per year, rho per 1.00 r. Display scaling happens only at the presentation edge, and display-scaled numbers are never persisted (matches result.py:4-7 and option-pricing-models.md:105,483).
- Theta = ∂V/∂t, calendar time forward = −∂V/∂τ; a long vanilla is normally negative. The existing BS code matches (black_scholes.py:10,75-88).
- Charm = ∂Δ/∂t per year, same calendar-forward sign as theta (vendors vary).
- Rho holds q fixed (b moves with r): Kτe^{−rτ}N(d2). dV/dq is an optional extra field.
- Δt is ACT/365 calendar time from timestamps; per-day theta = Θ/365 by default, /252 trading-day basis optional (holiday calendar unresolved), weekends give a 3-day Δt.
- Vega display is per vol point (×0.01); one vol point = 0.01. In raw mode Δσ is a decimal; in display mode Δσ is in vol points and Δt in days.
- Rho display is per 1% (÷100).
- Gamma dollars default N·½Γ(0.01S)², with alternative '1% gamma' NΓS²/100. Delta dollars = NΔS, vega $ = Nν/100, theta $ = NΘ/365.
- N = n·M (signed contracts × multiplier). The infographic fixture uses M=1; production takes M from the instrument (SPY FLEX assumed 100). The existing Option.multiplier defaults to 100.
- r and q are continuous; b = r − q (generalized carry).
- Vol move is sticky-strike by default: Δσ_i = per-contract IV change at the same K, T. The policy tag is stored on every result.
- Measure: Greeks and IVs are Q quantities, with measure='Q' on GreekVector and MarketSnapshot. The existing code has no measure field.
- Greeks are evaluated at t0 by default; 'avg' mode (trapezoidal) excludes the separate gamma term.
- Taylor Level B is the production default; Level A reproduces the infographic.
- actual_source ∈ {marks, model} is recorded on every result.
- Step-wise default order: t → S → σ → r.
- At τ≤0 the spec wants call delta = 1[S>K] (0.5 at S=K) and Θ = NaN with a flag. The existing code returns Θ = 0.
- Existing API encodings: right is 'call'/'put' (the spec uses 'C'/'P'); Option.expiry is τ in years (the spec uses a date); BS argument order is (S,K,T,r,sigma,q) while the spec's bsm_greeks uses (right,S,K,tau,r,q,sigma).

**GP Validation targets:**

- §9.4 golden values reproduced exactly; the literal-units trap (0.15) must never be produced
- §9.5 Hull benchmark: 2.4005 / 0.5216 / 0.06554 / 12.105 / −4.3053 / 8.9070 (recomputed: 2.400527 / 0.521605 / 0.065544 / 12.10548 / −4.30533 / 8.906962)
- Analytic vs central FD: <1e-5 rel for first order (theta bump scheme must change, see M14); <1e-3 for second order, away from τ<1 day; use absolute tolerance where volga/vanna ≈ 0
- Put–call Greek identities to 1e-12; BS PDE to 1e-10 rel (needs the σ→0 degenerate branch fixed or excluded)
- Step-wise and Shapley sum to full revaluation within 1e-10 rel; Shapley symmetry and null factor
- Residual-order ratio ≈ 8 when halving ΔS (τ=0.25; measured 8.03–9.05)
- Gamma + theta Taylor = gamma–theta formula to 1e-12 when r=q=0
- Zero-move ⇒ theta only; linearity; short = −long; equity exactness (E·ΔS, zero residual)
- Self-consistent IV: full revaluation = mark change within ~1e-8 rel
- Scenario grid centre = 0; Taylor error third-order near centre
- Fund totals = sum of position rows for every component
- §9.6 table as a regenerated sanity reference (not hard-coded): needs unrounded σ=0.54037, τ=0.13879 and an explicit Level B term list

## GV — Greeks / Distributions / Vol-Forecast

Spec: `specs/SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST.md` · Plan phase(s): P2 (Track G), P3 (Track A core), P6 (Tracks D, V), P8 (labs)

Draft (gated on §7.4 sign-off D1-D8) for four new dlab tracks on a shared substrate. G: vectorized generalized-BSM Greeks up to third order (vanna, volga, charm, veta, speed, zomma, color, ultima), a finite-difference Greek engine that works with any pricer, a display/units layer (vol points, sessions, $ and ES-equivalents, hedge-flow sign) and Greek surfaces (Helvia trio). A: full second-order Taylor P&L explain with cross terms and residual, shadow Greeks under a spot-vol beta, R1-R6 identification regressions, and a synthetic BS-vs-Heston lab testing whether ½Γ(ΔS)² P&L is really vega (Willeboordse 2026, which the authors only read in summary). D: variance-matched, martingale-corrected European pricing under different standardized terminal log-return laws (Normal, Laplace, truncated-t, Poisson-normal mixture, Cauchy as inadmissible), smiles and Greeks per law, plus a 44-edge distribution relationship graph checked by simulation. V: QMLE for ARCH/GARCH/GJR/EWMA (Phase 1), EGARCH/APARCH/DCC (Phase 3), forecast evaluation (QLIKE/MZ/DM), and a forecast→integrated-variance→BS bridge labeled 'P-forecast' with VRP vs IV. None of it exists in src/dlab today: only first-order BS Greeks, pricers, the IV solver and measures.py are available to reuse. The analytic Greek formulas check out numerically. Errors found: the rho label, the claim that vanna diverges near expiry, GJR κ under skewed laws, the node count, and the repo version/test claims. The spec overlaps heavily with SPEC_GREEK_PNL_ATTRIBUTION and SPEC_DERIVATIVES_LAB, and the module layouts collide.

### GV.C01 greeks/bsm_analytic.py — vectorized generalized-BSM Greeks to 3rd order (C1)

- **Status / kind:** `partial` · established_method · spec priority: Phase 1 (formulas); 3rd-order viz Phase 3
- **Proposed path (spec):** `src/dlab/greeks/bsm_analytic.py`
- **Purpose:** Closed-form Δ,Γ,ν,Θ,ρ,vanna,volga,charm,veta,speed,zomma,color,ultima; calendar-time convention; τ/σ clamps
- **Inputs:** broadcastable S,K,τ,r,b,σ,cp; order or Greek-name set
- **Outputs:** dict[str,ndarray] raw units (per 1.00σ, per year)
- **Core equations / algorithm:** d1=[ln(S/K)+(b+σ²/2)τ]/(σ√τ), d2=d1-σ√τ, e_b=e^{(b-r)τ}; Vanna=-e_bφ(d1)d2/σ; Volga=ν d1d2/σ; Charm_call=-e_b[φ(d1)(b/(σ√τ)-d2/(2τ))+(b-r)N(d1)], put: ...-(b-r)N(-d1); Veta=ν[(r-b)+b d1/(σ√τ)-(1+d1d2)/(2τ)]; Speed=-Γ/S(1+d1/(σ√τ)); Zomma=Γ(d1d2-1)/σ; Color=Γ[(r-b)+b d1/(σ√τ)+(1-d1d2)/(2τ)]; Ultima=Volga/σ(d1d2-d1/d2-d2/d1-1). All time Greeks ∂/∂t=-∂/∂τ. Verified vs FD at 3 parameter points incl. b≠r, puts.
- **Depends on:** SPEC_black_scholes_1973 audit, higher-order BSM Greeks (shared with SPEC_GREEK_PNL_ATTRIBUTION)
- **Existing code:** src/dlab/models/black_scholes.py:37-101 (first-order only; theta=dV/dt calendar L75-89 matches spec; rho=K T e^{-rT}N(d2) L80 is q-fixed; right is scalar str; q not b; _TINY=1e-12 degenerate→gamma/vega 0 L19,L55); core/result.py:23-33 GreekVector delta..rho+extras only
- **Gap:** Add 2nd/3rd-order closed forms; cp array (±1) broadcasting; b-carry signature (q=r-b); tail-stable ndtr/log_ndtr; τ_min/σ_min clamp semantics (spec: clamp τ≥1min, limiting 0 off-strike) vs existing T≤1e-12 degenerate branch; ultima d1d2=0 FD fallback; expose both rho variants; decide dict output vs GreekVector fields
- **Acceptance (as written in spec):** identities: Schwarz vanna, ν=ΓS²στ, BSM PDE, call/put equalities, homogeneity S²Γ=K²C_KK; FD agreement rel≤1e-5 on 5×5×5×3 grid; no NaN/inf on τ,σ edge grid; 10^6 points <1s

### GV.C02 greeks/finite_difference.py — model-agnostic FD Greek engine (C2)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/greeks/finite_difference.py`
- **Purpose:** 1st/2nd/3rd and mixed partials for any dlab pricer; CRN for MC; τ-bump not crossing 0
- **Inputs:** pricer callable, base state dict, Greek list, bump config
- **Outputs:** dict of arrays
- **Core equations / algorithm:** ∂²V/∂x∂y≈[V++ - V+- - V-+ + V--]/(4h_xh_y); central 2nd diff; error O(h²)
- **Depends on:** greeks/bsm_analytic (validation), models/*
- **Existing code:** Ad-hoc bumps only: merton.py:129-135 (theta/rho), heston.py:312-338 (gamma, vega=dV/d√v0, extras), approximations.py:195-216, monte_carlo.py:106-131 (CRN bumps), binomial.py:173 (vega/rho re-tree)
- **Gap:** Generic engine absent. Pricers have heterogeneous signatures (BS broadcasts all args; merton/heston: scalar S,T, vector K only; heston has no sigma arg) → needs adapter layer. Relative S bump, absolute σ bump, τ cap τ/2, 4-point mixed stencil, Richardson option, CRN seed handling
- **Acceptance (as written in spec):** reproduce A1 rel 1e-5 on BS; O(h²) convergence; works on CRR, Merton, Heston with documented tolerances; mixed-partial symmetry

### GV.C03 greeks/units.py — ContractSpec, to_display, hedge_flow (C3)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/greeks/units.py`
- **Purpose:** Raw→tradable: per vol pt, per session/day, dollar Greeks, ES-equivalents, hedge-flow sign
- **Inputs:** raw Greeks, signed quantity q, ContractSpec(m_o,m_f,A), S
- **Outputs:** display dict; flow arrays
- **Core equations / algorithm:** D=q m_o Δ; fut=D/m_f; $Δ=D·S; $Γ per1%=q m_oΓS²·0.01²/2; vega/vp=q m_oν·0.01; volga=q m_o Volga·1e-4; vanna fut/vp=q m_o Vanna·0.01/m_f; charm fut/session=q m_o Charm/(A m_f); veta=q m_o Veta·0.01/A; Θ/A or /365; Flow_x=-(∂D/∂x)dx/m_f (+=buy)
- **Depends on:** greeks/bsm_analytic, exposure aggregation (Phase 3 roadmap)
- **Existing code:** core/instruments.py:19 Option.multiplier=100; docs/option-pricing-models.md:470-477 & docs/core-concepts.md:95,100 define dollar Greeks with Θ/365
- **Gap:** No display layer in code. Spec defaults A=252 sessions; existing docs use /365 → must reconcile (U7). Template test needs m_o=1. No futures multiplier concept anywhere
- **Acceptance (as written in spec):** template example exact (100×0.15=$15/vp; 100×-0.08=-$8/day; Δ→0.52); short OTM call vol+1pt flow>0 asserted from definition; Helvia magnitude smoke test

### GV.C04 greeks/surfaces.py — GreekSurface over (S×τ),(S×σ) for option/position/package (C4)

- **Status / kind:** `missing` · visualization · spec priority: Phase 1 (BS); Phase 3 Heston/Merton/smile
- **Proposed path (spec):** `src/dlab/greeks/surfaces.py`
- **Purpose:** Helvia-style surfaces for any Greek and multi-leg package
- **Inputs:** legs, S range (≥241 pts), sessions 1–60 log-spaced (≥120), σ, Greek, ContractSpec
- **Outputs:** GreekSurface(x,y,greek,values,units,measure,meta)
- **Core equations / algorithm:** surface=Σ_legs to_display(bsm_greeks(S_grid,K_leg,τ_grid,...))
- **Depends on:** greeks/bsm_analytic, greeks/units, greeks/finite_difference (non-BS), SPEC_DEFINED_OUTCOME_STRUCTURES packages
- **Existing code:** core/market.py:23-34 scenario_grid (spot×vol meshgrid only); core/instruments.py:17 Option.expiry scalar float (cannot hold τ grid)
- **Gap:** Grid broadcasting by τ per leg, log-spaced sessions grid, display units, measure/units metadata; Leg type undefined (Position has no τ grid); flat σ or surface callable
- **Acceptance (as written in spec):** Helvia trio renders <10s; order-of-magnitude match to Image 2

### GV.C05 greeks/regimes.py — flip heuristic & regime dominance (G3,G4)

- **Status / kind:** `missing` · heuristic · spec priority: Phase 4 (figures G3,G4)
- **Proposed path (spec):** `src/dlab/greeks/regimes.py`
- **Purpose:** Vega-vs-gamma dominance ratio R(τ), τ*, regime timeline
- **Inputs:** σ, σ_σ (annualized sd of IV changes), Δt
- **Outputs:** ratio surface, flip line
- **Core equations / algorithm:** R(τ)=½\|Γ\|S²σ²Δt/(\|ν\|σ_σ√Δt)=σ√Δt/(2τσ_σ); τ*=σ√Δt/(2σ_σ); sessions≈σ/(0.02 d) =9/d at σ=0.18
- **Depends on:** greeks/bsm_analytic
- **Existing code:** none
- **Gap:** all
- **Acceptance (as written in spec):** strike-independence of R under BSM

### GV.C06 core/result.py extension — GreekVector higher-order fields + measure label

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 1 prerequisite
- **Proposed path (spec):** `src/dlab/core/result.py`
- **Purpose:** Carry new Greeks and measure provenance ('Q','P','P-forecast','Q-model:<law>')
- **Depends on:** SPEC_black_scholes_1973 audit (U13)
- **Existing code:** core/result.py:23-41 (slots dataclasses; GreekVector delta..rho+extras; PricingResult price/greeks/stderr/diagnostics — no measure field); measures.py:98,225 use dict key 'measure'
- **Gap:** Spec signatures construct PricingResult(measure=...) which raises TypeError today; spec says 'extend GreekVector' but returns dicts from bsm_greeks; schema must be agreed with SPEC_GREEK_PNL_ATTRIBUTION (adds vanna, volga, charm, dV_dq, model_id, convention_tag, measure)
- **Acceptance (as written in spec):** backward-compatible defaults; existing 43 tests unchanged

### GV.C07 greeks/taylor.py — full second-order Taylor P&L explain + residual (C5)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/greeks/taylor.py (collides with attribution/taylor.py in SPEC_GREEK_PNL_ATTRIBUTION)`
- **Purpose:** Per-term contributions incl. vanna/volga/charm/veta/½Θ_tt, revaluation, residual, truncation label
- **Inputs:** state0, state1, Greeks at state0, truncation level
- **Outputs:** AttributionResult(terms, revaluation P&L, residual, truncation label)
- **Core equations / algorithm:** ΔV=ΔΔS+½Γ(ΔS)²+νΔσ+ΘΔt+VannaΔSΔσ+½Volga(Δσ)²+CharmΔSΔt+VetaΔσΔt+½V_tt(Δt)²+ε; ε=V(S1,σ1,t1)-V(S0,σ0,t0)-Σterms; Π=V-Δ0S (+financing)
- **Depends on:** greeks/bsm_analytic, greeks/finite_difference
- **Existing code:** none
- **Gap:** all; hedged-P&L financing convention (spot vs ES futures hedge; carry b) unspecified
- **Acceptance (as written in spec):** terms+residual=revaluation exactly; residual→0 with order check as increments shrink; BS const-σ explain(Δ,Γ,Θ) residual O(ΔS³)

### GV.C08 shadow_greeks — smile-adjusted Δ^sh, Γ^sh under spot-vol beta

- **Status / kind:** `missing` · project_extension · spec priority: Phase 1 function; Phase 3 in surfaces
- **Proposed path (spec):** `src/dlab/greeks/taylor.py`
- **Purpose:** Contamination hypothesis; regressor for R6
- **Inputs:** Greeks, S, spot_vol_beta s
- **Outputs:** Δ^sh, Γ^sh
- **Core equations / algorithm:** Δσ=sΔS/S+η; Δ^sh=Δ+(s/S)ν; Γ^sh=Γ+2(s/S)Vanna+(s/S)²Volga
- **Depends on:** greeks/bsm_analytic, rolling regression
- **Existing code:** statarb/hedge_ratios.py:106 rolling_ols usable to estimate β of Δσ on ΔS/S
- **Gap:** Function absent; β estimation must be trailing (no look-ahead) — spec silent
- **Acceptance (as written in spec):** R6 correlation improves (hypothesis, not assertion)

### GV.C09 attribution/regression.py — OLS with Newey-West/clustered SEs

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/attribution/regression.py`
- **Purpose:** Robust inference for R1-R6
- **Inputs:** design matrix, y, lags, clusters
- **Outputs:** coefs, robust SEs, diagnostics
- **Core equations / algorithm:** β=(X'X)^{-1}X'y; V_NW=(X'X)^{-1}[Σ_l w_l(Γ_l+Γ_l')](X'X)^{-1}
- **Existing code:** statarb/hedge_ratios.py:53-71 plain OLS via lstsq, homoskedastic SE only
- **Gap:** HAC (Newey-West) with overlapping-observation correction, date clustering, VIF, condition number, partial R²
- **Acceptance (as written in spec):** matches hand example; R1 on noiseless BS gives β=1 to 1e-3 (needs non-degenerate Δσ)

### GV.C10 attribution/panel.py + identification.py — AttributionPanel, R1–R6, IdentificationReport (C6)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2 synthetic; Phase 3 real data (pending U1)
- **Proposed path (spec):** `src/dlab/attribution/{panel,identification}.py`
- **Purpose:** Greek-loading and empirical-gamma identification across horizons/buckets/deciles
- **Inputs:** AttributionPanel (ts, underlying, contract_id, cp, K, expiry, S, V, price_type, iv, r, b, [bid,ask])
- **Outputs:** IdentificationReport, figures A1–A2
- **Core equations / algorithm:** y=ΔV-ΔΔS (fin-adj); R1 ΔV=β_ΔΔΔS+β_Γ½ΓΔS²+β_ννΔσ+β_ΘΘΔt; R2 Γ̂_B=argminΣ(y-νΔσ-ΘΔt-½Γ̂_BΔS²)², Corr_B(Γ̂_B,Γ̄_BS); R3 y/V=c0+c1(ΔS/S)²+c2Δσ; R4 Corr, VIF<5, cond#; R5 X=ν·sd(Δσ)/(½ΓS²var(ΔS/S)) deciles; R6 R2 with Γ^sh
- **Depends on:** chain snapshot data model, implied vol solver, attribution/regression, greeks/taylor
- **Existing code:** none
- **Gap:** all; S6 estimators unknown (U4); panel ts tz-aware dtype implies pandas
- **Acceptance (as written in spec):** BS-world identification passes; Heston-world results reported as found

### GV.C11 attribution/synthetic.py — A6 BS-world vs Heston(ρ<0)-world identification lab

- **Status / kind:** `missing` · heuristic · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/attribution/synthetic.py`
- **Purpose:** Ground-truth demonstration of gamma/vega contamination
- **Inputs:** seeds, lattice moneyness×maturity, N days
- **Outputs:** panels, IdentificationReport, A1–A4 figures
- **Core equations / algorithm:** BS world: GBM, σ const; Heston: full-truncation Euler; price via CF → BS IV → plug-in BS Greeks; horizons {5m,1h,1d,overnight}
- **Depends on:** Heston path simulator, implied vol solver (vectorized), attribution/identification
- **Existing code:** monte_carlo.py:134 gbm_paths (GBM paths available); heston.py:346-395 price_mc returns terminal payoff only (no S_t,v_t paths); heston.py:270 price scalar S,T,v0, vector K; vol/implied.py:17-53 per-element Brent loop with scalar S,T,r,q
- **Gap:** Need Heston path simulator exposing (S_t,v_t) at 78 steps/day; batched Heston CF repricing per state; vectorized/fast IV inversion (current loop too slow for ~10^5–10^6 inversions); bid-ask noise model
- **Acceptance (as written in spec):** BS world β_Γ≈1, Corr>0; Heston world reported honestly, no tuning

### GV.C12 A8 'challenge a strategy' report

- **Status / kind:** `missing` · heuristic · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/attribution/ (unspecified file)`
- **Purpose:** Verdict on whether a book's gamma P&L is identified
- **Inputs:** strategy daily P&L, daily Greeks (desk SQL), Δσ series
- **Outputs:** one-page report yes/no/inconclusive
- **Core equations / algorithm:** flags: \|Corr(ΔS,Δσ)\|>thr; VIF>5; β_Γ CI excludes 1; sign disagreement gamma vs shadow-gamma P&L > x%
- **Depends on:** greeks/taylor, attribution/identification, desk SQL store
- **Existing code:** none
- **Gap:** all; thresholds and data source undecided (U10,U11)
- **Acceptance (as written in spec):** one-page report for one real book

### GV.C13 distributions/laws.py — StandardizedLaw protocol + laws (shared with Track V)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/distributions/laws.py`
- **Purpose:** Unit-variance, zero-mean laws with pdf/cdf/ppf/rvs/mgf/cf/E\|Z\|/P(Z<0)/loglik
- **Inputs:** law params
- **Outputs:** law objects
- **Core equations / algorithm:** M_Laplace(u)=1/(1-u²/2), \|u\|<√2; E\|z\|_N=√(2/π); E\|z\|_t=2√(ν-2)Γ((ν+1)/2)/((ν-1)Γ(ν/2)√π); std-t loglik ℓ_t=lnΓ((ν+1)/2)-lnΓ(ν/2)-½ln(π(ν-2))-½lnσ²-(ν+1)/2·ln(1+z²/(ν-2))
- **Existing code:** none (scipy.stats available)
- **Gap:** Normal, Laplace(scale 1/√2), TruncatedStudentT (re-standardized), StudentT innovation-only, PoissonNormalMixture, Cauchy (raises); ext NIG/VG/skew-t; prob_negative wrong moment for GJR under skewed laws
- **Acceptance (as written in spec):** pdf integrates 1; mean 0, var 1; mgf vs numerical integral; ppf(cdf(x))=x

### GV.C14 distributions/pricing.py — LawPricer (C8)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 1 (quad); Phase 3 COS, NIG, VG
- **Proposed path (spec):** `src/dlab/distributions/pricing.py`
- **Purpose:** Variance-matched martingale-corrected European pricing under any admissible law
- **Inputs:** StandardizedLaw, option(s), market, σ (variance matching), method quad\|cos
- **Outputs:** PricingResult(measure='Q-model:<law>')
- **Core equations / algorithm:** F=Se^{bτ}; X=μ+sZ, s=σ√τ; μ=-ln M_Z(s); k=ln(K/F); C=e^{-rτ}[F∫_k^∞e^x f_X dx-K P(X>k)]; P via parity; Δ_C=e_b∫_k^∞e^x f_X dx; Γ=e^{-rτ}K f_X(k)/S²
- **Depends on:** distributions/laws, greeks/finite_difference, PricingResult measure field
- **Existing code:** merton.py:57-139 series (cross-check; scalar S,T; vector K); measures.py:51-103 Breeden-Litzenberger (uses np.trapezoid L92-93, fails on numpy<2); diagnostics.py:12 rational_bounds_report (monotonicity/convexity in K)
- **Gap:** All; needs finite x_max (quad to +∞ with e^x overflows→NaN), admissibility check, strike-vectorized shared nodes, InadmissibleLawError, measure label 'Q-model:<law>'
- **Acceptance (as written in spec):** Normal≡BS 1e-10 (verified achievable ~1e-14); mixture≡Merton 1e-8 (verified ~3e-12 with total-σ mapping); parity; E[S_T]=F; K-convexity; Γ vs FD

### GV.C15 distributions/smile.py — price→IV smile, law comparison runner

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/distributions/smile.py`
- **Purpose:** Effect-2 smiles per law
- **Inputs:** law prices over K
- **Outputs:** smile arrays
- **Core equations / algorithm:** σ_IV(K)=BS^{-1}(C_law(K))
- **Depends on:** implied vol solver
- **Existing code:** vol/implied.py:17-53 implied_vol (vectorized over price,K; scalar S,T,r,q; returns NaN outside bounds)
- **Gap:** Runner, deep-OTM price-floor masking, law loop; adequate for per-expiry strike vectors
- **Acceptance (as written in spec):** Normal law flat smile at σ

### GV.C16 distributions/catalog.py + relationships.py + sampling.py — RelationshipGraph & A10 verification (C7)

- **Status / kind:** `missing` · established_method · spec priority: Phase 2; interactive graph Phase 4
- **Proposed path (spec):** `src/dlab/distributions/{catalog,relationships,sampling}.py`
- **Purpose:** Image-1 graph: 44 edges with transform/limit callables, simulation verification, scale-vs-rate registry
- **Inputs:** parameter schemas
- **Outputs:** edge pass/fail table
- **Core equations / algorithm:** transform edges: KS/AD two-sample at α=0.001, n=1e5, fixed seed; limit edges: KS distance monotone decreasing along n=10,100,1000
- **Depends on:** distributions/laws
- **Existing code:** none
- **Gap:** all; node count discrepancy (28 claimed vs 21 in edge table); edge 39 convention fix
- **Acceptance (as written in spec):** all 44 edges recorded pass/fail with convention notes

### GV.C17 volforecast/base.py + innovations.py + estimation.py — VolModel protocol, QMLE driver

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/volforecast/{base,innovations,estimation}.py`
- **Purpose:** Common fit/filter/forecast/simulate/NIC API; reparameterization; backcast; multistart L-BFGS-B
- **Inputs:** decimal log returns, dist law
- **Outputs:** FitResult(params,se,loglik,aic,bic,sigma2,std_resid,converged,scale,measure='P')
- **Core equations / algorithm:** Gaussian ℓ=-½Σ[ln2π+lnσ²+ε²/σ²]; std-t ℓ_t above; ω_dec=ω_pct/1e4 (variance), /100^δ (APARCH)
- **Depends on:** distributions/laws (innovations), GARCH filter
- **Existing code:** none in dlab (external GARCH repo, not in workspace)
- **Gap:** all; ×100 scaling conversions (EGARCH additive ω shift unspecified); FitResult/ForecastResult with measure 'P'/'P-forecast'
- **Acceptance (as written in spec):** parameter recovery within 2 SE at n=5000 (ω,α,β)=(1e-6,0.08,0.90)

### GV.C18 volforecast ARCH(1), GARCH(1,1), GJR, EWMA (C9 Phase-1 subset)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/volforecast/{arch,garch,gjr,ewma}.py`
- **Purpose:** Conditional variance fit, analytic forecasts, NIC
- **Inputs:** returns
- **Outputs:** fits, forecasts, NIC
- **Core equations / algorithm:** GARCH σ²_t=ω+αε²+βσ²; σ̄²=ω/(1-α-β); E_tσ²_{t+h}=σ̄²+(α+β)^{h-1}(σ²_{t+1}-σ̄²); half-life ln0.5/ln(α+β); GJR +γε²I(ε<0), persistence α+κγ+β; EWMA σ²_t=λσ²_{t-1}+(1-λ)ε², λ=0.94, flat forecast, w_k=(1-λ)λ^{k-1}; NIC at σ²_{t-1}=σ̄²
- **Depends on:** volforecast/base
- **Existing code:** none
- **Gap:** all; GJR κ must be E[z²1(z<0)] not P(z<0) for skewed innovations
- **Acceptance (as written in spec):** recursion vs hand 5-step; forecast vs sim mean (1e5 paths) within 3 SE; EWMA weights exact, sum 1-λ^n; GJR NIC slope ratio (α+γ)/α; σ²_t>0

### GV.C19 volforecast EGARCH, APARCH

- **Status / kind:** `missing` · established_method · spec priority: Phase 3 (§3.9 table says EGARCH sim forecasts Phase 1 — inconsistent)
- **Proposed path (spec):** `src/dlab/volforecast/{egarch,aparch}.py`
- **Purpose:** Log-variance and power asymmetric models
- **Inputs:** returns
- **Outputs:** fits, simulation forecasts
- **Core equations / algorithm:** EGARCH lnσ²_t=ω+βlnσ²_{t-1}+α(\|z\|-E\|z\|)+γz, \|β\|<1, E lnσ²=ω/(1-β); APARCH σ^δ=ω+α(\|ε\|-γε)^δ+βσ^δ, α E(\|z\|-γz)^δ+β<1, δ≥0.1
- **Depends on:** volforecast/base
- **Existing code:** none
- **Gap:** all
- **Acceptance (as written in spec):** APARCH(δ=2,γ=0)≡GARCH; no EGARCH overflow on 30y sim

### GV.C20 volforecast/dcc.py — DCC(1,1)

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/volforecast/dcc.py`
- **Purpose:** Dynamic correlation for multi-asset returns
- **Inputs:** T×n returns
- **Outputs:** R_t, forecasts
- **Core equations / algorithm:** Q_t=(1-a-b)Q̄+a z z'+bQ_{t-1}; R_t=diag(Q)^{-½}Q diag(Q)^{-½}; ℓ_corr=-½Σ(ln\|R\|+z'R^{-1}z-z'z); R_{t+h}≈(1-(a+b)^{h-1})R̄+(a+b)^{h-1}R_{t+1}
- **Depends on:** GARCH filter
- **Existing code:** none
- **Gap:** all
- **Acceptance (as written in spec):** unit diagonal, PSD; a=b=0⇒R_t=R̄; recover (a,b) on simulated DCC

### GV.C21 volforecast/evaluation.py — QLIKE, MSE, Mincer-Zarnowitz, Diebold-Mariano (C10)

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/volforecast/evaluation.py`
- **Purpose:** Forecast ranking
- **Inputs:** forecasts, proxy
- **Outputs:** tables, p-values
- **Core equations / algorithm:** QLIKE=h̃/ĥ-ln(h̃/ĥ)-1≥0; MZ h̃=a+bĥ+u; DM on loss differentials with HAC var; Parkinson (lnH/L)²/(4ln2)
- **Depends on:** HAC regression utilities
- **Existing code:** none
- **Gap:** all; no out-of-sample rolling scheme specified; HAC needed (shared with attribution/regression)
- **Acceptance (as written in spec):** DM matches hand example; QLIKE≥0, =0 iff equal

### GV.C22 volforecast/diagnostics.py — ADF/KPSS/Ljung-Box/Engle LM

- **Status / kind:** `partial` · established_method · spec priority: unspecified (Phase 1–3)
- **Proposed path (spec):** `src/dlab/volforecast/diagnostics.py`
- **Purpose:** House pre-fit ladder
- **Inputs:** returns
- **Outputs:** test results
- **Depends on:** statsmodels (decision)
- **Existing code:** statarb/hedge_ratios.py:74 _engle_granger (residual ADF, no constant, MacKinnon N=2 crits)
- **Gap:** KPSS, Ljung-Box, ARCH-LM absent; statsmodels decision

### GV.C23 volforecast/bridge.py — forecast→integrated variance→BSM value/Greeks; VRP term structure (C11)

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/volforecast/bridge.py`
- **Purpose:** P-forecast valuation and VRP per maturity
- **Inputs:** FitResult, option, market, sessions_to_expiry, A=252, IV term
- **Outputs:** PricingResult(measure='P-forecast:<model>'), dict[n→VRP]
- **Core equations / algorithm:** σ̄²_fcst(n)=(A/n)Σ_{h=1}^n E_tσ²_{t+h}; V^{P-fcst}=V_BSM(σ̄_fcst); VRP(n)=σ²_IV(n)-σ̄²_fcst(n)
- **Depends on:** GARCH filter, greeks/bsm_analytic, model-free implied variance
- **Existing code:** measures.py:235-265 variance_risk_premium (scalar, IV−forecast sign, provenance labels); models/black_scholes.py price
- **Gap:** σ̄_fcst(n) mapping, per-maturity term structure, measure 'P-forecast:<model>', τ basis must equal n/A; VRP leg: BS IV² here vs model-free variance in measures/HPQ spec
- **Acceptance (as written in spec):** EWMA bridge σ flat in n; GARCH bridge σ→long-run as n grows

### GV.C24 GARCH Q-pricing — Duan LRNVR MC, Heston-Nandi closed form

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3, pending D7
- **Proposed path (spec):** `src/dlab/volforecast/bridge.py (ext)`
- **Purpose:** Q-labelled GARCH option prices
- **Inputs:** fit, λ
- **Outputs:** Q price
- **Core equations / algorithm:** r_t=r-½σ²_t+σ_t z*_t, z*_t=z_t+λ; variance recursion in z*_t-λ
- **Depends on:** volforecast, MC engine
- **Existing code:** none
- **Gap:** all; λ estimation as measure seam
- **Acceptance (as written in spec):** cross-check Duan MC vs Heston-Nandi

### GV.C25 viz/ — greeks, distributions, volforecast, attribution, style (C12)

- **Status / kind:** `missing` · visualization · spec priority: Phase 1 (G1,G2,D1–D4,V1–V4); Phase 4 rest
- **Proposed path (spec):** `src/dlab/viz/*.py; optional extra dlab[viz]`
- **Purpose:** All §4 figures with measure/unit badges
- **Inputs:** result objects
- **Outputs:** figures
- **Depends on:** plotting layer
- **Existing code:** none; pyproject.toml:10-13 deps numpy/scipy only, extras only [test]
- **Gap:** matplotlib+plotly extra, fixed-layout relationship graph, diverging buy/sell palette, waterfall
- **Acceptance (as written in spec):** each figure from one sandbox #%% script; measure+unit labels; source/assumption footer

### GV.C26 Test layout & packaging infra

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 2
- **Proposed path (spec):** `tests/ (repo root)`
- **Purpose:** tests/{greeks,distributions,volforecast,attribution}, extras, CHANGELOG/version bumps
- **Existing code:** pyproject.toml:19 testpaths=['src/dlab/tests']; tests live in src/dlab/tests/
- **Gap:** Root tests/ not collected unless testpaths changed; sandbox/ not in .gitignore; numpy floor 1.26 vs np.trapezoid in measures.py:92-93,158 (4 failing tests)
- **Acceptance (as written in spec):** python -m pytest green <2 min, slow MC marked

### GV open questions recorded by the spec

- [high] D1: accept P1–P3: calendar-time convention for all time Greeks (∂/∂t), A=252 sessions/yr, vol pt=0.01, SPX m_o=100, ES m_f=50, hedge-flow + = buy futures per +1 vol pt / +1 session — *spec default:* accept all as stated
- [medium] D2 (P5/U9): log-t handling — truncation point (±5 sd? ±10 sd?) for TruncatedStudentT; include raw t at all for simple-return pricing — *spec default:* truncated & re-standardized only; raw t raises InadmissibleLawError; truncation point undecided
- [high] D3 (P8/U8): own QMLE implementations vs `arch` package; fate of the existing GARCH repo (integrate vs supersede); keep ADF/KPSS/Ljung-Box/Engle-LM ladder via statsmodels? — *spec default:* own QMLE; arch as test oracle only; statsmodels undecided
- [medium] D4 (P13): viz location and plotly dependency — *spec default:* dlab.viz behind optional extra dlab[viz] (matplotlib+plotly)
- [high] D5 (U1–U3): data sources — intraday option trades/quotes with IV (OptionMetrics/Cboe DataShop/IBKR/internal FLEX marks); return data & DCC universe; market IV term structure / smile for VRP and surfaces — *spec default:* none; option to defer Track A real-data work to Phase 3 and run synthetic only
- [medium] D6 (U10/U11): first strategy/book to challenge (four-leg buffer packages? CEF/SB/AC books?), SQL tables/fields; thresholds for corr, VIF, CI, sign-disagreement % — *spec default:* VIF>5 mentioned; others undecided
- [medium] D7 (U12): Q-pricing under GARCH (Duan LRNVR / Heston-Nandi) in or out — *spec default:* Phase 3 extension, only with sign-off; P-forecast valuation only otherwise
- [medium] D8 (P15): single spec with four tracks vs split into separate specs — *spec default:* one spec, splittable on request
- [high] U4: S6 exact methodology (empirical-gamma estimator, bucketing, IV source, exposure-ratio definition, trade-pair matching) — *spec default:* R2/R5 approximations labelled; obtain full paper
- [low] U5: content of SSRN 7679718 'The Vega-to-Gamma Flip' — *spec default:* use own heuristic τ*=σ√Δt/(2σ_σ), labelled as ours
- [low] U6: Helvia conventions (vanna ±27 vs ±15 ticks; colour = flow for vol up or down; session basis) — *spec default:* colour = sign of flow per +1 vol pt/+1 session; exact replication not claimed
- [high] U7: desk time basis for theta/charm/veta reports — 252 sessions vs 365 calendar days; FLEX expiries and weekends — *spec default:* A=252 (P2) with /365 alternative; conflicts with existing docs Θ/365 and SPEC_GREEK_PNL_ATTRIBUTION ACT/365
- [high] U13: GreekVector fields/naming after the SPEC_black_scholes_1973 audit (return dicts vs extend dataclass; add measure field to PricingResult) — *spec default:* audit first, reconcile, do not duplicate
- [medium] U14: should Track D also compare model-based laws (Heston/Merton/Bates surfaces) alongside pure terminal laws — *spec default:* unspecified
- [medium] P9: decimal log returns at API, ×100 only inside optimizers — *spec default:* accept
- [medium] P10–P12: flip heuristic, shadow-gamma hypothesis, R5 exposure-ratio definition — *spec default:* as defined in §3.5.3, §3.6, §3.7 R5
- [low] P14: τ_min clamp = 1 minute in years (basis 365×1440 or 252×390?), σ_min=1e-4; existing code uses T≤1e-12 degenerate branch with Γ=0 — *spec default:* 1 minute, 1e-4
- [low] Variance initialization σ0²: sample variance vs exponential backcast — *spec default:* decision deferred to §7
- [medium] (Analyst) Which rho variant is the default (q-fixed vs b-fixed); spec mislabels the formula — *spec default:* expose both
- [high] (Analyst) Module placement merge with SPEC_GREEK_PNL_ATTRIBUTION: greeks/taylor.py vs attribution/taylor.py; units.py vs exposure/dollar_greeks.py + greeks/conventions.py; finite_difference.py vs greeks/numerical.py — *spec default:* not addressed (other spec not listed as companion)
- [medium] (Analyst) Hedge instrument in hedged P&L: spot at r (spec §3.4) vs ES futures (§3.3) — financing, dividends/carry, basis — *spec default:* financing at r
- [medium] (Analyst) VRP implied leg: BS IV² per maturity (this spec) vs model-free variance (measures.py, SPEC_heston_pq_box_rates) — *spec default:* σ²_IV(n)
- [low] (Analyst) Test directory: root tests/ (spec) vs src/dlab/tests (pyproject testpaths) — *spec default:* root tests/ mirroring package

**GV Data requirements:**

- Track G (Greeks, units, surfaces, Helvia trio): none; synthetic BS inputs are enough
- Track D (laws, pricing, smiles, relationship graph): none; synthetic/analytic
- Track V tests (parameter recovery, forecast vs simulation, NIC, EWMA weights): synthetic simulated returns are enough
- Track V definition of done ('≥4 models on a real return series', V1–V4 'user-supplied return series'): needs a real daily SPX/SPY return series; not in the repo (no data/ folder)
- V5 VRP and smile-based surfaces: market IV term structure/surface (U3); not available
- V6 DCC: multi-asset return panel (universe undecided, U2); not available
- Track A synthetic lab (A6): synthetic GBM/Heston panels are enough
- Track A real data (A7): intraday option trades/quotes with IV for SPY/QQQ/NVDA/AAPL/JNJ 2020–25 (OptionMetrics/Cboe DataShop/IBKR); not available, U1
- A8 challenge report: desk SQL daily Greeks, P&L and Δσ for a real book; not available, U10
- GARCH repo regression check (GARCH(1,1) BIC-optimal on S&P): external repo data, not in workspace
- Proprietary items that cannot be replicated: GMTT book-level hedge figures; S6 numeric tables; SSRN 7679718 content
- Source images (Image 1–3, greek_attribution_template.png) are not in the repo

**GV Packages:**

- numpy (existing; floor 1.26 — use np.trapz or scipy.integrate, not np.trapezoid)
- scipy (existing: special.ndtr/log_ndtr, stats, integrate.quad, optimize L-BFGS-B, brentq)
- matplotlib (proposed, optional extra dlab[viz])
- plotly (proposed, optional extra dlab[viz]; 3-D surfaces, interactive graph)
- pandas (proposed; viz/ and attribution/panel.py I/O boundary; tz-aware timestamps need it)
- arch (decision D3: test oracle only, or runtime)
- statsmodels (decision: volforecast/diagnostics ADF/KPSS/Ljung-Box/Engle-LM)
- numba (Phase 3, only if profiling demands and approved)
- pytest (existing test extra)
- networkx/graphviz explicitly NOT proposed

**GV Figures:**

- Image 1 reproduction: relationship graph of distributions (44 edges, hand layout, role colouring; interactive node→density/CDF/smile) — fully synthetic
- Image 2 reproduction: Helvia trio Volga ($k/vp), Vanna (ES/vp), Charm (ES/session) surfaces, S 7200–7800 × sessions 1–60 log grid, q=-1000, K=7500, σ=18%, flip plane — magnitude-only
- Image 3 reproduction: seven panels (ARCH clustering, GARCH σ_t, GJR NIC, EGARCH ±2 shock impulse response, APARCH NIC by δ, EWMA weight bars λ=.94/.97, DCC heatmap)
- Template (greek_attribution_template.png): display-layer unit test + attribution waterfall
- G1 Greek atlas vs S/K for τ∈{60,20,5,1} sessions
- G2 Greek surfaces (S×τ),(S×σ) for any position
- G3 vega-vs-gamma dominance map with flip line
- G4 regime timeline \|volga\|,\|vanna\|,\|charm\| vs sessions left
- D1 variance-matched densities (linear/log-y)
- D2 price difference vs BS across strikes
- D3 implied-vol smile per law
- D4 Greek profiles per law (Δ,Γ,scale-vega,vanna,volga,charm)
- D5 CRR→BS convergence (error vs n)
- V1 conditional σ paths all models
- V2 forecast term structures h=1..252
- V3 NIC overlay
- V4 forecast→σ̄_fcst→BS value & Greeks per model
- V5 VRP by maturity per model
- V6 DCC heatmap + pair series
- V7 forecast evaluation table/plot (QLIKE, DM p-values)
- A1 Greek-recovery correlation by horizon (S6 table shape)
- A2 Γ̂ vs Γ_BS correlation by exposure-ratio decile
- A3 attribution waterfall per day/position
- A4 synthetic lab plots BS-world vs Heston(ρ<0)-world

**GV Strategy / backtest risks:**

- Timing: Greeks at the start state; close-to-close ΔS vs Δσ from stale or end-of-day IV gives measurement error correlated with ΔS. The spec flags this as a contamination channel (§3.6 iii) but sets no timestamp-alignment rule beyond A7's 'matched timestamps'
- Look-ahead: the spot-vol beta s for shadow Greeks comes from 'rolling OLS' with no trailing-only requirement stated (the existing rolling_ols is trailing). R5 decile sort uses sd(Δσ) and var(ΔS/S), likely full-sample. Not addressed
- Look-ahead: QLIKE/DM/MZ evaluation and VRP (V5) have no out-of-sample rolling or expanding refit scheme; in-sample fits would inflate forecast skill. Full-sample sample-variance backcast is mild leakage. Not addressed
- Survivorship/selection: S6 symbol set (NVDA, AAPL, JNJ, SPY, QQQ) chosen ex post; option panels drop expired or delisted contracts; min-price/spread filters condition on liquidity. Not addressed
- Overlapping observations: Newey-West with an overlapping-observation correction and date clustering are specified (§3.7). Addressed
- Execution/microstructure: trade vs mid vs close prices (price_type), bid-ask noise filters, staleness filters (A7), and optional bid-ask noise in the synthetic lab. Partially addressed
- Transaction costs: none modelled for delta hedging, ES rolls or option trading in A8 or the synthetic lab; discrete-hedging error is only implicit. Not addressed
- Hedge instrument: ES futures vs spot financing and carry mismatch in hedged P&L (see inconsistencies)
- Synthetic lab compute cost: Heston CF repricing per (S_t,v_t,τ) state and per-element Brent IV inversion (implied.py loop) at 78 steps/day × days × lattice could reach 1e5–1e6 inversions. The spec flags Heston repricing cost but not IV-inversion cost
- Overfitting the lab: the spec explicitly says 'do not tune to match S6' and 'report honestly'. Addressed
- Multiple testing: many buckets × horizons × deciles × symbols, with no correction for multiple comparisons. Not addressed
- Parameter-recovery test 'within 2 SE' is stochastic; it needs fixed seeds or a coverage-rate assertion to avoid flaky tests
- A8 thresholds and verdict rules are undecided (U11), so 'identified yes/no' is not yet well-defined

**GV Conventions:**

- τ=T−t in years is the library input; Option.expiry is a scalar float in years (instruments.py:17)
- Time Greeks are calendar-time ∂/∂t=−∂/∂τ: Θ<0 for a long vanilla; charm=∂Δ/∂t, veta=∂ν/∂t, color=∂Γ/∂t. Consistent with existing BS theta (black_scholes.py:75-89) and core-concepts §4
- Library returns raw Greeks (per 1.00σ, per year); scaling happens only in greeks/units.py
- Carry: the spec uses b (b=r−q; 0 for futures; r−r_f for FX); the code uses q (Market.div_yield, carry property market.py:17)
- Rho: the spec's formula is the q-fixed variant (b moves with r) despite the 'b held fixed' label; b-fixed rho = −τV
- Vol point = 0.01; vega per vol pt = ν·0.01; volga display ×1e-4
- Sessions/yr A=252 proposed; existing docs use Θ/365 per calendar day (option-pricing-models.md:477; core-concepts.md:95); SPEC_GREEK_PNL uses ACT/365. Unresolved (U7)
- Multipliers: SPX option 100, ES future 50 (ContractSpec); Option.multiplier default 100
- Dollar gamma per 1% = q·m_o·Γ·S²·0.01²/2 (matches existing docs)
- Hedge flow Flow_x=−(∂D/∂x)dx/m_f, + = buy futures; per +1 vol pt (dx=+0.01σ) and per +1 session (dx=+1/A); the display sign is the opposite of the flow sign for short positions
- Position quantity q is signed (+ long; dealer short 1,000 ⇒ q=−1000)
- Measure labels on every result: 'Q', 'P', 'P-forecast', 'P-forecast:<model>', 'Q-model:<law>'. PricingResult has no measure field today
- Track D: F=Se^{bτ}, X=μ+σ√τ·Z with Z standardized, μ=−ln M_Z(σ√τ) so E^Q[S_T]=F; discount e^{−rτ}; variance-matched across laws
- Returns: decimal log returns at the API; ×100 allowed only inside optimizers, converted back on output
- Bridge: σ̄²_fcst(n)=(A/n)Σ_{h=1..n}E_tσ²_{t+h}, n = sessions to expiry; BS τ must then be n/A for consistent total variance
- VRP sign: implied − forecast (positive means options rich), consistent with measures.variance_risk_premium
- EWMA λ=0.94 for daily data, fixed (not estimated)
- Distribution catalog uses SciPy loc/scale (λ as scale); edge 39 needs correction
- Clamps: τ_min = 1 minute (year basis unspecified), σ_min=1e-4; std-t ν>2.05; APARCH δ≥0.1
- Determinism: every stochastic routine takes a numpy Generator or seed

**GV Validation targets:**

- Analytic Greeks vs FD rel≤1e-5 over S/K∈[0.7,1.3], τ∈{1/252,5/252,0.1,1}, σ∈{.05,.18,.6}, b∈{0,r,r−.02}
- Identities: Schwarz vanna; ν=ΓS²στ; BSM PDE Θ+bSΔ+½σ²S²Γ−rV=0; call/put equality of Γ,ν,vanna,volga,veta,speed,zomma,color; charm differs by −e_b(b−r); homogeneity S²Γ=K²C_KK (all verified at one point here)
- Template example exact: $15/vp, −$8/day, Δ→0.52 after +$1 (needs m_o=1, /365)
- Helvia smoke test: volga min ≈ −15…−22 $k/vp, vanna ≈ ±27 ES/vp, charm ≈ ±240 ES/session at 1 session (reproduced)
- Taylor: terms+residual = revaluation; residual order check
- Normal law ≡ BS to 1e-10; Poisson-normal mixture ≡ Merton series to 1e-8; parity; E[S_T]=F; convexity in K; ∫density=1; BL Γ link
- Laws: unit variance, zero mean, mgf vs integral, ppf∘cdf=id
- A10: 44 edges pass/fail with KS α=0.001 at n=1e5; limit-edge KS monotone
- GARCH(1,1) (1e-6,0.08,0.90) decimal returns, n=5000: params within 2 SE
- Forecast formula vs simulation mean (1e5 paths) within 3 SE; GARCH long-run limit; EWMA flat and weights sum 1−λ^n
- GJR NIC left/right ratio (α+γ)/α; APARCH(δ=2,γ=0)≡GARCH
- DCC: unit diagonal, PSD, a=b=0⇒R̄; parameter recovery
- QLIKE≥0, =0 iff equal; DM vs hand example; arch-oracle loglik/params within 1e-4 rel on 3 datasets (if D3)
- Bridge: EWMA σ flat in n; GARCH σ→long-run
- Identification: R1 β=1 to 1e-3 on noiseless BS (rank issue); BS world Corr(Γ̂,Γ_BS)>0; Heston world reported honestly
- Qualitative only: S6 pattern (daily gamma-recovery sign flip; vega recovery collapse; theta rise; Δσ≫(ΔS)² in R²); Heston 1993 §3: variance-matched fat tails move wings not ATM; GARCH persistence near 1 and GJR γ>0 on S&P (expectation only)

## BS — Black-Scholes 1973 (two drafts)

Spec: `specs/SPEC_black_scholes_1973.md + SPEC_black_scholes_1973_v2.md (formerly _v2.md)` · Plan phase(s): P1 (audit, σ=0 fix), P3 (exposure translation), P5 (structural, figures)

Two independent drafts of the same Black-Scholes (1973) spec, both dated 2026-11-22. _v2.md was saved 40 s later (20:26:57 vs 20:26:17), has no CHANGELOG and still calls itself SPEC_black_scholes_1973.md; neither file references the other. Both agree the shipped generalized-BSM pricer is audited, not rewritten, and both add: (a) a corporate-liabilities module (equity as a call on assets, risky debt, default discount, credit spread, warrant dilution via fixed point); (b) an exposure-translation layer (delta-equivalent, elasticity Ω, option beta = Ω·β_u, parity residual as a check on mark quality); (c) Figure 1 replication; (d) a hedging illustration. SPEC (v1) knows more about the repo and governance: report-first audit gate, Q/P provenance, maturity-scaling invariance, IV audit, book aggregation net/gross, 9 unresolved items, and examples/ kept outside the package. _v2 goes deeper on the BS math: full carry Greeks, PDE-residual test, σ√T-guard Δ limit, ValueError input policy, golden 10.4506, MC hedging simulation with log-log slope, proposed Figure-1 parameters, a Brent bracket for warrants, and a refusal on coupon bonds. Neither is a superset of the other, so they need merging. Both share an error: they say trader θ = −w₂, but w₂ already is the trader θ. Each also has its own math errors (v1's warrant formula is off by a factor of 2 and has placeholders; v2 says discount → 0 as σ_V → 0, assumes μ-invariance of the discrete hedge, and uses a nonstandard Γ$). Against the code: the pricer, Greeks, IV, rational-bounds diagnostics and the cross-model test triangle exist. The structural, warrant, exposure, figure and hedging modules are entirely missing. A real defect was confirmed in the σ=0 degenerate Greeks.

### BS.C01 BS 1973 audit report

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1 (both); v1: no source changes before human review; v2: gap-fix patches in Phase 1
- **Proposed path (spec):** `docs/audits/bs1973_audit.md`
- **Purpose:** Equation-by-equation conformance of models/black_scholes.py + vol/implied.py vs paper eqs (7),(13),(14),(25),(27); classify conforms/generalization/defect
- **Inputs:** existing modules + spec §3
- **Outputs:** markdown audit report
- **Core equations / algorithm:** Paper eq (7) w2 = r w − r x w1 − ½v²x²w11; (13) C=S N(d1) − K e^{−rT} N(d2); (14) w1=N(d1); (27-corrected) P=K e^{−rT}N(−d2) − S N(−d1)
- **Depends on:** paper-invariant test suite
- **Existing code:** no docs/audits/ dir; target code src/dlab/models/black_scholes.py:37-101, src/dlab/vol/implied.py:17-53
- **Gap:** Write docs/audits/bs1973_audit.md table (item\|paper ref\|status\|action). Known findings to record: σ=0 Greek defect, input-validation policy, threshold on T and σ separately (not σ√T), IV near-bound behaviour, spec theta-sign text error
- **Acceptance (as written in spec):** zero unexplained divergences (v1); human sign-off before code changes (v1) / only if breaking API (v2)

### BS.C02 Generalized BSM price + first-order analytic Greeks

- **Status / kind:** `implemented` · established_method · spec priority: Phase 1 audit
- **Proposed path (spec):** `src/dlab/models/black_scholes.py (audit only)`
- **Purpose:** Core Q-measure European pricer (paper case q=0 plus Merton carry)
- **Inputs:** S,K,T,r,sigma,q arrays; right scalar
- **Outputs:** PricingResult(price, GreekVector)
- **Core equations / algorithm:** C=S e^{−qT}N(d1) − K e^{−rT}N(d2); d1=[ln(S/K)+(r−q+σ²/2)T]/(σ√T); Γ=e^{−qT}φ(d1)/(Sσ√T); vega=S e^{−qT}φ(d1)√T; θc=−S e^{−qT}φσ/(2√T) − rK e^{−rT}N(d2) + qS e^{−qT}N(d1); ρc=KT e^{−rT}N(d2)
- **Existing code:** black_scholes.py:29-34 (d1,d2), :59-64 (call/put), :72-92 (Δ,Γ,vega,θ,ρ incl. q terms), :104-111 (d1/d2 helpers); api.py:47-49
- **Gap:** No change needed to the formulas: they match v2 §3.4-3.5 and docs/option-pricing-models.md:99-103. The `right` argument is a scalar string, so a book mixing calls and puts needs masking or two calls (exposure layer). Diagnostics carry no measure label.
- **Acceptance (as written in spec):** golden C(100,100,1y,5%,20%)=10.450583572 (verified); parity ≤1e−12

### BS.C03 Degenerate-limit branches (T→0, σ√T→0) incl. Greek limits

- **Status / kind:** `partial` · established_method · spec priority: Phase 1 (v2 gap fix) / Phase 2 limits tests (v1 §9.2)
- **Proposed path (spec):** `src/dlab/models/black_scholes.py`
- **Purpose:** No NaN; correct limiting price and Greeks near expiry/zero vol
- **Inputs:** S,K,T,r,σ,q
- **Outputs:** PricingResult
- **Core equations / algorithm:** σ→0: C→max(S e^{−qT}−K e^{−rT},0); Δ→e^{−qT}1{S e^{−qT}>K e^{−rT}}; θ→qS e^{−qT}−rK e^{−rT} (fwd-ITM call); ρ→KT e^{−rT} (fwd-ITM call); Γ,vega→0; T→0: payoff, Δ→Heaviside
- **Depends on:** BS 1973 audit report
- **Existing code:** black_scholes.py:19 _TINY=1e-12; :55 degenerate=(T<=_TINY)\|(sigma<=_TINY); :61-68 dead price; :81,:90 delta_dead uses S vs K; :95-99 theta/rho zeroed
- **Gap:** DEFECT (verified): at σ=0, T>0 the Δ limit uses 1{S>K} instead of 1{S e^{−qT}>K e^{−rT}}, and θ and ρ are set to 0. Example S=100, K=102, r=5%, T=1: code Δ=0 vs FD 1.0; θ=0 vs FD −4.85; ρ=0 vs FD 97.03. The guard tests T and σ separately rather than σ√T (v2 §3.10). Prices are correct.
- **Acceptance (as written in spec):** FD vs analytic on degenerate branch; guard-boundary continuity test (v2 §10.3); σ√T=1e−15 case (v2 §9.3)

### BS.C04 Input-validation policy

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 1 (v2 §6.1)
- **Proposed path (spec):** `src/dlab/models/black_scholes.py`
- **Purpose:** Reject or define behaviour for invalid inputs (S,K≤0; σ,T<0)
- **Outputs:** ValueError or limit values
- **Existing code:** black_scholes.py:52-53 only S<=0 raises; instruments.py:26-29 Option rejects strike<=0 and expiry<0 (object layer only)
- **Gap:** Verified: σ=−0.2 silently returns forward intrinsic (4.877); T=−1 returns intrinsic; K=0 returns S; K<0 returns NaN. v2 wants ValueError for K≤0, σ<0, T<0. v1 wants T≤0 → payoff and supported S→0 / K→0 limits. The two specs conflict, so a human decision is needed.
- **Acceptance (as written in spec):** input-validation error tests (v2 §9.1)

### BS.C05 Paper-invariant property test suite

- **Status / kind:** `partial` · paper_replication · spec priority: Phase 1 (v1, run on unmodified module) / Phase 2 (v2)
- **Proposed path (spec):** `src/dlab/tests/test_bs1973_audit.py \| test_bs1973_paper.py`
- **Purpose:** Encode paper statements as tests
- **Inputs:** parameter grids
- **Outputs:** pytest
- **Core equations / algorithm:** C(T,r,σ²,q)=C(λT,r/λ,σ²/λ,q/λ); Ω=SΔ/C>1; max(S e^{−qT}−K e^{−rT},0)≤C≤S e^{−qT}
- **Existing code:** test_pricing_core.py:23 parity (<1e−10, one T), :29 Hull golden 4.759422, :100 Greeks vs bumps (single point), :123 T/σ edges; test_models_and_statarb.py:278 rational bounds
- **Gap:** Missing tests: maturity-scaling invariance (must also scale q→q/λ); Ω>1 grid; Δc−Δp=e^{−qT}; monotonicity in T, r, σ (only valid for q=0 and r≥0); deep \|d\|>40 / >10; bounds on Δ; μ-free API assertion; moneyness×maturity×vol lattice; puts priced directly vs via parity. Test file test_bs1973_audit.py (v1) or test_bs1973_paper.py (v2).
- **Acceptance (as written in spec):** scaling invariance ~1e−14 (verified); Ω min 1.245 on test grid (verified; guard C=0 underflow)

### BS.C06 PDE-residual test

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2 (v2)
- **Proposed path (spec):** `src/dlab/tests/test_bs1973_paper.py`
- **Purpose:** Show the closed form satisfies eq. (7) at derivation level
- **Inputs:** closed-form prices
- **Outputs:** residual array
- **Core equations / algorithm:** w_t+½σ²S²w_SS+(r−q)S w_S − r w = 0
- **Depends on:** FD Greek cross-check
- **Existing code:** none; analytic θ equals the PDE-implied w2 to 1.8e−15 (verified)
- **Gap:** Only v2 asks for this. A finite-difference residual <1e−6 relative is not reachable with fixed relative bumps across the lattice: verified relative residual up to O(1) at T=1/365, σ=5%. Bumps need h∝Sσ√T and a residual normalised by term scale. Using analytic Greeks makes the test tautological.
- **Acceptance (as written in spec):** <1e−6 relative away from σ√T guard (needs re-specification)

### BS.C07 FD-vs-analytic Greek cross-check lattice

- **Status / kind:** `partial` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `tests`
- **Purpose:** Verify Δ,Γ,vega,θ,ρ against central differences with relative bumps
- **Inputs:** lattice S/K∈[0.5,2],T∈[1/365,3],σ∈[.05,.8]
- **Outputs:** pytest
- **Core equations / algorithm:** central differences, h_S=ε·S
- **Existing code:** test_pricing_core.py:100-115 (one point; abs tol 1e−6/1e−4/1e−3; absolute bumps for σ,T,r)
- **Gap:** Need a lattice and relative tolerances. ≤1e−6 relative fails at short T / low σ unless the bump scales with σ√T; deep-wing Greeks need absolute floors.
- **Acceptance (as written in spec):** ≤1e−6 relative (both specs) — needs bump/floor policy

### BS.C08 Implied-vol solver audit + round trip

- **Status / kind:** `partial` · established_method · spec priority: Phase 1 audit (v1), Phase 3 wiring demo (v2)
- **Proposed path (spec):** `src/dlab/vol/implied.py (audit only)`
- **Purpose:** Check Brent bracket vs rational bounds; σ→price→σ round trip
- **Inputs:** price,S,K,T,r,q,right
- **Outputs:** σ or NaN
- **Depends on:** implied vol solver (vectorized)
- **Existing code:** implied.py:14 bracket [1e−8, 5→10]; :25-32 no-arb band; :37-41 returns 0.0 if p≤lower+1e−12; :35 per-element Python loop with scalar S,T,r,q; test_models_and_statarb.py:187 (3 strikes)
- **Gap:** v1 asks for 1e−8 round trip including near-bound prices. Verified: 24 of 40 (T,σ,right) cells fail, because prices ≤1e−12 above the lower bound return σ=0. Needs a vega-aware criterion. The solver is slow (~4 ms per element, 2000 in 7.9 s), a problem for v2's Phase-3 IV wiring at book scale. T, S, r, q are scalars only.
- **Acceptance (as written in spec):** round trip 1e−8 on non-degenerate prices

### BS.C09 Golden value + cross-model triangle

- **Status / kind:** `implemented` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `tests`
- **Purpose:** Regression benchmarks
- **Core equations / algorithm:** C(100,100,1,0.05,0.2)=10.4506
- **Existing code:** test_pricing_core.py:29 (Hull 4.759422), :35 CRR/LR, :50 FDM, :65 MC 3·SE
- **Gap:** Add v2 golden 10.450583572 (verified independently). The triangle already exists. Spec acceptance assumes the 43 tests are green; currently 4 fail (measures np.trapezoid on numpy 1.26).
- **Acceptance (as written in spec):** \|C−10.450583572\|<1e−8

### BS.C10 Structural (corporate-liability) valuation

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3 (both)
- **Proposed path (spec):** `src/dlab/structural/bs1973.py (v1) \| src/dlab/corporate/structural.py (v2)`
- **Purpose:** Equity as a call on firm assets; risky debt; default discount; implied credit spread
- **Inputs:** V (array), F, T, r, σ_V
- **Outputs:** E, D, discount, spread (+diagnostics)
- **Core equations / algorithm:** E=BS_call(V,F,T,r,σ_V,q=0); D=V−E; disc=F e^{−rT}−D ≥0; s=−ln(D/F)/T − r ≡ −ln(D/(F e^{−rT}))/T; limits σ_V→0: D→min(V,F e^{−rT}); T→0: D→min(V,F)
- **Depends on:** Generalized BSM price
- **Existing code:** none (no structural/ or corporate/ package)
- **Gap:** Build CapitalStructure + equity_value/debt_value/default_discount/credit_spread (v1: structural/bs1973.py, named tuple) or equity_as_call → StructuralResult (v2: corporate/structural.py). Needs: D≤0 guard; spread=inf with warning as D→0; docstring caveat that V and σ_V are unobservable. The (E,σ_E)→(V,σ_V) inversion is out of scope.
- **Acceptance (as written in spec):** E+D=V exact; discount≥0; D(F2)/D(F1)<F2/F1; E convex in V, decreasing in F; example V=100,F=80,T=5,r=5%,σ=25% → E=42.4669,D=57.5331,disc=4.7710,s=1.5933% (computed here)

### BS.C11 Warrant dilution valuation

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/structural/bs1973.py (v1) \| src/dlab/corporate/warrants.py (v2)`
- **Purpose:** Value warrants as options on equity (stock + warrants) at a scaled strike
- **Inputs:** n, m, S_stock (or equity value), c, σ_E, T, r
- **Outputs:** W, iterations, residual
- **Core equations / algorithm:** Payoff max((X+mc)/(n+m) − c,0), X=nS+mW ⇒ W=λ·BS_call(S+(m/n)W, c, σ_E), λ=n/(n+m) ≡ BS_call(X/(n+m), λc). Doubling case m=n: W=BS((S+W)/2, c/2)=½BS(S+W,c)
- **Depends on:** Generalized BSM price
- **Existing code:** none
- **Gap:** Implement the paper's doubling case and the general case (labelled as an extension). v1's paper-case formula is wrong by a factor of 2 and its general formula has placeholders. Use a Brent bracket [0, S], valid by g(0)<0<g(S), or Newton, rather than a 200-iteration damped fixed point: the map is a monotone contraction with modulus (m/(n+m))Δ, so it never oscillates but converges slowly. Measured: 109 iterations at m/n=100, 13,666 at m/n=1000 deep ITM.
- **Acceptance (as written in spec):** m→0 recovers plain BS to 1e−10; m=n equals ½BS(S+W,c) (verified 1.571589 at S=15,c=20,T=2,r=5%,σ=40%); W decreasing in m (verified); loud failure on non-convergence

### BS.C12 Compound-option boundary (coupon bonds)

- **Status / kind:** `missing` · heuristic · spec priority: Phase 3
- **Proposed path (spec):** `structural/corporate module`
- **Purpose:** Prevent applying eq. (13) to coupon-bond equity
- **Inputs:** coupon flag/schedule
- **Outputs:** ValueError/flag
- **Depends on:** Structural valuation
- **Existing code:** none
- **Gap:** v1: document the boundary only (no coupon field). v2: hard refusal plus a test. Needs an input field to refuse.
- **Acceptance (as written in spec):** coupon-bond refusal tested (v2)

### BS.C13 Exposure translation (per position)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 1 (both)
- **Proposed path (spec):** `src/dlab/exposure/translate.py`
- **Purpose:** Convert option positions into delta-equivalent $, gamma $, elasticity, option beta and beta-adjusted exposure
- **Inputs:** right,S,K,T,r,q,iv,contracts,multiplier,side,beta (arrays)
- **Outputs:** dict of named arrays (v1) \| ExposureRow dataclass (v2)
- **Core equations / algorithm:** Δ$=n·M·Δ·S; Γ$1%=n·M·½Γ(0.01S)² (v1, project) vs Γ·S²·0.01 (v2); Ω=SΔ/V; β_opt=Ω·β_u; beta-adj=n·M·Δ·S·β_u
- **Depends on:** Generalized BSM price, exposure aggregation, chain snapshot data model
- **Existing code:** no exposure/ package; building blocks GreekVector result.py:23-33, vectorized bs.price; Option.multiplier instruments.py:19; Position.quantity signed instruments.py:37; formulas in docs/option-pricing-models.md:470-477
- **Gap:** New pure-numpy module that accepts parallel arrays (v1) or a GreekVector+position (v2). Must handle: mixed call/put rights (bs.price takes a scalar right); Ω undefined when C underflows to 0 (28 cells on the test grid); negative put elasticity (put \|Ω\| is not always >1); side/sign encoding. Project-convention vega$ and θ$ are absent from both specs. Target 1e5 positions in <1 s: BS+Greeks on 1e5 took 0.07 s (verified).
- **Acceptance (as written in spec):** scalar==vectorized; golden 3-position hand book (v1); long put ⇒ negative Δ$

### BS.C14 Book aggregation (by underlying, net/gross)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 1 (v1)
- **Proposed path (spec):** `src/dlab/exposure/translate.py`
- **Purpose:** Sum exposures per underlying and per book
- **Inputs:** per-position arrays + underlying ids
- **Outputs:** aggregation dict
- **Core equations / algorithm:** group-by sums; gross=Σ\|x\|
- **Depends on:** Exposure translation
- **Existing code:** none; ROADMAP.md:27-30 Phase 3
- **Gap:** Only v1 specifies it; v2 silent. Overlaps the exposure/ package in SPEC_GREEK_PNL_ATTRIBUTION and exposures.aggregate in SPEC_DERIVATIVES_LAB.
- **Acceptance (as written in spec):** hand-computed book

### BS.C15 Parity-residual mark-quality check

- **Status / kind:** `partial` · project_extension · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/exposure/translate.py (v1) \| exposure/quality.py (v2)`
- **Purpose:** Flag bad marks, unhandled dividends or early-exercise premium on European C/P pairs
- **Inputs:** C,P,S,K,T,r,q,style,(spread)
- **Outputs:** residuals, flags, summary
- **Core equations / algorithm:** ε=C−P−S e^{−qT}+K e^{−rT}; flag \|ε\|>tol
- **Depends on:** chain snapshot data model
- **Existing code:** diagnostics.py:61-65 parity on a single-expiry strike ladder, bool only, tol=max(tol,1e−6·S)
- **Gap:** Need a per-pair residual array; matching on (underlying, K, T) across expiries; exclusion or flag for American pairs; reporting the q used; a tolerance policy (v1 placeholder '0.01·S·bid-ask-free' vs v2 max(abs_floor, k×spread)); summary stats. Location: translate.py (v1) or quality.py (v2).
- **Acceptance (as written in spec):** ε≡0 (≤1e−12) on model-generated pairs; flag fires on corrupted mark

### BS.C16 Q/P measure provenance labels

- **Status / kind:** `partial` · infrastructure · spec priority: v1 §1.2 (cross-cutting)
- **Proposed path (spec):** `all new modules`
- **Purpose:** Every output labelled Q or P (v1 library rule)
- **Outputs:** diagnostics['measure']
- **Existing code:** measures.py:98,225,261,289,310 carry 'measure' labels; black_scholes.py:101 diagnostics only {'model'}
- **Gap:** Add measure labels to the BS, structural and exposure outputs. β_u and hedging-simulation paths are P-measure, so 'everything here is Q' is not accurate.
- **Acceptance (as written in spec):** label present on every output

### BS.C17 Figure 1 replication

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `examples/replicate_bs1973_figure1.py (v1) \| src/dlab/research/bs1973.py:figure1 (v2)`
- **Purpose:** C(S) for three maturities between bound A (C=S) and bound B; K=20, S∈(0,40]
- **Inputs:** r, σ, T1>T2>T3
- **Outputs:** matplotlib figure + assertions
- **Core equations / algorithm:** C(S;K=20,r,σ,T_j)
- **Depends on:** plotting layer
- **Existing code:** none; matplotlib is not a dependency (pyproject.toml); no examples/ dir
- **Gap:** Script with labelled, chosen parameters (v2 proposes r=5%, σ=30%, T∈{1.5,0.75,0.25}; v1 leaves them to a human). Overlay the tighter bound S−K e^{−rT} as a dashed line. Automated shape assertions (convexity, bounds, ordering). Location examples/ (v1) or src/dlab/research/bs1973.py (v2, which puts matplotlib in the package).
- **Acceptance (as written in spec):** second differences ≥0; bounds hold; maturity ordering; human visual sign-off

### BS.C18 Hedging illustration / discrete-hedge simulation

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 4
- **Proposed path (spec):** `examples/bs1973_hedging_illustration.py (v1) \| src/dlab/research/bs1973.py:hedging_simulation (v2)`
- **Purpose:** Show the hedge error is second order, independent of direction, and vanishes with rebalancing
- **Inputs:** μ, σ, r, K, T, rebalance counts, seed, n_paths
- **Outputs:** P&L distribution per frequency; log-log slope
- **Core equations / algorithm:** short 1 option, hold Δ_t shares, cash accrues at r; std(PnL)∝√Δt
- **Depends on:** MC path engine with physical drift, plotting layer
- **Existing code:** monte_carlo.py:134-143 gbm_paths (exact log steps, Generator, risk-neutral drift r−q only, scalar params, excludes t0)
- **Gap:** v1: deterministic worked example with w1≈½ at S=15, K=20 (feasible e.g. r=5%, σ=69%, T=1 gives C=2.84). v2: seeded MC of P&L std vs Δt reusing gbm_paths; this needs a physical-drift μ argument, otherwise r must be set to μ as a hack. v2's μ-invariance acceptance fails at finite Δt (verified).
- **Acceptance (as written in spec):** log-log slope 0.5±0.1 (verified 0.49–0.51); μ-invariance only in the limit (spec claim false at finite Δt)

### BS.C19 Docs/CHANGELOG/reference cross-links

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 4
- **Proposed path (spec):** `docs/papers/1973-black-scholes-pricing-of-options.md, CHANGELOG.md`
- **Purpose:** Record audit results and link them to the paper review
- **Existing code:** docs/papers/1973-black-scholes-pricing-of-options.md (formerly quant_finance_foundations.md); CHANGELOG.md
- **Gap:** Both specs name the old file quant_finance_foundations.md; update to the docs/papers path.
- **Acceptance (as written in spec):** CHANGELOG entry per substantive change

### BS open questions recorded by the spec

- [high] Which of the two drafts is canonical? Merge them into one SPEC (they share a filename; _v2 has no CHANGELOG). — *spec default:* none stated; _v2 saved 40 s later
- [high] Can audit findings change black_scholes.py directly, or must a findings report come first? — *spec default:* v1: report first, all changes gated (blocker #8); v2: Phase-1 gap fixes allowed, stop only for breaking API changes
- [medium] Input-validation policy for K≤0, σ<0, T<0 (ValueError vs limits/payoff) — *spec default:* v2 ValueError; v1 T≤0→payoff, S→0/K→0 limits; code: silent
- [low] Figure 1 parameters (r, σ, three maturities): who decides? — *spec default:* v1 unresolved; v2 r=5%, σ=30%, T∈{1.5,0.75,0.25}
- [high] Dividend treatment for live books (continuous q vs discrete SPY schedule; data source) — *spec default:* continuous q interim; blocks Phase 3 (v1)
- [medium] Risk-free input: scalar vs tenor curve; box-spread vs OIS/proxy — *spec default:* scalar r, continuous compounding
- [high] σ source for production Greeks (per-strike implied vs historical) — *spec default:* v2: accept σ as input; v1: per-position market IV ('wrong model, right vol')
- [medium] Source and definition of β_underlying (benchmark, window, supplier) — *spec default:* external input
- [high] Position/marks SQL schema for the Flask layer (multiplier, side/sign encoding) — *spec default:* none; blocks (v1 #5)
- [medium] Parity-tolerance default and calibration — *spec default:* v1 placeholder '0.01·S'; v2 max(abs_floor, k×spread); diagnostics.py uses max(tol,1e−6·S)
- [medium] Dollar-gamma convention — *spec default:* v1/project ½Γ(0.01S)²; v2 Γ·S²·0.01
- [medium] Scope of (E,σ_E)→(V,σ_V) inversion; is the corporate module academic-only or production? — *spec default:* deferred to the Merton (1974) module
- [low] Ship credit-spread output (flagged vs default)? — *spec default:* v1 ships labelled; v2 behind a flag, human decision
- [low] Borrow costs / hard-to-borrow adjustment in the exposure engine — *spec default:* unresolved (v1 #9)
- [medium] Day count for T — *spec default:* ACT/365F proposed (both; v2 also lists it as unresolved in §3.1)
- [medium] Package names/locations: structural/ vs corporate/; exposure/ vs exposures/ (DERIVATIVES_LAB); examples/ vs src/dlab/research (matplotlib in the package) — *spec default:* v1 structural/+examples/; v2 corporate/+research/
- [low] Is hypothesis allowed as an optional dev dependency? — *spec default:* optional, pending approval (v1)
- [low] Coupon-bond inputs: documented boundary or hard refusal? — *spec default:* v1 document; v2 refuse + test

**BS Data requirements:**

- None required for implementation: synthetic parameter grids and synthetic books cover every test (paper prints no numeric tables)
- Optional real data (none local): matched European C/P marks from SPY FLEX/listed chains to calibrate parity tolerance (needs historical tickets)
- β_underlying estimates (source unresolved)
- Dividend yields or discrete schedules for SPY-like underlyings
- Rate curve (box-spread-implied or OIS)
- Position/marks DB schema from the Flask/SQL layer
- v2 Phase 3 IV demo: a synthetic chain is enough
- Firm (V, σ_V, F) inputs are taken as given; no real firm data needed
- Paper PDF (not in repo) needed to verify the eq. (27) misprint and the exact warrant wording

**BS Packages:**

- numpy (>=1.26; avoid np.trapezoid)
- scipy (stats.norm / special.ndtr, log_ndtr, optimize.brentq)
- matplotlib (examples/ or research/ only; not in pyproject)
- pytest
- hypothesis (optional dev dependency, v1, pending approval)

**BS Figures:**

- Paper Figure 1: C(S) for K=20, S∈(0,40], three maturities T1>T2>T3, line A (C=S), line B (S−K intrinsic as drawn), plus a dashed tighter bound S−K e^{−rT} (v1 addition). Qualitative only; parameters chosen and labelled.
- Hedging illustration: v1 a worked numbers table/script (S=15, K=20, w1≈½, ±$5 moves, direction-independent loss); v2 a P&L-std vs rebalance-Δt log-log plot/table across μ settings
- Not reproducible: the 1972 empirical results; the vol smile (needs a chain feed, owned by Phase 2)
- Audit report tables (markdown), not charts

**BS Strategy / backtest risks:**

- Hedging sim timing: rebalance at grid start, cash accrues at r, final step at T. Neither spec fixes whether the t0 hedge or terminal settlement prices are included. gbm_paths excludes t0 (monte_carlo.py:143).
- P vs Q mixing: the paths need physical μ, but gbm_paths only offers the r−q drift. v2's μ-invariance acceptance is false at finite Δt (verified: std differs about 13%, means differ at coarse Δt).
- Transaction costs: assumed zero (paper assumption e). Leland is out of scope in both specs, so the hedge-error results overstate achievable hedging.
- Parity check on real marks: non-synchronous or stale call/put marks, bid-ask, discrete dividends, borrow costs (v1 Unresolved #9) and American early-exercise premium all inflate residuals. v2 handles the American exclusion and spread-based tolerance; v1 has only a placeholder tolerance. Neither addresses mark timestamp alignment.
- β-adjusted exposure: β estimation window and look-ahead (full-sample β) are unaddressed (source unresolved). β is a P-measure statistic combined with Q Greeks.
- 'Wrong model, right vol': BS Greeks from per-strike IV ignore smile dynamics (sticky-strike vs sticky-delta). Acknowledged as a heuristic in v1 §6.6.
- 0DTE / σ√T guard: Greeks are discontinuous at the threshold and gamma explodes. v2 §10.3 flags this; docs recommend scenario grids instead.
- Mixing American positions into the European exposure path: v2 routes them to tree/BAW. bs.price would silently misprice; api.py:41-45 guards only at the object layer.
- Survivorship: not applicable (no backtest).

**BS Conventions:**

- T in years as a float; ACT/365F proposed (no day count in the code; instruments.py:17 says 'years')
- r and q annualized, continuously compounded, decimals; carry b=r−q (market.py:16-20); futures q=r, FX q=r_f
- σ annualized decimal (0.20=20%)
- θ is raw calculus ∂V/∂t in calendar time, negative for long options (result.py:4, black_scholes.py:10, core-concepts.md:96). Both specs wrongly write trader θ = −w₂.
- vega raw per 1.00 σ; per-vol-point = /100 at the presentation layer only
- ρ raw per 1.00 r; per-1% = /100 at presentation
- Greeks opt-in (greeks=False default); PricingResult.greeks None otherwise
- Dollar exposures: Δ$=n·M·Δ·S; Γ$ per 1% = n·M·½Γ(0.01S)² (project/v1) vs Γ·S²·0.01 (v2); vega$=n·M·ν/100; θ$=n·M·Θ/365 (project docs only)
- Persist raw Greeks; apply dollar scaling downstream (option-pricing-models.md:483)
- Multiplier on Option (default 100); signed Position.quantity (v1 adds a separate side array)
- Measure: all pricing is Q; β_u and hedging-simulation drift μ are P. v1 requires a Q/P label on every output.
- Discounting flat e^{−rT}; credit spread continuously compounded s=−ln(D/F)/T−r
- Relative bumps (1e−4·S) and central differences for numerical Greeks (DESIGN.md:17, bug #12)
- No pandas in library modules; numpy+scipy only; matplotlib only in examples (v1) or research/ (v2)
- Tests run as python -m pytest (Windows/Anaconda PATH note)

**BS Validation targets:**

- Golden C(S=100,K=100,T=1,r=5%,σ=20%,q=0)=10.450583572 (verified); existing Hull 4.759422
- Put-call parity residual ≤1e−12 on model prices; Δc−Δp=e^{−qT}
- Maturity scaling with (r,σ²,q)/λ: ≤1e−13 (verified)
- Ω=SΔ/C>1 on all call grid points with C>0 (verified min 1.245)
- Bounds max(S e^{−qT}−K e^{−rT},0)≤C≤S e^{−qT}; 0≤Δc≤e^{−qT}
- σ=0 Greek limits vs FD: Δ=e^{−qT}1{fwd ITM}, θ=qS e^{−qT}−rK e^{−rT}, ρ=KT e^{−rT} (currently fails)
- Structural: E+D=V exact; discount≥0; D/F decreasing in F; example V=100,F=80,T=5,r=5%,σ_V=25% → E=42.4669, D=57.5331, disc=4.7710, s=1.5933%
- Warrant: m→0 → plain BS; m=n → W=½BS(S+W,c) (S=15,c=20,T=2,r=5%,σ=40% ⇒ W=1.571589); W decreasing in m
- Hedging: log std vs log Δt slope 0.5±0.1 (verified 0.49–0.51)
- Figure 1: convexity (second differences ≥0), bound compliance, maturity ordering
- Exposure: scalar==vectorized; hand-computed 3-position book; long put → negative Δ$; parity flag fires on a corrupted mark
- Cross-model: CRR/LR, FDM, MC (3·SE) vs BS (existing tests)

## ME — Merton 1973 Rational Option Pricing

Spec: `specs/SPEC_MERTON_1973_RATIONAL_OPTION_PRICING.md` · Plan phase(s): P1 (bounds fixes), P5

The spec is the Merton (1973) work package for dlab. It asks for four things. (1) A distribution-free rational-bounds battery (B1-B21) with a BoundsReport, to run in CI against every pricer and against market chains. (2) A generalized BSM that takes curve discounting P(τ) and integrated total variance T_eff (Eq. 38/40) as first-class inputs. (3) Closed forms: perpetual American put (Eq. 52), perpetual call with a constant dollar dividend (Eq. 46), down-and-out call in finite and perpetual form (Eq. 55/57), and the perpetual callable warrant (Eq. 62). (4) A Theorem-2 / Eqs. (11)-(13) exercise router plus a FreeBoundaryConditions contract for the American engines. About 30% of the battery already exists in src/dlab/diagnostics.py: European, single-expiry, flat r/q, dict output. That code has a real bug: its convexity check flags arbitrage-free chains whose strikes are unequally spaced. Everything else (curves, variance spec, closed forms, router, BoundsReport, model-level checks, barrier MC, figures) is missing. Several premises about the repo are stale: DESIGN.md is APPROVED with all four questions resolved, the CRR and FDM American engines already exist, diagnostics.py exists, and the spec relies on old reference filenames. I checked the closed forms numerically. Eqs. 46, 52, 55 and 57 are correct as transcribed (55 agrees with Brownian-bridge MC to \|z\|<1, including η>0). The problems are numerical and in the side claims: the hyp1f1/Kummer route for Eq. 46 cancels or overflows, concavity holds only for the perpetual barrier, the CRR tolerance at 50y fails, Eq. 62 is only valid for S≤S̄, Eq. 12 checked only on the valuation date misroutes, and the existing BAW/BjS b≥r shortcut is wrong when r<0.

### ME.C01 DiscountCurve P(τ) (core/curves.py)

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1 (flat + from-nodes); Phase 3 node interpolation
- **Proposed path (spec):** `src/dlab/core/curves.py`
- **Purpose:** Curve-based discounting object replacing e^{-rτ}; flat + from-nodes with interpolation; feeds BSM, bounds, router
- **Inputs:** flat r or (τ_i, P_i/zero) nodes
- **Outputs:** P(τ) arrays, P(t,T)
- **Core equations / algorithm:** P(τ)=e^{-rτ} flat; P(0)=1; strictly decreasing under positive rates (paper Eq. 9)
- **Depends on:** discount curve data (Treasury/OIS/SOFR/box) at app layer
- **Existing code:** core/market.py:10-20 Market(spot, rate: float, div_yield, sigma) only; no curve anywhere (grep 'curve' in src: none)
- **Gap:** Build DiscountCurve(P(τ), forward P(t,T), zero rates, interpolation). Agree placement with SPEC_heston_pq_box_rates (rates/curves.py). Market needs a curve field or a separate input. A second funding curve P' (≤P) is pending §7.3-6
- **Acceptance (as written in spec):** P(0)=1; flat curve reproduces e^{-rτ} exactly; BSM with flat curve == existing bs.price to 1e-12

### ME.C02 VarianceSpec / integrated total variance T_eff

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1 flat+total; Phase 3 piecewise/callable
- **Proposed path (spec):** `src/dlab/core/curves.py (VarianceSpec)`
- **Purpose:** Volatility seam: flat σ, piecewise-constant σ(t), callable V²(t), or T_eff directly
- **Inputs:** σ scalar \| (t_i, σ_i) \| callable V²(t) \| T_eff
- **Outputs:** T_eff=∫₀^τ V²(s)ds ≥0
- **Core equations / algorithm:** T_eff = σ²τ (flat); Σ σ_i² Δt_i (piecewise); V²=σ²+δ²(τ)−2ρσδ(τ) (stoch-rate case)
- **Depends on:** GARCH filter (projected variance paths, optional), calibration harness (Phase-2 vol source)
- **Existing code:** black_scholes.py:37-46 takes scalar/array sigma only; Market.sigma (market.py:14)
- **Gap:** New dataclass + integrator (closed-form sum for piecewise; scipy.integrate.quad tol 1e-10; trapezoid on a grid). Must use np.trapz or scipy.integrate.trapezoid, NOT np.trapezoid (numpy 1.26 floor; the same bug already breaks measures.py:92,93,158)
- **Acceptance (as written in spec):** piecewise-σ == flat-σ at matched ∫σ² to 1e-12; negative T_eff -> ValueError

### ME.C03 Generalized BSM price_generalized (Eq. 38/40) + flat wrapper (Eq. 21)

- **Status / kind:** `partial` · paper_replication · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/black_scholes.py`
- **Purpose:** European price from (S, K, discount_factor, total_variance, carry_factor)
- **Inputs:** S>0, K>0, P∈(0,1], T_eff≥0, carry e^{-qτ}, right
- **Outputs:** PricingResult(price, greeks opt-in, diagnostics)
- **Core equations / algorithm:** x=S·carry/(K·P); d1=(ln x+T_eff/2)/√T_eff; d2=d1−√T_eff; call=S·carry·Φ(d1)−K·P·Φ(d2); y(x,T)=[x·erfc(h1)−erfc(h2)]/2, h1=−(ln x+T/2)/√(2T), h2=−(ln x−T/2)/√(2T); H=E·P·y(S/(EP),T_eff)
- **Depends on:** DiscountCurve, VarianceSpec
- **Existing code:** black_scholes.py:37-101 price(S,K,T,r,sigma,q=0.0,right='call',greeks=False), broadcast; degenerate T/σ -> discounted-forward intrinsic (61-68); raises on S<=0 (52-53)
- **Gap:** Add price_generalized(S,K,discount_factor,total_variance,right,carry_factor). The spec's flat wrapper signature price(S,K,tau,r,sigma,right,q) CONFLICTS with the existing positional order (q 6th, right 7th): api.py:48 passes q positionally. Keep the existing signature. The spec wants S=0 -> call 0 / put K·P, but existing code raises ValueError. T_eff=0 with τ>0 must give discounted-forward intrinsic (already true for σ=0)
- **Acceptance (as written in spec):** Eq38<->Eq21 reduction to 1e-12; parity residual <1e-10 on lattice; golden 100/100/5%/20%/1y = 10.4506 (verified 10.450584); 1e4-row chain << 10 ms (existing flat BS measured 0.93 ms; 3.5 ms with greeks)

### ME.C04 Analytic Greeks for generalized BSM

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/black_scholes.py`
- **Purpose:** delta/gamma/vega/theta/rho under curve + T_eff inputs
- **Inputs:** as pricer
- **Outputs:** GreekVector raw calculus
- **Core equations / algorithm:** standard BSM first-order Greeks
- **Depends on:** higher-order BSM Greeks (not required here)
- **Existing code:** black_scholes.py:71-100 first-order analytic Greeks, theta=dV/dt calendar, opt-in flag; result.py:3-11 raw-calculus contract
- **Gap:** Under a curve or T_eff, vega/theta/rho are undefined until conventions are chosen: vega = dV/dσ_flat-equiv or dV/dT_eff; rho = parallel zero shift or dV/dP; theta = with the curve rolling or frozen. The spec says nothing on this
- **Acceptance (as written in spec):** reduce to existing Greeks when curve flat and variance flat

### ME.C05 Perpetual American put (Eq. 49-52)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1 (2nd in build order)
- **Proposed path (spec):** `src/dlab/models/merton1973.py::perpetual_american_put`
- **Purpose:** Closed-form American put at τ=∞ + exercise boundary C*
- **Inputs:** S,K,r>0,σ>0
- **Outputs:** price, C*
- **Core equations / algorithm:** γ=2r/σ²; G=a1 S+a2 S^{−γ} (50); G=(E−C)(S/C)^{−γ} (51); C*=γE/(1+γ); G=[E/(1+γ)]·[(1+γ)S/(γE)]^{−γ} (52); log-space exp(log(K/(1+γ))−γ[log S+log(1+γ)−log γ−log K]); S≤C* -> K−S
- **Depends on:** American numerical engine (CRR/FDM, existing)
- **Existing code:** none (grep perpetual: no hits)
- **Gap:** New function returning PricingResult with diagnostics exercise_boundary and EXERCISE_NOW flag. It has no q argument, which goes against DESIGN principle 3 (generalized carry); either document q=0 only or generalize the γ root
- **Acceptance (as written in spec):** G(C*)=K−C*, G'(C*)=−1 (verified −0.99999); G≥max(0,K−S), G≤K; CRR τ=100y 5000 steps within 0.1% (verified −0.042%)

### ME.C06 Perpetual call with constant dollar dividend (Eq. 46)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1 (last; highest risk)
- **Proposed path (spec):** `src/dlab/models/merton1973.py::perpetual_call_constant_dividend`
- **Purpose:** τ=∞ call value when D=d and E>d/r (no early exercise)
- **Inputs:** S,K,r,σ,d
- **Outputs:** price
- **Core equations / algorithm:** W=S−(d/r)[1−((2d/(σ²S))^{2r/σ²}/Γ(2+2r/σ²))·M(2r/σ²,2+2r/σ²,−2d/(σ²S))]. Equivalent: W=S·Q(γ+1,x)−(d/r)·Q(γ,x), x=2d/(σ²S), γ=2r/σ², Q=gammaincc. ODE ½σ²S²W''+(rS−d)W'−rW=0
- **Depends on:** ODE/BVP cross-check harness
- **Existing code:** none
- **Gap:** New function. The spec's hyp1f1 + Kummer route is numerically poor; use the equivalent incomplete-gamma form (verified identical). Price does not depend on K; K is used only for the E>d/r gate
- **Acceptance (as written in spec):** d->0 => W->S; S->0 => W->0; S->∞ => S−d/r; ODE solve agreement ≤1e-4 rel

### ME.C07 Down-and-out call finite τ (Eq. 53-55)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1; MC validation Phase 2
- **Proposed path (spec):** `src/dlab/models/merton1973.py::down_and_out_call`
- **Purpose:** Closed-form knock-out call with exponential barrier B[τ]=bE e^{−ητ}
- **Inputs:** S,K,τ,r,σ,b∈[0,1],η≥0
- **Outputs:** price, flags
- **Core equations / algorithm:** f=[S erfc(h1)−E e^{−rτ}erfc(h2)]/2 −(S/B)^{−δ̄}[B erfc(h3)−(S/B)E e^{−rτ}erfc(h4)]/2; h1,2=−[ln(S/E)+(r±σ²/2)τ]/√(2σ²τ); h3,4=−[2ln(B/E)−ln(S/E)+(r±σ²/2)τ]/√(2σ²τ); δ̄=2(r−η)/σ²
- **Depends on:** barrier MC engine with Brownian-bridge correction
- **Existing code:** none; monte_carlo.py has no barrier payoff
- **Gap:** New function plus a KNOCKED_OUT flag. b=0 must be special-cased: the literal formula gives NaN (log 0), so the spec's 'b=0 bit-for-bit BSM' only holds with a branch. No barrier types beyond this one (no rebates, no up-variants)
- **Acceptance (as written in spec):** MC within 3·SE across (b, moneyness, τ) lattice; S->B+ => 0; τ->0 => max(0,S−K); η=0, τ large -> Eq. 57; f≤vanilla, f≥max(0,S−K)

### ME.C08 Perpetual down-and-out call (Eq. 56-57)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1 (3rd in build order)
- **Proposed path (spec):** `src/dlab/models/merton1973.py`
- **Purpose:** τ=∞, constant barrier bE
- **Inputs:** S,K,r,σ,b
- **Outputs:** price
- **Core equations / algorithm:** f(S)=S−bE·(S/(bE))^{−γ}, γ=2r/σ²
- **Existing code:** none
- **Gap:** New function
- **Acceptance (as written in spec):** concave in S; elasticity>1; f≥max(0,S−E); Eq. 55 at τ=300 matches to ~1e-8 (verified)

### ME.C09 Perpetual callable warrant (Eq. 58-62)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1 (1st in build order)
- **Proposed path (spec):** `src/dlab/models/merton1973.py::callable_warrant_perpetual`
- **Purpose:** Issuer-callable American warrant at call price K_c
- **Inputs:** S,E,call_price K_c
- **Outputs:** F, C_prov, S̄ in diagnostics
- **Core equations / algorithm:** S̄=K_c+E; C_prov=E/(K_c+E)·S (61); F=K_c/(K_c+E)·S (62), valid 0≤S≤S̄
- **Existing code:** none
- **Gap:** New function. The spec omits the S>S̄=K_c+E region: there the issuer calls at once and F=max(K_c,S−E)=S−E, while the formula gives K_c S/(K_c+E) < S−E, which breaks the American lower bound. Name the argument call_price, not K
- **Acceptance (as written in spec):** F+C=S; K_c->∞ => F->S; F(100,E=50,K_c=50)=50 (boundary point)

### ME.C10 Exercise router (Theorem 2; Eqs. 11-13)

- **Status / kind:** `conflicts_with_existing` · project_extension · spec priority: Phase 1 (Th2 + Eq. 13); Phase 3 (Eq. 12 discrete)
- **Proposed path (spec):** `src/dlab/exercise/router.py`
- **Purpose:** Route American calls to European closed form when no-early-exercise holds; otherwise to a numerical engine
- **Inputs:** Option(style,right,K,T), dividend spec (none\|q\|schedule\|const d), curve
- **Outputs:** {EUROPEAN_EXACT\|NUMERICAL_REQUIRED, reason}
- **Core equations / algorithm:** Th2: F=f if no payouts and P<1; Eq. 11: E_{j+1}/E_j > P(τ_{j+1}−τ_j); Eq. 12: E > Σ d(t)P(τ−t)/[1−P(τ)]; Eq. 13: E > d/r
- **Depends on:** American numerical engine (CRR/FDM, existing), discrete dividend schedule data model, DiscountCurve
- **Existing code:** approximations.py:10-11,47,124 hard-wire 'b>=r => American call = European' with no r>0 gate; api.py:22,41-45 raises for American + black_scholes even when Th. 2 applies; tests test_models_and_statarb.py:42-50,79 encode the shortcut
- **Gap:** New pure router (enum + reason). Existing BAW/BjS shortcut is wrong for r<0,q=0 (verified: S=150,K=100,T=2,r=−5%: BAW=42.07 vs CRR American=50.00). Eq. 12 must be evaluated just before each ex-date with remaining dividends; the valuation date alone misroutes. With a curve, the gate is P(t,T)<1 ∀t, not P(0,τ)<1. api.price needs integration. No discrete-dividend schedule exists anywhere
- **Acceptance (as written in spec):** wherever EUROPEAN_EXACT, CRR American == European (same lattice) on ≥100 random cases; r≤0 never EUROPEAN_EXACT for calls

### ME.C11 FreeBoundaryConditions contract + boundary output (44a/44b/45)

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 1 (freeze fields early)
- **Proposed path (spec):** `src/dlab/exercise/router.py`
- **Purpose:** Value-matching / smooth-pasting spec consumed by the FDM/PSOR/LSM American engines; exercise boundary as a risk field
- **Inputs:** payoff, right
- **Outputs:** dataclass fields
- **Core equations / algorithm:** W(C[τ])=C[τ]−E; W1(C[τ])=1; W=max over C[·] f(S,τ;E,C)
- **Depends on:** American numerical engine
- **Existing code:** finite_difference.py:18-19,132-133 projection V=max(V,payoff); binomial.py:58-60 exercise check; approximations.py:214 returns diagnostics['exercise_boundary']
- **Gap:** No dataclass. FDM and binomial do not report the boundary C[τ] or the distance to it. PSOR is still a Phase-4 roadmap item
- **Acceptance (as written in spec):** fields frozen before the FDM/PSOR work

### ME.C12 Rational-bounds chain battery check_chain (B1-B21)

- **Status / kind:** `partial` · paper_replication · spec priority: Phase 1 core (B1,B3,B6,B7,B10,B11,B16 European); Phase 2 American weak forms; Phase 3 bid/ask chain
- **Proposed path (spec):** `src/dlab/diagnostics/rational_bounds.py`
- **Purpose:** Distribution-free checks on model or market chains
- **Inputs:** S, strikes, taus, call/put marks, discount curve, style, tol, bid/ask
- **Outputs:** BoundsReport
- **Core equations / algorithm:** B3 f≥max(0,S−E P); B6 ΔF/ΔE≤0; B10 F(λE1+(1−λ)E2)≤λF1+(1−λ)F2; B11 −P≤∂f/∂E≤0 (Amer −1); B16 g=f−S+EP, f−S+EP'≤g≤f−S+EP; American F−S+EP≤G≤F−S+E; B17 g≤EP
- **Depends on:** DiscountCurve, chain snapshot data model
- **Existing code:** diagnostics.py:12-67 rational_bounds_report(K,call,put,S,T,r,q,tol). Existing checks: call LB max(0,Se^{-qT}−Ke^{-rT}) [B3] 40-41; call UB ≤Se^{-qT} [B7, Euro] 42; dC/dK≤0 [B6] 44-45; dC/dK≥−e^{-rT} [B11] 46; np.diff(C,2)≥0 [B10] 48-49; put LB 52-53; put UB ≤Ke^{-rT} [B17 Cor1] 54; put monotone/slope 56-58; put convex 60; parity \|C−P−(Se^{-qT}−Ke^{-rT})\|≤max(tol,1e-6 S) [B16] 64-65
- **Gap:** Path conflict: the spec wants a diagnostics/ package, but diagnostics.py is already a module imported by tests:8, __init__.py:7 and SPEC_DEFINED_OUTCOME_STRUCTURES; convert it to a package that re-exports rational_bounds_report. BUG: the B10 convexity check uses np.diff(C,2), so it flags arbitrage-free chains with unequal strikes (verified on K=[80,81,100,101,130]). Use slope differences (λ-form). Missing checks: B1 expiry payoff and F≥0 as an explicit check; B2 American F≥max(0,S−K); B4 maturity monotonicity (American, multi-expiry); B5 F≥f, G≥g; B7 F(0)=0; B9 τ→∞→S; American weak slope −1≤ΔF/ΔE; B16 inequalities (15)-(16) with a P' funding curve; B16 American bracket (19)-(20); B17 Cor2; B18 strict American-put premium; B19; multi-expiry input; curve P(τ) input; style flags. No American awareness: the UB checks Se^{-qT} and Ke^{-rT} will false-flag American marks. S/T default NaN gives spurious failures. The parity tolerance floor 1e-6·S is inconsistent with other checks
- **Acceptance (as written in spec):** one hand-built violating chain per check_id detected; BSM chains: zero findings at machine tol; unequal-spacing BSM chain passes

### ME.C13 BoundsReport + tolerance/severity policy

- **Status / kind:** `missing` · heuristic · spec priority: Phase 1 (dataclass); Phase 3 bid/ask
- **Proposed path (spec):** `src/dlab/diagnostics/rational_bounds.py`
- **Purpose:** Structured, JSON-serializable findings {check_id, indices, magnitude, tol_used, severity}
- **Inputs:** findings
- **Outputs:** dict/JSON
- **Core equations / algorithm:** tol=max(abs_floor(1e-8 model \| cents market), half_spread); severity ERROR if viol>10·tol
- **Existing code:** diagnostics.py:67 returns {'passed','violations':[names],'checks_run'}
- **Gap:** Dataclass; per-finding indices and magnitude; tol=max(abs_floor, half_spread); ERROR if >10×tol else WARNING. No MC stderr-aware band, which §9.3 requires
- **Acceptance (as written in spec):** round-trip to JSON; backward-compat wrapper for rational_bounds_report

### ME.C14 check_model: comparative statics + model-conditional checks

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2 (hypothesis ≥1e4 draws)
- **Proposed path (spec):** `src/dlab/diagnostics/rational_bounds.py::check_model`
- **Purpose:** Evaluate pricers on structured grids: B4, B6, B10, B11, B12/B12', B13, B20 (dV/dr≥0, Th14), B21 (vega≥0, Th15), B9 asymptote
- **Inputs:** pricer callable, grid
- **Outputs:** BoundsReport
- **Core equations / algorithm:** F(kS,kE)=kF; ∂²F/∂S²≥0 (D.I.S.P.); ∂F/∂P≤0; ∂F/∂σ²≥0
- **Depends on:** property-based testing (hypothesis, not installed)
- **Existing code:** only BS checked via tests test_models_and_statarb.py:278-288; core-concepts.md:113-117 claims items 5-7 (no-early-exercise, homogeneity, vega/rho ≥0) are implemented, but they are not
- **Gap:** Grid runner with relative bumps, a D.I.S.P. opt-in flag for B12'/B13, MC SE bands, and a run against BS, CRR, LR, MC, FDM, BAW, BjS, Heston, Merton-JD
- **Acceptance (as written in spec):** zero ERROR findings on all existing pricers

### ME.C15 Portfolio sub-additivity B15 (Th. 7)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3+
- **Proposed path (spec):** `src/dlab/diagnostics/rational_bounds.py`
- **Purpose:** Option on portfolio ≤ portfolio of options; index vs components
- **Inputs:** index and component chains, weights
- **Outputs:** findings
- **Core equations / algorithm:** F(ΣλiSi; E) ≤ Σλi F(Si; E)
- **Depends on:** exposure aggregation, chain snapshot data model
- **Existing code:** none
- **Gap:** Optional multi-asset diagnostic

### ME.C16 Barrier MC validation harness

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/tests (harness) or models/monte_carlo.py extension`
- **Purpose:** Independent oracle for Eq. 55
- **Inputs:** S,K,τ,r,σ,b,η,n_paths≥1e6,seed
- **Outputs:** price, SE
- **Core equations / algorithm:** P(cross \| endpoints) = exp(−2(x0−lnB0)(x1−lnB1)/(σ²Δt))
- **Depends on:** seeded MC engine (existing)
- **Existing code:** monte_carlo.py:8-17 European + Asian only, seeded Generator
- **Gap:** Knock-out payoff with Brownian-bridge crossing probability exp(−2 a0 a1/(σ²dt)) and a time-varying barrier. A prototype run here agreed with Eq. 55 within \|z\|<0.9 at 4e5 paths
- **Acceptance (as written in spec):** within 3·SE across lattice

### ME.C17 Eq. 46 independent ODE cross-check

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/tests/test_merton1973_closed_forms.py`
- **Purpose:** Mandatory gate against transcription error
- **Inputs:** r,σ,d grid
- **Outputs:** rel error
- **Core equations / algorithm:** ½σ²S²W''+(rS−d)W'−rW=0
- **Depends on:** ODE/BVP solver harness
- **Existing code:** none
- **Gap:** BVP solve on a log-grid (scipy.integrate.solve_bvp) with W(0)=0 and W~S−d/r. Verified here: the formula's ODE residual is ~1e-7 (FD noise)
- **Acceptance (as written in spec):** ≤1e-4 relative

### ME.C18 Long-maturity convergence tests to perpetuals

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/tests`
- **Purpose:** CRR/FDM American put at τ≈100y -> Eq. 52
- **Inputs:** S,K,r,σ,T,steps
- **Outputs:** rel error
- **Depends on:** American numerical engine (existing)
- **Existing code:** binomial.py:102-170 (American, scalar CRR, any steps); finite_difference.py:31-161
- **Gap:** Tests only. Engines exist, so no xfail is needed. The FDM domain at T=100 is ±15 in log space with 401 nodes (dx≈0.075), which is coarse
- **Acceptance (as written in spec):** T=100y,5000 steps ≤0.1% (verified 0.042%); T=50y does NOT meet 0.1% (0.42%)

### ME.C19 Discrete dividend schedule + escrowed-dividend lattice

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/core (dividend spec), models/binomial.py`
- **Purpose:** Needed for Eq. 12 router validation and the Phase-3 discrete router
- **Inputs:** {t_i, d_i}
- **Core equations / algorithm:** S̃=S−PV(D)
- **Depends on:** dividend data source (§7.3-3)
- **Existing code:** binomial.py and Market support continuous q only
- **Gap:** Dividend schedule data model and binomial escrowed-dividend mode
- **Acceptance (as written in spec):** router validated vs escrowed binomial

### ME.C20 Figures 1-4 reproduction

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `docs/figures/merton1973/ (folder does not exist)`
- **Purpose:** Schematic replication: bounds and maturity (F1), Eq. 46 (F2), American put tangency (F3), perpetual DO (F4)
- **Inputs:** E=100,r=.05,σ=.3,τ∈{.25,1,5}; d=3; b=0.7
- **Outputs:** PNG
- **Depends on:** plotting layer
- **Existing code:** no plotting code; matplotlib 3.9.2 installed
- **Gap:** Plot scripts outside the library. F1 S-range [0,2.5E] hits S=0, where bs.price raises. F3 finite-τ curves can use the existing CRR/FDM
- **Acceptance (as written in spec):** qualitative features: bounds, tangency, concavity, asymptotes

### ME.C21 BoundsReport JSON/HTML for the Flask layer

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 4
- **Proposed path (spec):** `application layer`
- **Purpose:** Expose diagnostics to the app layer
- **Inputs:** BoundsReport
- **Outputs:** JSON/HTML
- **Depends on:** chain snapshot data model
- **Existing code:** no Flask/SQL in repo
- **Gap:** Out of library scope
- **Acceptance (as written in spec):** sample chain renders end-to-end

### ME open questions recorded by the spec

- [low] DESIGN.md sign-off (package name, Python floor, Phase-1 scope, Greeks eager vs opt-in) — *spec default:* treated as unresolved/PROPOSED
- [high] Day-count convention for τ (ACT/365F vs ACT/365.25 vs business time) — *spec default:* none; state per-docstring (note SPEC_black_scholes_1973 assumes ACT/365F)
- [high] Dividend modeling policy + data source (continuous yield vs discrete forecasts) — *spec default:* continuous yield for indices, discrete schedules for single names; no strike-reduction adjustment
- [medium] Volatility source feeding T_eff (implied, historical, GARCH-projected) — *spec default:* seam built either way
- [high] Negative/zero-rate support: price correctly vs only refuse Th-2 shortcut — *spec default:* conservative gate: r≤0 never EUROPEAN_EXACT
- [medium] Parity funding basis: second funding curve P' vs absorb into tolerance — *spec default:* pending; optional funding-curve parity in Phase 3
- [low] American engine ordering (CRR vs FDM first) for router/convergence tests — *spec default:* xfail if engine absent (moot: both exist)
- [medium] Barrier scope: test oracle only vs production; rebates/up-variants — *spec default:* down-and-out call only, no rebates
- [low] Exact bracket nesting of Eq. 46 vs PDF p.172 — *spec default:* mandatory ODE check (math verified here; gammaincc form recommended)
- [medium] Tolerance/severity policy for market data — *spec default:* tol=max(abs_floor, half_spread); abs_floor 1e-8 model / cents market; ERROR if >10×tol
- [high] Greek conventions under curve/T_eff inputs (vega vs σ or T_eff; rho as parallel zero shift; theta with curve roll) — *spec default:* not addressed
- [medium] Where DiscountCurve lives (core/curves.py here vs rates/curves.py in SPEC_heston_pq_box_rates) and diagnostics module->package migration — *spec default:* core/curves.py; diagnostics/rational_bounds.py
- [low] Callable warrant for S>S̄ and perpetual put generalization to q>0 — *spec default:* not addressed
- [medium] Measure labelling when P-measure (GARCH) variance feeds Q pricing via T_eff — *spec default:* called a 'P->Q seam'; no VRP adjustment

**ME Data requirements:**

- None required for implementation or validation: closed forms, MC, ODE and lattice oracles are all synthetic
- Optional/blocked: live option-chain snapshots with bid/ask from the desk SQL store (not in repo)
- Discount curves (Treasury/OIS/SOFR/box) for curve nodes (not in repo)
- Discrete dividend forecasts per single name (not in repo; §7.3-3)
- Desk day-count conventions (§7.3-2)
- Paper has no numerical tables; figures are schematic, so our own parameter sets suffice

**ME Packages:**

- numpy (>=1.26 floor: use np.trapz or scipy.integrate.trapezoid, not np.trapezoid)
- scipy: special.erfc, special.hyp1f1, special.gammaincc (recommended for Eq. 46), special.gammaln, integrate.quad, integrate.solve_bvp
- pytest
- hypothesis (optional; NOT installed)
- matplotlib 3.9.2 (docs/figures only; installed)
- mpmath (optional high-precision reference; installed 1.3.0 but not a declared dependency)

**ME Figures:**

- Fig 1 (p.150): BS F(S,τ) for τ∈{0.25,1,5} with S line and floors max(0,S−EP), max(0,S−E); E=100,r=.05,σ=.3, S∈[0,2.5E]. Avoid S=0 with existing BS
- Fig 2 (p.172): Eq. 46 perpetual dividend call with asymptote S−d/r and S−E; E=100,r=.05,σ=.3,d=3 (d/r=60<E), S∈(0,4E]
- Fig 3 (p.174): American put curves tangent to E−S; perpetual from Eq. 52 exact; finite-τ curves from the existing CRR/FDM (replicable now)
- Fig 4 (p.176): perpetual DO Eq. 57 vs S and S−E; E=100,b=0.7,r=.05,σ=.3, S∈[bE,4E]

**ME Strategy / backtest risks:**

- Not a trading strategy; the risks are in running the bounds on market data
- American-style listed equity marks will false-flag European checks (existing UB Se^{-qT}, Ke^{-rT}, parity). The spec addresses this via style-aware weak forms (§6.2, §10.3-5); the existing code is European-only
- Discrete dividends: B3/Th1 assumes no payouts; dividend-paying names need PV(div) adjustments. Only partly addressed (carry factor)
- Non-synchronous quotes and stale spot across strikes/expiries: not addressed; the half-spread tolerance only partly covers it
- Funding basis/borrow cost (P' vs P, hard-to-borrow implied q): open question §7.3-6
- Wide or zero-bid markets and settlement/exercise-style mismatches (index European vs equity American): not addressed
- MC barrier validation discrete-monitoring bias: addressed (Brownian bridge or fine grid)
- Router misrouting risk: Eq. 12 on the valuation date only and negative forwards on a curve are not addressed (see M8, M11)
- No look-ahead or survivorship issues (no backtest); feeding P-measure GARCH variance into T_eff mislabels a P price as a Q quote

**ME Conventions:**

- τ in years; day count unresolved (§7.3-2); existing code uses a bare float T with no day count
- Continuous compounding; flat P(τ)=e^{−rτ}; curve P(τ) preferred; funding curve P'(τ)≤P(τ) for the borrow leg
- Carry: spec carry_factor=e^{−qτ}; existing uses q (b=r−q) as a positional 6th arg
- Strike: paper E, library K; callable warrant call-back price must be named call_price (clash with K)
- Theta: existing contract is raw calculus dV/dt (calendar), result.py:3-8; spec silent on sign
- Vega: existing dV/dσ raw (no per-point scaling); undefined under total-variance input
- Rho: existing dV/dr raw; undefined under curve input
- Greeks opt-in via greeks=False flag (DESIGN decision 4); the spec assumes this is still open
- Measure: all Part-II closed forms are Q (preference-free, α and μ drop out); bounds are distribution-free; GARCH variance input would be P
- Symbols overloaded: γ (2r/σ², hedge γ_h, γ_c), δ (bond vol, δ̄ barrier exponent, δ_s=2d/σ²), ρ (correlation, ρ_d yield)
- Relative bumps for finite-difference comparative statics; central differences
- No pandas in models/; numpy+scipy only in the library; matplotlib only in docs tooling

**ME Validation targets:**

- BSM 100/100/5%/20%/1y call = 10.4506 (verified 10.450584)
- Eq38<->Eq21 reduction ≤1e-12; parity residual <1e-10
- Perpetual put S=K=100,r=5%,σ=30%: γ=1.111111, C*=52.631579, G=23.214679; slope −1 at C*
- CRR American put T=100y, 5000 steps: 23.204934 (−0.042% vs perpetual)
- Eq. 46 E=100,r=.05,σ=.3,d=3: W(100)=53.73210, W(30)=3.608504, W(200)=147.09647 (gammaincc == hyp1f1)
- Eq. 55 vs MC (S=K=100,τ=1,r=.05,σ=.3,b=.8): η=0 -> 13.2449; η=0.1 -> 13.8668
- Perpetual DO (r=.05,σ=.3,b=.7,E=100): f(100)=52.903921
- Callable warrant F(100,E=50,K_c=50)=50
- Router: EUROPEAN_EXACT cases match CRR American==European on the same lattice (existing test pattern, \|diff\|<1e-12)
- Rational bounds: BSM chains incl. unequal strike spacing -> zero findings; one injected violation per check_id detected
- Eq. 46 vs BVP solve ≤1e-4 rel; DO vs MC within 3·SE; ≥1e4 hypothesis draws with zero counterexamples

## MS — Derivatives-Lab master spec

Spec: `specs/SPEC_DERIVATIVES_LAB.md` · Plan phase(s): P1, P7, deferred

This is the master handoff spec (v1.0, dated 2026-11-22) for the dlab library. It covers seven pricing families under one PricingResult contract (BSM/Black-76, CRR, MC, FDM, BAW/BjS, Heston/SABR, Merton), plus volatility analytics (IV, SABR, IV-space calibration, ARCH/GARCH P-pipeline), stat-arb estimators (eigenportfolios, cointegration/OU s-scores, hedge-ratio ladder) and an exposure engine (dollar Greeks, vanna/volga, spot×vol scenario matrix, later SQL+Flask). It is written as if nothing exists yet, but Phase 1 already ships most of its Phase 1-2 pricing scope and some Phase 3 items: FDM, Merton, Heston CF+MC, Leisen-Reimer, BjS-1993 and the hedge-ratio ladder. Still missing entirely: SABR, the calibration harness, econometrics/GARCH, eigenportfolios, s-scores, exposures/persistence, LSM, QE, Bates, BjS-2002 and the delta-hedge control variate. The spec is stale on resolved decisions: DESIGN.md approved dlab, py3.11, all families in Phase 1, and opt-in Greeks (greeks=False). It also cites renamed doc paths, and its phase numbering conflicts with ROADMAP.md. Numeric checks surfaced several problems. The Heston Table-1 golden values are misread: 7.10%/7.04% are sd(ln S_T), not annualized IVs, and $2.83/$2.81 are BS prices at matched variance, not Heston prices. The claim that long-T Heston converges to BS(θ*) is false when ξ>0. The Merton truncation cap uses λT instead of λ'T. The repo itself has a σ→0 delta bug, missing BS input validation, a BAW with no Brent fallback (fails on 7% of a stress grid), and a biased MC gamma.

### MS.C01 core.instruments (Option, Position)

- **Status / kind:** `implemented` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/core/instruments.py`
- **Purpose:** Instrument and holding definitions
- **Existing code:** src/dlab/core/instruments.py:13-38 (right/strike/expiry/style/multiplier=100; Position(quantity, instrument=None means shares))
- **Gap:** expiry is scalar float only (no array T); no model-dispatch metadata on Position; spec field names (K,T) differ from code (strike, expiry)

### MS.C02 core.market (Market, from_cost_of_carry, ScenarioGrid)

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/core/market.py`
- **Purpose:** Spot/rate/carry/vol state plus scenario grids
- **Core equations / algorithm:** b = r - q; stock b=r, index b=r-q, futures b=0 (q=r), FX b=r-r_f
- **Existing code:** src/dlab/core/market.py:9-34 (Market(spot,rate,div_yield,sigma), carry property b=r-q; scenario_grid function, defaults ±10% spot × ±10 vol pts)
- **Gap:** no from_cost_of_carry(b) constructor; no forward/F input for Black-76; ScenarioGrid is a function, not a class; no surface/vol-model slot

### MS.C03 core.result (GreekVector incl. vanna/volga, PricingResult)

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/core/result.py`
- **Purpose:** Uniform result schema
- **Existing code:** src/dlab/core/result.py:23-41 (delta..rho + extras dict; price/greeks/stderr/diagnostics)
- **Gap:** spec puts vanna and volga on GreekVector; code holds them only in an extras dict. Also, 'vanna/volga' is ambiguous between the Hagan SABR sensitivities (∂/∂ρ, ∂/∂ν) and the BS cross-derivatives

### MS.C04 Single pricing contract / dispatcher

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/api.py (spec: per-model price())`
- **Purpose:** price(option, mkt, *, model_params, greeks, rng) -> PricingResult
- **Existing code:** src/dlab/api.py:25-67 (model=str, greeks=False, **params; MC uses seed= not rng=); DESIGN.md:3 approved opt-in greeks
- **Gap:** spec signature shows greeks=True and an rng kwarg. Existing: greeks=False (approved) and seed=. Every model except BS vectorizes over K only (scalar S, T, σ), so spot×vol scenario grids would need per-point loops. No sabr/bjs2002/lsm routes

### MS.C05 Generalized BSM + Black-76 + analytic Greeks + edge cases

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/black_scholes.py`
- **Purpose:** Reference pricer; inner loop for BAW/Merton/IV/scenarios
- **Core equations / algorithm:** d1=[ln(S/K)+(r-q+σ²/2)T]/(σ√T); C=Se^{-qT}N(d1)-Ke^{-rT}N(d2); Black-76: q=r,S=F; theta_call=-Se^{-qT}φσ/(2√T)-rKe^{-rT}N(d2)+qSe^{-qT}N(d1); parity C-P=Se^{-qT}-Ke^{-rT}
- **Existing code:** src/dlab/models/black_scholes.py:37-101 (broadcast, analytic 1st-order Greeks, theta=dV/dt, degenerate T/σ branches; only S>0 validated at :52)
- **Gap:** (1) No Black-76 helper; the only route is the q=r convention. (2) No ValueError for K≤0 (returns NaN), T<0 (returns 0) or σ<0 (priced as degenerate). (3) σ→0 delta bug: delta_dead (:81,:90) uses spot S vs K, not forward moneyness. Example: S=100, K=103, T=1, r=.05, q=.02, σ=0 gives price 0.0432 but delta 0 (should be e^{-qT}=0.980). (4) Gamma at T=0, S=K returns 0, not the documented inf/cap. (5) Docstrings lack a per-Greek units statement
- **Acceptance (as written in spec):** parity <1e-10; Greeks vs central bumps rel 1e-5; theta<0 long ATM; ValueError on invalid inputs; T=0/σ=0 branches explicit

### MS.C06 CRR binomial (Eu/Am, tree Greeks, n/n+1 smoothing)

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/binomial.py`
- **Purpose:** Lattice pricer and American reference
- **Core equations / algorithm:** u=e^{σ√Δt}, d=1/u, p=(e^{(r-q)Δt}-d)/(u-d); V=max(intrinsic, e^{-rΔt}[pV_up+(1-p)V_dn])
- **Existing code:** src/dlab/models/binomial.py:28-170 (no-arb assert :42, single-array rollback, American max, tree Δ/Γ/Θ :86-99, bump vega/rho)
- **Gap:** no n/(n+1) averaging smoother (default steps=501); no log-space terminal-sum European path; steps<2 with greeks=True raises TypeError (keep2 None); no n≥3 guard

### MS.C07 Leisen-Reimer tree

- **Status / kind:** `implemented` · established_method · spec priority: Phase 3 (spec) / done Phase 1 (repo)
- **Purpose:** Smooth-convergence lattice
- **Existing code:** src/dlab/models/binomial.py:22-83; test_pricing_core.py:35
- **Gap:** spec lists it as Phase 3 with source still needed, but it is already shipped and tested

### MS.C08 MC exact GBM + antithetic pair-SE

- **Status / kind:** `implemented` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/monte_carlo.py`
- **Purpose:** European MC with error bars
- **Core equations / algorithm:** S_T=S exp[(r-q-σ²/2)T+σ√T Z]; SE_anti=sd(Y_i)/√(M/2), Y_i=½[f(Z)+f(-Z)]
- **Existing code:** src/dlab/models/monte_carlo.py:47-127 (exact terminal, pair-averages SE :69-78, seed/Generator :28)
- **Gap:** no batching (spec default 2^20/batch) or Welford accumulation; kwarg is seed= not rng=

### MS.C09 MC delta-hedge (Clewlow-Strickland) and gamma control variates

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/monte_carlo.py`
- **Purpose:** Variance reduction via hedge P&L
- **Core equations / algorithm:** cv=Σ_i Δ^{BS}(t_i,S_i)[S_{i+1}-S_i e^{(r-q)Δt}] e^{r(T-t_{i+1})}; estimator e^{-rT}(payoff - β·cv), β≈1
- **Existing code:** src/dlab/models/monte_carlo.py:90-101 uses discounted-terminal-spot CV with in-sample regression β instead
- **Gap:** implement path-based Δ-CV and Γ-CV, for both calls and puts; fix the discounting units (see math claim); add the SE ladder (plain/anti/ΔCV/Δ+ΓCV/combined)

### MS.C10 MC PathEngine (exact/log-Euler, batching)

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/monte_carlo.py`
- **Purpose:** Shared path generator for Asians, Merton, Heston
- **Existing code:** src/dlab/models/monte_carlo.py:134-143 gbm_paths()
- **Gap:** no PathEngine class or batching; Merton and Heston have their own simulators (merton.py:142, heston.py:151)

### MS.C11 Asian options (arithmetic MC+CV, geometric closed form)

- **Status / kind:** `implemented` · established_method · spec priority: Phase 1
- **Purpose:** Path-dependent pricing
- **Core equations / algorithm:** σ_G²=σ²(N+1)(2N+1)/(6N²); μ_G=(r-q-σ²/2)(N+1)/(2N)+σ_G²/2
- **Existing code:** src/dlab/models/monte_carlo.py:146-218
- **Gap:** none material. The spec's (μ_G, σ_G) parameterization matches the code: 7.43181 vs MC 7.4132±0.0118

### MS.C12 MC numerical Greeks

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Purpose:** Greeks for stochastic pricers
- **Existing code:** src/dlab/models/monte_carlo.py:105-124 (pathwise Δ/vega; CRN-bump Γ with hS=1e-4·S)
- **Gap:** MC gamma is biased and noisy with a 1e-4·S bump on a kinked payoff: 0.01149 vs BS 0.01518 at 200k paths. Needs a larger bump or an LR/pathwise-LR estimator

### MS.C13 FDM θ-scheme (explicit/implicit/CN), Rannacher, American projection, grid Greeks

- **Status / kind:** `partial` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/models/finite_difference.py`
- **Purpose:** PDE pricer
- **Core equations / algorithm:** V_t+νV_x+½σ²V_xx-rV=0, ν=r-q-σ²/2; L=cσ√T (c=5)
- **Existing code:** src/dlab/models/finite_difference.py:31-161 (log-space, vol-aware half-width :63, banded multi-RHS, Rannacher 2 steps :112, projection :132, grid Δ/Γ/Θ :141-150)
- **Gap:** Dirichlet asymptotic BCs (:89-99) instead of the spec's linearity BC. Explicit-scheme stability only stored as a diagnostic (:72-77), not enforced by choosing Nt. Strike not on a node (spot is). PSOR absent

### MS.C14 PSOR (LCP American FDM)

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Purpose:** True American free-boundary solve
- **Gap:** not implemented; ROADMAP lists it in Phase 4

### MS.C15 Barone-Adesi-Whaley

- **Status / kind:** `partial` · paper_replication · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/approximations.py`
- **Purpose:** Fast American approximation
- **Core equations / algorithm:** M=2r/σ², N_b=2b/σ², K(T)=1-e^{-rT}; q2=½[-(N_b-1)+√((N_b-1)²+4M/K)]; b_i=e^{(b-r)T}N(d1)(1-1/q2)+[1-e^{(b-r)T}φ(d1)/(σ√T)]/q2; S_{i+1}=(K+RHS-b_iS_i)/(1-b_i)
- **Existing code:** src/dlab/models/approximations.py:46-102 (PDF slope fixed :63-65/:92-94; b≥r shortcut :47; r≈0 put guard :77)
- **Gap:** No Brent fallback and no convergence flag/iteration count in diagnostics. Stress test: 127/1728 grid points (σ∈{.03,.1,.25}, extreme q, T up to 10y) raise ValueError when Newton drives S* negative. Elementwise scalar loop

### MS.C16 Bjerksund-Stensland 1993 (flat boundary)

- **Status / kind:** `implemented` · paper_replication · spec priority: n/a (repo extra)
- **Purpose:** Closed-form American lower bound
- **Existing code:** src/dlab/models/approximations.py:113-150; dispatched as model='bjs' (api.py:59)
- **Gap:** not mentioned in the spec, which assumes BjS-2002. Also fails (NaN or raise) in σ=0.03 corners

### MS.C17 Bjerksund-Stensland 2002

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/models/approximations.py::bjs2002_price`
- **Purpose:** Two-step-boundary approximation
- **Gap:** blocked on primary-source transcription (spec §7-2, DESIGN.md:4)

### MS.C18 Merton jump-diffusion (series, converters, simulator)

- **Status / kind:** `implemented` · paper_replication · spec priority: Phase 2
- **Purpose:** Jump smile model
- **Core equations / algorithm:** λ'=λm, m=e^{μ_J+δ²/2}; w_k=w_{k-1}λ'T/k; σ_k=√(σ²+kδ²/T); r_k=r-λ(m-1)+k ln m/T
- **Existing code:** src/dlab/models/merton.py:35-139 (recursive weights :45, mass-adaptive truncation, cap 400; m_from_mu_j/mu_j_from_m :35-42), price_mc exact terminal :142-182
- **Gap:** truncation cap is a fixed 400, not the spec formula, and there is no price-contribution stop criterion. Converter names differ from the spec's jump_mean_multiplier. The simulator is exact-terminal rather than per-step via PathEngine (fine for Europeans)

### MS.C19 Heston CF (trap-free) + Gauss-Legendre + full-truncation MC

- **Status / kind:** `implemented` · paper_replication · spec priority: Phase 2
- **Purpose:** SV pricer and MC cross-check
- **Core equations / algorithm:** rotated: C=(r-q)iφτ+(a/ξ²)[(b-ρξiφ-d)τ-2ln((1-g̃e^{-dτ})/(1-g̃))], D=((b-ρξiφ-d)/ξ²)(1-e^{-dτ})/(1-g̃e^{-dτ}); P_j=½+(1/π)∫Re[e^{-iφlnK}f_j/(iφ)]dφ
- **Existing code:** src/dlab/models/heston.py:44-72 (trap-free single CF, P1 via cf(u-i)/cf(-i), CF cached across K), :75-148 price + Greeks extras, :151-200 MC using v_t^+
- **Gap:** Feller is only a diagnostic (:109-112), not warnings.warn. 160 nodes on (0,200] versus the spec's 128; no adaptive-quad reference. At T=1/365 the default quadrature errs by 1.6e-2 (u_max=2000 brings it to 2e-10), which is unsafe for 0DTE. Correlation convention Z_v=ρZ_s+… differs from the spec's Z_s=ρZ_v+… (both valid)

### MS.C20 Andersen QE Heston scheme

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Purpose:** Low-bias CIR simulation
- **Gap:** needs the Andersen (2008) source

### MS.C21 Bates (Heston × Merton jump CF)

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Purpose:** SVJ capstone
- **Gap:** not implemented; acceptance: reduces to Heston at λ=0 and to Merton at ξ→0, v0=θ=σ²

### MS.C22 Kou double-exponential jumps

- **Status / kind:** `missing` · established_method · spec priority: not in spec
- **Purpose:** Alternative jump model
- **Gap:** ROADMAP Phase 2 lists it, but this spec has no deliverable for it (only cites Kou 2002 as unreviewed)

### MS.C23 LSM American MC

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Purpose:** American via regression
- **Gap:** Longstaff-Schwartz with polynomial basis, regression on ITM paths only

### MS.C24 Discrete dividends (escrowed)

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Purpose:** Real equity dividends

### MS.C25 Implied vol solver

- **Status / kind:** `partial` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/vol/implied.py`
- **Purpose:** Price→σ inversion
- **Existing code:** src/dlab/vol/implied.py:17-53 (Brent per element, bracket 1e-8..5 expanding to 10, NaN on no-arb violation)
- **Gap:** S/T/r/q must be scalars (array S raises TypeError). Returns NaN where the spec wants a named error. brentq ValueError swallowed silently (:51-52), which is the bug-#2 pattern. Per-element Python loop is too slow for an IV-space calibration inner loop. Bracket differs from the spec's [1e-4, 5]

### MS.C26 SABR (hagan_vol, ATM limit, alpha_from_atm, fit_smile, density_check, delta enum, Hagan risks)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/vol/sabr.py`
- **Purpose:** Per-expiry smile model
- **Core equations / algorithm:** σ_B=α/[(fK)^{(1-β)/2}(1+(1-β)²L²/24+(1-β)⁴L⁴/1920)]·z/x(z)·{1+[(1-β)²α²/(24(fK)^{1-β})+ρβνα/(4(fK)^{(1-β)/2})+(2-3ρ²)ν²/24]T}; z=(ν/α)(fK)^{(1-β)/2}L; x=ln[(√(1-2ρz+z²)+z-ρ)/(1-ρ)]
- **Depends on:** implied vol solver, Black-76, Breeden-Litzenberger density (exists in measures.py)
- **Gap:** whole module missing. Formula verified independently: ν→0, β=1 gives σ_B=α; ATM continuous; the cubic's smallest positive root recovers α

### MS.C27 Shifted SABR

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Purpose:** Near-zero/negative forwards

### MS.C28 Calibration harness

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/calibration/least_squares.py`
- **Purpose:** Bounded IV-space, vega-weighted, multi-expiry LS with multistart and warm start
- **Core equations / algorithm:** min_θ Σ w_i[IV_model(K_i,T_i;θ)-IV_mkt,i]², w_i=vega or 1; L-BFGS-B/SLSQP
- **Depends on:** implied vol solver (vectorized), Merton, Heston, chain snapshot data model
- **Gap:** CalibrationProblem/CalibrationResult, LHS multistart (5), warm start, per-quote residuals. Round-trip tests for Merton/Heston plus a bug-#15 pathology test

### MS.C29 Econometrics diagnostics (ADF, KPSS, Ljung-Box, ARCH-LM)

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/econometrics/diagnostics.py`
- **Purpose:** Shared time-series tests
- **Existing code:** only EG-ADF inside src/dlab/statarb/hedge_ratios.py:74-99
- **Gap:** tidy result objects; spec assumes statsmodels, which conflicts with the numpy+scipy-only policy. Name collides with the existing top-level dlab/diagnostics.py (rational bounds)

### MS.C30 GARCH pipeline (BIC spec search, GJR/EGARCH/t, forecast, QLIKE, DM)

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/econometrics/garch.py`
- **Purpose:** P-measure vol forecasting
- **Core equations / algorithm:** σ_t²=ω+Σα_iε²_{t-i}+Σβ_jσ²_{t-j}; σ̄²=ω/(1-α-β); QLIKE=RV/σ̂²-ln(RV/σ̂²)-1; returns ×100
- **Gap:** whole module missing. Spec proposes the arch package; fallback is hand-rolled MLE

### MS.C31 Eigenportfolios (corr-PCA, k selection, alignment)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/statarb/factors.py`
- **Purpose:** Stat-arb factor decomposition
- **Gap:** PCA via SVD on standardized returns; MP or variance-explained k; sign/order alignment across windows. Avellaneda-Lee normalization unverified

### MS.C32 Cointegration gate + OU s-score

- **Status / kind:** `partial` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/statarb/cointegration.py`
- **Purpose:** Pair/residual mean-reversion signals
- **Core equations / algorithm:** X_{t+1}=a+bX_t+ζ; κ=-ln b/Δt; m=a/(1-b); σ_eq=√(Var ζ/(1-b²)); s=(X-m)/σ_eq
- **Existing code:** hedge_ratios.py:74-99 hand-rolled EG with MacKinnon N=2 asymptotic crits (-3.90/-3.34/-3.05), fixed lag 1; half_life :294-305
- **Gap:** no ou_from_ar1/s_score; no 'tradeable' gate flag; no autolag or finite-sample crits; no Johansen (ROADMAP)

### MS.C33 Hedge-ratio ladder (OLS, rolling, Kalman, quantile, TLS, 2SLS)

- **Status / kind:** `partial` · established_method · spec priority: Phase 3 (spec) / done Phase 1 (repo)
- **Purpose:** Estimate units of X that neutralize Y
- **Core equations / algorithm:** Kalman: P_{t\|t-1}=P+Q; S=HPH'+R; K=PH'/S; θ=θ+K e; P=(I-KH)P
- **Existing code:** src/dlab/statarb/hedge_ratios.py:53-336
- **Gap:** Kalman uses a fixed q_scale: no MLE/grid tuning of Q/R and no smoother behind an allow_lookahead flag. Quantile takes one τ via scipy LP; no default 5-τ profile or median-vs-tail gap. 2SLS weak-instrument is a bool, not a warning. Implemented with scipy rather than statsmodels

### MS.C34 Exposure engine (dispatch, dollar Greeks, vanna/volga, scenario_matrix)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/exposures/aggregate.py`
- **Purpose:** Book-level risk
- **Core equations / algorithm:** Δ$=nMΔS; Γ$(1%)=nM·½Γ(0.01S)²; vega$=nMν/100; θ$/day=nMΘ/365
- **Depends on:** higher-order BSM Greeks, exposure aggregation, chain snapshot data model, vectorized pricers over S and σ
- **Existing code:** only Position (instruments.py:32) and scenario_grid (market.py:23)
- **Gap:** config-driven instrument→model dispatch, dollar_exposures, book revaluation over spot×vol shocks; 3-position hand-computed test

### MS.C35 Persistence (SQL) + Flask API

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 4
- **Purpose:** Store raw Greeks per position/model/timestamp; serve exposures
- **Gap:** schema and endpoints undefined (spec §7-6)

### MS.C36 Rational-bounds diagnostics

- **Status / kind:** `implemented` · established_method · spec priority: n/a (repo extra)
- **Purpose:** Model-free no-arb checks
- **Existing code:** src/dlab/diagnostics.py:12-67
- **Gap:** not in the spec layout but usable for its §9 no-arb invariants. Convexity check assumes a uniform strike grid (np.diff(C,2))

### MS.C37 P vs Q measures module

- **Status / kind:** `implemented` · project_extension · spec priority: n/a (repo extra)
- **Purpose:** BL density, fear ratio, MFIV, VRP, Heston Eq.27
- **Existing code:** src/dlab/measures.py; not exported in dlab/__init__.py
- **Gap:** absent from the spec. np.trapezoid (:92,:93,:158) breaks numpy 1.26 even though pyproject allows numpy>=1.26 (4 failing tests). feller_Q (:290) omits ξ²

### MS.C38 Test infrastructure (conftest, test_cross_model, CI ruff+pytest, bug-named tests)

- **Status / kind:** `partial` · infrastructure · spec priority: all phases
- **Purpose:** Acceptance mechanism
- **Existing code:** src/dlab/tests/ (3 files, 42 functions / 43 cases)
- **Gap:** no conftest.py, test_cross_model.py or CI. No named tests for bugs #1, #2 (validation errors), #6, #7, #10, #12 or #15. Antithetic SE checked only by ordering, not against a hand computation. Theta-sign test covers BS only. No MC SE∝1/√M slope or FDM order tests

### MS.C39 Phase-4 replication figures/notebooks

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Purpose:** Living validation and visualization
- **Depends on:** plotting layer
- **Gap:** no plotting layer or notebooks/ folder; matplotlib is not a dependency

### MS.C40 Day-count / calendar utility

- **Status / kind:** `missing` · infrastructure · spec priority: proposed
- **Purpose:** Date→T conversion (ACT/365)
- **Gap:** all inputs are year fractions; holidays and expiry time-of-day unaddressed (spec §7-9)

### MS open questions recorded by the spec

- [high] Four design sign-offs (name, Python floor, Phase-1 scope, Greeks default) — *spec default:* Spec lists them as open and shows greeks=True in the contract. They are already resolved in DESIGN.md:3: dlab, 3.11+, all seven families, greeks=False opt-in
- [medium] BjS 2002 formulas source — *spec default:* blocked; implement from Haug or the paper. Repo ships BjS 1993 meanwhile
- [low] Andersen QE details — *spec default:* Phase 3, from Andersen (2008)
- [medium] Exact trap-free Heston CF vs Albrecher 2007 — *spec default:* rotated form in §3.8; repo implements an equivalent single-CF version
- [high] Avellaneda-Lee normalization, s-score thresholds, factor count — *spec default:* unresolved; MP edge or variance-explained proposed
- [high] Market-data layer, SQL schema, Flask API shapes — *spec default:* undefined beyond 'store raw Greeks'
- [high] Smile model for equity-desk exposure Greeks (Heston vs SABR vs flat per strike) — *spec default:* configuration policy
- [low] Rough Heston numerical scheme — *spec default:* deferred to its own spec
- [medium] Day-count and calendar (holidays, expiry time-of-day) — *spec default:* ACT/365 proposed
- [high] Adopt arch and statsmodels despite the numpy+scipy-only policy (DESIGN.md:49) — *spec default:* arch and statsmodels proposed; fallback hand-rolled MLE
- [low] Do CodeArmo numbers become hard targets? — *spec default:* after re-verification. Series 14.50 and BS 8.92 now reproduce; MC 14.60 should not be a target
- [high] Definition of vanna/volga on GreekVector (Hagan ∂/∂ρ, ∂/∂ν vs BS ∂²V/∂S∂σ, ∂²V/∂σ²) — *spec default:* not stated; both used
- [medium] SABR default delta convention (α-fixed vs σ_ATM-fixed) — *spec default:* enum; default 'documented' but not named
- [medium] IV solver on invalid quote: raise a named error or return NaN — *spec default:* spec: raise; repo: NaN
- [low] Gamma/vega at T=0, S=K: inf or cap — *spec default:* either, documented; repo returns 0
- [low] FDM boundary condition: linearity vs Dirichlet — *spec default:* linearity; repo uses Dirichlet
- [medium] Kalman Q/R selection — *spec default:* MLE (prediction-error) with grid fallback; repo uses a fixed q_scale
- [medium] Phase numbering: spec §8 vs ROADMAP.md (exposures Phase 3 vs 3; statarb Phase 3 vs 3.5; LSM/PSOR Phase 3 vs 4) — *spec default:* spec §8
- [high] numpy floor: spec demands numpy≥2 compatibility; pyproject says >=1.26; measures.py needs ≥2 — *spec default:* numpy≥2.0 compatible
- [medium] GARCH/RV annualization factor (252 vs 365) when comparing with implied variance — *spec default:* unspecified

**MS Data requirements:**

- Option chains (multi-expiry, both rights, bid/ask) for calibration and SABR fits. None local; synthetic quotes from known Merton/Heston/SABR parameters suffice for round-trip tests
- S&P-500 daily returns for the GARCH BIC heatmap. Simulated GARCH(1,1) suffices for recovery tests; real data is needed only for the qualitative 'GARCH(1,1) near BIC optimum' check. Exact BIC 10,430 is irreproducible
- Equity cross-section returns for eigenportfolios. A synthetic factor model suffices for tests; research needs a survivorship-free point-in-time universe
- Pair price series. Synthetic cointegrated pairs with programmed β drift suffice (already used in tests)
- Position tables for exposures. A synthetic 3-position book suffices
- Heston Table-1 parameters are in the spec (fully synthetic reproduction)
- Hagan 1999-2000 Eurodollar/swaption quotes are proprietary. Use synthetic data for method demos; Tables 3.1-3.2 only as qualitative anchors
- CodeArmo parameters reconstructed: S=K=100, T=1, r=.02, σ=.2, λ=1, μ_J=0, δ=.3

**MS Packages:**

- statsmodels (coint, QuantReg, ADF/KPSS/Ljung-Box/ARCH-LM): proposed; conflicts with the numpy+scipy-only DESIGN policy
- arch (GARCH): proposed, pending decision
- pandas (exposure/application layer only)
- pytest, pytest-cov
- ruff (CI)
- matplotlib (Phase-4 figures)
- jupyter (Phase-4 notebooks)
- Flask plus an unspecified SQL driver/ORM (Phase 4)

**MS Figures:**

- Heston 1993 Fig 1/3: return densities vs ρ∈{−.5,0,.5} and ξ∈{0,.2,.4}, standardized, T=.5, via CF inversion or large-M MC
- Heston 1993 Fig 2/4: SV−BS price vs spot 70-130. BS matched by return variance (σ√T=7.10%/7.04%/7.07%), not by ATM price
- Hagan 2002 Fig 2.2-2.4: local-vol smile-dynamics indictment (parabolic smile, σ_loc=σ+3γ(F−f0)², FDM reprice after moving f)
- Merton IV smile from a priced strike grid inverted to BS IVs
- GARCH (p,q) BIC heatmap with argmin box
- Kalman vs rolling vs static OLS β tracking on a synthetic drifting-β pair; quantile-β fan
- MC variance-reduction SE ladder (plain/anti/ΔCV/Δ+ΓCV/combined)
- Binomial convergence vs n and parity checks
- BS Greek vs spot plots (plot_greek)
- SV sample-path sheet (Heston v_t, SABR α_t, 3/2, Bates) with fixed seeds
- 0DTE Greek surfaces vs hours to expiry

**MS Strategy / backtest risks:**

- Kalman look-ahead: the spec guards only smoothing (allow_lookahead). The filtered β_{t\|t} already includes y_t, so trading bar t with it leaks same-bar information; the one-step-predicted β_{t\|t−1} must be used. Not addressed
- Pair-selection look-ahead: running the EG/coint gate on the full sample before trading is in-sample selection and data snooping. Rolling or out-of-sample gating is not specified
- Eigenportfolio survivorship and point-in-time universe are not addressed; PCA windows must use data up to t only (only sign/order alignment is specified)
- No backtest harness spec: transaction costs, borrow/short costs, execution lag, signal-to-trade timing (close vs next open) and capacity are all unaddressed
- s-score entry/exit thresholds and factor count unresolved (Avellaneda-Lee not reviewed)
- GARCH: rolling re-fit one-step forecasts are specified (no look-ahead if implemented point-in-time). RV proxy is noisy but QLIKE is robust. Annualization (252) vs ACT/365 mismatch with implied variance unresolved
- Exposure engine: stale or asynchronous marks, timestamp alignment of spot/vol/positions, and model-dispatch policy are unresolved; scenario matrix assumes sticky-strike flat vol shifts
- Multiple testing in the (p,q) grid and quantile τ grid is not discussed

**MS Conventions:**

- T in years; ACT/365 proposed for date conversion (§3.0)
- Continuous compounding; discount e^{-rT}; carry b=r-q; Black-76 is b=0 (q=r, S=F); FX q=r_f
- Greeks are raw calculus in core: vega per 1.00 vol, rho per 1.00 rate, theta=∂V/∂t calendar (negative for long options). Display: theta/365 per day, vega/100 per vol pt, rho per 1%. Matches result.py:4-6
- Numerical Greeks: central differences, relative bumps h_S=1e-4·S, h_σ=1e-4, h_T=1/365 (code uses max(1e-4, 1e-3·T) and max(1e-4, 1e-3·σ))
- Randomness: rng Generator\|int\|None (code kwarg is seed=)
- N(·)/φ(·) via scipy.stats.norm
- Heston params are risk-neutral (κ*, θ*), λ=0 in code; Feller check warns, never errors
- Heston MC correlation: spec Z_s=ρZ_v+√(1-ρ²)Z⊥; code Z_v=ρZ_s+√(1-ρ²)Z_p
- Merton: API takes mu_j (log-jump mean); m=E[J]=e^{μ_J+δ²/2} via converter
- SABR: lognormal Black vol on the forward; prices via Black-76; vega = α bump (proportional shift)
- Exposures: Δ$=nMΔS; Γ$ per 1% = nM·½Γ(0.01S)²; vega$/vol pt = nMν/100; θ$/day = nMΘ/365; shares Δ=1, M=1; option M=100
- Persist raw Greeks only; dollar scaling computed in views
- GARCH: returns ×100 before fitting (ω units consequence); QLIKE loss
- Measure labels: GARCH/time-series = P; calibrated/implied = Q. The spec does not mandate labels on outputs, though measures.py does
- Antithetic SE uses pair-averages, sd(Y)/√(M/2)
- No pandas inside models/

**MS Validation targets:**

- Put-call parity for every European pricer (BS<1e-10; CRR/FDM within discretization; MC within SE; Merton/Heston <1e-8)
- CRR→BS convergence with an n/n+1-smoothed monotone envelope; FDM empirical order in (Δt, Δx); MC SE log-log slope ≈ −½
- BS = CRR(large n) = FDM(CN) = MC(±3SE) on a shared grid
- BAW ≈ CRR-1000 across moneyness×maturity×b (documented tolerance); American call = European when b≥r (BS/CRR/BAW)
- Merton λ=0 equals BS exactly; series ↔ MC ±3SE; CodeArmo series 14.50 and BS 8.92 (params verified)
- Heston CF ↔ full-truncation MC ±3SE (Δt documented); ξ→0 ≈ BS; continuity at T=30, extreme ρ; ρ=0 symmetric smile
- Heston Table-1: BS at matched return variance = 2.833/2.808 (±0.02); Heston CF ATM = 2.784/2.797 (computed here, should replace the misattributed targets)
- SABR: ν→0, β=1 gives σ_B=α; α↔σ_ATM round trip; fitted smile reprices; density ≥ 0
- Calibration synthetic round-trips (Merton, Heston) from perturbed starts; bug-#15 pathology demo
- GARCH(1,1) parameter recovery with CI coverage
- EG gate size on independent random walks; Kalman tracking error < static OLS; TLS/IV fix attenuation; quantile β separation
- Exposure: hand-computed 3-position book; equity-only book = net share Δ$; scenario center cell = base value
- Theta sign test (long ATM Θ<0) for every engine, not just BS
- Bug-catalog named tests #1-#15

## HP — Heston / P-vs-Q / Box-spread rates

Spec: `specs/SPEC_heston_pq_box_rates.md` · Plan phase(s): P1 (quadrature), P5 (MFIV), P7

The spec has three parts that build on each other. (1) A Q-measure Heston engine: a stable characteristic function (CF), P1/P2 Fourier inversion with the CF cached across strikes, CF moment utilities, 5-parameter surface calibration with identifiability diagnostics, bump-and-revalue Greeks including a four-way vega plus dκ*, and a recalibration (market-moved vs calibration-moved) decomposition. (2) A P×Q measure seam: a unified model-free implied variance (MFIV) path, a nightly VRP monitor against an external GARCH P-forecast behind a PForecastProvider protocol, measure-provenance tags on every persisted number, and a Phase-3 exposure pipeline (Q-Greeks × P-scenarios). (3) A box-spread implied-rate engine for European SPX/XSP boxes: leg→package assembly, two-sided borrow/lend rates, QC, a tiered source waterfall with staleness decay, and theo-vs-market deviation by tenor against Treasury/OIS/SOFR curves. Phase 4 replicates Heston (1993) Table 1 and Figs 1-4. The repo has more than the spec assumes. The existing heston.py already contains the trap-free CF, the P1/P2 pricer, strike caching, analytic delta, four-way vega extras and full-truncation MC. It is a Gil-Pelaez P1/P2 pricer, not the Lewis single integral the spec and DESIGN.md describe, so the spec's 'new cross-validation path' matches existing output to 4e-14 and is not independent. measures.py already has MFIV, VRP and the Eq.27 transforms. Missing entirely: calibration/, vol/surface.py, greeks/, rates/, pipeline/, the box engine, figures and persistence.

### HP.C01 Stable Heston CF evaluation (A1)

- **Status / kind:** `partial` · paper_replication · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/heston.py`
- **Purpose:** Trap-free CF f_j(φ) for P1/P2 inversion
- **Inputs:** HestonParams, x=ln S (or ln F), r, (q), τ, φ nodes, j
- **Outputs:** complex128 f_j(φ)
- **Core equations / algorithm:** d=√((ρσφi−b_j)²−σ²(2u_jφi−φ²)); g₂=(b_j−ρσφi−d)/(b_j−ρσφi+d); C=rφiτ+(a/σ²)[(b_j−ρσφi−d)τ−2ln((1−g₂e^{−dτ})/(1−g₂))]; D=((b_j−ρσφi−d)/σ²)(1−e^{−dτ})/(1−g₂e^{−dτ}); f_j=exp(C+Dv₀+iφx); u₁=½,u₂=−½,a=κ*θ*,b₁=κ*−ρσ,b₂=κ*
- **Depends on:** HestonParams dataclass
- **Existing code:** src/dlab/models/heston.py:44-55 (_cf_lnS: beta=κ-ρξiu, d, g2=(β-d)/(β+d), e^{-dτ}, (r-q) drift); docstring heston.py:1-32
- **Gap:** The CF is a single CF of ln S_T, with the share measure obtained through cf(u-i)/cf(-i); there is no separate f_j(j=1,2) API. There is no σ→0 series/limit branch (ξ≤0 rejected at heston.py:94), and (β-d)/ξ² cancellation gives 5e-4 error at ξ=1e-6 and 1.3e-2 at ξ=1e-7. The φ→0 and \|1-g2\| underflow guards are undocumented, and the function takes no HestonParams input.
- **Acceptance (as written in spec):** f₂(0)=1; σ→0 matches BS(v̄τ) to 1e-8 (needs series branch); τ-continuity on [0.1,15]y

### HP.C02 P1/P2 European pricer with strike caching (A2)

- **Status / kind:** `partial` · paper_replication · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/heston.py`
- **Purpose:** Vectorized chain pricing, CF evaluated once per (τ, params)
- **Inputs:** strike vector, S, r, q, τ, params, quadrature config
- **Outputs:** PricingResult(price, greeks?, diagnostics incl. tail estimate)
- **Core equations / algorithm:** P_j=½+(1/π)∫₀^∞Re[e^{−iφlnK}f_j/(iφ)]dφ; C=S·P₁−Ke^{−rτ}P₂ (with q: Se^{−qτ}P₁); put by parity
- **Depends on:** Stable Heston CF evaluation (A1)
- **Existing code:** heston.py:58-72 (_p1_p2: Gauss-Legendre 160 nodes, u_max=200, CF cached across K vector, outer-product kernel); heston.py:75-148 price(); parity put heston.py:107
- **Gap:** Already implemented as the spec describes (the spec's j=1,2 form matches the existing pricer to 4e-14, verified). Remaining gaps: (a) a genuinely independent second path (Lewis/Carr-Madan/COS) is needed for the ≤1e-8 cross-check; (b) adaptive φ_max with tail diagnostics, since fixed u_max=200 gives 7.4e-2 error at τ=1d, v=0.01 and 3.4e-3 at 1w; (c) the pricer is vectorized over K only, with S, T, r, q cast to float (heston.py:97), so Fig 2 spot grids and scenario revaluation need loops; (d) CF caching is per call, not memoized across calls; (e) default N is 160 vs the spec's 128.
- **Acceptance (as written in spec):** parity 1e-10; monotone in K; two-path agreement ≤1e-8 incl. τ=10y; no regression in 43 tests

### HP.C03 CF moment/cumulant utilities

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/heston.py`
- **Purpose:** Mean/variance/skew/kurtosis of log return from CF; used for Fig 1-4 standardization and vol matching
- **Inputs:** params, τ
- **Outputs:** cumulants k1..k4
- **Core equations / algorithm:** κ_n = (−i)^n dⁿ ln f(φ)/dφⁿ \|_{φ=0}
- **Depends on:** Stable Heston CF evaluation (A1)
- **Existing code:** none (grep: no cumulant/moment fns in src/dlab)
- **Gap:** Need analytic or complex-step derivatives of ln CF at φ=0. Numerical differentiation works but is noisy for k4 at small σ.
- **Acceptance (as written in spec):** σ→0 matches deterministic mean/var; Table-1 sd(ln S_T) = 7.104%/7.039% for ρ=∓0.5

### HP.C04 HestonParams dataclass + Feller warning

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/heston.py or core/`
- **Purpose:** Frozen (kappa,theta,sigma,rho,v0) Q-starred params, validation, .feller_ok
- **Inputs:** κ*,θ*,σ,ρ,v₀
- **Outputs:** validated params
- **Existing code:** validation at heston.py:94-95; Feller diag keys only heston.py:109-112 (no warnings.warn)
- **Gap:** No dataclass exists. Existing kwargs use 'xi', not 'sigma'. Defaults are silently applied (kappa=2, theta=0.04, xi=0.4, rho=-0.7, v0=0.04 at heston.py:82-86). An adapter is needed for api.price(**params). No warning is emitted.
- **Acceptance (as written in spec):** \|ρ\|<1, positivity enforced; Feller violation warns, never raises

### HP.C05 Heston cross-validation + identity test battery

- **Status / kind:** `partial` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/tests/test_heston.py`
- **Purpose:** §9 group 1-2 tests
- **Depends on:** P1/P2 European pricer with strike caching (A2)
- **Existing code:** src/dlab/tests/test_models_and_statarb.py:138-180 (parity 1e-8, degeneration v0=θ only tol 5e-4, CF vs MC 4·SE+0.05, skew sign, delta vs bump + extras keys)
- **Gap:** Missing tests: the τ-continuity trap test (original form verified to NaN/jump up to 26 on [0.1,15]y, stable form clean); the v0≠θ degeneration with the v̄ formula; Feller-violation no-NaN; ρ=0 symmetry; monotonicity in v0/θ*; parity at 1e-10; a 3·SE MC check (existing uses 4·SE+0.05 because of Euler bias).
- **Acceptance (as written in spec):** §9 group 1-2 green

### HP.C06 Surface construction & IV (A3)

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/vol/surface.py`
- **Purpose:** Chain → cleaned OTM quote set → IV surface container (forward inference, arb filters, vega weights)
- **Inputs:** chain snapshot (bid/ask/strike/expiry), spot, curve, carry
- **Outputs:** (expiry,k=ln(K/F),iv,weight) container
- **Depends on:** implied vol solver, chain snapshot data model, DiscountCurve
- **Existing code:** vol/implied.py:17-53 (Brent per element, scalar S/T/r/q, NaN outside no-arb band); diagnostics.py rational_bounds_report
- **Gap:** No vol/surface.py, no forward inference from parity regression, no quote cleaning or OTM selection. The implied_vol solver takes 0.74 s per 200 strikes vs 7.8 ms to price them with Heston (~95x), which bottlenecks an IV-space objective. A vectorized solver (Newton/Jäckel) is needed.
- **Acceptance (as written in spec):** round-trip IV on synthetic chain

### HP.C07 Heston calibration (A4)

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/calibration/heston_fit.py (+ least_squares.py harness)`
- **Purpose:** Fit (κ*,θ*,σ,ρ,v₀) to IV surface; multi-start; diagnostics
- **Inputs:** IV surface, initial guesses, bounds
- **Outputs:** HestonParams + fit report (RMSE vol pts, residuals, cond(J), SEs, Feller flag)
- **Core equations / algorithm:** min Σ w_i (IV_model,i − IV_mkt,i)² via scipy.optimize.least_squares; bounds κ*∈[0.01,20], θ*∈[1e-4,1], σ∈[0.01,3], ρ∈[−0.999,0.999], v₀∈[1e-4,1]
- **Depends on:** calibration harness, Surface construction & IV (A3), implied vol solver, HestonParams dataclass + Feller warning
- **Existing code:** no src/dlab/calibration/ directory; DESIGN.md:42-44 lists calibration/least_squares.py as planned Phase 2
- **Gap:** The calibration harness and heston_fit are both missing. Required pieces: bounds; multi-start seeded from skew slope / ATM IV² / wing curvature; Jacobian condition number and parameter SEs; per-slice and joint fits; persistence with snapshot id. Bump/quadrature edge issues at the bounds (ρ=±0.999, σ=3) need care: at κ=1, σ=1, ρ=0.999 (b₁≈0) default quadrature is off by 0.06.
- **Acceptance (as written in spec):** synthetic recovery ρ±0.05, v₀/θ* ±10% rel; no maturity-structured residual bias

### HP.C08 Greeks engine incl. four-way vega + dκ* (A5)

- **Status / kind:** `partial` · project_extension · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/greeks/engine.py`
- **Purpose:** Bump-and-revalue GreekVector with relative bumps
- **Inputs:** pricer, params, market
- **Outputs:** GreekVector + extras
- **Core equations / algorithm:** central differences; ΔS=1e-4·S, Δv₀=1e-4 (floor 1e-6), Δθ* likewise, Δρ=Δσ=Δκ*=1e-3
- **Depends on:** HestonParams dataclass + Feller warning
- **Existing code:** heston.py:115-145: delta=e^{-qτ}P1 analytic, gamma via 1e-4·S bump, vega=dV/d√v0, theta=-dV/dT (=dV/dt), rho via r bump, extras {dv0,dtheta,dxi,drho,dkappa} with absolute hp=1e-4
- **Gap:** Parameter bumps are absolute, not relative. Clamped one-sided bumps keep a 2h denominator: drho at ρ=0.999 is 0.36 vs the true 0.72 (verified), and dv0 at v0=5e-5 is 63.6 vs 85.0. There is no generic engine reusable across models and no frozen bump defaults. Heston 'vega' (dV/d√v0) differs semantically from BS vega (dV/dσ_impl), which is an aggregation risk.
- **Acceptance (as written in spec):** analytic delta vs bump; documented bump defaults

### HP.C09 Recalibration decomposition (A6)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/greeks/engine.py`
- **Purpose:** Split day-over-day Greek change into market-moved vs calibration-moved
- **Inputs:** two market snapshots + two calibrated param sets, positions
- **Outputs:** per-Greek per-position components (+ optional reverse-order bound)
- **Core equations / algorithm:** ΔG=[G(m₁,θ₀)−G(m₀,θ₀)]+[G(m₁,θ₁)−G(m₁,θ₀)]
- **Depends on:** Greeks engine incl. four-way vega + dκ* (A5), Heston calibration (A4)
- **Existing code:** none
- **Gap:** Entirely new. Because the market enters Heston Greeks only via S, r, q and t, every vol-surface move (including genuine vol moves) lands in 'calibration-moved', so the labels need care. The result depends on attribution order. The sum-to-total acceptance holds by construction (telescoping).
- **Acceptance (as written in spec):** components sum exactly

### HP.C10 Unified MFIV with diagnostics (A7a)

- **Status / kind:** `partial` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/measures/mfiv.py (spec) vs existing src/dlab/measures.py`
- **Purpose:** VIX-style model-free implied variance per maturity, truncation diagnostics
- **Inputs:** OTM strip, F, r, τ
- **Outputs:** annualized variance (decimal), coverage diagnostics
- **Core equations / algorithm:** σ²_MF=(2/τ)Σ(ΔK_i/K_i²)e^{rτ}Q(K_i)−(1/τ)(F/K₀−1)²
- **Depends on:** model-free implied variance, chain snapshot data model, DiscountCurve
- **Existing code:** src/dlab/measures.py:174-232 (VIX formula, K0=largest K≤F, central ΔK with edge one-sided, puts by parity, coverage_lo/hi, measure 'Q'); test_measures.py:64-72
- **Gap:** Missing: per-maturity term structure, truncation-error estimate, wing-extrapolation flag, CBOE zero-bid truncation rule, bid/ask input, and forward inference (F is computed from the inputs S, r, q). When no strike ≤ F, K0 silently falls back to K[0] and returns garbage (0.0027 vs 0.04, verified). Package-vs-module conflict: the spec proposes measures/mfiv.py but measures.py is a module. Overlaps the variance-swap spec's fair_strike.py.
- **Acceptance (as written in spec):** flat-BS identity with grid-convergence; VIX strip replication (xfail until data)

### HP.C11 VRP monitor + PForecastProvider + provenance persistence (A7b)

- **Status / kind:** `partial` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/measures/vrp.py, measures/forecasts.py`
- **Purpose:** VRP(τ)=MFIV−E^P[RV]; nightly batch; SQL with measure tags
- **Inputs:** MFIV per tenor, provider forecast
- **Outputs:** vrp_series rows (asof, tenor, mfiv, p_forecast, vrp, provider, measure)
- **Core equations / algorithm:** VRP(τ)=σ²_MF(τ)−E^P[RV(τ)]
- **Depends on:** model-free implied variance, GARCH filter, Unified MFIV with diagnostics (A7a)
- **Existing code:** measures.py:235-265 variance_risk_premium (arithmetic, vol points, provenance dict 'Q (option strip)'/'P (time-series forecast)')
- **Gap:** Missing: the PForecastProvider protocol and stub, horizon conversion (τ years vs horizon_days int; trading vs calendar days), the batch entry point, the vrp_series table, and the {Q_implied,P_forecast,traded} tag vocabulary (existing labels differ).
- **Acceptance (as written in spec):** no row written without measure tag

### HP.C12 Heston Eq.27 P↔Q transforms

- **Status / kind:** `implemented` · paper_replication · spec priority: exists
- **Proposed path (spec):** `src/dlab/measures.py`
- **Purpose:** (κ,θ,λ)↔(κ*,θ*)
- **Core equations / algorithm:** κ*=κ+λ; θ*=κθ/(κ+λ); κ*θ*=κθ
- **Existing code:** measures.py:272-310; test_measures.py:85-98
- **Gap:** None material. heston_p_to_q's 'feller_Q' returns 2κ*θ* only (no σ² comparison).

### HP.C13 DiscountCurve abstraction

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/rates/curves.py`
- **Purpose:** Flat/pillar curves for Treasury/OIS/SOFR; theo box rates; MFIV discounting
- **Existing code:** core/market.py:9-20 (flat scalar rate only)
- **Gap:** Needs interpolation and compounding/day-count conversion (BEY, ACT/360 simple, continuous). Location conflict: this spec proposes rates/curves.py, the Merton-1973 spec core/curves.py.
- **Acceptance (as written in spec):** round-trip conversions between conventions

### HP.C14 Box-spread rate engine (A8)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/rates/box_spreads.py`
- **Purpose:** Two-sided box-implied rates, QC, tiered waterfall, theo deviation by tenor
- **Inputs:** BoxQuote stream (quoted spread book, COB, box index, dealer runs), DiscountCurves
- **Outputs:** BoxRatePoint per tenor + deviations per curve
- **Core equations / algorithm:** payoff D=K₂−K₁; r_box=−ln(B/D)/τ; r_simple=(D/B−1)(360/days); lend from offer, borrow from bid; Δ(τ)=r_box−r_curve; QC B≤D·e^{−r_min τ}
- **Depends on:** DiscountCurve abstraction, chain snapshot data model
- **Existing code:** none (no box code anywhere in src/dlab or docs)
- **Gap:** Entirely new: BoxQuote/BoxRatePoint schemas, leg→package assembly (executable: ask=C1a−C2b−P1b+P2a, bid=C1b−C2a−P1a+P2b), QC, rates, waterfall with w=2^{−Δt/h}, deviation report, European-style guard, file/SQL loaders. τ must use cash-flow settlement dates.
- **Acceptance (as written in spec):** synthetic round-trip machine precision; borrow≥lend; QC rejections covered; tier non-mixing

### HP.C15 Exposure pipeline (Q-Greeks × P-scenarios)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/pipeline/exposure.py`
- **Purpose:** Scenario P&L, VaR, full-reval fallback
- **Core equations / algorithm:** P&L(s)=Σ Greeks·shock(s) (or full reval); VaR=quantile over P-shocks
- **Depends on:** exposure aggregation, GARCH filter, Greeks engine incl. four-way vega + dκ* (A5)
- **Existing code:** core/market.py:23-34 scenario_grid only; core/instruments.py Position minimal
- **Gap:** Entirely new. Depends on spot/T vectorization of pricers, which Heston lacks.
- **Acceptance (as written in spec):** toy book linearized vs full reval within documented error

### HP.C16 Heston full-truncation MC

- **Status / kind:** `implemented` · established_method · spec priority: exists
- **Proposed path (spec):** `src/dlab/models/heston.py`
- **Purpose:** Independent CF cross-check, Feller-tolerant
- **Existing code:** heston.py:151-200 (seeded Generator, asset leg uses simulated v⁺, neg-variance fraction diagnostic)
- **Gap:** QE scheme (Andersen 2008) is future. No antithetic/control variate.

### HP.C17 Heston 1993 figure/table replication (A9)

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `scripts/ or notebooks/ (application layer)`
- **Purpose:** Figs 1-4 + Table 1 with anchored assertions
- **Inputs:** Table 1: κ*=2, θ*=0.01, v₀=0.01, ρ=0, σ=0.1, τ=0.5, r=0, K=100
- **Outputs:** 4 figures + assertions
- **Core equations / algorithm:** p(x)=(1/π)∫₀^∞Re[e^{−iφx}f(φ)]dφ; matched BS vol = sd(ln S_T)/√τ
- **Depends on:** plotting layer, CF moment/cumulant utilities
- **Existing code:** Table 1 params documented in docs/papers/1993-heston-closed-form-stochastic-volatility.md:76
- **Gap:** No plotting layer. matplotlib is not a declared dependency and must stay outside the model layer. The density-inversion utility is missing. The anchor semantics must be fixed: caption vols are σ√τ and the ATM values are matched-BS prices.
- **Acceptance (as written in spec):** Fig 2 anchors within tolerance; qualitative shape checks

### HP.C18 Persistence schema with measure provenance

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 3
- **Proposed path (spec):** `application layer`
- **Purpose:** calib_params, vrp_series, box_rates tables with measure tag
- **Existing code:** none (application layer; Flask/SQL not in repo)
- **Gap:** Entirely new. Table names need human review.
- **Acceptance (as written in spec):** no untagged row

### HP open questions recorded by the spec

- [high] GARCH repo API for PForecastProvider (signatures, horizon units trading vs calendar days, variance vs vol, data location); in-repo volforecast/ from SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST could implement it — *spec default:* build to protocol expected_realized_variance(asof, horizon_days)->float with CSV/SQL stub
- [high] Box-market data access (feeds/formats for quoted spread book, complex order book, box index, dealer runs) — *spec default:* BoxQuote schema + file/SQL loaders; synthetic fixtures; live adapters blocked
- [high] Heston dividend/carry treatment for a dividend-paying ETF (continuous q vs forward-based vs discrete dividends) — *spec default:* unresolved; must decide before real-chain calibration. Note: existing heston.py already implements continuous-yield q (CF drift r−q, S·e^{−qτ}P₁), so only the discrete-dividend/forward choice remains open
- [medium] Published box-rate convention (continuous vs ACT/360 simple) and τ measurement between cash-flow settlement dates — *spec default:* continuous internally, ACT/365 τ; ACT/360 simple for display
- [high] Underlying scope for calibration/VRP (index options vs funds' FLEX complex) and quote snap times — *spec default:* none
- [low] QuantLib as dev-only benchmark dependency — *spec default:* optional dev-only, pending review
- [medium] Calibration target scope (per-slice vs joint surface) — *spec default:* implement both, default joint
- [medium] Quadrature defaults (N, φ_max) and adaptive tail rule — *spec default:* N=128, φ_max≈200 with tail check (shown inadequate for τ≤1w)
- [medium] Bump sizes and attribution order — *spec default:* ΔS=1e-4·S, Δv₀=1e-4 floor 1e-6, Δθ* likewise, Δρ=Δσ=Δκ*=1e-3; market-first
- [medium] Staleness half-life and waterfall thresholds for box last-sales — *spec default:* 30 min half-life; tiered non-mixing waterfall
- [low] SQL table names/shapes and VRP cadence — *spec default:* calib_params, vrp_series, box_rates; nightly batch
- [medium] MFIV wing handling — *spec default:* no extrapolation; always report truncation diagnostics
- [low] Fig 4 ATM anchor '12.82' — *spec default:* treat as approximate. Numerically resolved to 2.82 (matched-BS ATM)
- [low] greek_attribution_template.png purpose (file not in repo) — *spec default:* flag for human direction
- [medium] Restructure measures.py module into measures/ package (spec forbids restructuring without sign-off) — *spec default:* spec layout implies package; not addressed
- [medium] DiscountCurve home: rates/curves.py (this spec) vs core/curves.py (Merton-1973 spec) — *spec default:* rates/curves.py
- [high] Choice of a genuinely independent second Heston pricing path (Lewis contour integral, Carr-Madan, COS) since the spec's P1/P2 path duplicates existing code — *spec default:* paper-form P1/P2 vs 'existing Lewis' (premise false)
- [low] Heston parameter naming (sigma vs existing xi) and HestonParams adapter for api.price(**params) — *spec default:* HestonParams(kappa,theta,sigma,rho,v0)

**HP Data requirements:**

- Option chains (bid/ask/last, strikes, expiries, snap times) for calibration/MFIV/VRP. None local. Synthetic Heston/BS surfaces suffice for Phases 1-2 and MFIV identity tests.
- Discount curves (Treasury CMT, OIS, term SOFR) with conventions. Synthetic flat/pillar curves suffice for tests; real marks are needed for deviation reports.
- Box-market quotes (quoted spread book, complex order book, published box index, dealer runs). None available. Synthetic BoxQuote fixtures suffice for the engine and QC tests; real data is needed for any empirical claim.
- GARCH realized-variance forecasts from the external repo. Stub provider needed; synthetic constant/AR forecasts suffice for tests.
- Published CBOE VIX strip for the gold-benchmark MFIV test. Unavailable; xfail.
- Clean copy of Heston (1993) for the Fig 4 anchor and footnote 6 matching convention. Numerics already reproduce the 7.10/7.04/7.07% and 2.83/2.81/2.82 anchors.
- Dividend data for the ETF underlying (if discrete-dividend treatment is chosen).
- greek_attribution_template.png (referenced; not in repo).

**HP Packages:**

- numpy (present; floor 1.26 — np.trapezoid incompatibility must be fixed first)
- scipy (optimize.least_squares, brentq)
- pytest (tests)
- matplotlib (Phase 4 figures; not in pyproject; must stay outside model layer)
- pandas, Flask, SQL driver (application layer only: persistence, batch, dashboards)
- QuantLib (optional dev-only benchmark; human decision)

**HP Figures:**

- Heston 1993 Fig 1: log-return density vs ρ∈{−0.5,0,+0.5} by CF inversion, Table 1 params (standardization claim inconsistent with x∈[−0.3,0.3])
- Heston 1993 Fig 2: Heston minus matched-BS call price vs spot [70,140], ρ=±0.5. Anchors: sd(ln S_T)=7.10%/7.04% (σ√τ) and matched-BS ATM $2.83/$2.81.
- Heston 1993 Fig 3: density vs σ∈{0,0.2,0.4}, ρ=0
- Heston 1993 Fig 4: price difference vs BS for σ∈{0.1,0.2}, ρ=0. Anchors 7.07% and ATM $2.82 (printed '12.82').
- Table 1 parameter set golden prices (self-consistency goldens after Phase 1)
- New (not replication): VRP time series per maturity; box-rate deviation-by-tenor vs Treasury/OIS/SOFR

**HP Strategy / backtest risks:**

- VRP look-ahead: the P-forecast must use only information at asof. MFIV snap time and the GARCH data cutoff must align. The spec leaves snap times unresolved (§7 U5).
- VRP annualization mismatch: MFIV uses ACT/365 (VIX uses minutes/525,600) while GARCH typically uses 252 trading days. horizon_days is ambiguous. The spec flags unit errors generically but does not define the conversion.
- VRP interpretation: gap = premium + misspecification + noise, with a peso problem. The spec addresses this as a reporting caveat.
- MFIV truncation bias is low for narrow strips (−4e-3 variance on an 80-125 strip vs the Heston truth). Wing extrapolation is off by default. The spec mandates diagnostics only.
- Box engine timing: τ must span cash-flow settlement dates (premium T+1, AM vs PM settlement). A one-day error is worth ~17bp at 30d. Not addressed in the spec.
- Box execution/transaction costs: leg-combined packages overstate the spread (spec prefers COB quotes and labels the assembly). Two-sided rates embed costs. Commissions/exchange fees are not modelled. Margin/financing plumbing is a reporting label only.
- Box staleness: last-sale decay with a 30-min half-life is unvalidated. The blending method within a tier (price vs rate averaging) is unspecified.
- Box style risk: American-style boxes are excluded by a guard (addressed).
- Calibration: asynchronous quotes across strikes, stale wings, crossed/zero bids. Spec covers cleaning but not timestamp-sync rules.
- Exposure pipeline: P-scenarios from historical episodes carry sample-selection/peso risk, and Greek linearization error is large for big shocks. Full revaluation is required (addressed). Heston pricer not vectorized over S/T makes full reval slow.
- Recalibration attribution is order-dependent, and its labels misattribute genuine vol moves to 'calibration' (partly addressed by the optional reverse-order bound).
- Survivorship: not material (no cross-sectional backtest), except that box-index history and dealer runs may be survivor/selection-biased sources.

**HP Conventions:**

- τ year fraction ACT/365 (proposed). Existing Option.expiry is 'years' with no day-count logic. CBOE VIX uses minutes/525,600.
- r continuously compounded; q continuous yield; carry b=r−q first-class (core/market.py:18-20). The spec's paper equations set q=0, while the existing CF already includes (r−q).
- v is annualized variance (v=0.01 ⇔ 10% vol). All Heston params are Q-starred; λ is never fitted.
- Greeks are raw calculus (core/result.py:4-6). theta=dV/dt (existing Heston: −(V(T+h)−V(T−h))/2h). Dollarization and per-day/per-vol-pt scaling happen at the presentation layer.
- Heston GreekVector.vega = dV/d√v₀ (spot-vol), not dV/dσ_implied. Extras are dv0, dtheta, dxi, drho, dkappa per unit parameter. 'drho' (correlation) vs GreekVector.rho (rate) is ambiguous.
- Delta with carry = e^{−qτ}P₁ (spec states P₁, q=0).
- MFIV is decimal annualized variance. VRP is reported in variance units and vol points 100(√Q−√P).
- Box rates: continuous internally; display ACT/360 simple; borrow from bid package price, lend from offer. The European-style guard requires τ measured between cash-flow dates.
- Measure tags: the spec uses {Q_implied, P_forecast, traded}; existing measures.py uses 'Q', 'P', 'dQ/dP' and free-text provenance strings.
- Heston 1993 caption 'volatility' = sd of log return over the option life (σ√τ). ATM caption values are matched-BS prices.
- Short-dated skew slope is measured in IV per unit log-forward moneyness k=ln(K/F).
- Relative bumps for numerical Greeks per DESIGN.md principle 6 / bug catalog #12.

**HP Validation targets:**

- Spec CF vs existing heston.price: already agree to ≤6e-14 (same math). A genuinely independent path (Lewis/COS/Carr-Madan) is needed for a meaningful ≤1e-8 check.
- τ-continuity on [0.1,15]y: the stable form is monotone/smooth for stress sets; the original form gives NaN/jumps up to 26. Use the original form as a negative control.
- σ→0 degeneration with v₀≠θ*: BS(√v̄) to 1e-8 achievable at σ≈1e-4 only without a limit branch.
- Put-call parity ≤1e-10 across a strike×maturity×param lattice (existing test 1e-8).
- ρ=0 ⇒ IV symmetric in ln(K/F) (verified 5e-15), replacing 'zero skewness'.
- Short-dated skew slope → ρσ/(4√v₀) as τ→0 (verified −0.4367 vs −0.4375 at τ=0.01).
- Excess kurtosis ratio ≈4 when σ doubles at ρ=0 (verified 4.03).
- Table 1/Fig 2: sd(ln S_T) 7.104%/7.039%; matched-BS ATM 2.8334/2.8075; Heston ATM 2.784/2.797.
- Fig 4: sd 7.071%/7.073%; matched-BS ATM 2.8205; Heston ATM 2.791/2.710.
- Additional cross-model target: MFIV on Heston prices = θ*+(v₀−θ*)(1−e^{−κ*τ})/(κ*τ) (verified 8e-6 on K∈[20,400], ΔK=0.5).
- MFIV flat-BS grid convergence: error 8.5e-4 (ΔK=5) → 8e-6 (ΔK=0.5).
- Short-dated quadrature: τ=1d, v=0.01 must match BS to ≤1e-8 (default fails at 7.4e-2).
- Feller-violating sets: no NaN/Inf and a warning (verified no NaN for κ=0.5, θ=0.04, σ=1.5).
- b₁=κ*−ρσ≤0 edge (ρ>0, large σ): no NaN, but quadrature error ~0.06 at ρ=0.999.
- Heston CF vs MC within 3·SE (requires finer Euler steps or QE given current 4·SE+0.05).
- Calibration synthetic round-trip: ρ±0.05, v₀/θ* ±10% rel.
- Box synthetic round-trip to machine precision; borrow≥lend; QC rejections; tier non-mixing; European-style guard.
- Greek bump correctness at calibration bounds (ρ=±0.999, v₀=1e-4): existing extras fail (drho halved; dv0 −25% at v₀=5e-5).

## VS — Variance Swaps

Spec: `specs/SPEC_variance_swaps.md` · Plan phase(s): P5

The spec adds a variance-swap module, proposed as a new subpackage dlab/varswaps/. It covers vega/variance notional conversion (N_var = N_vega/(2K)), realized-variance accrual (log returns, no mean removal, A=252, 1e4 scaling to variance points), the model-free fair strike from a 1/K² OTM strip, seasoned-swap MTM and swap vega, and a GBM simulation harness. The harness would show delta-hedged gamma-vs-theta P&L and log-contract replication of realized variance. A later phase adds a Taylor (Brockhaus-Long) vol-swap convexity adjustment on Heston, a Merton jump-bias diagnostic, a cap stub, a feed of swap vega into exposure aggregation, and Phase-4 figures, a reference doc and a VRP tie-in. Almost nothing exists in src/dlab yet. The one big reusable piece is measures.model_free_implied_variance: it already implements the exact CBOE/VIX discretization (central ΔK, one-sided wings, K0 = largest K ≤ F, average at K0, −(1/T)(F/K0−1)² term) and returns DECIMAL annualized variance, which settles the spec's §7 'units unresolved' item. It lacks a forward (F) input, quote filtering, bid/ask handling, wing-contribution diagnostics, multi-expiry interpolation and the ×1e4 unit conversion. So fair_strike.py should wrap or extend it rather than re-implement §3.4 as §6.3 describes. The core math checks out numerically (conversion, linearization gap, gamma P&L, log-contract identity, Taylor form, jump-bias order and sign). There are real defects. (a) The 'inception swap vega = N_vega exactly' identity contradicts the discount factor in the spec's own MTM/vega formula. (b) Units differ between §3.3 (variance points) and §3.4 (decimals). (c) σ²_{0,t} in the MTM is double-weighted if it is computed with §3.1's A/N_exp. (d) Calendar-T strip annualization does not match 252/N_exp realized annualization. (e) The replication-error rate is O(Δt) against the swap's discrete realized variance and √Δt only against continuous σ². (f) The Taylor vol-swap adjustment is badly biased at high vol-of-vol. Several claims about the repo's state are false: there is no SQL/Flask layer, no calibration harness, no variance-swaps-reference.md on the ROADMAP, no git-ignored sandbox/, and a tests/ location that conflicts with pyproject testpaths.

### VS.C01 VarSwapTerms / unit helpers (conventions.py)

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/varswaps/conventions.py`
- **Purpose:** Typed contract terms (K_var vol pts, N_var/N_vega, start/end dates, A, N_exp, cap flag) and unit helpers vol pts <-> decimal <-> variance pts
- **Inputs:** strike (vol pts), one notional, dates or N_exp, A=252, cap flag/level
- **Outputs:** frozen dataclass; conversions x100 / x1e4
- **Core equations / algorithm:** var_pts = 1e4*var_dec; vol_pts = 100*vol_dec; cap level = (2.5*K_var)^2 var pts when capped
- **Existing code:** none; repo idiom is frozen slots dataclasses in core/instruments.py:13-38, core/market.py:9-20; repo stores decimals everywhere (core/result.py:3-7 raw-calculus contract)
- **Gap:** Entire module. Must reconcile with the repo's decimal/raw-calculus convention: decide whether the core API takes vol points (spec) or decimals with conversion at the boundary. A dates-to-N_exp business-day calendar is needed; none exists.
- **Acceptance (as written in spec):** asymmetric-magnitude unit tests make transposed units fail loudly (§10); K_var<=0 rejected

### VS.C02 Notional conversion + linearization gap (notional.py)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/varswaps/notional.py`
- **Purpose:** vega notional <-> variance notional; exact-minus-tangent gap
- **Inputs:** N_vega or N_var, K_var (vol pts > 0), sigma_R (vol pts)
- **Outputs:** other notional; gap = N_var*(sigma_R-K_var)^2
- **Core equations / algorithm:** V_T = N_var(σ_R² − K_var²); N_vega = 2 K_var N_var; N_var = N_vega/(2 K_var); gap = N_var(σ_R−K_var)² ≥ 0. Example: N_vega=100,000, K=20 → N_var=2,500 $/var pt
- **Depends on:** VarSwapTerms / unit helpers (conventions.py)
- **Existing code:** grep for notional/vega notional in src/dlab: no hits
- **Gap:** New pure functions + docstrings with units
- **Acceptance (as written in spec):** round trip identity; N_vega = 2 K N_var; gap formula equals exact payoff minus tangent for grid of sigma_R; exact payoff >= tangent everywhere, equality only at K

### VS.C03 Realized variance accrual (realized.py)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/varswaps/realized.py`
- **Purpose:** Market-convention realized variance in variance points; per-day accrual vector; sub-period additivity
- **Inputs:** price array (>=2, positive, no NaN), A (default 252), N_exp (default len(returns))
- **Outputs:** annualized realized variance (var pts), optional accrual vector 1e4*A*r_i²/N_exp, measure label P
- **Core equations / algorithm:** r_i = ln(S_i/S_{i-1}); σ²_R = 1e4·(A/N_exp)·Σ_{i=1}^{N} r_i²; no mean subtraction; divisor N_exp (not N−1). Additivity: σ²_[0,T] = Σ_k (n_k/N)·σ²_k only when each sub-period is annualized by its OWN count n_k. Golden: prices [100,101,99,100], A=252, N_exp=3 → 504.04 var pts (22.45 vol)
- **Depends on:** VarSwapTerms / unit helpers (conventions.py)
- **Existing code:** no realized-variance code anywhere in src (grep 'realized\|annualiz\|252' only hits measures.py docstrings 176,190,238,246)
- **Gap:** New module. Needs an explicit policy for N ≠ N_exp (market disruption): A/N_exp versus A/N. Also define the sub-period annualization basis so the additivity test is well-posed. The NaN-reject policy conflicts with the disruption-day handling.
- **Acceptance (as written in spec):** hand-computed 3-day example; additivity identity; doubling every log return quadruples variance; non-positive prices / NaN rejected; variance >= 0

### VS.C04 Fair strike — VIX-style discrete strip (fair_strike.py)

- **Status / kind:** `partial` · established_method · spec priority: Phase 2 (after reading Demeterfi + current CBOE paper)
- **Proposed path (spec):** `src/dlab/varswaps/fair_strike.py (wrapping dlab.measures.model_free_implied_variance)`
- **Purpose:** Model-free K²_var,fair from an option chain; diagnostics (K0, min/max strikes, wing-contribution share)
- **Inputs:** OptionChain (strike, expiry, call/put mid or bid/ask, F, r, q, asof), T, r
- **Outputs:** K²_var,fair in variance points (=1e4 × measures output), K0, strike range, per-strike contributions / wing share, measure Q
- **Core equations / algorithm:** σ²_strip = (2/T) Σ_i (ΔK_i/K_i²) e^{rT} Q(K_i) − (1/T)(F/K0 − 1)²; ΔK_i = (K_{i+1}−K_{i−1})/2 interior, one-sided full gap at wings; K0 = largest K ≤ F; Q(K0) = (C+P)/2. The ATM term is the 2nd-order form of the exact −(2/T)[x − ln(1+x)], x = F/K0 − 1
- **Depends on:** model-free implied variance, chain snapshot data model, VarSwapTerms / unit helpers (conventions.py)
- **Existing code:** measures.py:174-232 implements exactly this. Forward is built from S, q (202-203); puts are synthesized by parity when absent (204-205); K0 and OTM selection at 211-213; ΔK at 215-218 (CBOE-consistent); formula at 220-221; returns DECIMAL annualized variance and implied_vol, measure 'Q', coverage_lo/hi, n_strikes (222-232). Needs ≥5 strikes. Unaffected by the np.trapezoid bug (uses np.sum). Test test_measures.py:64-72 (BS world, tol 5e-5).
- **Gap:** Missing pieces: a direct forward-F input (parity-implied F from the min \|C−P\| strike, CBOE-style), a bid/ask schema, zero-bid / crossed-market filtering and the CBOE two-consecutive-zero-bid truncation rule. Also missing: per-strike contribution / wing-share diagnostics, an error when the grid does not bracket F (today it silently uses K[0], line 212), the ×1e4 conversion, and an American-option guard (single-stock chains). Multi-expiry / 30-day interpolation and T in minutes are only needed for the CBOE VIX benchmark. The measures docstring says 'finite strip biases LOW', but only truncation does: a coarse ΔK=5 grid biases HIGH (0.040853 vs 0.04). Recommendation: extend measures (add F=, return contributions) and wrap it. Do not re-implement §3.4 as §6.3 describes.
- **Acceptance (as written in spec):** flat-vol synthetic chain → flat vol as grid densifies and widens; identical result to measures MFIV on identical inputs; CBOE white-paper worked example within documented tolerance; fair strike weakly increasing in any OTM price

### VS.C05 Fair strike — continuous quadrature cross-check

- **Status / kind:** `missing` · established_method · spec priority: Phase 2 (cross-check)
- **Proposed path (spec):** `src/dlab/varswaps/fair_strike.py`
- **Purpose:** Smooth-interpolated smile + quadrature version of the log-contract integral to cross-check the discrete strip
- **Inputs:** chain → interpolated IV smile (or model prices), F, r, T
- **Outputs:** K²_var,fair (var pts)
- **Core equations / algorithm:** K²_var,fair = 1e4·(2e^{rT}/T)[∫_0^F P(K)/K² dK + ∫_F^∞ C(K)/K² dK], F = S0 e^{(r−q)T}; P, C are present-value market prices (the spec's 'undiscounted-strike' wording is wrong). Equals E^Q[(1/T)∫σ²dt] only for continuous paths
- **Depends on:** implied vol solver, smile/surface interpolation, Fair strike — VIX-style discrete strip (fair_strike.py)
- **Existing code:** no smile interpolation/surface code exists (ROADMAP Phase 2); BS pricer black_scholes.py:37-101 can generate synthetic C/P
- **Gap:** Needs smile interpolation (an implied-vol solver exists: vol/implied.py:17, but only for scalar S/T) and an extrapolation policy (sign-off). Use scipy.integrate (quad/simpson) or np.trapz, never np.trapezoid (numpy floor 1.26).
- **Acceptance (as written in spec):** strip vs quadrature agreement within documented tol on synthetic chains

### VS.C06 OptionChain input schema + quote filtering

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 2 (schema unresolved §7)
- **Proposed path (spec):** `src/dlab/varswaps/conventions.py or shared core/chain.py`
- **Purpose:** Typed chain snapshot feeding fair_strike; data-quality gate (parity, zero/crossed bids, min OI)
- **Inputs:** (strike, expiry, call_mid, put_mid, F, r, q, asof) per spec; bid/ask needed for filtering
- **Outputs:** filtered strike ladder + diagnostics
- **Core equations / algorithm:** parity residual C − P − (S e^{−qT} − K e^{−rT}) (or e^{−rT}(F−K))
- **Depends on:** chain snapshot data model
- **Existing code:** diagnostics.py:12-67 rational_bounds_report. Its parity check at 61-65 uses S, q (no F) and a tol of max(tol, 1e-6·S), too tight for market mids. No SQL/Flask layer exists in the repo.
- **Gap:** Schema, filtering rules and a tolerance parameter on the parity gate. The spec's schema has mids only, but filtering needs bids. r/T are duplicated between the schema and the fair_strike signature.
- **Acceptance (as written in spec):** put-call parity check on every input chain; documented zero-bid/crossed rules

### VS.C07 Seasoned swap MTM + swap vega (mtm.py)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1 (payoff-limit behaviour) / Phase 2 with strip
- **Proposed path (spec):** `src/dlab/varswaps/mtm.py`
- **Purpose:** Value a swap mid-life from realized-to-date plus remaining fair strike; swap vega
- **Inputs:** VarSwapTerms, σ²_{0,t} (annualized over the n_t elapsed obs), K²_{t,T} (remaining fair strike), r, t, T, n_t, N_exp
- **Outputs:** V_t ($), swap vega ($ per vol pt), measure labels (realized P, strike Q)
- **Core equations / algorithm:** V_t = N_var e^{−r(T−t)}[(n_t/N_exp)σ²_{0,t} + ((N_exp−n_t)/N_exp)K²_{t,T} − K²_var]; vega = 2·K_{t,T}·N_var·((N_exp−n_t)/N_exp)·e^{−r(T−t)} per vol pt (derivative; a 1-vol-pt bump gives N_var(2σ+1)·w·DF). Raw-calculus vega per unit decimal σ = 100× this. Example: N_var=2500, half realized at 25, remaining fair 18, K=20, r=0 → V=186,250
- **Depends on:** Realized variance accrual (realized.py), Fair strike — VIX-style discrete strip (fair_strike.py), discount curve object
- **Existing code:** none
- **Gap:** New module. Specify that σ²_{0,t} uses A/n_t (not §3.1's A/N_exp), or the formula double-weights. The 'inception vega = N_vega exactly' identity holds only with r=0 or undiscounted vega. Calendar-T strip versus 252/N_exp realized annualization must be reconciled. Choose the discount curve source.
- **Acceptance (as written in spec):** V_0 = 0 when K_var = K_{0,T}; inception vega = N_vega (r=0) / N_vega·e^{−rT} (r≠0); expiry limit reproduces V_T payoff

### VS.C08 BS vanilla vega

- **Status / kind:** `implemented` · established_method · spec priority: Phase 1 test
- **Proposed path (spec):** `reuse dlab.models.black_scholes`
- **Purpose:** Vega for strip, simulation, book aggregation
- **Inputs:** S,K,T,r,σ,q
- **Outputs:** raw vega per unit σ
- **Core equations / algorithm:** ν = S e^{−qT} √T φ(d1); d1 = [ln(S/K)+(r−q+σ²/2)T]/(σ√T); identical for calls/puts; /100 per vol pt
- **Existing code:** black_scholes.py:91-92 (vega same for both rights), opt-in greeks=True; degenerate T/σ → 0 at 55, 93-99
- **Gap:** None. Only a §9 FD-vs-analytic vega test and call/put equality test should be added if absent.
- **Acceptance (as written in spec):** call/put vega equality; closed form vs finite difference

### VS.C09 Delta-hedged option P&L ledger (hedging_sim.py)

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/varswaps/hedging_sim.py`
- **Purpose:** Demonstrate gamma-vs-theta (variance-denominated) P&L under GBM at σ_real vs σ_imp
- **Inputs:** S0, σ_real, (μ drift — not in spec), r, q, option spec, σ_imp, rebalance freq, n_paths, seed/Generator
- **Outputs:** per-path ledger: gamma term, theta/allowance term, carry/financing, residual; summary stats with SE
- **Core equations / algorithm:** dΠ ≈ ½ Γ S² [(ΔS/S)² − σ²_imp Δt] (r=q=0, or with financed hedge); E[P&L] ≈ ½ E[∫ e^{−rt} Γ_imp S² dt]·(σ²_real − σ²_imp). Verified: ATM call, T=0.25, 252 steps, 20k paths: σr=25/σi=20 mean P&L 0.9939 vs formula 0.9950; 15/20: −0.9943 vs −0.9938
- **Depends on:** BS vanilla vega, GBM path engine, higher-order BSM Greeks (optional, for residual attribution)
- **Existing code:** building blocks only: monte_carlo.gbm_paths (monte_carlo.py:134-143) does exact log stepping but needs a Generator (not a seed), has drift r−q only and excludes S0. BS delta/gamma/theta at black_scholes.py:72-99 (theta is calendar dV/dt). No hedge ledger anywhere (grep delta.?hedg/rebalanc: none).
- **Gap:** Ledger, P-drift parameter, financing/carry terms when r,q≠0, near-expiry gamma policy, and the residual/discretization error report. Accept seed or Generator via the monte_carlo._rng idiom.
- **Acceptance (as written in spec):** mean P&L matches ½E[∫ΓS²](σ²_real−σ²_imp) in sign and magnitude within MC error; error report vs rebalance frequency

### VS.C10 Log-contract replication demo

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/varswaps/hedging_sim.py`
- **Purpose:** Show static short log contract + dynamic 2/(T S_t) shares replicates realized variance
- **Inputs:** simulated paths, T, rebalance grid, (r, q)
- **Outputs:** replicated variance vs discrete RV vs σ²; error vs Δt; error vs strike-grid density (Fig 4)
- **Core equations / algorithm:** (2/T)[Σ_t ΔS_t/S_t − ln(S_T/S_0)] → (1/T)∫σ²dt, with left-point S_t and r=q=0. With r,q≠0 use excess returns and ln(S_T/F). Discrete: 2(R−ln(1+R)) − ln²(1+R) ≈ R³/3 per step. Verified: rms error vs Σln² = 8.6e-4, 2.0e-4, 4.1e-5, 4.1e-6 at n = 12, 52, 252, 2520 (O(Δt)); vs σ² = 1.6e-2 … 1.1e-3 (O(√Δt))
- **Depends on:** GBM path engine
- **Existing code:** gbm_paths monte_carlo.py:134
- **Gap:** New code. State which target the convergence rate refers to.
- **Acceptance (as written in spec):** replication error → 0 at documented rate (O(Δt) vs discrete RV; O(√Δt) vs σ²)

### VS.C11 Vol-swap convexity adjustment (convexity.py)

- **Status / kind:** `missing` · heuristic · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/varswaps/convexity.py`
- **Purpose:** Approximate K_vol from K_var and Var(σ²_R); labeled model-dependent
- **Inputs:** K_var (vol pts), Var(σ²_R) under Q (from Heston sim or user)
- **Outputs:** K_vol approx, model_dependent=True, measure Q, model tag
- **Core equations / algorithm:** E√X ≈ √E[X] − Var(X)/(8E[X]^{3/2}) ⇒ K_vol ≈ K_var − Var(σ²_R)/(8K_var³) (vol/var pts). Heston check (κ=2, θ=v0=0.04, T=1): ξ=0.4 Taylor 19.06 vs MC 19.18; ξ=0.8 16.32 vs 17.55; ξ=1.2 11.63 vs 15.94
- **Depends on:** Heston path simulator exposing integrated variance, calibration harness, Fair strike — VIX-style discrete strip (fair_strike.py)
- **Existing code:** heston.price_mc (heston.py:151-200) returns only option prices. It exposes neither v paths nor integrated variance. No calibration harness exists.
- **Gap:** Needs either a Heston path simulator that returns ∫v dt or the closed-form CIR mean/variance of integrated variance (an analytic alternative). Needs calibrated Q params (calibration harness is Phase 2 in ROADMAP). Use the MC E[√X] as the reference rather than the Taylor value.
- **Acceptance (as written in spec):** K_vol ≤ K_var across a Heston grid; adjustment → 0 as ξ → 0; Taylor vs MC E[√X] error quantified

### VS.C12 Jump-bias diagnostic (strip vs expected QV under Merton)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/varswaps/fair_strike.py or diagnostics`
- **Purpose:** Quantify the log-contract replication bias under jumps
- **Inputs:** Merton params (σ, λ, μ_j, δ), r, q, T, strike grid
- **Outputs:** strip variance, E^Q[QV], bias
- **Core equations / algorithm:** strip − E[QV] = 2λE[e^Y − 1 − Y − Y²/2] = λ[2(m−1−μ_j) − μ_j² − δ²], m = e^{μ_j+δ²/2}; E[QV] = σ² + λ(μ_j²+δ²). Verified: λ=.5, μ_j=−.05, δ=.15, σ=.2 → strip 0.051993 (merton.price + MFIV) vs theory 0.051991 vs E[QV] 0.0525 (strip LOW); μ_j=+.05 → strip 0.053167 > 0.0525
- **Depends on:** model-free implied variance, Merton jump pricer
- **Existing code:** merton.price series (merton.py:57-139) + measures MFIV already reproduce it. merton.price_mc is exact-terminal only (142-182), with no path simulator.
- **Gap:** Analytic comparison is feasible now. A 'simulated expected realized variance' needs a jump path simulator, which is optional.
- **Acceptance (as written in spec):** sign/order documented: third order in jump size, strip < E[QV] for negative jumps

### VS.C13 Cap feature stub

- **Status / kind:** `missing` · heuristic · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/varswaps/conventions.py + mtm.py`
- **Purpose:** Flag/price capped variance swaps (cap = option on variance; not model-free)
- **Inputs:** cap flag, cap level (default (2.5K_var)²)
- **Outputs:** payoff min(σ²_R, cap) − K²; model-dependent label
- **Core equations / algorithm:** V_T = N_var(min(σ²_R, (2.5K_var)²) − K²_var)
- **Depends on:** Vol-swap convexity adjustment (convexity.py)
- **Existing code:** none
- **Gap:** Whole feature; pricing needs a vol-of-vol model
- **Acceptance (as written in spec):** uncapped limit equals plain swap

### VS.C14 Swap-vega feed into exposure engine

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 3
- **Proposed path (spec):** `Phase-3 exposure engine`
- **Purpose:** Aggregate var-swap vega (2σN_var, level-dependent) with option vega
- **Inputs:** positions incl. var swaps
- **Outputs:** bucketed vega
- **Core equations / algorithm:** vega_swap = 2σN_var·w·DF (not constant; re-evaluate per scenario)
- **Depends on:** exposure aggregation, Seasoned swap MTM + swap vega (mtm.py)
- **Existing code:** core/instruments.py:32-38 Position.instrument is Option\|None only; the PricingResult/GreekVector contract (core/result.py) and dlab.price dispatch (api.py:25-67) are Option-only
- **Gap:** Instrument union or protocol for non-option instruments. Vega unit is raw per unit σ in the repo vs per vol point in the spec. A var swap does not fit price(option, market)->PricingResult.
- **Acceptance (as written in spec):** var-swap vega not aggregated as a constant

### VS.C15 VRP time-series tie-in

- **Status / kind:** `partial` · project_extension · spec priority: Phase 4
- **Proposed path (spec):** `Phase 4 research script / measures`
- **Purpose:** Strip strike minus subsequently realized variance (Q vs P seam)
- **Inputs:** historical strip strikes and later realized variance
- **Outputs:** VRP series (var pts and vol pts) with provenance
- **Core equations / algorithm:** VRP_t = K²_var,fair(t, t+τ) − σ²_R(t, t+τ) (ex-post) or − E^P forecast (ex-ante)
- **Depends on:** model-free implied variance, Realized variance accrual (realized.py), GARCH filter (P forecast)
- **Existing code:** measures.variance_risk_premium (measures.py:235-265) takes two scalar DECIMAL variances and returns vrp_vol_points = 100(√Q − √P)
- **Gap:** Time alignment, overlapping windows, data. Units differ: var pts vs decimals.
- **Acceptance (as written in spec):** labels Q strip vs P realized

### VS.C16 Figures 1–5

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `sandbox/ or docs figure scripts (unspecified)`
- **Purpose:** Payoff convexity, strip weights, gamma P&L histograms, replication convergence, Jensen gap
- **Inputs:** module outputs, synthetic chains/paths, Heston sims
- **Outputs:** 5 figures
- **Core equations / algorithm:** see §4
- **Depends on:** plotting layer, Delta-hedged option P&L ledger (hedging_sim.py), Log-contract replication demo, Vol-swap convexity adjustment (convexity.py)
- **Existing code:** no plotting code; matplotlib not in pyproject deps
- **Gap:** Plotting layer. Figure 2's 'per-strike dollar gamma flatness' is mis-specified: what is flat is the 1/K²-weighted portfolio's total dollar gamma as a function of S.
- **Acceptance (as written in spec):** figures regenerate from module code alone

### VS.C17 variance-swaps-reference.md + CHANGELOG entry

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 4
- **Proposed path (spec):** `docs/variance-swaps-reference.md`
- **Purpose:** Plain-English + math reference doc
- **Inputs:** module + papers
- **Outputs:** doc
- **Existing code:** not on ROADMAP.md (no match for 'variance-swaps'); docs/p-vs-q-measures.md §4.3 covers MFIV/VRP only
- **Gap:** Write doc; add to ROADMAP/INDEX
- **Acceptance (as written in spec):** reference file reviewed

### VS open questions recorded by the spec

- [medium] New subpackage dlab/varswaps/ vs extending dlab.measures — *spec default:* new subpackage dlab/varswaps/ (recommendation: subpackage for swap mechanics, but extend measures.model_free_implied_variance with F= input + contributions instead of duplicating §3.4)
- [high] Annualization A and observation conventions (A=252, N_exp fixed at trade date, close-to-close; N vs N_exp on disruption days) — *spec default:* A=252, N_exp fixed at trade date, close-to-close
- [high] Exact output units of measures MFIV (decimal vs variance points) — *spec default:* unresolved in spec; RESOLVED by source: decimal annualized variance per unit T (measures.py:221-224)
- [high] Option-chain schema and quote filtering (zero bids, crossed markets, min OI, CBOE two-zero-bid stop) — *spec default:* none; schema 'whatever the SQL layer serves' (no SQL layer exists)
- [high] Wing extrapolation policy (truncate-and-report vs flat-vol vs fitted smile) — *spec default:* leaning truncate-and-report with wing-contribution diagnostics
- [medium] Caps on realized variance in target contracts — *spec default:* contract feature flag required; cap default (2.5K)²
- [medium] Discount curve source (box rates vs Treasury/OIS) — *spec default:* project learnings favor traded funding (box rates); unconfirmed
- [medium] Whether Demeterfi/Neuberger/current CBOE paper alter §3.4 term definitions — *spec default:* read before Phase 2; update §3.4
- [low] VIX-style discrete estimator as production, quadrature-on-smile as cross-check — *spec default:* yes (proposed)
- [medium] Brockhaus-Long Taylor + Heston as vol-of-vol engine — *spec default:* yes (proposed), labeled model_dependent
- [low] Near-expiry gamma capping policy in simulator — *spec default:* cap or exclude last steps, documented
- [high] (added) Strip annualized by calendar T vs realized by A/N_exp: which basis the MTM/fair strike uses — *spec default:* not addressed
- [high] (added) Core API units: vol/variance points (spec) vs decimals + raw-calculus Greeks (repo contract core/result.py:3-7) — *spec default:* spec uses vol points in core
- [medium] (added) Is vega notional / swap vega discounted? (inception identity) — *spec default:* claims vega = N_vega exactly
- [medium] (added) How a variance swap enters Position/PricingResult/exposure aggregation (Option-only today) — *spec default:* not addressed
- [medium] (added) Single-stock chains are American: de-Americanization or restrict to European (index) chains for the strip — *spec default:* not addressed
- [low] (added) Hedging sim P-measure drift μ and financing when r,q≠0 — *spec default:* spec lists S0, σ_real, r, q only

**VS Data requirements:**

- Underlying close-price series: synthetic GBM/Heston/Merton paths suffice for Phases 1-3
- Option chain snapshots (strike, expiry, bid/ask, mid, F, r, q, asof): synthetic BS/Heston/Merton chains suffice for convergence, reconciliation and jump-bias tests; none available locally
- CBOE VIX white-paper worked example (strike tables, bids/asks, rates, T in minutes): must be fetched; tables can be transcribed into a test fixture
- Discount curve (box-implied / Treasury / OIS): unresolved; flat r is fine for synthetic tests
- Contract terms (dates, N_exp, A, cap): synthetic fixtures; a business-day/holiday calendar is needed if N_exp comes from dates
- Papers not in repo: Demeterfi-Derman-Kamal-Zou 1999, Neuberger 1994, Carr-Wu 2009, Brockhaus-Long 2000, current CBOE VIX methodology
- Phase 4 VRP series: historical chains plus realized prices (real data required; not available)

**VS Packages:**

- numpy (>=1.26; use np.trapz or scipy.integrate, never np.trapezoid)
- scipy (integrate.quad/simpson, interpolate, stats.norm)
- matplotlib (Phase 4 figures; not in pyproject dependencies)
- pandas (SQL/Flask boundary only; not a declared dependency)
- optional: exchange/holiday calendar library if N_exp comes from dates (else numpy.busday_count with an explicit holiday list)
- pytest

**VS Figures:**

- Fig 1 Payoff convexity: N_var(σ²−K²) vs N_vega(σ−K) tangent, gap N_var(σ−K)² annotated
- Fig 2 Strip weights: 1/K² and discrete ΔK_i/K_i² bars; overlay of the weighted portfolio's dollar gamma vs S (spec says per-strike; should be portfolio total)
- Fig 3 Gamma P&L histograms under GBM at σ_real vs σ_imp for several gaps, converging to ½∫ΓS²(σ²_real−σ²_imp)dt
- Fig 4 Replication convergence: log-contract error vs rebalancing frequency and vs strike-grid density
- Fig 5 Jensen gap K_var − K_vol vs vol-of-vol under Heston (Phase 3)

**VS Strategy / backtest risks:**

- Hedging sim timing: delta/gamma must be computed from S_t at the step start (non-anticipating). This is implied but not stated; the log-contract sum also needs left-point S_t.
- Hedging sim measure: the spec gives only r, q (no P drift μ), so 'realized' paths are effectively simulated under Q. The pathwise identity holds, but the mean P&L depends on drift via the path of ΓS². Not addressed.
- Transaction costs, bid/ask on hedge trades and discrete-dividend effects are not addressed. Financing/carry is mentioned ('book hedge trades and carry') but not specified for r, q ≠ 0.
- Discrete rebalancing error ~√Δt in P&L std and near-expiry gamma blow-up: addressed (report error, cap or exclude the last steps).
- Strip uses mids. There is no bid/ask cost, and the zero-bid/crossed-quote filtering policy is unresolved. Wing truncation biases low on skewed chains (addressed as a risk). Coarse strike spacing biases high (not addressed).
- Asynchronous quote timing (option close vs underlying close, settlement vs close) is not addressed. The forward should be parity-implied from the chain rather than S·e^{(r−q)T}.
- Jumps bias the strip vs expected QV (addressed as a flag; third-order and quantifiable analytically). Caps break model-freeness (addressed as a flag).
- American single-stock options in the strip violate the European assumption: not addressed.
- Phase-4 VRP series: look-ahead if realized variance over [t, t+τ] is used before t+τ. Overlapping windows produce autocorrelated samples needing HAC inference. Calendar-vs-trading-day annualization mismatch. Survivorship bias for single-name universes. None of these is addressed.
- Treating the Taylor vol-swap adjustment as exact: addressed as a risk; the MC shows a 1.2-4.3 vol pt understatement at ξ = 0.8-1.2.

**VS Conventions:**

- Log returns r_i = ln(S_i/S_{i−1}), close-to-close; NO mean subtraction; divisor N_exp (contract-fixed), not N−1
- Annualization A = 252 (proposed); realized variance scaled ×1e4 to variance points
- K_var in vol points (20 = 20%); variance points = vol pts² (400); N_var $/variance pt, N_vega $/vol pt; N_vega = 2K·N_var
- Payoff receiver-of-realized: N_var(σ²_R − K²_var), paid at T, discounted e^{−r(T−t)} (continuous r; curve source unresolved)
- Strip T in years (calendar, CBOE uses minutes/525,600) vs realized N_exp/A trading-day basis: mismatch not addressed
- Measure labels: strip/fair strike = Q; realized = P; vol-swap convexity = model-dependent (provenance rule)
- Existing measures MFIV: inputs K, call_prices, S, T, r, q, put_prices; forward = S e^{−qT}/e^{−rT}; output decimal annualized variance + implied_vol decimal, 'measure': 'Q'; VRP vol points = 100(√Q − √P)
- Repo Greeks: raw calculus (vega per unit decimal σ, theta = calendar dV/dt per year, negative for long options); display scaling only at presentation layer. Spec swap vega is $ per vol point (= raw/100)
- BS vega ν = S e^{−qT}√T φ(d1), identical for calls/puts (black_scholes.py:92)
- Determinism: stochastic code takes seed or numpy Generator (monte_carlo._rng idiom); gbm_paths requires a Generator
- numpy+scipy only in core; pandas only at SQL/Flask boundary; never np.trapezoid (numpy floor 1.26)

**VS Validation targets:**

- Notional round trip; N_vega = 2K·N_var (100k, K=20 → 2,500)
- Linearization gap = N_var(σ−K)²; exact payoff ≥ tangent, equality at K
- 3-day realized variance golden ([100,101,99,100], A=252 → 504.04 var pts)
- Sub-period additivity (own-count annualization)
- V_0 = 0 at fair strike; inception vega = N_vega (r=0) or N_vega·e^{−rT}; expiry MTM = payoff
- BS vega call=put and analytic vs finite difference
- Flat-vol synthetic chain: strip → σ² as grid densifies/widens (non-monotone: coarse grid high, truncated grid low)
- Strip identical to measures MFIV on identical inputs (after ×1e4)
- CBOE white-paper worked example within documented tolerance (data must be fetched; xfail until available)
- Gamma P&L simulated mean vs ½E[∫ΓS²](σ²_r−σ²_i) within MC error
- Log-contract replication error O(Δt) vs discrete RV, O(√Δt) vs σ²
- Jensen: K_vol ≤ K_var across Heston grid; adjustment → 0 as ξ → 0; Taylor vs MC E[√X] error table
- Merton jump bias = λ[2(m−1−μ_j) − μ_j² − δ²] (e.g. −0.000509 at λ=.5, μ_j=−.05, δ=.15)
- Fair strike weakly increasing in any OTM option price; realized variance ≥ 0

## RV — Rough Volatility (RFSV)

Spec: `specs/SPEC_ROUGH_VOLATILITY.md` · Plan phase(s): P6

Spec for a new P-measure package dlab/roughvol implementing Gatheral-Jaisson-Rosenbaum (2014) "Volatility is Rough". It covers: estimating (H, ν) by the m(q,Δ) moment-scaling regression on daily realized variance; exact fGn/fBM simulation (Davies-Harte with Cholesky fallback), plus fOU/RFSV volatility and price paths; the fOU autocovariance (E10) from its spectral form; the one-parameter RFSV log-variance forecast kernel (E11) with the lognormal variance correction (E12); AR(5)/AR(10) Yule-Walker and HAR benchmarks; a rolling 500-day backtest reporting the paper's P ratio; spurious-long-memory diagnostics (V(t) scaling, fractional differencing d=0.4, Bartlett-band ACF); and the Appendix C proxy-smoothing bias closed form (Table C.1, the only exact numeric target). None of this exists in src/dlab today; the only code that touches it is measures.variance_risk_premium, which takes a P-forecast as input. Independent numeric checks: the kernel normalization, c(H), f(θ) and Table C.1 (0.263/0.161, 0.230/0.184) all check out. E10 as printed is wrong: the exponent should be u^(2H−2), and that closed form only converges for H>½. Data is the main blocker: the Oxford-Man Realized Library has been discontinued and no RV source has been chosen. Synthetic data is enough for every phase except the real-data acceptance checks. Gating decisions are in §7.3/§10.4 (data source, kernel truncation, static vs rolling H, build order, HAR convention, statsmodels).

### RV.C01 fbm.py — fGn/fBM covariance + exact simulators

- **Status / kind:** `missing` · established_method · spec priority: Phase 1 (first deliverable)
- **Proposed path (spec):** `src/dlab/roughvol/fbm.py`
- **Purpose:** E15 covariance, fGn autocov, Davies-Harte circulant embedding with Cholesky fallback; driver for all simulation; reusable for rough Bergomi
- **Inputs:** n, H∈(0,1), grid spacing h, rng (Generator\|int), fallback flag
- **Outputs:** fGn increments (exposed) and fBM levels, np.ndarray
- **Core equations / algorithm:** Cov(W_t,W_s)=½(t^{2H}+s^{2H}−\|t−s\|^{2H}); γ(k)=½(\|k+1\|^{2H}−2\|k\|^{2H}+\|k−1\|^{2H}); ρ(1)=2^{2H−1}−1; DH: circulant c=[γ0..γn,γ_{n−1}..γ1], λ=FFT(c)≥0 check, x=Re FFT(√(λ/m)·(Z1+iZ2))[:n]; grid spacing h ⇒ scale by h^H
- **Depends on:** numpy.fft or scipy.fft
- **Existing code:** none; RNG idiom to reuse: src/dlab/models/monte_carlo.py:28-29 (_rng), heston.py:173, merton.py:158
- **Gap:** Entire module. Note: DH eigenvalues for fGn were verified ≥0 for H∈{0.02..0.45}, n=4096 (min 1.4e-5 at H=0.02), so the fallback is rarely needed; Cholesky jitter still needed near H→0. Must expose fGn and accept arbitrary h (§5.6 hook).
- **Acceptance (as written in spec):** sample autocov vs E15 within SE; lag-1 corr ≈ 2^{2H−1}−1 (H=0.14: −0.3929; my 200k-sample DH check gave −0.3895); E1 moment scaling q∈{1,2,3} with K_q; Cholesky vs DH equal in distribution (KS); eigenvalue-failure path raises unless fallback='cholesky'

### RV.C02 scaling.py — m(q,Δ) estimator and (H,ν) fit (ScalingFit)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/roughvol/scaling.py`
- **Purpose:** Paper-literal offset-averaged m(q,Δ), per-q OLS of log m on log Δ, Ĥ=ζ2/2, ν̂ from q=2 intercept, monofractality diagnostic, proxy metadata
- **Inputs:** log_sigma array (positional daily), q_grid {0.5,1,1.5,2,3}, delta_grid 1..30, proxy metadata (δ, estimator)
- **Outputs:** m[Q,D] matrix; ScalingFit(ζ_q, intercepts, SEs, R², H, nu, nu_scale='log_sigma', grids, proxy meta, monofractality slope)
- **Core equations / algorithm:** m(q,Δ)=mean over offsets j<Δ of (1/N_j)Σ\|logσ_{j+kΔ}−logσ_{j+(k−1)Δ}\|^q; log m=ζ_q log Δ+b_q; Ĥ=ζ_2/2; ν̂=exp(b_2/2) (log σ scale); on log RV increments: ν=½exp(b_2/2); intercept_q ≈ log(K_q ν^q), K_q=2^{q/2}Γ((q+1)/2)/√π; monofractality: no-intercept OLS ζ_q on q
- **Depends on:** fbm (tests), adapters
- **Existing code:** OLS pattern only: src/dlab/statarb/hedge_ratios.py:53-71 (y~x lstsq, beta_se only, no intercept SE)
- **Gap:** Entire module, including an OLS helper that returns slope and intercept SEs and R². Guards: R²<0.95 warn; Ĥ∉(0.02,0.45) refuse to forecast without override; Δ≥T/10 exclude. My check: offset-average and overlapping shortcut differ by at most 3e-4 relative (T=3500).
- **Acceptance (as written in spec):** closed-loop recovery, H∈{0.10,0.14,0.30}, ν=0.3, T=3500, 100 seeds, measured tolerance documented (my run: sd 0.008/0.010/0.016, max\|err\| 0.021/0.025/0.038, ν̂ mean 0.3005); m(q,Δ)·Δ^{−qH}≈K_q ν^q; ν scale conversion test (log σ vs log RV ⇒ ν×2, slope unchanged); real series: R²≥0.95 per q, Ĥ in (0.06,0.20) or reported as a finding

### RV.C03 rfsv.py — fOU/RFSV/price simulation, E10 autocovariance, model m(2,Δ)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/roughvol/rfsv.py`
- **Purpose:** Simulate log-vol as fOU (Euler drift + exact fGn), σ=exp(X), price paths; exact fOU covariance from spectral integral; model curves for Fig 3.4
- **Inputs:** n_days, H, nu (log σ), m, alpha, x0, rng, steps_per_day=1, optional corr stub (None)
- **Outputs:** sigma path, optional price path; fou_autocov(Δ,H,ν,α); m2_model(Δ)
- **Core equations / algorithm:** X_{n+1}=X_n+ν(W^H_{(n+1)δt}−W^H_{nδt})+αδt(m−X_n); P_{n+1}=P_n(1+σ_n√δt U_n), U iid N(0,1) ⟂ W^H; Cov(Δ)=K∫_R e^{iΔx}\|x\|^{1−2H}/(α²+x²)dx, K=ν²Γ(2H+1)sin(πH)/(2π); Var=½ν²α^{−2H}Γ(2H+1)=ν²H(2H−1)Γ(2H−1)α^{−2H}; m(2,Δ)=2(Var−Cov); Ref params H=0.14, ν=0.3, m=X0=−5, α=5e−4
- **Depends on:** fbm
- **Existing code:** none (monte_carlo.py has only GBM terminal/Asian paths)
- **Gap:** Entire module. Implement Cov with quad(weight='cos') on [1,∞) plus a regular part on [0,1]. Bias closed loop needs steps_per_day>1 so a daily-average proxy can be formed; the spec default of 1 cannot run it. The stationary-variance test with α=5e−4 needs a burn-in far beyond 1/α=2000 days, so use a larger α for that test.
- **Acceptance (as written in spec):** Cov>0; Var−Cov→½ν²Δ^{2H} as α→0 (my check: ratio 1.0000/1.0000/0.9996 at α=1e−3 for Δ=1/5/20); Fig 3.4 FSV(H=.53,α=.5) vs RFSV(H=.14,α→0) separation; Prop 3.1: sup\|X_t−X_0−νW^H_t\| shrinks with α; Euler fOU long-run variance ≈ ½ν²α^{−2H}Γ(2H+1)

### RV.C04 forecast.py — RFSV kernel weights (E11), log-var and variance forecasts (E12)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/roughvol/forecast.py`
- **Purpose:** One-parameter (H) power-law weighted average of past log RV; variance forecast with lognormal convexity correction
- **Inputs:** s-history (log RV, most recent last), H, horizon Δ (days), truncation (K or r), renormalize=True, nu_log_sigma for E12
- **Outputs:** ForecastResult(log-var, var, horizon, H, ν, truncation config, truncated mass, renormalized flag)
- **Core equations / algorithm:** E[s_{t+Δ}\|F_t]=(cosHπ/π)∫_0^∞ s_{t−Δu}/((u+1)u^{H+½})du; ∫_0^∞du/((u+1)u^{H+½})=π/cos(Hπ); w_k=(cosHπ/π)∫_{k/Δ}^{(k+1)/Δ}…du; exact closed form (my derivation, verified 1e−14): cumulative normalized mass W(x)=I_{x/(1+x)}(½−H,½+H) (scipy.special.betainc) ⇒ w_k=W((k+1)/Δ)−W(k/Δ); σ̂²=exp(ŝ+2cν²Δ^{2H}), c=Γ(3/2−H)/(Γ(H+½)Γ(2−2H)) via gammaln
- **Depends on:** scaling (ν̂ provenance only, plain floats)
- **Existing code:** none
- **Gap:** Entire module. Recommend betainc closed form over per-bucket quad: exact, no singularity handling, makes the normalization test trivial. Truncation default is undecided: mass ≥0.95 needs r≈30.4 (H=.14) or 46.5 (H=.10), i.e. K=608 or 930 days at Δ=20, longer than the 500-day backtest burn-in. Bucket alignment (left-closed vs centered) is unspecified; in my sim centered buckets cut Δ=1 MSE from 0.786 to 0.760 (exact discrete BLUP 0.749). H=½ must raise.
- **Acceptance (as written in spec):** Σw=1 after renormalize; raw untruncated sum×cosHπ/π→1 to 1e−10 (my quad check: ≤1e−13); constant-series fixed point exact; w_k>0, decaying beyond bucket 0; c(½−ε)→1; c(0.14)=0.694708, c(0.10)=0.639696; H→0 kernel → 1/(π(u+1)√u); H=½ raises

### RV.C05 benchmarks.py — AR(p) Yule-Walker, HAR (paper-literal + Corsi flag)

- **Status / kind:** `missing` · established_method · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/roughvol/benchmarks.py`
- **Purpose:** Benchmarks for Table 5.1/5.2 horse race
- **Inputs:** y (log RV or RV), p∈{5,10}, horizon Δ, convention ('paper'\|'corsi')
- **Outputs:** coefficients, forecasts
- **Core equations / algorithm:** AR: ŷ_{t+Δ}=K0^Δ+Σ_{i=0..p}C_i^Δ y_{t−i} (as printed: p+1 terms); HAR paper: ŷ_{t+Δ}=K0+C0 y_t+C5(1/5)Σ_{i=0..5}y_{t−i}+C20(1/20)Σ_{i=0..20}y_{t−i}; Corsi: 1/5 over 5, 1/22 over 22; Levinson-Durbin on demeaned series
- **Existing code:** none (lstsq usage in statarb/hedge_ratios.py:61)
- **Gap:** Entire module. The spec does not say how horizon-specific AR coefficients C^Δ are obtained (iterated one-step Yule-Walker vs direct projection on lag-Δ autocovariances); Levinson-Durbin as described yields only one-step coefficients. R ar() defaults to AIC order selection.
- **Acceptance (as written in spec):** YW vs fixture or statsmodels oracle (if approved); HAR coefficient recovery on synthetic; the two conventions produce different regressor matrices; white noise ⇒ coefs≈0, OOS P≈1

### RV.C06 evaluate.py — rolling backtest harness, P ratio, BacktestTable

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/roughvol/evaluate.py`
- **Purpose:** Rolling 500-day re-fit of AR/HAR, static whole-sample H for RFSV, Δ∈{1,5,20}, P-ratio tables in Table 5.1/5.2 layout; generic callable model interface (GARCH wrapper hook)
- **Inputs:** series, models (history→forecast callables), horizons, window=500
- **Outputs:** BacktestTable (asset, horizon, model) + look-ahead metadata
- **Core equations / algorithm:** P=Σ_{k=500..N−Δ}(y_{k+Δ}−ŷ_{k+Δ})²/Σ(y_{k+Δ}−ȳ)², ȳ whole-period mean
- **Depends on:** forecast, benchmarks, adapters, GARCH filter (optional external)
- **Existing code:** none; closest is the rolling loop in statarb/hedge_ratios.py:106-124 and the no-look-ahead Kalman init at hedge_ratios.py:165
- **Gap:** Entire module. Training-pair rule needed: at forecast origin k only use pairs with target index ≤k (not stated). Rolling-H option behind a flag. Should probably share or align with the VOLFORECAST spec's evaluation harness (QLIKE/MZ/DM).
- **Acceptance (as written in spec):** perfect foresight ⇒ P=0; ȳ forecast ⇒ P=1; on RFSV-sim data RFSV beats AR/HAR at Δ=20 across seeds (my 4-seed run: RFSV 0.787/0.434/0.800/0.356 vs HAR 0.844/0.488/0.828/0.381; HAR vs AR10 ordering mixed; RFSV worst at Δ=1 in all 4 seeds)

### RV.C07 roughvol diagnostics.py — V(t) scan, fracdiff, ACF + Bartlett bands, covariance-structure checks

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 4
- **Proposed path (spec):** `src/dlab/roughvol/diagnostics.py`
- **Purpose:** Spurious-long-memory demos (Fig 4.1/4.2) on data and matched simulation; Fig 3.1-3.3 checks (Cov vs Δ^{2H}, log E[σσ] vs Δ^{2H})
- **Inputs:** rv / log σ series, t_max=100, d=0.4, max_lag, Ĥ
- **Outputs:** V(t) slope + OLS; fracdiff series; ACF with SE bands; autocov regressions
- **Core equations / algorithm:** V(t)=Var[Σ_{window t} RV] (overlapping), regress log V on log t (paper 1.86 ⇒ γ=2−1.86=0.14); π0=1, π_j=π_{j−1}(j−1−d)/j; SE(ρ̂_k)=√((1+2Σ_{j<k}ρ̂_j²)/N); Cov regressed on Δ^{2H}, never log Δ
- **Depends on:** rfsv (matched simulation), scaling (Ĥ)
- **Existing code:** name overlap with existing src/dlab/diagnostics.py (Merton rational_bounds_report), different namespace
- **Gap:** Entire module. iid fixture target slope = 1 (the §9.1 text first says 2, then corrects itself).
- **Acceptance (as written in spec):** fracdiff weight recursion; Bartlett SE formula; iid V(t) slope≈1; paired data/simulation plots

### RV.C08 bias.py — Appendix C f(θ), m^δ(2,Δ), Table C.1

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2 (first item in Phase 2 per §10.1)
- **Proposed path (spec):** `src/dlab/roughvol/bias.py`
- **Purpose:** Closed-form proxy-smoothing bias; the only exact numeric replication target; bias context attached to every Ĥ
- **Inputs:** θ=δ/Δ∈(0,1], H, α_fss, Δ grid
- **Outputs:** f(θ), m^δ(2,Δ), table_c1() dict
- **Core equations / algorithm:** m^δ(2,Δ)=α²Δ^{2H}f(θ); f(θ)=[(1+θ)^{2H+2}−2−2θ^{2H+2}+(1−θ)^{2H+2}]/((2H+1)(2H+2)θ²); f(1)=(2^{2H+2}−4)/((2H+1)(2H+2)); small θ: f≈1−2θ^{2H}/((2H+1)(2H+2))
- **Existing code:** none
- **Gap:** Entire module (pure closed form + OLS). The bias context must be computed on the grid actually used for estimation (Δ=1..30), not the Table C.1 grid (1..100): on 1..30 the bias is H 0.168/0.202 and α 0.258/0.221 for δ=1/24 and 1/3.
- **Acceptance (as written in spec):** Table C.1 to 3 dp: (0.300,0.140),(0.263,0.161),(0.230,0.184) — reproduced in my check: 0.2626/0.1612, 0.2296/0.1842; f monotone ↓, f(1)=0.29358 at H=0.14, f→1 (slowly) as θ→0

### RV.C09 adapters.py — pandas⇄numpy RV schema, NaN/zero policy, loader hook

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1 (CSV loader only; SQL stub)
- **Proposed path (spec):** `src/dlab/roughvol/adapters.py`
- **Purpose:** Validate date-indexed RV Series, drop NaN/≤0 with warnings, produce sigma/log_sigma/s arrays + metadata; future SQL loader
- **Inputs:** pd.Series DatetimeIndex unique monotone, RV≥0 daily-variance units
- **Outputs:** np arrays + metadata (asset, span, δ, estimator)
- **Core equations / algorithm:** σ=√RV; logσ=½log RV; s=log RV
- **Depends on:** chain/RV data model (generic realized-variance data model)
- **Existing code:** none; pyproject.toml dependencies = numpy, scipy only
- **Gap:** Adds pandas as a dlab dependency (needs an optional extra). Lags are positional, so dropping NaN days silently shifts lags; raise if T<10·maxΔ.
- **Acceptance (as written in spec):** round-trip test; small fixture; duplicate dates raise

### RV.C10 Rolling-H (look-ahead-free) forecast variant

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3 option; decision §10.4.5
- **Proposed path (spec):** `src/dlab/roughvol/evaluate.py (flag)`
- **Purpose:** Production-safe alternative to the paper's whole-sample H (and ν̂)
- **Depends on:** scaling, forecast
- **Gap:** Spec lists it only as a flag. Needs a minimum estimation window (≥300 obs per §6.1 rule), a refresh cadence, and must also roll ν̂ for E12.
- **Acceptance (as written in spec):** no data after t used at origin t (unit test with perturbed future)

### RV.C11 Figure suite + report driver

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `plots module (unspecified) + sandbox driver`
- **Purpose:** Replicate every replicable figure in §4 (2.1-2.7, 3.1-3.6, 4.1-4.2, C.1-C.2) from one seeded driver; markdown/HTML report; B.2 split-sample table
- **Depends on:** plotting layer, all roughvol modules
- **Gap:** dlab has no plotting layer and matplotlib is not a dependency. The spec's sandbox/ folder does not exist and is not in .gitignore.
- **Acceptance (as written in spec):** all 'Yes' figures render headless from one seed; report builds

### RV.C12 Test suite for roughvol

- **Status / kind:** `conflicts_with_existing` · infrastructure
- **Proposed path (spec):** `tests/ (spec, repo root) — repo convention is src/dlab/tests`
- **Purpose:** test_fbm, test_scaling, test_rfsv, test_forecast, test_benchmarks, test_evaluate, test_diagnostics, test_bias
- **Existing code:** pyproject.toml [tool.pytest.ini_options] testpaths=['src/dlab/tests']; existing tests src/dlab/tests/test_*.py
- **Gap:** Put the tests under src/dlab/tests (or add a testpaths entry), otherwise python -m pytest will not collect them. Do not use np.trapezoid (numpy≥2 only; the cause of the 4 current failures in test_measures.py).
- **Acceptance (as written in spec):** python -m pytest green with coverage over every roughvol module

### RV.C13 Docs: E10 verification note, A#/E# cross-refs, CHANGELOG

- **Status / kind:** `partial` · infrastructure
- **Proposed path (spec):** `docs/papers/2014-gjr-volatility-is-rough.md (renamed from rough_volatility_reference.md)`
- **Purpose:** Resolve the §3.4 caveat; docstrings cite labels; update the reference file
- **Depends on:** rfsv E10 implementation
- **Existing code:** docs/papers/2014-gjr-volatility-is-rough.md:124-141 (E1-E14 table; E10 at :137 carries the same u^(2−2H) typo); CHANGELOG.md:46 rename mapping
- **Gap:** The reference file has E1-E14 only (no E15), no A1-A7 assumptions ledger, no v0.2 marker and no changelog section. The E10 typo needs fixing there too.
- **Acceptance (as written in spec):** E10 note records the exponent fix (u^{2H−2}, H>½ only) and the spectral form as canonical

### RV open questions recorded by the spec

- [high] RV data source (§7.3.1): Oxford-Man Realized Library discontinued; options are in-house 5-min RV from internal intraday data, a vendor feed, or an archived OMI snapshot (provenance check) — *spec default:* none — must be designated before real-data Phase-1 acceptance; Phase 1 can proceed on simulation
- [high] Asset universe and H refresh cadence (§7.3.2): SPY/SPX presumed; static vs rolling H — *spec default:* SPY/SPX presumed; static H for paper replication only
- [high] Kernel truncation policy and renormalization (§10.4.3): mass≥0.95 long lookback vs paper r=1 short lookback — *spec default:* mass≥0.95, renormalize=True (Proposed). Note K=608–930 days at Δ=20 exceeds the 500-day burn-in
- [high] Static vs rolling H (and ν̂) beyond replication (§10.4.5) — *spec default:* static whole-sample (paper-literal), rolling behind a flag
- [medium] Overnight variance treatment; RV vs realized kernel (§7.3.3) — *spec default:* none
- [medium] Output conventions: annualization, vol vs variance units, report format (§7.3.4) — *spec default:* none (inputs unannualized daily)
- [medium] E10 transcription vs Cheridito et al. (2003) (§7.3.8) — *spec default:* implement from spectral form; printed closed form as cross-check only. My check: exponent should be 2H−2 and the form is valid for H>½ only
- [medium] History shorter than kernel truncation K — *spec default:* renormalize over available lags + warn
- [low] Build order: estimation-first vs forecaster-first (§7.3.7/§10.4.2) — *spec default:* estimation-first
- [low] HAR convention default (§10.4.4) — *spec default:* paper-literal, Corsi behind a flag
- [low] statsmodels approval (§7.3.6) — *spec default:* numpy Levinson-Durbin; statsmodels only as a test oracle if approved
- [medium] Integration interfaces: SQL/Flask loader for adapters; wrapping the desk GARCH(1,1) in evaluate (§7.3.5) — *spec default:* CSV loader + SQL stub; generic callable model interface
- [low] Fig 1.1/1.2 option-surface replication ever in scope (§7.3.9) — *spec default:* out of scope
- [low] NaN/≤0 RV policy; R² threshold; Ĥ guardrail (§7.2) — *spec default:* drop+warn; R²<0.95 warn; Ĥ∈(0.02,0.45) required to forecast
- [medium] NOT IN SPEC: horizon-specific AR coefficients — iterate the one-step YW AR or direct Δ-step projection; R ar() AIC order selection? — *spec default:* unspecified
- [medium] NOT IN SPEC: forecast target single-day σ²_{t+Δ} vs integrated variance over (t,t+Δ] (needed for VRP / PForecastProvider) — *spec default:* single-day (paper-literal)
- [low] NOT IN SPEC: kernel bucket alignment (left-closed [k/Δ,(k+1)/Δ) vs centered) — *spec default:* left-closed
- [medium] NOT IN SPEC: RV measurement-noise bias (biases Ĥ DOWN, opposite to the smoothing bias); should it be reported alongside the Appendix C context? — *spec default:* only the smoothing bias is attached
- [low] NOT IN SPEC: module/test location (top-level tests/ vs src/dlab/tests) and adding pandas/matplotlib as optional extras — *spec default:* tests/ and sandbox/ at repo root

**RV Data requirements:**

- Daily RV series (5-min RV or realized kernel), unannualized, date-indexed; ≥3,500 days ideal (paper 2000–2014). None available locally; source unresolved.
- Paper Tables 5.1/5.2: RV for SPX, FTSE, N225, GDAXI, FCHI (OMI vintage, now discontinued). Table B.1: ~21 indices. B.2: split-sample H.
- Out of scope: DAX/Bund QuantHouse tick data + UZ estimator; OptionMetrics SPX surface (Fig 1.1/1.2).
- Synthetic data is enough for: all fbm/rfsv tests, closed-loop H recovery, Table C.1 and Fig C.1/C.2 (pure closed form), kernel identities, benchmark/evaluate identities, simulated horse race, diagnostics on matched simulation.
- Real data needed only for: empirical Ĥ band check, Fig 2.x/3.x/4.x on data, P-ratio tables vs paper.
- Intraday-resolution simulation (steps_per_day>1) is needed for the daily-average-proxy bias closed loop.

**RV Packages:**

- numpy (core; fft for Davies-Harte)
- scipy.special (gammaln, betainc recommended for kernel mass), scipy.integrate (quad incl. weight='cos' for E10 spectral), scipy.fft (optional)
- pandas — edge adapters/tables; NOT in pyproject (needs optional extra)
- matplotlib — figure suite; NOT in pyproject
- pytest (existing test extra)
- statsmodels — optional test-only oracle for Yule-Walker/ACF, pending approval

**RV Figures:**

- Fig 2.1/2.2/2.4/2.5: log m(q,Δ) vs log Δ per q∈{.5,1,1.5,2,3}, Δ=1..30, OLS lines (our data; UZ DAX/Bund variant out)
- Fig 2.3/2.6: ζ_q vs q with Ĥ·q overlay
- Fig 2.7: histograms of Δlogσ at Δ∈{1,5,25,125} with normal fit and 1-day fit rescaled by Δ^Ĥ
- Fig 3.1: autocov of logσ vs Δ^{2Ĥ} (linear)
- Fig 3.2: log Ê[σ_{t+Δ}σ_t] vs Δ^{2Ĥ}
- Fig 3.3: log autocov of σ vs log Δ (not straight)
- Fig 3.4: empirical m(2,Δ) vs FSV (H=.53, α=.5) curve vs RFSV (H=.14, α→0) line — needs correct E10/spectral
- Fig 3.5: simulated scaling plots, RV branch only
- Fig 3.6: S&P vol path vs simulated σ_t (3,500 days)
- Fig 4.1: log V(t) vs log t, data & model (slope≈1.86)
- Fig 4.2: ACF of logσ and (1−L)^0.4 logσ with Bartlett bands, data & model
- Fig C.1: f(θ) vs θ at H=0.14 (exact)
- Fig C.2: log m^δ(2,Δ) vs log Δ for δ∈{0,1/24,1/3} with fits → Table C.1 (exact)
- Tables 5.1/5.2 (P ratios), B.1 (ζ_q per index), B.2 (split-sample H) — structure only
- Not replicable: Fig 1.1 (SVI surface), Fig 1.2 (ATM skew ψ(τ)=Aτ^{−0.4})

**RV Strategy / backtest risks:**

- Whole-sample H for the RFSV predictor = look-ahead (spec flags it: §3.7, §10.3.6). Whole-sample ν̂ used in the E12 variance correction is equally look-ahead but is NOT flagged.
- P-ratio denominator uses the whole-period mean ȳ = look-ahead (flagged, kept for comparability).
- AR/HAR rolling-window training pairs for Δ-step targets must end at target index ≤ origin k; the spec does not state this, which leaves a leakage risk of Δ−1 days.
- Kernel lookback K (608–930 days at Δ=20 under the 0.95-mass rule) exceeds the 500-day burn-in, so early forecasts use renormalized truncated kernels (inconsistent kernel over the sample); only a warning is specified.
- Timing: RV_t assumed known at the close of t, with the forecast issued after the close; overnight-return treatment is unresolved (§7.3.3). Whole-day RV vs intraday-window IV changes both Ĥ bias and target.
- Positional lags: dropping NaN/≤0 days shifts lags silently (partly acknowledged: 'lags are positional').
- Proxy bias: smoothing biases Ĥ up and ν̂ down (addressed via Appendix C). Measurement noise biases Ĥ down (Cont-Das critique mentioned, not modeled). Net direction is data-dependent.
- Survivorship / selection: low for index RV; asset-universe choice and archived-snapshot provenance are addressed only as open items.
- Execution / transaction costs: not applicable. The module produces forecasts only and the spec does not trade; any downstream vol-targeting use would need its own cost model.
- Simulated acceptance criteria are fragile: HAR<AR at Δ=20 failed in 2 of 4 seeds in my test, and RFSV did not win at Δ=1 on simulated data; P is highly path-dependent under near-nonstationary fBM.
- Data vintage: OMI discontinued, so exact replication is impossible; the spec correctly treats the paper's numbers as approximate.

**RV Conventions:**

- Time unit: trading days; Δ, lags and horizons are positional (not calendar); δ (proxy window) is in fractions of a day
- Input RV: daily, UNannualized, daily-variance units; σ_t=√RV_t; s=log RV; logσ=½s
- ν canonical scale = log σ (1-day sd of Δlogσ, units day^{−H}); on log RV the scale is 2ν; intercept_2 on log RV = log(4ν²) ⇒ ν=½exp(b/2). The spec's '¼ adjustment' applies to ν², not ν
- Ĥ=ζ_2/2 (paper convention); H∈(0,½) strict; forecaster raises at H=½; guardrail (0.02,0.45)
- E12 correction uses log-σ-scale ν: exp(ŝ+2cν²Δ^{2H})
- Measure label: P (physical) only; the module does not price options; outputs are P-forecasts
- Annualization / vol-vs-variance output units unresolved (§7.3.4). dlab Option/Market use year-fraction T; measures.variance_risk_premium expects ANNUALIZED variances; the VOLFORECAST spec proposes 252 sessions/yr
- Forecast target is single-day log σ²_{t+Δ} (paper-literal), not integrated variance over [t,t+Δ]
- P ratio denominator uses the whole-period mean ȳ (paper-literal; look-ahead, flagged)
- Rolling 500-day AR/HAR window; static whole-sample H for RFSV (paper-literal)
- HAR default paper-literal (Σ_{0..5}/5, Σ_{0..20}/20); Corsi flag (1/5 over 5, 1/22 over 22)
- Determinism: numpy Generator or int seed everywhere (DESIGN principle #4)
- No pandas in core computation; pandas and matplotlib only at the edges (neither is in pyproject)
- Theta sign, vega scaling, discounting: not applicable (no pricing)
- Avoid np.trapezoid (numpy≥2 only; the pyproject floor is numpy>=1.26)

**RV Validation targets:**

- Table C.1 exact to 3 dp (verified: 0.2626/0.1612, 0.2296/0.1842)
- f(1)=(2^{2H+2}−4)/((2H+1)(2H+2)) = 0.293579 at H=0.14
- Kernel normalization identity to 1e−10; betainc closed form for bucket mass
- c(0.14)=0.694708, c(0.10)=0.639696, c(½)=1
- ρ(1)=−0.392903 at H=0.14; K_1=0.797885, K_3=1.595769
- E10: Var=½ν²α^{−2H}Γ(2H+1); H=0.53, α=0.5, ν=0.3 ⇒ Var=0.096343, Cov(Δ=1)=0.061832, Cov(Δ=10)=0.002082 (spectral = corrected closed form)
- E8 limit: (Var−Cov)/(½ν²Δ^{2H})→1 as α→0
- Closed-loop Ĥ sd at T=3500, Δ=1..30: ≈0.008 (H=.10), 0.010 (H=.14), 0.016 (H=.30)
- Forecast MSE on fBM (ν=1, H=.14): exact discrete BLUP 0.749/1.119/1.622 vs continuous cΔ^{2H} 0.695/1.090/1.607 at Δ=1/5/20; kernel (left buckets) 0.786/1.123/1.633
- Tail kernel mass beyond r=1: 0.339 (H=.14), 0.384 (H=.10)
- iid V(t) slope = 1; data/simulation slope ≈1.86 (approximate)
- Published P ratios (approximate, vintage-dependent): SPX log-var Δ=20 RFSV .606, HAR .656, AR10 .694, AR5 .764
- Empirical Ĥ ≈0.14 S&P-like; ζ_q/q band 0.07–0.16; H range 0.06–0.20

## BA — Bachelier 1900

Spec: `specs/SPEC_bachelier_1900.md` · Plan phase(s): P8

Adds the Bachelier (arithmetic Brownian / normal) model to dlab in two layers. The first is a vectorized normal-model pricer (models/bachelier.py) with analytic Greeks, T→0/σ→0 limits, stable tails, an optional discounted/generalized-carry variant and implied normal vol (vol/implied.py). The second is a research subpackage dlab/bachelier/ covering the 1900 paper's machinery: first passage (reflection-principle touch probability, Lévy density with mode/median and infinite mean, relative median, method-of-images absorbed density), the prime contract system (fixed premium h, solve the foot m from h = E[(X−m)+]; simple option, straddle, calls-of-more of order n), take-profit 'effective expectation' E+, k/σ_N calibration estimators, carry/true-price arithmetic in paper units, and a replication of the 3% Rente calculated tables (b=0.264 c/day, k=5 c/√day). Cross-validation runs against the existing measures B-L, the parity harness, a new exact-ABM MC mode with Brownian-bridge barrier correction, and a BS↔Bachelier vol bridge. Paper formulas are undiscounted forward-measure expectations, while dlab's BSM is always discounted and spot-parameterized. The discounting default, the Greek space and the day count are left unresolved and block coding (§10.4). Nothing Bachelier-related exists in src/ (grep finds no bachelier, normal vol, first-passage, barrier or erfcx). Every component is missing; the core contracts, measures B-L, MC RNG pattern, Brent IV pattern and BS pricer are reusable, but several conventions conflict. Numeric checks reproduce almost all §9.5/§9.6 targets. Two exceptions: the §3.7 prime series is wrong by a factor of 2 in the m² term (and lists a cubic term that does not exist), and the n=3 calls-of-more root is slightly off.

### BA.C01 Bachelier vanilla pricer (undiscounted core)

- **Status / kind:** `missing` · established_method · spec priority: Phase 1 (spec-internal)
- **Proposed path (spec):** `src/dlab/models/bachelier.py`
- **Purpose:** C/P = (F−K)Φ(±d)+σ_T φ(d) on broadcast grids; intrinsic limit for σ_T=0; stable deep tails
- **Inputs:** F (or S+carry), K (may be ≤0), σ_N ≥0 (price units/√yr), T≥0, right, discounted flag, r
- **Outputs:** PricingResult(price, greeks\|None, stderr=None, diagnostics{'model':'bachelier', measure/discounting labels})
- **Core equations / algorithm:** d=(F−K)/(σ_N√T); C=(F−K)Φ(d)+σ_N√T φ(d); P=(K−F)Φ(−d)+σ_N√T φ(d); C−P=F−K; σ_T=0 ⇒ max(F−K,0); tail-stable form C=σ_T·φ(d)[1+d·√(π/2)·erfcx(−d/√2)] for d≪0
- **Depends on:** core.result PricingResult/GreekVector
- **Existing code:** none; pattern to mirror: black_scholes.py:22-26 (_prep broadcast), :55-68 (degenerate branch), :101 (PricingResult); _TINY=1e-12 at :19
- **Gap:** Whole module. The spec signature price(option, mkt, *, discounted) does not match the model-module convention (functional price(S,K,T,r,sigma,q,right,greeks), black_scholes.py:37-46). It also omits the mandatory greeks: bool=False opt-in flag (DESIGN decision 4; result.py:7-8). It needs an F-or-S input path and must accept negative F/K with no positivity guard (BS raises on S≤0 at black_scholes.py:52-53). Tests: naive scipy ndtr form has rel err ~eps·d² (5e-11 at d=−30) and underflows to garbage near d≈−38; the erfcx form is exact to 1e-13.
- **Acceptance (as written in spec):** §9.2 identities at 1e-12; C(F=K,σ=1,T=1)=0.3989422804014327; translation invariance C(F+s,K+s)=C(F,K); monotone in σ, convex in K; MC terminal law within 3·SE; existing tests unaffected

### BA.C02 Analytic Greeks (forward space, undiscounted) + discounted/spot-space variants

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/models/bachelier.py`
- **Purpose:** Raw-calculus Greeks for exposure engine
- **Inputs:** as pricer
- **Outputs:** GreekVector(delta,gamma,vega,theta,rho, extras{'dual_delta', 'greek_space':'forward'\|'spot'})
- **Core equations / algorithm:** Δc=Φ(d), Δp=Φ(d)−1; Γ=φ(d)/σ_T; Vega=√T φ(d); Θ(calendar,F fixed)=−σ_N φ(d)/(2√T); dual Δ=∂C/∂K=−Φ(d). Not in spec (needed if discounted/spot): C=DF·c(F), F=S e^{bT}: Δ_S=e^{−qT}Φ(d); Γ_S=e^{(r−2q)T}φ(d)/σ_T; Θ=rC−DF·b·F·Φ(d)−DF·σ_Nφ(d)/(2√T) (call); ρ=−T·C+DF·T·F·Φ(d) (call, S fixed); undiscounted-on-F ⇒ ρ=0
- **Depends on:** Bachelier vanilla pricer, exposure aggregation (Phase 3) Greek-space decision
- **Existing code:** BS Greeks are spot-space with discounting: black_scholes.py:71-100 (delta=e^{−qT}Φ(d1), theta includes r,q terms, rho=KT·DF·Φ(d2)); result.py:4-6 raw-calculus contract
- **Gap:** The spec gives only undiscounted forward-space call Greeks and no rho. Discounted, spot-space and put forms, plus the rho definition, are absent; Greek space is unresolved (U2). The degenerate branch must set Δ=1{F>K} (0.5 at ATM, as in BS at :81) and Γ=Vega=Θ=0. Vega is per unit normal vol (price units) and is not additive with BS vega.
- **Acceptance (as written in spec):** Δc−Δp=1; ∂²C/∂K²=Γ (FD 1e-6); Greeks vs central bumps; ATM Γ singularity documented as σ_T→0

### BA.C03 Discounting / generalized carry + dispatcher integration

- **Status / kind:** `conflicts_with_existing` · project_extension · spec priority: Phase 3 (discounted variant); dispatcher implied by §1.3.1
- **Proposed path (spec):** `src/dlab/models/bachelier.py; src/dlab/api.py`
- **Purpose:** Desk-usable variant comparable with BS; route via dlab.price(option, market, model='bachelier')
- **Inputs:** Market(spot, rate, div_yield, sigma), Option
- **Outputs:** PricingResult
- **Core equations / algorithm:** C=DF(T)[(F−K)Φ(d)+σ_T φ(d)], DF=e^{−rT}; F=S e^{(r−q)T}; parity C−P=DF(F−K)
- **Depends on:** Bachelier vanilla pricer, core.market/core.instruments changes
- **Existing code:** api.py:22 (_EUROPEAN_ONLY), :25-67 (no 'bachelier' route; passes market.sigma); market.py:16-20 (carry b=r−q, no forward property); instruments.py:26-27 (rejects strike ≤ 0); market.py:23-34 scenario_grid (absolute decimal vol shifts ±0.10, floor 1e-8)
- **Gap:** Add route and _EUROPEAN_ONLY entry. Market.sigma currently means lognormal vol in decimals, so passing σ_N (price units) through the same field invites unit bugs. Needs an explicit sigma_n param or a Market field, plus a scenario_grid variant for normal vol. Option rejects K ≤ 0, which contradicts spec §3.0; it needs a relaxed validator or a separate instrument. The discounting default is unresolved (U3).
- **Acceptance (as written in spec):** parity DF(F−K) at 1e-12; Market→F mapping via carry; negative K priced via object API

### BA.C04 Implied normal vol

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/vol/implied.py::implied_normal_vol(price,F,K,T,right)`
- **Purpose:** Invert price→σ_N
- **Inputs:** price, F, K, T, right (+ r/discounted missing from signature)
- **Outputs:** σ_N array; NaN + reason diagnostics
- **Core equations / algorithm:** ATM: σ_N=C·√(2π/T) (undiscounted; divide by DF if discounted); else Brent on σ↦price (vega=√Tφ(d)>0); bounds: price>intrinsic; no finite upper price bound
- **Depends on:** Bachelier vanilla pricer, implied vol solver (shared pattern)
- **Existing code:** implied.py:14 (_LO,_HI0,_HI_MAX=1e-8,5,10 lognormal-scale), :17-53 (BS-only, scalar S/T/r/q, per-element brentq, returns bare NaN with no reason despite docstring)
- **Gap:** New function. The bracket must scale with price units (e.g. hi from price·√(2π/T) and \|F−K\|), and bracket expansion is required because the normal-model price is unbounded in σ. Signature lacks discounting. A 'reason' diagnostic is requested but no existing function returns one. Rational-approx fast path (Choi/Le Floc'h) deferred (U7).
- **Acceptance (as written in spec):** round-trip price→vol→price 1e-10 on moneyness×T×σ lattice; price≤intrinsic ⇒ NaN+reason; ATM closed form exact

### BA.C05 Strike-space / B-L identities + measures cross-link

- **Status / kind:** `partial` · paper_replication · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/tests/test_bachelier.py (test-only import of dlab.measures)`
- **Purpose:** Analytic density = Gamma; test target for numerical B-L
- **Inputs:** Bachelier call strip
- **Outputs:** test assertions
- **Core equations / algorithm:** ∂C/∂K=−Φ(d)=−P(S_T>K); ∂²C/∂K²=φ(d)/σ_T=p(K−F,T)=Γ; density p(x,T)=φ(x/σ_T)/σ_T; Bachelier form p=(1/(2πk√t))exp(−x²/(4πk²t)); forward PDE ∂p/∂T=(σ_N²/2)∂²p/∂x²; Chapman-Kolmogorov convolution
- **Depends on:** Bachelier vanilla pricer, measures np.trapezoid fix
- **Existing code:** measures.py:51-103 q_density_from_calls (e^{rT}·d²C/dK², no positivity check on K so negative strikes OK); measures.py:92-93,158 use np.trapezoid (numpy≥2 only) → 4 failing tests on numpy 1.26
- **Gap:** Test wiring missing. The cross-test will crash in this env (numpy 1.26) until measures.py gets an np.trapz fallback; that is a precondition. Pass r=0 for undiscounted prices.
- **Acceptance (as written in spec):** numerical B-L recovers φ(d)/σ_T; density integrates to 1; PDE residual 1e-6 by FD

### BA.C06 ATM results and time-invariant probabilities

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/bachelier/primes.py (SimpleOption, Straddle) / first_passage.py`
- **Purpose:** √t law, straddle rule, success probabilities, median spread
- **Inputs:** σ_N,T or k,t
- **Outputs:** floats/arrays
- **Core equations / algorithm:** a=C_ATM=σ_N√(T/2π)=k√t; straddle=2a≈0.797885σ_T; P(X>a)=1−Φ(1/√(2π))≈0.3450; P(\|X\|>2a)=2(1−Φ(2/√(2π)))≈0.4249; median α=0.674490σ_T=1.69070k√t
- **Depends on:** Bachelier vanilla pricer
- **Existing code:** none
- **Gap:** Implement as contract-object methods.
- **Acceptance (as written in spec):** 0.3450±1e-4 constant across T grid (exact 0.344968); 0.4249 (exact 0.424937); α/σ_T=0.6744898

### BA.C07 Prime contract system + inversion

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/bachelier/primes.py (Prime, SimpleOption, Straddle, PrimeQuote)`
- **Purpose:** Fixed premium h → solved foot m and spread m+h; exercise/profit probabilities; payoff diagrams
- **Inputs:** h, a (or σ_T)
- **Outputs:** PrimeQuote(h,m,spread), probabilities, payoff_diagram(grid)
- **Core equations / algorithm:** payoff (X−m)+ − h; fair game h+m∫_m^∞p=∫_m^∞xp ⇔ h=E[(X−m)+]=σ_Tφ(m/σ_T)−m(1−Φ(m/σ_T)); dh/dm=−P(X>m); d²h/dm²=p(m); p_ex=Φ(−m/σ_T); p_profit=Φ(−(m+h)/σ_T); approx law h(m+h)≈a²; correct series h=a−m/2+m²/(4πa)−m⁴/(96π²a³)+… (spec's m²/(2πa) is wrong)
- **Depends on:** Bachelier vanilla pricer
- **Existing code:** none
- **Gap:** New. Use Brent with a robust bracket. The approx-law seed is crude: at 30d, h=10, the seed gives m≈65 against exact 47.27, so expand the bracket. Short-circuit h=a ⇒ m=0. The series is valid only for the near-m=0 cross-check; the spec version must be corrected first.
- **Acceptance (as written in spec):** round trip h→m→h 1e-10; h=a ⇒ m=0 exactly; dh/dm=−Φ(−m/σ_T) by FD; Figs 3–10 payoff shapes from objects

### BA.C08 Calls-of-more (order n)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/bachelier/primes.py::CallOfMore`
- **Purpose:** Forward + (n−1) calls at r; solve fair spread r
- **Inputs:** n, σ_T
- **Outputs:** r, u*, P(X>r), E+
- **Core equations / algorithm:** r=(n−1)E[(X−r)+] ⇔ u(n−(n−1)Φ(u))=(n−1)φ(u), u=r/σ_T; r/a=u√(2π); P(success)=1−Φ(u); positive expectation=n·r/(n−1)
- **Depends on:** Bachelier vanilla pricer
- **Existing code:** none
- **Gap:** New. The stated spec root for n=3 is slightly wrong (see math_claims).
- **Acceptance (as written in spec):** u*2=0.276030 (r=0.69190a, P=0.3913); u*3=0.436327 (r=1.09371a, P=0.3313)

### BA.C09 First-passage toolkit

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/bachelier/first_passage.py (FirstPassageResult)`
- **Purpose:** Touch probability, Lévy FP density/CDF, mode, median, relative median, infinite and truncated mean
- **Inputs:** c, σ_N, T
- **Outputs:** floats/arrays, dataclass
- **Core equations / algorithm:** P_touch=2(1−Φ(c/σ_T)); f(τ)=c/(σ_N√(2π)τ^{3/2})·exp(−c²/(2σ_N²τ)); mode c²/(3σ_N²) (=T/(6π) at c=a; 2T/(3π) at c=2a); median c²/(z_.75²σ_N²)=2.1981c²/σ_N²; median/mode=6.594; mean=∞; relative median: 1−Φ(c/(σ_N√T_rel))=½(1−Φ(c/σ_T)); c<0 by reflection
- **Existing code:** none
- **Gap:** New. Reusable for knock-outs and stop-loss touch in the exposure engine; U1 asks whether it belongs in a shared dlab/barriers module.
- **Acceptance (as written in spec):** ∫_0^T f=P_touch at 1e-8; T_rel/T=0.17845 (c=a), 0.40953 (c=2a) within ±0.001; truncated mean ∝√T; bridge-MC touch within 3·SE

### BA.C10 Absorbed density (method of images)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/bachelier/first_passage.py::absorbed_density, no_touch_mass`
- **Purpose:** No-touch density below barrier
- **Inputs:** x grid, c>0, σ_N, T
- **Outputs:** array
- **Core equations / algorithm:** p_abs(x,T)=(1/σ_T)[φ(x/σ_T)−φ((2c−x)/σ_T)] for x<c, 0 for x≥c; ∫_{−∞}^c p_abs=1−P_touch
- **Existing code:** none
- **Gap:** New. Guard c≤0 by using the symmetry transform.
- **Acceptance (as written in spec):** p_abs≥0; mass identity 1e-10; MC histogram agreement; Fig 11

### BA.C11 Take-profit strategy valuation

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/bachelier/strategies.py (TakeProfit, TakeProfitResult)`
- **Purpose:** Effective expectation of 'buy, resell at first touch of +c, else liquidate at T'
- **Inputs:** c, σ_N, T
- **Outputs:** E+, resale part c·P_touch, no-resale profit prob/expectation, conditional loss
- **Core equations / algorithm:** E+=c·P_touch+∫_0^c x p_abs dx=2c(1−Φ(2u))+σ_T(φ(0)−φ(2u)), u=c/σ_T; ≡ Bachelier c+k√t(1−e^{−c²/(πk²t)})−c·erf(c/(√π k√t)); optional stopping: c·P_touch+∫_{−∞}^c x p_abs=0
- **Depends on:** First-passage toolkit, Absorbed density, ABM MC mode
- **Existing code:** none
- **Gap:** New. 'P(profit \| no touch)=∫_0^c p_abs' is mislabeled: it is a joint probability, so divide by 1−P_touch to get the conditional.
- **Acceptance (as written in spec):** E+(a)=0.697560a, E+(2a)=0.941157a; closed=quadrature=printed form to 1e-12; limits c→∞⇒a, c→0⇒0; MC within 3·SE

### BA.C12 Exact-ABM MC path mode + barrier monitoring

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1 (terminal law), Phase 2 (bridge)
- **Proposed path (spec):** `src/dlab/models/monte_carlo.py (abm_paths / shared engine)`
- **Purpose:** Seeded validation of pricing/first-passage
- **Inputs:** σ_N, T, n_steps, n_paths, rng/seed, antithetic
- **Outputs:** paths, running max, touch indicators, SE
- **Core equations / algorithm:** X_{t+Δ}=X_t+σ_N√Δ Z; bridge crossing p=exp(−2(c−x_i)(c−x_{i+1})/(σ_N²Δ)), 0 when either endpoint ≥ c (count as touched)
- **Depends on:** MC path engine
- **Existing code:** monte_carlo.py:28-29 (_rng seeded), :32-33 (_terminal_exact GBM only), :134-143 (gbm_paths GBM-only); Euler exists only in heston.py:167-196
- **Gap:** No generic path engine exists; the spec's 'shared path engine ... GBM/Euler' overstates the current state. Add an ABM generator, per-step max tracking and bridge correction. Keep MC usage in tests.
- **Acceptance (as written in spec):** terminal mean 0, var σ_N²T within SE; touch 2×-rule within 3·SE

### BA.C13 Calibration estimators + unit converters

- **Status / kind:** `missing` · established_method · spec priority: Phase 4 (§10.1 step 8)
- **Proposed path (spec):** `src/dlab/bachelier/calibration.py`
- **Purpose:** σ_N_hat, k_hat; centimes/√day ↔ price/√yr
- **Inputs:** daily deviations ΔX from true/forward price, Δt, day-count
- **Outputs:** estimates + normality ratio, measure label P
- **Core equations / algorithm:** σ_N_hat=std(ΔX)/√Δt; k_hat=mean\|ΔX\|/2 per √day (E\|X\|=2k); consistency mean\|ΔX\|/2 ≈ std(ΔX)/√(2π); σ_N=k√(2π)
- **Depends on:** calibration harness (generic)
- **Existing code:** none (statarb/hedge_ratios.py has OU half-life for spreads, unrelated estimator)
- **Gap:** New. std() demeans but mean\|ΔX\| does not, so carry drift b must be removed first or the ratio is biased. Day count is unresolved (U4).
- **Acceptance (as written in spec):** synthetic ABM recovers σ_N; ratio≈1 within sampling error

### BA.C14 Carry / true-price (paper units)

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 4
- **Proposed path (spec):** `src/dlab/bachelier/carry.py`
- **Purpose:** b from coupon/contango, true price, directional probability, buyer's mathematical advantage
- **Inputs:** coupon, contango, n days, k
- **Outputs:** floats
- **Core equations / algorithm:** b=(coupon accrual over n − contango)/n; true price=quoted+m·b; P(gain)=Φ(drift_n/(σ_N√n)); forward drift n·b, cash drift 25n/30; advantage (a+nb)/(2a+nb) [paper heuristic; exact is E+/E\|X\|]
- **Existing code:** none
- **Gap:** New. 365/307 trading-day convention in paper units, 252 for the desk (Proposed 6). Implement the exact advantage alongside the as-printed formula.
- **Acceptance (as written in spec):** 0.55/0.64/0.89 directional targets

### BA.C15 1900 replication module

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 4
- **Proposed path (spec):** `src/dlab/bachelier/replication.py::reproduce_1900()`
- **Purpose:** Programmatic 'calculated' tables (group R)
- **Inputs:** b=0.264, k=5, coupon 25c/30d, 307 trading days
- **Outputs:** plain dict/ndarray (no pandas), every value labeled 'calculated'
- **Core equations / algorithm:** a=5√t; median 0.674490·5√(2π)√t; directional Φ(drift/(√(2π)a)); prime spreads via inversion at h∈{50,25,10}, t∈{10,20,30,45}
- **Depends on:** Prime contract system, Carry / true-price, First-passage toolkit
- **Existing code:** none
- **Gap:** New. Stored regression baseline is generated by our own solver, so it is circular. Observed columns must not be used.
- **Acceptance (as written in spec):** §9.6 targets at stated precision; generated headlessly

### BA.C16 BS↔Bachelier vol bridge

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3
- **Proposed path (spec):** `src/dlab/bachelier/ or models/bachelier.py utility`
- **Purpose:** σ_N ↔ σ_LN translation and convergence study
- **Inputs:** σ_LN, F (or S, r, q), T
- **Outputs:** σ_N, error surfaces
- **Core equations / algorithm:** first-order σ_N≈S·σ_LN (should be F·σ_LN); exact ATM-forward: σ_N=F(2Φ(σ_LN√T/2)−1)√(2π/T)=Fσ_LN(1−σ_LN²T/24+…)
- **Depends on:** Bachelier vanilla pricer, implied vol solver (BS)
- **Existing code:** black_scholes.py:37-101 usable for BS leg (requires S>0)
- **Gap:** New. With carry the S-rule is off by e^{bT} (ratio 0.953 at r=5%, T=1), so use F.
- **Acceptance (as written in spec):** ratio→1 monotonically as σ²T→0 (with F or b=0)

### BA.C17 Parity / rational-bounds harness integration

- **Status / kind:** `conflicts_with_existing` · infrastructure
- **Proposed path (spec):** `src/dlab/diagnostics.py; tests`
- **Purpose:** Universal no-arb checks applied to Bachelier
- **Inputs:** strike ladder prices
- **Outputs:** report
- **Core equations / algorithm:** C−P=DF(F−K); convexity in K; −DF ≤ ∂C/∂K ≤ 0 hold; limited-liability bounds C≤S e^{−qT}, P≤K e^{−rT} do NOT hold under ABM
- **Depends on:** Bachelier vanilla pricer
- **Existing code:** diagnostics.py:40-42,54 (limited-liability upper bounds), :61-65 parity; test_pricing_core.py:19-21 _parity_gap is test-local, not a shared harness
- **Gap:** Needs a flag to skip limited-liability checks for normal-model prices; otherwise valid Bachelier prices get flagged. Example: F=1, K=0.5, σ_N=2, T=1 gives P=0.573 > K.
- **Acceptance (as written in spec):** Bachelier ladder passes applicable checks

### BA.C18 Figures (paper Figs 1–11 + new)

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `sandbox #%% scripts (git-ignored, absent locally)`
- **Purpose:** Payoff/density/FP visualizations
- **Inputs:** replication outputs
- **Outputs:** PNG headless
- **Core equations / algorithm:** from §3.2, §3.7, §3.8, §3.11
- **Depends on:** plotting layer, Replication module
- **Existing code:** no sandbox/ or plotting code in repo
- **Gap:** Needs a plotting layer (matplotlib, application layer only).
- **Acceptance (as written in spec):** figures generated headlessly

### BA.C19 Test files + docs/CHANGELOG

- **Status / kind:** `missing` · infrastructure · spec priority: all phases
- **Proposed path (spec):** `src/dlab/tests/test_bachelier{,_implied,_first_passage,_primes,_replication}.py`
- **Purpose:** test_bachelier*.py (5 files); docs and reference-file changelog
- **Existing code:** tests dir has 3 files, 43 collected tests (42 functions + 1 parametrize extra)
- **Gap:** Centralized tolerance constants are not present. hypothesis (optional) and sympy (symbolic equivalence) are not dependencies.
- **Acceptance (as written in spec):** python -m pytest green; no regression

### BA open questions recorded by the spec

- [medium] U1: Module placement — models/bachelier.py + dlab/bachelier/ subpackage, or first-passage into a shared dlab/barriers module? — *spec default:* models/bachelier.py + bachelier/ subpackage (Proposed 3)
- [high] U2: Greek space for Phase-3 exposure engine — forward (∂/∂F) or spot (∂/∂S via carry chain rule)? — *spec default:* BS precedent governs (BS is spot-space, discounted)
- [high] U3: Discounting default for desk use (on with Market.rate) vs paper-faithful off — *spec default:* none; Proposed 2 says off for research, 'on?' for desk
- [high] U4: Day count for σ_N quoting — ACT/365 vs 252 trading days — *spec default:* 252 for desk calibration, 365/307 only in replication (Proposed 6)
- [medium] U5: Target underlyings for first desk use (stat-arb spreads, rate-like inputs) → which calibration adapters — *spec default:* none
- [low] U6: Accept calculated-only 1894–1898 replication or source a proxy dataset — *spec default:* calculated-only implied
- [low] U7: Rational-approximation fast path for implied normal vol now or later — *spec default:* later (Brent first)
- [low] U8: Re-verify the translator errata (pp.44–45) and the 10-day a-table digit (16.13 vs 15.811) from PDF images — *spec default:* use 15.811 (formula governs); PDF not in repo
- [high] How σ_N is passed through dlab.price: Market.sigma is lognormal-decimal semantics; scenario_grid shifts are decimal vol points — *spec default:* not addressed
- [high] Option dataclass rejects strike ≤ 0 (instruments.py:26-27) vs spec 'negative K valid' — relax validator or new instrument type? — *spec default:* not addressed
- [medium] Model-module signature: spec price(option, mkt, *, discounted) vs existing functional price(S,K,T,r,sigma,q,right,greeks) + api dispatcher; include greeks flag? — *spec default:* spec signature (no greeks flag)
- [medium] Should rational_bounds_report get a normal-model mode skipping limited-liability bounds? — *spec default:* not addressed
- [low] Replication spreads: apply carry adjustment between quoted forward and true price (true = quoted + m·b) before comparing to paper's quoted spreads? — *spec default:* not addressed
- [low] Cash 1y drift: 300 (annual coupon) vs 25n/30=304.2 (§3.11 formula) — changes 0.89 to 0.90 — *spec default:* 300 in §9.6
- [medium] Fix np.trapezoid in measures.py (numpy 1.26 floor) before B-L cross test — *spec default:* not addressed

**BA Data requirements:**

- None required for implementation or acceptance: all §9.2–§9.6 targets are closed-form or synthetic (seeded ABM MC).
- 1894–1898 Cote de la Bourse Rente data is unavailable, so 'Observed' columns cannot be replicated and must not be used as targets.
- The Bachelier PDF is not in the repo (no papers/ folder), so U8 re-verification (10-day digit, errata) and the as-printed advantage formula cannot be checked locally.
- Desk calibration (σ_N_hat) eventually needs spread/rate time series via a chain snapshot / time-series data model (U5); synthetic ABM suffices for tests.

**BA Packages:**

- numpy, scipy (scipy.special.ndtr, erfcx, erf; scipy.optimize.brentq; scipy.integrate.quad) — package
- pytest — tests
- sympy — optional, for the 'symbolic' E⁺ equivalence proof (not a current dependency; numeric 1e-12 check suffices)
- hypothesis — optional, recommended property tests (not a dependency)
- matplotlib — sandbox figures only (application layer; Agg backend for headless)
- mpmath — optional high-precision tail references in tests

**BA Figures:**

- Figs 1–2: piecewise-linear true/forward price paths under carry (slope b, contango jumps)
- Fig 3: forward payoff y=x
- Figs 4, 6: prime hockey-stick payoff (m>0 and m<0)
- Fig 5: density with m and m+h markers
- Figs 7–10: combination payoffs (forward vs short prime; forward vs short pair; bull spread; 1×2 ratio) using calculated spreads at h∈{50,25,10}, a=27.38, labeled 'calculated'
- Fig 11: absorbed density — free Gaussian, image, difference, barrier c marked
- New: density fan vs T (√t widening)
- New: h(m) curve with −dh/dm (exercise prob) and d²h/dm² (density) overlays
- New: first-passage density with mode/median markers
- New: touch-probability 2× rule vs MC paths
- New: Bachelier vs BS price and vol-translation error surfaces

**BA Strategy / backtest risks:**

- Take-profit valuation assumes continuous monitoring and an exact fill at +c: no gaps, slippage, commissions (courtage) or financing. The spec addresses only MC discrete-monitoring bias (Brownian bridge), not execution or transaction costs.
- Under the fair-game axiom total strategy expectation is 0 (E⁺=E⁻, verified), so E⁺ is a risk-profile statistic, not an edge. The docs should say so to avoid an alpha misreading.
- P=Q in-paper: the same k serves as historical estimate and pricing input, with no variance risk premium. Desk use must label measure provenance (measures.py discipline).
- Calibration: in-sample estimation and no backtest. Drift (carry b) must be removed before the k_hat/σ_hat ratio; overlapping windows, fat tails and vol clustering are flagged only by the ratio diagnostic.
- Stat-arb use (§1.4): pairs spreads and eigenportfolio residuals are mean-reverting (OU), so ABM touch probabilities and √t scaling misstate horizon behaviour. The spec does not address this; OU first passage would be needed.
- Replication has no data, so look-ahead and survivorship do not arise. The stored 'calculated' baseline is generated by our own solver (circular regression test); only the §9.6 prose-level targets are independent.
- Directional probabilities treat carry drift as known and deterministic, and use in-sample k.
- MC tests: seeded, 3·SE tolerance per DESIGN. Discrete-barrier bias is addressed via bridge correction or a Δ-convergence study.

**BA Conventions:**

- Paper: undiscounted fair-game expectation relative to forward/true price (forward measure); dlab BSM always discounted and spot-parameterized (black_scholes.py:57-64). Discounted flag DF=e^{−rT} is an 'extension'; default unresolved (U3).
- σ_N in price units per √year (modern); paper k in centimes per √day; σ_N=k√(2π), k≈0.3989σ_N; a=k√t=ATM call value.
- Time: years modern; paper days with 365 calendar / 307 trading (t=365/307 per trading day); desk 252 proposed (Proposed 6) vs ACT/365 unresolved (U4).
- d=(F−K)/σ_T; m=K−F (m<0 ITM call); σ_T=σ_N√T.
- Theta = calendar dV/dt raw calculus (negative for long), matching result.py:4-6; spec theta is F-fixed undiscounted; BS theta is S-fixed with r,q terms.
- Vega = raw dV/dσ_N (price per unit normal vol); not commensurable with BS vega (per unit lognormal vol) in exposure aggregation.
- Greek space: spec gives forward space (Δ=Φ(d)); BS precedent is spot space (Δ=e^{−qT}Φ(d1)); unresolved U2.
- Rho undefined in spec (0 if undiscounted on F).
- Negative F and K are valid inputs; no positivity guards.
- Measure labels: paper sets P=Q (same k for history and pricing); prices/densities Q (forward measure); calibration estimates P; carry-driven directional probabilities are P-side. Follow measures.py provenance discipline.
- Greeks opt-in via greeks=False flag (DESIGN decision 4) — not in spec signature.
- No pandas/plotting in package; replication returns dict/ndarray.

**BA Validation targets:**

- C(F=K,σ_N=1,T=1)=0.3989422804014327; C−P=F−K (undisc.), DF(F−K) (disc.) at 1e-12
- Δc−Δp=1; ∂C/∂K=−Φ(d); ∂²C/∂K²=Γ=φ(d)/σ_T (FD 1e-6); translation invariance
- dlab.measures numerical B-L on Bachelier strip recovers φ(d)/σ_T (r=0)
- P(X>a)=0.3449679 ±1e-4 across T; P(\|X\|>2a)=0.4249375; α/σ_T=0.6744898; α/(k√t)=1.690695
- Touch P=2(1−Φ(c/σ_T)) vs bridge MC within 3·SE; ∫_0^T f=P_touch (1e-8); mode c²/(3σ²); median/mode=6.5943
- Relative medians T_rel/T=0.178448 (c=a), 0.409527 (c=2a)
- Absorbed density ≥0, mass=1−P_touch (1e-10); optional stopping c·P_touch+∫x p_abs=0
- Prime round trip 1e-10; h=a⇒m=0; dh/dm=−Φ(−m/σ_T); series check uses m²/(4πa)−m⁴/(96π²a³)
- Calls-of-more u*2=0.276030 (r=0.691904a, P=0.39126), u*3=0.436327 (r=1.093709a, P=0.33130); E+=n·r/(n−1)
- E⁺(a)=0.697560a, E⁺(2a)=0.941157a; closed=quadrature=printed erf form (1e-12); limits a, 0
- a=5√t: 15.8114, 22.3607, 27.3861, 33.5410; a₁=5.4519; b₁=0.31388
- Median spreads 46.30c (30d), 9.22c (1 trading day)
- Directional 0.5459 (fwd 1m), 0.6421 (cash 30d), 0.8949 (cash 1y, drift 300)
- 30d primes h=50/25/10: m=−37.33/4.91/47.27; p_ex=0.707/0.471/0.246; p_profit=0.427/0.332/0.202 (±0.05 vs 3/4,1/2,1/4 and 0.40,0.30,0.20)
- BS bridge: exact σ_N/(Fσ_LN)=1−σ²T/24+… (0.99834 at σ=0.2,T=1); ratio monotone →1
- Implied normal vol round trip 1e-10 on lattice; MC terminal mean 0, var σ_N²T within SE

## MK — Markowitz 1952

Spec: `specs/SPEC_markowitz_1952.md` · Plan phase(s): P8

The spec proposes a new P-measure subpackage, dlab/meanvar, that puts Markowitz (1952) mean-variance into code. It covers: estimating (mu, Sigma) from a returns panel with PSD repair; portfolio statistics; the GMV portfolio and a sweep of the long-only, fully-invested frontier using scipy SLSQP, with cvxpy as an optional backend; and corner-portfolio detection. Two standard extensions serve as test oracles: the unconstrained A/B/C/D analytic frontier and the two-asset closed forms. A 3-asset geometry module covers the footnote-8 polynomial, isomean lines, isovariance ellipses, the critical line and the efficient path. Plots reproduce Figs 1, 2, 3, 6 and 7 qualitatively, and Figs 4-5 are optional. Shrinkage and factor estimators, long/short, box bounds and comparison allocators (1/N, inverse-variance) are deferred to the spec's own Phase 3. Options are explicitly excluded (the A4 boundary). There is no code for any of this in src/dlab today: no covariance, QP, frontier or portfolio code exists, so every component is missing. The scope is single-period and static, and rebalancing is explicitly excluded. The spec never mentions transaction costs, turnover, backtests or out-of-sample evaluation. The main conflicts with the repo are: pandas and matplotlib become required in the library, but the repo is numpy+scipy only; tests are placed outside pyproject's testpaths; and the spec's phase numbers clash with ROADMAP's.

### MK.C01 types.py: MeanVarInputs / PortfolioStats / FrontierPoint / FrontierResult / GeometryResult

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1 (spec-internal)
- **Proposed path (spec):** `src/dlab/meanvar/types.py`
- **Purpose:** Typed containers; MeanVarInputs validates sorted matching index, symmetry, PSD, finiteness; corr() accessor for downstream PCA
- **Inputs:** mu: pd.Series, sigma: pd.DataFrame, periodicity: str\|None, meta: dict
- **Outputs:** validated dataclasses
- **Depends on:** pandas (new dependency)
- **Existing code:** none; repo dataclass style is @dataclass(slots=True) numpy-only (src/dlab/statarb/hedge_ratios.py:43-50); no pandas anywhere in src/dlab
- **Gap:** All new. The spec's pandas-typed fields conflict with the numpy+scipy-only dependency rule (pyproject.toml:10, src/dlab/__init__.py:2). FrontierPoint fields are never defined. 'statuses' vocabulary ('OK' vs 'converged') is not fixed.
- **Acceptance (as written in spec):** constructor rejects asymmetric/non-finite/misaligned inputs; shuffled columns give identical results after alignment

### MK.C02 Sample estimator MeanVarInputs.from_returns

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/meanvar/estimators.py`
- **Purpose:** mu = column means and Sigma = sample covariance (ddof configurable, default 1) from a T x N simple-return panel, with an explicit missing-data policy
- **Inputs:** pd.DataFrame dates x assets, ddof=1, psd_policy='clip_warn', explicit dropna choice
- **Outputs:** MeanVarInputs + diagnostics dict (rank, cond, min eig, T, N, T<N flag)
- **Core equations / algorithm:** mu_i = mean_t r_ti; Sigma = (1/(T-ddof)) sum_t (r_t - mu)(r_t - mu)^T
- **Depends on:** covariance hygiene
- **Existing code:** no np.cov or covariance code anywhere in src/dlab (grep)
- **Gap:** Entire estimator plus the D6 missing-data policy. Flags for constant columns and duplicate columns. Single-asset trivial case.
- **Acceptance (as written in spec):** matches np.cov/means on random panels; ddof honored; T<N flagged with rank

### MK.C03 Covariance hygiene / PSD repair + diagnostics

- **Status / kind:** `missing` · heuristic · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/meanvar/estimators.py`
- **Purpose:** Symmetrize, eigen-clip to a floor, warn or raise, and report cond(Sigma), rank and min eigenvalue
- **Inputs:** Sigma, psd_policy in {clip_warn, raise}, floor, tolerance
- **Outputs:** repaired Sigma, diagnostics, warnings
- **Core equations / algorithm:** Sigma <- (Sigma+Sigma^T)/2; eigh; lambda_i <- max(lambda_i, floor), floor default 0 or 1e-12*trace/N; reconstruct
- **Existing code:** none
- **Gap:** All new. The warn condition is ambiguous: §3.9.3 says warn only above tolerance, Alg A says always warn with magnitude. The 'raise' trigger is also ambiguous: any violation (Alg A) vs a large one (§9.1). No cond threshold value is given. The spec wants this reused by the Phase 3.5 eigenportfolio PCA, so it is a shared 'covariance estimation + PSD repair' capability.
- **Acceptance (as written in spec):** near-PSD matrix repaired with warning; large violation raises under 'raise'; eigenvalue change <= reported amount

### MK.C04 Estimator hooks (Ledoit-Wolf shrinkage, factor covariance)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3 (spec-internal); deferred
- **Proposed path (spec):** `src/dlab/meanvar/estimators.py`
- **Purpose:** Pluggable alternatives to the error-maximizing sample estimator
- **Inputs:** returns panel
- **Outputs:** MeanVarInputs
- **Existing code:** none
- **Gap:** Interfaces plus stubs only. The spec forbids improvising a shrinkage implementation. Phase placement is inconsistent: §5.2 puts stubs in the Phase 1 layout, §8 puts them in Phase 3.

### MK.C05 annualize(mu, sigma, periods_per_year)

- **Status / kind:** `missing` · established_method · spec priority: Proposed D4 (unphased)
- **Proposed path (spec):** `src/dlab/meanvar/estimators.py`
- **Purpose:** Explicit periodicity transform; never applied implicitly
- **Core equations / algorithm:** mu_ann = k*mu; Sigma_ann = k*Sigma (i.i.d.)
- **Existing code:** none
- **Gap:** New utility. Linear k-scaling is only an approximation for simple returns (see math claim M13). The docstring must say so.

### MK.C06 portfolio_stats

- **Status / kind:** `missing` · established_method · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/meanvar/portfolio.py`
- **Purpose:** E, V, sigma, risk contributions, pct contributions, marginal variance, Herfindahl, effective N, and S1 skewness diagnostic
- **Inputs:** x (pd.Series aligned to the index), MeanVarInputs
- **Outputs:** PortfolioStats
- **Core equations / algorithm:** E = mu^T x (P2); V = x^T Sigma x (P3/E6); RC_i = x_i (Sigma x)_i, sum RC_i = V (Euler); marginal = 2 Sigma x; HHI = sum x_i^2; effective_n = 1/sum x_i^2; M3 = sum p_i (r_i - E)^3 (S1); clamp \|V\|<tol to 0, raise beyond
- **Existing code:** none
- **Gap:** All new. Weights that do not sum to 1 must warn and never be renormalized. Negative weights are allowed. S1 skewness needs the raw returns panel, but MeanVarInputs built from a (mu, Sigma) pair does not carry one, so it is unspecified where the panel comes from. 'Effective number of bets' (§1.3) is mislabelled: 1/sum x^2 is the effective number of holdings.
- **Acceptance (as written in spec):** E6 two-term = double sum = matrix form to 1e-12; RC sums to V; pct sums to 1; V >= -1e-12

### MK.C07 ConstraintSet + solver interface (SLSQP baseline, optional cvxpy)

- **Status / kind:** `missing` · infrastructure · spec priority: Phase 1 (SLSQP); Phase 3 (cvxpy, if D1 approved)
- **Proposed path (spec):** `src/dlab/meanvar/solvers.py`
- **Purpose:** Thin QP backend abstraction for the equality + bound constrained min x^T Sigma x
- **Inputs:** Sigma, mu, ConstraintSet(full_investment=True, long_only=True, bounds=None), E target, warm start
- **Outputs:** x, status, iterations
- **Core equations / algorithm:** min x^T Sigma x s.t. 1^T x = 1, [mu^T x = E*], lo <= x <= hi; jac = 2 Sigma x; x0 = 1/N
- **Depends on:** scipy.optimize, optional cvxpy
- **Existing code:** scipy.optimize is used only as linprog(method='highs') in src/dlab/statarb/hedge_ratios.py:31,237. There is no QP or SLSQP anywhere in src/dlab. SLSQP is also proposed by the calibration harness in specs/SPEC_DERIVATIVES_LAB.md:183.
- **Gap:** All new. The spec does not cover objective scaling or ftol. Default SLSQP ftol=1e-6 reports success with grossly wrong weights at daily scale (M11). The spec should require Sigma normalization plus ftol around 1e-15. cvxpy 1.5.4 and osqp are installed locally but are not dependencies. This is a shared 'QP/optimizer interface' capability, also wanted later for CVaR LP/QP and for the calibration harness.
- **Acceptance (as written in spec):** backends agree to tolerance (Phase 3)

### MK.C08 gmv()

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1
- **Proposed path (spec):** `src/dlab/meanvar/frontier.py`
- **Purpose:** Long-only, fully-invested global minimum-variance portfolio
- **Inputs:** MeanVarInputs, ConstraintSet
- **Outputs:** FrontierPoint
- **Core equations / algorithm:** min x^T Sigma x s.t. 1^T x = 1, x >= 0
- **Existing code:** none
- **Gap:** All new. The name 'GMV' is overloaded: long-only GMV in §3.3 vs unconstrained GMV (B/A, 1/A) in §3.5 and Alg D. The API must keep them distinct.
- **Acceptance (as written in spec):** V_GMV <= V of 10k Dirichlet random feasible portfolios

### MK.C09 efficient_frontier() sweep + corner detection

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 1 (sweep + corner flags); Phase 2 (tolerance tuning)
- **Proposed path (spec):** `src/dlab/meanvar/frontier.py`
- **Purpose:** Constrained frontier over E in [E_GMV, max feasible E], with warm starts, retries, per-point status and corner portfolios
- **Inputs:** MeanVarInputs, ConstraintSet, n_points=50 or e_grid
- **Outputs:** FrontierResult(points, weights DataFrame, corner_indices, statuses, inputs_ref)
- **Core equations / algorithm:** For E* on a linear grid (50 pts): min x^T Sigma x s.t. 1^T x=1, mu^T x=E*, x>=0. Max-E endpoint = argmax mu_i vertex (long-only) or linprog/greedy fill (box). Corner = change in supp(x) with \|x_i\| > w_tol=1e-8, optional bisection in E.
- **Depends on:** solver interface, analytic oracle (tests)
- **Existing code:** none
- **Gap:** All new. Must handle infeasible E* (raise with the range in the message), equal-mu collapse (footnote 9; single point), argmax ties (flagged), and 2-asset all-corner cases. The exact Critical Line Algorithm, which yields corners exactly, is not considered as an alternative to grid plus bisection.
- **Acceptance (as written in spec):** max-E endpoint = 100% in argmax mu; all statuses OK on seeded suite; V strictly increasing, second differences >= -tol; constant-active-set stretches fit one parabola; matches analytic oracle to <=1e-8 in V on interior solutions; 100 seeded universes pass convexity/monotonicity

### MK.C10 analytic.unconstrained_frontier

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/meanvar/analytic.py`
- **Purpose:** Closed-form short-allowed frontier as validation oracle (post-1952 extension)
- **Inputs:** MeanVarInputs (PD, well-conditioned), e_grid
- **Outputs:** FrontierResult
- **Core equations / algorithm:** A=1'S^-1 1, B=1'S^-1 mu, C=mu'S^-1 mu, D=AC-B^2; x_gmv=S^-1 1/A, E_gmv=B/A, V_gmv=1/A; V(E)=(A E^2-2B E+C)/D; x(E)=lam S^-1 1+gam S^-1 mu, lam=(C-B E)/D, gam=(A E-B)/D; Cholesky solves; raise if cond(S) > threshold or D <= tol
- **Existing code:** none
- **Gap:** All new. The cond threshold default is unspecified.
- **Acceptance (as written in spec):** V(E_gmv)=1/A; dV/dE=0 at E_gmv; parabola symmetric about E_gmv

### MK.C11 analytic.two_asset

- **Status / kind:** `missing` · established_method · spec priority: Phase 2
- **Proposed path (spec):** `src/dlab/meanvar/analytic.py`
- **Purpose:** Two-asset closed forms (unit-test oracle)
- **Core equations / algorithm:** sp^2 = w^2 s1^2 + (1-w)^2 s2^2 + 2w(1-w) rho s1 s2; w* = (s2^2 - rho s1 s2)/(s1^2 + s2^2 - 2 rho s1 s2); rho=1: sp=\|w s1+(1-w)s2\|; rho=-1: riskless at w=s2/(s1+s2)
- **Existing code:** none
- **Gap:** All new. The long-only clip of w* to [0,1] is not specified, and neither is the degenerate denominator (s1=s2, rho=1).
- **Acceptance (as written in spec):** formulas 'matched exactly' (means float tolerance)

### MK.C12 geometry.three_asset

- **Status / kind:** `missing` · paper_replication · spec priority: Phase 4 (may be pulled earlier)
- **Proposed path (spec):** `src/dlab/meanvar/geometry.py`
- **Purpose:** Paper's 3-security geometry: footnote-8 quadratic, X-bar, isomean lines, isovariance ellipses, critical line, efficient path, regime classification (Fig 2 vs Fig 3)
- **Inputs:** 3-asset MeanVarInputs
- **Outputs:** GeometryResult (slopes/intercepts, ellipse center, critical-line params, path vertices, inside/outside flag)
- **Core equations / algorithm:** G1: X3=1-X1-X2; G2: E=mu3+X1(mu1-mu3)+X2(mu2-mu3); isomean X2=(E0-mu3)/(mu2-mu3)-[(mu1-mu3)/(mu2-mu3)]X1 (vertical-line form if mu2=mu3); footnote-8 V(X1,X2) polynomial; X-bar = 2x2 solve; critical line = equality-constrained min per E0 (3x3 KKT), affine in E0; efficient path = clip to triangle, then walk boundary edges to the max-E vertex
- **Depends on:** frontier solver (cross-check)
- **Existing code:** none
- **Gap:** All new. The guard should test PD-ness of the reduced 2x2 Hessian, not invertibility of Sigma (M8).
- **Acceptance (as written in spec):** critical line affine (R^2=1) through X-bar; path endpoints = attainable min-V point and max-E vertex; path V non-decreasing in E; matches N=3 numerical frontier point-by-point

### MK.C13 plots.py (Figs 1,2,3,6,7; optional 4,5)

- **Status / kind:** `missing` · visualization · spec priority: Phase 4
- **Proposed path (spec):** `src/dlab/meanvar/plots.py`
- **Purpose:** Qualitative reproductions of the paper's schematic figures
- **Inputs:** FrontierResult, GeometryResult, synthetic (mu, Sigma), Dirichlet samples
- **Outputs:** matplotlib Figure objects; headless
- **Existing code:** no matplotlib in src/dlab
- **Gap:** All new. Putting plots inside the library conflicts with the other specs' rule that plotting lives at the application layer (specs/SPEC_bachelier_1900.md:345). matplotlib is not a declared dependency. This is a shared 'plotting layer' capability.
- **Acceptance (as written in spec):** headless run emits five figures with parallel isomeans, concentric ellipses, straight critical line through X-bar, piecewise-linear path, convex frontier, interior Fig-7 segment

### MK.C14 Long/short + per-asset box bounds; comparison allocators (1/N, GMV-only, inverse-variance)

- **Status / kind:** `missing` · project_extension · spec priority: Phase 3 (spec-internal)
- **Proposed path (spec):** `src/dlab/meanvar/frontier.py (+ utilities)`
- **Purpose:** Extension constraint sets and naive benchmarks
- **Existing code:** none
- **Gap:** All new. Allocators are 'thin utilities' with no evaluation harness. U3 may promote long/short to Phase 1.
- **Acceptance (as written in spec):** long/short frontier weakly dominates long-only in V at each E

### MK.C15 Test suite tests/meanvar/* + frozen regression fixtures + optional hypothesis

- **Status / kind:** `missing` · infrastructure · spec priority: Phases 1-2
- **Proposed path (spec):** `tests/meanvar/ (spec) -> should be src/dlab/tests/meanvar/ or testpaths updated`
- **Purpose:** Unit, invariant (§9.3), oracle and regression tests
- **Existing code:** tests live in src/dlab/tests (pyproject.toml:18-19 testpaths=['src/dlab/tests'])
- **Gap:** The proposed tests/meanvar/ sits outside testpaths, so 'python -m pytest' would not collect it. Fixtures at 1e-10 are not achievable with SLSQP weights (M11). hypothesis is not installed.
- **Acceptance (as written in spec):** python -m pytest fully green incl. §9.3 invariant suite

### MK.C16 Package wiring, dependencies, docs

- **Status / kind:** `conflicts_with_existing` · infrastructure · spec priority: Phase 1 (wiring); Phase 4 (docs/sandbox)
- **Proposed path (spec):** `src/dlab/meanvar/__init__.py; pyproject.toml; docs/`
- **Purpose:** Register dlab.meanvar; deps; sandbox walkthrough; update paper reference + CHANGELOG
- **Existing code:** src/dlab/__init__.py:7 imports only diagnostics, models, statarb. pyproject.toml:10 deps = numpy, scipy. DESIGN.md says 'numpy, scipy only'. README says no repo Python without DESIGN.md sign-off.
- **Gap:** pandas and matplotlib would need to become dependencies, at least as optional extras. DESIGN.md needs an amendment for the new subpackage. The doc update target should be docs/papers/1952-markowitz-portfolio-selection.md plus INDEX.md, not quant_finance_papers_reference.md. The sandbox/ folder does not exist and is not in .gitignore.

### MK open questions recorded by the spec

- [high] D1 solver backend: scipy SLSQP only, or optional cvxpy? — *spec default:* SLSQP with analytic gradient; cvxpy optional behind a flag
- [low] D2 subpackage name: dlab/meanvar vs dlab/portfolio — *spec default:* dlab/meanvar
- [medium] D3 PSD policy default and floor — *spec default:* clip_warn, floor 0 (option 1e-12·trace/N); raise available
- [low] D4 annualization semantics — *spec default:* explicit annualize(mu, sigma, k) scaling both by k under i.i.d.; never implicit
- [medium] D5 corner localization and tolerances — *spec default:* active-set change detection, optional bisection, w_tol=1e-8 absolute; tune in Phase 2
- [low] D6 missing-data policy — *spec default:* caller must choose a dropna/align policy; no imputation in v1
- [low] D7 frontier grid — *spec default:* 50 points, linear in E over the efficient branch
- [medium] U1 real-data source and returns-panel schema (frequency, corporate actions, Flask/SQL) — *spec default:* none; affects estimators I/O only
- [medium] U2 universe definition and size N for first real use — *spec default:* none; drives D1 urgency
- [medium] U3 should long/short (Synthetic Borrow books) move to Phase 1? — *spec default:* no; spec-internal Phase 3 extension
- [low] U4 desk return frequency and reporting annualization convention — *spec default:* none
- [low] U5 integration contract with the Phase 3 exposure engine (FrontierResult serialization) — *spec default:* out of scope
- [medium] U6 benchmark/validation dataset — *spec default:* seeded synthetic suite frozen as regression baseline, optionally a small public real panel
- [medium] (Not in spec) cond(Σ) threshold value for refusing Σ⁻¹ analytics — *spec default:* unspecified ('configurable')
- [high] (Not in spec) SLSQP objective scaling and ftol needed to meet the 1e-8 / 1e-10 targets — *spec default:* none; the scipy default ftol=1e-6 is badly wrong at daily scale
- [high] (Not in spec) pandas and matplotlib inside the library vs the repo's numpy+scipy-only rule; pandas at the edge only? — *spec default:* spec makes them required
- [medium] (Not in spec) test location: tests/meanvar/ vs pyproject testpaths=src/dlab/tests — *spec default:* tests/meanvar/
- [low] (Not in spec) exact Critical Line Algorithm vs grid plus bisection for corner portfolios — *spec default:* grid plus active-set heuristic
- [low] (Not in spec) where does the S1 skewness diagnostic get the returns panel when inputs are a (μ, Σ) pair? — *spec default:* unspecified

**MK Data requirements:**

- None required. All Phase 1-4 acceptance runs on seeded synthetic (μ, Σ) or synthetic return panels, so synthetic data is sufficient.
- Frozen seeded synthetic suite of universes (U6) to commit as regression fixtures; spec mentions 4-asset smoke universe, 100 random seeded universes, 3-asset universes placing X̄ inside/outside the triangle
- Optional small public real returns panel for demo (U6); real desk panel schema/universe unresolved (U1/U2); no data/ folder exists
- Paper provides no numerical data; figures are schematic, so validation is structural only

**MK Packages:**

- numpy, scipy (optimize.minimize SLSQP, optimize.linprog highs, linalg.cho_factor/cho_solve, eigh): already declared
- pandas: required by spec for the I/O types, NOT declared in pyproject (deps numpy>=1.26, scipy>=1.11); 2.2.2 installed locally
- matplotlib: required by spec for plots.py, NOT declared; 3.9.2 installed locally
- pytest: declared as the optional 'test' extra
- cvxpy: optional feature-flagged backend (D1); 1.5.4 and osqp 1.1.2 installed locally but not declared
- hypothesis: optional property tests; NOT installed

**MK Figures:**

- Fig 1 (p.82): attainable (E,V) blob from Dirichlet random long-only weights, with the computed frontier overlaid; 3-5 assets
- Fig 2 (p.85): 3-asset (X₁,X₂) triangle, X̄ inside: dashed isomeans, isovariance ellipse contours, critical line l, efficient path X̄→l→boundary→max-E vertex
- Fig 3 (p.86): same apparatus with X̄ outside the triangle; path starts on a boundary
- Fig 4 (p.86): optional 3D tetrahedron, 4-asset efficient path with corner vertices (spec-internal Phase 4)
- Fig 5 (p.88): optional E plane and V paraboloid surfaces with the path overlay
- Fig 6 (p.88): frontier V vs E, connected parabola segments; compare the all-positive stretch with the analytic oracle
- Fig 7 (p.90): two equal-V portfolios with the connecting segment inside the ellipse; V(λ) ≤ V

**MK Strategy / backtest risks:**

- No backtest. The spec is single-period static analysis, and rebalancing is explicitly excluded (§7 Confirmed 1, paper A1).
- Transaction costs, turnover, market impact and execution are never mentioned. They are neither addressed nor explicitly excluded. ConstraintSet has no turnover or cost terms.
- Out-of-sample evaluation is not specified. DeMiguel 1/N appears only as context, and the comparison allocators (1/N, inverse-variance) are 'thin utilities' with no evaluation harness.
- Look-ahead: from_returns estimates on the full panel. There is no rolling or expanding point-in-time window, so any future backtest built on it would leak information unless windowing is added.
- Survivorship: depends on universe construction (U2) and the panel schema with corporate actions (U1). Both are unresolved and survivorship is not mentioned.
- Estimation error (A3, 'error maximizer') is acknowledged. Mitigation is limited to diagnostics (cond, T<N) plus deferred shrinkage hooks. There is no resampling or robust optimization.
- Solver numerics: SLSQP at default tolerance silently returns wrong weights at daily-return scale (M11), which is an execution-quality risk for any live use.
- Options sleeve deliberately excluded (A4). The CVaR and scenario approach for options is deferred to the Phase 3 exposure engine.

**MK Conventions:**

- Returns: simple arithmetic, decimal (0.05=5%), one row = one period; μ and Σ carry the input periodicity; no silent annualization (explicit annualize(), k-scaling, i.i.d.)
- Measure: physical P only (historical moments). No Q, no discounting, no risk-free asset. Tangency portfolio, CML and Sharpe are out of scope. Outputs carry no measure label, unlike measures.py, which tags 'measure': 'P'/'Q' (src/dlab/measures.py:98,310).
- Weights x = fractions of capital. Baseline 1ᵀx=1 and x≥0. Weights that do not sum to 1 warn and are never renormalized. Stats allow negative weights.
- Frontier axes: E on x and V (variance, not σ) on y, as in the paper's Figs 1/6.
- Covariance: sample, ddof=1 default; symmetrize; PSD clip floor 0 (option 1e-12·trace/N); policies clip_warn (default) or raise.
- Risk contributions are variance-based: RC_i = x_i(Σx)_i sums to V. Marginal variance = 2Σx. effective_n = 1/Σx_i². Herfindahl = Σx_i².
- Tolerances: w_tol = 1e-8 absolute weight for active sets; V clamp tol 1e-12; E6 agreement 1e-12; oracle 1e-8 in V (absolute, so unit-dependent). The cond(Σ) threshold is unspecified.
- Index alignment: assets sorted, index must match between μ and Σ.
- Frontier grid: 50 points, linear in E over [E_GMV, max feasible E], ascending with warm starts.
- Docstrings must cite provenance labels (E1-E6, P1-P5, G1-G2, S1) and mark A/B/C/D and the two-asset forms as 'standard extension'.
- Theta, vega and day-count conventions do not apply here.

**MK Validation targets:**

- E6: two-term = double sum = xᵀΣx to 1e-12
- Euler: ΣRC_i = V; Σpct = 1
- from_returns matches np.cov and np.mean; ddof honored; shuffled columns give identical results
- PSD repair: tiny negative eigenvalue repaired with warning; large violation raises under 'raise'
- Two-asset σ_p², w*, ρ=1 linear σ, ρ=−1 riskless point
- Infeasible E_target raises with the feasible range in the message
- V ≥ 0 within 1e-12; cond and min eigenvalue reported on every estimation
- GMV V ≤ 10k Dirichlet feasible portfolios per universe
- Max-E endpoint = argmax μ vertex; ties flagged
- Footnote 9: equal μ collapses to a single GMV point with a degeneracy flag
- Footnote 12: V(λ) ≤ V, equality only when perfectly (positively) correlated
- Frontier monotone and convex; single parabola on each constant-active-set stretch; 100 seeded universes
- Constrained solver = analytic oracle to ≤1e-8 in V on strictly interior solutions
- Analytic: V(E_gmv)=1/A, dV/dE=0, symmetric parabola
- Critical line affine (R²=1) through X̄; geometry path = N=3 numerical frontier
- Long/short frontier weakly dominates long-only; solver backends agree
- Frozen fixtures: GMV weights and V to 1e-10 (not achievable with SLSQP; see M11)
- Adding an uncorrelated asset does not raise V_GMV (exact harmonic identity recommended)
