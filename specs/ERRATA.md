# ERRATA — verified corrections to the research specifications

**Status:** living register, created 2026-11-23 (Phase 0). **Policy (owner decision D8):** the files in `specs/` are kept *unchanged* as the record of what the originating research claimed. Code follows the corrected mathematics recorded here; every divergence from a spec is cited by its errata ID in the code docstring (`Sources:` line) and in `docs/TRACEABILITY.md`.

**How this was produced.** Each spec was read in full by an independent reviewer who extracted its key mathematical claims; a second, adversarial reviewer then re-derived each claim and checked it numerically (Monte Carlo, quadrature, mpmath high-precision references, independent implementations, or the existing `dlab` code). Evidence below is quoted from those checks. Reviews ran read-only on 2026-11-22 against commit `70101d3`.

**Verdicts.** `INCORRECT` — the claim as written is false; use the correction. `CAVEAT` — true only under the stated conditions; implement with the caveat. `CONFIRMED-CONCERN` — the first reviewer's objection to the spec text was upheld (or a precision note was added); follow the correction. `UNVERIFIABLE` — needs the primary source (PDF not in repo). `ADDITIONAL` — an error found beyond the extracted claims, with severity H/M/L. A further, lower-confidence list per spec records internal inconsistencies flagged by the reader but not independently re-verified.

**Closing an entry.** When code implements the correction, add the implementing function and test id to `docs/TRACEABILITY.md`; do not delete entries here.

## Summary of verdicts

| Spec | Incorrect | Caveat | Confirmed concern | Unverifiable | Additional errors | Verified correct |
|---|---|---|---|---|---|---|
| DO Defined-Outcome Structures | 4 | 8 | 0 | 1 | 15 | 2 |
| GP Greek P&L Attribution | 4 | 8 | 0 | 0 | 15 | 4 |
| GV Greeks / Distributions / Vol-Forecast | 5 | 8 | 1 | 0 | 21 | 2 |
| BS Black-Scholes 1973 (two drafts) | 0 | 6 | 5 | 1 | 13 | 4 |
| ME Merton 1973 Rational Option Pricing | 4 | 8 | 1 | 0 | 15 | 3 |
| MS Derivatives-Lab master spec | 6 | 7 | 0 | 0 | 27 | 2 |
| HP Heston / P-vs-Q / Box-spread rates | 2 | 10 | 1 | 2 | 19 | 0 |
| VS Variance Swaps | 1 | 10 | 0 | 0 | 13 | 3 |
| RV Rough Volatility (RFSV) | 3 | 7 | 1 | 1 | 15 | 3 |
| BA Bachelier 1900 | 3 | 8 | 3 | 0 | 14 | 2 |
| MK Markowitz 1952 | 2 | 9 | 0 | 0 | 14 | 4 |
| **Total** | **34** | **89** | **12** | **5** | **181** | **29** |

Counts include the "Phase 1 additions" (MS-26 to MS-30, ME-26), "Phase 3 additions" (GP-24 to GP-27),
"Phase 4 additions" (DO-25 to DO-27), "Phase 5 additions" (BS-24, BS-25; review round ME-27, ME-28, MS-31) and
"Phase 6 additions" (GV-23 to GV-30, RV-23 to RV-27, MS-32, DO-28), "Phase 7 additions" (HP-30 to HP-33,
MS-33 to MS-38, VS-24) and "Phase 8 additions" (BA-26 to BA-28, MK-25, HP-34, MS-39, MS-40, GV-31 to GV-34;
review round GV-35) sections below: 321 numbered entries in all. Clarifications to existing entries carry no new id and are not counted.

## Headline errata (IMPLEMENTATION_PLAN.md §1.4)

The corrections with the largest effect on what gets built. Full entries (claim, evidence, correction) are in the register below.

| Register ID | Spec § | Error → correction | Plan phase |
|---|---|---|---|
| DO-01 | DEFINED_OUTCOME §4 T1, §10 risk (e) | Heston cap 23.6158% is a quadrature artifact of the existing pricer on the 1%-strike leg, and the "not a bug" instruction is wrong → **13.8086%** (plug 848.31) with converged quadrature | P1 fix, P4 anchor |
| DO-04 | DEFINED_OUTCOME §3.5, §9 item 5 | Upside bound is `cap + (1−m) − K_d/S0` (not `cap + (1−m)`); buffer plateau +0.11%; 1:1 leg below K_b shifted +10.11% | P4 |
| DO-05 | DEFINED_OUTCOME §3.6 | Inception leg deltas +0.988 / −0.390 / +0.189 / −0.241 (Σ≈0.546); printed set is inconsistent | P4 |
| DO-06 | DEFINED_OUTCOME §3.3 | Plug root is unique only for call-spread-arbitrage-free marks; check monotonicity before solving | P4 |
| GP-04 | GREEK_PNL §3.6 | Averaged first-order Greeks already contain the whole 2nd-order expansion → `avg` mode excludes all 2nd-order terms, not only gamma | P3 |
| GP-06 | GREEK_PNL §4.7 | Cross-check σ is 0.525 (not 0.529); τ≈0.143 y | P3 |
| GP-11 | GREEK_PNL §3.7–3.8 | Step-wise/Shapley omit q, so they do not telescope to full revaluation → add q as a factor | P3 |
| GV-02 | GREEKS §3.2 | Rho labelled "b held fixed" is the q-fixed rho; b-fixed rho = −τV (expose both) | P2 |
| GV-07 | GREEKS §3.9 | GJR persistence needs κ = E[z²·1(z<0)], not P(z<0), for skewed innovations | P6 |
| GV-15 | GREEKS §3.9 bridge/VRP | 252-session forecast variance vs ACT/365 τ → match on total variance | P6 |
| RV-02 | ROUGH_VOL §3.4 E10 | Exponent u^{2−2H} must be u^{2H−2}; closed form valid only for H>½ (use the spectral form) | P6 |
| BA-01 | BACHELIER §3.7 | Prime series is a − m/2 + m²/(4πa) − m⁴/(96π²a³) (no cubic term) | P8 |
| BA-02 | BACHELIER §3.13, §9.5 | n=3 calls-of-more root u*=0.436327 (r = 1.093709·a) | P8 |
| BS-02 | BS-1973 v1 §3.5 | Warrant: W = λ·BS(S+(m/n)W, K), λ=n/(n+m); solve by Brent on [0,S] | P5 |
| BS-03 | both BS-1973 drafts §3.1 | "Trader θ = −w₂" is wrong: w₂ = ∂C/∂t already is trader θ (matches code and core-concepts.md) | P1 audit |
| ME-01 | MERTON §3.7 Eq.46 | Formula correct, but evaluate via incomplete-gamma (`gammaincc`), not hyp1f1/Kummer (cancellation/overflow) | P5 |
| ME-05 | MERTON §3.10 Eq.62 | Callable warrant formula valid only for S ≤ K_c+E; for S > S̄ the value is S−E | P5 |
| ME-06 | MERTON §6.3 Eq.12 | Early-exercise gate must be evaluated just before every ex-date, not only at valuation | P5 |
| ME-09 | MERTON §3.2 B16 | American bracket upper bound fails with dividends → F − S·e^{−qτ} + K | P5 |
| HP-01 | HESTON §1.5/§3.3/§5 | Existing pricer is Gil-Pelaez P1/P2 (not Lewis) → the independent cross-check must be Lewis/COS/MC | P1 |
| MS-01 | MASTER §4.10 / HESTON §4.2 | Heston Table-1 7.10%/7.04% are sd(ln S_T) over 6 months; $2.83/$2.81 are BS prices at matched vol, not Heston prices | P8 |
| MS-02 | MASTER §6.7 | Long-T Heston IV tends to the Forde-Jacquier σ∞, not √θ*, when ξ>0 | P7 |
| MS-03 | MASTER §3.6 | Merton series truncation must use λ'T (not λT); log-space Poisson weights | P1 |
| MS-12 | MASTER §3.7 | Implied-vol upper bound for puts is K·e^{−rT}, not S·e^{−qT} | P1 |
| VS-04 | VARSWAP §3.6 | Seasoned MTM needs σ²_{0,t} annualized with A/n_t, and strip (ACT/365) vs realized (252/N_exp) basis reconciliation | P5 |
| VS-05 | VARSWAP §3.6 | Inception swap vega = N_vega·e^{−rT} (equals N_vega only at r=0) | P5 |
| MK-08 | MARKOWITZ §9 | Default SLSQP returns "success" with 75% variance error at daily scale → normalize Σ, ftol ≤ 1e-12, KKT/active-set oracle | P8 |
| MK-11 | MARKOWITZ §1.3/§5.3 | 1/Σx² is the effective number of *holdings*, not "effective number of bets" | P8 |

## DO — Defined-Outcome Structures

Spec: `specs/SPEC_DEFINED_OUTCOME_STRUCTURES.md` · Plan phase(s): P4

### Verified corrections

**DO-01** · INCORRECT · §4 T1 (Heston row) + §4 readings + §10 risk (e) · claim `MC1`
- *Reviewer concern:* Reproduced exactly with dlab, but it is a NUMERICAL ARTIFACT. heston.price default 160 GL nodes on (0,200] misprices the 1%-strike deep call: 721.454 vs forward intrinsic 729.489 (err -8.03/share). With n_nodes>=400 the deep leg is exact and the Heston cap = 13.8086% (plug 848.31): below the marks cap, not above. Do not pin 23.6158% as an anchor. Pre-existing library bug for \|ln(K/S)\|>~3.
- *Claim as written:* Heston (kappa=2, theta=v0=0.0256, xi=0.5, rho=-0.7): plug 921.41, cap 23.6158%; 'expected to be far off… not a bug'
- *Evidence:* Transcription is faithful (T1 row, readings at L227, risk (e) at L423). With the library default (160 GL nodes on (0,200]) I get plug 921.41 / cap 23.6158%. The deep 1%-strike call prices at 721.4544, but forward intrinsic S e^{-qT} - K e^{-rT} is 729.4890, so it is off by -8.03 per share. With n_nodes=400 or 800 the deep leg is exact and the plug is 848.31 / cap 13.8086%. An independent check with the Lewis (2001) single-integral formula and scipy quad on the same characteristic function gives deep call 729.48898 and plug 848.3066, cap 13.80861%. Error by moneyness at 160 nodes vs 1000 nodes: K/S=0.01 gives -8.03, 0.02 gives +1.85, 0.03 gives +0.48, 0.05 gives -0.0018, 0.08 and above give <1e-8. Cause: the integrand oscillates at frequency ln(F/K)=4.64, a period of 1.36, while the Gauss-Legendre spacing in the middle of (0,200] is about pi*100/160=1.96, so the oscillation is under-resolved. The 23.6% cap is a quadrature artifact. The correct Heston cap sits below the marks cap (15.68%), not above it.
- *Correction:* Replace the T1 Heston row with plug 848.31 / cap 13.8086%, recomputed with a converged quadrature (n_nodes>=400, or the Lewis form). Remove the 'expected to be far off ... not a bug' reading and risk (e). Fix the dlab.heston default quadrature, or have HestonPricer price the deep leg by parity/forward intrinsic and assert it against S e^{-qT}-K e^{-rT}. Add a regression test for \|ln(K/S)\|>3.

**DO-02** · CAVEAT · §4 T1 rows 1-5 · claim `MC2`
- *Reviewer concern:* All reproduced to 4dp with the existing library, but only under unstated choices: binomial = CRR (default; LR-801 gives 16.2182%), FDM n_space=301,n_time=200 (default 401 gives 16.2202%), FDM priced per strike (not chain-vectorized), sigma_diff=0.105594.
- *Claim as written:* BS flat 866.27/16.2182%; Binomial 801 866.20/16.2088%; FDM CN 866.28/16.2198%; BS+skew 862.22/15.6756%; Merton 862.83/15.7565%
- *Evidence:* I reproduced all rows with dlab. Flat BS gives 866.27 / 16.2182%. Binomial CRR-801 gives 866.20 / 16.2088%, while LR-801 gives 866.27 / 16.2182%. FDM at 301x200 gives 866.28 / 16.2198%; at the default 401x200 it gives 16.2202%. Skew gives 862.22 / 15.6756%; an independent BS written from scratch with scipy gives the same 862.2231. Merton with sigma_diff=0.105594 gives 862.83 / 15.7565%, and an independent Lewis-CF Merton gives 862.8259 / 15.7565%. The anchors are only reproducible to 4dp under unstated choices: CRR tree, FDM grid 301x200, and per-strike FDM pricing.
- *Correction:* State in T1: binomial=CRR, steps=801. FDM: crank_nicolson, n_space=301, n_time=200, Rannacher on, priced per strike. Merton sigma_diff=0.1055936. Use brentq xtol<=1e-6.

**DO-03** · CAVEAT · §4 T2, §3.9 · claim `MC3`
- *Reviewer concern:* Reproduced exactly when fixed legs are bumped at their own strike only and the plug leg gets a parallel +0.01 on the call vol for all trial K. This bump semantics must be specified.
- *Claim as written:* Base 15.6756%; +1 vol pt: deep +0.0000; long 100% put 14.0154 (-1.6602); short 90% put 17.0251 (+1.3495); short call 17.1439 (+1.4682)
- *Evidence:* I reproduced T2 exactly: base 15.6756, deep +0.0000 (deep vega 9.5e-14), 100% put 14.0154 (-1.6602), 90% put 17.0251 (+1.3495), call 17.1439 (+1.4682). The bumps were sigma(K_i)+0.01 at each fixed leg only, and sigma(K)+0.01 for every trial K of the plug. §6.4 already states these semantics ('bump applied at the leg's strike only; for the plug leg, bump the marks function on the call wing'), so the analyst's concern is only partly new. 'Call wing' is still ambiguous: whether the plug bump also applies for K<F is unstated, though it never matters because the plug is always >1.01 S0. For contrast, a parallel all-leg +1pt bump gives +0.9504, a materially different number.
- *Correction:* In T2/§6.4, state the plug bump as sigma_bumped(K)=sigma(K)+0.01 for all trial K (a parallel shift of the marks function), and the fixed-leg bumps as sigma(K_i)+0.01 at K_i only.

**DO-04** · INCORRECT · §3.5 and §9 item 5 · claim `MC4`
- *Reviewer concern:* Wrong. From the spec's own nav_T, the upside plateau is cap + (1-m) - K_d/S0 (deep call pays S_T - K_d). Mock: 15.7856%, not 16.7856%. Buffer-region return is (1-m) - deep_ratio = +0.11%, not 0.
- *Claim as written:* Fund return at expiry bounded in [nav_T(K_b)/S0 - 1, cap + (1-m)]
- *Evidence:* Use nav_T from §3.5 for S_T>K_c. The deep call pays S_T-K_d, the puts pay 0, and the short call pays -(S_T-K_c). So nav_T=K_c-K_d+(1-m)S0, and the return is nav_T/S0-1 = cap+(1-m)-K_d/S0 = 15.6756+1.11-1.00 = 15.7856%, not 16.7856%. In the buffer region (K_b<=S_T<=K_a), nav_T=K_a-K_d+(1-m)S0, so the return is (1-m)-0.01=+0.11%. Below K_b the return is S_T/S0-1+0.1011, so the 1:1 leg is shifted up by 10.11%, not by the 10% 'buffer width'.
- *Correction:* In §3.5 and §9 item 5, the fund return is bounded in [(1-m)-K_d/S0 + (K_a-K_b)/S0 + (K_b/S0-1), cap+(1-m)-K_d/S0] over S_T>=K_b, which equals [+0.11%, cap+0.11%] for the default ratios. Write the upper bound as cap+(1-m)-deep_ratio.

**DO-05** · INCORRECT · §3.6 · claim `MC5`
- *Reviewer concern:* Total 0.5463 confirmed, but per-leg values do not match (computed +0.9883, -0.3901, +0.1887, -0.2406). Spec's legs sum to 0.51, not 0.55, so they are internally inconsistent.
- *Claim as written:* package delta at inception ≈0.55 (deep call +0.99, long ATM put -0.42, short 90% put +0.24, short cap -0.30)
- *Evidence:* Raw BS deltas at inception under the skewed marks, with plug 862.2231: deep +0.9883, long 100% put -0.3901, short 90% put +0.1887, short cap -0.2406. These total 0.5463, so '≈0.55' holds. The spec's per-leg figures (+0.99, -0.42, +0.24, -0.30) sum to 0.51, so they are internally inconsistent with the 0.55 total. They also match no variant I tried: flat 16% gives 0.988/-0.389/+0.175/-0.258 (total 0.516); sigma_ATM=0.155 gives total 0.550; Ticket-B variants give totals of 0.565-0.599.
- *Correction:* Replace with: deep +0.988, long ATM put -0.390, short 90% put +0.189, short cap -0.241, package ≈0.546 (skewed marks, sticky-strike, raw BS delta).

**DO-06** · CAVEAT · §3.3 · claim `MC6`
- *Reviewer concern:* Uniqueness holds when C(K, sigma(K)) is strictly decreasing, i.e. the smile is call-spread-arbitrage-free (holds for s>=0 skew and all library engines; checked on a 400-pt grid for BS/CRR/LR/FDM). Not guaranteed for arbitrary PerLegMarks/interpolants. The 'iff' is within-bracket only: a global root exists iff 0<c*<S e^{-qT}; c*>=C(K_lo) means cap<1%, not 'budget unattainable'. Low vol (sigma_ATM=0.05) gives c*=-1.41 (no short call needed).
- *Claim as written:* root exists iff 0 < c* < C(K_lo) … unique; brentq on g over [1.01 S0, 3 S0]
- *Evidence:* dC/dK = -e^{-rT}N(d2) + vega*sigma'(K). For s>=0, sigma'(K)<=0, which gives strict decrease; at the plug dC/dK=-0.214. On a 400-point grid over [1.01,3]S0, C(K,sigma(K)) is strictly decreasing for s in {0,0.55,1,-1} but NOT for s=-3 (max diff +0.0104). So uniqueness holds for call-spread-arbitrage-free marks only, not for arbitrary PerLegMarks or interpolants. The 'iff' is bracket-local. Globally a root exists iff 0<c*<S e^{-qT}, and c*>=C(1.01S0) only means cap<1%, so the diagnosis string 'budget unattainably small' is wrong. Caveat on the analyst's low-vol example: c*=-1.41 at sigma_ATM=0.05 holds only when the floor is <=0.05. With the spec's floor of 0.09, near-money vols floor to 9%, c*=+7.14 and the cap is 11.60%.
- *Correction:* §3.3: state uniqueness as conditional on C(K,sigma(K)) being strictly decreasing (no call-spread arbitrage in the marks), and check it before solving. Rename the c*>=C(K_lo) diagnosis to 'plug below K_lo (cap < lower-bracket ratio): lower K_lo'. Unattainable means c*>=S e^{-qT}.

**DO-07** · INCORRECT · §9 item 7 · claim `MC7`
- *Reviewer concern:* Infeasible as stated. Residual at T=1e-6 is -1e-5 to -3.6e-5 at spots away from strikes (carry terms S q T, K r T) and 0.048 at a spot equal to a strike (time value ~0.4 S sigma sqrtT). Needs a smaller T (BS degenerates only at T<=1e-12), spots away from strikes, and a scaled tolerance.
- *Claim as written:* package mark at T=1e-6 within 1e-6 of expiry payoff at several spots
- *Evidence:* Ticket-B legs with sigma_ATM=0.155 skew, package minus payoff at T=1e-6. Away from strikes: S=600 gives -9.9e-6, 650 gives -1.05e-5, 700 gives -3.07e-5, 800 gives -9.1e-6, 900 gives -3.60e-5. These come from carry terms such as S q T and K r T, which are ~1e-5 and exceed 1e-6. At strikes: 665.25 gives -0.0412, 739.17 gives +0.0457, 865.49 gives -0.0535, i.e. time value ≈0.4 S sigma sqrt(T). At T=1e-9 the residual is <=3.6e-8 away from strikes but still ~1.5e-3 at strikes. At T<=1e-12 the library returns exact intrinsic (residual 0) via the degenerate branch, so that test is vacuous.
- *Correction:* Test at T=1e-9 with spots at least 1% away from every strike and tolerance 1e-6*S0, or use a tolerance scaled as (S q + sum K r)T + sum 0.4 S sigma sqrt(T) 1{S near K}. Spots must be away from strikes.

**DO-08** · CAVEAT · §4 F1, §9 item 11 · claim `MC10`
- *Reviewer concern:* Measured 7.41e-6: the anchor test passes, but the stated '7e-6' is rounded down. CRR(201) err 4.0e-3.
- *Claim as written:* LR at 201 steps within 7e-6 of closed form; test \|LR(201)-BS\|<1e-5
- *Evidence:* \|LR(201)-BS\| = 7.4067e-6 (199: 7.56e-6, 203: 7.26e-6). CRR(201) = 4.04e-3. The anchor test (<1e-5) passes, but the prose 'within 7e-6' is false as written.
- *Correction:* Write 'within 7.4e-6 (<1e-5)'.

**DO-09** · CAVEAT · §4 F2 · claim `MC11`
- *Reviewer concern:* Reproduced, but only with S=K=100, T=0.5, r=0.05, q=0.01 (F1's params), which F2 does not state.
- *Claim as written:* ATM calls 7.1433 / 9.1557 / 6.7993 (flat 22%, Merton, Heston)
- *Evidence:* BS 7.1433, Merton 9.1557, Heston 6.7993 reproduce only at S=K=100, T=0.5, r=0.05, q=0.01 (F1's parameters). The heston value is unchanged from 160 to 800 nodes. With T=1, q=0 the values would be 11.2028 / 14.3338 / 10.8144, and with the §4 shared r,q at T=1 they would be 10.0774 / 13.1952 / 9.4973. F2 never states these parameters.
- *Correction:* In F2, state S=100, T=0.5, r=0.05, q=0.01, and the ATM strike K=100.

**DO-10** · UNVERIFIABLE · §4 F8 · claim `MC12`
- *Reviewer concern:* Not reproducible: strike grid and FDM grid unspecified. With 70-130 by 5 strikes I get FDM 0.0071, BAW 0.0992, BjS 0.1178 (BjS<=lattice holds).
- *Claim as written:* max deviations vs 801-step lattice: FDM 0.0045; BAW 0.0974; BjS 0.1210, BjS<=lattice
- *Evidence:* The strike grid, lattice type and FDM grid are unspecified. American puts at S=100, T=1, r=.06, q=.02, sigma=.25 against an 801-step lattice: CRR with K 70-130 by 5 gives FDM 0.0071, BAW 0.0992, BjS 0.1178. LR lattice gives 0.0060 / 0.0976 / 0.1170. A 61-point 70-130 grid gives 0.0074 / 0.1006 / 0.1204. None reproduces 0.0045 / 0.0974 / 0.1210. BjS<=lattice holds for puts in every variant. For calls it fails (BjS slightly above the lattice), so the property must be stated for puts only.
- *Correction:* Specify right=put, the lattice method (CRR/LR), the strike grid, and the FDM n_space/n_time, then recompute the anchors. Restrict the BjS<=lattice claim to the put panel.

**DO-11** · CAVEAT · §2.1, §9 · claim `MC13`
- *Reviewer concern:* Ratios confirmed. The same strikes are exactly 0.0100/1.0000/0.9000 of 739.17, which strongly supports the strike-setting-level interpretation. Cap vs 739.17 = 17.09%, so the target itself depends on open item 2 (74bp).
- *Claim as written:* Ticket B strikes 7.39/739.17/665.25/865.49 = 1.006%/100.63%/90.57%/117.83% of 734.53; cap 17.83% is the reconciliation target
- *Evidence:* 7.39/734.53=1.0061%, 739.17/734.53=100.6317%, 665.25/734.53=90.5681%, 865.49/734.53=117.8291%. Against L=739.17 the ratios are 0.009998 / 1.000000 / 0.899996 / 1.170894. So the fixed strikes are 0.01/1.00/0.90 x 739.17 to rounding, which supports the strike-setting-level interpretation (L is 63bp above the reference). The cap is 17.83% vs ref but 17.09% vs L, a 74bp gap, so the reconciliation target depends on open item 2. Ticket B's T is 367/365=1.0055, not 1.0.
- *Correction:* State the 17.83% target conditionally (vs reference) and give 17.09% vs the 739.17 level. Use Ticket-B T=1.0055 in the harness.

**DO-12** · CAVEAT · §3.3, §6.1, §9 item 1 · claim `MC14`
- *Reviewer concern:* Consistent (\|dC/dK\| < ~1 so a 1e-6 strike error gives <1e-6 < 7.45e-6). Observed residual 7.7e-10. 'Exactly' in §6.2 should read 'to tolerance'.
- *Claim as written:* budget identity \|Pi(K_plug)-mS0\| <= 1e-8 S0 with xtol <= 1e-6
- *Evidence:* \|dPi/dK\|=\|dC/dK\|=0.214 at the plug (<1 in general for s>=0), so an xtol of 1e-6 gives a budget residual <=2.1e-7, well under 1e-8*S0=7.45e-6. My independent BS solve had residual 0.0 (analyst: 7.7e-10). Permuted brackets return the same root. The identity is to tolerance, not exact.
- *Correction:* In §6.2, change 'exactly' to 'to 1e-8 S0'.

**DO-13** · CAVEAT · §3.9 / §9 item 3 · claim `MC15`
- *Reviewer concern:* Confirmed on grids: atm 0.10->0.25: 11.49%->25.15%; r 2%/4.2%/6%: 11.09/15.68/19.64% (skew F re-anchored) or 11.27/15.68/19.50% (F frozen); m 0.98/0.9889/0.995: 12.08/15.68/18.94%. Slope (unasserted) decreases the cap: s 0->1: 16.22%->15.37%.
- *Claim as written:* cap increasing in sigma_ATM, r, m
- *Evidence:* I reproduced the grids. sigma_ATM 0.10/0.16/0.25 gives 11.4898/15.6756/25.1509. r 2%/4.2%/6% gives 11.0913/15.6756/19.6396 with F re-anchored, or 11.2732/15.6756/19.4974 with F frozen. m 0.98/0.9889/0.995 gives 12.0818/15.6756/18.9356. Slope s 0/0.25/0.55/1 gives 16.2182/15.9449/15.6756/15.3695 (decreasing). However, the cap is NOT strictly increasing in sigma_ATM when the 0.09 floor binds: sigma_ATM 0.085/0.09/0.095/0.10 gives 11.6923/11.7830/11.3064/11.4898, and the cap is constant at 11.5965 for sigma_ATM<=0.08. In general sign(dK/dsigma_ATM) = sign(call vega at plug - put-spread vega), so the direction is an empirical result, not a theorem.
- *Correction:* §3.9/§9 item 3: pin the sigma_ATM test grid to stay above the floor (e.g. [0.12,0.16,0.20]), state that the direction is parameter-dependent, and state whether F is re-anchored for rate bumps.

**DO-14** · ADDITIONAL (H) · §3.7 Heston bullet ('Gauss-Legendre 160 nodes on (0,200]')
- *Issue:* The specified quadrature is inadequate for the structure's 1%-strike leg. The integrand oscillates at frequency ln(F/K)=4.64 (period 1.36), but the GL node spacing mid-interval is about 1.96. The deep call is mispriced by -8.03 at K=0.01S0 and +1.85 at 0.02S0 (vs 1000 nodes or Lewis quad). This root cause produces the bogus T1 Heston cap.
- *Correction:* Require n_nodes>=400 (or u_max~50 with 160 nodes, or the Lewis/Carr-Madan form) for \|ln(K/F)\|>3, or price the deep leg by forward intrinsic/parity. Add an assertion \|C(K_d)-(S e^{-qT}-K_d e^{-rT})\|<1e-6 in every pricer adapter.

**DO-15** · ADDITIONAL (H) · §10 major technical risks (e); §4 T1 readings
- *Issue:* The spec tells the coding agent NOT to treat the Heston cap divergence as a bug. The divergence is in fact a numerical bug: with a converged integral the Heston cap is 13.81%, not 23.62%. This instruction would make the agent pin a wrong anchor and suppress the fix.
- *Correction:* Delete risk (e) as worded. Replace it with: 'verify every engine's deep-leg price equals forward intrinsic before comparing caps'.

**DO-16** · ADDITIONAL (M) · §3.9 bullet 1, §4 F7, §9 item 3
- *Issue:* 'Cap strictly increasing in sigma_ATM' is not a theorem and fails under the spec's own skew with floor 0.09. The cap is 11.69/11.78/11.31/11.49% at sigma_ATM 0.085/0.09/0.095/0.10, and flat 11.5965% for sigma_ATM<=0.08. The sign of dK/dsigma equals sign(vega_C(K_plug) - [vega_P(K_a)sigma_a - vega_P(K_b)sigma_b]/sigma_ATM).
- *Correction:* State the direction as empirical. Fix the test grid above the floor-binding region and pin the regression values.

**DO-17** · ADDITIONAL (L) · §3.4 / §5.2 LogMoneynessSkew(forward) / §3.9 rate bullet
- *Issue:* Whether F=S0 e^{(r-q)T} is re-anchored under spot or rate perturbations is unspecified. Re-anchoring F on a spot shock turns 'sticky-strike' into sticky-moneyness. The r-sensitivity differs: 11.09% vs 11.27% at r=2% (re-anchored vs frozen).
- *Correction:* Specify that F is a frozen constructor argument for sticky-strike scenarios. For rate re-solves, state explicitly whether F is recomputed.

**DO-18** · ADDITIONAL (L) · §3.3 (NAV at any time = Pi_mark + (1-m)S0), §3.5 nav_T
- *Issue:* The cash sleeve is held at a constant (1-m)S0 with no accrual at r. That is inconsistent with the risk-neutral framework used for the legs: at T=1, r=4.2%, the sleeve grows by about 0.048% of S0. This offsets the expiry plateau and the NAV identity off inception.
- *Correction:* Write sleeve_t=(1-m)S0 e^{rt} (net of fees, open item 4), or document explicitly that the sleeve is assumed non-interest-bearing.

**DO-19** · ADDITIONAL (L) · §3.5 piecewise description
- *Issue:* '1:1 below K_b (shifted up by the buffer width)' is wrong. The shift is (K_a-K_b)/S0 - K_d/S0 + (1-m) = 10.11%, and the buffer plateau is +0.11%, not 0.
- *Correction:* Write the shift as buffer width - deep ratio + (1-m).

**DO-20** · ADDITIONAL (L) · §6.1 Stability; §5.2 QuoteLadder (PCHIP)
- *Issue:* Non-monotone call prices in K are vertical (call-spread) arbitrage, not butterfly arbitrage, which is non-convexity. PCHIP preserves monotonicity but not convexity, so an interpolated ladder can carry butterfly arbitrage (negative BL density) between nodes even when the nodes pass rational_bounds_report.
- *Correction:* Correct the terminology. Note that root uniqueness needs only monotonicity. If BL/measures are run on the ladder, use a convexity-preserving interpolant or check convexity on a dense grid.

**DO-21** · ADDITIONAL (L) · §6.3 method-check tolerance
- *Issue:* '\|Delta cap\| < 5 bp or \|Delta K\| < 0.5' are not equivalent criteria: \|Delta K\|<0.5 is 6.7 bp of cap at S0=745.38, so the 'or' loosens the test to 6.7bp.
- *Correction:* Use a single criterion, \|Delta cap\|<5bp (or equivalently \|Delta K\|<0.05% of S0 ≈ 0.37).

**DO-22** · ADDITIONAL (L) · §3.6 Gamma dollarization
- *Issue:* Gamma$_1% = 1/2 Gamma (0.01S)^2 M is the second-order P&L of a 1% move. The common desk 'dollar gamma per 1%' (change in Delta$ per 1% move) is Gamma S^2 *0.01*M, which is 200x larger. The key name gamma_usd_1pct is ambiguous.
- *Correction:* Rename to gamma_pnl_1pct_usd, or state the definition next to the key in MarkResult.

**DO-23** · ADDITIONAL (L) · §3.2 edge handling / §6.2 edge cases
- *Issue:* The library returns discounted forward intrinsic only for sigma->0. For T->0 it returns undiscounted spot intrinsic, and only when T<=1e-12. For any T>1e-12 the live formula is used, which is why §9 item 7 at T=1e-6 cannot meet 1e-6.
- *Correction:* Describe the two branches separately, with the 1e-12 threshold.

**DO-24** · ADDITIONAL (L) · §7 Proposed (15.68% vs Ticket B 17.83%)
- *Issue:* This is not a like-for-like comparison. The mock solve uses reference 745.38 (Ticket A), T=1.0 and strikes off S0, while Ticket B has reference 734.53, T=1.0055, and strikes set off 739.17 (a 74bp cap-definition effect).
- *Correction:* Re-run the mock on Ticket-B terms before quoting a gap, or drop the comparison.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| dlab v0.2.0 | false | pyproject.toml:7 version='0.1.0'; src/dlab/__init__.py:12 __version__='0.1.0' |
| 43 passing tests; 'python -m pytest src/dlab/tests -q -> 43 passed' baseline | partly | 43 tests collected (test_models_and_statarb 22 defs + 1 parametrize, test_pricing_core 13, test_measures 7). 4 test_measures fail on numpy 1.26 (np.trapezoid at measures.py:92,93,158). README.md:48/CHANGELOG.md:7/ROADMAP.md:18 still say 36 tests. |
| BS edge: T->0 or sigma->0 returns discounted forward intrinsic with Heaviside delta | partly | black_scholes.py:61-68: sigma->0 discounted-forward intrinsic; T<=1e-12 plain intrinsic |
| Sandbox prototypes for all three algorithms exist in git-ignored sandbox/ | false | No sandbox/ dir; .gitignore has no sandbox entry |
| pip install derivatives-lab[viz] / [io] extras | false | pyproject.toml name='dlab'; only [test] extra |
| Every substantive change gets dated CHANGELOG entry (repo convention) | partly | commit 70101d3 (measures.py, p-vs-q doc) has no CHANGELOG entry; CHANGELOG head is 2026-07-14 |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- Repo state: spec says v0.2.0 and 43 passing; repo is 0.1.0, 43 collected / 39 pass on numpy 1.26 (np.trapezoid); README/CHANGELOG say 36
- §3.5/§9.5 upside bound cap+(1-m) contradicts its own nav_T formula (should subtract K_d/S0)
- §3.6 per-leg inception deltas (-0.42/+0.24/-0.30) don't sum to stated ≈0.55 and don't match recomputation (-0.390/+0.189/-0.241)
- §4 T1 Heston reading + §10 risk (e) ('not a bug') vs actual quadrature bug on the 1%-strike leg
- §9 item 7 tolerance (1e-6 at T=1e-6) infeasible given carry and time-value terms
- §5.2 QuoteLadder 'fully model-free plug solve' vs §6.1 no-extrapolation rule: the 1% deep leg is never inside a quoted range. QuoteLadder signature lacks spot for put parity
- PCHIP described as shape-preserving: it preserves monotonicity, not convexity (butterfly)
- §3.3 existence 'iff 0<c*<C(K_lo)' is within-bracket only; diagnosis 'budget unattainably small' mislabels cap<1% cases
- §6.1/§7 require a separate strike-setting level, but solve_plug(terms, pricer, bracket, xtol) has no such parameter, and pricer spot vs terms.reference is not reconciled
- leg_bump_jacobian(terms, marks, bump) lacks spot/r/q/T
- BufferCapTerms field order (non-default after default) invalid without kw_only
- §5.3 'pip install derivatives-lab[viz]' vs distribution name 'dlab'; no viz/io extras exist
- Phase-1 acceptance 'reproduces the prototype blotter' has no recorded blotter numbers, and the sandbox is absent
- F5/T3 mix Ticket-B strikes with Ticket-A spot/date (745.38, 2026-07-18); r/q/slope/floor/forward anchoring for the daily mark unstated
- T1 'Binomial 801 steps' doesn't say CRR; FDM grid 301x200 differs from library default 401
- F2 omits S/T/r/q; F8 omits strike and FDM grids
- §3.1 ACT/365 vs mock T=1.0 for a 364-day Ticket A term
- §3.2 says T->0 gives discounted forward intrinsic; code gives plain intrinsic at T<=1e-12
- 'git-ignored sandbox/' but .gitignore has no sandbox entry
- Reconciliation target 17.83% (vs 734.53) vs 17.09% (vs 739.17, where strikes are exact ratios): depends on unresolved item 2
- Package GreekVector aggregation across engines mixes vega definitions (Heston dV/d sqrt v0) and theta methods
- §6.2 inception identity 'exactly' vs §9.6/§6.1 tolerance 1e-8 S0; also only holds when valuation spot = reference

### Claims verified correct (usable as validation targets)

- `MC8` (§3.4): skew ≈17.2% at 90% put, ≈16.3% at 100% put, ≈15.0% near plug
- `MC9` (§3.7 / §6.3): sigma_diff = sqrt(max(sigma_ATM^2 - lam(mu_J^2+delta^2), eps))

## GP — Greek P&L Attribution

Spec: `specs/SPEC_GREEK_PNL_ATTRIBUTION.md` · Plan phase(s): P3

### Verified corrections

**GP-01** · CAVEAT · §3.3 Vanna/Volga rows · claim `M2`
- *Reviewer concern:* VERIFIED vs FD (rel ~1e-5 for vanna, ~1e-8 for volga). ATM volga ≈ 0 and vanna ≈ 0 where d2 = 0, so a relative FD tolerance there is ill-posed.
- *Claim as written:* Vanna = −e^{−qτ}φ(d1)d2/σ; Volga = ν d1 d2/σ
- *Evidence:* Transcription faithful. Vanna = ∂Δ/∂σ = e^{−qτ}φ(d1)∂d1/∂σ, with ∂d1/∂σ = −d2/σ. Volga = ∂ν/∂σ = ν·d1d2/σ. Absolute FD differences are vanna ≤3e-9 and volga ≤4e-7 over 5 points. Caveat: vanna = 0 exactly at d2 = 0 and volga = 0 at d1 = 0 or d2 = 0. At the forward ATM point volga = −νστ/4, which is small (about 1% of vega at σ=0.2, τ=0.25) but not zero, so 'ATM volga ≈ 0' is loose. A pure relative tolerance is ill-posed near those zeros, so use abs+rel.
- *Correction:* Use the FD tolerance \|err\| ≤ atol + rtol·\|Greek\| for vanna and volga, or avoid test points at d1 = 0 and d2 = 0.

**GP-02** · CAVEAT · §3.5, §9.3 #2 · claim `M5`
- *Reviewer concern:* Holds for the existing code at regular points (~1e-16). FAILS in the existing degenerate σ→0 branch: theta and rho are set to 0 and delta uses spot moneyness (S=99.5, K=100, r=0.05, τ=1 gives V=4.377 but Δ=0, Θ=0).
- *Claim as written:* Θ + bSΔ + ½σ²S²Γ − rV = 0 to 1e-10 relative to V
- *Evidence:* The identity is the BSM PDE written in t. On the existing pricer over 2000 random points, the residual relative to V is ≤9.3e-13. In the degenerate branch, S=99.5, K=100, r=0.05, τ=1, σ=0 gives V=4.37706, Δ=0, Θ=0, ρ=0 and a PDE residual of −rV = −0.2189 (relative −5%). The true σ→0 limit is Δ = e^{−qτ}·1[F>K] = 1 and Θ = qSe^{−qτ} − rKe^{−rτ} = −4.7561. There is also a discontinuity: σ=1e-11 returns Δ=1, Θ=−4.756, while σ ≤ 1e-12 returns 0, 0. Separately, V underflows to exactly 0.0 deep OTM (S=100, K=300, τ=0.02), so 'relative to V' is 0/0 there.
- *Correction:* In the σ→0 (τ>0) branch use forward moneyness: Δ = ±e^{−qτ}·1, Θ = ±(qSe^{−qτ} − rKe^{−rτ})·1, ρ = ±Kτe^{−rτ}·1, with 1 = 1[F>K] for calls and 1[F<K] for puts, and Γ = ν = 0. Test the PDE with \|res\| ≤ 1e-10·max(\|V\|, 1e-8·S).

**GP-03** · CAVEAT · §3.8 gamma–theta · claim `M6`
- *Reviewer concern:* With BS Greeks and r=q=0 this is an exact algebraic identity. General case: + (rV − bSΔ)Δt. The spec never states the sign explicitly, so it should be pinned down in the tests.
- *Claim as written:* Gamma P&L + Theta P&L ≈ ½ΓS0²[(ΔS/S0)² − σ0²Δt] (r=q=0); with r,q≠0 add bSΔ, rV terms
- *Evidence:* With r=q=0, Θ = −½σ²S²Γ, so ½ΓΔS² + ΘΔt = ½ΓS0²[(ΔS/S0)² − σ0²Δt] exactly. Generally, Θ = rV − bSΔ − ½σ²S²Γ, so Gamma+Theta P&L = ½ΓS0²[…] + (rV − bSΔ)Δt. The numerical difference at S=100, K=95, r=0.05, q=0.02 is 0.0. Caveat: §3.8 frames this for a delta-hedged position. For a self-financed delta hedge (cash at r, short stock paying q), the (rV − bSΔ)Δt term cancels exactly against hedge financing, so the carry terms belong only in the option-only Gamma+Theta decomposition. The spec does not say which.
- *Correction:* State explicitly: Gamma P&L + Theta P&L = ½ΓS0²[(ΔS/S0)² − σ0²Δt] + (rV0 − bS0Δ0)Δt. For a self-financed delta-hedged book the second term is offset by hedge financing.

**GP-04** · INCORRECT · §3.6 Greek evaluation point 'avg' · claim `M7`
- *Reviewer concern:* Only true when S alone moves. Δ1 also contains Vanna·Δσ + Charm·Δt, so avg mode half-absorbs the vanna and charm terms too. Combining Level B with avg mode double-counts the cross terms, and relabeling ½(Δ1−Δ0)ΔS as 'gamma' mixes vanna and charm into it.
- *Claim as written:* ½(Δ0+Δ1)ΔS ≈ Δ0ΔS + ½Γ(ΔS)²; omit separate gamma term
- *Evidence:* Δ1 − Δ0 = ΓΔS + VannaΔσ + CharmΔt + O(3). Numerically, ½(Δ1−Δ0)ΔS − [½ΓΔS² + ½VannaΔSΔσ + ½CharmΔSΔt] scales by about 8 per halving (−4.2e-3, −5.4e-4, −6.8e-5, −8.5e-6), which confirms that the 're-labeled gamma' contains half of the vanna and charm P&L. Averaging all first-order Greeks (delta, vega, theta) is the trapezoid rule on ∫∇V·dx, which captures the full second-order expansion. Its residual is third order (1.9e-3, 3.0e-4, 3.9e-5) against −1.7e-2, −1.8e-3, −3.7e-4 for Level B with t0 Greeks. Adding Level B cross terms on top of avg mode therefore double-counts vanna, volga and charm in full. Also, ½(Δ0+Δ1)ΔS contains the whole gamma P&L ½ΓΔS², not 'approximately half of the gamma effect'.
- *Correction:* In 'avg' mode, drop all second-order terms (gamma, vanna, volga, charm), not only gamma. Avg mode must be exclusive with Level B. If a 'gamma' label is wanted, report ½(Δ1−Δ0)ΔS as 'delta-convexity (gamma + ½vanna + ½charm)'. Extend the §9.1 test to joint moves.

**GP-05** · CAVEAT · §4.7 step 1-2 · claim `M8`
- *Reviewer concern:* VERIFIED: σ = 0.54037, τ = 0.13879 (50.7 days). At those parameters BS gives Γ = 0.0197, vega 0.148/pt, Θ −0.0789/day, Δ 0.540.
- *Claim as written:* σ² = −2Θ_annual/(S²Γ) ⇒ σ ≈ 0.540; τ = 15/(10,000×0.540×0.02) ≈ 0.139 y (≈51 days)
- *Evidence:* σ = sqrt(2·0.08·365/(1e4·0.02)) = 0.540370 and τ = 15/(1e4·0.540370·0.02) = 0.138794 y = 50.66 days. Both identities are exact in BSM: Θ = −½σ²S²Γ (r=q=0) and ν/Γ = S²στ for any q, b. Caveat: the ratios Θ/Γ and ν/Γ fix σ and τ but not the level of Γ. At these parameters BS gives Γ = 0.019717, vega 0.14788/pt, Θ −0.078867/day and Δ 0.54009, so the printed set is over-determined and inconsistent (as the spec concludes).

**GP-06** · INCORRECT · §4.7 cross-check · claim `M9`
- *Reviewer concern:* σ is WRONG: the joint solve gives σ = 0.5253 (GREEKS spec says 52.5%, consistent). τ = 0.1428 (52.1 d) ✓, Θ −0.0756/cal day ✓, −0.1095/trading day ✓, Δ 0.5395 ✓, b = −0.138 ✓. With 1–2 significant-figure inputs, the 'calendar-day' conclusion is suggestive at best.
- *Claim as written:* solving gamma = 0.02 and vega = 0.15/pt jointly gives σ ≈ 0.529, τ ≈ 0.143 y (≈52 d); BS theta ≈ −0.076/calendar day vs ≈ −0.110/trading day; delta ≈ 0.54; delta 0.50 needs b ≈ −σ²/2 ≈ −14%
- *Evidence:* Joint solve of Γ = 0.02 and ν = 15 (S=K=100, r=q=0) by fsolve gives σ = 0.525317 and τ = 0.142771 y (52.11 d). The spec's σ ≈ 0.529 with τ = 0.143 gives Γ = 0.019843 and ν = 15.011, so it does not satisfy Γ = 0.02. The downstream numbers are consistent with 0.5253: Θ = −0.075605/calendar day, −0.109507/trading day, Δ = N(σ√τ/2) = 0.53953, b = −σ²/2 = −0.13798. Minor caveat: b = −14% only gives Δ = 0.50 via r = −14% with q = 0. Via q = 14%, Δ = e^{−qτ}/2 ≈ 0.490, and r ≠ 0 also breaks the r=q=0 premise of step 1.
- *Correction:* σ ≈ 0.525 (52.5%), τ ≈ 0.143 y (≈52 d). The remaining cross-check numbers stand.

**GP-07** · CAVEAT · §9.4 golden values · claim `M10`
- *Reviewer concern:* Arithmetic VERIFIED. The +58 fixture mixes units deliberately (Δσ = 1 vol point × display vega, Δt = 1 day × display theta). The test must route it through the ConventionSet, not through raw Greeks.
- *Claim as written:* 100×0.50 = 50; ±$50; 0.52; 52; 15; ±$15; −8; +51; −49; combined 100×(0.50+0.01+0.15−0.08) = +58; raw vega 15; trap 0.15
- *Evidence:* Arithmetic: 50, ±50, 0.52, 52, 15, ±15, −8, 51, −49, and 100·(0.5·1 + ½·0.02·1² + 0.15·1 − 0.08·1) = 58, raw vega 0.15/0.01 = 15, trap 100·0.15·0.01 = 0.15. All are correct. Caveat: in IEEE doubles the combined fixture evaluates to 58.00000000000001, by either the display route or the raw route (15·0.01 and −29.2/365). The 'reproduced exactly' requirement (A10, Phase 1 acceptance) would therefore fail with ==. The +58 fixture also mixes display units by design and must go through the ConventionSet.
- *Correction:* Compare golden values with pytest.approx(rel=1e-12). Compute the combined fixture from raw Greeks (ν = 15, Θ = −29.2/yr) with Δσ = 0.01 and Δt = 1/365.

**GP-08** · CAVEAT · §9.6 Taylor accuracy table · claim `M12`
- *Reviewer concern:* These only reproduce with the UNROUNDED step-1 parameters (σ = 0.54037, τ = 0.13879); the rounded values give 47.05/47.12, etc. Row 5 Level A computes to −375.45. The 'Level B' column is vanna + volga only and leaves out charm·ΔS·Δt, contradicting §3.6. With charm: 47.07, 61.93, 301.76, −449.00, −378.79.
- *Claim as written:* σ=0.540, τ=0.139, 100 units, Δt=1d: (+1,0) 47.03/47.11/47.11; (+1,+.01) 61.73/61.90/61.97; (+5,+.01) 300.66/301.59/301.96; (−10,0) −445.10/−449.39/−449.39; (−10,+.05) −384.01/−375.46/−379.19
- *Evidence:* With the unrounded σ = 0.540370 and τ = 0.138794, the dlab pricer gives full revaluation 47.0335, 61.7295, 300.6586, −445.0997, −384.0103 and Level A 47.1081, 61.8956, 301.5911, −449.3922, −375.4546. Row 5 Level A therefore rounds to −375.45, not −375.46. With the stated rounded σ = 0.540, τ = 0.139, the values are 47.045/47.119, 61.752/61.918, 300.681/301.613, −445.098/−449.389 and −383.961/−375.396, which do not match the table. The 'Level B' column (vanna and volga only: 47.108, 61.968, 301.959, −449.392, −379.186) omits Charm·ΔS·Δt, which §3.6 includes. With charm the values are 47.069, 61.929, 301.762, −448.998, −378.792. Observation (2) even lists 'charm·Δt' as omitted. Observation (2) still holds with charm included: rows 2 and 3 have residuals −0.199 and −1.104 against −0.166 and −0.933 for Level A.
- *Correction:* Either quote σ = 0.54037 and τ = 0.13879 or regenerate the table at the stated values. Fix row 5 Level A to −375.45. Rename the column to 'A + vanna + volga', or add the §3.6 Level B column (47.07, 61.93, 301.76, −449.00, −378.79).

**GP-09** · CAVEAT · §9.3 #6, Phase 2 acceptance · claim `M13`
- *Reviewer concern:* VERIFIED asymptotically. Measured ratios: σ = 0.2 gives 9.05, 8.58, 8.31; σ = 0.54 gives 8.12, 8.06, 8.03. The tolerance has to allow ~13% at the 2% end for low vol.
- *Claim as written:* halving ΔS divides Level A residual by ≈8 (τ = 0.25, ΔS from 2% to 0.25% of S)
- *Evidence:* For pure-spot moves the Level A residual is (1/6)·Speed·ΔS³ + O(ΔS⁴), so the ratio → 8 as ΔS → 0. Measured at τ=0.25, ΔS = 2%→1%→0.5%→0.25%: σ=0.2, K=100, r=q=0 gives up moves 9.05, 8.58, 8.31 and down moves 6.41, 7.29, 7.66. σ=0.2, K=105, r=0.05 gives up moves 6.95, 7.51, 7.76. σ=0.54 gives 7.75 to 8.22. The 4th-order term is sign-asymmetric, so at the 2% end the deviation reaches about 20% (6.41), not the extractor's ~13%. Points where Speed = 0 (d1 = −σ√τ) would give a ratio near 16.
- *Correction:* Use tolerance ±25% on the 2%→1% ratio, or regress log\|res\| on log\|ΔS\| and assert slope 3 ± 0.15. Avoid points where Speed ≈ 0.

**GP-10** · INCORRECT · §9.2 · claim `M14`
- *Reviewer concern:* INFEASIBLE. A one-sided 1-day theta has relative error 1.3e-3 to 5e-3; a central 1-day bump gives 4e-6 to 5e-5. Needs a central bump with smaller h (τ-capped) or a looser theta tolerance.
- *Claim as written:* Θ ≈ [V(τ−h_t) − V(τ)]/h_t with h_t = 1 day; relative error < 1e-5 for first-order Greeks
- *Evidence:* For a forward 1-day difference the error ≈ ½Θ_t·h, so the relative error is about h/τ. At τ in 0.139–1 y the measured relative errors are 3.6e-4 to 5.0e-3, rising to 1.2e-2–1.6e-2 at τ = 0.05. A central 1-day difference gives 3.3e-7 to 4.9e-5 (also above 1e-5 at τ = 0.139 and 0.25), and 3.3e-4–4.4e-4 at τ = 0.05. A central difference with h = 1e-5 y gives ≤6.6e-10. Also, §9.2 calls the scheme 'central differences' but the theta formula is one-sided.
- *Correction:* Use central differences in τ with h_t = min(1e-5, τ/10) years for the Greek-verification test. Keep the 1-day forward difference only as a separate 'one-day carry' diagnostic with tolerance about 2h/τ.

**GP-11** · INCORRECT · §3.8 step-wise vs §3.7 · claim `M15`
- *Reviewer concern:* Only exact if q is unchanged or added as a factor. The same applies to Shapley factors=('t','S','sigma','r').
- *Claim as written:* step-wise components (t,S,σ,r) 'telescope, so they sum exactly to the full-revaluation P&L'; full revaluation uses (S,σ,t,r,q)
- *Evidence:* The step-wise steps are t, S, σ, r, so their sum telescopes to V(S1,σ1,t1,r1,q0) − V0, whereas §3.7 uses q1. Test with K=95, τ=0.5, S 100→101, σ 0.30→0.31, r 0.05→0.051, q 0.02→0.025, Δt = 1 day: full revaluation = 0.75199, sum of steps = 0.91965, gap −0.16767. The same holds for Shapley efficiency with factors ('t','S','sigma','r'), because V(F) ≠ V1. Level B also has no Δq term.
- *Correction:* Add 'q' as a factor (Shapley k=5 → 32 revaluations) or report an explicit 'other/dividend' step V1 − V(S1,σ1,t1,r1,q0). The efficiency claim then holds.

**GP-12** · CAVEAT · §3.10 · claim `M16`
- *Reviewer concern:* The true change in delta dollars is N[0.01ΔS + 1.01·0.01ΓS²]. NΓS²/100 is the gamma-only part, so the label is loose.
- *Claim as written:* '1% gamma' = NΓS²/100 = change in delta dollars for a 1% move
- *Evidence:* At S=K=100, σ=0.2, τ=0.25 the true change in delta dollars d(ΔS) for +1% is 4.5077. ΓS²/100 = 3.9844, and the change in Δ at fixed S, (Δ(1.01S) − Δ(S))·S, = 3.9483. The extractor's N[0.01ΔS + 1.01·0.01ΓS²] = 4.5442 is itself only first order in Γ (the O(speed) term is missing). ΓS²/100 is the gamma-only change in hedge notional at a fixed price.
- *Correction:* Label it as '1% gamma = change in Δ (units) for a +1% move, × S (≈ NΓS²/100)', not 'change in delta dollars'.

**GP-13** · ADDITIONAL (M) · §3.6 Greek evaluation point, 'avg' pitfall sentence
- *Issue:* 'averaged delta already contains approximately half of the gamma effect' is wrong. ½(Δ0+Δ1)ΔS ≈ Δ0ΔS + ½ΓΔS² contains the whole gamma P&L. Averaging vega and theta as well absorbs vanna, volga, charm and veta, so the only-gamma omission rule leaves cross terms double counted under Level B.
- *Correction:* Say averaged first-order Greeks reproduce the full second-order expansion (trapezoid rule, O(\|Δx\|³) error). Avg mode excludes every second-order term.

**GP-14** · ADDITIONAL (M) · §6 A1 edge case 'σ→0: same treatment as τ→0' (tested per §9.1)
- *Issue:* Applying the τ≤0 treatment (Θ = nan, spot-moneyness delta) to σ→0 is wrong. The σ→0, τ>0 limit has well-defined Greeks: Δ = e^{−qτ}·1[F>K], Θ = (qSe^{−qτ} − rKe^{−rτ})·1[F>K], ρ = Kτe^{−rτ}·1[F>K]. The existing code also zeroes Θ and ρ and uses spot moneyness. The result breaks §9.3 #2 (residual −0.219 at S=99.5, K=100, r=0.05, τ=1) and creates a jump between σ = 1e-11 and σ = 1e-12.
- *Correction:* Specify forward-moneyness limits for σ→0 and reserve nan theta for τ≤0 only. Add a continuity test across the σ threshold.

**GP-15** · ADDITIONAL (M) · §9.2 (vanna/volga/charm 'by corresponding differences', 1-day time bump)
- *Issue:* Charm from a 1-day one-sided difference of Δ has relative error 2.8e-3 to 1.4e-2 (τ from 1.0 down to 0.05), which fails the stated 1e-3 second-order tolerance. The section heading says 'central differences', which contradicts the one-sided theta formula.
- *Correction:* Use central τ-differences with h = min(1e-5, τ/10) for theta and charm.

**GP-16** · ADDITIONAL (L) · §3.6 'Error order'
- *Issue:* The O(‖Δx‖³) claim needs a complete second-order expansion. Level A omits vanna, volga and charm, so its residual is O(‖Δx‖²) for joint moves. Level B still omits veta (∂ν/∂t·ΔσΔt), ½Θ_tt·Δt², rate cross terms and Δq. Under diffusive scaling (ΔS ~ √Δt), Charm·ΔS·Δt is the same order as the speed term.
- *Correction:* State the order per level. Third order holds only for Level B along (S, σ) with Δt = Δr = Δq = 0. A9's 'third order near the centre' applies to Level B, not Level A.

**GP-17** · ADDITIONAL (L) · §9.3 #1 (put–call identities to 1e-12)
- *Issue:* An absolute 1e-12 tolerance does not scale. At index-level strikes (S, K in 4000–7000, τ up to 3) the existing pricer's errors are 1.4e-12 for price and 3.6e-12 for rho, which fails.
- *Correction:* Use a relative tolerance, e.g. \|err\| ≤ 1e-12·(S + K·max(τ, 1)).

**GP-18** · ADDITIONAL (L) · §9.3 #2 (PDE 'relative to V')
- *Issue:* V underflows to exactly 0.0 for deep-OTM short-dated options (S=100, K=300, τ=0.02), making the relative check 0/0.
- *Correction:* Use the denominator max(\|V\|, 1e-8·S) or a combined atol/rtol.

**GP-19** · ADDITIONAL (L) · §8 Phase 2 acceptance (Shapley/step-wise within 1e-10 relative)
- *Issue:* Relative to the P&L, the check is ill-posed when net P&L ≈ 0 (e.g. a hedged four-leg structure). Floating-point telescoping error scales with eps·Σ\|V(A)\|, not with \|ΔV\|.
- *Correction:* Measure the tolerance relative to max(\|V0\|, \|V1\|) per position, e.g. 1e-12·max\|V\|.

**GP-20** · ADDITIONAL (L) · §9.4 / §6 A10 / §8 Phase 1 acceptance 'reproduced exactly'
- *Issue:* In floating point, 100·(0.50 + 0.01 + 0.15 − 0.08) = 58.00000000000001, so exact equality fails.
- *Correction:* Use pytest.approx(rel=1e-12) for golden values.

**GP-21** · ADDITIONAL (L) · §3.3 note on charm conventions
- *Issue:* 'some quote −∂Δ/∂τ per day' is given as a differing sign convention, but −∂Δ/∂τ = ∂Δ/∂t has the same sign as the spec's charm. Only the units differ. The sign-flipped convention is +∂Δ/∂τ.
- *Correction:* Say vendors differ in sign (+∂Δ/∂τ vs ∂Δ/∂t) and in unit (per day vs per year).

**GP-22** · ADDITIONAL (L) · §9.6 table caption and Observation (2)
- *Issue:* The caption gives σ = 0.540 and τ = 0.139, but the numbers need the unrounded σ = 0.54037 and τ = 0.13879. Row 5 Level A should be −375.45. The 'Level B' column omits charm, contradicting the §3.6 Level B definition (details in M12).
- *Correction:* Regenerate the table at the stated parameters, or state the unrounded values. Add a true Level B column.

**GP-23** · ADDITIONAL (L) · §4.7 inconsistency paragraph
- *Issue:* 'Delta 0.50 needs b ≈ −σ²/2' is only exact via r ≈ −13.8% with q = 0. Via q ≈ 13.8%, Δ = e^{−qτ}/2 ≈ 0.490. Any r ≠ 0 also invalidates the r = q = 0 gamma–theta inference in step 1. The cross-check σ should be 0.525, not 0.529 (M9).
- *Correction:* Qualify the statement as r = −σ²/2 with q = 0 and correct σ to 0.525.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| Phase 1 shipped as v0.2.0 with 43 passing tests and opt-in Greeks (§2.2, §7.1 #6, §10.3 #7) | partly | pyproject.toml version 0.1.0; src/dlab/__init__.py:12 __version__='0.1.0'; 43 tests but 39 pass/4 fail (measures.py:92-93,158 use np.trapezoid with numpy 1.26); opt-in greeks true (result.py:7-8, api.py:29) |
| DESIGN.md copy is marked PROPOSED — no code generated | false | DESIGN.md:3 'Status: APPROVED — 2026-07-14' |
| Existing packages: dlab.core, dlab.models (7 models), dlab.vol.implied, dlab.calibration, dlab.measures | partly | calibration/ absent (DESIGN.md:4 defers it to Phase 2); others exist |
| Pricing contract price(option, mkt, **params) -> PricingResult | partly | api.py:25 price(option, market, model='black_scholes', greeks=False, **params); model functions are price(S,K,T,r,sigma,q,right,greeks) |
| Option needs to gain a multiplier | false | instruments.py:19 multiplier: float = 100.0 already exists |
| §11 dollar Greek definitions and 'never persist display-scaled' (incl. rho dollars per 1%) | partly | docs/option-pricing-models.md:470-483; the §11 table has no rho row |
| p_vs_q_measures_reference.md §9.4 recalibration decomposition; sticky-strike flagged as bridge to hedging P&L attribution | partly | Renamed docs/p-vs-q-measures.md:294 (§9.4 ✓); sticky bridge is at :341 (§12), not §9.4 |
| heston_1993_reference.md §6.6 on recalibration | false | docs/papers/1993-heston-closed-form-stochastic-volatility.md has sections 1.0–1.7 only; no §6.6 (dangling ref also in p-vs-q-measures.md:294) |
| Tests run via python -m pytest; new tests in top-level tests/ | partly | pyproject testpaths=['src/dlab/tests'], so a top-level tests/ would not be collected |
| dlab.structures four-leg packages exist (§5.6) | false | no src/dlab/structures (proposed by SPEC_DEFINED_OUTCOME_STRUCTURES) |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- §7.1 #4 lists the gamma-dollar convention as CONFIRMED [PROJECT], but §3.10, §7.3 #12 and §10.4 #4 treat it as unresolved / a human decision.
- §9.6 'Level B (adds vanna, volga)' leaves out charm·ΔS·Δt (and rho), contradicting the §3.6 Level B definition and the ConventionSet default taylor_level='B'.
- §4.7 cross-check σ ≈ 0.529 is wrong (0.5253); the GREEKS spec has 52.5%.
- §9.6 states σ=0.540, τ=0.139, but the printed numbers need unrounded σ=0.54037, τ=0.13879; row 5 Level A is −375.45, not −375.46.
- Phase 1 acceptance ('Level B residual smaller than Level A in documented cases') conflicts with §9.6 rows 2–3, where Level B is worse (with or without charm); the result depends on which cases are picked.
- §9.2's <1e-5 first-order tolerance is incompatible with its own one-sided 1-day theta bump (measured 1e-3 to 5e-3).
- §3.7 full revaluation includes q, but step-wise/Shapley factor lists omit q, so the 'exact telescoping' claim fails when q moves.
- The avg-mode rule only prevents gamma double counting; vanna/charm are also half-absorbed by averaged delta under Level B.
- §6 A1 wants Θ=NaN + flag at τ≤0; existing black_scholes.py:98 returns 0. Existing σ→0 Greeks (delta by spot moneyness, theta = rho = 0) contradict the spec's forward-moneyness rule and the PDE identity.
- §5.2 says all dataclasses are frozen=True, but the existing GreekVector is slots-only and mutable; Instrument uses right 'C'/'P' and expiry as a date vs the existing 'call'/'put' and float years.
- §5.1 puts tests in a top-level tests/, but pyproject testpaths = src/dlab/tests, so they wouldn't run under 'python -m pytest'.
- The proposed scenario_grid(positions, snapshot, …) collides with the existing dlab.core.market.scenario_grid(spot, sigma, …).
- §5.3 says 'Taylor attribution uses whichever Greeks the model returns', but Heston's vega is ∂V/∂√v0 (heston.py:27,127). Multiplying it by a sticky-strike Δσ_implied is a definition/unit mismatch.
- matplotlib (viz/) and pandas (dlab.io) conflict with DESIGN.md's numpy+scipy-only rule unless shipped as optional extras.
- Cites old filenames (p_vs_q_measures_reference.md, sabr_hagan_2002_reference.md, heston_1993_reference.md §6.6, merton_1973_reference.md); §6.6 doesn't exist.
- Claims 'all 43 existing tests must keep passing', but 4 currently fail (np.trapezoid with the numpy 1.26 floor).
- Suggested location docs/specs/ vs the actual specs/ (untracked).
- §5.1 proposes 'Option gains multiplier', which is already present (instruments.py:19).

### Claims verified correct (usable as validation targets)

- `M1` (§3.3 Charm row + note): Charm_C = q e^{−qτ}N(d1) − e^{−qτ}φ(d1)(2bτ−d2σ√τ)/(2τσ√τ); Charm_P = −q e^{−qτ}N(−d1) − e^{−qτ}φ(d1)(2bτ−d2σ√τ)/(2τσ√τ); 'derived for this spec… must be verified against central finite differences'
- `M3` (§3.3 notes): ∂V/∂q: call −Sτe^{−qτ}N(d1); put +Sτe^{−qτ}N(−d1)
- `M4` (§3.4): Θ_C − Θ_P = qSe^{−qτ} − rKe^{−rτ}; ρ_C − ρ_P = Kτe^{−rτ}; Δ_C − Δ_P = e^{−qτ}
- `M11` (§9.5 Hull benchmark): S=49, K=50, r=0.05, σ=0.20, τ=20/52: price 2.4005, Δ 0.5216, Γ 0.06554, ν 12.105, Θ −4.3053/yr (−0.01180/cal day), ρ 8.9070

## GV — Greeks / Distributions / Vol-Forecast

Spec: `specs/SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST.md` · Plan phase(s): P2 (Track G), P3 (Track A core), P6 (Tracks D, V), P8 (labs)

### Verified corrections

**GV-01** · CONFIRMED-CONCERN · §3.2 tables + verification note · claim `M1`
- *Reviewer concern:* VERIFIED here vs central FD at (100,105,0.4,.05,.03,.25), (100,90,1,.03,-.02,.4), (7450,7500,5/252,0,0,.18), calls and puts; agreement limited only by FD step. Charm form also equals SPEC_GREEK_PNL_ATTRIBUTION §3.3 form. Still require grid test.
- *Claim as written:* §3.2 higher-order closed forms: Vanna=-e_bφ(d1)d2/σ; Volga=νd1d2/σ; Charm, Veta, Speed=-Γ/S(1+d1/(σ√τ)), Zomma=Γ(d1d2-1)/σ, Color=Γ[(r-b)+bd1/(σ√τ)+(1-d1d2)/(2τ)], Ultima=Volga/σ(d1d2-d1/d2-d2/d1-1); time Greeks =+∂/∂t
- *Evidence:* Transcription is faithful (§3.2 lines 165-177 and the note at 179). I re-derived all 13 Greeks and compared each with central FD, using the calendar sign -∂/∂τ, at 5 points × call/put: (100,105,.4,.05,.03,.25), (100,90,1,.03,-.02,.4), (7450,7500,5/252,0,0,.18), (80,100,.1,.05,.05,.3), (130,100,2,.01,.04,.15). The largest relative error was about 1e-3, and only for speed. Speed's FD error then fell 7.8e-2 → 7.2e-4 → 7.2e-6 as h_S/S went 1e-2 → 1e-3 → 1e-4, which is pure O(h²) FD error. The alternative vanna form ν/S(1-d1/(σ√τ)) matches to 1e-16. Theta (call and put) also matches FD.
- *Correction:* None to the formulas. Ultima has no real singularity (see additional_errors).

**GV-02** · INCORRECT · §3.2 first-order table · claim `M2`
- *Reviewer concern:* WRONG LABEL. The formula is the q-fixed rho (b=r−q moves with r) and matches existing black_scholes.py:80. With b held fixed, rho=-τV (Black-76 case): numerically -1.872 vs 15.546 at the spec's point. The label must be swapped before exposing 'both variants'.
- *Claim as written:* Rho: call τKe^{-rτ}N(d2), put -τKe^{-rτ}N(-d2) '(for b held fixed ...)'
- *Evidence:* In the spec the formula carries the label '(for b held fixed ...)'. FD with b fixed gives -1.8722 at (100,105,.4,.05,.03,.25) call, while bumping r and b together (q fixed) gives 15.54598. The spec formula τKe^{-rτ}N(d2) = 15.54598 matches the q-fixed bump. Analytically, with F=Se^{bτ} independent of r, V=e^{-rτ}[F N(d1) - K N(d2)], so ∂V/∂r\|_b = -τV. Same pattern at every test point. The formula matches black_scholes.py rho_ = K*T*df_r*N(d2) (q fixed).
- *Correction:* Label the printed formula as rho with q fixed (b=r-q moves with r). The b-fixed variant (Black-76 / futures) is rho_b = -τV for calls and puts. Expose both and name them explicitly.

**GV-03** · INCORRECT · §3.2 boundary conditions · claim `M3`
- *Reviewer concern:* WRONG FOR VANNA. Vanna is bounded by about φ(1)/σ (1.344 at σ=.18) for every τ and goes to 0 at S=K (0.0013 at 0.01 sessions). It matches the spec's own ±27 ES/vp (=20·1.34) being τ-independent. Charm max grows like τ^{-1} (31→3052 from 1→0.01 sessions).
- *Claim as written:* τ→0: 'Γ, vanna, charm, color, speed diverge like τ^{-1/2} to τ^{-3/2} at S=K'
- *Evidence:* In BSM with b=r=0, K=7500, σ=.18: max_S\|vanna\| is 1.3596, 1.3491 and 1.3458 at 1, 0.1 and 0.01 sessions, which tends to φ(1)/σ = 1.3443. Vanna at S=K is 0.01257, 0.00397, 0.00126 (∝√τ → 0). So vanna stays bounded and does not diverge. Charm at S=K grows like τ^{-1/2} (-0.285, -0.901, -2.850), but its maximum over S grows like τ^{-1} (30.8, 306, 3052). Γ at K grows like τ^{-1/2}. Color at K grows like τ^{-3/2}. Speed at K grows like τ^{-1/2}, with its maximum over S growing like τ^{-1}.
- *Correction:* Remove vanna from the diverging list. It is bounded by about φ(1)/σ, that peak sits at S≈K e^{±σ√τ}, and vanna is 0 at S=K. State that max_S \|charm\| and max_S \|speed\| grow like τ^{-1} even though their values at S=K grow only like τ^{-1/2}. That τ^{-1} growth is what the τ_min clamp has to handle.

**GV-04** · CAVEAT · §3.5.3 · claim `M4`
- *Reviewer concern:* Arithmetic verified (τ*_sessions=σ/(0.02d), independent of Δt). This is the authors' own heuristic: it compares expected ½ΓS²σ²Δt with the s.d. (not mean \|·\|) of νΔσ and ignores Corr(ΔS,Δσ). d≈2.25 vp/day is high for ATM SPX IV, so the 4-session match is weak evidence.
- *Claim as written:* Flip heuristic R(τ)=σ√Δt/(2τσ_σ), τ*=σ√Δt/(2σ_σ); with σ=0.18, Δt=1/252: τ*_sessions≈9.0/d; Helvia 4 sessions ⇔ d≈2.25 vol pts/day
- *Evidence:* Substituting ν=ΓS²στ gives R = σ√Δt/(2τσ_σ) and τ* = σ√Δt/(2σ_σ). With σ_σ = 0.01·d/√Δt, τ*/Δt = σ/(0.02d) = 9/d, so 4 sessions means d = 2.25. The arithmetic is right. Caveats: (a) the numerator is the mean of ½Γ(ΔS)² while the denominator is the s.d. of νΔσ. For a delta-hedged position the gamma-minus-theta P&L ½ΓS²[(ΔS/S)²-σ²Δt] has mean 0 and s.d. √2·½ΓS²σ²Δt under normal returns. Comparing s.d. with s.d. gives τ*_sessions ≈ 12.7/d, so 4 sessions would need d ≈ 3.2. (b) The heuristic ignores Corr(ΔS,Δσ). (c) Strike independence holds for one option only. For a multi-leg position ν_pos ≠ Γ_pos S²στ, so the flip is not a plane.
- *Correction:* Keep the [HEUR] label. State the mean-vs-s.d. choice (or use s.d. vs s.d., which adds a √2 factor). Say the 'plane' result holds only for single-option positions.

**GV-05** · CAVEAT · §3.6 · claim `M5`
- *Reviewer concern:* Γ^sh and Δ^sh=Δ+(s/S)ν algebra verified. The η expansion leaves out the cross term Volga·(s/S)·ΔS·η. The claim that it explains S6's negative correlations is a hypothesis.
- *Claim as written:* Shadow gamma Γ^sh=Γ+2(s/S)Vanna+(s/S)²Volga; ΔΠ≈½Γ^sh(ΔS)²+(ν+VannaΔS)η+½Volgaη²+(s/S)νΔS+ΘΔt
- *Evidence:* Substitute Δσ = sΔS/S + η into the vega, vanna and volga terms. The (ΔS)² coefficient is ½Γ + (s/S)Vanna + ½(s/S)²Volga = ½Γ^sh ✓. Δ^sh = Δ + (s/S)ν ✓. But ½Volga(Δσ)² also produces Volga·(s/S)·ΔS·η, which is the same order as the Vanna·ΔS·η term the spec keeps. The spec's η coefficient (ν + Vanna·ΔS) is therefore incomplete. Γ^sh equals d²V/dS² along σ(S) only for linear Δσ = sΔS/S₀. With σ = σ₀ + s·ln(S/S₀) there is an extra -sν/S² term.
- *Correction:* Write the η coefficient as (ν + [Vanna + (s/S)·Volga]·ΔS)·η. Keep the negative-correlation explanation labelled as a hypothesis.

**GV-06** · CAVEAT · §3.8 admissibility table · claim `M7`
- *Reviewer concern:* Formula verified. Quadrature near s→√2 is badly conditioned: at s=1.4, a ±60 quad gives 28.8 vs the exact 50. Use the closed form there.
- *Claim as written:* Laplace M_Z(s)=1/(1-s²/2) for s<√2 (scale 1/√2)
- *Evidence:* For Laplace with scale β, Var = 2β², so β = 1/√2 and M(u) = 1/(1-β²u²) = 1/(1-u²/2) for \|u\| < √2 ✓. Quadrature: at s = 0.5 and 1.0 it matches the closed form to about 1e-11. At s = 1.4, a ±60 quad gives 28.796 against the exact 50.000, because the integrand decays at rate √2 - 1.4 = 0.014.
- *Correction:* Use the closed-form MGF and the closed-form Laplace call. Define the pricer's x_max on the tail of e^x·f_X, not of f_X, when s is near √2.

**GV-07** · INCORRECT · §3.9 table; §5.3 · claim `M8`
- *Reviewer concern:* Correct only for symmetric z. The moment needed is E[z²·1(z<0)]: for a standardized skew-normal(a=-4), P(z<0)=0.439 but E[z²1(z<0)]=0.609. This breaks under the planned skew-t innovations.
- *Claim as written:* GJR stationarity/persistence α+κγ+β with κ=P(z<0); StandardizedLaw.prob_negative() feeds GJR
- *Evidence:* E[σ²_t] = ω + (α + γE[z²·1(z<0)] + β)E[σ²_{t-1}]. So the persistence term needs κ = E[z²·1(z<0)], not P(z<0). These are equal (both ½) only for symmetric laws. For a standardized skew-normal with a = -4, P(z<0) = 0.4389 but E[z²·1(z<0)] = 0.6091. That misstates persistence by γ·0.17 and gives the wrong σ̄² and forecasts once skew-t innovations are used (planned in §3.9 and Phase 3). This is harmless for the Phase-1 Normal and std-t laws.
- *Correction:* Set κ = E[z²·1(z<0)] in the constraint, σ̄² and h-step persistence. Replace or augment StandardizedLaw.prob_negative() with a second_moment_negative() method. APARCH likewise needs E(\|z\|-γz)^δ, so add a law method for it.

**GV-08** · CAVEAT · §4.2 · claim `M10`
- *Reviewer concern:* Reproduced with the §3.3 conversions (q=-1000, m_o=100, m_f=50, A=252). Volga min is -22.4 at S=7800, about 12 sessions, and sits on the grid edge, so it depends on the S range. Vanna runs -28.0 to 26.6, charm -239 to 245. The vanna/tick mismatch (±15) stands.
- *Claim as written:* Helvia inferred: volga min ≈ -15 to -22 $k/vp (largest 10–20 sessions), vanna ≈ ±27 ES/vp, charm ≈ ±240 ES/session at 1 session
- *Evidence:* Grid S ∈ [7200,7800] × log-spaced sessions 1-60, q = -1000, m_o = 100, m_f = 50, A = 252. Volga min is -22.39 $k at S = 7800 and 11.96 sessions, which is the grid edge. Vanna runs -28.01 to 26.58 ES/vp. Charm at 1 session runs -239.2 to 244.7 ES/session. The 'largest at 10-20 sessions' result is an artifact of the window. With S unbounded, the volga extreme grows like √τ: -7.8, -17.5, -25.0, -35.7, -63.4 $k at 1, 5, 10, 20, 60 sessions. Its location also moves out to S = K·e^{≈√2·σ√τ} (7929 at 12 sessions). Within the window, -22.4 also exceeds the -18 tick, so 'consistent with printed ticks' is only approximate for volga too.
- *Correction:* Say that the volga extremum location depends on the S window. Keep this as a magnitude smoke test only.

**GV-09** · CAVEAT · §2.1 S7 · claim `M11`
- *Reviewer concern:* Verified: σ=0.525, T=52.1 days (365 basis), Δ=0.5395, Θ/day(365)=-0.076. The '$15/vp' and '-$8/day' figures imply a multiplier of 1 and a /365 day count, not ContractSpec's defaults of 100 and 252.
- *Claim as written:* S7 toy portfolio ≈ BS-consistent at σ≈52.5%, T≈52 days, except Δ (BS≈0.54)
- *Evidence:* Solving ν/vp = 0.15 and Γ = 0.02 with r = 0 gives σ = 0.5253 and T = 0.14277 yr. That is 52.1 calendar days (36.0 sessions). BS Δ = N(σ√T/2) = 0.5395. Θ/day = -0.0756 on a /365 basis, which matches -0.08, but -0.1095 on a /252 basis. The template's '$15/vp' and '-$8/day' therefore imply a multiplier of 1 and calendar days. Minor: in §5.3, ContractSpec.option_multiplier has no default; only sessions_per_year defaults to 252.
- *Correction:* In the §4.4 test, use ContractSpec(option_multiplier=1) and feed the template's per-day theta directly, or divide by 365, not A = 252.

**GV-10** · CAVEAT · §6 A11 · claim `M12`
- *Reviewer concern:* Correct for GARCH/ARCH/GJR/EWMA/APARCH. EGARCH needs an additive shift instead, ω_dec=ω_pct-(1-β)ln(10⁴), which the spec omits.
- *Claim as written:* A11 scaling: ω_decimal=ω_pct/10⁴ for variance models; APARCH ω scales by 100^δ
- *Evidence:* With r_pct = 100·r_dec, σ²_pct = 10⁴σ²_dec, so ω_dec = ω_pct/10⁴ for ARCH, GARCH and GJR. α, β and γ are invariant. EWMA has no ω. For APARCH, ω_dec = ω_pct/100^δ. For EGARCH, ln σ²_pct = ln σ²_dec + ln 10⁴, so ω_dec = ω_pct - (1-β)ln 10⁴. Simulated check: the max \|ln σ²_pct - ln σ²_dec - ln 10⁴\| is 2e-14 with the shift rule. Applying the naive /10⁴ rule gives an error of about 10 in ln σ².
- *Correction:* Add the EGARCH rule ω_dec = ω_pct - (1-β)·ln(10⁴). Also convert μ_dec = μ_pct/100, and note the log-likelihood offset of T·ln 100 for oracle comparisons.

**GV-11** · CAVEAT · §6 A9, §8 Phase 1 · claim `M13`
- *Reviewer concern:* Achievable: I got 1.1e-14 and 2.7e-12 with a finite x_max. Integrating to +∞ with scipy quad overflows e^x and returns NaN. The mixture must take total σ=√(σ_d²+λ(μ_J²+δ²)) (0.229 vs diffusive 0.2) plus a mean shift, not Merton's σ.
- *Claim as written:* Validation: Normal law ≡ BS to 1e-10; Poisson mixture ≡ Merton series to 1e-8
- *Evidence:* Quadrature over [k, μ+40s] at (100,110,.5,r=.03,q=.01,σ=.2): Normal law vs BS differs by -1.8e-14. A standardized Poisson-normal mixture vs dlab.models.merton (λ=1, μ_J=-.05, δ=.1, σ_d=.2) differs by 2.0e-13. This needs σ_total = √(σ_d² + λ(μ_J²+δ²)) = 0.22913. With BS at σ_d you get 2.4606 instead of 3.0247. The mixture mean is E X = -0.012999, not -s²/2 = -0.013125. The martingale correction μ = -ln M_Z(s) produces this shift automatically only if Z is the standardized mixture, with component means (n-λτ)μ_J/s. A9 already specifies a finite x_max.
- *Correction:* Specify the Merton cross-check parameterization: total σ, and Z standardized with Poisson-weighted component means (n-λτ)μ_J/s and variances (σ_d²τ + nδ²)/s².

**GV-12** · INCORRECT · §9.1 identification · claim `M14`
- *Reviewer concern:* In the constant-σ BS world Δσ≡0, so the νΔσ column is all zeros and R1 is rank-deficient. Drop that column or give the synthetic world a stochastic but known σ.
- *Claim as written:* R1 on noiseless BS synthetic data gives β=1 to 1e-3
- *Evidence:* In a constant-σ BS world Δσ ≡ 0, so the νΔσ column is all zeros and the design has rank 3 of 4 (checked). After dropping that column, a noiseless simulation (20k obs; S/K ~ 0.9-1.1; τ ∈ {10, 30, 90} days) gives max\|β-1\| of 6e-5 at 5 min, 3.4e-4 at 1 h and 7.3e-3 at 1 day (β_Γ = 0.9927). The daily figure misses the 1e-3 tolerance because R1 leaves out the Taylor remainder (speed, charm, color).
- *Correction:* Drop the vega regressor in the BS world, or simulate a known stochastic σ. Apply the 1e-3 tolerance only at intraday horizons, or add the higher-order terms. Otherwise set the tolerance per horizon.

**GV-13** · INCORRECT · §2.1 S1, §4.1, §5.2 · claim `M15`
- *Reviewer concern:* The 44-edge table references only 21 distinct nodes (20 if Normal(0,1) is merged into Normal). The node count is unsupported.
- *Claim as written:* Image 1: '28 distribution nodes' / catalog for all 28 chart nodes; 44 edges
- *Evidence:* The spec's 44-edge table uses 21 distinct nodes (20 if Normal(0,1) is merged with Normal), counted programmatically. The §3.8 role table also enumerates the same 20-21 chart distributions. Nothing in the spec supports '28'. The image itself was not available to me.
- *Correction:* Replace 28 with the counted 21 (or 20), or list the 7 missing nodes and their edges. Make catalog.py and A10 enumerate nodes from the edge table.

**GV-14** · CAVEAT · §3.5.1 · claim `M16`
- *Reviewer concern:* Standard result, but it leaves out the discount factor e^{r(T-t)} and needs Γ evaluated at σ_I along the path. Shared with SPEC_variance_swaps §3.5, so test it once there.
- *Claim as written:* Classical hedged P&L = ½∫ΓS²(σ_R²-σ_I²)dt
- *Evidence:* With financing at r, d(PnL) = ½Γ_I S²(σ_R² - σ_I²)dt + r·PnL·dt. The terminal P&L is therefore ½∫e^{r(T-t)}Γ_I S²(σ_R² - σ_I²)dt, with Γ_I the BS gamma at σ_I along the realized path (Carr-Madan 1998; Ahmad-Wilmott 2005). The spec's version is exact only when r = 0.
- *Correction:* Add the factor e^{r(T-t)} (or e^{-rt} for PV) and state that Γ is evaluated at σ_I.

**GV-15** · ADDITIONAL (M) · §3.9 forecast→price bridge and VRP; §3.1 τ convention
- *Issue:* σ̄²_fcst(n) is annualized on A = 252 sessions, but §3.1 makes τ calendar years. Plugging σ̄_fcst into BSM with calendar τ means σ̄²τ ≠ Σ_h E_t σ²_{t+h}, so integrated variance is not preserved. VRP(n) = σ²_IV - σ̄²_fcst also compares an ACT/365-quoted market IV with a 252-basis forecast. On a 365-day basis the mismatch is about 365/252 ≈ 1.45× in variance.
- *Correction:* Match on total variance: set σ_BS² = Σ_{h=1}^n E_t σ²_{t+h} / τ_pricer. Define VRP on total variance (σ_IV²·τ_cal - Σ E σ²), or on one stated annualization basis.

**GV-16** · ADDITIONAL (L) · §3.2 Ultima row; §6 A1 edge cases
- *Issue:* The claimed singularity where d1d2 = 0 is removable. Volga/σ·(d1d2 - d1/d2 - d2/d1 - 1) = (ν/σ²)(d1²d2² - d1² - d2² - d1d2), which is finite everywhere. At d2 ≈ 0 the simplified form gives -13.8947 and a 4-point FD gives -13.8956. The FD fallback is unnecessary and less accurate.
- *Correction:* Implement Ultima = (ν/σ²)(d1²d2² - d1² - d2² - d1d2) and remove the FD fallback.

**GV-17** · ADDITIONAL (L) · §4.2 inferred check
- *Issue:* 'Volga largest around 10-20 sessions' is an artifact of the 7200-7800 window. With S unbounded, the volga extreme grows like √τ (-7.8, -17.5, -25.0, -35.7, -63.4 $k at 1, 5, 10, 20, 60 sessions). The in-window min of -22.4 $k also exceeds the -18 tick by 24%, so the statement that volga is 'consistent with ticks' while vanna is not is uneven.
- *Correction:* Report extremes together with the S window, and treat volga the same way as vanna in the tick-consistency remark.

**GV-18** · ADDITIONAL (L) · §3.2 boundary conditions (σ→0)
- *Issue:* As σ→0 the Greeks concentrate at the forward-ATM point S = K·e^{-bτ}, not at S = K, so the clamp and limiting-value logic must test against the forward. As τ→0 the point is S = K.
- *Correction:* As σ→0, return limiting values away from S = K·e^{-bτ}.

**GV-19** · ADDITIONAL (L) · §9.1 bsm_analytic grid / §8 Phase 1 acceptance
- *Issue:* 'FD agreement rel ≤ 1e-5' cannot be met on the stated grid. At τ = 1/252, σ = 0.05, S/K = 0.7, d1 ≈ -113, so Greeks underflow to 0 and relative error is undefined. Third-order FD (speed, color, ultima) at τ = 1/252 is also too ill-conditioned for 1e-5.
- *Correction:* Use a mixed tolerance \|a - fd\| ≤ atol + rtol·\|fd\| with a per-order atol, and Richardson extrapolation for third-order FD.

**GV-20** · ADDITIONAL (L) · §6 A12 / §9.1 dcc
- *Issue:* The 'constant-correlation special case a = 0' holds only with b = 0, or with Q_0 = Q̄. With a = 0 and b > 0, Q_t = (1-b)Q̄ + bQ_{t-1} decays geometrically toward Q̄ from the initial Q_0.
- *Correction:* Use a = b = 0, as §9.1 does, or initialize Q_0 = Q̄.

**GV-21** · ADDITIONAL (L) · §3.8 admissibility table, Chi-squared row
- *Issue:* σ̂² ~ σ²χ²_n/n holds only when the mean is known (zero). For the demeaned sample variance it is σ²χ²_{n-1}/(n-1).
- *Correction:* State the known-zero-mean assumption, or use n-1 degrees of freedom.

**GV-22** · ADDITIONAL (L) · §6 A9 x_max rule
- *Issue:* A tail-mass criterion on f_X alone does not bound the error of the share-measure integral ∫e^x f_X. For fat-tailed laws (Laplace as s→√2), the e^x-weighted tail decays much more slowly; see M7, where a ±60 quad gives 28.8 against an exact 50.
- *Correction:* Choose x_max so that both ∫_{x_max}^∞ f_X and ∫_{x_max}^∞ e^x f_X are below tolerance, or use the closed-form call where it exists.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| dlab Phase 1 shipped as v0.2.0 | false | pyproject.toml:7 version='0.1.0'; src/dlab/__init__.py:12 __version__='0.1.0'; no 0.2.0 in CHANGELOG |
| 43 tests; §10.1 'run python -m pytest → expect 43 passing' | partly | 43 collected (42 functions + 1 parametrized ×2), but only 39 pass on numpy 1.26: measures.py:92-93,158 use np.trapezoid (numpy≥2) while pyproject floor is numpy>=1.26; CHANGELOG/ROADMAP still say 36 tests |
| GreekVector/PricingResult can be extended; PricingResult(measure=...) per principle 8 'every result object has measure' | false | core/result.py:23-41 slots dataclasses without a measure field; measure appears only as dict keys in measures.py:98,225,289,310 |
| Standing repo rule: measure label on every number | partly | docs/p-vs-q-measures.md:295 (§9.4 item 4, a design recommendation) and measures.py docstring; not in DESIGN.md and not enforced in PricingResult |
| dlab.models.heston MC (full truncation) usable to simulate the Heston world | partly | heston.py:346-395 price_mc is full-truncation Euler but returns only discounted terminal payoffs; no (S_t,v_t) path output |
| Reuse dlab.core.instruments.Position; add quantity sign convention (+ long) | partly | instruments.py:32-38 Position(quantity, instrument); docstring says 'signed holding' but no explicit +long rule |
| CRR→BS convergence: reuse existing test | partly | test_pricing_core.py:35 single n=801 CRR check vs LR; no n-grid convergence series |
| git-ignored sandbox/ for #%% scripts | false | .gitignore has no sandbox/ entry; no sandbox/ dir exists |
| Tests live under tests/ mirroring the package | false | pyproject.toml:19 testpaths=['src/dlab/tests']; no root tests/ |
| Companion references heston_1993_reference.md, merton_1973_reference.md (Eq. 38), p_vs_q_measures_reference.md | partly | Renamed: docs/papers/1993-heston-closed-form-stochastic-volatility.md (variance-matched, 'ρ owns skew' at :32), docs/papers/1973-merton-rational-option-pricing.md (Eq. 38 at :107,:228), docs/p-vs-q-measures.md |
| greek_attribution_template.png is a project file | false | No .png files anywhere in repo |
| DESIGN one pricing contract price(option, mkt, **params) -> PricingResult | partly | Only api.py:102 takes (option, market); model modules use functional price(S,K,T,r,sigma,q,right,...) with heterogeneous arg shapes |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- Rho is labelled 'for b held fixed', but the formula is the q-fixed rho; b-fixed rho = −τV (§3.2)
- §3.2 boundary note says vanna diverges as τ→0 at S=K, while §4.2 gives a τ-independent ±27 ES/vp. Vanna is bounded (≈φ(1)/σ) and goes to 0 at the strike
- Node count: '28 nodes' (§2.1, §4.1, §5.2 catalog) vs 21 distinct nodes in the 44-edge table
- EGARCH forecast marked 'Simulation (Phase 1)' in the §3.9 table, but EGARCH/APARCH are Phase 3 in §8; C9 says seven models while Phase 1 delivers four
- Repo baseline 'v0.2.0, 43 tests' (§1.1, §7.1) and 'expect 43 passing' (§10.1) vs the repo: 0.1.0, 39/43 passing on the numpy 1.26 floor
- SPEC_GREEK_PNL_ATTRIBUTION is not listed as a companion spec although it duplicates the Taylor explain, higher-order Greeks, units layer and template reproduction with different module paths and conventions (ACT/365)
- Template test numbers ($15/vp, −$8/day) imply m_o=1 and a /365 day count, vs ContractSpec defaults (m_o=100 via Option.multiplier, A=252)
- Display table and flow use opposite signs (display vanna/charm = q·m_o·Greek; Flow = −q·m_o·Greek). For dealer-short surfaces the z sign and colour (flow) disagree, which risks confusion in the Helvia figures
- Hedged P&L finances a spot hedge at r (§3.4), while the desk hedge is ES futures (§3.3: no financing, basis); carry b and dividends on the hedge are not addressed
- GJR uses κ=P(z<0) and the StandardizedLaw API exposes prob_negative() for GJR, but the planned skew-t innovations need E[z²1(z<0)]
- §9.1 'R1 on noiseless BS synthetic gives β=1 to 1e-3', but the constant-σ BS world makes the νΔσ regressor identically zero (rank deficient)
- §3.6 η-expansion leaves out the Volga·(s/S)·ΔS·η term
- A11 ω-unit conversion rule ('/10⁴ for variance models') does not apply to EGARCH, which needs an additive shift
- Spec signatures build PricingResult(measure=...), but PricingResult has no measure field; principle 8 is presented as inherited from DESIGN.md, which does not contain it
- AttributionPanel ts as datetime64[ns, tz] requires pandas, while principle 7 says no pandas in compute modules and SPEC_GREEK_PNL bans pandas in attribution/
- Proposed root tests/ conflicts with pyproject testpaths=src/dlab/tests
- Option.expiry is a scalar float, so surfaces and τ grids cannot go through the option/market contract (§5.1 principle 1); bsm_greeks/fd_greeks take raw arrays instead
- Bridge annualizes with A=252 sessions, but the BS τ basis (calendar years in Option.expiry) is not tied to n/A, which can give a total-variance mismatch
- VRP implied leg is BS IV²(n) here vs model-free variance in dlab.measures and SPEC_heston_pq_box_rates
- τ_min '1 minute in years' has an ambiguous year basis and conflicts with the existing T≤1e-12 degenerate branch (Γ=0 even at the strike)
- S10 calls the GARCH repo 'Patrick's', while docs attribute it to Dannymjdavis/VolatilityPredictionProject
- sandbox/ is called git-ignored, but .gitignore lacks it; §10.1 writes audit to sandbox/audit_greeks.md
- Plan reuses dlab.measures Q-density code without noting that its np.trapezoid fails under the numpy>=1.26 floor
- S11 says 'R (project files)' for merton_1973_reference.md etc., which no longer exist under those names (renamed into docs/papers/)

### Claims verified correct (usable as validation targets)

- `M6` (§3.8): Law-pricer Greeks: Δ_C=e_b∫_k^∞e^x f_X dx; Γ=e^{-rτ}K f_X(k)/S²
- `M9` (§3.9): E\|z\| std-t = 2√(ν-2)Γ((ν+1)/2)/((ν-1)Γ(ν/2)√π); std-t loglik ℓ_t as printed

## BS — Black-Scholes 1973 (two drafts)

Spec: `specs/SPEC_black_scholes_1973.md + SPEC_black_scholes_1973_v2.md (formerly _v2.md)` · Plan phase(s): P1 (audit, σ=0 fix), P3 (exposure translation), P5 (structural, figures)

### Verified corrections

**BS-01** · CONFIRMED-CONCERN · SPEC v1 §6.3 (also §3.5 'm=n ... closed form') · claim `M1`
- *Reviewer concern:* Applies both the ½ prefactor and the halved strike. Correct form is W=BS((S+W)/2, c/2)=½·BS(S+W, c). Verified: correct 1.57159 vs the spec's literal 0.78579 (or 4.0074 if S=S+W). W also sits on both sides unless the equity value is observed, so it is not closed form from the stock price.
- *Claim as written:* v1 §6.3 paper case: "W = ½ · BS_call(S = per-share equity value, K = K_w/2, σ = σ_equity, …)"
- *Evidence:* Transcription is faithful (v1 l.271). Derivation, m=n: if the warrants are exercised, each gets (A_T+nc)/(2n)−c = A_T/(2n)−c/2, with A = nS+nW. So W = BS((S+W)/2, c/2) = ½·BS(S+W, c) by degree-1 homogeneity. The spec applies both the ½ and the halved strike. Numeric check (S=c=10, T=1, r=5%, σ_E=30%): correct W=1.084290; Monte Carlo on the equity dynamics gives 1.084233±0.00099. The literal ½·BS((S+W)/2, c/2)=0.542145, exactly half the correct value. The reading ½·BS(S+W, c/2) gives 3.164838. The extractor's 1.57159 / 0.78579 / 4.0074 show the same pattern on other inputs. Closed form exists only given the total equity value (S+W); from S alone it is a fixed point.
- *Correction:* Paper case: W = BS((S+W)/2, c/2, σ_equity) ≡ ½·BS(S+W, c, σ_equity). It is 'closed form' only when the equity value per share is observed. Given only S, solve W = ½·BS(S+W, c), a contraction with modulus ½Δ.

**BS-02** · CAVEAT · SPEC v1 §3.5 · claim `M2`
- *Reviewer concern:* Contains literal placeholders. The intended correct form is W=λ·BS(S+(m/n)W, c), λ=n/(n+m). Contraction modulus (m/(n+m))Δ<1. Convergence is monotone with no oscillation (so damping does not help), but slow: 13,666 iterations at m/n=1000, so the 200-iteration cap fails. A 1e−10 step tolerance gives only ~1e−7 value accuracy.
- *Claim as written:* v1 §3.5: "W = λ · BS_call(S = (n·S_stock + m·W)/n … )" and "per-warrant value = (1/(n+m))·BS_call(V_E + m·K_w·?…)"
- *Evidence:* The literal placeholders are confirmed at v1 l.160 ('…') and l.162 ('?…'). The correct form is W = λ·BS(S+(m/n)W, c) = BS((nS+mW)/(n+m), λc), λ=n/(n+m). f'(W) = (m/(n+m))Δ ∈ (0,1), so the iteration is a monotone contraction with no oscillation. Under-relaxation gives modulus 1−ω(1−κ) > κ, so damping only slows it. Measured iteration counts for a 1e−10 step tolerance (c=10, T=1, r=5%, σ=30%): m/n=1 needs 23 (κ=0.373); m/n=10 needs 162 (κ=0.877); m/n=1000 needs 11,393–16,060 (κ=0.999), with a final error of 1.0e−7. Caveat: the count is parameter-dependent (the extractor's 13,666 is one case), and the 200 cap fails only at heavy dilution. v2 §6.4's Brent on [0,S] is a valid bracket (g(0)=−λBS<0; g(S)=S−λBS(S(1+m/n),c)>0).
- *Correction:* Specify W = λ·BS(S+(m/n)W, K_w) with σ on equity. Solve by Brent on [0,S] or by Newton. Do not use damped iteration. Use a residual tolerance \|W−f(W)\| ≤ 1e−12·S, not a step tolerance.

**BS-03** · CONFIRMED-CONCERN · both §3.1 notation tables · claim `M3`
- *Reviewer concern:* Wrong. w₂=∂w/∂t in calendar time is already trader θ (negative for long options). The code's θ equals the PDE-implied w₂ to 1.8e−15 (verified); core-concepts.md:96 defines Θ≡∂V/∂t. v1's own θ formula in §3.4 is w₂, so it contradicts its table.
- *Claim as written:* v1 §3.1: "note sign vs. trading θ = −∂C/∂t"; v2 §3.1: "trader 'theta' = −w₂ convention"
- *Evidence:* The code's θ equals the PDE-implied w₂ = rC−(r−q)SΔ−½σ²S²Γ: differences of 0, −1.8e−15 and 0 on 3 cases, and a central FD of ∂C/∂t agrees to about 1e−9. Trader θ is the change per unit of calendar time, which is ∂C/∂t (negative for long options). See core-concepts.md:96 (Θ≡∂V/∂t) and option-pricing-models.md:268 (traders quote ∂V/∂t = −∂V/∂T). v1 §3.4's own θ_call = −Sφσ/(2√T)−rKe^{−rT}Φ(d₂) is w₂, so it contradicts v1's table note. v2 l.68 makes the same error.
- *Correction:* Trader θ = w₂ = ∂C/∂t = −∂C/∂τ (τ = time to expiry). The sign flip is relative to ∂C/∂T, not relative to w₂.

**BS-04** · UNVERIFIABLE · SPEC v1 §2.5 · claim `M4`
- *Reviewer concern:* Claims a printing error; cannot be checked because there is no PDF in the repo. v2 presents eq. 27 as printed without any caveat.
- *Claim as written:* v1 §2.5: "Eq. (27) as printed shows ... ce^{−rt*}N(−d₂); consistency ... requires c·e^{r(t−t*)}·N(−d₂)"
- *Evidence:* There is no PDF in the repo. The repo's own paper note (docs/papers/1973-black-scholes-pricing-of-options.md:162) records eq. 27 as u = −xN(−d₁) + c·e^{r(t−t*)}N(−d₂) with no misprint caveat, so it agrees with v2, not with v1's claim. Even if the paper printed ce^{−rt*}, that equals ce^{r(t−t*)} at t=0. Both specs implement P = Ke^{−rT}N(−d₂) − Se^{−qT}N(−d₁), so the implementation is unaffected.
- *Correction:* Downgrade v1 §2.5 to 'possible misprint; confirm against the PDF'. The implementation target Ke^{−rT}N(−d₂) stands either way.

**BS-05** · CAVEAT · SPEC v1 §3.4, §9.1 · claim `M5`
- *Reviewer concern:* True only for q=0 or if q is also scaled to q/λ. Verified: 1e−14 with q/λ; differences of 2.7–41.7 when q is held fixed at 2%.
- *Claim as written:* v1 §9.1: "Maturity-scaling invariance: price(T, r, σ²) = price(λT, r/λ, σ²/λ)"
- *Evidence:* Exact for q=0 (diff 0.0 at every λ). With q=2% held fixed (S=100, K=95, T=1, r=5%, σ=25%), the diffs are +1.01 (λ=0.25), −1.28 (2), −4.63 (5) and −8.71 (10). Scaling q→q/λ as well gives a diff of 0. The paper's statement (q=0) is right, but v1 §3.4/§9.1 wrap it around the q-generalized pricer. The magnitudes depend on parameters (the extractor's 2.7–41.7 come from other inputs).
- *Correction:* price(T, r, q, σ²) = price(λT, r/λ, q/λ, σ²/λ); scale every rate.

**BS-06** · CONFIRMED-CONCERN · SPEC v2 §6.3, §9.2 · claim `M6`
- *Reviewer concern:* False for an insolvent firm, V<F e^{−rT}: discount → F e^{−rT}−V. Verified 12.30 at V=50, F=80, T=5, r=5%. v1's 'σ_V→0 with V≫F' is correct.
- *Claim as written:* v2 §6.3/§9.2.8: "discount → 0 as σ_V → 0 or F → 0"
- *Evidence:* As σ_V→0, D → min(V, Fe^{−rT}), so the discount → max(Fe^{−rT}−V, 0). At V=50, F=80, T=5, r=5%: the discount is 17.24 (σ_V=0.2), 12.3617 (0.05) and 12.304063 (σ_V≤0.01), equal to Fe^{−rT}−V = 12.304063. The F→0 half of the claim is true (0 ≤ discount ≤ Fe^{−rT}).
- *Correction:* discount → max(Fe^{−rT}−V, 0) as σ_V→0. It goes to 0 only for V ≥ Fe^{−rT}, as in v1's 'σ_V→0 with V≫F'.

**BS-07** · CONFIRMED-CONCERN · SPEC v2 §6.5, §8 Phase 4 · claim `M7`
- *Reviewer concern:* False at finite Δt; true only in the limit. Verified with 20k paths at 512 steps: std 0.219 (μ=0) vs 0.191 (μ=±0.3), roughly 25 SE apart. Means differ at coarse Δt (−0.007 vs −0.23 / −0.44).
- *Claim as written:* v2 §6.5/§8: "(ii) P&L is independent of μ across drift settings"; acceptance "μ-invariance within Monte Carlo error"
- *Evidence:* Own simulation (S=K=100, T=0.25, r=2%, σ=20%, 20k paths, common random numbers). At N=512, the P&L std is 0.1556 for μ=0 against 0.1427 (μ=−0.3) and 0.1458 (μ=+0.3); the SE of the std is ≈0.0008, a 12–17 SE gap. At N=8 the means are +0.0087 against −0.140 and −0.115 (SE ≈0.008). The std ratio stays about 0.94 from N=16 to N=512, so it does not converge to 1. This matches theory: the leading-order hedge-error variance ≈ (Δt/2)·E^P[∫(σ²S²Γ)²dt] depends on the P-paths. Only the price, the Δt→0 limit, is μ-free.
- *Correction:* Replace the target with: for each μ, mean and std of the P&L → 0 as Δt→0, with slope ≈½; the price is μ-free. Do not require the P&L distributions to match across μ at finite Δt.

**BS-08** · CAVEAT · SPEC v2 §7 · claim `M9`
- *Reviewer concern:* This is the change in Δ$ per 1%, not convexity P&L. The project convention (docs/option-pricing-models.md:475; v1 §3.6; GREEK_PNL_ATTRIBUTION; DERIVATIVES_LAB) is n·M·½Γ(0.01S)², a factor of 200 smaller.
- *Claim as written:* v2 §7 Proposed 6: "Γ$ per 1% move = Γ·S²·0.01"
- *Evidence:* Γ·S²·0.01 = d(Δ·S) for a 1% move ('1% gamma', or cash gamma), which is a legitimate vendor convention and not wrong in itself. The project default is n·M·½Γ(0.01S)², set in option-pricing-models.md:475, core-concepts.md:100, SPEC_DERIVATIVES_LAB.md:244 and SPEC_GREEK_PNL_ATTRIBUTION.md:337. SPEC_GREEK_PNL_ATTRIBUTION.md:342 lists the ΓS²/100 variant as a PROPOSED alternative. Ratio: 0.01/(½·1e−4) = 200, confirmed.
- *Correction:* Default to n·M·½Γ(0.01S)² to match the project. If ΓS²/100 is shown, label it 'Δ$ change per 1%'.

**BS-09** · CONFIRMED-CONCERN · SPEC v2 §8 (also v1 §8 ≤1e−6 relative) · claim `M11`
- *Reviewer concern:* Not reachable with fixed relative spot bumps. Verified: at T=1/365, σ=5%, the relative residual is O(1)–O(10). Bumps must scale with Sσ√T, and tolerances need absolute floors in the wings.
- *Claim as written:* v2 §8 Phase 2: "PDE residual < 1e−6 in relative terms"; "bump Greeks within 1e−6 relative" over S/K∈[0.5,2], T∈[1/365,3], σ∈[0.05,0.8]
- *Evidence:* With h=1e−4·S and h_T=1e−4·T. At T=1/365, σ=5%, S/K=1: relative PDE residual 2.1e−2 and Γ-bump relative error 1.2e−4. At S/K=1.1: Γ relative error 1.0 (analytic Γ≈0). At S/K≤0.9: C=0.0 exactly, so the relative residual is 0/0. Worst finite values over the 3×3×5 lattice: PDE 14.4, Γ 166, Δ 2.0e−3. Only well-conditioned cells (e.g. ATM, T=1, σ=20%) reach about 1e−8. Note that σ√T=0.0026 is nowhere near the 1e−12 guard, so v2's 'away from the guard' exemption does not apply.
- *Correction:* Scale bumps with S·σ√T (e.g. h = 1e−3·S·σ√T for Δ/Γ). Use mixed tolerances \|err\| ≤ atol + rtol·\|ref\| with atol ∝ S (price/θ) or ∝ 1/S (Γ). Skip cells where C or Γ underflow. Use rtol ≈1e−6 for Δ/vega and ≈1e−5 for Γ/PDE.

**BS-10** · CAVEAT · SPEC v1 §9.4 · claim `M12`
- *Reviewer concern:* The existing solver returns σ=0 when p≤lower+1e−12 (implied.py:39). Verified: 24 of 40 grid cells fail. The target is ill-posed where vega≈0.
- *Claim as written:* v1 §9.4: "IV round-trip ... within 1e−8 ... including near-bounds prices"
- *Evidence:* implied.py:39 returns σ=0 when p ≤ lower+1e−12. On my grid (S/K∈{0.5,0.8,1,1.25,2} × T∈{1/365,0.25,1,3} × σ∈{0.05,0.4}, r=3%), 15 of 40 cells fail. All return 0.0 because the price underflows or sits within 1e−12 of the bound. Using the OTM option instead still fails 15/40. The count depends on the grid (the extractor got 24/40). The problem is ill-posed: δσ = δP/vega with vega≈0.
- *Correction:* Require the 1e−8 σ round-trip only where vega ≳ 1e−6·S, or where price − bound > 1e−10·S. Near the bounds, assert the price round-trip \|BS(σ̂) − p\| ≤ 1e−12·S instead.

**BS-11** · CAVEAT · v1 §3.4, §9.2; v2 §3.9, §9.2.6 (with negative r in §9.3) · claim `M13`
- *Reviewer concern:* Monotonicity in T needs r≥q, i.e. r≥0 when q=0. It fails for deep-ITM calls with r<0 (dC/dT≈−2 at S=150, K=100, r=−2%, σ=10%).
- *Claim as written:* Both: "C increasing in each of T, r, σ²" / "C nondecreasing in T (q = 0)"
- *Evidence:* FD dC/dT = −2.039 at S=150, K=100, r=−2%, σ=10%, q=0, T=1. From ∂C/∂T = Se^{−qT}φσ/(2√T) + rKe^{−rT}N(d₂) − qSe^{−qT}N(d₁), for q=0 the term is ≥0 when r≥0. Caveat: the extractor's 'needs r≥q' is wrong for q>0, where r≥q is not sufficient. At r=q=3% (S=150, σ=10%) dC/dT = −1.455, and at r=3%, q=2% it is −0.029. Monotonicity in r and in σ is unconditional (ρ>0, vega>0).
- *Correction:* Monotone in T guaranteed for q ≤ 0 ≤ r. The specs' q=0 scoping is right, but r≥0 must be added, because v2 §3.1/§9.3 admit negative r.

**BS-12** · CAVEAT · SPEC v1 §9.5 · claim `M16`
- *Reviewer concern:* dD/dF=e^{−rT}N(d₂)<1 holds everywhere, not just a region. D/F is strictly decreasing for all F because F e^{−rT}N(d₂)<D ⇔ V(1−N(d₁))>0 (verified on a grid).
- *Claim as written:* v1 §9.5: "dD/dF < 1 in the relevant region ... encode as D(F₂)/D(F₁) < F₂/F₁"
- *Evidence:* Analytically d(D/F)/dF = −V·N(−d₁)/F² < 0 for every F and every r, so D/F is strictly decreasing, as the extractor says. But dD/dF = e^{−rT}N(d₂) < 1 only for r>0. At r=0 it tends to 1 where debt is riskless, and at r=−3%, T=10, F=50, σ=5% it is 1.339. Numerically, the strict test D(F₂)/D(F₁) < F₂/F₁ fails in 780 grid cells, all with V·N(−d₁) ≤ 1.2e−12, i.e. riskless debt where D/F = e^{−rT} to rounding. So a 'relevant region' restriction is needed in practice. 'dD/dF<1' is also a different statement from the paper's 'smaller percentage' (elasticity < 1); the encoded ratio test checks the elasticity.
- *Correction:* Test D(F₂)/D(F₁) < F₂/F₁ only where V·N(−d₁) > 1e−10·V, or allow ≤ with a tolerance. Drop 'dD/dF<1', or state it for r>0 only.

**BS-13** · ADDITIONAL (M) · v2 §3.8 (general warrant rule) / §6.4
- *Issue:* 'Strike scaled by post-exercise ownership fraction' is ambiguous. The correct factor is λ=n/(n+m), the existing holders' fraction, applied to an underlying of (nS+mW)/(n+m) per unit. Using the warrant holders' fraction m/(n+m) is badly wrong when m≠n: at m/n=3 (S=c=10, T=1, r=5%, σ=30%), the correct W is 0.81555, but the m/(n+m)-scaled strike gives a call value of 0.00119.
- *Correction:* W = BS((nS+mW)/(n+m), K·n/(n+m), σ_E) ≡ (n/(n+m))·BS(S+(m/n)W, K).

**BS-14** · ADDITIONAL (M) · existing black_scholes.py degenerate branch vs v1 §3.7 / v2 §6.1 (audit target)
- *Issue:* For σ≤1e−12 with T>0, the price uses the forward but Δ uses spot S>K, and θ and ρ are forced to 0. At S=99, K=100, r=5%, σ=0, T=1: price 3.877 (forward ITM) but Δ=0, ρ=0, θ=0. The correct limits are Δ=1, ρ=KTe^{−rT}=95.12 and θ=−rKe^{−rT}=−4.76. v2 §6.1 states the right limit, but neither spec flags this concrete defect.
- *Correction:* Δ_dead = e^{−qT}·1{Se^{−qT}>Ke^{−rT}}; θ_dead = −(rKe^{−rT}−qSe^{−qT})·1{ITM fwd}; ρ_dead = KTe^{−rT}·1{ITM fwd}. Only the T→0 limit should use spot vs K.

**BS-15** · ADDITIONAL (M) · v1 §6.2/§9.5 'discount ≥ 0 everywhere'; v2 §6.3/§9.2.8; spread formula
- *Issue:* Computing D=V−E makes the discount come out at −1.4e−14 in 344 of 14,400 grid cells (riskless region), which gives negative credit spreads. The specs also omit the identity discount = Fe^{−rT}N(−d₂) − V·N(−d₁) = BS_put(V,F), a European put on the assets.
- *Correction:* Compute D = Fe^{−rT}N(d₂) + V·N(−d₁) and discount = BS_put(V,F,T,r,σ_V) directly, which is ≥0 by construction. Test E+D=V to a relative tolerance.

**BS-16** · ADDITIONAL (L) · v1 §4.2 item (i)
- *Issue:* 'The discrete-hedge P&L asymmetry is second-order (gamma)' inverts the point. The gamma (second-order) term ½Γ(ΔS)² is symmetric; the asymmetry is third-order. Under feasible BS inputs with Δ=½ at S=15, the losses are −0.859 (+5) and −1.065 (−5), and −0.0377 / −0.0394 for ±1.
- *Correction:* Say that the loss is second-order and direction-independent to leading order, and that any asymmetry is third-order. Shape assertions need tolerance.

**BS-17** · ADDITIONAL (L) · v1 §9.3 / v2 §9.2.5 (Ω > 1 on the Phase-2 lattice)
- *Issue:* C underflows to exactly 0 on the stated lattice (e.g. T=1/365, σ=5%, S/K=0.9), so Ω = SΔ/C is 0/0 and the test fails or gives NaN.
- *Correction:* Mask cells with C below about 1e−300 (or below 1e−12·S), or assert C < SΔ (equivalently Ke^{−rT}N(d₂)>0) instead.

**BS-18** · ADDITIONAL (L) · v2 §6.4 validation 'monotone decrease of W in m'
- *Issue:* W is only non-increasing in m. Deep ITM, W → S−ce^{−rT} regardless of m: at S=20, c=10, W = 10.487706 for m/n = 2, 5 and 20. A strict-decrease test fails.
- *Correction:* Assert W(m₂) ≤ W(m₁)+tol.

**BS-19** · ADDITIONAL (L) · v2 §3.10
- *Issue:* 'Beyond \|d\|≈8, N saturates to 0/1' is half right. Only the upper tail saturates (1−N(10)=0.0). The lower tail stays accurate: N(−10)=7.6e−24 and N(−30)=4.9e−198.
- *Correction:* Evaluate small probabilities as N(−\|d\|) (e.g. put legs, V·N(−d₁)); never form 1−N(d).

**BS-20** · ADDITIONAL (L) · v2 §3.9 bounds bullet vs §4.1
- *Issue:* The discounted bound max(S−Ke^{−rT},0) is labeled as 'the paper's Fig. 1 lines A and B', but Fig. 1's line B is undiscounted S−K, which is what v2 §4.1 itself plots.
- *Correction:* Label line B as S−K, and label S−Ke^{−rT} as the tighter rational bound (as v1 §2.5 does).

**BS-21** · ADDITIONAL (L) · v1 §3.4 'approaching S in the limit' / §9.2 'C → S as σ√T→∞'
- *Issue:* Under the q-generalized pricer, the limit is Se^{−qT}, and as T→∞ with q>0, C→0. The statement is valid only for q=0.
- *Correction:* Write C → Se^{−qT} as σ√T→∞, and C→S as T→∞ only for q=0, r≥0.

**BS-22** · ADDITIONAL (L) · v2 §8 Phase 3 'warrant m→0 limit exact to 1e−10'
- *Issue:* W(m)−BS(S,c) = O(m/n), so the 1e−10 tolerance holds only at m=0 exactly. At small positive m it fails.
- *Correction:* Test m=0 to 1e−12, and test small m against a first-order expansion or with a tolerance ∝ m/n.

**BS-23** · ADDITIONAL (L) · v1 §1.2/§6.1/§8 '43 passing tests'
- *Issue:* The repo has 42 `def test_` functions in src/dlab/tests, and the HEAD~1 commit message says '36-test battery'. I could not check the pytest count in read-only mode.
- *Correction:* Re-count with `python -m pytest --collect-only -q` before using 43 as an acceptance number.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| v1: Phase 1 complete, v0.2.0, 43 passing tests | false | pyproject.toml version 0.1.0; __init__.py __version__ '0.1.0'; 43 collected, 39 pass, 4 fail (measures np.trapezoid); CHANGELOG/ROADMAP say 36 tests |
| Companion file quant_finance_foundations.md in repo | false | renamed to docs/papers/1973-black-scholes-pricing-of-options.md (CHANGELOG.md:41) |
| Repo contains merton_1973_reference.md, heston_1993_reference.md, sabr_hagan_2002_reference.md | false | renamed into docs/papers/ (CHANGELOG.md:42-46) |
| v2: other files option-pricing-models.md, quant_finance_paper_reference.md, quant_foundations_reference.md, rough_volatility_reference.md | partly | docs/option-pricing-models.md exists; quant_finance_paper_reference.md retired; quant_foundations_reference.md is now the Bachelier file; rough vol renamed to 2014-gjr |
| Sandbox scripts live in git-ignored sandbox/ | false | no sandbox/ dir; .gitignore has no sandbox entry |
| Editable install (pip install -e .) | partly | pyproject supports it; dlab is not installed locally (PYTHONPATH=src needed) |
| Existing 43 tests must stay green | partly | 4 measures tests currently fail on numpy 1.26 (np.trapezoid) |
| Repo has findings favouring box-spread rates | partly | only in untracked specs (SPEC_heston_pq_box_rates.md, SPEC_GREEK_PNL_ATTRIBUTION.md:712); none in docs/ |
| v2: existing monte_carlo GBM path engine with seeded Generator | partly | monte_carlo.py:134-143 gbm_paths takes rng, but drift is r−q only (no μ), params are scalar, t0 excluded |
| v2: project file greek_attribution_template.png | false | no PNG files in repo |
| Existing design rule: relative bumps | partly | DESIGN.md:17; but test_pricing_core.py:109-113 uses absolute bumps for σ, T, r |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- IDENTITY: both files are titled SPEC_black_scholes_1973.md, same date, saved 40 s apart; v1 has a CHANGELOG, v2 has none. Neither supersedes the other.
- Module layout: v1 structural/bs1973.py (structural + warrants in one file) vs v2 corporate/structural.py + corporate/warrants.py
- Parity check location: v1 exposure/translate.py vs v2 exposure/quality.py
- Replication location: v1 examples/*.py outside the package (matplotlib only there) vs v2 src/dlab/research/bs1973.py. v2 puts matplotlib in the package, against DESIGN.md:49 (numpy+scipy only).
- Test files: v1 test_bs1973_audit.py/test_structural.py vs v2 test_bs1973_paper.py/test_corporate.py
- Phase 1 code changes: v1 says no source changes, invariant tests run on the unmodified module, all changes gated on human review. v2 Phase 1 includes gap-fix patches and stops only for breaking API changes.
- Hedging illustration: v1 is a deterministic worked example (w1≈½ at S=15, K=20). v2 is a seeded MC simulation with a log-log slope and μ-invariance acceptance.
- Dollar gamma: v1 n·M·½Γ(0.01S)² vs v2 Γ·S²·0.01 (factor 200)
- Parity tolerance default: v1 '0.01·S·bid-ask-free placeholder' (garbled) vs v2 max(abs_floor, k×spread)
- Invalid inputs: v1 T≤0→payoff and S→0/K→0 limits supported vs v2 ValueError for S,K≤0 and σ,T<0
- Coupon bonds: v1 documents the boundary (out of scope) vs v2 hard refusal with a test
- Warrant paper case: v1 treats m=n as closed form ('m=n matches paper closed form'). v2 treats it as the fixed-point construction ('fixed-point existence of the paper's warrant construction').
- Warrant solver: v1 damped fixed point, tol 1e−10, max 200 iterations vs v2 fixed point or Brent on [0, S_stock]
- Warrant validations: v2 adds 'W decreasing in m'; v1 omits it
- Figure 1 line B: v1 §2.5 says drawn as intrinsic S−K. v2 §4.1 agrees, but v2 §3.9 labels the paper's lines A and B as max(S−K e^{−rT},0)≤C≤S, contradicting itself.
- Eq. (27): v1 flags a misprint and uses a corrected form; v2 presents it as printed
- Figure 1 parameters: v1 leaves them to a human (Unresolved #1); v2 proposes r=5%, σ=30%, T∈{1.5,0.75,0.25}
- Discount limit: v1 says →0 as σ_V→0 only when V≫F (correct); v2 says unconditionally →0 as σ_V→0 (wrong for an insolvent firm)
- Day count: v1 proposes ACT/365F consistently; v2 §3.1/§3.9 says Unresolved but §7 lists it under Proposed (internal)
- Unresolved lists: v1 has 9 items (β source, borrow costs, inversion scope, change authorization), of which #2, #5, #8 block. v2 has 7 items (σ source, corporate purpose, BS overlap), all blockers.
- Structural I/O: v1 CapitalStructure dataclass → named tuple (E,D,discount,spread) vs v2 equity_as_call(V,F,T,r,σ_V) → StructuralResult with diagnostics
- Exposure I/O: v1 parallel arrays (incl. side, beta) → dict + aggregation (net/gross by underlying) vs v2 GreekVector-based ExposureRow with no gamma and no aggregation
- Test emphasis: v1 maturity-scaling invariance, IV round trip incl. near bounds, hypothesis optional vs v2 PDE residual, golden 10.4506, lattice; neither includes the other's
- Credit spread: same formula written two ways; v1 ships it (labelled), v2 puts it behind a flag pending a human decision
- Deep-tail threshold: v1 \|d\|>40 vs v2 \|d\|>10 and saturation ≈8
- Measure labelling: v1 requires a Q/P label on every output and says 'everything is Q', yet includes P-measure β_u and μ (internal). v2 is silent.
- Both specs (and the code) disagree on θ text: both state trader θ = −w₂ while the code and v1 §3.4 formulas use θ = w₂
- v1 internal: §2.2 cites '§4.4/§9.7' for empirical results, but §4.4 is the model-landscape table
- v1 internal: warrant formulas in §3.5 contain the placeholders '…' and '?'; the §6.3 paper-case formula double-counts the ½
- v2 internal: §1.1/§1.3 say 'Implement ... core pricing' while §5.1 says 'audit, not a rewrite; do not create a parallel BS implementation'
- Module naming vs sibling specs: both use exposure/; SPEC_DERIVATIVES_LAB uses exposures/ and exposures.aggregate; docs/option-pricing-models.md:468 says exposures/
- Conflict with code: bs.price takes a scalar `right` and Option.expiry is a scalar float, while both specs want a vectorized mixed-right book
- Conflict with code: σ=0 degenerate Greeks (Δ by S vs K, θ=ρ=0) contradict v2 §6.1's required Δ limit 1{S e^{−qT}>K e^{−rT}}

### Claims verified correct (usable as validation targets)

- `M8` (SPEC v2 §6.5, §8): v2 §6.5: "slope of log(std) vs log(Δt) ≈ ½"; acceptance 0.5 ± 0.1
- `M10` (SPEC v2 §7, §9.4): v2 §7 Proposed 7: "S=100, K=100, r=5%, σ=20%, T=1, q=0 ⇒ C ≈ 10.4506"
- `M14` (v1 §4.2, v2 §4.2): v1 §4.2 / v2 §4.2 hedging illustration: "Stock $15, option $5, slope w₁ = ½ ... equity $5→$4.25 either way" (Fig. 1 strike $20)
- `M15` (v1 §3.5/§6.2; v2 §3.7/§6.3): v1: s = −(1/T)·ln(D/F) − r; v2: s = −(1/T)·ln(D/(F·e^(−rT)))

## ME — Merton 1973 Rational Option Pricing

Spec: `specs/SPEC_MERTON_1973_RATIONAL_OPTION_PRICING.md` · Plan phase(s): P1 (bounds fixes), P5

### Verified corrections

**ME-01** · CAVEAT · §3.7, §6.5, §7.3-9 · claim `M1`
- *Reviewer concern:* VERIFIED correct as transcribed: ODE residual ~1e-7, convex, W->0 at S->0, W->S−d/r, d->0 gives S. It equals W=S·Q(γ+1,x)−(d/r)·Q(γ,x) with x=2d/(σ²S), γ=2r/σ² (Q=gammaincc), via the Euler integral of M with b−a=2. The hyp1f1 form cancels catastrophically for small S: it returns −3.1e-15 and −3.9e-14 (negative prices) and a 4.5e-4 relative error at W≈4.6e-10. The spec's Kummer fallback e^{z}M(2,γ+2,−z) overflows (hyp1f1(2,3.11,800)=inf -> NaN). Recommend the gammaincc form
- *Claim as written:* (46) W(S,∞;E)=S−d/r·[1−((2d/(σ²S))^{2r/σ²}/Γ(2+2r/σ²))·M(2r/σ²,2+2r/σ²,−2d/(σ²S))]
- *Evidence:* Transcription matches §3.7 line 254. I checked the ODE ½σ²S²W''+(rS−d)W'−rW=0 at 150 digits with mpmath: the residual is 1e-25 to 1e-27 at S=5,20,100,400. The homogeneous solutions are S−d/r and Z^γ·M(γ,γ+2,−Z) with Z=2d/(σ²S). W(0)=0 and the S−d/r asymptote fix the coefficients, which reproduces Eq. 46. The Euler integral gives W=S·Q(γ+1,x)−(d/r)·Q(γ,x). It also gives a form with no cancellation: W=(d/r)·x^γ·e^{−x}·U(2,γ+2,x)/Γ(γ). Both agree with a 150-digit reference to ≤7e-13 relative. The raw hyp1f1 form fails (E=100, r=5%, σ=30%, d=3): S=2 gives −4.06e-13, a negative price; S=3 has a 4.3e-5 relative error; S=0.5 is off by 44 orders of magnitude. At low vol (γ=2000) hyp1f1 returns NaN at S=50, while gammaincc is exact. The Kummer fallback fails too: hyp1f1(2,3.11,800)=inf, and e^{-800}·inf gives NaN. Limits hold: W≥S−d/r, W is convex, d→0 gives W→S, and W(1e4)−(S−d/r)=0.103→0.
- *Correction:* Keep the formula. Implement it as S·gammaincc(γ+1,x)−(d/r)·gammaincc(γ,x), or the Tricomi-U form, which is positive by construction. Drop the hyp1f1 path and the Kummer fallback. Express the ODE acceptance tolerance as mixed abs+rel, because W underflows as S→0.

**ME-02** · INCORRECT · §6.4 (also §9.5: 5000-step CRR at τ=100y) · claim `M3`
- *Reviewer concern:* PARTLY FALSE. At 100y with 5000 steps the error is −0.042% (OK). At 50y it is −0.44% with 5000 steps and −0.42% with 15000: the finite-maturity gap dominates. Restrict the target to τ≈100y
- *Claim as written:* CRR American put at τ = 50–100y converges to it (tolerance ~0.1% at 5k steps)
- *Evidence:* I ran my own CRR American put against the perpetual value 23.214679. At 50y: n=5000 gives 23.112357 (−0.441%), n=10000 gives −0.426%, n=20000 gives 23.116087 (−0.425%). The tree has converged, so the gap is the real finite-maturity gap, not discretisation. At 100y: n=5000 gives −0.042%, n=10000 −0.043%, n=20000 −0.024% (CRR error is non-monotone). At 200y n=20000 gives −0.029%.
- *Correction:* Limit the convergence target to τ≥100y with a 0.1% tolerance. At 50y, compare against a converged finite-τ reference (≈23.116) instead of the perpetual.

**ME-03** · CAVEAT · §3.9, §6.6 · claim `M4`
- *Reviewer concern:* VERIFIED against Brownian-bridge MC (4e5 paths): z=−0.51 (η=0), −0.81 (η=0.1), +0.23 (η=0.2, S<K), −0.19 (b=1). It matches Reiner-Rubinstein at η=0. The transform constants a=(r−η−σ²/2)/σ² and γ_c=r+a²σ²/2 check out algebraically. At b=0 exactly the formula gives NaN, so the 'b=0 row bit-for-bit = BSM' claim (§9.5) needs a branch. At b=1e-6 it equals BS to 1e-15
- *Claim as written:* (55) f=[S erfc(h1)−E e^{−rτ}erfc(h2)]/2 −(S/B[τ])^{−δ̄}[B[τ]erfc(h3)−(S/B[τ])E e^{−rτ}erfc(h4)]/2, δ̄=2(r−η)/σ², h3,4 with 2log(B/E)−log(S/E)
- *Evidence:* Derivation: x=log(S/B(τ)) gives ½σ²f_xx+(r−η−σ²/2)f_x−rf−f_τ=0. The spec's a and γ_c remove the f_x and f terms, leaving the heat equation. The image method gives f=BS(S)−(S/B)^{1−δ̄}·BS(B²/S), which is exactly Eq. 55 with h3 and h4 as written. f(B)=0 holds identically. At η=0 it reduces to Reiner–Rubinstein with q=0. MC used an exact Brownian-bridge crossing test, which is exact because the log-barrier is linear in time; 1e6 paths and 3 independent seeds. Case (100,100,1,5%,30%,b=.9,η=.1): 12.19465 against z=−1.10, +1.07, +0.42. Case (95,100,2,5%,25%,.9,.2): 14.68426 against z=−1.99, +1.10, −0.08. Case (110,100,1,5%,30%,b=1,η=0): 12.04783 against z=−0.01, +0.95, −0.15. Edge values: b=0 gives NaN (0·∞); b=1e-6 equals vanilla 14.231254785985826 exactly. For b>1 the formula is invalid: b=1.2, S=125, τ→0 gives 9.87 against a payoff of 25.
- *Correction:* Add an explicit b==0 branch that returns the vanilla value, so the 'bit-for-bit' §9.5 test can pass. Make b≤1 a hard validation, because the image solution assumes B≤E.

**ME-04** · CAVEAT · §3.9, §6.6 · claim `M5`
- *Reviewer concern:* VERIFIED for the perpetual (Eq. 55 at τ=300 matches to ~1e-8). §6.6 also lists 'concavity in S (second differences ≤0)' as a validation extra for finite τ. That is FALSE: Eq. 55 at τ=1 has positive second differences for b∈{0.2,0.5,0.9}. Concavity is a perpetual-only property. f≥max(0,S−K) holds for finite τ too (verified; provable when B≤K and r≥0)
- *Claim as written:* (57) f(S)=S−bE(S/(bE))^{−γ}; concave in S; elasticity>1; f≥max(0,S−E); Eq. 55 with η=0, τ->large -> Eq. 57
- *Evidence:* Perpetual: f''=−bEγ(1+γ)(S/bE)^{−γ}/S²<0, and f−Sf'=−(1+γ)bE(S/bE)^{−γ}<0, so elasticity >1. f≥S−bE≥S−E. Eq. 55 at τ=300, η=0 matches Eq. 57 to 1e-6–8e-6 (absolute, E=100), not 1e-8. The residual is of order E·e^{−rτ}. Finite τ=1: maximum second difference is +1.3e-4 (b=.2) and +1.1e-4 (b=.5) near S≈83, and +1.0e-5 (b=.9). At τ=5 it is still +1.0e-4 (b=.2), so the price is not concave. f≥max(0,S−E) and elasticity >1 (min 1.33–1.46) hold at finite τ. Proof of f≥S−E: optional stopping gives f≥S−E·e^{−rT}−E(1−e^{−rT})=S−E when B≤E and r≥0.
- *Correction:* In §6.6, restrict the concavity test to Eq. 57, the perpetual. Keep the intrinsic-bound and elasticity tests for finite τ.

**ME-05** · CAVEAT · §3.10, §6.7, §9.5 · claim `M6`
- *Reviewer concern:* Correct on 0≤S≤S̄. The minimisation over S̄ gives K_c+E (verified analytically). For S>S̄ the true value is S−E and the formula understates it, breaking F≥S−E. The golden point S=100=S̄ sits exactly on the boundary. 'K_c=0 ⇒ F=0' holds only for S≤E
- *Claim as written:* (62) F=(K_c/(K_c+E))·S, S̄=K_c+E; golden F(S=100,E=50,K_c=50)=50
- *Evidence:* F=aS because F(0)=0 rules out S^{−γ}. F(S̄)=max(K_c, S̄−E), so F=S·max(K_c,S̄−E)/S̄. The company minimises at S̄=K_c+E, which gives K_c·S/(K_c+E). For S>S̄ the company calls immediately and the holder gets S−E. Example (E=K_c=50): S=150 gives 75 from the formula against a true 100. S=80 gives 40 against 30, which is fine. The golden S=100 sits exactly at S̄. If K_c=0, F=0 only for S≤E.
- *Correction:* Use F=K_c·S/(K_c+E) for S≤S̄ and F=S−E for S>S̄. Add an interior golden point (S=60 gives 30) and a beyond-boundary golden point (S=150 gives 100).

**ME-06** · INCORRECT · §3.2 B19, §6.3 · claim `M8`
- *Reviewer concern:* Checking it on the valuation date alone is NOT sufficient. Counterexample: S=150, K=100, T=1, r=5%, σ=30%, d=3 at t=0.99. Eq. 12 holds today (4.877>2.855), but just before the dividend E(1−P(0.01))=0.05<3. Escrowed-dividend CRR gives American 55.71 vs European 53.17. The check must run before each ex-date with remaining dividends. The index t is time-to-expiry, so P(τ−t) is the discount to the payment date; document that
- *Claim as written:* Eq. 12: E > Σ_{t=0}^{τ} d(t)·P(τ−t)/[1−P(τ)] => no early exercise (router -> EUROPEAN_EXACT)
- *Evidence:* Escrowed-dividend CRR with S=150, K=100, T=1, r=5%, σ=30%, d=3 at t=0.99. Today, E(1−P(1))=4.877 exceeds PV(div)=2.855, so Eq. 12 passes. Just before the ex-date, E(1−P(0.01))=0.050<3. American=55.7069 (n=5000) against European=53.1666 (closed-form escrowed BS 53.1665). The pseudo-American that exercises at 0.99⁻ is 55.7065. Testing Eq. 12 only on the valuation date therefore routes this option to EUROPEAN_EXACT wrongly.
- *Correction:* Test the condition immediately before every ex-date t_i: Σ_{j≥i} d_j·P(t_j−t_i) < E·[1−P(T−t_i)] for all i. Between ex-dates the condition only gets easier, so the points just before each ex-date are the only ones to check. Document that Merton's t is time-to-expiry.

**ME-07** · CAVEAT · §3.2 B19 · claim `M9`
- *Reviewer concern:* Correct only if j is ordered by time-to-expiry (j+1 = earlier calendar date). With calendar indexing the inequality inverts. Pin the convention in code
- *Claim as written:* Eq. 11: no early exercise if E_{j+1}/E_j > P(τ_{j+1}−τ_j) for all j
- *Evidence:* Let E_j be the strike in force for τ∈(τ_j, τ_{j+1}], indexed by time-to-expiry. At the switch τ_{j+1}, holding is worth ≥S−E_j·P(τ_{j+1}−τ_j). Exercising gives S−E_{j+1}. So no exercise requires E_{j+1}/E_j>P(τ_{j+1}−τ_j), which is Eq. 11. Indexed by calendar date, the condition becomes E_{j+1}/E_j<1/P(Δ). Δ must be the length of the interval in which the later strike applies.
- *Correction:* Pin the indexing (time-to-expiry, with E_j applying on (τ_j, τ_{j+1}]) in the docstring and tests.

**ME-08** · CAVEAT · §6.3, §2.4 · claim `M11`
- *Reviewer concern:* With a curve, P(0,τ)<1 does not ensure P(t,T)<1 for all t (negative forwards late in the life allow early exercise); the gate needs min_t P(t,T)<1. Existing BAW/BjS 'b>=r' shortcut violates the r≤0 gate: r=−2% gives BAW 47.54 vs CRR American 50.00; r=−5% gives 42.07 vs 50.00 (S=150, K=100, T=2, q=0)
- *Claim as written:* Th. 2 gate: American call + no dividends + P(τ) strictly <1 => EUROPEAN_EXACT; r≤0 never
- *Evidence:* Curve counterexample: forward 8% on [0,1) and −3% on [1,2]. Then P(0,2)=0.951<1 but P(1,2)=1.030>1. CRR with time-dependent r (S=150, K=100, T=2, σ=30%): American 60.02 against European 58.49. The analyst's fix says 'min_t P(t,T)<1', which is the wrong direction. The required condition is P(t,T)≤1 for every t∈[0,T), i.e. max_t P(t,T)≤1. Existing approximations.py:47/124 uses `if b >= r`, which with q=0 fires for any r, including negative. The analyst's numbers reproduce only with σ=0.2 (not stated): r=−2% gives BAW 47.54 against CRR 50.00; r=−5% gives 42.07 against 50.00. With σ=0.3: r=−2% gives 51.55 against 52.60, and r=−5% gives 46.93 against 50.72, which is below intrinsic.
- *Correction:* Gate condition: no dividends and max_{t<T} P(t,T)≤1 (for a flat curve, r>0). Change the BAW/BjS shortcut to `b >= r and r > 0`.

**ME-09** · CAVEAT · §3.2 B16 · claim `M12`
- *Reviewer concern:* Consistent with standard American put-call bounds (no dividends). With dividends (q>0) the brackets need PV(div)/carry terms, which the spec does not state
- *Claim as written:* (15)-(16) g+S−EP'≥f and f−S+EP≥g; (19)-(20) single curve: F−S+EP(τ) ≤ G ≤ F−S+E
- *Evidence:* With no dividends, standard bounds give S−E≤F−G≤S−EP, which is the spec's single-curve bracket. CRR with q>0: (S=K=100, T=1, r=1%, q=6%, σ=20%) gives G=10.346 against the spec's upper bound F−S+E=6.057, a violation. (120,100,2,2%,8%,25%) gives G=11.04 against 1.83, another violation. The dividend-adjusted upper bound F−S·e^{−qτ}+E holds (11.88 and 19.57). The lower bound F−S+EP holds in all cases.
- *Correction:* Upper bound: G ≤ F − S·e^{−qτ} + E for a continuous yield, or F − S + E + PV(D) for discrete dividends. The lower bound is unchanged.

**ME-10** · INCORRECT · §9.2 · claim `M13`
- *Reviewer concern:* False as written for Eq. 46 (d is in currency/yr, so d must scale) and Eq. 62 (K_c must scale). Holds for Eq. 52, 55 and 57 (b is relative)
- *Claim as written:* Homogeneity price(kS,kK,…)=k·price(S,K,…) for all closed forms (B12)
- *Evidence:* Eq. 46 with d fixed: W(2S=100)=53.732 against 2·W(50)=28.415. Scaling d by 2 as well gives 28.415, which matches. Eq. 62: F(200,100,K_c=50)=66.67 against 2F=100. Scaling K_c gives 100. Eq. 52, 55 and 57 are homogeneous as written: B=bE·e^{−ητ} scales with E, and γ, b and η are dimensionless.
- *Correction:* State homogeneity as price(kS, kK, k·d, k·K_c, …)=k·price: every currency-denominated input must scale.

**ME-11** · CONFIRMED-CONCERN · §6.2 · claim `M14`
- *Reviewer concern:* The spec is correct. The existing diagnostics.py:48,60 uses np.diff(C,2) and fails an arbitrage-free BSM chain with K=[80,81,100,101,130] (verified false positive)
- *Claim as written:* Existing-style B10 check: second differences ≥0 'unequal spacing handled via the λ-form'
- *Evidence:* Spec §6.2 is right. The bug is in diagnostics.py:48 and 60, which use np.diff(C,2). BSM chain with S=100, r=5%, σ=20%, T=1, K=[80,81,100,101,130]: second differences are [−12.44, 12.77, −7.77], and the 'call_convex_in_K' check fails. The divided-difference slopes are non-decreasing (True), so the chain is arbitrage-free.
- *Correction:* Check np.diff(np.diff(C)/np.diff(K)) ≥ −tol, which is the λ-form.

**ME-12** · CAVEAT · §3.11 · claim `M15`
- *Reviewer concern:* The identity is right, but for z=−2d/(σ²S) -> −∞ it yields e^{z}·(something ~e^{\|z\|}), which overflows for \|z\|>~700. Use gammaincc instead
- *Claim as written:* Kummer transform M(a,b,z)=e^z M(b−a,b,−z) 'to keep arguments stable' for large \|z\| or large a
- *Evidence:* The identity M(a,b,z)=e^z·M(b−a,b,−z) is right. For this use, though, z=−x→−∞ as S→0, and M(2,γ+2,x)~Γ(γ+2)·e^x·x^{−γ} overflows for x>~709 (hyp1f1(2,3.11,800)=inf, then NaN). The direct form also cancels catastrophically (see M1). So the transform makes the region that needs stability worse.
- *Correction:* Replace the transform with the gammaincc or Tricomi-U form; no switch threshold is needed.

**ME-13** · INCORRECT · §9.4 · claim `M16`
- *Reviewer concern:* Existing flat BS gives 2-4e-13 relative vs mpmath at prices down to 1e-27 (tested). Achievable for moderate tails; untested for \|d\|>~35
- *Claim as written:* Deep ITM/OTM tails: price error <1e-12 relative vs erfc reference
- *Evidence:* Existing flat BS against a 60-digit mpmath reference. Moderate tails pass: (100,300,1,5%,20%) gives 7.4e-14; (100,1000,1,5%,30%) gives 9.6e-14. Low total variance fails: (100,105,1,0,0.5%) gives 1.53e-11 relative; (100,110,1,0,0.5%) gives 1.64e-11; (100,103,0.01,0,5%) gives 2.7e-12. The cause is the cancellation SΦ(d1)−KPΦ(d2). Since Sφ(d1)=KPφ(d2), the error amplification is about \|d1\|/(σ√τ), not \|d\|: here \|d\|≈10, nowhere near the analyst's \|d\|>35. A double-precision 'erfc reference' cancels the same way, so it cannot detect the error.
- *Correction:* Use a multiprecision reference (mpmath). Either use a cancellation-free normalised-Black evaluation (Jäckel-style erfcx/asymptotic branches), or set the tolerance to c·ε·max(1, \|d1\|/(σ√τ)).

**ME-14** · ADDITIONAL (H) · §6.2 edge cases: American marks use the (19)–(20) bracket
- *Issue:* Most of the desk's listed equity and ETF options are American on dividend-paying underlyings. There the upper bracket G ≤ F−S+E is violated by correct prices: CRR with S=K=100, T=1, r=1%, q=6%, σ=20% gives G=10.35 against 6.06. The battery would raise false ERRORs.
- *Correction:* Use F − S + K·P ≤ G ≤ F − S·e^{−qτ} + K (or + PV(D) for discrete dividends). Gate the dividend-free form on q=0.

**ME-15** · ADDITIONAL (M) · §6.2 (B16 parity residual) vs §9.2
- *Issue:* The §6.2 battery computes the parity residual as f−g−S+K·P(τ), with no carry term. §9.2, §6.1 and the existing diagnostics.py use S·carry. On dividend-paying underlyings (the desk's ETFs and indices), every correct chain would show a parity 'violation' of S(1−e^{−qτ}).
- *Correction:* The residual is f − g − S·carry + K·P(τ). Apply the same carry adjustment to B3 (S·carry − K·P) and the B7 upper bound (S·carry for European calls).

**ME-16** · ADDITIONAL (M) · §6.3 'P(τ) strictly < 1 (i.e. positive rates over the life)'
- *Issue:* The two conditions are not equivalent, and the parenthetical overstates the requirement. The correct requirement for Theorem 2 under a deterministic curve is P(t,T) ≤ 1 for every future t; positive forwards everywhere is sufficient but not necessary. Counterexample to the P(0,T)<1 version: forwards of 8% then −3% give an American price of 60.02 against a European 58.49.
- *Correction:* Predicate: max over t∈[0,T) of P(0,T)/P(0,t) ≤ 1.

**ME-17** · ADDITIONAL (L) · §3.2 B9 / §9.4 (S→∞ and τ→∞ asymptote 'S for perpetual warrant')
- *Issue:* Theorem 3, F(S,∞)=S, holds only with no payouts and P(∞)=0. With a continuous yield q>0 the European perpetual call tends to 0 and the American one is strictly below S. With constant dollar dividends the limit is Eq. 46, not S.
- *Correction:* Gate the B9 asymptote test on q=0 and r>0.

**ME-18** · ADDITIONAL (L) · §3.6 footnote-62 proportional-dividend formula
- *Issue:* W=e^{−ρ_dτ}SΦ(d1)−Ee^{−rτ}Φ(d2) is given without redefining d1. The §3.5 d1 has no yield term, and copying it gives a wrong price. ρ_d also clashes with the correlation symbol ρ.
- *Correction:* d1 = [log(S/E) + (r − ρ_d + σ²/2)τ]/(σ√τ). Rename the yield q.

**ME-19** · ADDITIONAL (L) · §6.6 'barrier above strike (b near 1) stresses h3,h4'
- *Issue:* With b≤1 the barrier is never above the strike. Eq. 55 is also invalid for b>1: b=1.2, S=125, τ→0 gives 9.87 against a payoff of 25.
- *Correction:* Make 0≤b≤1 a hard error, not a warning. Reword the test as 'b→1⁻ (barrier near strike at expiry)'.

**ME-20** · ADDITIONAL (L) · §6.5 / §8 Phase-2 acceptance 'Eq. (46) vs ODE ≤ 1e-4 rel.'
- *Issue:* W falls to ~1e-58 at S=0.5 (E=100, r=5%, σ=30%, d=3), so a pure relative tolerance at small S is unachievable for any ODE solver and meaningless economically.
- *Correction:* Use \|ΔW\| ≤ 1e-4·max(W, 1e-8·E), or test relative error only where W > some floor.

**ME-21** · ADDITIONAL (L) · §6.6 / §8 MC acceptance 'within 3·SE across a (b, moneyness, τ) lattice'
- *Issue:* Multiple testing: at 3σ, each lattice point fails falsely 0.27% of the time. With about 100 points, CI fails roughly 24% of runs even when the formula is correct. Correlated seeds also bias all z-scores the same way: in my first pass, a shared seed gave all-positive z.
- *Correction:* Use fixed, independent seeds per cell and a Bonferroni threshold (z≈4 for 100 cells), or a single χ² test over the lattice.

**ME-22** · ADDITIONAL (L) · §9.2 'vanilla = dao + discount_bracket reconstruction at b→0'
- *Issue:* Vanilla minus image equals dao holds for every b by construction, so testing it is tautological. The meaningful test, b=0 giving the vanilla value exactly, currently produces NaN because of 0·∞ in the image term.
- *Correction:* Test b=0 through an explicit branch and b=1e-6 against vanilla (agrees to 1e-15).

**ME-23** · ADDITIONAL (L) · §3.11 integrated variance / §6.1
- *Issue:* VarianceSpec integrates σ² only. Eq. 38 needs ∫V² with V²=σ²+δ²−2ρσδ whenever P(τ) comes from stochastic bond dynamics (δ≠0). In addition, theta and rho for price_generalized(discount_factor, total_variance) are undefined: the Greeks have to be defined with respect to P and T_eff, e.g. ∂/∂P=−KΦ(d2) and ∂/∂T_eff=S·carry·φ(d1)/(2√T_eff).
- *Correction:* Document that T_eff is the variance of log(S/P) and specify Greek definitions for the generalized inputs.

**ME-24** · ADDITIONAL (L) · §3.4 vs §3.9 notation
- *Issue:* η denotes both the option's bond-exposure coefficient (Eq. 29) and the barrier growth rate (§3.9). It is a latent source of transcription bugs.
- *Correction:* Rename the Eq. 29 coefficient η_h (to match γ_h).

**ME-25** · ADDITIONAL (L) · §9.5 golden values (supplement)
- *Issue:* Several values are left as 'pin after computation'. Independently verified values: perpetual put (S=K=100, r=5%, σ=30%) γ=1.1111111, C*=52.6315789, G=23.2146791; CRR at 100y with 5000 steps = 23.2049 (−0.042%). Down-and-out (S=K=100, τ=1, r=5%, σ=30%, b=0.9, η=0) = 9.39278 (vanilla 14.23125); η=0.1 gives 12.19465; S=110, b=1, η=0 gives 12.04783; S=95, τ=2, σ=25%, b=0.9, η=0.2 gives 14.68426. All are MC-confirmed within 2·SE with 1e6 paths across 3 seeds.
- *Correction:* Pin these values in §9.5.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| DESIGN.md status is PROPOSED, awaiting sign-off; its 4 open questions are unresolved | false | DESIGN.md:3 'Status: APPROVED — 2026-07-14' with all four decisions (dlab, 3.11+, all seven families, opt-in Greeks) |
| Binomial/FDM American engines are separate future work packages; use xfail if absent | false | binomial.py:102-170 CRR/LR American; finite_difference.py:132-133 American projection; tests:30-50 |
| rational_bounds module is NEW (diagnostics/rational_bounds.py) | partly | diagnostics.py:12 rational_bounds_report already exists (European subset); imported by tests:8 and __init__.py:7 |
| Companion merton_1973_reference.md with §2.7 items 1-6 | partly | renamed to docs/papers/1973-merton-rational-option-pricing.md (CHANGELOG map); §2.7 has 8 items |
| quant_finance_foundations.md, heston_1993_reference.md, sabr_hagan_2002_reference.md, rough_volatility_reference.md, quant_foundations_reference.md | false | all renamed into docs/papers/ per CHANGELOG.md:40-50 |
| Option dataclass (style,right,K,T,multiplier); Market (S, r, q/b, sigma) | partly | instruments.py:14-19 uses strike/expiry names; market.py:10-14 has no curve/variance/dividend schedule |
| MC knock-out pricer available for barrier validation | false | monte_carlo.py:14 European + Asian only |
| Data in SQL store accessed via Flask; live chain snapshots | false | no SQL/Flask code or data/ folder in repo |
| docs/figures tooling exists | false | docs/figures absent |
| Theorem-2 shortcut should be gated on r>0 (core-concepts §5 item 5, Merton review §2.5) | false | approximations.py:47,124 'if b >= r' ungated; verified wrong for r<0 |
| core-concepts §5 invariants 5-7 implemented in rational_bounds_report (doc claim) | false | diagnostics.py has no early-exercise, homogeneity, vega or rho checks |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- §1.1 says the package 'contributes three things', then lists four
- §2.2/§5/§7.3-1/§10.4 treat DESIGN.md as PROPOSED, but it is APPROVED (2026-07-14)
- §5 proposes diagnostics/ as a package; the existing diagnostics.py module and its importers (tests, __init__, SPEC_DEFINED_OUTCOME_STRUCTURES) must migrate
- §5 flat wrapper price(S,K,tau,r,sigma,right,q) has a different positional order from the existing price(S,K,T,r,sigma,q,right); api.py:48 passes q positionally
- §6.1 S=0 edge case (call 0 / put K·P) conflicts with existing ValueError for S<=0 (black_scholes.py:52); Fig 1 S∈[0,2.5E] hits the same case
- §6.2 parity residual omits carry (f−g−S+K·P) while §9.2 includes S·carry
- §6.2 tolerance policy has no MC stderr band, yet §9.3 runs the battery on MC 'within SE bands'
- §6.6 lists concavity as a validation extra for finite-τ Eq. 55, but it is a perpetual-only property (numerically false at τ=1)
- §6.6/§9.5 'b=0 ⇒ exact vanilla / bit-for-bit' needs special-casing: the literal formula gives NaN
- §6.4 claims ~0.1% CRR agreement at 50-100y; at 50y the maturity gap is 0.42%
- §6.7 callable warrant formula is presented without the S>S̄ domain; 'K_c=0⇒F=0' only for S≤E
- §9.2 homogeneity 'for all closed forms' fails for Eq. 46 and Eq. 62 unless d and K_c also scale
- §3.11 Kummer-transform advice overflows in the regime it targets
- §6.3 gate 'P(τ)<1' is insufficient with a non-flat curve; Eq. 12 needs evaluation at every ex-date
- §7.3-7 engine-ordering question and the §8/§10.2 xfail plan are moot: both engines exist
- models/merton1973.py next to the existing models/merton.py (1976 jump-diffusion) risks naming confusion
- Conflicts with existing code: approximations.py b>=r shortcut (no r>0 gate); api.py refuses black_scholes for American calls even when Th. 2 applies
- DiscountCurve location conflicts with SPEC_heston_pq_box_rates (rates/curves.py); day count is open here but fixed at ACT/365F in SPEC_black_scholes_1973
- Perpetual put/Eq. 46 APIs have no q/carry, which goes against DESIGN principle 3 'generalized carry everywhere'

### Claims verified correct (usable as validation targets)

- `M2` (§3.8, §6.4, §9.5): (52) C*=γE/(1+γ); G=[E/(1+γ)]·[(1+γ)S/(γE)]^{−γ}, γ=2r/σ²; G₁(C*)=−1
- `M7` (§3.5, §6.1, §8 Phase-1 acceptance): (38)/(40) H=E·P(τ)·y[S/(EP), ∫₀^τV²ds], y=[x erfc(h1)−erfc(h2)]/2, V²=σ²+δ²−2ρσδ; reduction to Eq. 21 exact to 1e-12
- `M10` (§3.2 B19, §6.5): Eq. 13: E > d/r (constant continuous dollar dividend)

## MS — Derivatives-Lab master spec

Spec: `specs/SPEC_DERIVATIVES_LAB.md` · Plan phase(s): P1, P7, deferred

### Verified corrections

**MS-01** · INCORRECT · §4.10, §9 golden values · claim `MC1`
- *Reviewer concern:* Verified as a misread. With Table-1 parameters, sd(ln S_T) over 0.5y is 7.104%/7.039%, so the 'vols' are σ√T, not annualized IVs (annualized ≈10.04%/9.96%). $2.83/$2.81 are BS prices at that matched variance (2.8334/2.8075). The Heston CF ATM prices are 2.7841/2.7968, with the opposite ρ-ordering. Testing Heston prices against 2.83±0.02 would fail by 0.049. Fig-4 2.82 is consistent with ξ=0.2: sd 7.073%, BS 2.821, SV 2.710.
- *Claim as written:* Fig 2: ρ=−.5/+.5 matched BS vols 7.10%/7.04%, ATM values $2.83/$2.81; tolerance ±$0.02; Fig 4 '12.82'→2.82
- *Evidence:* Transcription matches §4.10 (line 266) and §9 (line 424). Independent CF (Albrecher form, scipy quad) plus analytic Var(ln S_T) with κ=2, θ=v0=.01, ξ=.1, T=.5, r=0 gives sd(ln S_T)=7.1039% for ρ=−.5 and 7.0388% for ρ=+.5 (MC check: 7.095/7.044). So the caption figures are σ√T; annualized they are 10.046%/9.954%. BS at those variances is 2.8334/2.8075, which is the caption's $2.83/$2.81. Heston CF ATM is 2.7841/2.7968 (dlab gives the same; FT-Euler MC 400k gives 2.7781±.0045 and 2.8069±.0059). A Heston test at 2.83±0.02 fails for ρ=−.5 (gap 0.049). Plugging 7.10% in as an annual σ gives BS 2.004. Fig 4 (ξ=.2, ρ=0): sd 7.0726%, BS 2.8210, Heston 2.7102, so '12.82'→2.82 is a BS value.
- *Correction:* State the caption values as sd(ln S_T) over the 0.5y life (σ_ann = 0.10046/0.09954/0.10002). Golden tests: BS(σ_ann, T=.5) = 2.833/2.808/2.821 (±0.005). Heston CF ATM = 2.784 (ρ=−.5), 2.797 (ρ=+.5), 2.710 (ξ=.2), not 2.83/2.81/2.82.

**MS-02** · INCORRECT · §6.7 validation · claim `MC2`
- *Reviewer concern:* False for ξ>0. With κ=2, θ=.04, ξ=.4, ρ=−.7, the ATM IV at T=30 is 0.1923, matching the Forde-Jacquier large-time limit 0.1932, not √θ=0.20. Holds only as ξ→0 (ξ=.1, ρ=0 gives 0.1999).
- *Claim as written:* long-T price → BS(θ*)
- *Evidence:* §6.7 (line 348) is quoted correctly. Independent CF with κ=2, θ=v0=.04, ξ=.4, ρ=−.7 gives ATM IVs at T=1/5/10/30/60 of .1861/.1888/.1907/.1923/.1927. The Forde-Jacquier large-time limit √(8Λ*(0)) is .1932, not √θ=.2000. The T=30 price is 3.5% below BS(√θ). With ξ=.1, ρ=0 the IV goes to .1999–.2000, so the claim holds only as ξ→0. The paper doc (line 76) repeats Heston's loose statement.
- *Correction:* Replace with: long-T ATM IV → σ∞ = √(8Λ*(0)), where Λ(p) = (κθ/ξ²)(κ−ρξp−√((κ−ρξp)²−ξ²(p²−p))). It equals √θ* only as ξ→0. Test against the Forde-Jacquier limit, or BS(θ*) only for small ξ.

**MS-03** · INCORRECT · §3.6 · claim `MC3`
- *Reviewer concern:* Cap uses λT while weights use λ'T. With λT=100, μ_J=.5, δ=.5 (m=1.87), the cap of 220 captures only 0.992 of the mass. Use λ'T. Also e^{-λ'T} underflows for λ'T>~745.
- *Claim as written:* hard cap k_max=⌈λT+10√(λT)⌉+20 with weights Poisson(λ'T), λ'=λm
- *Evidence:* §3.6 (line 176) is quoted correctly. With λT=100, μJ=δ=.5: m=1.8682, λ'T=186.82, and the spec cap is 220. Poisson(186.82) mass ≤220 is 0.99195. The price (S=K=100, T=1, r=.02, σ=.2) is 99.195 capped versus 99.9997 summed in full, an error of 0.80. With λ'T the cap is 344 and mass is 1.0. exp(−745)=5e−324 and exp(−746)=0, and values are subnormal from about 708.
- *Correction:* k_max = ⌈λ'T + 10√(λ'T)⌉ + 20. Compute weights in log space (−λ'T + k ln λ'T − lgamma(k+1)), or recurse outward from the mode, to avoid underflow when λ'T > ~700.

**MS-04** · CAVEAT · §4.15, §9 · claim `MC4`
- *Reviewer concern:* Re-verified with S=K=100, T=1, r=.02, σ=.2, λ=1, μ_J=0, δ=.3: series 14.5006, BS 8.9160, dlab MC 14.5012±0.048. The tutorial's 14.60 is MC noise, so use series±3SE, not 14.60.
- *Claim as written:* CodeArmo closed form ≈14.50, MC ≈14.60, BS ≈8.92
- *Evidence:* Assumed parameters S=K=100, T=1, r=.02, σ=.2, λ=1, μJ=0, δ=.3 give series 14.5006 and BS 8.9160. My independent exact-terminal MC (2M paths) gives 14.5167±0.0217. I also derived the series from first principles (conditional price e^{−λkT} m^n BS(r_n) re-weighted to Poisson(λmT)). The 14.60 MC is about 4 SE from the series, so it is noise.
- *Correction:* Hard-code series 14.5006 (tolerance 1e−3) and BS 8.9160. Test MC within 3·SE of the series, never 14.60. The tutorial's parameters are inferred because they reproduce the numbers, not confirmed from source.

**MS-05** · INCORRECT · §3.3 delta-hedge CV · claim `MC6`
- *Reviewer concern:* Units mismatch: cv is compounded to T while the payoff is discounted to 0. Should be e^{-rT}(payoff−β·cv). β=1 is exact only under continuous hedging; discrete β≈1, so regress or label it as approximate. With q>0 the hedge should also accrue dividends.
- *Claim as written:* cv=Σ Δ^{BS}(t_i,S_i)[S_{i+1}−S_i e^{(r−q)Δt}]e^{r(T−t_{i+1})}; estimator = discounted payoff − cv; β=1 known analytically
- *Evidence:* §3.3 (line 137) is quoted correctly. cv is in time-T dollars, so the literal 'e^{−rT}payoff − cv' mixes units. It is still unbiased (E[cv]=0) but uses an effective β=e^{rT}. Test with S=K=100, T=1, r=.08, q=.03, σ=.25, 200k paths: at N=52, sd is 1.83 (literal), 1.10 (CS β=1) and 1.10 (regression β). At N=12: 2.60/2.23/2.22. Regression β is 1.021/1.007/1.0015 for N=4/12/52, so β=1 is near-optimal but not exact. The extractor's dividend point is unneeded: centering on S_i e^{(r−q)Δt} already makes cv mean-zero, and q=.03 still gives the good variance reduction shown.
- *Correction:* Estimator = e^{−rT}·mean(payoff − β·cv) with β=1 by default (approximate for discrete hedging; an optional regression β). The current dlab MC uses a terminal-spot CV, so this has not been implemented yet.

**MS-06** · INCORRECT · §3.4 · claim `MC7`
- *Reviewer concern:* This is the Hull-White accuracy choice, a sufficient condition. Positivity actually requires Δt(σ²/Δx²+r)≤1 and Δx≤σ²/\|ν\| (p_d≥0), and the spec omits the latter.
- *Claim as written:* explicit stability requires Δx ≥ σ√(3Δt)
- *Evidence:* §3.4 (line 148) is quoted correctly. The weights are right. p_m ≥ 0 ⇔ Δt(σ²/Δx² + r) ≤ 1, which is about Δx ≥ σ√Δt, and von Neumann at θ=π gives the same bound. Numerical explicit log-space test (S=K=100, T=1, r=.05, σ=.2, Nt=2000): Δx=σ√(3Δt) err −8.3e−4; σ√(1.1Δt) err +2.9e−5; σ√(0.9Δt) blows up (−2e171). Also p_d ≥ 0 requires Δx ≤ σ²/\|ν\|: with σ=.1, r=.1, Δx=.15, p_d<0 even though Δx ≫ σ√(3Δt).
- *Correction:* State the condition as Δt ≤ 1/(σ²/Δx² + r) and Δx ≤ σ²/\|ν\|, and assert p_u, p_m, p_d ≥ 0. Present Δx = σ√(3Δt) as the Hull-White recommended (sufficient, conservative) choice, not a requirement.

**MS-07** · CAVEAT · §3.5, §6.5 · claim `MC8`
- *Reviewer concern:* Slope, seed and update verified against code and Haug. But S*∞=K/(1−1/q2∞)→∞ as b→r⁻, so [K,10K] may not bracket the root. The current code (no fallback) raises on 127/1728 stress points.
- *Claim as written:* BAW Newton slope/seed (Haug); Brent fallback on bracket [K,10K]
- *Evidence:* q1,2, A2, A1, the value-matching equation, the seed (S*∞, h2, S0), the slope with φ(d1) and the update S_{i+1} = (K+RHS−b_i S_i)/(1−b_i) all match Haug, and the code matches too. Near b→r⁻ the true S* exceeds 10K: r=.05, q=.001, σ=.2, T=1 gives S*/K=57.7 (T=5: 70.2; r=.1, q=.002, σ=.3, T=3: 74.3), and the value-matching residual is still negative at 10K, so [K,10K] does not bracket. The code has no Brent fallback and no raise path, so the '127/1728 raises' figure is unverifiable.
- *Correction:* Bracket [K, max(10K, 2·S*∞)], or expand geometrically until the sign changes. Handle r→0 explicitly (see additional errors).

**MS-08** · CAVEAT · §3.8 · claim `MC9`
- *Reviewer concern:* Matches the standard Albrecher form. The code's single-CF variant passes parity (1e-8), xi→0 BS (<5e-4) and CF↔MC tests, and its integrand is smooth at T=30, ρ=−.95. Still to verify against the paper text. The (0,200] truncation fails at T=1/365 (1.6e-2 error).
- *Claim as written:* rotated (−d, g̃=1/g) trap-free CF
- *Evidence:* The rotated form is exactly the original with d→−d (g→1/g). It matches Albrecher et al.'s second formulation, and C and D are even in d, so the two are algebraically identical while the rotated one stays continuous. My independent implementation matches MC (above) and converges smoothly to the FJ limit through T=60. Truncation at φ ≤ 200 (κ=2, θ=v0=.04, ξ=.4, ρ=−.7, r=.03) at T=1d gives errors of −1.52e−2 (K=100), +9.9e−3 (K=95) and +1.76e−2 (K=105, true ≈ 0). At T=7d errors are ≤1.8e−6, and at 30d ≤2e−8.
- *Correction:* Scale the cutoff, e.g. u_max ≈ c/√(v0·T) with c≈10–12, or map (0,∞) to a finite interval. Add a T ≤ 1 day Heston test (the Phase-4 0DTE module depends on it).

**MS-09** · CAVEAT · §3.9 · claim `MC10`
- *Reviewer concern:* Verified numerically: identity exact, ATM continuous, root recovers α=0.03. Hagan's 'vanna=∂/∂ρ, volga=∂/∂ν' differ from the BS ∂²V/∂S∂σ and ∂²V/∂σ² that §1.1 and §3.12 use.
- *Claim as written:* Hagan σ_B formula, ATM limit, ν→0 & β=1 ⇒ σ_B=α; α from smallest positive real cubic root
- *Evidence:* The formula matches Hagan (2.17a). β=1, ν=0 gives σ_B = α=.25 exactly at all K. Near-ATM values .136779/.136769/.136769/.136760 are continuous with the ATM formula .1367691. The cubic for α (f=.05, T=2, β=.5, ρ=−.3, ν=.4) has roots .03 and .146±1.557i, so the real root recovers α=.03. Hagan's vanna=∂/∂ρ and volga=∂/∂ν (docs line 65) clash with BS vanna/volga (∂²V/∂S∂σ, ∂²V/∂σ²) implied by §1.1, the GreekVector and §3.12.
- *Correction:* Rename the SABR ones (e.g. rho_risk/nu_risk), or define §3.12 vanna/volga explicitly. Note that the cubic becomes quadratic at β=1 and may have no positive root for inconsistent inputs.

**MS-10** · CAVEAT · §3.0 · claim `MC11`
- *Reviewer concern:* Fine for deterministic pricers. For MC gamma with common random numbers on a kinked payoff it is badly biased: dlab gives 0.01149 vs BS 0.01518 at 200k paths. Needs a larger bump or an LR estimator.
- *Claim as written:* numerical Greeks central differences, h_S=1e-4·S, h_σ=1e-4, h_T=1/365
- *Evidence:* For MC the issue is variance, not bias. dlab MC gamma (S=K=100, T=1, r=.05, σ=.2, 200k paths, h=1e−4S, CRN) over 40 seeds has mean 0.018770 vs BS 0.018762 (SE of mean 3.8e−4) and sd 0.00239 (13%). With h=1e−2S the sd is 0.00023, and with 5e−2S it is 0.00010. The LR estimator gives 0.01886±0.00032. A single run off by about 2 sd (the extractor's 0.01149 vs 0.01518) is noise.
- *Correction:* Keep h_S=1e−4S for deterministic pricers. For MC gamma use h_S ≈ 1e−2·S with CRN, or LR/pathwise-LR estimators, and report the SE.

**MS-11** · CAVEAT · §3.12 · claim `MC12`
- *Reviewer concern:* This is the convexity-P&L convention. The vendor alternative is ΓS²/100. Consistent with SPEC_GREEK_PNL_ATTRIBUTION, which flags the choice for a human decision.
- *Claim as written:* Gamma dollars (per 1%) = nM·½Γ(0.01S)²
- *Evidence:* ½Γ(0.01S)² is the second-order P&L for a 1% move. The vendor '1% gamma' ΓS²/100 (change in Δ$ per 1%) is 50× larger. SPEC_GREEK_PNL_ATTRIBUTION lines 337/342/718 flag the choice for a human decision.
- *Correction:* Name the field gamma_pnl_1pct and decide the default under §10.4 of the attribution spec.

**MS-12** · INCORRECT · §3.7 · claim `MC13`
- *Reviewer concern:* That upper bound applies to calls only; the put bound is K e^{−rT} (the code handles this correctly).
- *Claim as written:* reject prices above S e^{−qT}
- *Evidence:* §3.7 (line 182) applies 'above Se^{−qT}' to all prices. For puts the sharp bound is p ≤ Ke^{−rT}, and a deep-ITM put can exceed Se^{−qT}. dlab implied.py correctly uses upper = K·e^{−rT} for puts. The same error appears in the §9 bounds bullet (line 412).
- *Correction:* Calls: (Se^{−qT} − Ke^{−rT})⁺ ≤ C < Se^{−qT}. Puts: (Ke^{−rT} − Se^{−qT})⁺ ≤ P < Ke^{−rT}.

**MS-13** · CAVEAT · §3.1 edge cases · claim `MC14`
- *Reviewer concern:* Price is right in code, but the delta uses spot moneyness. Example: S=100, K=103, σ=0 gives price 0.043 and delta 0; the correct delta is e^{-qT}=0.98.
- *Claim as written:* σ→0: price = discounted intrinsic on forward
- *Evidence:* The spec price is right: e^{−rT}(F−K)⁺. The spec does not state the σ=0 Greeks, and the code uses spot moneyness for delta. dlab with S=100, K=103, T=1, r=.05, q=.02, σ=0 gives price 0.043237 and delta 0.0, but the correct delta is e^{−qT}·1[F>K] = 0.98020 (F=103.045).
- *Correction:* Add to §3.1: for σ=0, delta = ω e^{−qT}·1[ωF > ωK], with the 0.5 convention at F=K, and gamma = vega = 0. The T→0 rule keeps spot moneyness.

**MS-14** · ADDITIONAL (H) · §3.5 BAW (M/K(T) with K(T)=1−e^{−rT})
- *Issue:* At r=0, 4M/K(T) is 0/0 and the spec gives no limit. In dlab the American call with r=0, q=.05, σ=.25, T=1 returns 0.0 because S* is NaN and the code falls into the exercise branch. CRR-1000 gives 7.9734 and BAW at r=1e−8 gives 7.9727. Only the put has an r≈0 guard in code.
- *Correction:* Use the limit M/K(T) → 2/(σ²T) as r→0 (or evaluate 2r/(σ²·expm1(rT)) stably). For puts with r ≤ 0, return European. Add an r=0, q>0 call test.

**MS-15** · ADDITIONAL (M) · §3.1 Black-76 as the b=0 case of one function (q=r); Greek table rho
- *Issue:* Rho in the table is ∂V/∂r with q held fixed (KTe^{−rT}N(d2)). For Black-76 with F fixed, the correct rho is ∂V/∂r with q tied to r, which is −T·V. F=K=100, T=1, r=5%, σ=20%: the table gives 43.77, the correct value is −7.577.
- *Correction:* Document which of (q, b) is held fixed for rho. For b=0 or futures instruments, return rho = −T·V (generally, rho_b-fixed = rho_q-fixed + ∂V/∂q).

**MS-16** · ADDITIONAL (M) · §9 unit tests, no-arbitrage bounds bullet
- *Issue:* 'price ∈ [discounted intrinsic on forward, Se^{−qT}]' is wrong for puts (upper bound Ke^{−rT}) and for American options (lower bound is spot intrinsic; the American put upper bound is K, which can exceed Ke^{−rT}).
- *Correction:* Give separate bounds by right and style: European call/put as in MC13; American: max(intrinsic, European) ≤ V ≤ S (call) or K (put).

**MS-17** · ADDITIONAL (M) · §6.6 Merton validation 'δ→0 reduces to shifted-drift BS'
- *Issue:* False when μ_J ≠ 0. With δ=0, ln S_T is Gaussian plus N_T·μ_J, a Poisson mixture of BS prices. S=K=100, T=1, r=.03, σ=.2, λ=1, μ_J=−.1, δ→0 gives Merton 10.290 vs BS(σ) 9.413, and no single BS matches across strikes.
- *Correction:* Only λ=0 (or μ_J=δ=0) reduces exactly to BS. For δ→0, test against the explicit Poisson-weighted BS sum with σ_k=σ.

**MS-18** · ADDITIONAL (M) · §6.7 / §4.10 'ATM ≈ BS at matched total variance'
- *Issue:* This holds only to first order; the concavity bias is about Var(V̄)/(8V̄²). Heston ATM minus BS(matched): −0.049 (ρ=−.5, ξ=.1), −0.011 (ρ=+.5), −0.029 (ρ=0, ξ=.1), −0.111 (ρ=0, ξ=.2), on a ~2.82 option (up to 3.9%).
- *Correction:* Either set a tolerance of at least 0.12 at Table-1 parameters, or compare to the CF value. Better: test against the mixing (Hull-White, ρ=0) expansion.

**MS-19** · ADDITIONAL (M) · §3.8 quadrature defaults vs §9 edge-case list
- *Issue:* Truncating at φ ≤ 200 gives about 1.5e−2 absolute error at T=1 day, including a positive price of 0.0176 for a K=105 option worth about 0. §9 has no short-T Heston test, yet the Phase-4 0DTE module relies on this regime.
- *Correction:* Use an adaptive cutoff ∝ 1/√(v0T) or a transformed infinite domain, and add T ∈ {1d, 7d} CF tests against adaptive quad.

**MS-20** · ADDITIONAL (L) · §3.1 edge cases (T→0)
- *Issue:* 'gamma/vega → … ∞ at the strike' is wrong for vega. ATM vega = Se^{−qT}φ(d1)√T → 0 (T=1e−6: vega 0.040), while gamma diverges (19.9).
- *Correction:* Only gamma is ∞ at the strike as T→0. Vega → 0 everywhere.

**MS-21** · ADDITIONAL (L) · §9 theta sign convention test
- *Issue:* 'Long ATM option: Θ<0' is not universal. An ATM European put with r=10%, σ=10%, T=1 has Θ=+0.398 (verified in dlab).
- *Correction:* Pin the test to a call with q=0 (or r=q=0), or test the sign convention by comparing to −∂V/∂T via finite difference.

**MS-22** · ADDITIONAL (L) · §3.4 boundary conditions and grid
- *Issue:* The upper boundary slope is written e^{−qT}; at each time level it must be e^{−qτ} (τ = remaining time). 'N_j space nodes … Δx = L/N_j' over half-width L means 2N_j+1 nodes, which contradicts the node count.
- *Correction:* Use ∂V/∂S → e^{−qτ} (call) and −e^{−qτ} (put), and define Δx = 2L/(n_nodes−1) or state that N_j is per side.

**MS-23** · ADDITIONAL (L) · §3.0 numerical Greeks h_T = 1/365
- *Issue:* A central difference in T crosses expiry when T < 1/365, giving negative T or a kink.
- *Correction:* Use h_T = min(1/365, T/2), one-sided near expiry.

**MS-24** · ADDITIONAL (L) · §3.11 Kalman 'only Q/R matters for the gain'
- *Issue:* This holds only if the prior P0 is also scaled by R (or diffuse). Otherwise the gain path depends on P0/R.
- *Correction:* State it as: the gain depends on (Q/R, P0/R).

**MS-25** · ADDITIONAL (L) · §4.10 'differences peak around ±$0.10 near 90/110'
- *Issue:* Approximately right, but the computed peaks are ρ=−.5: −0.129 at S=95 and +0.096 at S=110; ρ=+.5: +0.110 at 92.5 and −0.106 at 107.5.
- *Correction:* Quote as qualitative only, or use the computed values with their locations.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| Package name dlab, Python floor, Phase-1 scope, Greeks default are pending sign-off (§5, §7-1) | false | DESIGN.md:3 APPROVED 2026-07-14: dlab, 3.11+, all seven families, greeks=False opt-in |
| Spec implies a greenfield implementation ('specifies; does not implement') | false | src/dlab ships BS, CRR+LR, MC, FDM, BAW+BjS93, Merton, Heston, IV, hedge-ratio ladder, measures, diagnostics; 43 tests |
| Companion docs docs/papers/heston_1993_reference.md and docs/papers/sabr_hagan_2002_reference.md | false | renamed to docs/papers/1993-heston-closed-form-stochastic-volatility.md and 2002-hagan-sabr-managing-smile-risk.md (CHANGELOG.md:43-45) |
| docs/option-pricing-models.md is v0.2 | partly | file header line 3 says v0.1; CHANGELOG.md:47 calls it v0.2 |
| rough_volatility_reference.md project file | partly | now docs/papers/2014-gjr-volatility-is-rough.md |
| Leisen-Reimer is a Phase-3 extension needing a source | false | binomial.py:22-83 implemented; test_pricing_core.py:35 |
| approximations.py contains bjs2002_price | false | BjS 1993 flat boundary at approximations.py:113-150; 2002 queued (DESIGN.md:4) |
| monte_carlo.PathEngine class with batching | false | only gbm_paths() at monte_carlo.py:134 |
| MC uses the delta-hedge control variate | false | terminal-spot regression CV at monte_carlo.py:90-101 |
| GreekVector has vanna and volga fields | false | result.py:24-33 (extras dict only) |
| Market(S, r, q, sigma=None) with from_cost_of_carry(b) and ScenarioGrid | partly | market.py:9-34: Market(spot, rate, div_yield, sigma) + carry property + scenario_grid(); no from_cost_of_carry |
| Heston Feller check emits a warning | false | heston.py:109-112 diagnostic dict only; no warnings module used anywhere in src |
| numpy ≥ 2.0 compatible, no np.math | partly | no np.math anywhere; but measures.py:92,93,158 use np.trapezoid (numpy≥2 only) while pyproject.toml allows numpy>=1.26, so 4 tests fail on numpy 1.26.4 |
| tests/test_cross_model.py, conftest.py, CI (ruff+pytest) | false | only test_pricing_core.py, test_models_and_statarb.py, test_measures.py; no conftest or CI config |
| Bug #2 fixed by explicit validation (T≥0, σ≥0, S,K>0 raise ValueError) | partly | bs.price validates S>0 only (black_scholes.py:52); K<0 gives NaN; implied.py:51 swallows brentq ValueError |
| Bugs #3-#14 fixed by construction | partly | #3 binomial.py:58; #5 monte_carlo.py:74; #6 diag label :88; #7 fdm.py:63; #8 theta signs verified (BS/CRR/FDM/MC all ≈−5.94); #9-10 heston.py:182-188; #11 approximations.py:63; #12 hS=1e-4·S; #13 merton.py:35-42; #14 merton.py:45. Caveats: #14 cap is a fixed 400; #15 has no calibration module |
| statarb uses statsmodels coint/QuantReg | false | hedge_ratios.py hand-rolled EG (:74) and linprog quantile (:215); numpy+scipy only |
| Spec layout covers all modules | false | spec omits existing measures.py, diagnostics.py, api.py; its econometrics/diagnostics.py name collides with dlab/diagnostics.py |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- The vanna/volga in §1.1/§3.12 (book Greeks) differ from §3.9's Hagan vanna=∂V/∂ρ and volga=∂V/∂ν; the same names are used for different objects
- The §5 contract shows greeks=True while §7-1 calls the default open; the approved repo default is False (conflict)
- §3.6 Merton cap uses λT, but the weights are Poisson(λ'T)
- §3.7 IV upper bound 'S e^{-qT}' is stated without a right qualifier; the put bound is Ke^{-rT}
- §3.2 says 'fixes bug #3's cousin' about factorial overflow, but #3 is the American-exercise bug and factorials are #14
- §4.10/§9 treat 7.10%/7.04% as BS vols and $2.83/$2.81 as model ATM values; they are σ√T and BS values at matched variance
- §6.7 'long-T → BS(θ*)' contradicts the known large-time Heston limit for ξ>0
- §3.3 delta-hedge CV mixes discounted payoff with a T-compounded cv
- §2.5 cites Kou (2002) but there is no Kou deliverable, while ROADMAP Phase 2 has Kou; Johansen (ROADMAP 3.5) is absent from the spec
- §8 phases conflict with ROADMAP.md (spec Phase 3 = BjS/LR/LSM/PSOR/QE/Bates/statarb/exposures; repo Phase 2 vol/calibration+Bates/Kou, 3 exposures, 3.5 statarb, 4 event/expiry+LSM/PSOR)
- §10 requires numpy≥2 compatibility, but pyproject allows 1.26 and measures.py requires ≥2
- Spec relies on statsmodels/arch; DESIGN.md mandates numpy+scipy only
- Spec FDM linearity BCs vs code Dirichlet; spec places strike on a node, code places spot on a node
- Spec IV raises named errors; code returns NaN by design (CHANGELOG.md:16)
- Spec rng= kwarg vs code seed=; spec field names K/T vs code strike/expiry
- Spec vectorizes all pricers over S, K, T, σ; code vectorizes over K only, except BS (scenario matrix needs S×σ)
- Spec says Heston GL uses 128 nodes; code uses 160 nodes, and (0,200] is inadequate for T≈1 day
- Spec says Leisen-Reimer and the hedge-ratio ladder are Phase 3; both already exist

### Claims verified correct (usable as validation targets)

- `MC5` (§3.3): σ_G²=σ²(N+1)(2N+1)/(6N²), μ_G=(r−q−σ²/2)(N+1)/(2N)+σ_G²/2
- `MC15` (§3.11): σ_eq=√(Var ζ/(1−b²)), κ=−ln b/Δt, m=a/(1−b)

## HP — Heston / P-vs-Q / Box-spread rates

Spec: `specs/SPEC_heston_pq_box_rates.md` · Plan phase(s): P1 (quadrature), P5 (MFIV), P7

### Verified corrections

**HP-01** · CAVEAT · §3.3 · claim `M1`
- *Reviewer concern:* Verified numerically. The spec's j=1,2 pricer equals the existing heston.price to ≤6e-14 for τ∈{0.5,1,10,15}. On τ∈[0.1,15] the stable form is monotone and continuous, while the original form NaNs (overflow) and jumps by up to 26. Because the two forms are algebraically the same, the 'two independent CF paths ≤1e-8' acceptance test is not independent.
- *Claim as written:* Stable CF: g₂=(b_j−ρσφi−d)/(b_j−ρσφi+d); C=rφiτ+(a/σ²)[(b_j−ρσφi−d)τ−2ln((1−g₂e^{−dτ})/(1−g₂))]; D=((b_j−ρσφi−d)/σ²)(1−e^{−dτ})/(1−g₂e^{−dτ})
- *Evidence:* The §3.3 transcription is faithful. The stable form is the paper's Eq. (17) with d→−d and g₂=1/g, which matches Albrecher et al. (2007). I implemented the spec's j=1,2 pricer. With the same nodes (160/200) it equals heston.price to ≤1.4e-13 for τ∈{0.5,1,10,15} across 3 parameter sets. I also checked it against an independent Lewis (2001) single-integral pricer built on Gatheral's CF of ln(S_T/F) with a u−i/2 contour: max difference ≈6e-9 at τ=0.5 and 10. On τ∈[0.1,15] (300 points, 3 stressing sets) the stable form is monotone with no NaN. The original form gives 99–203 NaNs and up to 22.7 absolute error. Caveat 1: src/dlab/models/heston.py is not a Lewis single-integral pricer, contrary to §1.5, §3.3 and §5. It is already the Gil-Pelaez P₁/P₂ form with this same stable CF. Its P₁ uses cf(u−i)/cf(−i), and expanding d² gives β²+σ²(φ²−iφ) with β=b₁−iρσφ, which is identical to the spec's j=1. So the 'two independent CF paths ≤1e-8' test checks the formula against itself. Caveat 2: when b₁=κ*−ρσ<0, the P₁ integrand has a sharp peak at φ→0 (see additional errors).
- *Correction:* Drop the claim that the existing pricer is a Lewis pricer. For the independent cross-check, use a Lewis u−i/2 single integral, COS, or MC. Add a negative-control test showing the original form fails (NaN or jump) on the τ-continuity grid.

**HP-02** · CAVEAT · §3.5, §9 group 1 · claim `M2`
- *Reviewer concern:* The formula is correct. It holds to 1.1e-8 only near σ=1e-4: the error is 9e-5 at σ=1e-2 (true O(σ²) effect) and 5e-4 / 1.3e-2 at σ=1e-6 / 1e-7 from catastrophic cancellation in (β−d)/σ². A σ-limit branch is needed. The existing test only covers v₀=θ at 5e-4 tolerance.
- *Claim as written:* σ→0: price = BS with v̄τ, v̄=θ*+(v₀−θ*)(1−e^{−κ*τ})/(κ*τ); 'exact unit test … to 1e-8'
- *Evidence:* The formula is correct. For σ=0, v(t)=θ*+(v₀−θ*)e^{−κ*t}, so ∫₀^τ v dt = θ*τ+(v₀−θ*)(1−e^{−κ*τ})/κ*, which gives the stated v̄. The 1e-8 'exact unit test' is not achievable by evaluating the CF at small σ. Test: κ=2, θ=0.04, v₀=0.09, τ=1, r=0.02, K=80–120, existing pricer. With ρ=0 the error is 2.1e-2, 2.1e-4, 2.1e-6, 2.2e-8 at σ=1e-1..1e-4 (O(σ²)), then 1.5e-6, 1.3e-4, 8.3e-3 at σ=1e-5..1e-7 from cancellation in (β−d)/σ². With ρ=−0.7 the error is O(ρσ): 2.9e-4 at σ=1e-4, and the best is 2.5e-5 at σ=1e-5. It never reaches 1e-8. The CF also cannot be evaluated at σ=0 (a/σ² term; heston.price raises for xi≤0).
- *Correction:* Add an explicit σ=0 (or σ<ε) analytic branch that returns BS(v̄τ). Test the small-σ limit as a convergence-rate test (slope ≈1 in σ when ρ≠0, ≈2 when ρ=0) at σ≈1e-2..1e-4 with tolerance ~1e-7, rather than as a 1e-8 absolute identity.

**HP-03** · INCORRECT · §3.5, §9 group 1 · claim `M3`
- *Reviewer concern:* False. With ρ=0, x=−V/2+√V·Z has κ₃=−κ₃(V)/8−(3/2)Var(V)≠0. Numerically skew is −0.009 (σ=0.1) and −0.036 (σ=0.2) at Table 1. The correct exact property is IV-smile symmetry in k=ln(K/F), verified to 5e-15.
- *Claim as written:* ρ=0 ⇒ zero skewness exactly; test 'third cumulant from CF derivatives ≈ 0'
- *Evidence:* With ρ=0, x=ln(S_T/F)=−V/2+√V·Z with V=∫v independent of Z. So κ₃(x)=−κ₃(V)/8−(3/2)Var(V)<0. The CIR integrated variance is Var(V)=σ²θ/κ²[τ−2(1−e^{−κτ})/κ+(1−e^{−2κτ})/(2κ)]=2.101e-6 at Table 1, σ=0.1, so −1.5Var(V)=−3.1517e-6. The CF cumulant (Cauchy-FFT of ln M(s)) is −3.1520e-6. Skewness at ρ=0 is −0.0089 (σ=0.1), −0.0357 (σ=0.2) and −0.142 (σ=0.4, a Fig 3 value). The exact ρ=0 property is that the IV smile is symmetric in k=ln(K/F) (Renault-Touzi 1996). Verified: \|iv(k)−iv(−k)\|=2.9e-14 at σ=0.4.
- *Correction:* Replace with: 'ρ=0 ⇒ implied-vol smile symmetric in k=ln(K/F) (exact); log-return skewness is small but negative, κ₃=−(3/2)Var(V)−κ₃(V)/8.' Test IV symmetry to ~1e-10, not a zero third cumulant. Also qualify 'third cumulant carries factor ρσ' as leading order only.

**HP-04** · CAVEAT · §3.5 · claim `M4`
- *Reviewer concern:* Verified as the slope w.r.t. k=ln(K/F) as τ→0 (uses v₀): −0.4367 vs −0.4375 at τ=0.01. Accuracy degrades at τ=0.25 (−0.390). The convention (log-forward moneyness, IV per unit k) must be stated.
- *Claim as written:* short-maturity ATM implied-vol slope ≈ ρσ/(4√v̄)
- *Evidence:* Gatheral (2006): ∂σ²_BS/∂k\|_{k=0}=(ρσ/(κ'τ))[1−(1−e^{−κ'τ})/(κ'τ)] with κ'=κ−ρσ/2. This tends to ρσ/2 as τ→0, so ∂σ_BS/∂k → ρσ/(4√v₀). Numeric check (κ=2, θ=v₀=0.01, σ=0.25, ρ=−0.7, target −0.4375): slope −0.4367 (τ=0.01), −0.4328 (0.05), −0.3923 (0.25), −0.2323 (1.0). As τ→0, v̄ in the spec's notation equals v₀.
- *Correction:* State the convention: slope of the BS implied vol (not variance) with respect to k=ln(K/F), in the limit τ→0, with v̄→v₀. Use it only as a τ≤0.05 test with ~1% tolerance, or test against Gatheral's finite-τ expression.

**HP-05** · CAVEAT · §4.2, §9 group 3 · claim `M5`
- *Reviewer concern:* These reproduce only with the right interpretation. 7.104%/7.039% is the sd of the 6-month log return (σ√τ), not an annualized vol; annualized it is 10.05%/9.95%. 2.8334/2.8075 is the BS price at the matched vol, while Heston ATM is 2.784/2.797. Feeding 7.10% into BS as an annual vol gives ~$2.0 and fails.
- *Claim as written:* Fig 2 caption: 'matched BS vols 7.10% and 7.04%; ATM option values $2.83 and $2.81' (ρ=−0.5, +0.5)
- *Evidence:* Table 1 CF cumulants: sd(ln S_T) over 6 months is 7.1039% (ρ=−0.5) and 7.0388% (ρ=+0.5), which matches the spec's assignment. Analytically Var=θτ+Var(V)/4−Cov term with Cov=ρσθ/κ[τ−(1−e^{−κτ})/κ]=±4.60e-5. The sd of the simple return S_T/S gives the reverse order (7.016%/7.147%), so the anchor is the log-return sd and it is not annualized (annualized: 10.046%/9.954%). BS ATM at those total sds is 2.8334 and 2.8075. Heston ATM is 2.7841 and 2.7968. Feeding 7.10% into BS as an annual vol gives 2.0027.
- *Correction:* In §4.2 and §9 G3, say that 7.10%/7.04% are sd(ln S_T/S_0) over the 6-month life (annual BS vol = 7.10%/√0.5 ≈ 10.05%), and that $2.83/$2.81 are BS prices at the matched vol, not Heston prices. Assert sd to ±0.005% and BS ATM to ±0.005.

**HP-06** · CONFIRMED-CONCERN · §4.4, §7 U8 · claim `M6`
- *Reviewer concern:* Resolved numerically. sd(ln S_T) is 7.071%/7.073% for σ=0.1/0.2 and the matched-BS ATM is 2.8205, so the anchor is 2.82. Heston ATM is 2.791/2.710.
- *Claim as written:* Fig 4 ATM value printed '12.82' likely OCR artifact; BS vol 7.07%
- *Evidence:* With ρ=0, sd(ln S_T) is 7.0714% (σ=0.1) and 7.0726% (σ=0.2), both 7.07%. Matched-BS ATM is 2.8205 and 2.8210, so 2.82. Heston ATM is 2.7912 and 2.7102. The printed '12.82' is consistent only with the matched-BS value 2.82.
- *Correction:* Lock 2.82 as the matched-BS ATM value (not Heston) once the clean paper copy confirms it. Note that the Heston ATM is about 0.03 and 0.11 lower.

**HP-07** · UNVERIFIABLE · §4.1 · claim `M7`
- *Reviewer concern:* Internally inconsistent: sd≈0.071, so ±0.3 is the raw-return scale (±4.2 sd). Unverified against the paper, and the standardization claim may be wrong.
- *Claim as written:* Fig 1: densities 'normalized to zero mean, unit variance', grid x∈[−0.3,0.3]
- *Evidence:* The paper is not available here. The internal-consistency problem is real: sd(ln S_T)≈0.0707, so x∈[−0.3,0.3] spans ±4.24 sd in raw return units. A unit-variance density plotted on that axis would show only ±0.3 sd. The only consistent reading is 'evaluate on a raw grid, then plot z=(x−μ)/s on ≈[−4.2,4.2]'.
- *Correction:* State which axis is plotted: raw ln-return on [−0.3,0.3], or standardized z on [−4.5,4.5]. Confirm the normalization against the paper's Fig 1 caption before writing shape assertions.

**HP-08** · CAVEAT · §4.2, §3.5 · claim `M8`
- *Reviewer concern:* Computed for ρ=−0.5: min −0.129 at S=95, max +0.098 at S=109. For ρ=+0.5: +0.110 at S=92.5, −0.109 at S=106.5. The ATM gap is −0.05 (1.7%), so the curves are not exact mirrors. Use qualitative tolerances.
- *Claim as written:* Fig 2 peak magnitudes ≈ ±$0.10; crossing near ATM; ATM near-invariance
- *Evidence:* Heston−BS(matched) on S∈[70,140], step 0.5. ρ=−0.5: min −0.1288 at S=95, max +0.0978 at S=109, sign change near S=101.5, ATM gap −0.0494. ρ=+0.5: max +0.1100 at S=92.5, min −0.1086 at S=106.5, sign change near 99.5, ATM gap −0.0107. The two curves are not mirror images. 'ATM near-invariance' gives a 1.7% gap at ρ=−0.5 and a 3.9% gap at σ=0.2 (Fig 4).
- *Correction:* Use qualitative assertions: sign pattern, \|peak\| in [0.08, 0.15], crossing within ±3 of ATM. Do not assert exact antisymmetry or ATM equality.

**HP-09** · CAVEAT · §3.6 · claim `M9`
- *Reviewer concern:* The structure matches CBOE and the existing measures.py:220-221. Differences from CBOE: CBOE uses the strike immediately below F, a zero-bid truncation rule, T in minutes/525,600, and r as BEY from a CMT spline. Discretization error is verified at 8.5e-4 (ΔK=5) down to 8e-6 (ΔK=0.5) on flat BS. On Heston prices MFIV = E^Q[∫v]/τ to 8e-6 on a wide strip, but is biased −4e-3 on an 80-125 strip.
- *Claim as written:* σ²_MF=(2/τ)Σ(ΔK_i/K_i²)e^{rτ}Q(K_i)−(1/τ)(F/K₀−1)², K₀ first strike ≤F
- *Evidence:* The structure matches CBOE and measures.py:220-221. On flat BS (20% vol, τ=0.5, r=3%, F=101.51) with existing code, strikes 20–400: error +8.53e-4 at ΔK=5, +2.10e-4 at 2.5, +3.3e-5 at 1, +8.1e-6 at 0.5 (O(ΔK²)). On the [80,125] strip the error saturates at −1.43e-3. Heston (κ=2, θ=0.04, σ=0.6, ρ=−0.7, v₀=0.06): MFIV−E[∫v]/τ is +8.1e-6 on [10,600], −3.2e-4 on [50,200] and −7.9e-3 on [80,125]. Two spec-level defects. (1) 'K₀ first strike ≤ F' should read largest strike ≤ F; CBOE's wording is 'equal to or otherwise immediately below F'. (2) 'Puts below forward F, calls above' assigns the put at K₀, while CBOE and the existing code average put and call at K₀, which is what the −(F/K₀−1)² correction assumes. Read literally, the error is −6.6e-4 at ΔK=5 versus +8.5e-4, a first-order bias ≈ΔK(F−K₀)/(τK₀²).
- *Correction:* Q(K_i) = put for K_i<K₀, call for K_i>K₀, (put+call)/2 at K₀, with K₀ the largest listed strike ≤ F. ΔK_i=(K_{i+1}−K_{i−1})/2, one-sided at the ends.

**HP-10** · CAVEAT · §3.7 · claim `M10`
- *Reviewer concern:* The algebra and two-sided ordering are correct (bid<ask ⇒ r_borrow>r_lend). The flag is the mixed conventions: τ is ACT/365 for continuous rates but ACT/360 for simple. At 5%, cont/ACT360/BEY differ by up to ~6bp, and up to ~14bp at 2y. Curves (CMT BEY, SOFR ACT/360 compounded) need common-basis conversion. A one-day error in τ (trade vs settlement, AM vs PM settlement) biases a 30d rate by +17bp, the same order as the convenience-yield spread being measured.
- *Claim as written:* r_box=−ln(B/D)/τ; r_simple=(D/B−1)(360/days); lend from offer, borrow from bid
- *Evidence:* Box payoff: (S−K₁)⁺−(S−K₂)⁺−(K₁−S)⁺+(K₂−S)⁺ ≡ K₂−K₁ (checked on a grid). Bid 19.50 and ask 19.52 with D=20, τ=0.5 give borrow 5.064% > lend 4.859%, which is correct. Convention gaps at a 5% continuous rate: ACT/360 simple vs continuous is −5.8bp (30d), +5.7bp (1y), +18.7bp (2y). BEY vs continuous is +6.3bp. ACT/360 vs BEY is −12.1bp (30d) and +12.3bp (2y). So the extractor's '~6bp / ~14bp at 2y' understates it slightly. A one-day τ error on a 30d rate is +17.2bp (confirmed).
- *Correction:* Convert every curve and box rate to continuous ACT/365 (or one declared basis) before computing Δ(τ). Define τ from the settlement date to the SPX AM/PM settlement time, with its source recorded.

**HP-11** · INCORRECT · §6 A2, §7 proposed 1 · claim `M11`
- *Reviewer concern:* Inadequate for short-dated, low-variance options: the integrand decays ~exp(−vτφ²/2). With the existing 160/200, the error vs BS is 7.4e-2 at τ=1d, v=0.01 and 3.4e-3 at τ=1w. The adaptive tail check is mandatory, not optional.
- *Claim as written:* Gauss-Legendre N=128, φ_max≈200 as defaults
- *Evidence:* Using a composite reference (U=20000, converged to 1e-12), the error of GL(128, φ_max=200) at κ=2, ρ=−0.7: with v=0.01, σ=0.3 it is 9.0e-2 (1d), 3.7e-3 (7d), 5.4e-4 (30d), 1.9e-4 (91d). With v=0.04, σ=1.0 it is 2.2e-4 (30d) and 3.1e-5 (91d). For large φ the Heston CF decays only exponentially, \|f\|≈exp(−φ(v₀+κθτ)√(1−ρ²)/σ), not like exp(−vτφ²/2). Example: \|cf(200)\|=1.3e-3 at 91d, v=0.01, σ=0.3. Uniform nodes also under-resolve the φ→0 peak when κ−ρσ<0: error 0.128 at κ=0.5, σ=1, ρ=0.9, τ=10. Under-converged quadrature also produced spurious negative ∂C/∂v₀ (−1.6e-4), which disappears with converged quadrature.
- *Correction:* Choose φ_max adaptively, e.g. φ_max ≥ max(c₁/√(v̄τ), c₂·σ/((v₀+κθτ)√(1−ρ²))) with c≈30 (from log\|f\|<−30). Use composite or geometrically graded panels near 0, and make the head and tail checks mandatory, raising an error or flag when not met.

**HP-12** · CAVEAT · §3.5 · claim `M12`
- *Reviewer concern:* Approximately verified: excess kurtosis 0.2515 at σ=0.1 and 1.0137 at σ=0.2 (ratio 4.03).
- *Claim as written:* Excess kurtosis scales with var(integrated variance) ∝ σ²
- *Evidence:* For ρ=0, κ₄(x)=3Var(V)+1.5κ₃(V)+μ₄(V)/16−3Var(V)²/16, so the leading excess kurtosis is 3Var(V)/(E V)²: 0.2521 (σ=0.1), 1.0085 (σ=0.2). Var(V) ∝ σ² exactly when E v_s does not depend on σ. CF cumulants give excess kurtosis 0.2522, 1.0096, 4.0505 for σ=0.1, 0.2, 0.4 (ratios 4.003, 4.012). The extractor's 0.2515 and 1.0137 are slightly off but the conclusion holds.
- *Correction:* Say 'to leading order in σ: excess kurtosis ≈ 3Var(∫v)/(E∫v)² ∝ σ²'.

**HP-13** · CAVEAT · §3.8, §5 · claim `M13`
- *Reviewer concern:* Only holds with q=0. With carry it is e^{−qτ}P₁, as the existing heston.py:116 implements.
- *Claim as written:* analytic delta ∂C/∂S = P₁
- *Evidence:* C is homogeneous of degree 1 in (S,K) and P_j depend on S/K only, so by Euler ∂C/∂S=P₁ when q=0. Numeric check (κ=1.5, θ=0.04, σ=0.6, ρ=−0.7, v₀=0.05, τ=1, K=90/100/110). q=0: FD [0.851146, 0.714020, 0.472605] equals P₁. q=0.02: FD [0.815751, 0.661104, 0.398834] equals e^{−qτ}P₁, while raw P₁ is [0.832230, 0.674459, 0.406891].
- *Correction:* Delta = e^{−qτ}P₁ (call) and e^{−qτ}(P₁−1) (put), as heston.py:116 already implements.

**HP-14** · CAVEAT · §6 A6, §8 Phase 2 acceptance · claim `M14`
- *Reviewer concern:* Tautological (telescoping), so it tests nothing. The real risk is mislabeling: all implied-vol moves enter through recalibrated v₀ etc., so they count as 'calibration-moved'.
- *Claim as written:* A6: components 'sum exactly to ΔG_total'
- *Evidence:* [G(m₁,θ₀)−G(m₀,θ₀)]+[G(m₁,θ₁)−G(m₁,θ₀)] telescopes to G(m₁,θ₁)−G(m₀,θ₀) for any G, so the 'sum exactly' acceptance test cannot fail. The substantive issue: if 'mkt' means only (S, r, q, τ), every implied-vol move reaches G through the recalibrated (v₀, θ*, ρ, σ, κ*) and is labelled 'calibration-moved'.
- *Correction:* Replace the sum test with tests that can fail. Examples: zero calibration component when params are unchanged; zero market component on a pure-recalibration day; reporting of the order-reversal gap. Define calibration-moved against a surface-sticky benchmark, e.g. the minimum-norm parameter change that refits the new surface, or report a 'surface-moved' bucket separately.

**HP-15** · UNVERIFIABLE · §1.2, §2.2, §3.7 · claim `M15`
- *Reviewer concern:* Cited from memory and unverified. Magnitudes must not be used as test targets.
- *Claim as written:* Box rates persistently above Treasury yields (van Binsbergen-Diamond-Grotteria); widening with τ
- *Evidence:* van Binsbergen, Diamond & Grotteria (JFE 2022, 'Risk-free interest rates') is cited from memory. The qualitative finding, box rates above maturity-matched Treasuries (convenience yield of tens of bp), matches my recollection. Magnitudes and the 'widening with τ' term pattern cannot be checked offline. The expected sign versus OIS/SOFR is not established by that paper.
- *Correction:* Keep as report labels or hypotheses only. Do not use magnitudes or the sign versus OIS/SOFR as test targets.

**HP-16** · ADDITIONAL (H) · §1.5, §3.3, §5 (models/heston.py note), §8 Phase 1, §9 Group 2
- *Issue:* The spec says the existing pricer is a Lewis-style single integral. src/dlab/models/heston.py is actually the Gil-Pelaez P₁/P₂ two-integral form with the same Albrecher stable CF, and P₁ via cf(u−i)/cf(−i) is algebraically the spec's j=1. The planned 'paper-form P₁/P₂ pricer' therefore duplicates existing code, and the 'two independent CF paths ≤1e-8' acceptance test agrees by construction (6e-14).
- *Correction:* Rewrite the inventory facts. Make the independent path a Lewis u−i/2 single integral (agrees to ~6e-9), COS, or MC, and keep the original paper form only as a negative control.

**HP-17** · ADDITIONAL (M) · §3.4 'integrand is smooth and decays rapidly'; §6 A2; §9 Group 1 monotonicity
- *Issue:* The Heston CF tail is exponential, not Gaussian: \|f\|~exp(−φ(v₀+κθτ)√(1−ρ²)/σ). With the proposed fixed GL(128, 200), errors reach 5e-4 at 30d and 2e-4 at 91d for v=0.01, σ=0.3. Under-converged quadrature also produced spurious ∂C/∂v₀<0 (−1.6e-4 at τ=0.1, σ=1.5, ρ=±0.95), which would fail the §9 monotonicity test. With converged quadrature, monotonicity in v₀ and θ* holds.
- *Correction:* Use adaptive φ_max (see M11) and a convergence check. Run monotonicity and continuity tests only with converged quadrature.

**HP-18** · ADDITIONAL (M) · §3.3/§6 A1 (j=1 when b₁=κ*−ρσ<0)
- *Issue:* For ρ>0 with σ>κ*/ρ (FX, commodity, some single names), the P₁ integrand peaks sharply near φ=0 (≈5.9 at φ→0, half-width ~0.02 at τ=10). Uniform GL on (0,200] misses the peak: errors 0.128 (κ=0.5, σ=1, ρ=0.9, τ=10y) and 0.094 (κ=0.3, ρ=0.6). Lord-Kahl continuity of the stable form for shifted arguments is stated for κ−ρσ(1+α)>0; this regime falls outside it.
- *Correction:* Use graded or geometric panels near φ=0, or price via the Lewis u−i/2 contour, which needs only κ−ρσ/2>0. Flag κ*−ρσ<0 in diagnostics and add this regime to the τ=10y lattice.

**HP-19** · ADDITIONAL (M) · §3.6 Q(K_i) selection and K₀ definition
- *Issue:* 'K₀ the first strike ≤ F' is ambiguous: it should be the largest strike ≤ F. 'Puts below forward F, calls above' assigns the put at K₀, but the −(F/K₀−1)² correction assumes the put/call average at K₀ (CBOE, and the existing measures.py). Read literally, the rule biases σ² by ≈−ΔK(F−K₀)/(τK₀²). Example: −6.6e-4 instead of +8.5e-4 at ΔK=5, τ=0.5, which makes the error first-order.
- *Correction:* Use puts for K<K₀, calls for K>K₀, the average at K₀, and K₀ = max{K_i ≤ F}.

**HP-20** · ADDITIONAL (M) · §9 Group 4 MFIV convergence test
- *Issue:* 'Tolerance shrinks as strike grid refines' holds only if the strike range also widens. On an 80–125 strip the error saturates at −1.43e-3 (flat 20% BS) and −7.9e-3 (Heston) whatever ΔK is.
- *Correction:* Test discretization (fixed wide range, ΔK→0, expect O(ΔK²)) and truncation (fixed small ΔK, range→∞) separately.

**HP-21** · ADDITIONAL (M) · §6 A7 / §5 PForecastProvider
- *Issue:* VRP(τ) calls expected_realized_variance(asof, τ) with τ in years, but the protocol takes horizon_days:int. Annualization basis is also unspecified: MFIV is per ACT/365 year (or CBOE minutes/525,600) while GARCH RV is often per 252 trading days. A basis mismatch scales variance by about 365/252.
- *Correction:* Pass calendar days and require the provider to return total expected variance over the horizon. Annualize both legs with the same τ before differencing.

**HP-22** · ADDITIONAL (L) · §9 Group 1 little-trap continuity criterion
- *Issue:* 'No jumps > numerical tolerance between adjacent τ grid points' is ill-posed. Smooth prices legitimately move 0.26–0.66 between adjacent points on a 300-point [0.1,15] grid for stressing parameters. The test also passes trivially for the existing CF.
- *Correction:* Bound second differences (or the deviation from C_τΔτ), or compare against an independent reference. Assert that the original form fails on the same grid.

**HP-23** · ADDITIONAL (L) · §9 Group 1 put-call parity to 1e-10
- *Issue:* A2 computes puts via parity, so the parity test is vacuous.
- *Correction:* Check puts against MC or an independent put integral, or drop the test.

**HP-24** · ADDITIONAL (L) · §3.5 σ→0; §4.3 'σ=0 exactly normal'; §6 A1 'CF moments at σ=0'
- *Issue:* The CF contains a/σ² and (β−d)/σ², and heston.price rejects xi≤0, so σ=0 cannot be evaluated and small σ suffers cancellation. Figure 3's σ=0 curve and the A1 validation need a closed-form Gaussian or BS branch.
- *Correction:* Implement a σ=0 branch: x~N(ln F−v̄τ/2, v̄τ).

**HP-25** · ADDITIONAL (L) · §4.3 'σ fattens both tails symmetrically'
- *Issue:* Not exact: at ρ=0, σ=0.4 the log-return skewness is −0.142. Symmetry holds only for the IV smile in k=ln(K/F).
- *Correction:* Assert IV symmetry in k, not density symmetry in x.

**HP-26** · ADDITIONAL (L) · §3.1 spot dynamics
- *Issue:* The equation is labelled 'risk-neutral unless stated' but uses drift μ; under Q the drift is r−q.
- *Correction:* Write dS=(r−q)S dt+√v S dz₁ under Q.

**HP-27** · ADDITIONAL (L) · §7 Unresolved #3 (carry/q)
- *Issue:* This is stale. The existing heston.py already implements the continuous-yield extension (CF drift iu(r−q)τ, call=S e^{−qτ}P₁−K e^{−rτ}P₂), and FD delta matches e^{−qτ}P₁ to ~1e-8.
- *Correction:* Mark it resolved for the continuous-yield case. Leave only the discrete-dividend or forward-based question open.

**HP-28** · ADDITIONAL (L) · §3.8 / A5 vega units
- *Issue:* Four-way vega ∂V/∂v₀ is per unit variance, while the existing GreekVector.vega is ∂V/∂√v₀. Reports risk mixing the two units.
- *Correction:* Label each sensitivity with its unit (per variance or per vol) in GreekVector extras.

**HP-29** · ADDITIONAL (L) · §6 A8 QC 'reject ... ≥ D prices'
- *Issue:* Rejecting B≥D rules out non-positive implied rates, which are valid in negative or zero-rate regimes.
- *Correction:* Flag B≥D instead of rejecting it, unless the currency or regime is configured as positive-rate.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| dlab reported v0.2.0 | false | pyproject.toml version 0.1.0; src/dlab/__init__.py:12 __version__='0.1.0' |
| 43 passing tests | partly | 43 tests (42 functions + one 2-case parametrize; 36 Phase-1 + 7 measures), but 4 fail on numpy 1.26 because measures.py:92,93,158 use np.trapezoid |
| Heston CF pricer uses a Lewis-style single integral with a trap-free CF | partly | Trap-free CF true (heston.py:44-55). It is a Gil-Pelaez P1/P2 (heston.py:58-72), not Lewis. DESIGN.md:43 says Lewis, so docs and code disagree. |
| heston.py needs ADD: analytic delta=P1, CF-node caching across strikes | false | Both already exist: heston.py:116 (delta=e^{-qτ}P1) and heston.py:63-64 (cached CF). CF moment utilities are genuinely missing. |
| measures/ is an existing package to extend with mfiv.py/vrp.py | false | single module src/dlab/measures.py |
| calibration/least_squares.py EXISTS (harness) | false | No src/dlab/calibration/ directory. DESIGN.md:3 defers calibration to Phase 2. |
| Repo already encodes Heston CF vs MC within 3·SE | partly | test_models_and_statarb.py:155-162 uses 4·SE + 0.05 absolute slack |
| Existing pricer Greeks follow the relative-bump principle | partly | Spot bump is relative (heston.py:117). Parameter bumps are absolute hp=1e-4 with asymmetric clamps (heston.py:136-143). |
| #%% sandbox scripts live in a git-ignored sandbox/ folder | false | .gitignore has no sandbox/ entry; no sandbox/ directory |
| Companion docs heston_1993_reference.md, p_vs_q_measures_reference.md, quant_finance_paper_reference.md exist in repo | false | Renamed to docs/papers/1993-heston-closed-form-stochastic-volatility.md and docs/p-vs-q-measures.md. quant_finance_paper_reference.md was retired and merged into Heston review §1.5b (CHANGELOG.md mapping). |
| CF cached per (maturity, parameter set) | partly | Cached across the strike vector within one call only; no memoization across calls |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- The §1.5/§5 premise that the existing pricer is Lewis single-integral is false. Existing code is P1/P2 with a stable CF, so the 'paper-form P₁/P₂ cross-validation path' duplicates it (agreement 4e-14 verified) and is not independent.
- §5 marks calibration/least_squares.py and measures/ (package) as EXISTS. Neither exists, and converting measures.py into a package contradicts §7 C9 'no restructuring without sign-off'.
- §5 heston.py 'ADD analytic delta, CF-node caching': both already exist.
- §3.2 call price S·P₁−Ke^{−rτ}P₂ and delta=P₁ assume q=0, yet the put parity in the same section includes e^{−qτ}. §7 U3 treats q as unresolved although existing code already implements a continuous-q CF.
- §3.1 is titled 'risk-neutral unless stated' but writes drift μ.
- §3.5/§9 claim ρ=0 ⇒ exactly zero skewness, which is false. The true property is a symmetric IV smile in ln(K/F).
- §4.1 asks for unit-variance standardization but uses an x-grid [−0.3,0.3] in raw-return units.
- §4.2/§9 call 7.10%/7.04% 'matched BS vols'. They are σ√τ, not annualized, and the ATM anchors are matched-BS prices, not Heston prices.
- §6 A5 claims relative bumps but lists absolute ones (Δρ, Δσ, Δκ* = 1e-3; Δv₀ '1e-4 absolute floor 1e-6').
- §6 A2 default N=128 vs existing N=160. φ_max=200 fails short-dated, conflicting with the ≤1e-8 two-path acceptance at short τ.
- §8 Phase 1 'no regression in existing 43-test suite': the baseline is not green (4 numpy-compat failures).
- §9 claims the repo encodes MC within 3·SE for Heston, but the existing Heston test is 4·SE+0.05.
- §3.7 mixes τ ACT/365 (continuous) with days/360 (simple) without a defined conversion. Treasury CMT is BEY, which is not addressed.
- §5 PForecastProvider horizon_days:int vs VRP τ in years: no day-basis mapping.
- §5 measure tag vocabulary {Q_implied,P_forecast,traded} conflicts with existing measures.py labels ('Q','P', free-text provenance).
- §5 HestonParams uses 'sigma' for vol-of-vol while existing heston.price uses 'xi'. 'sigma' collides semantically with Market.sigma (BS vol), and 'theta' collides with Greek theta.
- Existing heston.price is vectorized over K only (S, T, r, q cast to float at heston.py:97), conflicting with the DESIGN 'vectorized by default' principle needed for Fig 2 spot grids and the exposure pipeline.
- DiscountCurve placement: rates/curves.py here vs core/curves.py in SPEC_MERTON_1973.
- MFIV ownership: this spec's measures/mfiv.py vs SPEC_variance_swaps fair_strike.py both 'wrap/reconcile' measures.py. One code path is needed.
- Spec cites old companion filenames (heston_1993_reference.md, p_vs_q_measures_reference.md, quant_finance_paper_reference.md) that were renamed or retired. CHANGELOG has no entry for the measures.py commit (70101d3).
- Existing Greek bumps (heston.py:130-143) clamp one side but divide by 2h, giving wrong values at the spec's calibration bounds (drho at ρ=0.999 is 0.36 vs 0.72).

## VS — Variance Swaps

Spec: `specs/SPEC_variance_swaps.md` · Plan phase(s): P5

### Verified corrections

**VS-01** · CAVEAT · §3.1, §9 · claim `VS3`
- *Reviewer concern:* Formula is standard (no mean, divisor N_exp). Additivity holds only if each sub-period is annualized by its own count n_k. With a fixed N_exp the sub-period values are partial sums, not averages. Proposed golden: [100,101,99,100] → 504.04 var pts (22.45 vol).
- *Claim as written:* σ²_R = 10⁴·(A/N_exp)·Σ[ln(S_i/S_{i−1})]²; additivity: variance over [0,T] = observation-weighted average of sub-period variances
- *Evidence:* The formula in §3.1 is standard (no mean, divisor N_exp). Golden: [100,101,99,100] with A=252, N_exp=3 gives 504.0378 var pts = 22.4508 vol, which reproduces. Additivity on 30 random returns split 12/18: when each sub-period is annualized with A/n_k, the weighted average Σ(n_k/N)σ²_k = 173.6709, equal to the total 173.6709. When both sub-periods use A/N_exp, the values are partial sums: they add to 173.67, but their 'observation-weighted average' is 96.20.
- *Correction:* State the identity as σ²_{[0,T]} = Σ_k (n_k/N)·σ²_k with σ²_k = 10⁴(A/n_k)Σ_{i∈k} r_i². Equivalently, partial sums computed with the common divisor N_exp add up (they are not averaged).

**VS-02** · CAVEAT · §3.3 · claim `VS4`
- *Reviewer concern:* Correct (Demeterfi with S* = F, so the ln/forward terms cancel), but P and C are present-value prices, not 'undiscounted-strike'. It equals E^Q[continuous QV] only without jumps. It carries a 1e4 factor while §3.4 does not.
- *Claim as written:* K²_var,fair = 10⁴·(2e^{rT}/T)·[∫₀^{F₀}P(K)/K² dK + ∫_{F₀}^∞ C(K)/K² dK], 'P, C undiscounted-strike European put/call prices'
- *Evidence:* Demeterfi et al. with cut-off S* = F₀: the rT − (S₀e^{rT}/S* − 1) − ln(S*/S₀) terms (with q: (r−q)T − 0 − (r−q)T) cancel to 0, which leaves (2e^{rT}/T)[∫P/K² + ∫C/K²]. Numerically, BS σ=0.2, T=0.5, r=0.05, q=0.02 on a fine wide grid (K from 1 to 1000, ΔK = 0.1) gives 0.040000. P and C are ordinary present-value (discounted) prices, and e^{rT} carries them forward. Calling them 'undiscounted-strike' invites double-undiscounting. The result equals E^Q[continuous QV] only for continuous paths. §3.3 carries 10⁴ (var pts) while §3.4 and measures.py return decimal variance per year.
- *Correction:* Replace 'undiscounted-strike' with 'present-value (market) prices; e^{rT} forward-values them'. Label §3.3 output as var pts and §3.4/measures output as decimal. Note that the target is continuous QV, not the discrete Σr² the swap pays.

**VS-03** · CAVEAT · §3.4 · claim `VS5`
- *Reviewer concern:* Matches CBOE and measures.py:213-221 exactly. 'Half-distance' should read (K_{i+1}−K_{i−1})/2 with the full gap at the wings. The ATM term approximates the exact −(2/T)[x−ln(1+x)] to 2nd order. Numerically (BS σ=.2, T=.5): ΔK=.5 on [20,400) → 0.040008; ΔK=5 on [50,200) → 0.040853 (biased HIGH); [85,116) → 0.035017 (LOW). So convergence is not monotone, and the measures docstring 'finite strip biases LOW' is truncation-only. The CBOE filters, parity-implied F, minute-based T and 30-day interpolation are absent.
- *Claim as written:* σ²_strip = (2/T)Σ(ΔK_i/K_i²)e^{rT}Q(K_i) − (1/T)(F/K0 − 1)², K0 = first strike ≤ F, ΔK_i = half-distance between adjacent strikes (one-sided at wings)
- *Evidence:* §3.4 matches the CBOE formula and measures.py:211-221: K0 = largest K ≤ F, dK[1:-1] = (K[i+1]−K[i−1])/2, full one-sided gap at the ends. Expanding ln(1+x) = x − x²/2 gives −(2/T)[x−ln(1+x)] ≈ −(1/T)x², so the ATM term is the second-order approximation. Reproduced with BS σ=.2, T=.5, S=100, r=.05, q=.02: [20,400) ΔK=.5 → 0.040008; [50,200) ΔK=5 → 0.040853 (HIGH); [85,116) ΔK=1 → 0.035021 (analyst quoted 0.035017, and the parameters were unstated; with r=q=0 it is 0.035251). On [50,200) the discretization bias goes ΔK = 5/2.5/1/0.5 → +8.5e-4/+2.0e-4/+3.3e-5/+8e-6, i.e. O(ΔK²) and upward. Convergence is therefore non-monotone, and the measures docstring 'finite strip biases LOW' describes truncation only.
- *Correction:* Write ΔK_i = (K_{i+1} − K_{i−1})/2, with the full gap to the neighbour at the two end strikes. State that Q(K0) is the call/put average. Make the §9 convergence test tolerance two-sided.

**VS-04** · CAVEAT · §3.6 · claim `VS6`
- *Reviewer concern:* Correct (Demeterfi/Bossu) only if σ²_{0,t} is annualized over the n_t elapsed obs (A/n_t). Using §3.1's A/N_exp double-weights it. K²_{t,T} from a calendar-T strip must match the A/(N_exp−n_t) basis: 21/252 vs 30/365 is a 1.39% mismatch. Check: N_var=2500, half at 25, remaining 18, K=20, r=0 → 186,250.
- *Claim as written:* V_t = N_var·e^{−r(T−t)}·[(n_t/N_exp)·σ²_{0,t} + ((N_exp−n_t)/N_exp)·K²_{t,T} − K²_var]
- *Evidence:* The standard seasoned-swap MTM (Demeterfi/Bossu) holds when σ²_{0,t} = 10⁴(A/n_t)Σ_{i≤n_t} r². §3.6 does not define σ²_{0,t}, and §3.1's A/N_exp form would double-weight it. Check: N_var=2500, 0.5·625 + 0.5·324 − 400 = 74.5, giving 186,250, which reproduces. Basis mismatch: (21/252)/(30/365) − 1 = +1.389% (or −1.370% the other way). The two endpoint limits hold: n_t = 0 gives N_var·DF·(K²_{0,T} − K²); n_t = N_exp gives the payoff.
- *Correction:* Define σ²_{0,t} = 10⁴(A/n_t)Σ_{i=1}^{n_t} r_i² explicitly. Convert the strip to the realized basis: K²_{t,T}(realized basis) = σ²_strip·τ_cal·A/(N_exp − n_t).

**VS-05** · INCORRECT · §3.6, §6.4, §9 · claim `VS7`
- *Reviewer concern:* Internally inconsistent: the discount factor makes inception vega N_vega·e^{−rT} (r=5%, T=1 gives 95,123 vs 100,000). Exact only at r=0 or with undiscounted vega. A finite '+1 vol pt' bump gives N_var(2σ+1), not 2σN_var. Repo raw vega per unit decimal σ = 100× this.
- *Claim as written:* swap vega = 2σ·N_var·(remaining-weight)·discount; at inception (n_t=0, σ=K_var) swap vega = N_vega exactly
- *Evidence:* From the spec's own V_t: ∂V/∂K_{t,T} = 2K_{t,T}·N_var·((N_exp−n_t)/N_exp)·e^{−r(T−t)}. At inception this is N_vega·e^{−rT}. With N_var=2500, K=20, r=5%, T=1 it is 95,122.94, not 100,000. A finite +1 vol-pt bump gives N_var(2σ+1) = 102,500 at r=0, so the test must use the analytic derivative or a central difference. Per unit of decimal σ the vega is 100× larger.
- *Correction:* Write the identity as: inception swap vega = N_vega·e^{−rT}, which equals N_vega only at r=0 or for undiscounted (forward) vega. Alternatively, define the identity on undiscounted vega. Test with an analytic or central-difference derivative.

**VS-06** · CAVEAT · §1.2, §3.5, §6.5 · claim `VS8`
- *Reviewer concern:* Verified by simulation (r=q=0, ATM, T=.25, 252 steps): 25/20 → 0.9939 vs 0.9950; 15/20 → −0.9943 vs −0.9938. With r,q≠0 the ledger needs financing/carry terms and discounting. Γ is at σ_imp along P paths, so the mean depends on drift μ, which the spec omits.
- *Claim as written:* dΠ ≈ ½·Γ·S²·[(dS/S)² − σ²_imp·dt]; mean P&L ≈ ½E[∫ΓS²]·(σ²_real − σ²_imp)
- *Evidence:* BS PDE: dV − ΔdS − r(V−ΔS)dt − qΔS dt = ½ΓS²[(dS/S)² − σ_imp²dt] + o(dt). This is valid when the ledger includes financing and dividend carry. My MC (S=K=100, T=.25, 252 steps, 40k paths, σ_imp=.2) gives mean P&L vs mean ½ΣΓS²(σ_r²−σ_i²)dt of: σ_r=.25, μ=0 → 0.9952±0.0025 vs 0.9967; σ_r=.15 → −0.9977±0.0018 vs −0.9964. With drift: μ=+0.3 → 0.958 vs 0.956; μ=−0.3 → 0.922 vs 0.918. The mean depends on μ through E[ΓS²]. With r=.05, q=.02 and carry booked: 0.9970 vs 0.9984.
- *Correction:* §6.5 must specify the P-drift μ (or set μ = r−q). Book financing and dividend carry. Compound or discount the gamma-theory accumulator consistently with the P&L ledger.

**VS-07** · CAVEAT · §3.5, §6.5, §9 · claim `VS9`
- *Reviewer concern:* Identity correct (Itô, left-point S_t, r=q=0). Its error vs the swap's discrete Σln² is O(Δt): rms 8.6e-4 → 4.1e-6 for n = 12 → 2520. It is √Δt only vs continuous σ². Pin down which target the test uses.
- *Claim as written:* (2/T)·[Σ_t ΔS_t/S_t − ln(S_T/S_0)] → realized variance as Δt→0; replication error → 0 at ~√Δt
- *Evidence:* Itô: d ln S = dS/S − ½σ²dt, so (2/T)[∫dS/S − ln(S_T/S_0)] = (1/T)∫σ²dt. In discrete form, 2(R−ln(1+R)) = x² + x³/3 + … with x = ln(1+R). My MC (σ=.2, T=1) gives rms error vs the discrete Σx²/T of 8.51e-4, 2.01e-4, 4.09e-5, 4.09e-6 for n = 12, 52, 252, 2520, i.e. O(Δt). Error vs σ² is 1.63e-2 → 1.13e-3, i.e. O(√Δt), and it is identical to the discrete-RV sampling error. The identity needs r=q=0; otherwise forward/financing terms appear. The log-contract leg must be scaled by 2/T.
- *Correction:* §9: replication error vs the swap's discrete realized variance → 0 at O(Δt); vs continuous σ² at O(√Δt), driven by sampling noise. Say which target the test uses.

**VS-08** · CAVEAT · §3.7 · claim `VS10`
- *Reviewer concern:* Algebra and units correct (Brockhaus-Long). Heston MC (κ=2, θ=v0=.04, T=1): ξ=.4 gives 19.06 vs 19.18; ξ=.8 gives 16.32 vs 17.55; ξ=1.2 gives 11.63 vs 15.94 vol pts. It always understates K_vol and is unusable at high vol-of-vol. Var must be under Q. It needs integrated-variance output from the Heston sim, or the closed-form CIR moments.
- *Claim as written:* E[√X] ≈ √E[X] − Var(X)/(8·E[X]^{3/2}) ⇒ K_vol ≈ K_var − Var(σ²_R)/(8·K_var³)
- *Evidence:* Taylor: √X ≈ √m + (X−m)/(2√m) − (X−m)²/(8m^{3/2}). With m = K² var pts the correction is Var/(8K³) in vol pts, so the units are correct. Exact continuous-monitoring Heston (κ=2, θ=v0=.04, T=1) via the CIR Laplace transform, E√X = (1/2√π)∫(1−E e^{−sX})s^{−3/2}ds, and the exact Var: ξ=.1 → 19.941 vs Taylor 19.941; ξ=.4 → 19.162 vs 19.048; ξ=.8 → 17.508 vs 16.192; ξ=1.2 → 15.891 vs 11.433. Euler MC (1000 steps, 100k paths) agrees: 19.17, 17.52, 15.94. The approximation always overstates the convexity adjustment, so K_vol is too low, and it is unusable once sd(X)/E[X] ≳ 0.5.
- *Correction:* Label it valid only for small vol-of-vol. Compute Var(σ²_R) under Q, including the discrete-sampling term. Prefer the exact CIR Laplace-transform E[√X] as the Phase-3 benchmark.

**VS-09** · CAVEAT · §3.8, Phase 3 · claim `VS11`
- *Reviewer concern:* Verified: bias = λ[2(m−1−μ_j) − μ_j² − δ²] = 2λE[e^Y−1−Y−Y²/2]. λ=.5, μ_j=−.05, δ=.15 → −0.000509 (strip LOW, numerical 0.051993 vs E[QV] 0.0525); positive μ_j → strip HIGH. Can be tested analytically now with merton.price + MFIV.
- *Claim as written:* Jumps bias strip vs true expected realized variance: 'third-order in jump size, sign depends on direction'
- *Evidence:* Log contract under Merton (r=q=0): strip = σ² + 2λ(m−1−μ_j), and E[QV]/T = σ² + λ(μ_j²+δ²). Bias = 2λE[e^Y−1−Y−Y²/2]. Checked with merton.price + measures MFIV (K from 2 to 600, ΔK = .05, T=.5): λ=.5, μ_j=−.05, δ=.15 → strip 0.051991 = analytic, E[QV] 0.0525, bias −0.000509 (third-order estimate λE[Y³]/3 = −0.000583). μ_j=+.05 → +0.000665. With μ_j=0, δ=.15 (symmetric jumps) the bias is +0.000064, i.e. the strip is HIGH even though E[Y³]=0, a fourth-order term.
- *Correction:* State: bias = 2λE[e^Y − 1 − Y − Y²/2] ≈ λE[Y³]/3 + λE[Y⁴]/12. The leading sign follows the third moment of the log jump. Symmetric jumps bias the strip HIGH at fourth order.

**VS-10** · CAVEAT · §1.2 · claim `VS12`
- *Reviewer concern:* In flat-vol BS, K_var = ATM IV exactly. The excess needs smile curvature (vol-of-vol) or skew. Heston ρ=0, ξ=.8: √MFIV=.2000 vs ATM IV .1748 (≈ MC K_vol 17.55). Plausible, but a heuristic framing.
- *Claim as written:* Convexity is 'one reason fair variance strikes sit above ATM implied vol (along with skew loading from 1/K² put-wing weights)'
- *Evidence:* In flat-vol BS, √strip = σ = ATM IV, so there is no gap. Heston ρ=0, ξ=.8, T=1: √MFIV = 0.2000 on K∈[20,400) or [10,600). ATM IV = 0.1748, close to the exact K_vol of 0.1751 (Carr-Lee: with zero correlation, ATM IV ≈ the vol-swap strike). So the K_var − ATM IV gap is essentially the vol-of-vol convexity gap. The statement holds only when vol is stochastic; skew adds a second contribution. (Note: K below 20 with parity-synthesized puts blows up the MFIV to 0.488 because of CF noise times 1/K²; this is a data-quality hazard.)
- *Correction:* Rephrase: 'with stochastic vol, the convexity of variance in vol (Jensen) puts K_var above the vol-swap strike, which with no skew ≈ ATM IV; skew adds further put-wing loading. With flat vol K_var = ATM IV.'

**VS-11** · CAVEAT · §3.3, Fig 2 · claim `VS13`
- *Reviewer concern:* Loose: BS ΓS² is homogeneous of degree 1 in (S,K); the second K comes from the dK measure. What is flat is the portfolio's total dollar gamma vs S, not per-strike dollar gamma (Fig 2 wording).
- *Claim as written:* 'Why 1/K²: vanilla dollar gamma scales like K², weights ∝ 1/K² flatten it'
- *Evidence:* BS ΓS² = Sφ(d1)/(σ√T) is homogeneous of degree 1 in (S,K). Per-strike ATM dollar gamma at S = 50/100/200 is 140.7/281.4/562.8, which scales ∝ K, not K². With w(K) = 1/K² the portfolio Σ(ΓS²/K²)dK = 1.000000 at all three S. The second power of K comes from the dK measure scaling with S. The conclusion (1/K² weights) is right; the justification is loose. Fig. 2's 'per-strike dollar gamma showing flatness' is wrong, because only the aggregate is flat.
- *Correction:* Write 'ΓS² of a strike-K option is K·g(S/K); with strikes densely spaced, constancy of ∫w(K)ΓS² dK in S requires w ∝ 1/K²'. In Fig. 2, overlay the aggregate dollar gamma vs S.

**VS-12** · ADDITIONAL (H) · §3.3/§3.4/§3.6 vs §3.0-§3.1 (annualization basis)
- *Issue:* The strip annualizes by the option tenor T (calendar/ACT365; CBOE uses minutes/525,600). Realized variance annualizes by A/N_exp in trading days. These bases are never reconciled. The V_0 = 0 identity, the MTM, and the VRP (strip minus realized) compare quantities on different bases, a 1-2% error (21/252 vs 30/365 → 1.39%).
- *Correction:* Add a conversion: K²_var (realized basis, var pts) = 10⁴·σ²_strip·T_cal·A/N_exp, assuming variance accrues per trading day. Document the weekend/holiday variance assumption, and test it with asymmetric T_cal vs N_exp/A.

**VS-13** · ADDITIONAL (M) · §3.3 vs §3.4 vs dlab.measures (units)
- *Issue:* §3.3 multiplies by 10⁴ (var pts). §3.4 and measures.model_free_implied_variance return decimal annualized variance (the key is 'implied_variance', measure Q, with T exactly as passed). The §7 'unresolved' item can be closed from source: the output is decimal variance per unit of T, not var pts.
- *Correction:* Put the explicit factor in one adapter (×10⁴) inside fair_strike.py and tag the dataclass field units. Record in §7 that measures returns decimal variance per T-year.

**VS-14** · ADDITIONAL (M) · §3.4 / §9 / measures.py docstring line 187 & 231
- *Issue:* The claim 'finite strip biases LOW' holds only for wing truncation. Coarse strike spacing biases the estimator HIGH at O(ΔK²): +8.5e-4 at ΔK=5, which is 2.1% of variance (BS σ=.2, T=.5). A §9 convergence test that assumes one-sided (from-below) convergence will fail.
- *Correction:* Use a two-sided tolerance in the convergence test and report the truncation and discretization diagnostics separately. Fix the docstring/note when reusing it.

**VS-15** · ADDITIONAL (M) · §6.5 inputs / §9 benchmark
- *Issue:* The hedging-sim inputs (S₀, σ_real, r, q) omit the P-drift μ. The 'closed-form expectation' ½E[∫ΓS²](σ²_r−σ²_i) depends on μ: 0.996 at μ=0 vs 0.956 at μ=+0.3 vs 0.918 at μ=−0.3 (MC, T=.25, ATM). There is no closed form for E[∫ΓS²] except by quadrature over the P-lognormal.
- *Correction:* Add μ to the inputs (default μ = r − q). Compute the benchmark from the same paths, or by quadrature of Γ(S,t)S² against the P-lognormal density.

**VS-16** · ADDITIONAL (L) · §3.4
- *Issue:* The spec omits the rule that at K0 the strip uses the average of call and put (CBOE; measures.py:213 does this). The −(1/T)(F/K0−1)² correction is calibrated to that convention. Using only the OTM put at K0 changes the ATM bias.
- *Correction:* State: Q(K0) = ½(C(K0)+P(K0)); puts for K<K0, calls for K>K0.

**VS-17** · ADDITIONAL (L) · §3.5
- *Issue:* 'holding a static short log contract and dynamically holding 2/(T·S_t) shares' leaves the log contract unscaled; it must also be 2/T units. The identity also assumes r=q=0, while the §6.5 simulator takes r and q. With carry, the dynamic leg and the static leg need forward/financing terms (Demeterfi's rT and S₀e^{rT}/S* terms).
- *Correction:* Write: short (2/T)·ln(S_T/F₀) plus long 2/(T·F_t)-style forward-adjusted shares, financed at r. Or restrict the identity explicitly to r=q=0.

**VS-18** · ADDITIONAL (L) · §9 Mathematical invariants
- *Issue:* 'Fair strike weakly increases when any OTM option price increases' holds only if F is exogenous. With a CBOE-style parity-implied F (F = K* + e^{rT}(C−P) at the min \|C−P\| strike), raising an option price can move F and K0 and change the correction term. The monotonicity can then fail.
- *Correction:* Condition the invariant on a fixed F/K0, or test it with an exogenous forward.

**VS-19** · ADDITIONAL (L) · §3.7 first line
- *Issue:* 'K_vol,fair ≤ √(K²_var,fair) always' holds only when K²_var,fair = E^Q[σ²_R] for the same discrete realized definition. If K²_var,fair is the strip value, jumps (VS11) and discrete monitoring make strip ≠ E^Q[σ²_R], so the inequality against the strip is not guaranteed.
- *Correction:* State Jensen as E^Q[√σ²_R] ≤ √E^Q[σ²_R]. Treat the strip as equal to E^Q[σ²_R] only under continuous paths.

**VS-20** · ADDITIONAL (L) · §2 table (Brockhaus & Long row)
- *Issue:* Wrong cross-reference: it says 'derived independently in §3.6', but the Taylor derivation is in §3.7.
- *Correction:* Change to §3.7.

**VS-21** · ADDITIONAL (L) · §1.2 item 2
- *Issue:* Non-replicability of vol is attributed to Jensen. Jensen only gives the inequality K_vol ≤ K_var. The actual reason: static vanillas plus delta hedging span f(S_T) + ∫g(S_t)σ_t²dt-type payoffs, and √(∫σ²dt) is not of that form. Carr-Lee show a vol swap is replicable only under extra assumptions, such as zero correlation.
- *Correction:* Reword: 'vol is a nonlinear (concave) function of QV and is not spanned by static vanillas plus delta hedging. Jensen then implies K_vol ≤ K_var.'

**VS-22** · ADDITIONAL (L) · §1.2 item 1 / §3.1
- *Issue:* 'each day contributes a known, independent increment' is wrong: squared returns are additive but not statistically independent (vol clustering, stochastic vol).
- *Correction:* Replace 'independent' with 'additive (separable)'.

**VS-23** · ADDITIONAL (L) · §3.3 forward definition
- *Issue:* F₀ = S₀e^{(r−q)T} assumes a continuous yield. The §1.3 inputs include discrete-dividend/index chains, where F should be parity-implied. An F error moves K0 and the ATM term, and shifts the put/call split.
- *Correction:* Allow F to be passed as a chain input (parity-implied), with S₀e^{(r−q)T} as the fallback.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| Output units of measures MFIV are unknown (§7 unresolved) | false | Source shows decimal annualized variance (measures.py:221-224); vol in decimals |
| Heston simulator exists for Phase 3 vol-of-vol / Var(σ²_R) | partly | heston.price_mc (heston.py:151-200) returns option prices only; no v-path or integrated-variance output |
| 'calibrated Heston from dlab Phase 1' | false | No calibration module; ROADMAP.md Phase 2 lists calibration harnesses |
| Project reference files heston_1993_reference.md, BS/Merton 1973 reference files, p_vs_q_measures_reference.md exist | partly | Renamed: docs/papers/1993-heston-closed-form-stochastic-volatility.md, docs/papers/1973-*.md; p-vs-q content is docs/p-vs-q-measures.md (§4.3); no *_reference.md files (CHANGELOG mapping) |
| greek_attribution_template.png exists | false | Not in repo file listing (project knowledge only) |
| variance-swaps-reference.md is 'already on the project roadmap' | false | ROADMAP.md has no variance-swap item; grep 'variance-swaps' finds only specs |
| OptionChain schema matches 'whatever the SQL layer already serves dlab.measures'; option-chain access via existing SQL/Flask layer | false | No SQL/Flask code in repo; measures takes raw numpy arrays; ROADMAP Phase 3 plans persistence/Flask |
| Put-call parity data-quality gate reuses existing project convention | partly | diagnostics.rational_bounds_report parity check (diagnostics.py:61-65) exists but uses S,q (no F) and tol max(tol,1e-6·S), too tight for market mids |
| sandbox/varswaps_*.py are git-ignored | false | .gitignore lacks sandbox/; no sandbox/ folder exists |
| tests/varswaps/ mirrors module layout; run with python -m pytest | false | pyproject testpaths = ['src/dlab/tests']; a top-level tests/ dir would not be collected by default |
| Definition of done: python -m pytest green on full suite | false | Baseline 43 tests, 4 fail in test_measures.py (np.trapezoid at measures.py:92,93,158 vs numpy>=1.26 floor); MFIV test itself passes (uses np.sum) |
| Python 3.11+, .venv + pip install -e . | partly | pyproject requires-python >=3.11, setuptools src layout; dlab not pip-installed locally |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- §3.3 carries a 1e4 factor (variance points), but the §3.4 discrete estimator and measures MFIV are in decimal variance. The unit switch is not stated.
- §3.6 includes the discount factor in swap vega, yet claims 'swap vega = N_vega exactly' at inception. That only holds at r=0 or with undiscounted vega.
- §3.1 defines σ²_R with A/N_exp. §3.6 then weights σ²_{0,t} by n_t/N_exp, which double-weights unless σ²_{0,t} uses A/n_t (§6.2's default N_exp = len(returns) hides this).
- The strip's fair strike is annualized over calendar T, while realized variance is annualized by 252/N_exp. MTM and VRP subtract the two without reconciling the bases.
- §1.1/§3.3 say reuse measures MFIV, but §6.3 describes a re-implementation of the same §3.4 algorithm (duplication risk).
- §7 lists MFIV units as unresolved, though the source answers it (decimal). §10 step 2 handles this correctly.
- The OptionChain schema includes r, expiry and F, yet fair_strike takes T and r separately. The schema has only mids, while the filtering policy (zero/crossed bids) and §1.3 need bid/ask.
- §3.3 defines F0 = S0 e^{(r−q)T} while the schema supplies F (possibly parity-implied). No precedence rule is given.
- §3.4 says 'ΔK_i = half-distance between adjacent strikes'. CBOE and measures.py use (K_{i+1}−K_{i−1})/2, with the full gap at the wings.
- §9 gives replication error ~√Δt, but against the swap's discrete realized variance the log-contract error is O(Δt). √Δt applies only vs continuous σ².
- §3.6 describes a 'σ → σ+1 vol point' bump but gives the derivative 2σ. The finite bump is N_var(2σ+1).
- §3.3 'undiscounted-strike European put/call prices' is wrong wording: they are present-value prices, and e^{rT} forwards them.
- §6.2 says reject NaN, while 'N ≠ N_exp mid-life' handling for disruption days has no stated rule.
- Conflicts with the repo contract: the spec puts vol/variance points and per-vol-point vega in the core API, while the repo uses decimals and raw-calculus Greeks (core/result.py:3-7). The spec returns plain dataclasses outside the PricingResult/GreekVector contract, and Position only accepts Option (core/instruments.py:32-38).
- Layout conflicts: tests/varswaps/ vs pyproject testpaths src/dlab/tests; sandbox/ is called git-ignored but is not in .gitignore.
- §2 says Heston is 'calibrated from dlab Phase 1', and §8 says the reference doc is 'already on the project roadmap'. Neither is true.
- §1.2 attributes K_var > ATM IV partly to convexity. In flat-vol BS they are equal; the effect needs vol-of-vol (smile curvature) or skew.
- Fig 2 says 'per-strike dollar gamma showing flatness', but the 1/K² weighting flattens the PORTFOLIO's total dollar gamma vs S.

### Claims verified correct (usable as validation targets)

- `VS1` (§3.2, §7): N_vega = 2·K_var·N_var ⇒ N_var = N_vega/(2·K_var)
- `VS2` (§3.2): gap = N_var·(σ_R − K_var)² (exact payoff minus vega-notional tangent)
- `VS14` (§3.8): Caps: realized variance capped at (2.5·K_var)²

## RV — Rough Volatility (RFSV)

Spec: `specs/SPEC_ROUGH_VOLATILITY.md` · Plan phase(s): P6

### Verified corrections

**RV-01** · CAVEAT · §3.6 E12 · claim `MC2`
- *Reviewer concern:* VERIFIED: c=c_H²/(2H) with the Mandelbrot-Van Ness normalization (Var W1=1 checked numerically); correction=½·4ν²cΔ^{2H}. Caveat: this assumes continuous observation of the infinite past. With daily data the true error variance is larger: H=0.14, Δ=1 exact discrete BLUP MSE is 0.749 vs c=0.695 (+8%) and the left-bucket kernel gives 0.786 (+13%); Δ=20 gives 1.622 vs 1.607. ν̂ is also biased down by proxy smoothing, so the correction is biased low.
- *Claim as written:* σ̂²_{t+Δ}=exp(Ê[logσ²_{t+Δ}]+2cν²Δ^{2H}), c=Γ(3/2−H)/(Γ(H+½)Γ(2−2H)); c(H→½)=1
- *Evidence:* Mandelbrot-Van Ness normalization: c_H² = 2HΓ(3/2−H)/(Γ(H+½)Γ(2−2H)), and c_H²·∫kernel² = 1.0000000000000 (checked at H = .1/.14/.3). With the infinite past known, Var[W_{t+Δ}\|F_t] = c_H²∫_0^Δ s^{2H−1}ds = (c_H²/2H)Δ^{2H}, so c = Γ(3/2−H)/(Γ(H+½)Γ(2−2H)). c(.14) = 0.69471 and c(½−1e-4) = 0.99999997. With s = 2νW+C, Var[s\|F] = 4ν²cΔ^{2H}, and half of that is 2cν²Δ^{2H}, as printed. Caveat confirmed: the exact discrete daily BLUP (Toeplitz solve, L = 8000 lags) gives MSE/Δ^{2H} = 0.7487, 0.7128, 0.7007 at Δ = 1, 5, 20, against c = 0.6947. The left-bucket kernel gives 0.790, 0.725, 0.704. ν̂ from a δ = 1/3 proxy is biased down (Table C.1: 0.2296 vs 0.300), so ν̂² is about 0.59× the truth and the correction comes out too small.
- *Correction:* Add a note that c assumes the whole past is observed continuously. On daily data the conditional variance is 1–8% larger (biggest at Δ=1), and the correction uses a downward-biased ν̂.

**RV-02** · INCORRECT · §3.4 E10 · claim `MC3`
- *Reviewer concern:* Printed form WRONG: it fails even at Δ=0 (needs Γ(3−2H)=Γ(2H−1)). The correct exponent is u^{2H−2}, which matches the spectral integral to 6 dp for H=0.53 (α=.5) and H=0.7 (α=.3), but it diverges at u=0 for H<½, so H<½ must use the spectral form. Var formula correct for all H (=½ν²α^{−2H}Γ(2H+1)); spectral K=ν²Γ(2H+1)sin(πH)/(2π) verified. The same typo is in docs/papers/2014-gjr-volatility-is-rough.md:137.
- *Claim as written:* Cov=(H(2H−1)ν²/(2α^{2H})){e^{−αΔ}Γ(2H−1)+e^{−αΔ}∫_0^{αΔ}e^u u^{2−2H}du+e^{αΔ}∫_{αΔ}^∞e^{−u}u^{2−2H}du}; Var=(H(2H−1)ν²/α^{2H})Γ(2H−1)
- *Evidence:* Transcription is faithful: the spec, and docs/papers/2014-gjr-volatility-is-rough.md L137, print u^{2−2H}. Spectral form K∫e^{iΔx}\|x\|^{1−2H}/(α²+x²)dx with K = ν²Γ(2H+1)sin(πH)/(2π), at ν = 0.3, H = 0.53, α = 0.5, Δ = 0/1/5/20/100: 0.096343 / 0.061832 / 0.010627 / 0.000704 / 0.000151. The closed form with u^{2H−2} matches to 6 dp, and also matches at H = 0.7, α = 0.3. The printed u^{2−2H} gives 0.051084 / 0.033881 / 0.018168 / 0.051943 / 0.235929: wrong already at Δ = 0, because it needs Γ(3−2H) = Γ(2H−1), and it grows with Δ. Var formula: H(2H−1)Γ(2H−1) = HΓ(2H), so Var = ½ν²Γ(2H+1)α^{−2H}. It matches spectral Δ=0 to 1e-8 for H = .14, .3, .53, .7. For H < ½ the u^{2H−2} integral ∫_0^{αΔ} diverges at 0, so the closed form needs analytic continuation.
- *Correction:* Change the exponent to u^{2H−2}. The closed form is then valid for H > ½ only. Implement every H from the spectral form (already planned). Fix the same typo in docs/papers/2014-gjr-volatility-is-rough.md:137.

**RV-03** · CAVEAT · §3.8 Appendix C · claim `MC4`
- *Reviewer concern:* VERIFIED against a direct double integral of the window-averaged fBM increment variance (1e−10). Valid only for θ≤1. f(1)=0.29358 at H=0.14. The convergence to 1 is O(θ^{2H}) not O(θ²): f(1e−4)=0.948. The Taylor argument omits the dominant 2θ^{2H} term, so small-θ tests need loose tolerance.
- *Claim as written:* f(θ)=[1/((2H+1)(2H+2))](1/θ²){(1+θ)^{2H+2}−2−2θ^{2H+2}+(1−θ)^{2H+2}}; f∈(0,1], decreasing, f→1 as θ→0 (Taylor)
- *Evidence:* Derivation: m^δ/Δ^{2H} = ∫_{−θ}^{θ}(θ−\|r\|)/θ²·½(\|1+r\|^{2H}+\|1−r\|^{2H}−2\|r\|^{2H})dr. Integrating twice with g(x) = \|x\|^{2H+2}/((2H+1)(2H+2)), so g'' = \|x\|^{2H}, gives the printed f. Direct quadrature agrees with the formula to ≤1e-14 for θ ∈ {.01, .1, 1/3, .5, 1}. It also agrees at θ = 2 when (1−θ) is written \|1−θ\|. f is monotone decreasing on a 10k-point grid over (0,1]; f(1) = 0.2935785. The true small-θ expansion is f = 1 − 2θ^{2H}/((2H+1)(2H+2)) + O(θ²). f(1e-4) = 0.948014 and the expansion gives 0.948014. So the Taylor argument in the spec drops the dominant term. The closed form also loses digits to cancellation at small θ: it is off from quad by 5e-9 at θ = 1e-4.
- *Correction:* State f = 1 − 2θ^{2H}/((2H+1)(2H+2)) + O(θ²). Write \|1−θ\| so the formula holds for θ > 1. Use a series or log1p/expm1 form for small θ. Use tolerances of order θ^{2H} in limit tests.

**RV-04** · CAVEAT · §3.8 Table C.1 · claim `MC5`
- *Reviewer concern:* VERIFIED: 0.2626/0.1612 and 0.2296/0.1842 (OLS of log m on log Δ, H=slope/2, α=exp(b/2)). Depends on the 1..100 grid; on the estimation grid 1..30 the values are 0.258/0.168 and 0.221/0.202.
- *Claim as written:* H=0.14, α=0.3, Δ∈{1..100}: δ=0 → 0.300/0.140; δ=1/24 → 0.263/0.161; δ=1/3 → 0.230/0.184 (exact to 3 dp)
- *Evidence:* Closed form m = α²Δ^{2H}f(δ/Δ), OLS of log m on log Δ, H = slope/2, α = exp(b/2). Integer grid Δ = 1..100: δ=0 → 0.3000/0.1400; δ=1/24 → 0.2626/0.1612; δ=1/3 → 0.2296/0.1842. All round to the table. Δ = 1..30: 0.2584/0.1684 and 0.2207/0.2021. 30 log-spaced points on 1..100: 0.2602/0.1643 and 0.2246/0.1920.
- *Correction:* State in the test that Table C.1 uses the integer grid Δ = 1..100 with α̂ = exp(intercept/2), not the estimator's 1..30 grid.

**RV-05** · CAVEAT · §3.5 truncation / §6.5 step 2 · claim `MC6`
- *Reviewer concern:* Tail mass beyond r=1 is 0.339 (H=.14) and 0.384 (H=.10), consistent with ≈0.35. The §6.5 phrase 'r=1/ε=0.35' is garbled. Mass≥0.95 needs r=30.4 or 46.5, i.e. K=608 or 930 days at Δ=20, longer than the 500-day burn-in.
- *Claim as written:* r=1 (lookback = one horizon) gives ε≈0.35; §6.5: 'the paper's r = 1/ε = 0.35 trade-off'
- *Evidence:* Tail mass beyond r=1 is 1 − I_{1/2}(½−H, ½+H) = 0.3387 at H = .14 and 0.3841 at H = .10, consistent with ε ≈ 0.35. For ≥0.95 retained mass, r = 30.37 (H=.14) or 46.50 (H=.10), so K = 608 or 930 days at Δ = 20. That is longer than the 500-day burn-in, so early backtest dates always fall into the short-history renormalize path. '§6.5: r = 1/ε = 0.35' is garbled: r = 1/0.35 = 2.857 gives tail 0.204, and r = 0.35 gives tail 0.494.
- *Correction:* Rewrite as 'paper: r = 1 gives ε ≈ 0.35 (H≈0.12–0.14)'. Document that the 0.95-mass policy needs K ≈ 600–930 days at Δ = 20 and will run against the 500-day start of the backtest.

**RV-06** · CAVEAT · §3.7 AR spec · claim `MC9`
- *Reviewer concern:* Index i=0..p gives p+1 lags, which is not AR(p). Paper typo or literal? Also unspecified: how horizon-specific C^Δ come from Yule-Walker.
- *Claim as written:* log σ̂²_{t+Δ}=K0^Δ+Σ_{i=0..p}C_i^Δ logσ²_{t−i}
- *Evidence:* Faithfully transcribed (§3.7 L331: Σ_{i=0..p}), but that is p+1 lag coefficients, which is not AR(p). Yule-Walker estimates one-step φ_1..φ_p. Horizon-specific C^Δ come either from iterating the one-step recursion (R predict.ar) or from a direct OLS projection of y_{t+Δ} on the lags. The spec does not say which; §6.6 only says 'forecast per §3.7'. Also, R stats::ar() defaults to aic=TRUE, which picks the order by AIC. Fixed AR(5)/AR(10) needs aic=FALSE, order.max=p.
- *Correction:* Use i = 0..p−1 (p lags). State the Δ-step method: iterate Yule-Walker AR(p) (paper/R-consistent) or use direct OLS. Note aic=FALSE for R parity.

**RV-07** · UNVERIFIABLE · §3.7 published targets · claim `MC10`
- *Reviewer concern:* Cannot verify locally (no PDF). The Δ=20 RFSV/HAR/AR10 values match the repo doc. Approximate targets only (data vintage).
- *Claim as written:* SPX log-var P: Δ=1 AR5 .317 AR10 .318 HAR .314 RFSV .313; Δ=5 .459/.449/.437/.426; Δ=20 .764/.694/.656/.606
- *Evidence:* The PDF is not in the repo. The Δ=20 values (RFSV .606, HAR .656, AR10 .694) match docs/papers/2014-gjr-volatility-is-rough.md L108/L154. Δ = 1 and 5 and AR5 at Δ = 20 cannot be checked locally; they agree with the reviewer's recollection of GJR Table 5.1, but that is not verification. They are approximate targets in any case (data vintage).

**RV-08** · CAVEAT · §3.9 / §9.1 · claim `MC11`
- *Reviewer concern:* γ=2−slope is consistent (Var of sum ~ t^{2−γ}). The 1.86 is an empirical number that cannot be checked here. The §9.1 test text contradicts itself; iid gives slope 1.
- *Claim as written:* V(t) log-log slope ≈1.86 ⇒ spurious γ=0.14; test 'V(t) slope = 2 on iid RV … slope 1'
- *Evidence:* If ρ(k) ~ k^{−γ} with 0 < γ < 1, then Var(Σ_{i≤t}) ~ t^{2−γ}, so slope 1.86 ⇒ γ = 0.14 (equivalently 2d+1 = 1.86, d = 0.43). 1.86 matches the repo doc L99. Ten RFSV simulations with the §3.10 parameters (H .14, ν .3, m −5, α 5e-4, T 3500) gave slopes 1.68–1.86, mean 1.81, so the figure is plausible but varies by path. On iid lognormal RV the overlapping-window slope is 0.974. §9.1 says 'V(t) slope = 2 on iid RV' and then corrects itself to 1.
- *Correction:* In §9.1, state only: iid fixture ⇒ slope 1 (tolerance about ±0.05; overlapping windows bias it slightly below 1). Treat 1.86 as an approximate, path-dependent target.

**RV-09** · CAVEAT · §8 Phase 1 · claim `MC12`
- *Reviewer concern:* My 100-seed exact-fBM run gave sd 0.008/0.010/0.016 for H=.10/.14/.30, max\|err\| 0.021/0.025/0.038 and a small negative bias (~−0.001 to −0.002). A 0.02 tolerance is about 2 sd for H≤0.14 but too tight for H=0.30.
- *Claim as written:* closed-loop \|Ĥ−H\| ≲ 0.02 at T=3500, ν=0.3
- *Evidence:* 100-seed Davies-Harte fBM log-vol, ν = 0.3, T = 3500, offset-averaged m(2,Δ) on Δ = 1..30. For H = .10 / .14 / .30: mean error +0.0004 / +0.0005 / +0.0007 (not distinguishable from 0; SE ≈ 0.001), sd 0.0079 / 0.0098 / 0.0146, max \|err\| 0.024 / 0.030 / 0.044, share with \|err\| ≤ 0.02 0.99 / 0.96 / 0.83. ν̂ mean 0.2996. The extractor's small negative bias is within MC noise.
- *Correction:* Set tolerance to about 2.5·sd per H: ≈0.02 for H ≤ 0.14 and ≈0.04 for H = 0.30. Or test the mean error over seeds (\|mean\| < 0.005) plus sd bounds.

**RV-10** · INCORRECT · §8 Phase 2 · claim `MC13`
- *Reviewer concern:* The closed form gives +0.044 (δ=1/3, Δ 1..100) and +0.062 on the Δ 1..30 grid; the range looks too narrow. Paper §3.4 simulation: Ĥ≈0.18 vs 0.14.
- *Claim as written:* daily-average proxy reproduces upward H bias ≈ +0.02 to +0.04
- *Evidence:* The GJR results quoted in the repo doc (L93-94: Ĥ = 0.16 with a 1-hour window, 0.18 with an 8-hour window) are two different windows. They do not give a range for one 'daily-average proxy'. Appendix C closed form (Stein-Stein): δ = 1/24 → +0.021 on Δ 1..100, +0.028 on Δ 1..30; δ = 1/3 → +0.044 on 1..100, +0.062 on 1..30; δ = 1 → +0.072 on 1..100, +0.108 on 1..30. Lognormal RFSV simulation (24 steps/day, 20 seeds, H .14, ν .3): 8h-window proxy bias +0.053 on 1..30 and +0.034 on 1..100; full-day average +0.101 on 1..30 and +0.063 on 1..100. With the default steps_per_day = 1 there is nothing to average.
- *Correction:* Give δ (proxy window, needs steps_per_day > 1) and the Δ grid. With the Phase-1 grid Δ = 1..30, expect ≈ +0.05–0.06 for δ = 1/3 and ≈ +0.10 for a full-day average. Set the tolerance from repeated seeds.

**RV-11** · INCORRECT · §8 Phase 3 acceptance · claim `MC14`
- *Reviewer concern:* In 4 seeds (fBM log-RV, true H, K=min(500,30Δ), direct-OLS AR/HAR), RFSV won at Δ=20 every time, but HAR vs AR10 was mixed (HAR worse in 2 of 4). At Δ=1 RFSV was worst in all 4 seeds. The HAR<AR ordering is not a safe criterion. P is also highly path-dependent (0.36–0.80).
- *Claim as written:* On RFSV-simulated data: RFSV P < HAR P < AR P at Δ=20 across repeated seeds
- *Evidence:* Eight seeds: log σ = fBM with H = .14, ν = .3, N = 3500; 500-day rolling direct-OLS AR5/AR10/HAR; left-bucket kernel with true H, K ≤ 1000, renormalized. At Δ=20, RFSV had the lowest P in 8/8 seeds (P range 0.33–0.93). HAR < min(AR5, AR10) held in only 6/8: seed 2 HAR .652 vs AR5 .650; seed 6 HAR .689 vs AR10 .683. At Δ=1, RFSV was worst in 8/8 (e.g. .289 vs HAR .278). That matches the discretization result: discrete BLUP 0.749 vs bucket kernel 0.790. The extractor's 4 seeds show the same pattern.
- *Correction:* Acceptance: RFSV P < min(HAR P, AR P) at Δ=20 in ≥ X% of N seeds. Drop the HAR < AR ordering. Document that on point-sampled simulated data the bucket kernel can lose at Δ=1.

**RV-12** · CONFIRMED-CONCERN · §3.0 / §3.2 step 5 · claim `MC15`
- *Reviewer concern:* Correct for ν² (×¼), but '¼ adjustment' is ambiguous next to §9.1's 'factor 2 on ν'. Generalizes to intercept_q shift q·log2.
- *Claim as written:* On log RV increments the intercept estimates log(4ν²) ⇒ ν=½exp(b/2); 'apply the ¼ adjustment'
- *Evidence:* s = 2 log σ ⇒ \|Δs\|^q = 2^q\|Δ log σ\|^q ⇒ intercept_q(s) = intercept_q(σ) + q·log 2. For q=2 the intercept is log(4ν²), so ν = ½exp(b/2). The '¼ adjustment' applies to ν²; the '×½ on ν' in §9.1 says the same thing in different words.
- *Correction:* Write 'ν̂ = ½·exp(intercept/2) (i.e. ν̂² × ¼)' in §3.2 step 5 and §6.3 to remove the ambiguity.

**RV-13** · ADDITIONAL (H) · §3.4 E10 acceptance (i) / §8 Phase 2
- *Issue:* 'The implemented Cov must be positive' is false for H < ½. The fOU autocovariance turns negative at large αΔ; asymptotically Cov ~ ½ν²α^{−2}H(2H−1)Δ^{2H−2} < 0 (Cheridito-Kawaguchi-Maejima Thm 2.3). Spectral values: H=.14, α=.5, Δ=5 → −0.00149; H=.14, α=.05, Δ=100 → −0.00149; H=.30, α=.2, Δ=20 → −0.00358. A correct implementation fails this gate.
- *Correction:* Require positivity only for H > ½, or only for αΔ ≪ 1. Test instead: Cov(0) = ½ν²Γ(2H+1)α^{−2H}, the E8 limit, and the sign of the large-lag asymptote.

**RV-14** · ADDITIONAL (M) · §3.4 transcription caveat
- *Issue:* The caveat calls the problem a sign issue ('negative-signed quantities… must combine to a positive covariance'). In fact H(2H−1)Γ(2H−1) = HΓ(2H) > 0 for H < ½, so the prefactor is fine. The real defect is the exponent: 2−2H must be 2H−2. The corrected closed form also diverges at u = 0 for H < ½.
- *Correction:* Restate the caveat as an exponent typo. The closed form, once corrected, is valid only for H > ½; H < ½ uses the spectral integral.

**RV-15** · ADDITIONAL (M) · §6.5 validation / §8 Phase 3 / §9.1 test_forecast
- *Issue:* 'Raw sum × cos(Hπ)/π → 1' tested to 1e-10 cannot be done with finite K. The truncated tail decays as (cos Hπ/π)R^{−(H+½)}/(H+½): 0.0235 at R = 1e2, 1.24e-3 at R = 1e4, 6.5e-5 at R = 1e6 (H = .14). Reaching 1e-10 needs R ~ 1e15.
- *Correction:* Test the bucket sums against the analytic betainc(½−H, ½+H, R/(1+R)) to 1e-12, and test the infinite identity with quad on [0,∞).

**RV-16** · ADDITIONAL (M) · §6.5 step 1 (left-bucket discretization) vs §8 Phase 3 simulated acceptance
- *Issue:* Each daily observation gets the continuous-kernel mass on [k/Δ, (k+1)/Δ). That is only sensible when s_t is a daily-integrated proxy. On point-sampled fBM (steps_per_day = 1) it is not the discrete optimum: MSE/Δ^{2H} at H=.14 is 0.790 vs BLUP 0.749 at Δ=1, and 0.704 vs 0.701 at Δ=20. This is why RFSV loses at Δ=1 in simulated backtests.
- *Correction:* Run the Phase-3 simulation on a daily-averaged proxy (steps_per_day > 1), or document the discretization penalty. Optionally offer an exact discrete-BLUP weight variant.

**RV-17** · ADDITIONAL (L) · §3.10 reference parameters vs §3.3 'α ≪ 1/T'
- *Issue:* With time in trading days (§3.0 is binding), α = 5×10⁻⁴ and T = 3,500 give αT = 1.75, not ≪ 1. The reference simulation is therefore not in the Prop 3.1 regime over its full horizon. For Δ ≤ 30 it is harmless (αΔ ≤ 0.015), but it matters for Prop 3.1 sup-distance tests and long-lag E8 checks.
- *Correction:* Note the inconsistency. Use smaller α, or shorter T, for the Prop 3.1 / E8 limit tests.

**RV-18** · ADDITIONAL (L) · §3.8 f(θ) implementation
- *Issue:* Evaluating {(1+θ)^a − 2 − 2θ^a + (1−θ)^a}/θ² directly suffers catastrophic cancellation: the error vs quadrature is 5e-9 at θ = 1e-4 and grows as eps/θ². The formula as printed also uses (1−θ), so it is valid only for θ ≤ 1.
- *Correction:* For small θ, use a series or a log1p/expm1 form. Write \|1−θ\|^{2H+2} so the formula holds for θ > 1.

**RV-19** · ADDITIONAL (L) · §3.0 parameter domain
- *Issue:* 'H ∈ (0,½) strictly' is declared binding for all code, yet §3.4/Fig 3.4 need fou_autocov at H = 0.53 (FSV). Also, H → ½ is not degenerate in the limit: the kernel mass concentrates at u = 0 (random-walk forecast) and c → 1. Only the betainc/cos normalization is numerically singular.
- *Correction:* Restrict the (0,½) domain check to forecast.py. rfsv/fbm accept H ∈ (0,1).

**RV-20** · ADDITIONAL (L) · §3.9 Procedure 2 Bartlett SE
- *Issue:* SE(ρ̂_k) = √((1 + 2Σ_{j<k} ρ̂_j²)/N) is ambiguous about j = 0. Including ρ̂_0 = 1 inflates the variance by 2/N.
- *Correction:* Write Σ_{j=1}^{k−1} ρ̂_j².

**RV-21** · ADDITIONAL (L) · §3.7 HAR conventions
- *Issue:* With OLS coefficients, the divisors 1/5 and 1/20 (vs 1/6, 1/21) only rescale C and do not change forecasts. The paper-literal vs Corsi flag differs in substance only through window length (6/21 vs 5/22 terms). The spec presents the divisor as part of the difference.
- *Correction:* Document that only the window lengths matter, so tests compare regressor windows, not divisors.

**RV-22** · ADDITIONAL (L) · §9.1 test_rfsv (fOU Euler vs closed-form stationary variance)
- *Issue:* With the reference α = 5e-4 the relaxation time is 2000 days, longer than typical T, so a path started at X_0 = m never reaches the stationary variance. Time-average sample variance is also very noisy under fBM-like dependence. Separately, daily Euler drift introduces O(αδt) bias at larger α.
- *Correction:* Use α ~ 0.05–0.5 with a small δt, an ensemble variance at a late fixed time over many seeds, and a tolerance set from MC.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| Companion knowledge file rough_volatility_reference.md (v0.2) with assumptions ledger A1–A7, equation table E1–E15, model-selection guide | partly | Renamed to docs/papers/2014-gjr-volatility-is-rough.md (CHANGELOG.md:46). It has E1–E14 only (E2 = skew, E13 = MvN, E14 = Hawkes; no E15), no A1–A7 ledger, no v0.2 marker and no changelog section. The model-selection guide is the separate docs/model-selection-guide.md. |
| Tests run via python -m pytest from a tests/ directory | partly | pyproject testpaths=['src/dlab/tests']; existing tests live in src/dlab/tests; a top-level tests/ would not be collected |
| sandbox/ is a git-ignored folder of #%% scripts | false | .gitignore lacks sandbox/; no sandbox/ directory exists |
| Edge deps pandas, matplotlib available/allowed | false | pyproject dependencies = numpy>=1.26, scipy>=1.11 only; no extras for pandas/matplotlib |
| Module sits in dlab's 'P-measure pillar' of a two-pillar architecture | partly | README.md:77 defines the pillars as pricing vs stat-arb; INDEX.md:105 and the Merton doc call P/Q 'the seam the two-pillar architecture sits on' |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- E10 printed exponent u^{2−2H} is wrong (should be u^{2H−2}, valid only for H>½). The spec flags this without resolving it, and the repo doc carries the same typo.
- §3.5 says 'r=1 gives ε≈0.35'; §6.5 says 'the paper's r = 1/ε = 0.35 trade-off' (garbled).
- §9.1 test_diagnostics: 'V(t) slope = 2 on iid RV' immediately corrected to slope 1 in the same bullet.
- §3.7 AR formula Σ_{i=0..p} has p+1 lags, inconsistent with AR(p).
- §6.4 steps_per_day default 1 vs the Phase-2 bias closed loop, which needs an intraday grid for a daily-average proxy.
- §10.3.4 'Phase 1 can complete on simulation alone' vs the §8 Phase-1 acceptance requiring a designated real series.
- §6.1 raises if T<10·maxΔ while §6.2 excludes Δ≥T/10 with a warning: overlapping policies.
- '¼ adjustment' (§3.2/§6.3) applies to ν², but §9.1 says 'factor 2 on ν': same thing, ambiguous wording.
- Bias context: Table C.1 uses Δ=1..100 but estimation uses Δ=1..30. The attached bias metadata must be recomputed on the estimation grid (+0.062 vs +0.044 for δ=1/3).
- Phase-2 expected bias '+0.02 to +0.04' vs closed form +0.044 (1..100) or +0.062 (1..30).
- Spec cites E15 and A1–A7 from the reference file; the repo file has E1–E14 and no assumptions ledger.
- Proposed top-level tests/ conflicts with pyproject testpaths=src/dlab/tests.
- sandbox/ is described as git-ignored but is not in .gitignore and does not exist.
- pandas/matplotlib placed inside the dlab package (adapters.py, evaluate tables) while pyproject is numpy+scipy only. DESIGN only bans pandas in models/, so it is allowed but adds an undeclared dependency.
- 'P-measure pillar' framing vs README pillars (pricing vs stat-arb).
- ForecastResult name clashes with the VOLFORECAST spec's volforecast ForecastResult.
- roughvol/diagnostics.py vs the existing dlab/diagnostics.py (Merton bounds): naming overload.
- Spec Phases 1–4 are internal and not mapped to ROADMAP phases (rough vol appears only in the Phase-5 research queue).
- f(θ)∈(0,1] claim: on θ∈(0,1] f is strictly <1 (sup 1 only in the limit), and the small-θ Taylor argument ignores the dominant θ^{2H} term.

### Claims verified correct (usable as validation targets)

- `MC1` (§3.5 key identity): ∫_0^∞ du/((u+1)u^{H+½}) = π/cos(Hπ) for H∈(0,½); weights positive and integrate to exactly 1
- `MC7` (§3.1): K_q=2^{q/2}Γ((q+1)/2)/√π (K1≈0.7979, K2=1, K3≈1.5958); ρ(1)=2^{2H−1}−1, H=0.14 ⇒ −0.393
- `MC8` (§3.4 E8/E9): Cov[X_t,X_{t+Δ}]=Var−½ν²Δ^{2H}+o(1) as α→0; E[σ_{t+Δ}σ_t]≈exp(2E[X]+2Var[X])exp(−ν²Δ^{2H}/2)

## BA — Bachelier 1900

Spec: `specs/SPEC_bachelier_1900.md` · Plan phase(s): P8

### Verified corrections

**BA-01** · INCORRECT · §3.7 (also companion ref B10) · claim `M1`
- *Reviewer concern:* WRONG. h''(0)=p(0)=1/(2πa), so the quadratic coefficient is m²/(4πa). h'''(0)=p'(0)=0, so there is no cubic term; the next term is −m⁴/(96π²a³). Verified numerically: the spec form errs by 2e-3 at m=0.1σ_T, the corrected 4-term form by 1.7e-9.
- *Claim as written:* Series (paper): h = a − m/2 + m²/(2πa) − m³/(6? ...)
- *Evidence:* Transcribed accurately from §3.7 line 222 (the companion docs/papers/1900-bachelier-theory-of-speculation.md:358 has the same m²/(2πa)). h(m)=E[(X−m)⁺]. h(0)=a. h'(0)=−½. h''(0)=p(0)=1/(σ_T√(2π))=1/(2πa), so the Taylor coefficient is h''(0)/2=1/(4πa). Finite differences give h''(0)=0.398942=1/(2πa) at σ_T=1. h'''(0)=p'(0)=0 (finite differences give 0.0), so there is no m³ term. h''''(0)=p''(0)=−1/(4π²a³), which gives −m⁴/(96π²a³). Error against the exact h at σ_T=1: the spec form errs by 2.00e-3 at m=0.1σ_T and 1.81e-2 at 0.3σ_T. The corrected 3-term form errs by 1.7e-6 at 0.1σ_T, and the 4-term form by 1.7e-9 at 0.1σ_T and 1.2e-6 at 0.3σ_T.
- *Correction:* h = a − m/2 + m²/(4πa) − m⁴/(96π²a³) + O(m⁶). The series is even in m beyond the linear term. Fix the companion ref B10 the same way.

**BA-02** · INCORRECT · §3.13, §9.5 · claim `M2`
- *Reviewer concern:* Exact root is u*₃=0.436327, r=1.093709a. It passes ±0.0005 only by 0.00037, and the r/a target is off by 9e-4. n=2 is correct (u*=0.276030, r=0.691904a vs stated 0.6918). Success probabilities are 0.3913 (n=2) and 0.3313 (n=3).
- *Claim as written:* n = 3: u* ≈ 0.43670 ⇒ r ≈ 1.0946·a; test u*₃ = 0.4367 ± 0.0005
- *Evidence:* The reduced equation is verified. From −r+(n−1)E[(X−r)⁺]=0 with E[(X−r)⁺]=σ_T[φ(u)−u(1−Φ(u))], we get u(n−(n−1)Φ(u))=(n−1)φ(u). Brent roots: n=2 gives u*=0.2760298 (r/a=u√(2π)=0.691904) with residual of r−(n−1)h(r) about 1e-16. n=3 gives u*=0.4363266 (r/a=1.093709). The spec's u=0.4367 leaves a residual of 6.2e-4 in the u-equation, and its r/a=1.0946 is just 0.4367·√(2π), so it carries the same error (8.9e-4). P(X>r) is 0.39126 for n=2 and 0.33130 for n=3. The positive expectation n·E[(X−r)⁺]=[n/(n−1)]r is verified by quadrature (0.552060 and 0.654490 at σ_T=1), and E[payoff]=0 to 1e-15.
- *Correction:* n=2: u*=0.27603, r=0.69190·a, P=0.3913. n=3: u*=0.43633, r=1.09371·a, P=0.3313. Tighten the §9.5 tolerance to 1e-6 once the targets are corrected.

**BA-03** · CONFIRMED-CONCERN · §3.9, §9.5 · claim `M3`
- *Reviewer concern:* Verified. Closed form, quadrature and printed form agree to 1e-16; E⁺(a)=0.697560a, E⁺(2a)=0.941157a; limits a and 0 hold. Add optional-stopping test c·P_touch+∫_{−∞}^c x p_abs=0 (verified).
- *Claim as written:* E⁺ = 2c(1−Φ(2u)) + σ_T(φ(0)−φ(2u)) ≡ c + k√t(1−e^{−c²/(πk²t)}) − c·erf(c/(√π k√t)); E⁺(a)=0.6975a; E⁺(2a)=0.9411a
- *Evidence:* Derivation: ∫_0^c x p_abs = σ[φ(0)−φ(u)] − {2c[Φ(2u)−Φ(u)] − σ[φ(u)−φ(2u)]}. Adding c·P_touch = 2c(1−Φ(u)) gives 2c(1−Φ(2u)) + σ(φ(0)−φ(2u)). The printed form maps across because k√t=σφ(0), c²/(πk²t)=2u² and erf(c/(√π k√t))=erf(√2u)=2Φ(2u)−1. Numerically, closed form, quadrature and printed form agree to ≤1.1e-16 for c/a∈{0.3,1,2,5}. E⁺(a)/a=0.6975601 and E⁺(2a)/a=0.9411574. The limits hold (c=50σ gives 1.0000·a; c→0 gives 0). Optional stopping c·P_touch+∫_{−∞}^c x p_abs = 0 to 1e-16. MC with a bridge-corrected barrier (20k paths, 2000 steps) gives 0.7020±0.0032·a.
- *Correction:* Optional: state the target as 0.69756a (it rounds to 0.6976, not 0.6975). Add the optional-stopping identity test.

**BA-04** · CONFIRMED-CONCERN · §3.8, §9.3 · claim `M4`
- *Reviewer concern:* Exact values are 0.178448 and 0.409527; both pass ±0.001, but the 2a value rounds to 0.4095, not 0.410.
- *Claim as written:* Relative median c=a ⇒ T_rel≈0.178T; c=2a ⇒ 0.410T (±0.001)
- *Evidence:* Solving P_touch(T_rel)=½P_touch(T) gives T_rel/T=0.1784485 (c=a) and 0.4095270 (c=2a). Both are within ±0.001 of the targets. The extractor's rounding concern is mistaken: 0.409527 rounds to 0.410 at 3 dp, so the spec's 0.410 is correctly rounded.
- *Correction:* None needed. Optionally state 0.17845 / 0.40953 with a 1e-5 tolerance.

**BA-05** · CONFIRMED-CONCERN · §3.6, §9.5 · claim `M6`
- *Reviewer concern:* Verified: 0.3449679, 0.4249375, 1.690695. The companion ref B4 prints 1.688·k√t, so it disagrees with the spec.
- *Claim as written:* P(ATM buyer profits)=1−Φ(1/√(2π))≈0.3450; straddle 0.4249; α=0.674490σ_T=1.69070k√t
- *Evidence:* 1−Φ(1/√(2π))=0.3449679. 2(1−Φ(2/√(2π)))=0.4249375. z_.75·√(2π)=1.6906951, so α=1.69070·k√t is correct. The companion ref B4 (docs/papers/...:289) prints 1.688, which is inconsistent with 0.6745σ_N√t. Either Bachelier printed a different value or it is a transcription slip; the spec value is the mathematically correct one.
- *Correction:* Fix the companion ref B4 to 1.6907 (or annotate 1.688 as 'as printed').

**BA-06** · CAVEAT · §2.1, §3.0, §9.6 · claim `M7`
- *Reviewer concern:* The a values are verified; the companion ref still lists 16.13 for 10d and cannot be checked without the PDF (U8). b₁ is exactly 0.313876, which rounds to 0.314, so 0.313 needs a tolerance. The spec uses a=27.38 (truncated) in §4/§9.6 against 27.386.
- *Claim as written:* a=5√t {10d:15.811*, 20d:22.361, 30d:27.386, 45d:33.541}; a₁=5.45, b₁=(365/307)·b=0.313
- *Evidence:* 5√t gives 15.8114, 22.3607, 27.3861 and 33.5410. a₁=5√(365/307)=5.4519 → 5.45, which is correct. b₁=0.264·365/307=0.313876, which rounds to 0.314, not 0.313. The companion ref still lists 16.13 for 10d (16.13/√10=5.10, so it is not 5√10). It cannot be checked without the PDF image. §4/§9.6 use a=27.38, a truncation of 27.386 (rounds to 27.39).
- *Correction:* Use b₁=0.3139 (or 0.313 'as printed' with tol 1e-3), and compute a=5√30 rather than hard-coding 27.38. Keep the 16.13 flag open (U8).

**BA-07** · CAVEAT · §9.6, §3.11 · claim `M9`
- *Reviewer concern:* Verified: 0.5459, 0.6421, 0.8949. However, §3.11's cash drift 25n/30 at n=365 gives 304.2, so P=0.898 (rounds to 0.90). The companion ref's 'nb=96' for 1y would give 0.656. Pin the drift at 300 (annual coupon).
- *Claim as written:* Directional: forward 1m (nb=7.91,a=27.38) 0.55; cash 30d (drift 25) 0.64; cash 1y (drift 300, a=95.5) 0.89; all Φ(drift/(2.50663·a))
- *Evidence:* Φ(drift/(√(2π)a)): forward 1m gives 0.54588 (nb=7.91, a=27.38) or 0.54593 (nb=30·0.264=7.92, a=5√30). Cash 30d with drift 25 gives 0.64214. Cash 1y with drift 300 gives 0.89494 (a=95.5) and 0.89488 (a=5√365=95.525). §3.11's cash drift 25n/30 gives 304.17 at n=365 and P=0.89801, which is inconsistent with §9.6's 300. The coupon is 300c per year (25c per calendar month), so the drift is 300n/365 (24.66 at 30d gives 0.6403, still 0.64). The companion ref's 'nb=96' (=365·b, the forward drift) gives 0.656, so that label is wrong. Note also that 30·0.264=7.92, not 7.91.
- *Correction:* §3.11: cash drift = 300·n/365 (or pin 25 per month and 300 per year explicitly). Use nb=n·b computed, not 7.91. Fix the companion ref's 'nb=96' to 'drift 300'.

**BA-08** · CAVEAT · §9.6 · claim `M10`
- *Reviewer concern:* Computed at a=27.386: exercise {0.707, 0.471, 0.246}, profit {0.427, 0.332, 0.202}; all pass. The 0.707 vs 0.75 margin is 0.043. Results depend strongly on horizon (10d: 0.886/0.656/0.367; 45d: 0.635/0.412/0.210), which contradicts the ref doc's 'independent of horizon' for fixed premia. Calculated foot m at 30d: −37.33, 4.91, 47.27; spreads 12.68, 29.91, 57.27.
- *Claim as written:* Exercise probabilities ≈{3/4,1/2,1/4}, profit ≈{0.40,0.30,0.20} (±0.05) for h∈{50,25,10} at 30 days
- *Evidence:* Prime inversion at a=5√30 (σ_T=68.65): h=50 gives m=−37.33, spread 12.67, P_ex 0.707, P_profit 0.427. h=25 gives m=4.91, spread 29.91, P_ex 0.471, P_profit 0.332. h=10 gives m=47.27, spread 57.27, P_ex 0.246, P_profit 0.202. All are within ±0.05 of {3/4,1/2,1/4} and {0.40,0.30,0.20}; the tightest margin is 0.043 (h=50 exercise). The values are strongly horizon-dependent: at 10d they are 0.886/0.656/0.367, and at 45d 0.635/0.412/0.210. The spec correctly pins 30d. The companion ref's claim that they are 'approximately independent of horizon' is false for fixed premia.
- *Correction:* Store exact computed values (0.7071, 0.4710, 0.2460 / 0.4270, 0.3322, 0.2021) as the regression baseline. Treat ±0.05 prose agreement as a separate soft check. Fix the companion ref's horizon-independence statement.

**BA-09** · CAVEAT · §3.11 · claim `M11`
- *Reviewer concern:* Not an exact model identity. The exact E⁺/E\|X\| is 0.572 vs 0.563 (fwd 1m), 0.714 vs 0.657 (cash 30d) and 0.963 vs 0.805 (cash 1y). The first-order expansion gives (a+μ/2)/(2a). Re-read the PDF and label it as printed.
- *Claim as written:* Buyer's mathematical advantage over n days: (a + n·b)/(2a + n·b)
- *Evidence:* Mathematical advantage = E⁺/(E⁺+\|E⁻\|) with E⁺=μΦ(μ/σ)+σφ(μ/σ) and E⁺−\|E⁻\|=μ. Exact vs (a+μ)/(2a+μ): forward 1m 0.5718 vs 0.5632; cash 30d 0.7142 vs 0.6567; cash 1y 0.9628 vs 0.8055. Bachelier's form follows from approximating \|E⁻\|≈a. It agrees with the exact value only to first order: both are ½+μ/(4a)+O(μ²).
- *Correction:* Write it as '≈ (a+nb)/(2a+nb) (paper's first-order approximation, as printed)'. If a test is wanted, implement the exact E⁺/(2E⁺−μ) and test the paper form only as an approximation that is accurate for μ≪a.

**BA-10** · INCORRECT · §3.10, §9.4 · claim `M12`
- *Reviewer concern:* Should be F, not S: the exact relation is σ_N=Fσ_LN(1−σ²T/24+…) (verified: 0.99834 vs 0.99833 at σ=0.2, T=1). With carry the S-rule ratio is 0.953 (r=5%, T=1), so the convergence test fails unless b=0 or F is used.
- *Claim as written:* sigma_N ≈ S·sigma_LN; exact ATM match sigma_N = sigma_LN·S·(1 + O(sigma_LN²·T)); ATM ratio → 1 as σ²T→0
- *Evidence:* Undiscounted BS at ATM-forward is F(2Φ(σ√T/2)−1) = Fσ√T/√(2π)·(1−σ²T/24+…), so σ_N=Fσ_LN(1−σ²T/24+…). The exact ratio is 0.998336 vs the expansion's 0.998333 (σ=0.2, T=1). With carry (r=5%, T=1), the S-rule price ratio at K=F is 0.95282, and as σ→0 at fixed T it tends to S/F=e^{−rT}=0.95123, not 1. The F-rule gives 1.00167, and with the σ²T/24 correction 0.9999975. The S-rule converges only as (r−q)T→0 as well.
- *Correction:* §1.3, §2.3, §3.10 and §9.4: use σ_N ≈ F·σ_LN, with exact ATM-forward match σ_N=F·σ_LN·√(2π)(2Φ(σ_LN√T/2)−1)/(σ_LN√T) = F·σ_LN(1−σ_LN²T/24+O(σ⁴T²)). Define ATM as K=F, and compare both models on the same discounting. Run the §9.4 convergence test with F (or b=0).

**BA-11** · CAVEAT · §3.7 · claim `M13`
- *Reviewer concern:* Exact at m=0. h(m+h)/a² is 0.950 at \|m\|=0.3σ_T and 0.815 at 0.6σ_T, symmetric in m. The seed is poor for small h (30d h=10: 65 vs exact 47.27), so the Brent bracket must expand.
- *Claim as written:* Approximate law h·(m+h) ≈ a²; bracket seed m ≈ a²/h − h
- *Evidence:* h(−m)=h(m)+m (parity), so h(m)(m+h) is even in m. The law is exact at m=0. h(m+h)/a² is 0.9943 at 0.1σ_T, 0.9500 at 0.3σ_T, 0.8146 at 0.6σ_T and 0.5671 at 1.0σ_T. The seed a²/h−h at 30d is −35 vs −37.33 (h=50), 5 vs 4.91 (h=25) and 65 vs 47.27 (h=10). At 45d with h=10 it is 102.5 vs 67.76. The seed overshoots badly for small h.
- *Correction:* Label as '≈, accurate for \|m\|≲0.3σ_T'. Bracket the root by expansion (or bracket [−h, σ_T·Φ⁻¹-based bound]), not by the seed alone.

**BA-12** · CAVEAT · §3.3, §6.1 · claim `M14`
- *Reviewer concern:* Partly overstated. With scipy ndtr, relative error is ~eps·d² (4.7e-13 at d=−8, 5e-11 at d=−30), with failure only near d≈−38 (underflow). The erfcx form holds to ~1e-13 throughout. Use it, but the 1e-12 absolute identity tests are unaffected.
- *Claim as written:* deep OTM: catastrophic cancellation in (F−K)Φ(d)+σ_Tφ(d); use erfcx for \|d\|≳8
- *Evidence:* Against an mpmath 50-digit reference, the naive (F−K)·ndtr(d)+σφ(d) has relative error 6.4e-14 at d=−5, 4.7e-13 at d=−8, 3.3e-12 at d=−15, 5.1e-11 at d=−30 and 1.6e-10 at d=−37. It fails at d≈−38, from subnormal underflow. The cancellation is ~1/d² relative, not 'catastrophic'. The erfcx form σφ(d)[1+d√(π/2)·erfcx(−d/√2)] holds to ≤2.3e-13 down to d=−37 but also fails at −38 through φ(d) underflow. The same 1+d·M(d) cancellation is still present, merely better conditioned. Absolute-price tests at 1e-12 are unaffected.
- *Correction:* Reword to 'relative accuracy degrades ~eps·d²; use the erfcx/Mills-ratio form, and a log-price for \|d\|≳37'. Deep-ITM (d≫0) has no cancellation.

**BA-13** · CAVEAT · §6.5 · claim `M15`
- *Reviewer concern:* This is the standard Brownian-bridge maximum law and is correct. Clarify that an endpoint ≥ c counts as touched (prob 1), not 'clip at 0'.
- *Claim as written:* p_cross = exp(−2·(c−x_i)·(c−x_{i+1})/(σ_N²·Δ))
- *Evidence:* Standard Brownian-bridge maximum law: P(max≥c \| x_i, x_{i+1}<c) = exp(−2(c−x_i)(c−x_{i+1})/(σ²Δ)) (e.g. Glasserman 2004 §6.4). Fine-grid bridge MC gives 0.4311 vs 0.4493 by formula; the formula with the BGK 0.5826σ√δ shift gives 0.4342, so they agree up to the expected discrete bias. The spec's 'clip at 0 when either endpoint ≥ c' is wrong as worded. With both endpoints above c the unclipped formula gives 0.852 instead of 1, and with one above it exceeds 1.
- *Correction:* p_cross = 1 if max(x_i, x_{i+1}) ≥ c, else exp(−2(c−x_i)(c−x_{i+1})/(σ_N²Δ)).

**BA-14** · CAVEAT · §3.12 · claim `M16`
- *Reviewer concern:* Correct for zero-mean ABM (E\|X\|=σ√(2/π)=2k). Biased if the carry drift is not removed, because std demeans and mean\|·\| does not.
- *Claim as written:* k_hat = mean(\|ΔX\|)/2 per √day; consistency mean(\|ΔX\|)/2 ≈ std(ΔX)/√(2π)
- *Evidence:* E\|X\|=σ√(2/π) and 2k=2σ/√(2π)=σ√(2/π), so k_hat=mean\|ΔX\|/2 and the consistency check std/√(2π) are correct for zero-mean data. Drift bias: with the paper drift (0.264c/day vs σ=12.5) the ratio is 1.00013 (negligible). With 5c/day it is 1.066, because std demeans and mean\|·\| does not. A further unit issue: on trading-day differences (Δt=365/307 calendar days), mean\|ΔX\|/2 estimates a₁=5.449, not k=5 (MC: 5.4493 → 4.9976 after ÷√(365/307)).
- *Correction:* Demean (or remove the carry) before mean\|ΔX\|, and divide by √Δt in the same day-unit as k: k_hat = mean\|ΔX−mean ΔX\|/(2√Δt).

**BA-15** · ADDITIONAL (M) · §3.9 'Supporting outputs: P(profit \| no touch) = ∫_0^c p_abs dx'
- *Issue:* ∫_0^c p_abs dx = 2Φ(u)−Φ(2u)−½ is the JOINT probability P(no touch, X_T>0), not a conditional probability. At c=a it is 0.02253 vs a conditional of 0.07267. At c=2a it is 0.13033 vs 0.22664.
- *Correction:* Label it P(no touch ∧ X_T>0). The conditional is that value divided by (1−P_touch) = 2Φ(u)−1.

**BA-16** · ADDITIONAL (M) · §3.12 / §6.7 (k_hat units)
- *Issue:* 'per √day' is ambiguous between trading and calendar days. The paper's k=5 is per √calendar-day (a₁=5.45 for one trading day). Applying mean\|ΔX\|/2 to trading-day differences recovers 5.45, not 5.
- *Correction:* k_hat = mean\|ΔX\|/(2√Δt) with Δt=365/307 calendar days for paper data. Make the Δt argument mandatory in calibration.py.

**BA-17** · ADDITIONAL (M) · §3.11 cash drift '25n/30'
- *Issue:* The coupon is 300c/yr (25c per calendar month, not per 30 days). 25n/30 gives 304.2 at n=365 (P=0.898, rounds to 0.90), which contradicts §9.6's drift 300 (P=0.895).
- *Correction:* drift_cash(n) = 300·n/365 (gives 24.66 at 30d, P=0.640, and 300 at 1y, P=0.895).

**BA-18** · ADDITIONAL (M) · §3.10 / §3.6 / §6.2 (discounted variant)
- *Issue:* Greeks and inversion are given only for the undiscounted form. With C=DF·C₀: theta (F fixed) = r·C − DF·σ_Nφ(d)/(2√T), and rho (F fixed) = −T·C. The ATM closed-form implied vol σ_N=C·√(2π/T) must use C/DF. With spot input and carry, theta also picks up ∂F/∂T.
- *Correction:* Specify discounted Greeks and use σ_N = (C/DF)·√(2π/T) in implied_normal_vol when discounted=True.

**BA-19** · ADDITIONAL (L) · §9.6 'forward 1-month (nb = 7.91 ...)'
- *Issue:* 30·b = 30·0.264 = 7.92, not 7.91. The probability is unaffected at 2 dp (0.5459 either way), but a hard-coded 7.91 is inconsistent with b.
- *Correction:* Compute nb = n·b in code. Keep 7.91 only as an 'as printed' annotation if the PDF shows it.

**BA-20** · ADDITIONAL (L) · §9.5 calls-of-more n=2 'r ≈ 0.6918a'
- *Issue:* The exact value is 0.691904a (rounds to 0.6919).
- *Correction:* r₂ = 0.69190·a.

**BA-21** · ADDITIONAL (L) · §3.9 / §9.5 'E⁺(a) = 0.6975·a'
- *Issue:* The exact value is 0.697560a, which rounds to 0.6976. It passes ±0.0005, but the stated digit is truncated.
- *Correction:* E⁺(a)=0.69756a, E⁺(2a)=0.94116a. Tighten the tolerance to 1e-6 against the closed form.

**BA-22** · ADDITIONAL (L) · §9.3 'truncated mean grows ∝ √T'
- *Issue:* This holds only asymptotically for T≫c²/σ_N². ∫_0^T τf dτ/√T is 0.167 at T=c²/σ², 0.521 at 10, 0.702 at 100 and 0.788 at 1e4, approaching 2c/(σ_N√(2π))=0.798.
- *Correction:* Assert ∫_0^T τf(τ)dτ/√T increases monotonically toward 2c/(σ_N√(2π)). Do not assert a fixed proportionality at moderate T.

**BA-23** · ADDITIONAL (L) · §9.2 'Homogeneity: C(F+s, K+s) = C(F, K)'
- *Issue:* This is translation invariance, not homogeneity. The model also has true degree-1 homogeneity, C(λF, λK, λσ_N, T) = λC, which is not tested.
- *Correction:* Rename it to translation invariance and add the scaling-homogeneity identity test.

**BA-24** · ADDITIONAL (L) · §3.11 'true price (m days ahead) = quoted price + m·b'
- *Issue:* The symbol m clashes with m (prime foot / relative strike) used throughout §3.0 and §3.7, inviting a variable mix-up in carry.py vs primes.py.
- *Correction:* Use j (or n) for days-ahead in §3.11.

**BA-25** · ADDITIONAL (L) · companion ref docs/papers/1900-bachelier-theory-of-speculation.md:379 (B12 mode)
- *Issue:* States the mode is 't/5 when c = 2a'. The correct value is 2T/(3π) = T/4.71, which the spec §3.8 has right. The ref is internally inconsistent with its own next line.
- *Correction:* Delete 't/5'. Keep 2/(3π) ≈ 1/4.71.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| dlab has one pricing contract price(option, mkt, **model_params) -> PricingResult | partly | Object contract only at api.price(option, market, model=, greeks=, **params) (api.py:25-31); model modules are functional (black_scholes.py:37-46) |
| models/monte_carlo.py currently generates GBM/Euler paths; shared path engine with extension point | partly | monte_carlo.py:32,134 exact GBM only; Euler only in heston.py:167; no generic engine |
| Reuse core.instruments.Option with negative strikes allowed | false | instruments.py:26-27 raises on strike ≤ 0 |
| Existing parity/convergence test harness | partly | test-local _parity_gap (test_pricing_core.py:19-21); diagnostics.rational_bounds_report parity (diagnostics.py:61-65) |
| vol/implied.py returns NaN + reason matching rational-bounds pattern | partly | implied.py:34-53 returns bare NaN, no reason diagnostic; BS-only, scalar S/T/r/q |
| Existing 43+ tests; 'all existing dlab tests still green' | partly | 43 collected (42 test functions + parametrize at test_models_and_statarb.py:53), but 4 currently fail in test_measures.py (np.trapezoid) |
| Companion reference quant_foundations_reference.md §1.0–§1.9 with B1–B14 labels | partly | Renamed to docs/papers/1900-bachelier-theory-of-speculation.md; sections §1.0–§1.8 + unnumbered notes; B1–B14 at lines 257-400 |
| dlab has merton_1973_reference.md and drafted SPEC_black_scholes_1973.md; reference files for Heston, SABR, rough vol | partly | Now docs/papers/1973-merton-rational-option-pricing.md etc. (CHANGELOG mapping); specs/SPEC_black_scholes_1973.md exists |
| Sandbox #%% figure scripts / prototype location | false | no sandbox/ folder locally |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- §3.7 prime series m²/(2πa) and a cubic term are wrong; the correct series is a − m/2 + m²/(4πa) − m⁴/(96π²a³). The companion ref B10 carries the same error.
- §3.13/§9.5 n=3 root: u* is stated as 0.43670 with r≈1.0946a; exact values are 0.436327 and 1.093709a.
- §3.11 cash drift 25n/30 conflicts with §9.6 cash 1y drift 300 (304.2 would give 0.898, i.e. 0.90). The companion ref says nb=96 for 1y, which is inconsistent with 0.89.
- §3.0/§9.6 b₁=0.313 vs exact 0.3139 (rounds to 0.314); a₃₀ is used as 27.38 (truncated) vs 27.386.
- §3.9 'P(profit \| no touch)=∫_0^c p_abs dx' is a joint probability, not a conditional one.
- §3.10/§9.4 BS bridge uses S·σ_LN; F·σ_LN is correct, and with carry the S-rule test cannot converge to 1.
- §3.11 advantage formula (a+nb)/(2a+nb) is presented without noting that it differs from the exact E⁺/E\|X\|.
- §3.12 std (demeaned) vs mean\|ΔX\| (not demeaned): drift handling is inconsistent unless ΔX is carry-adjusted.
- §5 signature price(option, mkt, *, discounted) omits DESIGN's mandatory greeks flag and does not match the functional model-module convention plus api dispatcher.
- §5 replication.py comment 'returns DataFrById?' is a leftover typo.
- §7 Proposed 2 is self-contradictory/undecided ('default off ... default on?').
- §6.2 bound 'intrinsic + sigma_max-cap': the normal model has no finite price upper bound, so the bracket must expand. The existing _HI_MAX=10 is lognormal-scale.
- Spec phases 1–4 collide with ROADMAP phase numbering (ROADMAP Phase 2 = vol/calibration, 3 = exposure engine).
- Spec cites old reference filenames (quant_foundations_reference.md, merton_1973_reference.md), now under docs/papers/.
- Companion ref (§1.5) says option frequencies are 'approximately independent of horizon' for fixed premia; the model shows strong horizon dependence (p_ex 0.886→0.635 from 10d to 45d for h=50). The spec rightly restricts the test to 30d.
- Conflict with code: Option strike>0 validation (instruments.py:26-27) vs negative-K requirement.
- Conflict with code: Market.sigma/scenario_grid lognormal-decimal semantics vs σ_N price units (market.py:14,23-34).
- Conflict with code: rational_bounds_report limited-liability bounds (diagnostics.py:40-42,52-54) are violated by legitimate Bachelier prices.
- Conflict with code: dlab BSM is discounted and spot-space; the spec's default is undiscounted forward-space, so parity and exposure numbers are not comparable without U2/U3.
- Conflict with code: the B-L cross-test depends on measures.py np.trapezoid, which is broken on numpy 1.26 (the pyproject floor).

### Claims verified correct (usable as validation targets)

- `M5` (§3.8, §9.3): mode τ*=c²/(3σ_N²) (=T/(6π)≈T/18.85 at c=a; 2T/(3π)≈T/4.71 at c=2a); median ≈2.1981c²/σ_N²; median/mode≈6.59; ∫_0^T f = P_touch
- `M8` (§9.6): Median spread 1 month ±46c (0.674490·5√(2π)·√30=46.3); 1 trading day ±9c (9.2)

## MK — Markowitz 1952

Spec: `specs/SPEC_markowitz_1952.md` · Plan phase(s): P8

### Verified corrections

**MK-01** · CAVEAT · §3.5, Alg D validation · claim `M2`
- *Reviewer concern:* VERIFIED. V(B/A) = 1/A algebraically. D > 0 follows from Cauchy-Schwarz in the Σ⁻¹ inner product and needs Σ PD. Note: this 'GMV' is the unconstrained one; §3.3 and Alg C's E_GMV is the long-only one. Tests must not mix them.
- *Claim as written:* x_gmv = Σ⁻¹1/A; E_gmv = B/A; V_gmv = 1/A; D > 0 when μ is not proportional to 1
- *Evidence:* x_gmv=Σ⁻¹1/A gives 1'x=1, E=B/A and V=1'Σ⁻¹ΣΣ⁻¹1/A²=1/A. Numerically \|ΔV\|=1.3e-18 and \|ΔE\|=6.9e-18. Also V(B/A)=(B²/A−2B²/A+C)/D=(AC−B²)/(AD)=1/A. D>0 follows from Cauchy-Schwarz in the Σ⁻¹ inner product ((1'Σ⁻¹μ)² ≤ (1'Σ⁻¹1)(μ'Σ⁻¹μ), with equality iff μ∝1) and needs Σ PD. Caveat: the symbol E_GMV in Alg D's validation (line 229) means the unconstrained B/A, but in §3.3 and Alg C it means the long-only GMV.
- *Correction:* Rename the unconstrained quantities, e.g. E_gmv_unc=B/A and V_gmv_unc=1/A, and keep E_GMV for the long-only problem. The two agree only when x_gmv_unc ≥ 0.

**MK-02** · CAVEAT · §3.6 · claim `M3`
- *Reviewer concern:* VERIFIED (grid argmin 0.80488 vs formula 0.804878; ρ=−1 case consistent). w* is unconstrained and can exceed 1: σ₁=0.1, σ₂=0.3, ρ=0.6 gives w*=1.125. The long-only baseline therefore needs a clip to [0,1]. The denominator is zero when σ₁=σ₂ and ρ=1.
- *Claim as written:* w* = (σ₂² − ρσ₁σ₂)/(σ₁² + σ₂² − 2ρσ₁σ₂); ρ=1 ⇒ σ_p=\|wσ₁+(1−w)σ₂\|; ρ=−1 ⇒ riskless at w=σ₂/(σ₁+σ₂)
- *Evidence:* Setting d/dw σ_p² = 2wσ₁² − 2(1−w)σ₂² + 2(1−2w)ρσ₁σ₂ = 0 gives the stated w*. Grid argmin for σ=(.2,.3), ρ=.4 is 0.804878, matching the formula. For σ=(.1,.3), ρ=.6, w*=1.125. With ρ=−1, the variance at w=σ₂/(σ₁+σ₂) is 6.9e-18. Two caveats. (i) w* is the unconstrained minimizer. σ_p² is a convex quadratic in w, so the long-only GMV is clip(w*,0,1). (ii) 'ρ=1 ⇒ no diversification benefit' holds only for w∈[0,1]. For ρ=1 and σ₁≠σ₂ the formula gives w*=σ₂/(σ₂−σ₁) (=3 for σ=(.2,.3)), a riskless short-sale portfolio with σ_p=3e-16. The denominator is Var(R₁−R₂), which is zero iff σ₁=σ₂ and ρ=1.
- *Correction:* State that w* is unconstrained, and that the long-only GMV weight is clip(w*,0,1). Restrict the ρ=1 'no benefit' remark to 0≤w≤1. Guard the case σ₁²+σ₂²−2ρσ₁σ₂=0, where every w gives the same σ_p.

**MK-03** · CAVEAT · §3.4; §3.9.2; Alg E ('3×3 KKT') · claim `M6`
- *Reviewer concern:* VERIFIED: tangency points for 9 values of E₀, minus X̄, have rank 1. Labelling inconsistency: the Hessian is 2×2 but the KKT system with one multiplier is 3×3. §3.4 says 2×2 and Alg E says 3×3.
- *Claim as written:* Critical line is a straight line through X̄; 'solve ... (2×2 KKT system; closed form ...)'
- *Evidence:* For each E₀ I solved the reduced equality-constrained QP, [H g; g' 0][X; ν] = [−b; E₀−μ₃]. The 9 tangency points minus X̄ have singular values [2.65, 2.0e-16], so they have rank 1: the locus is a straight line through X̄. This is the standard result that the minimizer is affine in the right-hand side of the equality-constrained QP. The labelling is inconsistent: line 108 says '2×2 KKT system', while Alg E (line 233) says '3×3 KKT'. With 2 variables and 1 multiplier the system is 3×3. The 2×2 solve gives X̄ (unconstrained), or the critical line after eliminating the multiplier.
- *Correction:* Line 108: '3×3 KKT system (2 weights + 1 multiplier), or equivalently X(E₀) = X̄ + t(E₀)·H⁻¹g with t = (E₀ − E(X̄))/(gᵀH⁻¹g)'.

**MK-04** · CAVEAT · §3.4 · claim `M7`
- *Reviewer concern:* The precise condition is that the reduced 2×2 Hessian is PD, i.e. there is no nonzero zero-sum d with dᵀΣd=0. Σ can be singular while ellipses remain well defined. Checked: R₂=2R₁ gives eig(Σ)=[0, .04, .05] but eig(H)>0. The geometry module must not reuse the Σ⁻¹ cond guard.
- *Claim as written:* Isovariance curves are concentric ellipses centered at X̄ '(requires no two distinct portfolios perfectly correlated — footnote 12 condition)'
- *Evidence:* Concentric ellipses need the reduced Hessian H=ZᵀΣZ to be PD, i.e. no nonzero zero-sum d with Σd=0. Equivalently, no two distinct budget portfolios have returns that differ only by a constant (ρ=+1 and equal variance). The spec's condition 'no two distinct portfolios perfectly correlated' (line 106) is sufficient but not necessary. If Σ is PD it holds automatically. Counter-example where it fails yet the ellipses survive: R₂=2R₁, R₃ independent. Then eig(Σ)=[0,.04,.05] but eig(H)=[.0063,.2537] > 0, so the ellipses are fine and centered at the riskless point (2,−1). A duplicate column R₂=R₁+c gives eig(H)=[0,.2], which is degenerate.
- *Correction:* Replace the condition with: 'requires ZᵀΣZ ≻ 0, i.e. no nonzero zero-sum d with dᵀΣd = 0 (no two distinct portfolios whose returns differ by a constant)'. Test eig(H) in geometry.py rather than cond(Σ), and do not reuse the §3.9.5 Σ⁻¹ guard there.

**MK-05** · CAVEAT · §2.3, §4 Fig 7, §9.3.1 · claim `M8`
- *Reviewer concern:* Correct: V(λ) = V[1 − 2λ(1−λ)(1−ρ)]. Test-design flaw: with rank-1 Σ=vvᵀ and mixed-sign v, two equal-V portfolios can be perfectly NEGATIVELY correlated, so V falls strictly. Example: v=(.2,−.1,.15) gives ρ=−1 pairs reachable long-only. The test must use same-sign v or assert ρ=+1 explicitly.
- *Claim as written:* Footnote 12: V(λP′+(1−λ)P″) ≤ V for equal-V P′, P″; equality iff perfectly correlated; test with 'a rank-1 perfect correlation Σ'
- *Evidence:* With equal variance V, V(λ)=V[λ²+(1−λ)²+2λ(1−λ)ρ]=V[1−2λ(1−λ)(1−ρ)], so equality on (0,1) holds iff ρ=+1. The test design is flawed. Rank-1 Σ=vvᵀ with v=(.2,−.1,.15): x=(2/3,1/3,0) and y=(0,1,0) are both long-only with V=0.01 and ρ=−1, and V(½)=0.0 (V(¼)=V(¾)=0.0025). So the 'perfect correlation' branch fails. With same-sign v=(.2,.1,.15), x=(0,.5,.5) and y=(.25,.75,0): V stays 0.015625 for all λ, which is the intended equality branch.
- *Correction:* §9.3.1, line 312 and Fig 7 (line 153): 'equality iff ρ(P′,P″) = +1'. In the rank-1 test use v with entries of one sign, or assert xᵀv·yᵀv > 0. Also add a ρ=−1 case that asserts V(½)=0.

**MK-06** · CAVEAT · §9.3.7 · claim `M9`
- *Reviewer concern:* Trivially true for ANY added asset, because zero weight stays feasible, so the test is weak. Stronger exact oracle: V_new = 1/(1/V_old + 1/σ²_new). VERIFIED for both unconstrained and long-only (agreement to 1e-17).
- *Claim as written:* Adding an uncorrelated finite-variance asset never increases V_GMV
- *Evidence:* The claim is true but weak. Since x_new=0 stays feasible, V_GMV can never rise for any added asset. There is an exact oracle when the new asset is uncorrelated (block-diagonal Σ). Unconstrained: A_new = A_old + 1/σ², so V_new = 1/(1/V_old + 1/σ²). Long-only: write x=(αy, 1−α); the minimum is min_α α²V_old + (1−α)²σ², with α=σ²/(V_old+σ²) ∈ (0,1), which gives the same formula. Numerical check (N=4→5, exact active-set enumeration): long-only 0.0029357437927227 vs 0.0029357437927227; unconstrained 0.002934337524502689 vs 0.002934337524502689.
- *Correction:* Assert V_new = 1/(1/V_old + 1/σ²_new) to a relative tolerance, both unconstrained and long-only, instead of a monotonicity check.

**MK-07** · CAVEAT · §9.3.5, Fig 6 · claim `M10`
- *Reviewer concern:* True when Σ PD. Checked on a 6-asset warm-started sweep: monotone, min second difference > 0, six active-set changes found with w_tol=1e-8. Strictness can fail for singular Σ (non-unique GMV).
- *Claim as written:* Achieved V strictly increasing in E above E_GMV; second differences ≥ −tol; constant active set ⇒ single parabola
- *Evidence:* The long-only value function V(E) of a parametric convex QP is convex in E. If Σ is PD the GMV is unique, so V(E) > V(E_GMV) for E > E_GMV, and convexity then forces V to be strictly increasing. On a fixed active set V(E) is an equality-QP value, hence quadratic. Exact enumeration on a 6-asset universe with a 60-point grid: monotone, minimum second difference 1.1e-5 > 0, 5 active-set changes. SLSQP warm sweep with w_tol=1e-8: at default ftol, 2 of 60 points have active sets that differ from the exact ones; at ftol=1e-12, 0 differ. Caveats: (i) with singular Σ (the PSD clip floor defaults to 0) the GMV can be non-unique, so 'E_GMV' is ill-defined and strictness can fail; (ii) plain second differences are valid only on a uniform grid, and D5 bisection adds non-uniform points.
- *Correction:* Require Σ PD for the strict check, or start the branch at the maximum-E GMV. Test convexity with divided differences. Run corner detection only at a tight, specified ftol.

**MK-08** · INCORRECT · §8 Phase 2, §9.4, §3.9.1 · claim `M11`
- *Reviewer concern:* Tolerances are unit-dependent and the spec gives no solver tolerances. Measured on a 4-asset daily-scale Σ: default ftol=1e-6 reports SUCCESS with V error 3.2e-5 (~40% relative) and max weight error 0.44. ftol=1e-9 gives weight error 1.4e-3. ftol=1e-15 gives V error ~1e-17 but weights only ~2e-7 (3e-9 at annual scale). 1e-10 weight fixtures are infeasible with SLSQP. The spec must require Σ scaling (e.g. by trace/N), an explicit ftol, and relative tolerances.
- *Claim as written:* 'constrained solver matches analytic oracle to ≤1e-8 (V)'; 'store expected GMV weights/V to 1e-10'; SLSQP baseline
- *Evidence:* The tolerances are absolute and unit-dependent, and the spec gives no solver settings. Measured on a 4-asset daily-scale Σ (V_true=5.98e-5, exact GMV by active-set enumeration). Default SLSQP returns success=True after 1 iteration with relative V error 0.75 and max weight error 0.60. ftol=1e-9: weight error 4.1e-4. ftol=1e-12: 1.9e-5. ftol=1e-15: 7.1e-7. Annual scale (Σ×252), ftol=1e-15: weight error 1.1e-8. So '1e-10 weights' is unattainable against truth with SLSQP, and as a regression fixture it would be brittle across platforms. Weights are determined only to about √(ftol/λ_min). The V≤1e-8 target is reachable only with explicit tight ftol and scaling. The same flaw breaks the Phase 1 gate 'V_GMV ≤ 10k Dirichlet draws' (§9.3.4), because the default solve can sit far above the true minimum.
- *Correction:* Specify: (a) normalize Σ (e.g. by trace/N) and μ before solving; (b) explicit ftol (≤1e-12) and maxiter; (c) relative tolerances, e.g. \|ΔV\|/V ≤ 1e-8 and max\|Δx\| ≤ 1e-5 for SLSQP versus the analytic oracle; (d) generate regression fixtures from the analytic/KKT active-set solution, not from SLSQP output, or store them at about 1e-8.

**MK-09** · CAVEAT · Alg C Performance · claim `M12`
- *Reviewer concern:* Measured: N=100 takes 0.08 s per point and N=300 about 1.05 s per point (ftol 1e-12). A 50-point sweep at N=300 is therefore about 50 s. Plausible but slow; the claim needs to be quantified.
- *Claim as written:* 'N up to a few hundred is fine for SLSQP with warm starts'
- *Evidence:* Measured a cold SLSQP target-return solve with ftol=1e-12: N=100 took 0.33 s (57 iterations) and N=300 took 2.2 s (57 iterations). SLSQP's dense LSQ subproblem costs O(N³) per iteration. The extractor's warm-start figures (0.08 s and 1.05 s per point) are the same order. A 50-point sweep at N=300 is therefore about 1–2 minutes, so 'fine' is unquantified.
- *Correction:* State a budget, e.g. 'N≤100: <1 s/point; N≈300: ~1–2 s/point (~1–2 min per 50-point sweep); above that, use the cvxpy/OSQP backend'.

**MK-10** · CAVEAT · §7 Proposed D4 · claim `M13`
- *Reviewer concern:* Exact only for summed (log) returns. For simple returns with m=4bp, s=1%, k=252: k·m=0.1008 vs compounded 0.1060, and k·s²=0.0252 vs 0.0312. Efficient weights are invariant to the common scale, but reported E and V are not. Docstring must state the approximation.
- *Claim as written:* D4: annualize by 'scaling μ by k and Σ by k under i.i.d.'
- *Evidence:* Line 259 is transcribed faithfully. For i.i.d. simple returns, E_k=(1+m)^k−1 and V_k=((1+m)²+s²)^k−(1+m)^{2k}. With m=4e-4, s=0.01, k=252: k·m=0.1008 vs exact 0.10603 (Monte Carlo 0.10575), and k·s²=0.0252 vs exact 0.03119 (Monte Carlo 0.03118). Linear scaling is exact only for summed log returns. Under linear scaling the efficient weights are invariant, but the reported E and V are not, and exact compounding is a nonlinear map that does change weights.
- *Correction:* Document D4 as a first-order (log-return) approximation for simple returns. Optionally provide exact i.i.d. compounding: μ_i^k = (1+μ_i)^k − 1 and Σ_ij^k = ((1+μ_i)(1+μ_j)+σ_ij)^k − ((1+μ_i)(1+μ_j))^k.

**MK-11** · INCORRECT · §1.3 item 7, §5.3, Alg B · claim `M14`
- *Reviewer concern:* Mislabel: 1/Σx² is the effective number of holdings (inverse HHI). Meucci's ENB is the entropy of PC risk contributions. The measure is also ill-behaved for long/short weights.
- *Claim as written:* 'effective number of bets' (§1.3.7) implemented as effective_n = 1/Σxᵢ² (§5.3)
- *Evidence:* §1.3 item 7 (line 30) promises the 'effective number of bets', but §5.3 (line 182) and Alg B (line 211) implement 1/Σxᵢ². That is the inverse Herfindahl, i.e. the effective number of holdings. Meucci's (2009) ENB is exp(entropy) of risk contributions on uncorrelated (PC or minimum-torsion) factors. 1/Σx² ignores Σ altogether, which is exactly the 'count of holdings' measure the paper argues against. It is also ill-behaved for long/short: x=(2,−1) gives 0.2 < 1.
- *Correction:* Rename the measure to effective_n_holdings (inverse HHI). Either drop the ENB claim, or implement ENB = exp(−Σ pₖ ln pₖ) with pₖ the risk shares on PCA factors, labelled as a post-1952 extension.

**MK-12** · ADDITIONAL (H) · §3.4 'Efficient set' (line 109) and Alg E process (line 233)
- *Issue:* The path construction is wrong in the Fig. 3 regime (X̄ outside the triangle). The paper's own description is: start at the attainable min-V point on a boundary, move along that boundary until meeting l, follow l, then move along the boundary. 'Clip critical line to triangle, then walk boundary edges' omits the initial boundary leg. It can also return inefficient points. Exact active-set enumeration found sequences {1,3}→{1,2,3}→{2,3} (initial edge leg). Another example: l∩triangle spans E∈[0.0309,0.0484] while the long-only E_GMV=0.0589, so the whole clipped segment is inefficient.
- *Correction:* Build the path as the long-only critical-line (active-set) sequence for E from E_GMV(long-only) to max μ: possible initial edge, then l∩triangle restricted to E ≥ E_GMV(long-only), then edges to the max-E vertex. Equivalently, obtain the vertices by running the N=3 CLA.

**MK-13** · ADDITIONAL (M) · §9.3.3 (line 314); Alg C edge cases (line 221)
- *Issue:* Tie case: 'returns a maximizing vertex' is inefficient. With a tie in max μ, the efficient max-E portfolio is the min-variance mix of the tied assets, not a vertex (the paper's p.78 remark concerns the naive rule, not E-V efficiency). Example: μ=(.10,.10,.05), σ₁₁=σ₂₂=.04, σ₁₂=.002. The efficient endpoint is (.5,.5,0) with V=.021, versus V=.04 at either vertex. SLSQP at E=max μ also returns (.5,.5,0), so the specified test would fail.
- *Correction:* Tie case: the max-E endpoint is the GMV restricted to argmax-μ assets (the solution of the target-return QP at E=max μ). Flag the tie, and assert V ≤ V of every tied vertex.

**MK-14** · ADDITIONAL (M) · §3.9.3 (line 135); Alg A (lines 204, 206)
- *Issue:* Off-by-one: a demeaned sample covariance has rank ≤ min(N, T−1), so Σ is singular whenever T ≤ N, not only when T < N. Check: N=5 gives rank 3 at T=4, rank 4 at T=5 and rank 5 at T=6.
- *Correction:* Flag singularity when T−ddof < N, i.e. T ≤ N for ddof=1, and report the rank.

**MK-15** · ADDITIONAL (M) · §9.3.1 (line 312); §2.3 (line 58); §4 Fig 7 (line 153)
- *Issue:* 'Equality iff perfectly correlated' is ambiguous. For equal-V P′, P″ equality holds iff ρ=+1. ρ=−1 gives the strongest decrease (V(½)=0).
- *Correction:* Write 'iff ρ(P′,P″)=+1' everywhere.

**MK-16** · ADDITIONAL (M) · §9.3.4 (line 315); §8 Phase 1 acceptance (line 280)
- *Issue:* The test 'V_GMV ≤ V(x) for 10k draws' has no tolerance, and SLSQP settings are unspecified. At daily scale the default SLSQP GMV reported success with V 75% above the true minimum. The test can then fail spuriously or pass with a badly wrong GMV.
- *Correction:* Use V_GMV ≤ V(x)·(1+rtol), with Σ scaled and ftol specified. Also compare V_GMV to the exact KKT/active-set GMV.

**MK-17** · ADDITIONAL (L) · Alg A edge cases (line 206)
- *Issue:* 'Duplicate/perfectly-correlated columns … isovariance ellipses degenerate' is only half right. Columns that are equal up to a constant (or any zero-sum null vector of Σ) degenerate the ellipses. Perfectly correlated columns with unequal vols (R₂=2R₁) leave H PD, giving eig(H)=[.0063,.2537].
- *Correction:* Base the degeneracy flag on eig(ZᵀΣZ), not on rank(Σ) or on pairwise ρ=1.

**MK-18** · ADDITIONAL (L) · §3.6 (line 124)
- *Issue:* 'ρ=1 ⇒ no diversification benefit' holds only for w∈[0,1]. The unconstrained w* = σ₂/(σ₂−σ₁) gives σ_p=0 (e.g. w*=3 for σ=(.2,.3)).
- *Correction:* Add 'for 0≤w≤1 (long-only)', and note the riskless short-sale combination.

**MK-19** · ADDITIONAL (L) · Alg B Numerical (line 214)
- *Issue:* 'Symmetric Σ guaranteed upstream ⇒ V ≥ −tol' is a non-sequitur. Symmetry does not imply PSD; the PSD repair does.
- *Correction:* 'PSD (post-repair) Σ guaranteed upstream ⇒ V ≥ −tol'.

**MK-20** · ADDITIONAL (L) · §9.3.6 (line 317)
- *Issue:* An 'R² of linear fit = 1' regression of X₂ on X₁ is ill-posed when the critical line is vertical (X₁ constant, possible when (H⁻¹g)₁=0).
- *Correction:* Test that the second singular value of the centered tangency points is ≤ tol (observed 2e-16), and check the distance of X̄ to the fitted line.

**MK-21** · ADDITIONAL (L) · §9.3.5 (line 316) with D5 bisection (line 260)
- *Issue:* 'Second differences ≥ −tol' tests convexity only on a uniform E grid. Corner bisection makes the grid non-uniform.
- *Correction:* Use second divided differences, or check slope monotonicity.

**MK-22** · ADDITIONAL (L) · §3.7 S1 (line 127); Alg B (line 211); §5.3 portfolio_stats signature (line 182)
- *Issue:* Portfolio M₃ or skewness depends on co-skewness and cannot be computed from (μ,Σ). portfolio_stats(x, inputs) receives only MeanVarInputs, which may come from a precomputed (μ,Σ) with no panel. S1 also defines the raw third moment, while the spec reports standardized skewness.
- *Correction:* Pass the returns panel explicitly (or keep it in MeanVarInputs) and compute r_p = panel @ x. Return None when it is absent. State whether M₃ or skewness is reported, and the bias convention.

**MK-23** · ADDITIONAL (L) · Alg C step (2) (line 219), long_only=False path
- *Issue:* With long_only=False and no bounds, max feasible E is unbounded (the paper's footnote 4), so the 'efficient E-range' is undefined.
- *Correction:* Require bounds or a user-supplied E-grid when long_only=False, and raise otherwise.

**MK-24** · ADDITIONAL (L) · §8 Phase 2 acceptance (line 284); §5.3 pct_risk_contributions
- *Issue:* 'Two-asset formulas matched exactly' is not achievable in floating point. pct_risk_contributions is undefined when V=0 (zero-variance asset or ρ=−1 riskless mix).
- *Correction:* Use rtol ≈ 1e-12, and guard V=0 by returning NaN with a warning.

### Stale or inaccurate claims about the repository

| Claim in spec | Reality | Evidence |
|---|---|---|
| Companion reference file quant_finance_papers_reference.md | partly | renamed to docs/papers/1952-markowitz-portfolio-selection.md (CHANGELOG.md:40) |
| Reference file contains an assumptions deep-dive (A1-A8) and a model-selection guide; spec cites A1-A5 labels from it | false | docs/papers/1952-markowitz-portfolio-selection.md has a TL;DR and §1-6 only, with no A1-A8. docs/model-selection-guide.md has no Markowitz entry (grep). |
| Two-pillar architecture = Q-pricing pillar + P-measure return/risk pillar | partly | repo's Pillar 2 is statistical arbitrage (docs/statistical-arbitrage.md:5,138); there is no P return/risk pillar |
| Repo conventions: pip install -e ., tests via python -m pytest, git-ignored sandbox/ with #%% cells | partly | .gitignore has no sandbox/ entry; no sandbox/ dir; these conventions appear only in other specs, not in README/DESIGN; dlab is not pip-installed locally |
| numpy/pandas/scipy/matplotlib/pytest are the 'existing stack' | false | pyproject.toml:10 deps = numpy>=1.26, scipy>=1.11 only; DESIGN.md says numpy+scipy only; src/dlab/__init__.py:2 says 'numpy + scipy only' |
| tests/meanvar/ will run under 'python -m pytest' | false | pyproject.toml:18-19 testpaths=['src/dlab/tests'] |

### Reader-flagged inconsistencies (lower confidence; not independently re-verified)

- The spec's phase numbers collide with ROADMAP's. §1.1 uses ROADMAP numbering ('Phase 3 exposure engine', 'Phase 3.5'). §2.2 ('Phase 3 estimator hook'), §5.3 ('long_only=False ... Phase 3') and §4 ('Optional (Phase 4)') use the spec's own numbering. ROADMAP Phase 4 is event/expiry analytics.
- The A1-A8 assumption labels are used (A1, A2, A3, A4, A5) but never defined in the spec, even though the spec calls itself 'self-contained'. The referenced file does not contain them either.
- 'GMV' and E_GMV mean the long-only GMV in §3.3/Alg C but the unconstrained Σ⁻¹1/A GMV in §3.5/Alg D. X̄ (§3.4) is the unconstrained one.
- §1.3 says 'effective number of bets' but §5.3 implements effective_n = 1/Σx² (effective number of holdings).
- §3.4 says '2×2 KKT system' while Alg E says '3×3 KKT'.
- PSD warn rule: §3.9.3 warns only when the eigenvalue change exceeds tolerance, Alg A always warns with the magnitude. The 'raise' policy errors on any violation (Alg A) vs only a 'large violation' (§9.1).
- Shrinkage/factor stubs appear in the §5.2 module layout, implicitly Phase 1, but §8 lists them as Phase 3. §2.3 calls them 'not Phase 1 work'.
- §3.5 says the unconstrained parabola 'matches the paper's Fig. 6 shape', but Fig 6 shows connected parabola SEGMENTS (constrained).
- S1 per-portfolio skewness needs the returns panel, but MeanVarInputs from a (μ, Σ) pair has none, and portfolio_stats takes only (x, inputs).
- Phase 2 acceptance says two-asset formulas are 'matched exactly', which is unattainable in floating point. The 1e-10 weight fixtures are inconsistent with SLSQP accuracy.
- Conflict with existing code: pandas/matplotlib in the library vs the numpy+scipy-only rule (pyproject.toml:10, DESIGN.md, src/dlab/__init__.py:2, hedge_ratios.py:22-23 'pandas-free numpy arrays').
- Conflict with other specs: plots.py inside the library vs 'Plotting lives at the application layer' (specs/SPEC_bachelier_1900.md:345). Outputs carry no P/Q measure labels, although other specs require measure labels on every number.
- Conflict with existing code: tests/meanvar/ is outside pyproject testpaths. The module path is written 'dlab/meanvar' but should be src/dlab/meanvar.
- Conflict with repo process: a new subpackage outside the approved DESIGN.md layout. README requires DESIGN.md sign-off before generating repo Python.
- The doc-update target 'quant_finance_papers_reference.md' (§8 Phase 4, §10.5) is stale. It should be docs/papers/1952-markowitz-portfolio-selection.md plus INDEX.md.
- Status vocabulary: §8 says 'statuses OK' while §9.2 says 'converged'.

### Claims verified correct (usable as validation targets)

- `M1` (§3.5): A = 1ᵀΣ⁻¹1, B = 1ᵀΣ⁻¹μ, C = μᵀΣ⁻¹μ, D = AC − B²; V(E) = (A·E² − 2B·E + C)/D; x(E) = λΣ⁻¹1 + γΣ⁻¹μ, λ = (C − B·E)/D, γ = (A·E − B)/D
- `M4` (§3.4 (paper footnote 8)): V(X₁,X₂) = X₁²(σ₁₁−2σ₁₃+σ₃₃) + X₂²(σ₂₂−2σ₂₃+σ₃₃) + 2X₁X₂(σ₁₂−σ₁₃−σ₂₃+σ₃₃) + 2X₁(σ₁₃−σ₃₃) + 2X₂(σ₂₃−σ₃₃) + σ₃₃
- `M5` (§3.4 (G2)): Isomean: X₂ = (E₀−μ₃)/(μ₂−μ₃) − [(μ₁−μ₃)/(μ₂−μ₃)]·X₁
- `M15` (§3.3, §9.3.3): Feasible E range under P5 = [min reachable E, max μᵢ]; efficient branch [E_GMV, max μᵢ]; max-E portfolio = 100% in unique argmax μᵢ

## Phase 1 additions (2026-11-23)

Found while implementing plan Phase 1 (foundation correctness). Each item was proposed by the implementing agent
and then **independently re-verified** by a separate reviewer with its own code (CRR lattice, BAW with brentq,
Lewis and Gil-Pelaez Heston references, Lewis-Fourier and scipy-Poisson Merton references); the evidence below
is the reviewer's. Numbers about "HEAD" refer to the pre-Phase-1 code (commit `4414b2d`).

### New entries

**MS-26** · ADDITIONAL (M) · §3.6 Merton series truncation (extends MS-03)
- *Issue:* MS-03's corrected window around λ'T is still incomplete when the mean gross jump m = e^{μ_J+δ²/2} < 1. In Σ_k Poisson(k; λ'T)·BS(r_k, σ_k) the strike term equals e^{−rT}·Poisson(k; λT)·K·N(d2_k), so the K leg is weighted by Poisson(λT), which lies to the right of λ'T when m < 1 (to the left when m > 1).
- *Evidence:* S=K=100, T=1, r=.02, σ=.2, λ=100, μ_J=−.743, δ=.2: m=0.485294, λ'T=48.5294, MS-03 cap k_max=139. Poisson(100) cdf(139)=0.999908353 while Poisson(λ'T) cdf(139)=1.0. Lewis-Fourier put 97.861087306 (equal to the full scipy-Poisson series to k ≤ 500); the series truncated at 139 gives 97.852104 (error −8.98e−3), call error 1.2e−12. HEAD dlab returned put 69.71055 while reporting captured mass 0.9999999999993. The identity Poisson(λ'T)·e^{−r_kT} = e^{−rT}·Poisson(λT) holds to 3.2e−13 relative for k < 300.
- *Correction:* the summation window must cover both legs: k from the smaller of the two lower tail bounds (μ ∈ {λ'T, λT}) to max over μ of ⌈μ + 10√μ⌉ + 20; report the captured mass of both legs. Weights in log space (MS-03).

**MS-27** · ADDITIONAL (L) · §3.0 numerical Greeks h_T (refines the correction in MS-23)
- *Issue:* MS-23's h_T = min(1/365, T/2) no longer crosses expiry, but whenever h_T = T/2 (T ≤ 2/365) the central difference leaves a ≈ +3.4% ATM theta bias, because V ∝ √T near expiry.
- *Evidence:* BS call, S=K=100, r=.05, σ=.2, q=0, central FD with h=min(1/365, T/2) vs closed form: T=1/1460: −160.3143 vs −154.9370 (+3.47e−2); T=1/730: −114.0925 vs −110.2901 (+3.45e−2); T=1/365: −81.4090 vs −78.7203 (+3.42e−2); T=2/365: −58.2986 vs −56.3975 (+3.37e−2); puts +3.6% to +3.7%. With h_T = 0.01·T the errors are 1.2e−5. HEAD binomial LR theta (cap T/2) showed the same +3.5% at T ≤ 2e−4.
- *Correction:* any h_T ≤ 0.01·T for T > 0 (one-sided only at T = 0). dlab uses h_T = min(max(1e−4, 1e−3·T), 0.01·T) in every engine.

**MS-28** · ADDITIONAL (M) · §9 no-arbitrage bounds bullet (refines MS-16)
- *Issue:* MS-16's American upper bounds V ≤ S (call) and V ≤ K (put) fail with negative carry: the call bound when q < 0, the put bound when r < 0.
- *Evidence:* European put S=100, K=200, T=5, r=−5%, q=0, σ=80%: 201.212940 > K (CRR-1000 American 201.205890, equal to the European on the same lattice). European call S=100, K=50, T=5, r=5%, q=−10%, σ=20%: 125.937962 > S (CRR-1000 American = European = 125.937944).
- *Correction:* American call ≤ S·max(1, e^{−qT}); American put ≤ K·max(1, e^{−rT}) (supremum over stopping times of the discounted underlying or strike).

**MS-29** · ADDITIONAL (L) · §3.5 / §6.5 BAW critical-price seed (addendum to MS-07)
- *Issue:* MS-07 records that the code had no raise path, so the spec's "127/1728 raises" was unverifiable. There was one: for calls with bT + 2σ√T < 0, Haug's seed K + (S*∞ − K)(1 − e^{h₂}) is ≤ 0 and `black_scholes.price` raised on the first evaluation; for puts with bT − 2σ√T > 0 the seed is ~1e18–1e33·K and the first Newton update lands at S ≤ 0.
- *Evidence:* 3600-cell grid (S=100, K=S/x for x ∈ {0.5, 0.8, 1, 1.2, 2}; T ∈ {0.01, 0.25, 1, 5}; r ∈ {−5%, −1%, 0, 3%, 10%}; q ∈ {0, 2%, 12%}; σ ∈ {3%, 25%, 80%}; call/put; BAW/BjS) on HEAD: BAW raised in 55/1800 cells (45 calls, 10 puts, all σ=3%); BjS-1993 returned NaN in 38/1800 (all σ=3%); 180 cells fell below max(intrinsic, European) by more than 1e−9. Example: S=K=100, T=1, r=3%, q=12%, σ=3% has seed −102.89. The far-boundary cells quoted in MS-07 (S*/K = 57.71, 70.22, 74.32) do converge under the old Newton. The 127/1728 figure could not be reproduced.
- *Correction:* safeguarded root find (Newton, then Brent on an expanding bracket), NaN plus a diagnostic when no root exists. After Phase 1 the grid has 0 raises, 0 NaN and 0 bound violations.

**MS-30** · ADDITIONAL (M) · §3.4 explicit finite-difference stability (addendum to MS-06)
- *Issue:* positivity of the explicit scheme needs all three weights p_u, p_m, p_d ≥ 0. A guard on the centre weight alone, Δt(σ²/Δx² + r) ≤ 1, accepts advection-dominated cells (Δx > σ²/|ν|) that diverge or return plausible wrong prices. (Ignoring advection, von Neumann gives Δt(σ²/Δx² + r/2) ≤ 1, weaker than positivity by rΔt/2 — negligible in practice.)
- *Evidence:* at the centre-weight minimum n_time: n_space=401, S=K=100, T=1, r=.05, σ=.001: explicit −7.76e10 vs BSM 4.87706; n_space=41, T=.5, r=.05, σ=.005: put −1.52691 vs 0 and call 0.94389 vs 2.46901; n_space=201, T=2, r=.2, σ=.005: −3.70e172. 98 such cells on the reviewer's grid were accepted by the centre-weight guard.
- *Correction:* for the explicit scheme require p_u, p_m, p_d ≥ 0 (i.e. also Δx ≤ σ²/|ν|), and raise with the minimum n_time / n_space otherwise.

**ME-26** · ADDITIONAL (M) · §6.3 Theorem-2 gate (refines ME-08)
- *Issue:* ME-08's flat-curve gate "b ≥ r and r > 0" is sufficient but not exact. For flat r and q the American call equals the European iff q ≤ min(r, 0), and the put iff r ≤ min(q, 0): then S e^{−qτ} − K e^{−rτ} ≥ S − K for every S ≥ K and τ ≤ T, so the European dominates intrinsic (this includes r = 0 with q ≤ 0, and q ≤ r < 0). For a call with r < q < 0 (put: q < r < 0) the exercise region is a bounded band and no single-boundary approximation applies.
- *Evidence:* 400-step CRR, K=100, S ∈ {60, …, 200}, T ∈ {.25, 1, 3}, σ ∈ {.2, .5}: max|American − European| = 0 for calls at (r, q) = (−2%, −3%), (−3%, −3%), (0, −2%) and puts at (−3%, −2%), (−3%, −3%), (−2%, 0); 6.2e−2 off the gate. Band: CRR-1000, K=100, r=−5%, q=−2%, σ=20%: at T=0.25 exercise is optimal at S=120, 150, 200 but not at 105 or 300; at T=2, S=120 the American is 22.5477 vs intrinsic 20 vs European 21.6368 (closed form).
- *Correction:* use the exact gate above for flat rates (with a curve, ME-08's max_t P(t,T) ≤ 1 condition governs); in band regimes return NaN plus a diagnostic or route to a lattice.

### Clarifications to existing entries (no new id)

- **HP-18:** the 0.128 and 0.094 errors are those of the spec's proposed GL(128 nodes, u_max=200) at θ=v0=0.04, K=S=100 (r = 0 or 3%): −0.128 (κ=.5, ρ=.9) and +0.094 (κ=.3, ρ=.6). dlab's legacy GL(160, 200) gives +0.115 and +0.059; the error swings in sign and size with the node count (64: −2.22, 96: −0.85, 128: −0.13, 160: +0.115, 256: +0.015). The finding (uniform nodes miss the P₁ peak) stands.
- **MS-08 / plan §1.2 "−32% ATM at 1 hour":** with the MS-08 parameters (κ=2, θ=v0=.04, ξ=.4, ρ=−.7, r=3%, S=K=100) the legacy rule is −67% at one calendar hour (T=1/8760: 0.0284 vs 0.0854) and −32% at one trading-session hour (T=1/(252·6.5)).

### Stale or inaccurate claims found in Phase 1

| Claim | Where | Reality | Evidence |
|---|---|---|---|
| "the no-look-ahead Kalman init at hedge_ratios.py:165" | `specs/COMPONENT_CATALOG.md` RV.C06 "Existing code" line (not the RV spec); also the `CHANGELOG.md` 2026-07-14 entry | false at HEAD: β₀ and R came from a difference regression over the full sample | replacing only the data after t0=77 moved alpha[0] from 8.7429 to 172.43, moved β by up to 1.639 over t ≤ 77 and moved R from 0.5497 to 800066.58; fixed in Phase 1 (burn-in initialization) |
| the deep-leg blotter IV must be None because "implied_vol returns 0.0 at the lower bound" | `specs/COMPONENT_CATALOG.md` ~line 127 (DO structures) | stale after Phase 1: only a price exactly at the bound returns 0 (code `at_lower_bound`); a deep leg gets a `low_vega` σ | `dlab.vol.implied_vol(..., return_info=True)`; structures should report IV=None when the code is `low_vega` or `at_lower_bound` (plan Phase 4) |
| `feller_Q` is the Feller quantity | `specs/COMPONENT_CATALOG.md` lines ~2099 and ~2377 | the key held only 2κ*θ*; renamed `two_kappa_theta_Q`, with `feller_Q_margin` = 2κ*θ* − ξ² when `xi` is given | `dlab.measures.heston_p_to_q` (Phase 1) |

## Phase 3 additions (2026-11-23)

Found while designing plan Phase 3 (exposure & attribution engine). Each item was first measured by the
Phase 3 interface contract's critics with their own scipy-only oracle; at wave 0 the lead **re-measured every
number below** with the independent Phase 3 test oracle `src/dlab/tests/_p3_oracle.py` (generalized-BSM closed
form on scipy `ndtr`, validated against central finite differences of its own price in
`tests/infra/test_p3_oracle.py`; it never imports `dlab.greeks` or `dlab.models`), and `dlab.greeks.bsm` agrees to
every quoted digit. Notation: call unless stated, S = 100; ΔS in currency, Δσ absolute (0.01 = 1 vol point), Δt
in years (τ1 = τ0 − Δt); residual = full revaluation − Taylor; a slope is the least-squares fit of log\|residual\|
on log h (`dlab.tests._helpers.loglog_slope`). Level A = ΔΔS + ½ΓΔS² + νΔσ + ΘΔt; Level B = A + ρΔr + εΔq +
Vanna·ΔSΔσ + ½Volga·Δσ² + Charm·ΔSΔt (§3.6, with charm).

### New entries

**GP-24** · ADDITIONAL (L) · §9.3 #6, §8 Phase 2 acceptance (refines GP-09)
- *Issue:* GP-09's alternative criterion "slope 3 ± 0.15 of log\|res\| on log\|ΔS\| over ΔS = 2% → 0.25% of S" fails at a regular point. The fourth-order term is sign-asymmetric and still visible at the 2% end, so a down move fits below 2.85 on that window.
- *Evidence:* Level A pure-spot residual V(S+ΔS) − V(S) − ΔΔS − ½ΓΔS² (Δσ = Δt = Δr = Δq = 0), call, S = 100, τ = .25, at (σ .2, K 100, r = q = 0), (σ .2, K 105, r .05, q 0) and (σ .540370243444252, K 100, r = q = 0), up and down moves fitted separately (6 slopes). Over ΔS ∈ {1, .5, .25, .125}% of S the slopes are up/down 3.060/2.926, 2.949/3.044 and 3.007/2.993 (range 2.926–3.060). Over GP-09's {2, 1, .5, .25}% they are 3.110/**2.831**, 2.890/3.083 and 3.013/2.985: the σ = .2, K = S = 100, r = q = 0 down move fails. The 2%→1% halving ratios are 9.051/6.407, 6.950/8.800 and 8.123/7.858 (range 6.407–9.051), all within ±25% of 8.
- *Correction:* fit the slope over ΔS = 1% → 0.125% of S and assert 3 ± 0.15, or assert the 2%→1% ratio in [6, 10] (±25% of 8, GP-09). Keep GP-09's advice to avoid points where Speed ≈ 0.

**GP-25** · ADDITIONAL (L) · §3.6 Greek evaluation point 'avg', delta-convexity label (refines GP-04)
- *Issue:* GP-04 relabels the avg-mode quantity ½(Δ1−Δ0)ΔS as "gamma + ½vanna + ½charm". That label is complete only when r and q do not move. In general ½(Δ1−Δ0)ΔS = ½ΓΔS² + ½VannaΔSΔσ + ½CharmΔSΔt + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq + O(‖Δx‖³), with (call) ∂Δ/∂r = e^{−qτ}φ(d1)√τ/σ and ∂Δ/∂q = −τΔ − e^{−qτ}φ(d1)√τ/σ.
- *Evidence:* call, S = K = 100, τ = .25, r = .05, q = .02, σ = .2; move h·(ΔS 2, Δσ .02, Δt 5/365, Δr .01, Δq 0), h ∈ {1, .5, .25, .125}. ½(Δ1−Δ0)ΔS minus the GP-04 label is 1.628e−3, 1.408e−3, 4.822e−4, 1.371e−4: window slope 1.22, which is pre-asymptotic (1.95 on h = .125 → .015625, i.e. second order); with Δq = .0005h the window slope is 1.10. Minus the full label above the miss is third order (slope 2.98 on both paths). On the §6 avg-mode path h·(2, .02, 5/365, .001, .0005) the rate/dividend part is too small to see on the window: the GP-04-label miss there has slope 3.25 (full label 2.98), so tests on such paths cannot detect the label gap.
- *Correction:* report ½(Δ1−Δ0)ΔS as an informational quantity with the full label "gamma + ½vanna + ½charm + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq". The GP-04 label is exact to second order only when Δr = Δq = 0. Where Δr and Δq are small, assert the label text rather than a numeric gap.

**GP-26** · ADDITIONAL (M) · §8 Phase 1 acceptance "Level B residual smaller than Level A in documented cases" (refines the GP reader flag on §9.6)
- *Issue:* The criterion holds on joint (S, σ) moves with Δt = 0 at small moves. It fails for realistic one-day moves: once Δt > 0, Level B is only second order (GP-16: it omits veta·ΔσΔt and ½Θ_tt·Δt²), and it loses to Level A on many rays. §9.6 rows 2 and 3 are counterexamples.
- *Evidence:* call, S = 100, 16 rays h·(±2% of S, ±1 vol point) with Δr = Δq = 0 at (σ, K, τ, r, q) = (.2, 100, .25, 0, 0), (.2, 105, .25, .05, .02), (.3, 95, .5, .05, .02) and (.540370243444252, 100, .138793726912051, 0, 0). With Δt = 0, \|res_B\| < \|res_A\| on 13, 14, 15 and 16 of 16 rays at h = 1, .5, .25 and .125. With Δt = 1/365 (fixed) on the same rays: 12, 12, 10 and 9 of 16. §9.6 (S = K = 100, r = q = 0, σ = √.292 = 0.540370243444252, τ = .075/σ = 0.138793726912051, N = 100, Δt = 1/365), rows (+1, +.01) and (+5, +.01): full 61.7295027542 and 300.6585878377, Level A 61.8955529726 and 301.5910963124, Level B 61.9286708191 and 301.7622308585, i.e. Level B residuals −0.199 and −1.104 against Level A −0.166 and −0.933.
- *Correction:* assert the criterion only on the Δt = 0 rays at h = .125 (16 of 16), and report both residuals everywhere. Do not assert it at larger h or with Δt > 0, where it fails by design.

**GP-27** · ADDITIONAL (L) · §5.2 `MarketSnapshot` field `measure = "Q"`; §7.1 #8 "Greeks and implied vols are Q-measure quantities" (deviation record)
- *Issue:* A snapshot holds observed quantities. Spot and option marks are traded prices, and an implied vol has no measure of its own: it is the quoting convention of the price it inverts. A vol backed out of a traded mark is a traded quote; a vol backed out of a model price carries that model's label. Labelling the whole snapshot "Q" mislabels the marks, and §7.1 #8 holds only for model-implied vols.
- *Evidence:* the `dlab.vol.implied` module docstring ("Measure", Phase 1) states that the result carries no label and inherits the input price's measure (`traded` for a market quote, `Q-model:<id>` for a model price). The vocabulary of docs/conventions.md §4 has `"traded"` for observed quotes, and `OptionChainSnapshot.MEASURE = "traded"` (Phase 2) already labels chain quotes that way.
- *Correction (Phase 3):* `MarketSnapshot` has no `measure` field. `MarketSnapshot.MARK_MEASURE = "traded"` labels spot and marks, and IVs inherit the label of the price they invert. Model values, Greeks, Taylor and revaluation components carry the pricer's Q label (`"Q"`, `"Q-model:<id>"`); equity rows, marks and cash lines are `"traded"`; beta outputs carry the BookRow P label. Nothing in a snapshot is labelled "Q", and P and Q are never summed.

### Clarifications to existing entries (no new id)

- **GP-08:** at the unrounded parameters Level A row 1 is 47.1080494399, i.e. 47.10805 at 5 dp and **47.1080** at 4 dp (GP-08's evidence prints 47.1081). The rest of GP-08 stands as recomputed: full 47.0335339505, 61.7295027542, 300.6585878377, −445.0997366269, −384.0103139020; Level A 47.1080494399, 61.8955529726, 301.5910963124, −449.3921558840, −375.4546382202; A + vanna + volga 47.1080494399, 61.9681041618, 301.9593975723, −449.3921558840, −379.1861723148; true Level B (with charm) 47.0686160971, 61.9286708191, 301.7622308585, −448.9978224565, −378.7918388872.
- **MS-11:** the vendor '1% gamma' ΓS²/100 is **200×** (not 50×) the convexity P&L ½Γ(0.01S)², as BS-08 and DO-22 state: (S²/100)/(½·(0.01S)²) = 0.01/0.00005 = 200 for every S (checked numerically at S = 50, 100 and 4000).
- **GP-19:** the floating-point scale of the telescoping / efficiency error is the largest subset (or step-wise chain) value max_A \|V(A)\|·\|N\|, as GP-19's *Issue* says, and it can exceed max(\|V0\|, \|V1\|) by many orders of magnitude, so the *Correction*'s 1e-12·max(\|V0\|, \|V1\|) is not attainable in general. Evidence (Phase 3 review R2-F3, re-measured with `_p3_oracle` and `dlab.attribution.revaluation.shapley_attribution`): deep-OTM short-dated put, K = 41.3, (τ, S, σ, r, q) = (.037, 100, .2864, −.005, .03) at t0 and (.037 − 3/365, 97, .3037, .002, .028) at t1 (`tau_source="roll"`), N = 1: V0 = 8.848e−59, V1 = 1.373e−62, while the subset {S, σ at t1; τ, r, q at t0} is worth 3.843e−49; the Shapley efficiency error is 4.710e−66, i.e. 5.3e−8 of max(\|V0\|, \|V1\|) but 1.2e−17 of max_A \|V(A)\|. Correction: assert \|Σ components − N(V1 − V0)\| ≤ 1e-12·max_A \|V(A)\|·\|N\| (all 2^k subset values for Shapley, the chain values for step-wise); 1e-12·max(\|V0\|, \|V1\|) remains a valid test bound only for positions whose subset values are of the order of their endpoint values.

## Phase 4 additions (2026-11-24)

Found while designing plan Phase 4 (defined-outcome structures engine). Each item was first measured by the
Phase 4 interface contract's readers with their own scipy-only oracle; at wave 0 the lead **re-measured every
number below** with the independent Phase 4 test oracle `src/dlab/tests/_p4_oracle.py` (own BSM, CRR,
Leisen-Reimer, log-space Crank-Nicolson PDE, Merton series and Lewis-Merton, Lewis and Gil-Pelaez Heston;
validated in `tests/infra/test_p4_oracle.py`; it never imports `dlab.greeks` or `dlab.models`). Values
labelled "dlab" are dlab engine outputs measured against that oracle's references. DO-27, the DO-12
clarification and the passages marked *review round* were found in the Phase 4 review (findings R2-F1,
R2-F5, R3-01, R4-02) and measured with the same oracle. Notation: mock market
S0 = 745.38, r = 0.042, q = 0.0118 (continuous), T = 1 (`term_years`), m = 0.9889, strike ratios 0.01 / 1.00 /
0.90 of L = ref = S0 (K_d = 7.4538); skew marks σ(K) = max(atm − slope·ln(K/F)·atm, floor) with (atm, slope,
floor) = (0.16, 0.55, 0.09) and F frozen at S0·e^{(r−q)T} = 768.2338319210; FI = forward intrinsic
S·e^{−qT} − K_d·e^{−rT}; caps are decimal returns vs L unless stated.

### New entries

**DO-25** · ADDITIONAL (L) · §4 T3 reading ("down-spot/up-vol is where the long puts work")
- *Issue:* Under the F5 sticky-strike marks the package is net short vega at every T3 spot, so up-vol loses in every spot row, including down-spot. Only "up-spot/up-vol is where the short cap fights the rally" holds as a sign statement.
- *Evidence:* Ticket-B legs (7.39C+, 739.17P+, 665.25P−, 865.49C−) at 2026-07-18; spot 745.38; T = 307/365; r .042, q .0118; skew (.155, .55, .09) with F frozen at 745.38·e^{(r−q)T} = 764.5559833; 206 contracts (M·contracts = 20,600); independent closed form. At ds = −10% the P&L is −926,618.38 / −962,191.94 / −1,015,302.64 USD for dv = −3 / 0 / +3 vol points, and P&L(dv = −3) > P&L(0) > P&L(+3) in all 7 spot rows (ds = −10, −5, −2, 0, +2, +5, +10%). Package vega per share per 1.00 σ is −70.94 / −67.78 / −93.37 / −140.45 / −188.49 at ds = −10 / −5 / 0 / +5 / +10%. At −10% the short 90% put (665.25) is near the money and its vega outweighs that of the long 100% put (signed leg vegas −232.52 vs +222.31 per share).
- *Correction:* Read the corners as "short vega throughout: up-vol hurts at every spot, most on the upside". Tests pin cell values and the row ordering, never corner signs from the prose.

**DO-26** · ADDITIONAL (M) · refines DO-14 (correction "assertion \|C(K_d) − (S e^{−qT} − K_d e^{−rT})\| < 1e-6 in every pricer adapter"), DO-15 ("verify every engine's deep-leg price equals forward intrinsic") and the plan card `structures.pricing`
- *Issue:* (1) C(K_d) = forward intrinsic (FI) is a **negligibility assumption**, not an identity. The implied deep put C(K_d) − FI ≥ 0 is genuine value whenever the deep leg's vol is high or the model has a fat left tail, so a two-sided 1e-6 test against FI refuses correct prices. (2) A 1e-6 absolute tolerance is infeasible for the PDE engine: its error on the 1%-strike call is about 3e-3 at the T1 grid and depends on the carry, σ, T and the grid (see the evidence).
- *Evidence* (K_d = 0.01·S0; S0 745.38, r .042, q .0118; independent oracle and the repo Lewis oracle):
  - Genuine deep put C − FI from correct prices: BS at T 1, σ .16 / .5 / .8: 0.0 / 0.0 / 3.02e-8; BS at T 1, σ .9: 1.4022e-6; BS at T 1, σ 1.0: 2.2928e-5; mock LogMoneynessSkew (.16, slope 1, .09), σ(K_d) 0.901659: 1.4794e-6; Heston mock parameters (κ 2, θ = v0 .0256, ξ .5, ρ −.7), T 5: 1.8007e-6; Heston κ 1, θ .04, ξ 1, ρ −.9, v0 .04, T 1: 1.4712e-5; the same Heston at T 2: 8.8806e-4. dlab's adaptive Heston agrees with the Lewis oracle to ≤ 1.3e-12 at these points, and its deep put equals the residual to one ulp (call − put − FI is 0.0 at the ξ 1 points and ±1.1e-13 at the mock parameters).
  - T1 engine minus FI (all residual-vs-reference values are identical, because BS at σ .16 gives C − FI = 0.0 in float), dlab: BS 0; Merton 0.0; Heston adaptive 4.4e-12; CRR-801 4.06e-11; LR-801 5.17e-11; FDM CN 301×200, per strike, +3.3606e-3; FDM 401×200 +1.89e-3; FDM auto grid +1.89e-4; legacy Heston GL-160 −8.0345.
  - FDM 301×200 residual vs the BS closed form / (1e-5·S) at T 1 is +0.49 / +0.45 / +0.17 / −0.88 / −4.66 for σ .10 / .16 / .30 / .50 / .80, and −1.80 at σ .6 (residual −1.338641e-2). At T 307/365: σ .5 gives −0.71 and σ .6 gives −1.44. On the auto grid: T 1 σ .6 gives −0.88 (429×200), T 1 σ .8 gives −2.62.
  - *Review round (R2-F1; replaces the wave-0 reading "the error is scale-free in S and depends on σ, so 1e-5·S holds for σ√T ≤ 0.5 at 301×200 and σ√T ≤ 0.6 on the auto grid", which is wrong both ways):* the residual is the **spatial** truncation error of the log-space central differences on the deep (linear-in-S) call. To leading order eps = S·e^{−qT}·T·dx²·[(r − q)/6 − σ²/24], with dx = 2·max(5w, ln(S/K_d) + 3w)/(n_space − 1) and w = σ√T (the grid half-width rule), within 0.3% of the oracle PDE (worst \|residual − eps\| 7.5e-8·S over 8 points, r = q = 0 and q > r included). It is scale-free in S (T 2, σ .10: residual/S = +1.015085e-5 at S 100, 745.38 and 6000), does not move with n_time (301×200 +1.015, 301×1000 +1.014) and falls about 4× per doubling of n_space (601×200 +0.255, 1201×200 +0.065). Carry and T drive it, so σ√T alone does not bound it. At 301×200: T 2 σ .10 (σ√T 0.14) +1.015 (refused), T 2 σ .16 +0.96, T 3 σ .16 +1.51, T 5 σ .16 +2.69, T 1 σ .16 with r .08, q 0 +1.41, T 5 σ .16 with q 0 +4.25, T 5 σ .16 with r = q = 0 −0.76, and T .25 σ .9 (σ√T .45) −1.13 (refused). On the auto grid (dlab's grid size, oracle PDE on it): T .25 σ√T .6 −1.23 and T 7 σ√T .5 +1.43 (both refused), T 307/365 σ√T .8 −2.73. Validated domain at the mock carry (every point within 0.9 of the tolerance): 301×200 for 0.05 ≤ σ ≤ 0.5 and T ≤ 367/365 (worst −0.887 at σ .5, T 367/365); the auto grid for σ√T ≤ 0.5 with 0.25 ≤ T ≤ 5 (worst +0.871) and σ√T ≤ 0.6 with 1 ≤ T ≤ 5 (worst +0.899). Elsewhere, evaluate eps, raise n_space or flag.
  - *Review round (R2-F5; replaces "CRR-801 stays within 3.8e-9 of the BS closed form at every σ", true only for σ ≤ .8 at S0):* the lattice error is proportional to S, residual/S = c(σ√T), identical at S 100, 745.38 and 6000. CRR-801 at T 1: −5.06e-12 / −1.49e-10 / −5.56e-10 / −1.418e-9 at σ .8 / .9 / .95 / 1.0; LR-801: +1.54e-12 / +3.10e-11 / +4.32e-10 at σ 1.0 / 1.2 / 1.56. Against the absolute 1e-6 tolerance, CRR-801 holds at S0 to σ .95 (−4.14e-7; σ 1.0 gives −1.057e-6) but at S 6000 only to σ .9 (σ .95: −3.33e-6); LR-801 holds to σ 1.56 at S0 (+3.22e-7) but not at S 6000 (+2.59e-6). So the lattice domain shrinks as the price level grows.
  - With FDM's deep leg replaced by FI, the FDM cap is 16.222155% (+0.40 bp vs BS flat) instead of 16.219805% (+0.16 bp).
- *Correction:* Check the deep leg against an exact reference where one exists. `bs_iv` engines (closed form, lattice, PDE): compare with the BS closed form at the leg's σ, which includes the genuine deep put; tolerance 1e-6 absolute for the closed form and lattices (domain proportional to S, above), 1e-5·S for PDE grids (validated domain above, set by the carry, T, σ and n_space; outside it, raise n_space or use `on_deep_leg="flag"`). Model-parameter engines (series, characteristic function): compare with FI at 1e-6, stated as a negligibility assumption; a negative residual beyond tol is an arbitrage violation (engine error; DO-01), while a positive residual may be genuine model put value, so refuse by default and allow an explicit flag that records it. Always report the residual and the implied deep put, and run the check before any cap comparison. Keep the FDM deep leg engine-priced, so the method-check row measures the method.

**DO-27** · ADDITIONAL (M) · refines DO-16 (issue "the sign of dK/dσ equals sign(vega_C(K_plug) − [vega_P(K_a)σ_a − vega_P(K_b)σ_b]/σ_ATM)"); SPEC §3.9 bullet 1, §9 item 3
- *Issue:* DO-16's sign rule counts the cap call's vega in full (dσ_c/dσ_ATM = 1). Under the log-moneyness skew σ(K) = max(atm − slope·ln(K/F)·atm, floor) with F frozen, each leg's vol moves by dσ(K_i)/dσ_ATM = σ(K_i)/σ_ATM above the floor and by 0 on it. The DO-16 form therefore has the wrong magnitude everywhere and the wrong **sign** exactly where DO-16's own counter-example lives (the floor binding at the cap strike). *Review round (R4-02).*
- *Evidence* (mock market, T 1, skew (σ_ATM, .55, .09); oracle vegas per 1.00 σ per share; re-solve dK/dσ_ATM = central difference of oracle plugs, h = 1e-4):

| σ_ATM | plug | σ(K_plug) | exact form | DO-16 form | re-solve dK/dσ_ATM |
|---|---|---|---|---|---|
| 0.09 | 833.208022 | 0.09 (floor) | −168.03 | +35.51 | −1020.05 |
| 0.0925 | 830.757068 | 0.09 (floor) | −162.90 | +46.32 | −942.43 |
| 0.16 | 862.223119 | 0.149843 | +143.27 | +157.92 | +668.36 |

  The re-solve cap falls from 11.7830% to 11.3064% between σ_ATM 0.09 and 0.095 (DO-16's own grid), as the exact form predicts and the DO-16 form does not.
- *Correction:* With g(K, σ_ATM) = fixed(σ_ATM) − C(K, σ(K)) − m·ref and ∂g/∂K = −dC/dK > 0 (implicit function theorem), sign(dK_plug/dσ_ATM) = sign(vega_C(K_c)·ds_c − vega_P(K_a)·ds_a + vega_P(K_b)·ds_b), ds_i = σ(K_i)/σ_ATM above the floor and 0 on it (the deep leg's vega, about 1e-13, is omitted). The direction stays empirical, as DO-13 and DO-16 say; only the sign formula changes.

### Clarifications to existing entries (no new id)

- **DO-12 (review round, R3-01):** the bound "an xtol of 1e-6 gives a budget residual ≤ \|dC/dK\|·xtol ≪ 1e-8·S0" holds at the spec's S0 (745.38) only. Since \|dC/dK\| ≤ e^{−rT}, the residual bound e^{−rT}·xtol exceeds the budget tolerance 1e-8·ref below ref ≈ 100·e^{−rT} ≈ 96 (mock r, T 1). Repro (oracle; ref = L = spot = 1, m .96, flat σ .16, mock r, q, T 1): brentq at xtol 1e-6 stops with residual −7.186e-8, above 1e-8; the converged plug is 1.0599065729 (cap 5.990657%). Over a grid of T 0.25 / 0.5 / 1 / 2, σ .12 / .16 / .25 and 12 values of m in [0.95, 1.005] (110 cases with a root in the bracket), xtol 1e-6 leaves a residual above 1e-8·ref in 30 / 20 / 4 / 0 / 0 cases at ref 1 / 2 / 5 / 10 / 20, and xtol_eff (below) in none. Correction: run brentq at xtol_eff = min(xtol, ½·1e-8·min(ref, L)), which bounds the residual by e^{−rT}·½·1e-8·ref and the cap error by ½·1e-8; above ref = L = 200 xtol_eff is the requested 1e-6, so every Phase 4 anchor is unchanged.
- **DO-02:** since Phase 2 the FDM default grid is auto-sized (`n_space=None`) and gives plug 866.2904 / cap 16.221316% (+0.31 bp vs BS flat), so "default 401 gives 16.2202%" is stale; the T1 row needs `n_space=301, n_time=200` passed explicitly, one strike per call. Chain-vectorized error: puts at K = [K_d, S0, 0.9·S0, 866.0] in **one** `finite_difference.price` call at 301×200, minus the BS closed form, give 0.0 / −0.2547 / −0.0965 / +0.0815, while per-strike calls give ≈0 / −6.498e-3 / −9.371e-4 / −7.808e-4 (equal to the oracle PDE) and the chain on the auto grid gives −0.0 / −0.0143 / −0.0035 / +0.0018. The chain error depends on the K vector, because K_d widens the grid. Measured with dlab `finite_difference.price` against the oracle BS.
- **Phase-1 stale claim (deep-leg IV):** under BS at K_d = 0.01·S the deep call price equals the lower bound exactly in float, so `implied_vol` returns code `at_lower_bound` with σ 0.0 (Ticket-A inception: K 7.4538, T 1, σ_leg 0.567913; F5: K 7.39, T 307/365, σ_leg 0.550489; Merton likewise). `low_vega` arises only when an engine's deep price sits above the bound (CRR, Heston); FDM, 3.36e-3 above the bound, gives `ok`. Structures report `iv=None` for the deep leg in all cases.
- **DO-05:** the flat-16% variant in the evidence has per-leg deltas +0.988269 / −0.389438 / +0.174822 / −0.248284, total 0.525369 (plug 866.267118; d1 = −0.6706 at the plug, −0.670641 at K = 866.27), not −0.258 / 0.516. The skew correction (+0.988 / −0.390 / +0.189 / −0.241, Σ 0.546) stands (+0.988269 / −0.390106 / +0.188702 / −0.240562, Σ 0.546303).
- **DO-04 / DO-18 / DO-19 under owner decision D7:** the general plateaus are upside = (K_c − K_d + sleeve_T)/ref − 1, buffer = (K_a − K_d + sleeve_T)/ref − 1 and shift below K_b = (K_a − K_b − K_d + sleeve_T)/ref, with sleeve_T = (1 − m)·ref·e^{(r_s − e)T}. Mock skew, r_s = r = 4.2%, T = 1: sleeve_T = 8.62861482 (= 0.0115761·S0), giving 15.833257% / +0.157613% / +10.157613%. DO-04's 15.785644% / +0.110000% / +10.110000% are the r_s = 0 case.
- **DO-24 / DO-11 under owner decision D6:** Ticket-B terms: T 367/365; strikes 0.01 / 1.00 / 0.90 × 739.17; mock skew with F = spot·e^{(r−q)T}. Plug and caps by (pricing spot, budget) follow; the observed cap is 17.8291% vs ref and 17.0894% vs L (a 73.96 bp gap).

| spot | budget | plug | cap vs L | cap vs ref |
|---|---|---|---|---|
| 734.53 | m·ref | 845.8980 | 14.4389% | 15.1618% |
| 739.17 | m·ref | 836.4707 | 13.1635% | 13.8784% |
| 739.17 | m·L | 855.8137 | 15.7804% | 16.5117% |
| 734.53 | m·L | 869.1608 | 17.5861% | 18.3288% |

- **DO-06:** under the mock skew, fixed 751.890344, S·e^{−qT} 736.6362058 and C(1.01·S0) 54.7662251. Regimes by m: c* ≤ 0 iff m ≥ 1.00873426; the required credit is unattainable iff m ≤ 0.02046491; the plug lies below 1.01·S0 iff m ≤ 0.93526003. C(3·S0) = 7.8e-32, so upper-bracket expansion cannot trigger under the floored mock skew. Far-wing differences of C(K, σ(K)) underflow, so the refusal threshold of the marks pre-check is an increase above 1e-12·L rather than strict negativity.

## Phase 5 additions (2026-11-24)

Found while designing plan Phase 5 (model-free variance, Merton 1973, Black-Scholes 1973 corporate liabilities).
Each item was first measured by the Phase 5 interface contract's readers and critics with their own scipy-only
scripts; at wave 0 the lead **re-measured every number below** with the independent Phase 5 test oracle
`src/dlab/tests/_p5_oracle.py` (own BSM, CBOE strip, Merton (1976) series, hedging-accumulator closed form, own
discrete-hedge ledger, Merton (1973) Eq. 46 / 52 / 55 / 57 / 62, CRR with exercise-boundary capture, escrowed
CRR, Kim integral-equation boundary, BS-73 structural values and warrants; validated in
`tests/infra/test_p5_oracle.py`; it imports no `dlab` code beyond the repo's test oracles). Values labelled
"dlab" are read-only measurements of the pre-Phase-5 library. Id map at kickoff (next free ids BS-24, ME-27,
VS-24, MS-31, HP-30, DO-28): BS-24 → BS-24, BS-25 → BS-25. Market "G11" below: BS with S 100, T 0.5, r 0.05,
q 0.02, σ 0.2 (F = 101.511306461572).

### New entries

**BS-24** · ADDITIONAL (L) · v1 §4.2 hedging illustration ("$5 option, Δ = ½ at S = 15, K = 20; equity $5 → $4.25")
- *Issue:* The paper's dollar numbers cannot come from Black-Scholes with K = 20 and r ≥ 0. **Supersedes the M14 "Claims verified correct (usable as validation targets)" status in the BS section: M14 checked only the illustration's internal arithmetic, not that Black-Scholes can produce it.**
- *Evidence:* Δ = ½ at S = 15, K = 20 means d1 = 0, i.e. rT = ln(K/S) − σ²T/2, and then C = S·[½ − e^{σ²T/2}·N(−σ√T)], which increases with σ√T (Mills ratio). With r ≥ 0 it is therefore largest at r = 0: σ√T = 0.758528 gives C = 3.018648. A $5 call with Δ = ½ needs σ√T = 2.023057 and rT = −1.758699. Chosen illustration (r 5%, T 1): σ = 0.6894665655, C = 2.833937, Γ = 0.038575, equity S − 2C = 9.332126.
- *Correction:* Treat the numbers as illustrative (paper footnote 4). Pin the chosen-parameter values, never $5 / $4.25.

**BS-25** · ADDITIONAL (M) · v1 §3.5 / §6.2 and v2 §3.7 / §6.3 credit spread and debt value (extends BS-15)
- *Issue:* (1) v1's s = −ln(D/F)/T − r subtracts r after the log and goes negative by rounding. (2) v2's s = −ln(D/(F e^{−rT}))/T loses all relative accuracy for tiny spreads and, with D from the direct sum, can go negative. (3) D = F e^{−rT} − put loses relative accuracy for deeply insolvent firms.
- *Evidence* (grid V/F ∈ geomspace(0.05, 20, 30) × T {.05, .25, .5, 1, 2, 5, 10, 30} × r {−3, −1, 0, 2, 5, 10%} × σ {.005, .01, .02, .05, .1, .2, .3, .5, .8, 1.2}, F = 100; 14,400 cells; 2468 cells have 0 < s < 1e-6): v1 is negative in 1411 cells with D = V − E (min −1.92e-14) and in 1296 cells with D = F e^{−rT} − put (min −2.37e-15). v2 with D = F e^{−rT} − put is never negative but has up to 108% relative error (median 100% on the tiny-spread cells); v2 with D from the direct sum is negative in 5 cells (e.g. V/F 3.115, T .5, r 0, σ .2: s = −4.4e-16) with relative error up to 140×. The corrected route below gives 0 negative discounts, debts or spreads on the grid, and \|E + D − V\| ≤ 2.3e-16·max(V, F e^{−rT}). V 100, F 50, T 1, r 5%, σ 12%: put 3.757213e-10, s = 7.899700e-12 (log1p) vs 7.899577e-12 (v1) and 7.899681e-12 (v2). F 80, T 5, r 5%, σ .25: at V = 1e-9 / 1e-12 / 1e-100 the subtraction route's D has relative error 3.47e-6 / 1.87e-3 / 100% (D = 0, spread +inf vs the true 46.8781071868).
- *Correction:* D = F e^{−rT}N(d2) + V·N(−d1); discount = BS_put(V, F) directly; s = −log1p(−discount/(F e^{−rT}))/T when discount ≤ F e^{−rT}/2, else −ln(D/(F e^{−rT}))/T.

### Clarifications to existing entries (no new id)

- **M14 (BS "Claims verified correct"):** no longer a validation target; superseded by BS-24 (the register is append-only, so M14 stays listed with this pointer). Evidence as BS-24.
- **BS-07:** the μ = 0 mean at N = 8 is ≈ 0 (−0.00040 / +0.00011 / −0.00036 over 3 seeds × 400k paths, SE 0.0019; short call S = K = 100, T 0.25, r 2%, σ 20%, P&L future value at T); BS-07's +0.0087 is ≈ 1 SE of noise. E^Q[P&L] = 0 exactly at μ = r (FV): z = +1.80 / +0.86 / −0.14 at N = 8 / 32 / 128. The std ratio μ = ±0.3 vs μ = 0 is 0.924–0.981 for N = 8 … 512 (20,000 nested paths) and does not converge to 1.
- **BS-15 / BS-12:** the counts are grid-dependent (on the BS-25 grid: 1061 negative discounts via the subtraction F e^{−rT} − (V − E); over the 28,320 F-steps of F ∈ geomspace(5, 2000, 60) at V 100 on the BS-25 (T, r, σ) grid, 6,325 strict ratio-test failures D(F₂)/D(F₁) ≥ F₂/F₁ with D = F e^{−rT} − put (6,317 with the direct-sum D), 0 under the mask V·N(−d1) > 1e-10·V at both ends). Tests assert signs and masked properties, never counts.
- **VS-03:** the ΔK 2.5 bias on [50, 200) (market G11) is +2.10e-4 (+2.1004e-4; matches HP-09), not +2.0e-4.
- **VS-15:** "no closed form except quadrature" is too strong. E^P[Γ_I(S_t, τ)S_t²] = e^{−qτ}·S0 e^{(μ−σ_r²/2)t}·exp((b² − 2αβb − α²)/(2(1+β²)))/(a√(2π(1+β²))), a = σ_I√τ, b = σ_r√t, α = [ln(S0/K) + (μ − σ_r²/2)t + (r − q + σ_I²/2)τ]/a, β = b/a. It matches quadrature to ≤ 2.7e-15 relative at t ∈ {0, 0.05, 0.2} (S0 = K = 100, T .25, r .05, q .02, σ_I .2, μ .3, σ_r .25) and to ≤ 2.4e-14 on all 252 rebalancing dates of the five hedging cases of contract G28 (worst at τ = 2Δt, where the Gamma peak is sharpest; a split quadrature at epsrel 1.2e-14 gives the same 1.1e-14 there). The exact discrete E[accumulator] for S = K = 100 call, T .25, n 252, σ_I .2 and (σ_r, μ, r, q) = (.25, 0, 0, 0) / (.15, 0, 0, 0) / (.25, .3, 0, 0) / (.25, −.3, 0, 0) / (.25, .03, .05, .02) is 0.996305 / −0.995804 / 0.959078 / 0.923208 / 0.997953 (continuous-time 0.995773 / −0.996395 / 0.952951 / 0.920204 / 0.997267).
- **VS-17:** the pathwise log-contract identity holds for any drift; carry enters only the P&L interpretation (the forward-adjusted variant).
- **VS-11:** the aggregate 1/K²-weighted dollar gamma ∫Γ(S;K)S²/K² dK equals e^{−rT} for every S and q (1.0000000000 at r = 0; 0.9753099120 at r .05, q .02, T .5; S ∈ {50, 100, 200}, σ .2, quad), not 1 in general.
- **VS-09 / catalog VS.C12:** the catalog's numerical strips 0.051993 / 0.053167 are grid-dependent; on K = arange(2, 600, .05) (S 100, T .5, σ .2, λ .5, δ .15, μ_J ∓.05, r = q = 0) they are 0.051991260 / 0.053164755 (analytic 0.051991177 / 0.053164672, difference 8.3e-8); ΔK .5 gives 0.053173005 (μ_J +.05).
- **HP-09 / catalog HP.C10:** the pre-P5 `measures.model_free_implied_variance` on K = arange(110, 300, 1) (BS S 100, T .5, r .05, q .02, σ .2) returned −0.003215 (dlab −0.0032150246943861, reproduced by the oracle's K0 = K[0] fallback) labelled "Q" with K0 = 110; Phase 5 raises.
- **ME-04 / catalog ME.C08:** "Eq. 55 at τ = 300 matches Eq. 57 to ~1e-8 (verified)" is false: over b ∈ [0.1, 1] and S ∈ (bK, 20K] (K 100, r 5%, σ 30%) the maximum gap at τ = 300 is 2.318e-5; it is bounded by K e^{−rτ} (max gap / K e^{−rτ} = 0.91 / 0.76 / 0.68 at τ = 100 / 300 / 600 on a 46 × 300 grid of b × S). At rτ ≥ 30 the gap is ≤ 9.1e-12 for K = 100 (6.4e-12 measured at τ = 600, rounding level).
- **ME-10:** after ME-05 the Eq. 62 example F(200, 100, K_c = 50) lies outside the formula's domain (S > S̄ = 150), where F = S − K = 100 = 2F(100, 50, 50). In-domain replacement: F(120, 100, 50) = 40 vs 2F(60, 50, 50) = 60; scaling the call price too, F(120, 100, 100) = 60.
- **ME-13:** the naive closed form needs c ≥ 36 in c·eps·max(1, \|d1\|/(σ√τ)) (measured 35.5 at (S, K, τ, r, σ) = (100, 105, 1, 0, 0.5%) against the cancellation-free quadrature of K·expm1(·)·φ; 19.7 / 10.3 / 12.0 at (100, 110, 1, 0, 0.5%) / (100, 103, .01, 0, 5%) / (100, 300, 1, 5%, 20%)); dlab tests use c = 64.
- **ME-02:** dlab `finite_difference.price` American put S = K = 100, r 5%, σ 30%, T = 100 on the auto grid (401 × 200) gives 22.895229 (−1.376% vs Eq. 52, 23.2146791256) with no warning; 1601 × 8000 gives 23.203030 (−0.050%). The ME-02 tolerance is reachable for FDM only on an explicit fine grid. The European auto grid is affected too: call S = K = 100, r 5%, σ 30% gives 99.798390 at T = 100 (+0.26% vs the closed form 99.541410) and 113.636074 > S at T = 1000 (violates C ≤ S, B7), also without a warning; P5 adds the `auto_grid_long_maturity` diagnostic (contract decision M11), prices unchanged. CRR-5000 (oracle) gives 23.204934 at T = 100 (−0.042%).

### Review-round additions

Found while building and reviewing plan Phase 5 (bounds battery builder B7 part B; review finding R4-02, which asked
for ids). The builder measured each item with the oracle; the review fixer re-checked the evidence with oracle-only
code; at close-out the lead **re-ran every number below** with `_p5_oracle` (`bs`, `crr`, `crr_escrow`) and, for
MS-31, with the unchanged `dlab.models.monte_carlo.price` on numpy 2.5.5 and on the numpy 1.26.4 floor venv,
**except the build-time observations** (the 21 / 4 false WARNING counts, the false B11 ERROR and the 920.8
vector-strike value), which are quoted from the build. ME-27 and ME-28 are implemented in `dlab.diagnostics.check_chain` (American check set); MS-31 is a defect of an
engine Phase 5 does not edit and stays open (owner decision in CHANGELOG v0.6.0).

**ME-27** · ADDITIONAL (M) · §3.2 (B11) American weak form "−(E₂ − E₁) ≤ F(·; E₂) − F(·; E₁) ≤ 0, i.e. −1 ≤ ∂F/∂E ≤ 0"; §6.2 edge cases "use −1 ≤ ΔF/ΔE ≤ 0" (the slope counterpart of MS-28)
- *Issue:* The American weak strike-slope bounds −1 ≤ dF/dK ≤ 0 (call) and 0 ≤ dG/dK ≤ 1 (put) need every discount factor up to expiry to be ≤ 1. With negative rates correct American prices break them: on the ME-26 gate (q ≤ r < 0 for a call, r ≤ q < 0 for a put) the American equals the European, whose strike slope is −e^{−rT}N(d2) (call) or e^{−rT}N(−d2) (put) and exceeds 1 in magnitude deep in the money.
- *Evidence:* S 100, K 50 / 55, T 1, r −2%, q −3%, σ 20%: call slope −1.019353 (BS European) and −1.019356 (oracle CRR-2000 American; American − European = 0.0 at both strikes); the corrected bound is −e^{0.02} = −1.020201. Put mirror at r −3%, q −2%, K 150 / 155: slope +1.018092 (BS) and +1.018056 (CRR-2000; American − European = 0.0), against a corrected bound of e^{0.03} = 1.030455. During the Phase 5 build a dlab CRR-401 American chain at r −2%, q −3% raised a false B11 call-slope ERROR under the spec's ±1 bound.
- *Correction:* −max_{t ≤ τ} P(0, t) ≤ dF/dK ≤ 0 and 0 ≤ dG/dK ≤ max_{t ≤ τ} P(0, t), which is 1 at non-negative rates. Reason: exercising both strikes at the same stopping time leaves a payoff difference of at most K₂ − K₁, paid at that time, so it is worth at most (K₂ − K₁)·max_t P(0, t). This is the same correction MS-28 makes to the level bounds.

**ME-28** · ADDITIONAL (L) · §3.2 (B18) American put premium (Theorem 13): "expect strict American-put premia whenever rates are positive; a pricer returning G = g for ITM puts with material τ·r is suspect"
- *Issue:* Theorem 13's G > g is strict, but the premium can lie below double precision, so the practical test flags correct prices in two cases. (1) q > r > 0: the τ → 0 limit of the put exercise boundary is K·min(1, r/q) (Kim 1990), so a put that is in the money (S < K) but above K·r/q carries no premium at the precision of the price. (2) Discrete dividends with an ex-date at expiry: exercising before that dividend is never optimal, so G = g exactly on a lattice.
- *Evidence:* (1) S 100, K 130, T 1, r 1%, q 6%, σ 20%: oracle CRR-2000 American − European = 0.0 (both 35.0877447038); K·r/q = 21.67 < S. Also 0.0 at K 110 and 135. A CRR-401 American chain at r 1%, q 6% has a zero premium for every strike up to 135, and the spec's rule raised 21 false WARNINGs on it during the build. (2) Escrowed CRR-401 (oracle), S 100, r 1%, σ 20%, dividends 1.5 at t 0.25 / 0.5 / 0.75, expiry 0.5 (an ex-date at expiry): American − European = 0.0 at K 95, 100, 105, 110, 115 and 120; the spec's rule raised 4 false WARNINGs on the build's test chain.
- *Correction:* Apply the B18 warning only to puts with S < K·min(1, r/q), with r > 0 and non-negative forward rates, and skip expiries that have an ex-date at expiry. With q = 0 and no discrete dividends this is the spec's rule (r > 0, in the money). B18 stays a heuristic WARNING [H], never an ERROR.

**MS-31** · ADDITIONAL (M) · §3.3 Monte Carlo, exact terminal sampling with "SE = sd(discounted payoffs)/√M"; §1.3 "every stochastic result carries a standard error" (the `monte_carlo.price` engine)
- *Issue:* At large σ√T the exact-terminal-sampling estimator (default antithetic sampling and an in-sample control variate) fails silently. The mean of S_T is carried by draws near Z = σ√T standard deviations, which a sample of practical size never reaches. The estimate misses by many orders of magnitude more than its reported standard error, the result depends on the numpy version, and no warning or error diagnostic is set. The reported SE then measures nothing, which breaks the AGENTS "no silent failure" rule.
- *Evidence:* `monte_carlo.price(100, 110, 1000, 0.05, 0.4, 0, "call", n_paths=20_000, seed=0)` (σ√T = 12.6) returns 101.933 with stderr 2.8e-16 and `diagnostics["warnings"]` None on numpy 2.5.5 (99.864 on numpy 1.26.4). The exact call is S − K e^{−rT} + put, within 2.1e-20 of 100 (0 ≤ put ≤ K e^{−50}); oracle BS gives 100.0. At σ 0.2 (σ√T 6.3) it returns 99.990 with stderr 5.8e-5 (z = −170 against 100.0). During the build a vector-strike call inside `check_model` returned 920.8 at one strike. The Phase 5 bounds battery flags the first case (B9, Theorem 3: S − K·P ≤ f ≤ S) as an ERROR; `monte_carlo.py` is not edited in Phase 5.
- *Correction:* The engine must not report a number when the sample cannot represent the payoff distribution: return NaN plus a diagnostic (or at least a warning) when σ√T exceeds a validated limit, or when the sample fails a degeneracy check (for example, the sample mean of the discounted S_T misses S·e^{−qT} by many standard errors, or the SE is at rounding level relative to the payoffs). Until then, keep σ√T modest for Monte Carlo (the Phase 5 battery's MC policy uses τ_long ≤ 10) and check MC prices with `dlab.diagnostics.check_model` (B9).

## Phase 6 additions (2026-11-24)

Found while designing plan Phase 6 (P-measure volatility: econometrics, innovation laws and the law pricer, GARCH-family
forecasting and evaluation, the forecast bridge and the VRP, rough volatility, Greek surfaces, the quote ladder). Each
item was first measured by the Phase 6 interface contract's readers and critics with their own numpy/scipy scripts.
At wave 0 (gate G0) the lead **re-measured every number below** on numpy 2.5.5 / scipy 1.18.1, in two ways:
- the deterministic values with independent numpy/scipy re-computations: own session counts, own BSM, own
  Gauss-Legendre law pricer with a log_ndtr · expm1 deep-OTM reference, scipy PCHIP with exact interval f'' and f';
- the Monte Carlo values by re-running the readers' seeded designs (numpy/scipy only, no `dlab` import); every
  printed value reproduced.

The same reference computations are ported into the independent Phase 6 test oracle package
`src/dlab/tests/_p6_oracle/` (one module per domain, self-tested in `tests/infra/test_p6_oracle_<domain>.py`; it
imports no `dlab` code beyond the repository's earlier test oracles). The tests take their goldens from that package.
Values labelled "dlab" are read-only measurements of the pre-Phase-6 library.

Id map at kickoff, re-derived from the entry headings at commit 2cc035c (next free ids GV-23, RV-23, MS-32, DO-28,
HP-30, VS-24, ME-29, BS-26): GV-23 … GV-30 → GV-23 … GV-30, RV-23 … RV-27 → RV-23 … RV-27, DO-28 → DO-28. The
GARCH index-convention entry drafted as MS-31 is MS-32, because the Phase 5 close-out consumed MS-31.

Notation: A = 252 sessions per year (display annualization only); n = close-to-close sessions in (asof, expiry]
with an explicit holiday list; T_cal = ACT/365F years; TV = total variance over the n sessions (decimal², summed).
κ⁻ = E[z²·1(z < 0)]; z_B(m, α) = Φ⁻¹(1 − α/(2m)). GARCH orders follow the `arch` package convention (MS-32).

### New entries

**GV-23** · ADDITIONAL (M) · §6 A13 and §8 Phase 1 acceptance ("EWMA bridge σ flat in n; GARCH bridge σ → long-run")
- *Issue:* Once total variance is matched (GV-15), the pricing σ_BS = √(TV/T_cal) is not flat for a flat per-session forecast, and its GARCH limit is not the A-annualized long-run vol.
- *Evidence:* constant per-session variance 0.18²/252:
  - σ_BS = 0.185511 (2026-11-02 → 12-02, n 22 in 30 calendar days);
  - 0.181246 (n 21 over Thanksgiving, 2026-11-24 → 12-24 with holiday 2026-11-26);
  - 0.125071 (Fri → Mon, n 1, T 3/365);
  - 0.153181 (Wed → Fri over Thanksgiving, n 1, T 2/365);
  - 0.216630 (Thu → Fri, n 1, T 1/365);
  - 0.179643 (one year 2026-11-24 → 2027-11-24 with 10 exchange holidays, n 251).

  The material defect is the non-flat σ_BS at short n, from weekend and holiday jumps. Over long horizons GARCH
  (ω, α, β) = (1e-6, .08, .90) tends to √(σ̄²·n/T_cal). Sessions per calendar year are about 251–252, so the gap to
  √(252·σ̄²) = 0.1122497216 is only √(n/(A·T_cal)) − 1 (−0.20% at 251 sessions: 0.112027 vs 0.112250).
- *Correction:* State the flatness and long-run acceptances on the session basis (the per-session path, or √(A·E σ²)), and assert σ_BS²·T_cal = TV exactly.

**GV-24** · ADDITIONAL (L) · §3.9 QLIKE
- *Issue:* The normalized form h/f − ln(h/f) − 1 is +∞ at a zero proxy, and the squared return of an unchanged close is exactly 0.
- *Evidence:* proxy 0, f 1e-4: normalized +∞; Patton h/f + ln f = −9.210340371976. On proxy [1, 2, .5, 3]e-4 with f1 [1.2, 1.5, .8, 2.0]e-4 and f2 [.9, 2.5, .4, 2.6]e-4, the normalized and Patton loss differentials agree to ≤ 8.9e-16 (rounding).
- *Correction:* Use the Patton form for averages and DM. Report the normalized mean only on rows with proxy > 0, with the excluded count.

**GV-25** · ADDITIONAL (M) · §3.9 "DM on loss differentials (HAC variance)" (kernel unspecified)
- *Issue:* Bartlett with lag h − 1 is oversized for h-step overlapping forecasts.
- *Evidence:* MA(4) loss differential, n 200, 4000 replications, nominal size .05 (se .0034):
  - Bartlett + HLN: 0.1067 at L 4 (0.1080 in a second, independently seeded 4000-replication design), 0.0963 at L 8, 0.0815 at L 12;
  - uniform kernel without HLN: 0.0643;
  - uniform + HLN + t_{n−1}: 0.0550;
  - iid differential (h = 1), uniform + HLN: 0.0542.
- *Correction:* Default to the DM (1995) uniform kernel with lag h − 1, the HLN (1997) correction and t_{n−1}. Use Bartlett only as a flagged fallback when the uniform variance is ≤ 0.

**GV-26** · ADDITIONAL (M) · §3.9 Mincer-Zarnowitz (levels)
- *Issue:* With a squared-return proxy, the levels HAC Wald test of (a, b) = (0, 1) is oversized even when the forecast is the true conditional variance.
- *Evidence:* 400 replications, NW94 lags. Levels size 0.165 (n 2000, mean b̂ 0.903) and 0.128 (n 10000, mean b̂ 0.964). The Patton-Sheppard form, h/f regressed on [1/f, 1], gives 0.075 and 0.052 (se .011).
- *Correction:* Report both forms; use the GLS form for inference and acceptance tests.

**GV-27** · ADDITIONAL (L) · §9.5 / catalog GV.C17 ("true params within 2 SE at n = 5000"); §6 A11 ("params vs arch to 1e-4 relative")
- *Issue:* A joint 2-SE rule on three parameters fails at a known rate, so a fixed-seed test depends on the seed. Agreement with `arch` to 1e-4 relative in the parameters is set by optimizer stopping, not by the model.
- *Evidence:* GARCH (1e-6, .08, .90), n 5000, own QMLE, 60 seeds:
  - per-parameter 2-SE coverage 0.967 / 0.950 / 0.950;
  - joint coverage 0.933 (seeds 7, 13, 27 and 45 fail);
  - within z_B(3, .01) = 2.935: 60 of 60;
  - seed 0: ω̂ 8.29402e-7 (SE 1.936e-7, 23% relative).
- *Correction:* Use per-parameter Bonferroni bands z_B(3, .01) plus a slow coverage test. Compare with `arch` at fixed parameters (σ² path and log-likelihood, rtol 1e-10), and require fitted parameters within 0.05·SE.

**GV-28** · ADDITIONAL (M) · §6 A9 x_max rule ("tail mass < 1e-14"; extends GV-22)
- *Issue:* An absolute tail criterion bounds the absolute price error, not the relative one, so deep-OTM prices and wing IVs are corrupted.
- *Evidence:* Normal law, S 100, T .5, r .03, q .01, σ .2, K on linspace(30, 300, 541), OTM side by composite Gauss-Legendre in payoff form, against a log_ndtr · expm1 reference.
  - With the absolute limit z_hi = s + 8.5, the relative error is 3.07e-8 for OTM ≥ 1e-10·F, 2.37e-6 for ≥ 1e-12·F, 5.8e-3 for ≥ 1e-16·F, and 101% at the smallest OTM price on the grid (3.9e-20·F, K 30).
  - With a strike-relative limit (z ≥ z_k + 12), the error is ≤ 5.8e-13 over the whole grid, down to 3.9e-20·F. The implied vol stays flat to 1.6e-15 for OTM ≥ 1e-14·F.
- *Correction:* Make the limits strike-relative as well (tail ≤ ε_rel × the OTM integral), and integrate the OTM side directly.

**GV-29** · ADDITIONAL (L) · §9.6 ("variance-matched non-normal laws change wings, barely change ATM; expect D2 differences small at ATM")
- *Issue:* False for the Track D laws.
- *Evidence:* S 100, T .5, r .03, q .01, σ .2.
  - Laplace ATM-forward IV 0.17822626 (−2.18 vol points).
  - D2 Laplace − BS at K 70 / 85 / 100 / 115 / 130: +0.071075 / +0.055729 / −0.620037 / +0.097137 / +0.279329. The largest absolute difference is at the money.
  - Truncated t (ν 4, c 10) ATM IV 0.18042693.
- *Correction:* Expect the ATM IV ≈ σ·E|Z|/√(2/π) to first order (lower) and the wings higher. Only the relative differences peak in the wings.

**GV-30** · ADDITIONAL (L) · §3.6 ("β … from the skew under a sticky-delta assumption")
- *Issue:* Under sticky-delta a downward skew gives s > 0, the opposite sign to the leverage s < 0 that the §3.6 mechanism assumes. Sticky-strike gives 0.
- *Evidence:* Defined-outcome mock skew σ(K) = 0.16 − 0.55·0.16·ln(K/F) (slope −0.088 per unit ln K at the money). Sticky-delta gives dσ_K/d ln S = +0.088; sticky-local-vol gives ≈ dσ/d ln K = −0.088.
- *Correction:* Name the smile-dynamics rule and its sign. Phase 6 ships only the historical trailing β; the skew-implied rules move to Phase 7 with `vol.surface`.

**RV-23** · ADDITIONAL (M) · §1.4 / §3.2 step 3 ("estimates with standard errors")
- *Issue:* The OLS SEs of the scaling regression ignore the dependence across Δ, so they understate the sampling sd of Ĥ.
- *Evidence:* T 3500, ν .3, 200 seeds. At H .10 / .14 / .30 the Monte Carlo sd(Ĥ) is 0.00889 / 0.01088 / 0.01578, against median OLS SE(ζ₂)/2 of 0.00171 / 0.00175 / 0.00179 (ratio 5.2 / 6.2 / 8.8).
- *Correction:* Label the OLS SEs descriptive, and offer a simulation (parametric bootstrap) SE.

**RV-24** · ADDITIONAL (M) · catalog RV.C03 E10 quadrature recipe (quad on [0, 1] + `weight="cos"` on [1, ∞))
- *Issue:* At large Δ the recipe silently returns covariances of the wrong sign, with only an IntegrationWarning.
- *Evidence:* H .14, α .5, Δ 5000: +5.786e-6 against the true −1.5759e-8. H .3, α .2, Δ 5000: +3.523e-6 against −1.7898e-6. The split at ε = min(1, 1/Δ) (alg on [0, ε], QAWO on [ε, 1], QAWF on [1, ∞)) gives ratios 0.99998618 and 1.0000006 to the two-term asymptote.
- *Correction:* Mandate the ε-split, scale `epsabs` to Var, and return NaN plus a diagnostic on any IntegrationWarning.

**RV-25** · ADDITIONAL (L) · §3.9 procedure 2 (fractional differencing)
- *Issue:* Without demeaning, the truncated-weight transient −m·Σ_{j≤t}π_j dominates the ACF.
- *Evidence:* RFSV daily reference simulations, d 0.4.
  - Undemeaned: lag-1 ACF 0.27–0.34 (0.13–0.16 with 100 burn-in), and 98–100% of lags 1..50 outside the Bartlett bands.
  - Demeaned: max |ACF| over lags 1..50 is 0.079–0.124 (20 seeds), and the share outside the bands is 0.16–0.54, against 0.047 for iid data.
- *Correction:* Demean before differencing. Assert the Fig 4.2 whiteness qualitatively (max |ACF| ≤ 0.2), not by band coverage.

**RV-26** · ADDITIONAL (L) · §9.1 iid V(t) fixture (refines RV-08)
- *Issue:* The ±0.05 tolerance on a single N = 3500 path is infeasible.
- *Evidence:* The exact expected slope is 0.991755 (N 3500). The Monte Carlo single-path sd is 0.057–0.062, so the tolerance fails for about 35–40% of seeds; at N = 1e5 the sd is 0.011.
- *Correction:* Test the 20-seed mean (in [0.94, 1.04]) or one N = 1e5 path (|slope − 1| ≤ 0.05).

**RV-27** · ADDITIONAL (L) · §6.3 / §8 Phase 1 (R² ≥ 0.95 gate)
- *Issue:* Exact fBM fails the gate at low H.
- *Evidence:* T 3500, 200 seeds, Δ 1..30.
  - At H .06 the share of fits with R² < 0.95 is 0.275 (q .5), 0.08 (q 1), 0.045 (q 2) and 0.06 (q 3), with a minimum R² of 0.865.
  - The share is ≤ 0.01 at H .10, ≤ 0.005 at H .14 and 0 at H .30.
- *Correction:* Make R² < 0.95 a warning only.

**MS-32** · ADDITIONAL (L) · MASTER §3.10 / §6.10 GARCH(p, q) and spec search "p ≥ 1"
- *Issue:* The formula indexes p over the ε² lags and q over the σ² lags (the `arch` package convention). Bollerslev (1986) does the opposite: there p counts the σ² lags. "p ≥ 1" therefore means at least one ARCH term.
- *Evidence:* MASTER §3.10 writes σ²_t = ω + Σ_{i≤p} α_i ε²_{t−i} + Σ_{j≤q} β_j σ²_{t−j}. On a simulated GARCH(1,1) (n 5000, seed 0), BIC on decimal returns has its argmin at (p, q) = (1, 1) in this convention: −35724.231 (1,0), −36151.891 (1,1), −36143.374 (1,2), −35813.823 (2,0), −36148.166 (2,1), −36139.649 (2,2).
- *Correction:* Every API states the convention; dlab uses the `arch` one so that the oracle compares directly.

**DO-28** · ADDITIONAL (M) · SPEC_DEFINED_OUTCOME §5.2 QuoteLadder (PCHIP on call prices; extends DO-20)
- *Issue:* PCHIP can breach the call-slope bound dC/dK ≥ −e^{−rT} between nodes even though every node secant satisfies it. For convex data, the endpoint derivative rule is steeper than the first secant.
- *Evidence:* Ticket-A mock (S0 = L = 745.38, r .042, q .0118, T 1, skew (.16, .55, .09)).
  - Ladder 0.6–1.5 L, step 0.1 L: m₀ = −0.964713 against −e^{−rT} = −0.958870 (excess −5.843101e-3) on [447.228, 460.065], while the node secants keep a +1.135690e-2 margin.
  - Other ladders: 0.4–1.5 L step 0.2 gives −1.261260e-2; 0.5–1.5 L step 0.1 gives −2.695497e-3; 0.7–1.5 L step 0.1 has no breach.
  - On the mock every slope breach comes with a convexity breach: min f''h² is −1.960209 at 0.7 L for 0.6–1.5 / 0.1 and 0.5–1.5 / 0.1, and −33.65879 at 0.8 L for 0.4–1.5 / 0.2. A scan over lo ∈ [0.3, 0.7] and step ∈ [0.025, 0.2] finds 43 slope-breaching ladders and none that breach the slope alone.
  - A convex ladder can breach the slope alone: K = [100, 200, 300], C = [300, 205, 175] (node-feasible at S 380, r .042, q 0, T 1) gives the PCHIP m₀ = −1.275 against −e^{−rT} = −0.958870 (excess −0.316130), with min f'' = +2.4e-4.
- *Correction:* Check the interpolant's slope bound exactly, as well as its convexity, and report every failing check.

### Clarifications to existing entries (no new id)

- **GV-15:** the mismatch of the A-annualized σ²·n/A against T_cal (ratio of delivered to true total variance = A·T_cal/n, A 252):
  - 0.941469 (2026-11-02 → 12-02, n 22) and 0.986301 (2026-11-24 → 12-24 with 2026-11-26, n 21);
  - 2.071233 (Fri → Mon), 1.380822 (Wed → Fri over Thanksgiving) and 0.690411 (Thu → Fri);
  - 1.003984 (one year, n 251).

  GV-15's 365/252 = 1.448413 arises only when sessions are passed as calendar days. ATM call S = K = 100, r 4%, q 1%: spec 2.179644 vs matched 2.242453 (n 22); 0.663283 vs 0.464696 (weekend). Catalog GV.C23's "τ basis must equal n/A" is superseded: carry and discounting stay on T_cal.
- **HP-21:** the VRP mixed-basis error with MFIV 0.04 and a constant forecast 0.18²/252 is +6.29% (n 21, T 30/365: VRP 0.00715000 vs mixed 0.00760), +36.06% (n 22: 0.00558571) and −68.80% (Fri → Mon: 0.02435714). In vol points: 1.875431 / 1.448912 / 7.492859.
- **GV-07:** forecast-domain evidence. The standardized skew-normal (a = −4) has P(z<0) 0.4388563096 and κ⁻ 0.6090867017. For GJR (1e-6, .03, .09, .90): persistence 0.984818 (κ⁻) vs 0.969497 (P(z<0)), and σ̄² 6.586662e-5 vs 3.278373e-5. Monte Carlo (1e5 paths): E σ²_{t+60} 7.935779e-5 (se 4.2e-7), against 7.922128e-5 with κ⁻ (z +0.32) and 4.339810e-5 with P(z<0) (z +84.8).
- **GV-10:** ℓ_pct = ℓ_dec − n·ln 100 verified at n 2000: ℓ(100r; 1e4ω) − ℓ(r; ω) = −9210.3403719762 for GARCH, GJR and std-t. BIC_pct = BIC_dec + 2n·ln 100 (simulated GARCH(1,1), n 5000: 9899.811 on ×100 returns).
- **GV-08:** the location of the volga extremum depends on the grid: 11.908 sessions on geomspace(1, 60, 120), 11.989 on 240 points, 11.9414 continuous. The value −22.3903 $k and the vanna and charm ranges stand.
- **DO-20:** node-clean ladders whose PCHIP is not convex (Phase 5 `check_chain` passes their nodes): 0.7–1.5 L at 10% has min f'' −1.973966e-4 at 596.304 (Breeden-Litzenberger density −2.0586e-4); 0.5–1.5 L at 5% has −1.414165e-5 at 0.55 L.
- **RV-01:** the paper's E12 correction is low by 1.75% / 0.91% / 0.51% at Δ 1 / 5 / 20. The exact unconditional E[σ²]/forecast is 1.017503 / 1.009086 / 1.005128 (H .14, ν .3, left kernel K 1000, point-sampled); Monte Carlo gives 1.028 / 1.012 / 1.010 (SE 0.03–0.045).
- **RV-09:** the sds of Ĥ − H over 400 seeds are 0.0087 / 0.0107 / 0.0159 at H .10 / .14 / .30 (99th percentile |err| 0.023 / 0.027 / 0.043).
- **RV-11:** on daily-averaged proxies (steps_per_day 8), RFSV has the lowest P at every Δ ∈ {1, 5, 20} in 8 of 8 seeds. On point-sampled data it is worst at Δ = 1 in 8 of 8. HAR beats every AR at Δ = 20 in only 3 of 8.
- **RV-13:** the large-lag leading term is ν²α^{−2}H(2H − 1)Δ^{2H−2}, twice RV-13's printed ½ν²α^{−2}H(2H − 1)Δ^{2H−2} (spectral / printed = 2.0009 at H .14, α .5, Δ 200; spectral / corrected = 1.00047). The sign and the negativity conclusion stand.
- **RV-22:** the Euler stationary-variance excess is ≈ 0.74·αδt for small αδt (H .14, α .5: +42.5% at δt 1, +3.71% at .1, +0.39% at .01). Tests compare against the exact discrete-scheme variance.
- **Catalog RV.C02 / RV.C04:** the gap between the offset average and the overlap estimate is path-dependent, not ≤ 3e-4 for every q. Its 100-seed maximum is ≈ 0.13·Δ/T (1.01e-3 / 1.08e-3 / 1.06e-3 at H .10 / .14 / .30, with T 3500 and Δ ≤ 30). Tests use the bound 0.5·Δ/T. The exact left / centered kernel MSE/Δ^{2H} at Δ = 1 (K 1000, H .14) is 0.7911 / 0.7639.
- **MS stale claims ("statarb uses statsmodels coint"; `_EG_CRIT` "MacKinnon (2010) asymptotic"):**
  - Values: the 1% and 5% `_EG_CRIT` values −3.90 / −3.34 equal the MacKinnon (2010) N = 2 `c` τ∞ (−3.89644 / −3.33613) rounded to 2 dp. The 10% value −3.05 does **not**: the 2010 τ∞ −3.04445 rounds to −3.04.
  - Source: all three equal MacKinnon (1991) Table 1, N = 2, constant (β∞ = −3.9001 / −3.3377 / −3.0462), rounded to 2 dp. This was checked at G0 against an independent transcription of the 1991 table, Estima's RATS `MacKinnonCV` procedure, which reproduces the N = 1 constant row −3.4335 / −2.8621 / −2.5671 as well; the paper itself was not available in the repository.
  - Fix: the `statarb/hedge_ratios.py` comments that cite "MacKinnon (2010)" for these values are corrected to "MacKinnon (1991)" in Phase 6. The values and the `note` string are unchanged.
- **MK-14:** the singularity condition is T ≤ N for every ddof (demeaning bounds the rank by min(N, T−1)); N 5, T 5 gives rank 4 for ddof 0 and 1, although MK-14's "T−ddof < N" reads 5 < 5 = false for ddof 0 (B1, `econometrics.covariance.sample_cov`, which flags `singular_by_size` = T ≤ N).

## Phase 7 additions (2026-11-26)

Found while designing plan Phase 7 (Q calibration & rates: the implied-vol surface, the calibration harness, Heston,
Merton and SABR fits, the Heston engine extensions, box-spread rates, volatility-swap convexity and the Monte Carlo
control variates). Each item was first measured by the Phase 7 interface contract's readers and critics with their own
numpy/scipy scripts. At wave 0 (gate G0) the lead **re-measured every number below** on numpy 2.5.5 / scipy 1.18.1, in
two ways:
- the deterministic values with independent numpy/scipy re-computations: own Hagan (2002) formula and ATM cubic, own
  Merton (1976) series with a brentq Black-Scholes inversion, own Forde-Jacquier Λ(p) minimization, the χ moments of
  the discrete realized volatility, own CRR-4000 American legs, the readers' vectorized Lewis Heston pricer for the
  Jacobians, and the repository's independent Lewis test oracle (`tests/oracles/heston_lewis.py`) for the skew;
- the Monte Carlo and fitting values by re-running the readers' seeded designs (numpy/scipy only; a few use
  `dlab.vol.implied_vol` as an inversion tool, as the readers did); every printed value reproduced.

The same reference computations are ported into the independent Phase 7 test oracle package
`src/dlab/tests/_p7_oracle/` (one module per domain, self-tested in `tests/infra/test_p7_oracle_<domain>.py`; it
imports no `dlab` code beyond the repository's earlier test oracles). The tests take their goldens from that package.
Values labelled "dlab" are read-only measurements of the pre-Phase-7 library.

Id map at kickoff, re-derived from the entry headings at the Phase 6 close-out commit (next free ids HP-30, MS-33,
VS-24, GV-31, RV-28, DO-29, ME-29, BS-26, GP-28, MK-25, BA-26): HP-30 … HP-33 → HP-30 … HP-33, MS-33 … MS-38 → MS-33 …
MS-38, VS-24 → VS-24 (the Phase 6 close-out consumed no id after the drafting-time register).

Notation: k = ln(K/F) (forward log-moneyness); cond_n = s_max/s_min of the column-normalized Jacobian J·D⁻¹,
D = diag(‖J_j‖); SE = standard error; z_B(m, α) = Φ⁻¹(1 − α/(2m)). Heston: κ, θ, ξ (vol-of-vol), ρ, v0. SABR: α, β,
ρ, ν. Merton: σ, λ, μ_J, δ.

### New entries

**HP-30** · ADDITIONAL (M) · HP §6 A4 (per-expiry fits; "implement both, default joint") and §8 Phase 2 acceptance ("ρ ± 0.05, v0/θ* ± 10% rel")
- *Issue:* The recovery tolerance holds for joint multi-expiry fits only. A single-slice 5-parameter Heston fit is unidentified (θ* and v0 trade off almost exactly), so a per-slice default cannot meet it.
- *Evidence:* κ 1.5, θ .04, ξ .6, ρ −.7, v0 .03; S 100, r 3%, q 1%; 11 strikes over k ∈ 0.2√τ·[−2.5, 1.5]; IV noise .002.
  - Single slices: cond_n 1.98e3 / 464 / 1.36e3 at τ .1 / .5 / 2, with corr(θ, v0) −0.9999 / −0.9997 / −0.9999. Relative SEs at τ .5 (all five free): κ 257%, θ 441%, ξ 18%, ρ 12%, v0 219%.
  - Joint over five slices (τ .1, .25, .5, 1, 2): cond_n 4.51; relative SEs κ 4.3%, θ 1.1%, ξ 1.7%, ρ 0.6%, v0 0.7%. Twelve noisy seeds: max |Δρ| .007, v0 1.0%, θ 1.7% (noise .002); .018, 2.6%, 4.2% (noise .005).
  - With κ*, θ* fixed, a per-slice (ξ, ρ, v0) fit has cond_n 1.86 / 2.74 / 2.16 (τ .5 / .1 / 2) and SEs ξ 2.2%, ρ 1.3%, v0 1.3% (τ .5).
  - Second design (κ 2, θ .04, ξ .5, ρ −.7, v0 .03; 8 strikes z ∈ [−2, 1.5]·0.2√T; 0.25 vol pt): single slice T .5 SE κ 491%, θ 904%, v0 633%, corr −0.9998; joint SE κ 6.8%, θ 1.5%, ξ 3.2%, ρ 0.0083, v0 1.0%.
- *Correction:* Assert the tolerance on joint fits over ≥ 2 expiries. Per-slice Heston fits fix (κ*, θ*) and fit (ξ, ρ, v0), or report `weakly_identified`.

**HP-31** · ADDITIONAL (L) · HP §6 A3 ("infer forward per expiry (put-call parity regression at ATM strikes)")
- *Issue:* Restricting the parity regression to ATM strikes barely improves F and degrades DF.
- *Evidence:* S 100, r 4%, q 1.5%, T .5, strikes 60..140 step 2.5, smile σ = 0.2 − 0.25 ln(K/F) + 0.4 ln²(K/F), full spread max(.05, 4% of price), uniform quote noise within the half spread, 400 seeds (1000..1399); true F 101.2578, DF 0.980199.
  - F rmse: OLS on all pairs 0.0524, ATM ±10% window 0.0416, inverse-spread WLS on all pairs 0.0330, known-DF WLS 0.0331.
  - DF rmse: 2.67e-3 / 7.46e-3 / 2.20e-3 (OLS all / ATM window / WLS).
  - An F error of 0.05 moves the ATM IV by about 8.8e-4 (ATM vega 27.93).
- *Correction:* Fit on all filtered pairs (spread-weighted WLS is best) and take DF from the curve by default.

**HP-32** · ADDITIONAL (M) · HP §9 Group 2 ("Heston CF vs Heston Monte Carlo within 3·SE"); SPEC_DERIVATIVES_LAB §6.7, §9 (same)
- *Issue:* Under Feller violation the full-truncation Euler bias exceeds the SE of an efficient estimator. A 3-SE agreement passes only when the estimator is noisy.
- *Evidence:* ATM call S = K = 100, T 1, r 3%, q 0, conditional + control-variate estimator, 100k paths.
  - Feller-violated κ 1, θ = v0 .04, ξ .8, ρ −.7 (CF 7.8476025805): bias +1.734 / +0.974 / +0.453 / +0.191 / +0.0823 / +0.0331 at 4 / 8 / 16 / 32 / 64 / 128 steps (SE 0.004–0.009: 20.9 SE at 64 steps, 8.5 SE at 128). Ratios per doubling 1.78 / 2.15 / 2.37 / 2.32 / 2.49; about 2 SE of a plain 50k-path estimator.
  - Feller-boundary κ 2, θ = v0 .04, ξ .4 (CF 9.0987244916): bias +0.212 / +0.0623 / +0.0127 / −0.0010 / −0.0038 / −0.0128 (SE ≈ 0.0072), within noise from 32 steps.
- *Correction:* Test CF = MC only where the bias is far below the SE (Feller satisfied, ≥ 32 steps, a variance-reduced estimator, 4 SE without absolute slack). Elsewhere test the weak order (bias ratio per step doubling in [1.5, 3.5]).

**HP-33** · ADDITIONAL (L) · HP §6 A4 ("model IV via pricing + inversion")
- *Issue:* Worthless OTM Heston prices come back slightly negative from rounding (documented in `heston.py`), so their implied vol is NaN (`below_lower_bound`) and an IV-space residual vector is not finite.
- *Evidence (dlab, read-only, the committed `heston.price`):* κ 2, θ .04, ξ .4, ρ −.7, v0 .04, S 100, r 3%, q 1%.
  - OTM calls K 105–140 step 0.25 priced in one call: 50 of 141 negative at T 7/365 (min −1.14e-13 at K 137.5; e.g. K 117.75 / 118.00 → −2.43e-14 / −7.81e-14) and 24 of 141 at T 14/365 (min −5.65e-14). Priced one strike at a time: 43 and 33 negative. The sign at a given strike depends on the node set of the call (the drafting-time values at K 120.53 / 123.68 / 126.84, −6.02e-15 / −4.79e-14 / −5.99e-14, come out +3.84e-14 / −3.13e-14 / −3.56e-15 when the three are priced together).
  - A 6-expiry (τ 7/365, 14/365, 30/365, .25, .5, 1), 15-strike (k/√τ ∈ [−1.5, 1.5]) OTM surface had 7 of 90 negative model prices, hence 7 NaN model IVs (the drafting-time design: 2 of 90).
  - scipy `least_squares` raises "Residuals are not finite in the initial point" on a non-finite residual at x0.
- *Correction:* Drop market-side NaN IVs before the fit (counted). Turn model-side NaN IVs into a finite, counted penalty residual. Exclude low-vega quotes (vega ≤ 1e-6·S) from default fits.

**MS-33** · ADDITIONAL (M) · MASTER §3.7 ("w_i = market vega or 1") with HP §6 A4 ("parameter standard errors")
- *Issue:* The classical s²(JᵀJ)⁻¹ standard error is valid only when the weights are inverse noise variances. Under vega weights it misstates the sampling spread by 1.5–2×.
- *Evidence:* Merton σ .15, λ .6, μ_J −.12, δ .10; S 100, r 3%, q 1%; τ .25 / .5 / 1 × 13 k ∈ [−.3, .2]; iid IV noise .002, 40 seeds (10000..10039).
  - Vega weights: Monte Carlo sd [.0038, .1788, .0351, .0168]; mean classical SE [.00578, .3420, .0687, .0289] (ratio 1.52–1.96); mean sandwich SE [.00378, .2075, .0406, .0166] (ratio 0.99–1.16).
  - Unit weights: classical / Monte Carlo .92 / .86 / .71 / .64.
- *Correction:* Default to the sandwich (HC1) SE under vega weights. Use the classical form only for inverse-variance weights.

**MS-34** · ADDITIONAL (L) · MASTER §2.4 bug #15; §3.7 ("IV-space, vega-weighted, multi-expiry — fixes bug #15's pathology"); §6.9 ("demonstrate ... as a cautionary test")
- *Issue:* The quote design (multi-expiry, OTM), not the residual space or the weighting, removes the pathology. Under iid price noise, unweighted price-space LS is the efficient estimator. "Implausible σ*" was not reproduced.
- *Evidence:* Merton truth as MS-33; 25 seeds (20000..); quote noise U(−1, 1)·0.5·max(.05, .02P).
  - RMS error [σ, λ, μ_J, δ]: price space, one expiry (.25), calls K 50..105: .0162 / .759 / .223 / .118 (max |Δσ| .049). IV space on the same single-expiry ITM data: .0154 / .546 / .801 / .761. IV vega-weighted, three expiries, OTM: .0056 / .294 / .056 / .036.
  - Sandwich SE(σ) (Merton σ .15, λ .5, μ_J −.10, δ .15), single expiry T .25 calls K 60..105 vs 27 multi-expiry OTM quotes: iid price noise (0.05 tick/√12) 0.0062 (price, unweighted) vs 0.0028 (IV, vega); iid 1-vol-pt IV noise 0.0637 vs 0.0180. IV vega-weighted on the single-expiry quotes: 0.0085 / 0.0520.
  - One tick-rounded realization gave a smaller σ error in price space (−0.0025) than in IV space (−0.0075).
- *Correction:* Describe vega-weighted IV LS as price LS weighted by 1/vega (a noise-model choice). Test bug #15 through the design (SE ordering), never through a seeded "implausible" fit.

**MS-35** · ADDITIONAL (M) · MASTER §3.9 / §6.8 ("selecting the smallest positive real root"; extends MS-09)
- *Issue:* The smallest positive root of the ATM cubic can lie beyond the first local maximum of σ_ATM(α), where the expansion is meaningless. The Hagan correction factor can also turn negative.
- *Evidence:*
  - f .05, T 10, β .5, ρ −.9, ν 1: branch maximum σ_ATM 0.15521235163846303 at α 0.08618918. σ_ATM .16 has the single real root α 2.24268555 and gives σ_B(0.5f) = 27.05.
  - β 1, ρ −.9, ν 1.5, T 10: maximum reachable σ_ATM 0.026389612268518502 at α 0.0884259; σ_ATM .2 has no real root.
  - F = K = 100, T 10, α .2, β 1, ρ −.9, ν 1.5: correction factor 1 − 1.078125, σ_ATM = −0.015625.
- *Correction:* Take the smallest positive root below the first positive stationary point of the cubic, else NaN with a reason and the maximum reachable σ_ATM. Return NaN with "hagan_expansion_breakdown" when the factor is ≤ 0.

**MS-36** · ADDITIONAL (L) · MASTER §3.9 ("vega = bump α, equivalent to proportional vol-curve shifts, rescaled by σ_B/σ_ATM")
- *Issue:* The two are equivalent only at K = F (or when σ_B ∝ α: β = 1, ν = 0).
- *Evidence:* S1 (F 100, T 1, r 3%, α .2, β 1, ρ −.5, ν .5): exact (∂V/∂α)/(∂σ_ATM/∂α) 21.3498448 vs proportional 25.1900382 (+18.0%) at K 80; 24.8302979 vs 23.5234053 (−5.3%) at K 120. S2 (F .05, T 2, r 0, α .03, β .5, ρ −.3, ν .4): +17.2% at K .04.
- *Correction:* Define the Hagan vega as the α-bump rescaled by ∂σ_ATM/∂α. Report the proportional-shift vega as a separately labelled approximation.

**MS-37** · ADDITIONAL (M) · MASTER §6.6 ("smile generation produces a convex IV smile for OTM wings")
- *Issue:* Merton implied vols are convex near the money but concave in the wings (all exponential moments are finite, so implied variance grows sublinearly in |x|).
- *Evidence:* σ .2, λ 1, μ_J 0, δ .3, S 100, r 3%, q 1%, T 0.1 (F 100.2002). IV at x = ln(K/F):
  - x = .20 / .25 / .30: 0.4673020451 / 0.5210145420 / 0.5682266667 (second difference −6.50e-3);
  - x = −.30 / −.25 / −.20: 0.5156696176 / 0.4704398081 / 0.4193304572 (−5.88e-3);
  - x = −.05 / 0 / .05: 0.2820611849 / 0.2778073170 / 0.2990347241 (+2.55e-2).

  On x ∈ [−.4, .4] step .01: 48 of 79 interior points concave at T .1, 35 at T .25, 5 at T 1, 0 at T 3.
- *Correction:* Test price convexity in K (no-arbitrage), and IV convexity only near the money (|x| ≲ σ√T). Test the skew sign = sign(μ_J) instead of wing convexity.

**MS-38** · ADDITIONAL (L) · MASTER §4 item 7 ("SE across estimators ... assert SE ordering in tests": plain / antithetic / Δ-CV / Δ+Γ-CV / combined)
- *Issue:* The last step is not robust. Antithetic sampling on top of the Δ-CV alone is worse at fixed M: the Δ-hedge residual ½ΣΓS²σ²(Z² − 1)dt is even in Z, so pair members are near duplicates.
- *Evidence:* S = K = 100, T 1, r .08, q .03, σ .25, N 52, M 100k. VRF_combined / VRF_Δ+Γ = 0.98–1.14 over five cells (ATM call 5666 vs 5762: combined worse). Antithetic + Δ-CV SE .00482 vs Δ-CV .00347 (ratio 1.39 ≈ √2).
- *Correction:* Assert plain > antithetic (ATM / ITM) > Δ-CV > Δ+Γ-CV with margins, and combined only within a band of Δ+Γ. Never default to antithetic + Δ-CV.

**VS-24** · ADDITIONAL (L) · VS §6.6 validation and catalog VS.C11 ("adjustment → 0 as vol-of-vol → 0")
- *Issue:* True for continuous quadratic variation only. For the contract's discretely monitored σ²_R with N observations, the gap at ξ = 0 is the χ floor σ[1 − √(2/N)Γ((N+1)/2)/Γ(N/2)] ≈ σ/(4N).
- *Evidence:* σ 20%, zero drift, exact χ²: E√(Σr²/T)/σ = 0.9881702533 / 0.9960397751 / 0.9990084310 at N 21 / 63 / 252. The gaps 0.236595 / 0.079204 / 0.019831 vol pts are as large as the continuous Heston gap at ξ .2 (0.2306; κ 2, θ = v0 .04, T 1). Brockhaus-Long with Var = 2σ⁴/N: 19.980159 vs exact 19.980169 (N 252).
- *Correction:* State the limit for continuous quadratic variation. Label outputs continuous-monitoring, or include the discrete term.

### Clarifications to existing entries (no new id)

- **MS-02:** the limit is confirmed, σ∞ = 0.1932398480 (p* = 0.4836629655; κ 2, θ = v0 .04, ξ .4, ρ −.7). The θ* seed bias: σ∞² = 0.03734 vs θ* = 0.04 (−6.6%), and the T = 1 ATM IV² is 0.03465 (−13%). Feller-violating κ 1.5, θ .06, ξ .8, ρ −.5, v0 .03: σ∞ = 0.2289164388 vs √θ = 0.2449490.
- **MS-09:** the direct form of x(z) with the |z| < 1e-6 series cutoff loses up to 6.7e-11 (ρ 0) and 1.6e-7 (ρ .999) relative accuracy just above the cutoff, and 3.3e-8 at z = −3000 (ρ .999). At K = f(1 ± 1e-12) it is off by 1.6e-6 / 3.4e-6 in vol. The log1p form with the rationalized z < −1 branch stays ≤ 1.7e-13. A complex-step derivative through the log form at K = F drops the −ρz/2 term (α-fixed Δ 0.5817065 instead of 0.5720710 at S1).
- **MS-05:** the Γ control variate is defined with the exact conditional second moment S_i²(e^{(2b+σ²)dt} − 2e^{b dt} + 1), so E[cv2] = 0 for any adapted Γ; β2 = ½; the regression (b1, b2) → (0.997, 0.495) at N 52. MS-05's per-path sds (N 52: 1.83 / 1.10 / 1.10; N 12: 2.60 / 2.23 / 2.22) and β (1.021 / 1.007 / 1.0015) re-measured to 0.6%.
- **VS-08 / catalog VS.C11:** the card's Taylor values 19.06 / 16.32 / 11.63 used an Euler Monte Carlo variance. With the exact Var they are 19.048109 / 16.192436 / 11.432982, and the exact K_vol is 19.162190 / 17.507637 / 15.891341 (ξ .4 / .8 / 1.2). Tests use the exact values. The naive and cancellation-free transforms differ by ≤ 4.7e-10 vol pts.
  - VS-08's "always overstates the convexity adjustment" is not universal. The leading-order sign of exact − BL is that of μ3/(16m^{5/2}) − 15V²/(128m^{7/2}) (m = E X, Var X ≈ Vξ², third central moment ≈ μ3ξ⁴).
  - It is negative (−3.5e-5·ξ⁴) at κ 1, θ .04, v0 .09, T .25 (BL above exact by 1.7e-8 / 2.0e-8 vol pts at ξ .05 / .1) and positive in the other cells (e.g. +0.0454·ξ⁴ at κ 2, v0 .04, T 1).
- **MS (cross-spec Heston bounds):** MASTER §3.7 (κ (0.1, 15), ρ (−0.999, 0.5)) and HP §6 A4 (κ* [0.01, 20], ρ [−0.999, 0.999]) disagree. dlab defaults to HP §6 A4 and offers MASTER's as the preset `HESTON_BOUNDS_EQUITY`.
- **HP-04:** converged ATM skew −0.4367 / −0.4328 / −0.3924 / −0.2323 at τ .01 / .05 / .25 / 1 vs the limit −0.4375 (κ 2, θ = v0 .01, ξ .25, ρ −.7). Use the limit for seeding at τ ≤ 0.05 only.
- **HP-10:** AM (09:30 ET) vs PM (16:00 ET) settlement moves a 30-day 5% box rate by −4.5139 bp. The premium leg matters as much (catalog HP.C14 "cash-flow settlement dates"):
  - measuring τ from the trade instant when the premium settles T+1 biases a 30-day 5% box by −16.667 bp (0.05·29/30);
  - a 2-calendar-day error (a Monday trade on a Friday expiry under cash-flow dates) biases it by ±33.333 bp (28 vs 30 days).

  dlab measures τ between the caller's premium and payoff settlement instants. American-leg boxes (own CRR-4000): K 90/110, T 1, r 5%, q 2%, σ 20%: 19.72577925 vs European 19.02458849 (−361.94 bp); K 95/105, T .25, r 5%, q 0: 10.08750296 > D = 10 at a positive rate (HP-29's B ≥ D flag fires as a style artifact).
- **HP stale claims:** "calibration/least_squares.py EXISTS" (stale table): the module is created in Phase 7.

### Review-round clarifications (2026-11-30; no new id, counts unchanged)

The Phase 7 independent review found code defects, not new spec errors, so it adds no numbered entry. One finding
(R1-SS-04) sharpens the correction text of an entry above.

- **MS-35:** "below the first positive stationary point of the cubic" holds only when that stationary point is a local
  maximum. With β = 1 the ATM relation is σ_ATM = c1·α + c2·α², c1 = 1 + (2 − 3ρ²)ν²T/24, c2 = ρνT/4. When c1 < 0
  (it needs (3ρ² − 2)ν²T > 24) the first positive stationary point is a local minimum, and the valid root lies on the
  increasing branch beyond it. Evidence (F 1, T 10, β 1, ρ .99, ν 3, σ_ATM .3): c1 −2.526125, c2 7.425, α 0.43343671
  with correction factor c1 + c2·α = 0.69214 > 0 and hagan_atm_vol(α) = 0.3 to rounding. The literal rule returned NaN
  with a negative "branch maximum" (−0.2149). Corrected rule: only a local maximum (g″ < 0) ends the increasing branch;
  take the smallest positive root with g′ > 0 and a positive correction factor, else NaN with a reason
  (`dlab.vol.sabr.alpha_from_atm`, fix round).

## Phase 8 additions (2026-11-30)

Found while designing plan Phase 8 (reference replications and research labs: the Bachelier 1900 pricer and lab,
Markowitz 1952 mean-variance, the Heston 1993 replication and the P-scenario VaR pipeline, the statarb factor and
cointegration lab, the Track A identification lab, the Greeks regimes and shadow surfaces, the Track D relationship
graph). Each item was first measured by the Phase 8 interface contract's readers and critics with their own
numpy/scipy scripts. At wave 0 (gate G0) the lead **re-measured every number below** on numpy 2.5.5 / scipy 1.18.1
and on numpy 1.26.4 / scipy 1.11.4, with independent numpy/scipy re-computations that import no `dlab` code:
- own Bachelier formulas with a Brent h(m) inversion checked by quadrature;
- an own SLSQP probe with an exact long-only support enumeration;
- an own Heston characteristic function (the Albrecher form of Heston's Eq. 17), a composite Gauss-Legendre density
  checked against `scipy.integrate.quad`, and cumulants by a Cauchy-contour FFT;
- the readers' seeded designs for the AR(1), Marchenko-Pastur and identification checks;
- exact CDF distances from `scipy.stats`, an own CRR lattice and own generalized BSM Greeks.

Every value reproduced on both stacks, except where an entry says otherwise: MK-25 is version-dependent by nature,
and MS-40 and GV-31 state their corrected numbers.

The same reference computations are ported into the independent Phase 8 test oracle package
`src/dlab/tests/_p8_oracle/` (one module per domain, self-tested in `tests/infra/test_p8_oracle_<domain>.py`; it
imports no `dlab` code beyond the repository's earlier test oracles). The tests take their goldens from that package.

Id map at kickoff, re-derived from the `**XX-NN**` entry headings at line start at the Phase 7 close-out commit
(309 numbered entries; highest headings GV-30, RV-27, MS-38, DO-28, HP-33, VS-24, ME-28, BS-25, GP-27, MK-24,
BA-25; next free ids BA-26, MK-25, HP-34, MS-39, GV-31, RV-28, DO-29, VS-25, ME-29, BS-26, GP-28): BA-26 … BA-28 →
BA-26 … BA-28, MK-25 → MK-25, HP-34 → HP-34, MS-39 … MS-40 → MS-39 … MS-40, GV-31 … GV-34 → GV-31 … GV-34 (the
Phase 7 close-out consumed no id after the drafting-time register).

Notation: Bachelier σ_T = σ_N√T (a = k√t = σ_T/√(2π) in the paper's units, t in days), d = (F − K)/σ_T, φ / Φ the
standard normal pdf / cdf. Markowitz: Σ̃ = Σ/(trace Σ/N), μ̃ = (μ − mean μ)/ptp μ (the normalized problem). Heston: κ,
θ, ξ (vol-of-vol), ρ, v0; κ_n the n-th cumulant of x = ln(S_T/S_0). statarb: q = N/T, λ+ = σ²(1 + √q)², b the AR(1)
slope. Relationship-graph edge numbers are those of SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §4.1.

### New entries

**BA-26** · ADDITIONAL (M) · ERRATA BA-08 (the "store exact computed values … as the regression baseline" list)
- *Issue:* BA-08's 4-dp prime baseline (0.7071, 0.4710, 0.2460 / 0.4270, 0.3322, 0.2021) does not reproduce.
- *Evidence:* k = 5, t = 30: σ_T = 5√30·√(2π) = 68.646842. Brent root of h(m) = σ_Tφ(m/σ_T) − m(1 − Φ(m/σ_T)),
  checked by quadrature of E[(X − m)+] (≤ 7.1e-15):
  - h = 50 → m −37.325083, P_ex 0.706685, P_profit 0.426756;
  - h = 25 → m 4.912440, P_ex 0.471476, P_profit 0.331511;
  - h = 10 → m 47.266017, P_ex 0.245557, P_profit 0.202081.

  Exact minus the BA-08 list: −4.15e-4, +4.76e-4, −4.43e-4 / −2.44e-4, −6.89e-4, −1.92e-5. BA-08's own 3-dp
  evidence (0.707, 0.471, 0.246 / 0.427, 0.332, 0.202) is consistent; its "spread 12.68" is m + h = 12.674917.
- *Correction:* Use the 6-dp values recomputed by an independent closed form inside the test; never the BA-08 4-dp
  list.

**BA-27** · ADDITIONAL (L) · BACHELIER §3.5 / §9.2 ("∂²C/∂K² = Gamma"; the density equals Gamma)
- *Issue:* The identity holds only in undiscounted forward space.
- *Evidence:* In discounted spot space Γ_S = e^{(r−2q)T}φ(d)/σ_T while ∂²V/∂K² = e^{−rT}φ(d)/σ_T, a ratio
  e^{2(r−q)T} = (∂F/∂S)². At S 100, K 102, T 0.5, r 0.05, q 0.02, σ_N 12: central differences give Γ_S 0.0471732 and
  ∂²V/∂K² 0.0457790, ratio 1.0304545 = e^{0.03}.
- *Correction:* Apply the identity to the forward-space price, or test e^{rT}∂²V/∂K² = forward-space Γ.

**BA-28** · ADDITIONAL (L) · catalog BA.C02 degenerate branch ("Γ = Vega = Θ = 0 at σ_T = 0")
- *Issue:* At F = K the σ_T → 0 limit of Γ = φ(0)/σ_T is a Dirac mass, and vega = √Tφ(0) ≠ 0 at σ_N = 0, T > 0.
- *Evidence:* Γ(σ_N = 10^{−k}, F = K, T = 1) = 0.39894·10^k (k = 1, 2, 4, 6); vega(σ_N → 0, F = K, T = 1) →
  √Tφ(0) = 0.3989422804.
- *Correction:* Off the money Γ = Θ = 0 and vega = 0. At F = K, Γ is NaN plus a warning (owner decision R2),
  vega = √Tφ(0), and Θ = 0 for T > 0 (NaN at T = 0).

**MK-25** · ADDITIONAL (M) · ERRATA MK-13 ("SLSQP at E = max μ also returns (.5, .5, 0)") and MARKOWITZ Alg C endpoint
- *Issue:* At E = max μ the target equality plus the active bounds violate LICQ. SLSQP's answer there is
  scipy-version dependent and can be a false success.
- *Evidence:* μ = (.10, .10, .05), Σ = [[.04, .002, .001], [.002, .04, .001], [.001, .001, .02]]; exact endpoint
  (.5, .5, 0), V 0.021.
  - Normalized SLSQP (analytic jacobians, ftol 1e-12 and 1e-15, equal-weight start): numpy 2.5.5 / scipy 1.18.1
    returns (0.414934847063, 0.585065152937, 0), success=True, V 0.0215499 (+2.62%); numpy 1.26.4 / scipy 1.11.4
    returns (0.5, 0.5, 0) to 4e-10.
  - Unnormalized, default ftol: (0.146447, 0.853553, 0), V 0.0305, "Inequality constraints incompatible" on scipy
    1.18.1; (0.953596, 0.046404, 0), V 0.0366, success=True on scipy 1.11.4.
  - Relative KKT stationarity max|((Σx) − ν1 − γμ)_S|/V of the false success: 0.150. Over 920 healthy points
    (40 random 6-asset daily universes × 23 interior targets, warm-started normalized SLSQP) the worst is 2.32e-5,
    on both stacks.
- *Correction:* Compute the endpoint as the GMV restricted to argmax μ, never with the target equality. KKT-verify
  every SLSQP point with a 1e-4 relative stationarity threshold.

**HP-34** · ADDITIONAL (L) · HESTON §4.1 / §4.3 and catalog HP.C17 ("density integrates to 1")
- *Issue:* On the plotting grid the check fails for the Fig 3 ξ = 0.4 density (exponential Heston tails).
- *Evidence:* Table 1 (κ 2, θ = v0 0.01, τ 0.5, r = q = 0) with ξ 0.4, ρ 0; cumulants κ1 −0.0025, κ2 5.0084046e-3
  (contour FFT; κ1 equals the closed form −E[∫v]/2). Trapezoid over 4001 points:
  - on [−0.6, 0.6]: mass 0.999980, variance short by 0.17% (pdf(−0.6) 2.2e-4, pdf(0.6) 1.2e-4);
  - on [−2.5, 2.5]: mass 1.000000000000, mean and variance equal κ1 / κ2 to 1e-13 relative.
- *Correction:* Run mass and moment checks on a wide grid or by quadrature; never on the plotting grid.

**MS-39** · ADDITIONAL (M) · MASTER §3.11 s-score ("κ = −ln b/dt … discard names with half-life above a threshold")
- *Issue:* Over short windows b̂ is biased down, so κ̂ is biased up and a half-life filter admits slow names.
- *Evidence:* Stationary AR(1) windows of 61 points (60 regressions), dt 1/252, 4000 reps, seed 7:
  - mean b̂ − b = −0.0757 / −0.0697 / −0.0591 at κ 8.4 / 25.2 / 63 per year (Kendall −(1 + 3b)/n: −0.0650 /
    −0.0619 / −0.0556);
  - median κ̂ 25.1 / 40.7 / 78.5;
  - P(b̂ ∈ (0, 1)) 0.9895 / 0.9995 / 1.0.
- *Correction:* Document the bias and validate filters by simulation. A Kendall-adjusted b is an opt-in flag only.

**MS-40** · ADDITIONAL (L) · MASTER §3.11 ("k by … Marchenko-Pastur noise edge", "T/N")
- *Issue:* The edge is under-specified, and the spec's T/N is the inverse of q = N/T in (1 ± √q)².
- *Evidence:* N 100, T 500, plain edge λ+ = (1 + √0.2)² = 2.094427191.
  - Pure noise (400 seeds): k ≥ 1 in 34 of 400 (8.5%).
  - Planted 3-factor model (loading sd 0.6, unit idiosyncratic variance, 200 seeds): plain edge k = 3 in 200 of 200.
  - The same model with the bulk-mean rescaled edge (60 seeds): k ∈ {6, 7, 8, 9} in 60 of 60 (4 / 17 / 26 / 13).
  - q = N/(T − 1) gives λ+ 2.0957 (the drafting contract printed 2.0953).
- *Correction:* State σ² and q explicitly (default σ² = 1, q = N/T) and report the margins.

**GV-31** · ADDITIONAL (L) · GREEKS §4.1 relationship table, edge 39 (the e^{−λX} label)
- *Issue:* The label is wrong under the scale convention that §4.1 adopts.
- *Evidence:* X ~ Exponential(scale λ), λ = 2: P(e^{−λX} ≤ u) = u^{1/λ²}, so sup|u^{1/λ²} − u| = 0.4724704 at
  u = 4^{−4/3}. One-sample KS, n 1e5, seed 20261129: printed form D 0.4728; corrected e^{−X/λ} D 0.0019, p 0.87 (the
  drafting run, on another stream: D 0.0025, p 0.56). At λ = 1 the printed form passes (D 0.0023), so a λ = 1 test
  cannot see the error.
- *Correction:* Use e^{−X/λ}; tests use λ ≠ 1.

**GV-32** · ADDITIONAL (M) · GREEKS §6 A10 and catalog GV.C16 ("limit edges: KS distance monotone decreasing along
n = 10, 100, 1000")
- *Issue:* A sampled KS distance cannot see O(1/k) limit errors, and KS p-values are invalid for discrete targets.
- *Evidence:* Exact sup-CDF distances at k = 1000: 1.08e-3 (edge 4), 1.32e-4 (edge 7 with N = 10k), 2.71e-4 (8),
  6.88e-5 (20), 1.58e-4 (24), 7.39e-4 (29). All are below the n = 1e5 KS noise ≈ 0.87/√n = 2.75e-3. Every limit
  edge's exact distance is strictly decreasing along k = 10, 100, 1000 (edge 7 with N = 100k: 1.33e-3, 1.32e-4,
  1.32e-5). A hypergeometric with N = 10 and 10 draws takes the whole urn (degenerate).
- *Correction:* Use exact CDF distances for limit edges (N ≥ 10K for the hypergeometric), exact pmf / convolution
  identities for discrete edges, and KS only for continuous targets.

**GV-33** · ADDITIONAL (L) · GREEKS §4.5 D5 and plan §5.2 ("convergence tested as order (log-log slope)")
- *Issue:* Off the money the CRR error on a doubling n-grid is non-monotone, so its fitted slope is misleading.
- *Evidence:* BS(100, 110, .5, .03, .01, .25) = 3.723010045183269.
  - n·err = −0.07, −0.68, +0.96, +0.18, +1.26, +1.23, +0.39 at n 25 … 1600; fitted slope −0.669.
  - Envelope max_{n∈[N,2N]}|err| = 2.908325e-2, 1.450682e-2, 8.194120e-3, 4.220683e-3 at N 50 / 100 / 200 / 400
    (slope −0.92).
  - At the money (S = K = 100, T 1, r .05, σ .2), even n: n·err → −2.000 (−1.9972 at n 100, −1.9997 at 6400).
- *Correction:* Test the envelope, or even n at the money.

**GV-34** · ADDITIONAL (L) · GREEKS §4.5 G4 ("normalize each to its own max") and the S5 narrative
- *Issue:* (a) The band-max |charm| grows like 1/τ (GV-03), so its own-max normalization is set by the session floor.
  (b) Under flat-σ single-option BSM, |volga| and |vanna| peak at essentially the same sessions-to-expiry.
- *Evidence:* K 7500, σ .18, r = b = 0, quantity −1000, m_o 100, m_f 50, A 252, sessions geomspace(0.1, 252):
  - argmax sessions at S/K .95: volga 20.40, vanna 21.59, charm 6.86; at S/K 1.05: 18.46 / 17.67 / 6.14;
  - volga / vanna argmax ratio 0.94–1.04 over S/K ∈ {.95, .98, .99, 1.01, 1.02, 1.05};
  - the band-max |charm| over S/K ∈ [.95, 1.05] peaks at the 0.1-session floor.
- *Correction:* Declare the floor and the range. Report the "months volga, weeks vanna" narrative as not reproduced
  by single-option BSM; "charm last" is reproduced.

### Clarifications to existing entries (no new id)

- **MK-04 / MK-17:** the printed eigenvalues [.0063, .2537] and [0, .2] are those of the Hessian 2H of V(X₁, X₂),
  not of the footnote-8 matrix H (eig 0.0031534156, 0.1268465844; 2H: 0.0063068312, 0.2536931688; the duplicate-asset
  case 2H: 0, 0.2). The positive-definiteness conclusion is unchanged.
- **GV-04(c):** for flat-σ, common-expiry multi-leg positions ν = ΓS²στ is linear in the legs, so the flip is still a
  plane (7400 / 7600 call spread at 4 sessions: R = 1.000000 at every S in 7200–7800). It is not a plane with per-leg
  σ (.20 / .16: R 0.86 / 0.49 / 1.83 / 1.25 at S 7300 / 7450 / 7550 / 7700) or with mixed expiries (7500 calendar,
  4 vs 24 sessions: 0.077 / 0.375 / 0.375 / 0.086).
- **GV-12:** the daily R1 deviation depends on the design: 7.3e-3 in GV-12's unrecorded design, 1.059e-3 in the
  Phase 8 contract's design (σ .2, r = q = 0, S0 100, K = S0/U(.9, 1.1), τ ∈ {10, 30, 90}/252, n 20000, seed 12345,
  vega column dropped; max|β − 1| 7.711e-5 / 2.658e-4 / 1.059e-3 at 5 min / 1 h / 1 day). Tolerances are per
  horizon, and the lab records its clock.

### Review-round additions

Found by the Phase 8 independent review (finding R4-IG-01, area R4 identification / Greeks labs) and fixed tests-first
in the fix round. The reviewer measured the evidence with an own BSM (`scipy.stats.norm`) and the library's synthetic
BS world; the fixer re-ran it before and after the fix, and the integrator re-ran the probes on the green tree
(numpy 2.5.5 / scipy 1.18.1). It is the only review finding that is a spec error; the other 25 findings were code or
test defects.

**GV-35** · ADDITIONAL (M) · GREEKS §3.7 R2 (and R5 / R6, which re-run R2): "y_i = ΔV_i − Δ_iΔS_i (delta-hedged P&L,
financing-adjusted)" combined with the residual y_i − ν_iΔσ_i − Θ_iΔt_i − ½Γ̂_BΔS_i²
- *Issue:* The BSM Θ already carries the carry term rV − bSΔ (GP-03: for a self-financed delta hedge that term is
  offset by the hedge financing). Subtracting ΘΔt from a y that is already financed, y = ΔV − ΔΔS − r(V0 − ΔS0)Δt as
  the Phase 8 contract writes it, counts the financing twice: the residual is ≈ ½ΓΔS² − r(V0 − ΔS0)Δt, so a
  through-origin fit on ½ΔS² gives Γ̂ ≈ Γ − (2/3)·r(V − ΔS)/(σ²S²) for Gaussian moves. For a call V − ΔS < 0, so the
  bias is positive and does not shrink with the horizon. At r = 0 the spec form is exact.
- *Evidence:*
  - Deterministic, own BSM: ATM call, σ .18, Δt 1/252, moves ±{.25, .5, 1, 1.5, 2}%, r .05. Γ̂/Γ − 1 is +0.081 /
    +0.117 / +0.203 at τ 10 / 30 / 90 sessions with the spec residual, and +0.018 / +0.006 / +0.002 with the
    unfinanced residual, equal to the r = 0 values +0.017 / +0.006 / +0.002 (the Taylor remainder).
  - BS-world Monte Carlo (n 20000, σ .2, μ 0, S0 100, K/S0 ∈ (.9, 1.1), τ 10 / 30 / 90 sessions, 78 steps per
    session, horizons 1 h and 1 d, seed 12345, HAC, 24 bucket tests of H0 Γ̂ = Γ_BS, which is true): with the spec
    residual the median Γ̂/Γ_BS − 1 is +0.117 (1 h) / +0.114 (1 d), max +0.50, and 18 of 24 tests reject at r .05,
    q 0 (+0.112 / +0.110, 18 of 24 at r .05, q .02); at r = 0 it is −0.0001 / +0.004 with 0 of 24. With the
    unfinanced residual the median error is about 0, the maximum 0.073 and 0 of 24 reject at (r, q) = (0, 0),
    (.05, 0) and (.05, .02).
- *Correction:* Use the unfinanced residual ΔV − ΔΔS − νΔσ − ΘΔt (equivalently y − νΔσ − (Θ − r(V0 − ΔS0))Δt); it
  equals the spec form at r = 0. Implemented in `dlab.attribution.identification` (R2, R5, R6; fix round R4-IG-01);
  the test oracle `_p8_oracle.ident` uses the same residual. Related note (no separate id): the financed y above omits
  the short-stock dividend; the fully financed hedge is ΔV − ΔΔS − (rV0 − bΔS0)Δt, which differs by +qΔS0Δt. Only
  R3 (y/V) uses y, and it keeps the contract-literal y with the pair-dependent offset +qΔS0Δt/V0 documented as a
  limitation (owner question in CHANGELOG v0.9.0).

### Review-round clarifications (2026-11-30; no new id, counts unchanged)

From the Phase 8 build (builder B6) and the review / fix round. They sharpen evidence or correction text of entries
above and add no numbered entry.

- **GV-12:** the R1 max|β − 1| in a noiseless constant-σ BS world is a sample statistic of the omitted Taylor
  remainder, and single-seed values understate it. Over 200 seeds at n 20000 (oracle world, vega column dropped) the
  median / 99th percentile / maximum are 3.60e-4 / 1.39e-3 / 1.86e-3 at 5 min, 1.18e-3 / 4.90e-3 / 6.36e-3 at 1 h and
  3.24e-3 / 1.24e-2 / 1.54e-2 at 1 d; the library world at seed 12345 gives 8.4e-5 / 2.82e-3 / 4.74e-3. Tolerances
  are set from the seed distribution (2.5e-3 / 8e-3 / 2e-2), and a higher-order design (speed, charm and color
  columns added) brings Δ, Γ and Θ within 1e-4 / 1e-3 / 5e-3 of 1 (oracle maximum over 50 seeds 3.8e-5 / 4.5e-4 /
  2.8e-3).
- **BA-18:** the ATM closed form σ_N = (C/DF)·√(2π/T) is exact only at F = K. Choosing it from an absolute moneyness
  band alone is wrong when σ_T is of the size of the band: such cells returned a vol 6–12% wrong coded "ok" (review
  R1-BA-01). `vol.implied.implied_normal_vol` takes the closed form only when |F − K| is also ≤ 1e-14·v·√(2π) (v the
  time value) and solves every other cell by Newton.
- **MK-10:** the exact i.i.d. compounding formulas cancel in floating point (two powers of about 1.22 are subtracted).
  Computed as μ_k = expm1(k·log1p(μ)) and Σ_k = G^k·expm1(k·log1p(σ/G)) with G = (1 + μ_i)(1 + μ_j), the m 4e-4,
  s 0.01, k 252 example is E 0.10603311665110604, V 0.031192247903151126 (exact rational arithmetic, rounded once);
  the float form loses about three digits (up to 1e-12 relative in V; review R2-5).
