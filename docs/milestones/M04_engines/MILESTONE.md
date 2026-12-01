# M04 — American and stochastic-volatility engines (v0.11.0 → v0.12.0)

| | |
|---|---|
| Status | complete; merged to `master` |
| Branch | `models/m04-engines`, from the M03 branch head `1f3574f` (master after the M03 merge is merged in at close) |
| Commit range | `cb17642` → the close-out commit (tag `m04-engines`) |
| Version | 0.12.0 |
| Suite | numpy 2.x (Python 3.12): 23,171 passed, 8 skipped, 0 failed; numpy 1.26 floor (Python 3.11): 22,477 passed, 104 skipped, 0 failed. Run on 2026-12-01. |
| Plan | `PLAN.md` (Claude's choice of next milestone, at the owner's request, 2026-12-01) |

## Goal

Build the American and stochastic-volatility engines the plan deferred and the catalog specifies: Bjerksund-Stensland
2002 (MS.C17), PSOR (MS.C14), Longstaff-Schwartz LSM (MS.C23), Andersen QE for Heston (MS.C20) and Bates (MS.C21),
with charts comparing them.

## What shipped

| Engine | Where | In plain words |
|---|---|---|
| Bjerksund-Stensland 2002 | `approximations.price(method="bjs2002")`, `approximations.bvn_cdf` | A fast formula for American options with two exercise triggers |
| PSOR | `finite_difference.price(..., american_solver="psor")` | An iterative grid solver for the early-exercise rule, next to the default projection |
| Longstaff-Schwartz | `dlab.models.lsm.price` | Simulation that learns when to exercise early by regression |
| Heston QE | `heston.price_mc(..., scheme="qe")` | A more accurate way to simulate moving volatility (Andersen 2008) |
| Bates | `dlab.models.bates.price`, `price_mc` | Moving volatility plus price jumps, by formula and by simulation |
| Charts | `dlab.viz.gallery` `american_engines`, `heston_schemes`; 91 dashboard panels | All American engines side by side; QE versus Euler bias |

## How to look at it

- Dashboard panels "American engines compared" and "Heston simulation schemes" in `notebooks/dlab_dashboard.ipynb`.
- Traceability: `docs/TRACEABILITY.md` section M04 (TR-M04-01 … TR-M04-07).

## Open points

- Bjerksund-Stensland 2002 late trigger: Haug's h(t1) versus the paper's possible h(T − t1). Both are feasible
  exercise strategies and therefore lower bounds; the implementation follows Haug.
