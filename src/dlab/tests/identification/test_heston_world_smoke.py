"""ID-G9: the Heston (rho < 0) identification world runs, is labelled and shaped, and is reported as found
(contract §7.2; ID7, ID8; spec §6 A6 step 2).

No numeric assertion on the identification results (ID7: "if the Heston lab does not reproduce contamination, that
is a finding to report, not to tune away"); they are printed. Checked: the panel's labels (S "P"; V, iv
"Q-model:heston"), shapes and finiteness, the t0 implied vols reprice the panel values through the oracle's own BSM
(rtol 1e-8: the IV inversion is consistent), the lam rules of ``heston.simulate_paths`` (Q params need lam for the
P dynamics; P params carry their own), seed replay, and the overnight refusal.

Sources: Phase 8 interface contract §0.3 ID7, ID8, §7.1 (simulate_heston_world), §7.2 (ID-G9); catalog GV.C11.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.identification import identify
from dlab.attribution.panel import build_pairs
from dlab.attribution.synthetic import simulate_heston_world
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

A = 252.0
HP = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
KW = dict(mu=0.05, r=0.02, q=0.01, S0=100.0, strikes=[90.0, 100.0, 110.0], taus=np.array([10.0, 30.0]) / A,
          horizons=("5min", "1d"), n_paths=40)


@pytest.fixture(scope="module")
def world():
    w = simulate_heston_world(params=HP, lam=0.5, **KW, seed=8)
    ps = build_pairs(w, horizons=("5min", "1d"), moneyness_edges=[0.8, 0.95, 1.05, 1.25],
                     maturity_edges=[0.0, 20 / A, 1.0])
    return w, ps, identify(ps, spot_vol_beta=-0.8)


def test_panel_labels_shapes_and_finiteness(world):
    w, ps, _ = world
    assert dict(w.measures) == {"S": ("P",), "V": ("Q-model:heston",), "iv": ("Q-model:heston",)}
    assert w.n_rows == 40 * 3 * 2 * 3                                        # paths x K x tau x (t0, 5min, 1d)
    assert np.all(np.isfinite(w.S)) and np.all(w.V >= 0.0)
    assert w.diagnostics["world"] == "heston" and w.diagnostics["lam"] == 0.5
    assert w.diagnostics["params_simulated"]["measure"] == "P"
    assert w.diagnostics["params_pricing"]["measure"] == "Q-model:heston"
    assert ps.measures["dV"] == ("Q-model:heston",) and ps.measures["y"] == ("Q-model:heston", "P")
    assert ps.n_pairs("5min") + ps.n_dropped["5min"] == 240


def test_t0_implied_vols_reprice_the_panel_values(world):
    w, _, _ = world
    t0 = w.trading_time == np.floor(w.trading_time)
    sel = np.flatnonzero(t0 & np.isfinite(w.iv))[:30]
    for i in sel:
        v = O.bs_greeks_scalar(w.S[i], w.K[i], w.trading_tau[i] / A, w.r[i], w.b[i], w.iv[i])["V"]
        assert_close(v, w.V[i], rtol=1e-8, atol=1e-10)


def test_results_are_reported_as_found(world):
    _, ps, rep = world
    assert rep.diagnostics["heston_world_note"].endswith("never asserted (ID7)")
    for h in ps.horizons:
        r1, r2, r6 = rep.r1[h], rep.r2[h], rep.r6[h]
        assert r1["columns"] == ("delta", "gamma", "vega", "theta")              # dsigma varies: vega kept
        print(f"Heston world {h}: R1 loadings {np.round(np.asarray(r1['loadings']), 4).tolist()}, "
              f"Corr(gamma_hat, gamma_bs) {r2['corr_bs']:.4f}, Corr(gamma_hat, gamma_sh) {r6['corr_shadow']:.4f}, "
              f"Corr(dS, dsigma) {rep.r4[h]['corr_dS_dsigma']:.4f}")
    rec = rep.to_record()
    assert rec["kind"] == "options" and set(rec["per_horizon"]) == set(ps.horizons)


def test_lam_rules_seed_replay_and_overnight_refusal():
    with pytest.raises(ValueError, match="lam"):
        simulate_heston_world(params=HP, **KW, seed=1)                            # Q params need lam for P paths
    hp_p = HP.to_p(0.5, provenance="test")
    with pytest.raises(ValueError, match="lam"):
        simulate_heston_world(params=hp_p, lam=0.5, **KW, seed=1)                 # P params carry their own lam
    a = simulate_heston_world(params=hp_p, **{**KW, "n_paths": 5}, seed=3)
    b = simulate_heston_world(params=HP, lam=0.5, **{**KW, "n_paths": 5}, seed=3)
    np.testing.assert_array_equal(a.S, b.S)                                       # same P dynamics, same stream
    assert_close(a.V, b.V, rtol=1e-10, atol=1e-12)
    with pytest.raises(ValueError, match="horizons"):
        simulate_heston_world(params=HP, lam=0.5, **{**KW, "horizons": ("1d", "overnight")}, seed=1)
