"""VS Figure 5 plot data: ``dlab.viz.varswaps.vs_jensen_gap_data`` (Phase 7 contract §10.1, §10.2 "F5 plot data").

The exact K_vol, the Brockhaus-Long K_vol and K_var equal the ``_p7_oracle.varswap`` values computed in this test
(own CIR Laplace transform in the u = sqrt(sT) form, own moments; rtol 1e-9); the ρ = 0 ATM implied vol equals the
oracle's own Lewis-pricer + bisection ATM IV (rtol 1e-8); the caption names every parameter and is built from the
data (no hand-typed number); importing ``dlab.viz.varswaps`` and building the data loads no matplotlib; figure
settings follow the input policy (ValueError naming the argument). No matplotlib is needed here.

Sources: Phase 7 interface contract §10.1 (``vs_jensen_gap_data``), §10.2 (F5 plot data; VC-G1, VC-G2, VC-G5, VC-G8
rows), §0.5; SPEC_variance_swaps §4 Figure 5, §3.7; catalog VS.C16; ERRATA VS-08, VS-10, VS-19, VS-24, HP-03.
"""
from __future__ import annotations

import math
import os
import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import varswap as O
from dlab.viz import varswaps as VV

BASE = {"kappa": 2.0, "theta": 0.04, "v0": 0.04, "T": 1.0}


@pytest.fixture(scope="module")
def data():
    return VV.vs_jensen_gap_data()


def _oracle_table(xi, *, kappa, theta, v0, T):
    kv = np.array([O.k_vol(kappa=kappa, theta=theta, xi=float(x), v0=v0, T=T) for x in xi])
    bl = [O.brockhaus_long_heston(kappa=kappa, theta=theta, xi=float(x), v0=v0, T=T) for x in xi]
    return {"k_var": O.k_var(kappa=kappa, theta=theta, v0=v0, T=T), "k_vol": kv,
            "k_vol_bl": np.array([b["k_vol_bl"] for b in bl]), "sd_over_mean": np.array([b["sd_over_mean"] for b in bl]),
            "unreliable": np.array([b["taylor_unreliable"] for b in bl])}


@pytest.mark.replication
def test_default_grid_equals_the_oracle_table(data):
    """Replication (exact to quadrature accuracy): VC-G1 / VC-G2 strikes on linspace(0.05, 1.2, 24)."""
    assert_close(data.xi, np.linspace(0.05, 1.2, 24), rtol=1e-15)
    ref = _oracle_table(data.xi, **BASE)
    assert_close(data.k_var, ref["k_var"], rtol=1e-12)
    assert_close(data.k_vol_exact, ref["k_vol"], rtol=1e-9, label="exact K_vol")
    assert_close(data.k_vol_bl, ref["k_vol_bl"], rtol=1e-9, label="Brockhaus-Long")
    assert_close(data.gap_exact, ref["k_var"] - ref["k_vol"], atol=1e-9 * ref["k_var"])
    assert_close(data.gap_bl, ref["k_var"] - ref["k_vol_bl"], atol=1e-9 * ref["k_var"])
    assert_close(data.sd_over_mean, ref["sd_over_mean"], rtol=1e-12)
    assert np.array_equal(data.taylor_unreliable, ref["unreliable"])
    assert_close(data.feller_xi, math.sqrt(2.0 * 2.0 * 0.04), rtol=1e-15)


def test_contract_vc_g1_cells_on_the_default_grid(data):
    """The printed VC-G1 cells ξ .1 / .4 / .8 / 1.2 sit on the default grid (documentation; oracle-checked above)."""
    for x, gold in ((0.1, 19.940964200), (0.4, 19.162189953), (0.8, 17.507636595), (1.2, 15.891340768)):
        i = int(np.argmin(np.abs(data.xi - x)))
        assert abs(data.xi[i] - x) < 1e-12
        assert_close(data.k_vol_exact[i], gold, rtol=1e-9)
    assert_close(data.k_var, 20.0, rtol=1e-14)


def test_jensen_gap_is_positive_and_taylor_flag_starts_at_xi_04(data):
    """VS-19: K_vol < K_var at every ξ > 0; VS-08: sd(X)/E(X) ≥ 0.5 flags every ξ ≥ .4 and no ξ ≤ .3 (on this
    cell sd(X)/E(X) ≈ 1.543 ξ, so the 0.05-step grid flags from ξ .35 on)."""
    assert np.all(data.gap_exact >= 1.4e-2)
    assert np.all(data.taylor_unreliable[data.xi >= 0.4 - 1e-12])
    assert not np.any(data.taylor_unreliable[data.xi <= 0.3 + 1e-12])
    # Brockhaus-Long never above the exact strike beyond rounding (VC-G2 sign rule)
    assert np.all(data.k_vol_bl <= data.k_vol_exact + 1e-7)


@pytest.mark.replication
def test_atm_iv_equals_the_oracle_lewis_atm_iv(data):
    """VC-G8 / F5: the ρ = 0 ATM IV (vol pts) equals the oracle Lewis + bisection ATM IV (rtol 1e-8)."""
    ref = np.array([100.0 * O.atm_iv(kappa=2.0, theta=0.04, xi=float(x), v0=0.04, T=1.0) for x in data.xi])
    assert_close(data.atm_iv, ref, rtol=1e-8)
    assert data.diagnostics["atm_iv_codes"] == ("ok",) * data.xi.size
    for x, lim in ((0.4, 0.05), (0.8, 0.05), (1.2, 0.06)):                # Carr-Lee bands of VC-G8
        i = int(np.argmin(np.abs(data.xi - x)))
        assert abs(data.atm_iv[i] - data.k_vol_exact[i]) <= lim


def test_other_cell_and_caller_grid_equal_the_oracle():
    """VC-G4 cell κ 2, θ .04, v0 .09, T 1 on a caller grid with ξ = 0 (K_vol = K_var exactly) and κ 1, T .25."""
    xi = (0.0, 0.1, 0.4, 0.8, 1.2)
    for cell in ({"kappa": 2.0, "theta": 0.04, "v0": 0.09, "T": 1.0}, {"kappa": 1.0, "theta": 0.04, "v0": 0.04,
                                                                         "T": 0.25}):
        d = VV.vs_jensen_gap_data(xi=xi, atm_iv=False, **cell)
        ref = _oracle_table(xi, **cell)
        assert_close(d.k_vol_exact, ref["k_vol"], rtol=1e-9)
        assert_close(d.k_vol_bl, ref["k_vol_bl"], rtol=1e-9)
        assert_close(d.k_vol_exact[0], d.k_var, rtol=1e-15, label="xi = 0: K_vol = K_var")
        assert abs(d.gap_exact[0]) <= 1e-12
        assert d.atm_iv is None and "atm_iv" not in d.measures
        assert d.diagnostics["xi_grid"] == "caller"


def test_small_xi_gap_scales_as_xi_squared():
    """VC-G5 (VS-24 continuous part): gap/ξ² → the oracle's limit coefficient (1%)."""
    d = VV.vs_jensen_gap_data(xi=(0.025, 0.05), atm_iv=False)
    c = O.gap_over_xi2_limit(kappa=2.0, theta=0.04, v0=0.04, T=1.0)
    assert_close(d.gap_exact / np.square(d.xi), c, rtol=1e-2)


def test_caption_names_every_parameter_from_the_data():
    d = VV.vs_jensen_gap_data(kappa=1.25, theta=0.0625, v0=0.0484, T=0.75, xi=(0.2, 0.6, 0.9), atm_iv=False)
    cap = d.caption
    for text in ("κ 1.25", "θ 0.0625", "v0 0.0484", "T 0.75", "ξ ∈ [0.2, 0.9]", "3 points", "ρ",
                 f"{d.k_var:.6f}", f"{d.feller_xi:.4g}", "Q-model:heston", "Brockhaus-Long", "chosen"):
        assert text in cap, text
    assert "ATM implied vol" not in cap
    assert "ATM implied vol" in VV.vs_jensen_gap_data(xi=(0.2,)).caption


def test_labels_units_and_read_only(data):
    assert set(data.measures) == {"k_var", "k_vol_exact", "k_vol_bl", "gap_exact", "gap_bl", "sd_over_mean",
                                  "atm_iv"}
    assert all(v == ("Q-model:heston",) for v in data.measures.values())
    for name in ("xi", "k_var", "k_vol_exact", "k_vol_bl", "gap_exact", "gap_bl", "sd_over_mean",
                 "taylor_unreliable", "atm_iv", "feller_xi", "kappa", "theta", "v0", "T"):
        assert name in data.units, name
    assert "vol pts" in data.units["k_vol_exact"]
    for name in ("xi", "k_vol_exact", "k_vol_bl", "gap_exact", "gap_bl", "atm_iv", "taylor_unreliable"):
        arr = getattr(data, name)
        assert not arr.flags.writeable, name
        with pytest.raises(ValueError):
            arr[0] = 0
    assert type(data.k_var) is float and type(data.feller_xi) is float
    with pytest.raises(TypeError):
        data.measures["x"] = ("Q",)
    assert data.diagnostics["status"] == ("ok",) * data.xi.size


@pytest.mark.parametrize("name", ["kappa", "theta", "v0", "T"])
@pytest.mark.parametrize("bad", [0.0, -1.0, math.nan, math.inf, -math.inf, True, None, "2", [1.0]])
def test_invalid_scalar_settings_raise_naming_the_argument(name, bad):
    with pytest.raises(ValueError, match=name):
        VV.vs_jensen_gap_data(**{name: bad}, xi=(0.1,), atm_iv=False)


@pytest.mark.parametrize("bad", [(-0.1, 0.2), (0.4, 0.2), (0.2, 0.2), (0.1, math.nan), (0.1, math.inf), (),
                                 [[0.1, 0.2]], (True, 0.2), "0.2"])
def test_invalid_xi_grid_raises_naming_xi(bad):
    with pytest.raises(ValueError, match="xi"):
        VV.vs_jensen_gap_data(xi=bad, atm_iv=False)


@pytest.mark.parametrize("bad", [1, 0, None, "yes"])
def test_atm_iv_must_be_a_bool(bad):
    with pytest.raises(ValueError, match="atm_iv"):
        VV.vs_jensen_gap_data(xi=(0.1,), atm_iv=bad)


def test_no_runtime_warning_at_feller_violating_xi():
    """ξ 1.2 violates Feller (2κθ = 0.16 < 1.44): finite strikes, a Feller diagnostic, no RuntimeWarning."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        d = VV.vs_jensen_gap_data(xi=(0.2, 1.2), atm_iv=True)
    assert np.all(np.isfinite(d.k_vol_exact)) and np.all(np.isfinite(d.atm_iv))
    assert d.diagnostics["feller_satisfied"] == (True, False)


def test_import_and_data_build_load_no_matplotlib(tmp_path):
    code = textwrap.dedent("""
        import sys
        import dlab.viz.varswaps as VV
        d = VV.vs_jensen_gap_data(xi=(0.4,))           # one ξ: keeps the ATM IV import path, < 5 s
        bad = [m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas")]
        assert not bad, bad
        print("OK")
    """)
    env = dict(os.environ)
    src = str(pathlib.Path(__file__).resolve().parents[3])          # the directory holding the dlab package
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(tmp_path),
                         timeout=300, env=env)
    assert res.returncode == 0 and res.stdout.strip().endswith("OK"), res.stderr[-2000:]


@pytest.mark.parametrize("cell", [
    {"kappa": 1.25, "theta": 0.0625, "v0": 0.0484, "T": 0.75},
    {"kappa": 2.0, "theta": 0.04, "v0": 0.04, "T": 0.5},                 # only T off the VC-G1 cell
    {"kappa": 2.0, "theta": 0.04, "v0": 0.09, "T": 1.0},                 # only v0 off the VC-G1 cell
])
def test_caller_parameters_are_not_labelled_as_the_contract_cell(cell):
    """Review R5-01: the VC-G1 provenance note appears only for the default cell κ 2, θ = v0 .04, T 1."""
    d = VV.vs_jensen_gap_data(xi=(0.2, 0.6), atm_iv=False, **cell)
    assert "VC-G1" not in d.caption and "VC-G1" not in d.diagnostics["parameters"]
    assert "caller" in d.caption and "caller" in d.diagnostics["parameters"]


def test_default_cell_carries_the_vc_g1_note():
    d = VV.vs_jensen_gap_data(xi=(0.2, 0.6), atm_iv=False)
    assert "VC-G1" in d.caption and "VC-G1" in d.diagnostics["parameters"]
    assert "caller" not in d.diagnostics["parameters"]


@pytest.mark.replication
def test_atm_iv_at_a_cell_that_separates_kappa_theta_v0_and_t():
    """Review R5-02: κ 1, θ .04, v0 .09, T .25 (v0 ≠ θ, κ ≠ 2, T ≠ 1) so a mis-wired heston.price call in the
    ATM IV kernel (θ and v0 swapped, θ = v0, a wrong T or κ) cannot pass; oracle Lewis + bisection, rtol 1e-8."""
    cell = {"kappa": 1.0, "theta": 0.04, "v0": 0.09, "T": 0.25}
    xi = (0.4, 0.8)
    d = VV.vs_jensen_gap_data(xi=xi, atm_iv=True, **cell)
    ref = np.array([100.0 * O.atm_iv(xi=x, **cell) for x in xi])
    assert_close(d.atm_iv, ref, rtol=1e-8)
    assert d.diagnostics["atm_iv_codes"] == ("ok", "ok")
