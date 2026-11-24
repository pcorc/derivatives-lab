"""``dlab.structures.fixtures``, ``data/fixtures/defined_outcome_tickets.json`` and the test helper
``dlab.tests._p4_structures`` (Phase 4 interface contract §0.3 S13, §3.2, §3.3; gates G1 / G1b).

* The JSON equals the package mirror (the repo-root ``data/`` is not packaged: the mirror is the
  runtime source and this test keeps the two equal, as ``attribution/infographic.py`` does).
* Observed ticket fields are verbatim: they are checked against the SPEC §2.1 table typed here and
  against the independently transcribed ``_p4_oracle`` copies; every block carries a tag and a
  source.
* Term builders give the contract's levels, ratios and clocks (integer-day arithmetic).
* Marks builders (gate G2a) and pricer builders (gate G2; closed by B1 as G1b) are checked
  against ``_p4_oracle`` constants and the fixture's own numbers; ``fixtures`` itself still
  imports without ``structures.marks`` / ``structures.pricing`` (subprocess check).

Sources: contract §0.3 S1, S3, S13, §1.4, §3.2, §3.3, §13.2 (G1b); SPEC_DEFINED_OUTCOME_STRUCTURES
§2.1, §3.4, §4 (F1, F2, F5); ERRATA DO-09, DO-11, DO-17, MC9; owner decision D6.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import textwrap
from types import MappingProxyType

import numpy as np
import pytest

import dlab
from dlab.exposure.pricing import PricerSpec
from dlab.structures import _schema as S
from dlab.structures import fixtures as FX
from dlab.structures import pricing as PR
from dlab.structures.definitions import BufferCapTerms, SetStructure
from dlab.structures.marks import FlatVol, LogMoneynessSkew
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = REPO_ROOT / "data" / "fixtures" / "defined_outcome_tickets.json"
SRC_ROOT = pathlib.Path(dlab.__file__).resolve().parents[1]
TAGS = ("OBSERVED", "INFERRED", "SPEC", "PROPOSED")


def _compare(mirror, raw, path="fixture"):
    if isinstance(raw, dict):
        assert isinstance(mirror, MappingProxyType), path
        assert set(mirror) == set(raw), path
        for k in raw:
            _compare(mirror[k], raw[k], f"{path}.{k}")
    elif isinstance(raw, list):
        assert isinstance(mirror, tuple) and len(mirror) == len(raw), path
        for i, (m, r) in enumerate(zip(mirror, raw)):
            _compare(m, r, f"{path}[{i}]")
    elif isinstance(raw, (str, bool)) or raw is None:
        assert type(mirror) is type(raw) and mirror == raw, path
    else:
        assert type(mirror) is type(raw), path                       # int stays int
        assert_close(mirror, raw, rtol=1e-15, atol=1e-300, label=path)


def _raw():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------------- #
# JSON vs mirror, verbatim observed fields, tags
# --------------------------------------------------------------------------------------------- #
@pytest.mark.skipif(not FIXTURE.exists(), reason="repo root (data/fixtures) not available")
def test_fixture_json_equals_package_mirror():
    _compare(FX.FIXTURE, _raw())


def test_mirror_is_read_only_and_exposes_the_blocks():
    assert isinstance(FX.FIXTURE, MappingProxyType)
    assert FX.FIXTURE["id"] == "defined_outcome_tickets"
    for name, key in (("TICKET_A", "ticket_a"), ("TICKET_B", "ticket_b"),
                      ("MOCK_MARKET", "mock_market"), ("F5_MARK", "f5_mark"),
                      ("F1_PARAMS", "f1"), ("F2_PARAMS", "f2")):
        block = getattr(FX, name)
        assert isinstance(block, MappingProxyType) and block is FX.FIXTURE[key], name
    assert isinstance(FX.TICKET_A["legs"], tuple)
    assert isinstance(FX.TICKET_A["legs"][0], MappingProxyType)
    with pytest.raises(TypeError):
        FX.TICKET_B["reference"] = 1.0                               # type: ignore[index]
    assert_close(FX.TICKET_B_STRIKE_SETTING_LEVEL, 739.17, rtol=1e-15)


def test_every_block_carries_a_tag_and_a_source():
    blocks = ("ticket_a", "ticket_b", "ticket_b_strike_setting_level", "mock_market", "f5_mark",
              "f1", "f2")
    want = {"ticket_a": "OBSERVED", "ticket_b": "OBSERVED",
            "ticket_b_strike_setting_level": "INFERRED", "mock_market": "PROPOSED",
            "f5_mark": "INFERRED", "f1": "SPEC", "f2": "INFERRED"}
    for b in blocks:
        assert FX.FIXTURE[b]["tag"] == want[b], b
        assert FX.FIXTURE[b]["source"], b
    for model in ("bs", "merton", "heston"):                       # F2 model sets are SPEC
        assert FX.F2_PARAMS[model]["tag"] == "SPEC"
    assert set(FX.FIXTURE["tags"]) == set(TAGS)

    def walk(node, path):
        if isinstance(node, MappingProxyType):
            if "tag" in node:
                assert node["tag"] in TAGS, path
            for k, v in node.items():
                walk(v, f"{path}.{k}")
        elif isinstance(node, tuple):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
    walk(FX.FIXTURE, "fixture")


def test_observed_ticket_fields_are_verbatim():
    """SPEC §2.1 table, typed here, and the oracle's independent transcription."""
    a, b = FX.TICKET_A, FX.TICKET_B
    assert (a["fund"], a["series"], a["trade_date"], a["expiry"]) == \
        ("XFA", "FJUL", "2026-07-17", "2027-07-16")
    assert (b["fund"], b["series"], b["trade_date"], b["expiry"]) == \
        ("WEX", "FMAY", "2026-05-19", "2027-05-21")
    for t in (a, b):
        assert t["underlying"] == "SPY" and t["style"] == "European cash-settled FLEX"
    assert a["contracts"] == 15997 and b["contracts"] == 206
    assert type(a["contracts"]) is int and type(b["contracts"]) is int
    assert_close([a["reference"], a["multiplier"]], [745.38, 0.9889], rtol=1e-15)
    assert_close([b["reference"], b["multiplier"]], [734.53, 0.9889], rtol=1e-15)
    assert [leg["side"] for leg in a["legs"]] == ["BYO", "BYO", "SLO", "SLO"]
    assert [leg["side"] for leg in b["legs"]] == ["BYO", "BYO", "SLO", "SLO"]
    assert [leg["right"] for leg in b["legs"]] == ["call", "put", "put", "call"]
    assert [leg["role"] for leg in a["legs"]] == list(S.LEG_ROLES)
    assert_close([leg["strike_ratio"] for leg in a["legs"][:3]], [0.01, 1.00, 0.90], rtol=1e-15)
    assert a["legs"][3]["strike_ratio"] == "PLUG"
    assert_close([leg["strike"] for leg in b["legs"]], [7.39, 739.17, 665.25, 865.49],
                 rtol=1e-15)
    assert a["strike_convention"] == "ratio" and b["strike_convention"] == "dollar"
    # independent transcription (oracle)
    assert (a["trade_date"], a["expiry"]) == (O.TICKET_A["trade_date"], O.TICKET_A["expiry"])
    assert_close([leg["strike"] for leg in b["legs"]], O.TICKET_B["strikes"], rtol=1e-15)
    assert [S.SIDES[leg["side"]] for leg in b["legs"]] == list(O.TICKET_B["sides"])


def test_market_and_example_inputs():
    m = FX.MOCK_MARKET
    assert_close([m["spot"], m["r"], m["q"], m["term_years"], m["flat_sigma"]],
                 [745.38, 0.042, 0.0118, 1.0, 0.16], rtol=1e-15)
    assert_close([m["skew"]["atm"], m["skew"]["slope"], m["skew"]["floor"]], [0.16, 0.55, 0.09],
                 rtol=1e-15)
    assert dict(m["lattice"]) == {"method": "crr", "steps": 801}
    assert dict(m["lattice_control"]) == {"method": "lr", "steps": 801}
    assert dict(m["fdm"]) == {"n_space": 301, "n_time": 200, "scheme": "crank_nicolson",
                              "rannacher": True}
    assert m["merton"]["sigma"] == "variance_matched"
    for k, v in O.MOCK["merton"].items():
        assert_close(m["merton"][k], v, rtol=1e-15)
    for k, v in O.MOCK["heston"].items():
        assert_close(m["heston"][k], v, rtol=1e-15)
    f5 = FX.F5_MARK
    assert f5["valuation"] == "2026-07-18" and f5["structure"] == "ticket_b"
    assert_close([f5["spot"], f5["r"], f5["q"]], [745.38, 0.042, 0.0118], rtol=1e-15)
    for k, v in O.F5["skew"].items():
        assert_close(f5["skew"][k], v, rtol=1e-15)
    assert "mixes" in f5["note"].lower()
    for k in ("S", "K", "T", "r", "q", "sigma"):
        assert_close(FX.F1_PARAMS[k], O.F1[k], rtol=1e-15)
    for k in ("S", "K", "T", "r", "q"):
        assert_close(FX.F2_PARAMS[k], O.F2[k], rtol=1e-15)
    for model in ("bs", "merton", "heston"):
        for k, v in O.F2[model].items():
            assert_close(FX.F2_PARAMS[model][k], v, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# term builders
# --------------------------------------------------------------------------------------------- #
def test_ticket_a_terms():
    t = FX.ticket_a_terms()
    assert isinstance(t, BufferCapTerms)
    assert (t.fund_id, t.structure_id, t.underlying_id) == ("XFA", "FJUL", "SPY")
    assert t.contracts == 15997 and t.strike_setting_level is None
    assert_close([t.reference, t.multiplier, t.level], [745.38, 0.9889, 745.38], rtol=1e-15)
    T, clock = t.term()
    assert clock == "dates"
    assert_close(T, 364 / 365, rtol=1e-12)
    assert_close([leg.strike for leg in t.fixed_legs()], [7.4538, 745.38, 670.842], rtol=1e-12)
    T1, clock1 = FX.ticket_a_terms(term_years=1.0).term()
    assert clock1 == "term_years"
    assert_close(T1, 1.0, rtol=1e-15)


def test_ticket_b_structure():
    s = FX.ticket_b_structure()
    assert isinstance(s, SetStructure)
    assert (s.fund_id, s.structure_id, s.contracts) == ("WEX", "FMAY", 206)
    assert_close(s.strikes, [7.39, 739.17, 665.25, 865.49], rtol=1e-15)
    assert s.sides.tolist() == [1, 1, -1, -1]
    assert_close([s.level, s.reference, s.multiplier], [739.17, 734.53, 0.9889], rtol=1e-15)
    assert_close(s.term()[0], 367 / 365, rtol=1e-12)
    assert s.term()[1] == "dates"
    assert_close(s.cap_vs_reference, O.TICKET_B_CAP_VS_REFERENCE, rtol=1e-13)
    assert_close(s.cap_vs_level, O.TICKET_B_CAP_VS_LEVEL, rtol=1e-13)
    assert_close(s.remaining_at(FX.F5_MARK["valuation"]), 307 / 365, rtol=1e-14)


def test_ticket_b_terms_spec_ratios_and_observed_strikes():
    t = FX.ticket_b_terms()
    assert_close([t.deep_ratio, t.buffer_start, t.buffer_end], [0.01, 1.00, 0.90], rtol=1e-15)
    assert_close(t.level, 739.17, rtol=1e-15)
    assert_close(t.budget, 0.9889 * 734.53, rtol=1e-15)              # budget on ref (S1)
    T, clock = t.term()
    assert clock == "dates"
    assert_close(T, 367 / 365, rtol=1e-12)
    assert_close([leg.strike for leg in t.fixed_legs()], [7.3917, 739.17, 665.253], rtol=1e-12)
    obs = FX.ticket_b_terms(observed_strikes=True)
    assert_close([leg.strike for leg in obs.fixed_legs()], [7.39, 739.17, 665.25], rtol=1e-12)
    assert_close(obs.buffer_start, 1.0, rtol=1e-15)
    assert_close([obs.deep_ratio, obs.buffer_end], [7.39 / 739.17, 665.25 / 739.17], rtol=1e-15)
    assert_close(obs.budget, t.budget, rtol=1e-15)
    assert obs.term()[1] == "dates"
    with pytest.raises(TypeError):
        FX.ticket_b_terms(True)                                     # keyword-only


def test_fixtures_module_imports_without_marks_or_pricing():
    """Pricer builders import structures.pricing lazily, inside the function (fixtures imports
    at G1; the builders run from G2).

    Since G7 ``dlab/structures/__init__`` imports every submodule (contract §13.1 import order),
    so the subprocess bypasses that package ``__init__`` with a stub package (``__path__`` only);
    what is checked is still that ``fixtures`` itself imports neither ``marks`` nor ``pricing``."""
    code = textwrap.dedent("""
        import importlib.util, json, sys, types
        import dlab
        spec = importlib.util.find_spec("dlab.structures")
        stub = types.ModuleType("dlab.structures")
        stub.__path__ = list(spec.submodule_search_locations)
        stub.__package__ = "dlab.structures"
        for k in [k for k in sys.modules if k.startswith("dlab.structures")]:
            del sys.modules[k]
        sys.modules["dlab.structures"] = stub
        import dlab.structures.fixtures
        print(json.dumps(sorted(k for k in sys.modules if k in (
            "dlab.structures.pricing", "dlab.structures.marks"))))
    """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_ROOT), env.get("PYTHONPATH", "")) if p)
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                          timeout=180, env=env, cwd=str(SRC_ROOT))
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == []


def test_fixtures_exports():
    assert FX.__all__ == ["TICKET_A", "TICKET_B", "MOCK_MARKET", "F5_MARK", "F1_PARAMS",
                          "F2_PARAMS", "ticket_a_terms", "ticket_b_structure", "ticket_b_terms",
                          "mock_skew", "f5_skew", "mock_pricers", "f5_pricer",
                          "ticket_b_d6_pricer"]
    for name in FX.__all__:
        assert hasattr(FX, name), name


# --------------------------------------------------------------------------------------------- #
# marks builders (gate G2a)
# --------------------------------------------------------------------------------------------- #
def test_mock_skew_forward_and_marks():
    m = FX.mock_skew()
    assert isinstance(m, LogMoneynessSkew)
    assert_close(m.forward, O.MOCK_F0, rtol=1e-14)
    assert_close([m.atm, m.slope, m.floor], [0.16, 0.55, 0.09], rtol=1e-15)
    for x, sig in O.MOCK_MARKS.items():
        assert_close(m(x * 745.38), sig, rtol=1e-12, label=str(x))
    m364 = FX.mock_skew(T=364 / 365)                                # S3 informational case
    assert_close(m364.forward, O.forward(745.38, 0.042, 0.0118, 364 / 365), rtol=1e-14)
    md6 = FX.mock_skew(spot=739.17, T=367 / 365)
    assert_close(md6.forward, O.forward(739.17, 0.042, 0.0118, 367 / 365), rtol=1e-14)
    P4.assert_same_fields(FX.mock_skew(), FX.mock_skew())          # fields, not objects (§0.5)
    assert FX.mock_skew() is not FX.mock_skew()


def test_f5_skew_forward_and_leg_sigmas():
    m = FX.f5_skew(307 / 365)
    assert isinstance(m, LogMoneynessSkew)
    assert_close(m.forward, O.F5_FORWARD, rtol=1e-14)
    assert_close(m(np.array(O.TICKET_B["strikes"])), O.F5_SIGMAS, rtol=1e-12)
    assert_close([m.atm, m.slope, m.floor], [0.155, 0.55, 0.09], rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# pricer builders (gate G2 -> G1b)
# --------------------------------------------------------------------------------------------- #
def test_g1b_mock_pricers():
    ps = FX.mock_pricers()
    assert list(ps) == ["bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston"]
    for key, p in ps.items():
        assert p.name == key, key
        assert isinstance(p, PR.PackagePricer), key
        assert_close([p.spot, p.r, p.q, p.T], [745.38, 0.042, 0.0118, 1.0], rtol=1e-15)
    types = {"bs_flat": PR.BSMarksPricer, "crr801": PR.LatticePricer,
             "lr801": PR.LatticePricer, "fdm301": PR.FDMPricer, "bs_skew": PR.BSMarksPricer,
             "merton": PR.MertonPricer, "heston": PR.HestonPricer}
    for key, cls in types.items():
        assert type(ps[key]) is cls, key
    assert (ps["crr801"].method, ps["crr801"].steps) == ("crr", 801)
    assert (ps["lr801"].method, ps["lr801"].steps) == ("lr", 801)
    f = ps["fdm301"]
    assert (f.n_space, f.n_time, f.scheme, f.rannacher) == (301, 200, "crank_nicolson", True)
    for key in ("crr801", "lr801", "fdm301"):
        assert_close(ps[key].sigma, 0.16, rtol=1e-15)
    assert_close(ps["bs_flat"].leg_sigma(866.0), 0.16, rtol=1e-15)
    assert_close(ps["bs_skew"].marks.forward, O.MOCK_F0, rtol=1e-14)
    me = ps["merton"]
    assert_close(me.sigma, O.MERTON_SIGMA_DIFF, rtol=1e-12)
    assert_close(me.sigma, O.variance_matched_sigma(0.16, lam=0.5, mu_j=-0.08, delta=0.15),
                 rtol=1e-12)
    assert_close([me.lam, me.mu_j, me.delta], [0.5, -0.08, 0.15], rtol=1e-15)
    h = ps["heston"]
    assert_close([h.kappa, h.theta, h.xi, h.rho, h.v0], [2.0, 0.0256, 0.5, -0.7, 0.0256],
                 rtol=1e-15)
    assert ps["bs_skew"].has_marks and not ps["bs_flat"].has_marks
    assert isinstance(ps["bs_flat"].marks, FlatVol) and ps["bs_flat"].leg_marks == {}
    assert FX.mock_pricers() is not ps                              # a fresh dict per call
    P4.assert_same_fields(FX.mock_pricers(), ps)                    # ... with equal pricers


def test_g1b_mock_pricer_specs_follow_the_fixture():
    """Each mock pricer's PricerSpec carries the fixture's engine parameters (contract §5.1 spec
    mapping): lattice steps / method, the FDM 301 x 200 CN-Rannacher grid, the variance-matched
    Merton sigma with explicit jump parameters, and Heston without quadrature overrides."""
    m, ps = FX.MOCK_MARKET, FX.mock_pricers()
    for key in ("bs_flat", "bs_skew"):
        assert ps[key].pricer_spec() == PricerSpec("black_scholes"), key
    assert dict(ps["crr801"].pricer_spec().params) == dict(m["lattice"])
    assert dict(ps["lr801"].pricer_spec().params) == dict(m["lattice_control"])
    assert dict(ps["fdm301"].pricer_spec().params) == dict(m["fdm"])
    me = ps["merton"].pricer_spec().params
    assert set(me) == {"sigma", "lam", "mu_j", "delta"}
    assert_close(me["sigma"], O.MERTON_SIGMA_DIFF, rtol=1e-12)
    assert_close([me["lam"], me["mu_j"], me["delta"]],
                 [m["merton"]["lam"], m["merton"]["mu_j"], m["merton"]["delta"]], rtol=1e-15)
    he = ps["heston"].pricer_spec().params
    assert set(he) == {"kappa", "theta", "xi", "rho", "v0"}       # never u_max / n_nodes
    assert_close([he[k] for k in he], [m["heston"][k] for k in he], rtol=1e-15)
    labels = {k: (p.measure, p.vega_kind, p.vol_basis) for k, p in ps.items()}
    assert labels == {"bs_flat": ("Q", "sigma", "bs_iv"), "crr801": ("Q", "sigma", "bs_iv"),
                      "lr801": ("Q", "sigma", "bs_iv"), "fdm301": ("Q", "sigma", "bs_iv"),
                      "bs_skew": ("Q", "sigma", "bs_iv"),
                      "merton": ("Q-model:merton", "sigma", "model:merton:sigma"),
                      "heston": ("Q-model:heston", "sqrt_v0", "model:heston:sqrt_v0")}
    kinds = {k: p.kind for k, p in ps.items()}
    assert kinds == {"bs_flat": "model", "crr801": "method-check", "lr801": "method-check",
                     "fdm301": "method-check", "bs_skew": "model", "merton": "model",
                     "heston": "model"}


def test_g1b_f5_and_ticket_b_d6_pricers():
    p = FX.f5_pricer()
    assert type(p) is PR.BSMarksPricer and p.name == "f5"
    assert_close(p.T, 307 / 365, rtol=1e-14)
    assert_close([p.spot, p.r, p.q], [745.38, 0.042, 0.0118], rtol=1e-15)
    assert_close(p.marks.forward, O.F5_FORWARD, rtol=1e-14)
    s = FX.ticket_b_structure()
    clock = s.resolve_clock(p.T, valuation=FX.F5_MARK["valuation"])    # consistent clock (S3)
    assert_close(clock.t_elapsed, 60 / 365, rtol=1e-14)
    assert_close([p.leg_sigma(K, role=r) for K, r in zip(s.strikes, s.roles)], O.F5_SIGMAS,
                 rtol=1e-12)
    for spot in (734.53, 739.17):
        d = FX.ticket_b_d6_pricer(spot)
        assert type(d) is PR.BSMarksPricer and d.name == "ticket_b_d6"
        assert_close([d.spot, d.r, d.q], [spot, 0.042, 0.0118], rtol=1e-15)
        assert_close(d.T, 367 / 365, rtol=1e-12)
        assert_close(d.marks.forward, O.forward(spot, 0.042, 0.0118, 367 / 365), rtol=1e-14)
        assert abs(d.T - FX.ticket_b_terms().term()[0]) <= 1e-12        # S3 at the trade date
        sk = FX.MOCK_MARKET["skew"]
        K = np.array([0.01, 1.0, 0.9, 1.17]) * 739.17
        assert_close(d.leg_sigma(K), O.skew(K, sk["atm"], sk["slope"], sk["floor"],
                                            O.forward(spot, 0.042, 0.0118, 367 / 365)),
                     rtol=1e-12)
    for bad in (math.nan, -1.0, 0.0, math.inf):
        with pytest.raises(ValueError):
            FX.ticket_b_d6_pricer(bad)


# --------------------------------------------------------------------------------------------- #
# dlab.tests._p4_structures (inputs only; goldens never come from it)
# --------------------------------------------------------------------------------------------- #
def test_p4_structures_term_helpers():
    a = P4.ticket_a_mock()
    P4.assert_same_fields(a, FX.ticket_a_terms(term_years=1.0))
    assert a.term()[1] == "term_years"
    P4.assert_same_fields(P4.ticket_a_dates(), FX.ticket_a_terms())
    P4.assert_same_fields(P4.ticket_b(), FX.ticket_b_structure())
    P4.assert_same_fields(P4.ticket_b_terms(), FX.ticket_b_terms())
    P4.assert_same_fields(P4.ticket_b_terms(observed_strikes=True),
                          FX.ticket_b_terms(observed_strikes=True))
    assert P4.F5_VALUATION == "2026-07-18"


def test_p4_structures_oracle_inputs_are_the_fixture_numbers():
    inp = P4.oracle_inputs()
    assert isinstance(inp, MappingProxyType)
    m = inp["mock"]
    assert_close([m["spot"], m["reference"], m["level"], m["r"], m["q"], m["T"],
                  m["multiplier"]], [745.38, 745.38, 745.38, 0.042, 0.0118, 1.0, 0.9889],
                 rtol=1e-15)
    assert_close(m["ratios"], O.MOCK["ratios"], rtol=1e-15)
    assert_close([m["skew"]["atm"], m["skew"]["slope"], m["skew"]["floor"]], [0.16, 0.55, 0.09],
                 rtol=1e-15)
    assert_close(m["forward"], O.MOCK_F0, rtol=1e-14)
    tb = inp["ticket_b"]
    assert_close(tb["strikes"], O.TICKET_B["strikes"], rtol=1e-15)
    assert tuple(tb["rights"]) == O.TICKET_B["rights"] and tuple(tb["sides"]) == O.TICKET_B["sides"]
    assert_close([tb["reference"], tb["level"], tb["multiplier"], tb["contracts"]],
                 [734.53, 739.17, 0.9889, 206], rtol=1e-15)
    assert_close(tb["T_term"], 367 / 365, rtol=1e-12)
    f5 = inp["f5"]
    assert_close([f5["spot"], f5["r"], f5["q"], f5["T"], f5["t_elapsed"]],
                 [745.38, 0.042, 0.0118, 307 / 365, 60 / 365], rtol=1e-13)
    assert_close(f5["forward"], O.F5_FORWARD, rtol=1e-14)
    # the oracle reproduces its own goldens from these inputs (a consistency check of the
    # inputs, not of dlab)
    sig = O.skew(np.array(tb["strikes"]), f5["skew"]["atm"], f5["skew"]["slope"],
                 f5["skew"]["floor"], f5["forward"])
    assert_close(sig, O.F5_SIGMAS, rtol=1e-12)
    assert_close(O.package_value(f5["spot"], tb["strikes"], tb["rights"], tb["sides"], f5["T"],
                                 f5["r"], f5["q"], sig), O.F5_PACKAGE["price"], rtol=1e-12)


def test_g1b_p4_structures_pricer_helpers():
    """``_p4_structures`` is runnable at G1 + G2: its pricer helpers equal the fixture builders
    and give clocks consistent with its structures (S3)."""
    t1 = P4.t1_pricers()
    assert list(t1) == ["bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston"]
    P4.assert_same_fields(t1, FX.mock_pricers())
    terms = P4.ticket_a_mock()
    for key, p in t1.items():                                       # mock pricers at the mock T
        assert abs(p.T - terms.term()[0]) <= 1e-12, key
    f5 = P4.f5_pricer()
    P4.assert_same_fields(f5, FX.f5_pricer())
    clock = P4.ticket_b().resolve_clock(f5.T, valuation=P4.F5_VALUATION)
    assert_close([clock.t_elapsed, clock.T_remaining], [60 / 365, 307 / 365], rtol=1e-14)
    assert clock.as_of == np.datetime64("2026-07-18T20:00", "us")
    for spot in (734.53, 739.17):
        d6 = P4.ticket_b_d6_pricer(spot)
        P4.assert_same_fields(d6, FX.ticket_b_d6_pricer(spot))
        for kw in ({}, {"observed_strikes": True}):
            assert abs(d6.T - P4.ticket_b_terms(**kw).term()[0]) <= 1e-12
