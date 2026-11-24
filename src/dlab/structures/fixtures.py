"""Defined-outcome fixtures: the two trade tickets, the shared mock, the F1 / F2 / F5 inputs and the
pricer builders used by the tests and the notebook.

Purpose
    The runtime mirror of ``data/fixtures/defined_outcome_tickets.json`` (the repository-root
    ``data/`` is not packaged; a test keeps the two equal, as ``attribution/infographic.py``
    does) plus builders that turn it into terms, structures, marks and pricers. It is the single
    source of these inputs for ``dlab.tests._p4_structures`` and ``notebooks/defined_outcome.py``.
    Every block carries a tag (contract S13):
        OBSERVED   ticket fields, verbatim, never altered (SPEC §2.1)
        INFERRED   Ticket-B strike-setting level L = 739.17 (ERRATA DO-11, owner decision D6);
                   the F5 r, q, slope, floor and forward; F2's S, K, T, r, q (ERRATA DO-09)
        SPEC       parameters the spec states for a synthetic example (F1; F2's model sets)
        PROPOSED   the mock market and engine parameters (placeholders, contract §1.4)

API
    FIXTURE (the whole mirror; not exported), TICKET_A, TICKET_B, MOCK_MARKET, F5_MARK,
    F1_PARAMS, F2_PARAMS: read-only mappings (dict -> MappingProxyType, list -> tuple).
    TICKET_B_STRIKE_SETTING_LEVEL (not exported): 739.17 (INFERRED).
    ticket_a_terms(*, term_years=None) -> BufferCapTerms   Ticket A, ratios off the reference;
        term_years=1.0 gives the shared mock (T1 / T2 anchors; ERRATA reader flag)
    ticket_b_structure() -> SetStructure                    Ticket B dollars, L = 739.17
    ticket_b_terms(*, observed_strikes=False) -> BufferCapTerms
        Ticket-B terms (budget m x 734.53, L = 739.17, T = 367/365 by dates); default: the spec
        ratios 0.01 / 1.00 / 0.90 off L (INFERRED, the D6 table); observed_strikes=True: ratios
        K_obs / L, so ratio x L reproduces the traded 7.39 / 739.17 / 665.25 (the §11 harness)
    mock_skew(*, spot=745.38, T=1.0) -> LogMoneynessSkew    (0.16, 0.55, 0.09), F re-anchored at
        spot e^{(r - q) T} for the given T (mock r, q)
    f5_skew(T) -> LogMoneynessSkew                          (0.155, 0.55, 0.09),
        F = 745.38 e^{(r - q) T}
    mock_pricers() -> dict[str, PackagePricer]              bs_flat, crr801, lr801, fdm301, bs_skew,
        merton, heston on the mock market at T = 1.0, each with name = key
    f5_pricer() -> BSMarksPricer                            F5 market, T = remaining at 2026-07-18
        on the Ticket-B clock (307/365), marks f5_skew(T); name "f5"
    ticket_b_d6_pricer(spot) -> BSMarksPricer               Ticket-B T (367/365),
        mock_skew(spot=spot, T=367/365), mock r, q; name "ticket_b_d6"
    The marks and pricer builders import ``structures.marks`` / ``structures.pricing`` inside the
    function, so this module imports before those exist (gate G1) and the builders run from G2.

Equations
    F = spot exp((r - q) T) (frozen in the marks object; ERRATA DO-17); Merton diffusion sigma =
    variance_matched_sigma(0.16; lam .5, mu_J -.08, delta .15) = 0.10559356041 ([H]; MC9).

Units
    Strikes and spots currency per share; rates and yields continuous decimals; vols annualized
    decimals; T in ACT/365F years; contracts in FLEX contracts of CONTRACT_MULTIPLIER shares.

Sources: SPEC_DEFINED_OUTCOME_STRUCTURES §2.1, §3.4, §4 (F1, F2, F5, mock); Phase 4 interface
    contract §0.3 S1, S3, S13, §1.4, §3.2, §3.3, §11; ERRATA DO-09, DO-11, DO-17, DO-24, MC9 and
    the DO reader flags (F5 mixes tickets; ACT/365 vs T = 1.0); owner decision D6.

Limitations
    * The fund and series fields map to ``fund_id`` and ``structure_id`` (a reading of the ticket
      labels, used only as Book ids).
    * L = 739.17 is inferred, not observed (contract §15 #15); the mock and F5 parameters are
      placeholders, not market data.
    * The pricer builders construct fresh objects on every call (no caching).
"""
from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

from ._schema import SIDES
from .definitions import BufferCapTerms, Leg, SetStructure

__all__ = [
    "TICKET_A", "TICKET_B", "MOCK_MARKET", "F5_MARK", "F1_PARAMS", "F2_PARAMS",
    "ticket_a_terms", "ticket_b_structure", "ticket_b_terms", "mock_skew", "f5_skew",
    "mock_pricers", "f5_pricer", "ticket_b_d6_pricer",
]


def _freeze(x: Any) -> Any:
    if isinstance(x, dict):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


# --------------------------------------------------------------------------------------------- #
# the mirror (verbatim copy of data/fixtures/defined_outcome_tickets.json)
# --------------------------------------------------------------------------------------------- #
#: the whole fixture (read-only)
FIXTURE: Mapping[str, Any] = _freeze({
    "id": "defined_outcome_tickets",
    "source": ("SPEC_DEFINED_OUTCOME_STRUCTURES.md §2.1 (the two trade tickets, verbatim), §3.4 "
               "and §4 (mock market, F1, F2, F5); Phase 4 interface contract §0.3 S13, §1.4, "
               "§3.2; ERRATA DO-09, DO-11; owner decision D6"),
    "tags": {
        "OBSERVED": "ticket fields, verbatim, never altered",
        "INFERRED": ("not stated by the source; inferred from the observed numbers or chosen to "
                     "reproduce the spec's anchors"),
        "SPEC": "parameters the spec states for a synthetic example",
        "PROPOSED": "placeholder market and engine parameters (not market data)",
    },
    "ticket_a": {
        "tag": "OBSERVED",
        "source": "SPEC_DEFINED_OUTCOME_STRUCTURES.md §2.1 Ticket A ('XFA / FJUL' roll)",
        "fund": "XFA",
        "series": "FJUL",
        "underlying": "SPY",
        "style": "European cash-settled FLEX",
        "trade_date": "2026-07-17",
        "expiry": "2027-07-16",
        "reference": 745.38,
        "multiplier": 0.9889,
        "contracts": 15997,
        "strike_convention": "ratio",
        "legs": [
            {"leg": 1, "role": "deep", "description": "BYO call, synthetic equity", "side": "BYO",
             "right": "call", "strike_ratio": 0.01},
            {"leg": 2, "role": "buffer_start", "description": "BYO put, buffer start",
             "side": "BYO", "right": "put", "strike_ratio": 1.00},
            {"leg": 3, "role": "buffer_end", "description": "SLO put, buffer end", "side": "SLO",
             "right": "put", "strike_ratio": 0.90},
            {"leg": 4, "role": "cap", "description": "SLO call, the cap", "side": "SLO",
             "right": "call", "strike_ratio": "PLUG"},
        ],
    },
    "ticket_b": {
        "tag": "OBSERVED",
        "source": "SPEC_DEFINED_OUTCOME_STRUCTURES.md §2.1 Ticket B ('WEX / FMAY' set structure)",
        "fund": "WEX",
        "series": "FMAY",
        "underlying": "SPY",
        "style": "European cash-settled FLEX",
        "trade_date": "2026-05-19",
        "expiry": "2027-05-21",
        "reference": 734.53,
        "multiplier": 0.9889,
        "contracts": 206,
        "strike_convention": "dollar",
        "legs": [
            {"leg": 1, "role": "deep", "description": "BYO call, synthetic equity", "side": "BYO",
             "right": "call", "strike": 7.39},
            {"leg": 2, "role": "buffer_start", "description": "BYO put, buffer start",
             "side": "BYO", "right": "put", "strike": 739.17},
            {"leg": 3, "role": "buffer_end", "description": "SLO put, buffer end", "side": "SLO",
             "right": "put", "strike": 665.25},
            {"leg": 4, "role": "cap", "description": "SLO call, the cap", "side": "SLO",
             "right": "call", "strike": 865.49},
        ],
    },
    "ticket_b_strike_setting_level": {
        "tag": "INFERRED",
        "source": ("ERRATA DO-11 (the fixed strikes 7.39 / 739.17 / 665.25 are 0.01 / 1.00 / 0.90 "
                   "x 739.17 to the ticket's rounding); owner decision D6"),
        "value": 739.17,
        "note": ("Not on the ticket: which level the desk sets strikes off (prior close or "
                 "inception NAV) is unconfirmed (contract §15 #15)."),
    },
    "mock_market": {
        "tag": "PROPOSED",
        "source": ("SPEC_DEFINED_OUTCOME_STRUCTURES.md §3.4, §4 (prototype mock); Phase 4 "
                   "interface contract §1.4"),
        "note": ("Placeholder market and engine parameters, not market data. The mock terms are "
                 "Ticket A with term_years 1.0 (S0 = reference = level = pricing spot)."),
        "spot": 745.38,
        "r": 0.042,
        "q": 0.0118,
        "term_years": 1.0,
        "skew": {"atm": 0.16, "slope": 0.55, "floor": 0.09,
                 "forward": "frozen at spot * exp((r - q) * T)"},
        "flat_sigma": 0.16,
        "lattice": {"method": "crr", "steps": 801},
        "lattice_control": {"method": "lr", "steps": 801},
        "fdm": {"n_space": 301, "n_time": 200, "scheme": "crank_nicolson", "rannacher": True},
        "merton": {"lam": 0.5, "mu_j": -0.08, "delta": 0.15, "sigma": "variance_matched",
                   "sigma_atm": 0.16},
        "heston": {"kappa": 2.0, "theta": 0.0256, "xi": 0.5, "rho": -0.7, "v0": 0.0256},
    },
    "f5_mark": {
        "tag": "INFERRED",
        "source": ("SPEC_DEFINED_OUTCOME_STRUCTURES.md §4 F5 (daily mark); ERRATA DO reader flag "
                   "(F5 mixes tickets); Phase 4 interface contract §3.2"),
        "structure": "ticket_b",
        "valuation": "2026-07-18",
        "spot": 745.38,
        "r": 0.042,
        "q": 0.0118,
        "skew": {"atm": 0.155, "slope": 0.55, "floor": 0.09},
        "forward": "frozen at spot * exp((r - q) * T)",
        "note": ("Mixes the Ticket-B strikes with the Ticket-A spot (745.38) and a valuation 60 "
                 "days after the Ticket-B trade (T = 307/365 remaining); r, q, slope, floor and "
                 "the forward are inferred."),
    },
    "f1": {
        "tag": "SPEC",
        "source": ("SPEC_DEFINED_OUTCOME_STRUCTURES.md §4 F1 (synthetic binomial-convergence "
                   "example)"),
        "S": 100.0,
        "K": 105.0,
        "T": 0.5,
        "r": 0.05,
        "q": 0.01,
        "sigma": 0.22,
    },
    "f2": {
        "tag": "INFERRED",
        "source": ("SPEC_DEFINED_OUTCOME_STRUCTURES.md §4 F2 (three dynamics); ERRATA DO-09 (F2 "
                   "does not state S, K, T, r, q)"),
        "S": 100.0,
        "K": 100.0,
        "T": 0.5,
        "r": 0.05,
        "q": 0.01,
        "bs": {"tag": "SPEC", "sigma": 0.22},
        "merton": {"tag": "SPEC", "sigma": 0.22, "lam": 0.75, "mu_j": -0.10, "delta": 0.25},
        "heston": {"tag": "SPEC", "kappa": 2.0, "theta": 0.05, "xi": 0.6, "rho": -0.7,
                   "v0": 0.0484},
    },
})

#: Ticket A (OBSERVED)
TICKET_A: Mapping[str, Any] = FIXTURE["ticket_a"]
#: Ticket B (OBSERVED)
TICKET_B: Mapping[str, Any] = FIXTURE["ticket_b"]
#: the shared mock market and engines (PROPOSED)
MOCK_MARKET: Mapping[str, Any] = FIXTURE["mock_market"]
#: the F5 daily mark inputs (INFERRED)
F5_MARK: Mapping[str, Any] = FIXTURE["f5_mark"]
#: F1 (SPEC)
F1_PARAMS: Mapping[str, Any] = FIXTURE["f1"]
#: F2 (market INFERRED, model sets SPEC)
F2_PARAMS: Mapping[str, Any] = FIXTURE["f2"]
#: Ticket-B strike-setting level L (INFERRED; ERRATA DO-11, D6)
TICKET_B_STRIKE_SETTING_LEVEL: float = FIXTURE["ticket_b_strike_setting_level"]["value"]


# --------------------------------------------------------------------------------------------- #
# terms and structures
# --------------------------------------------------------------------------------------------- #
def _by_role(ticket: Mapping[str, Any], key: str) -> dict[str, Any]:
    return {leg["role"]: leg[key] for leg in ticket["legs"]}


def _ids(ticket: Mapping[str, Any]) -> dict[str, Any]:
    return {"underlying_id": ticket["underlying"], "fund_id": ticket["fund"],
            "structure_id": ticket["series"]}


def ticket_a_terms(*, term_years: float | None = None) -> BufferCapTerms:
    """Ticket A as ratio terms (reference 745.38 = L; T by dates 364/365 unless ``term_years``;
    ``term_years=1.0`` is the shared mock of the T1 / T2 anchors)."""
    a = TICKET_A
    ratio = _by_role(a, "strike_ratio")
    return BufferCapTerms(reference=a["reference"], multiplier=a["multiplier"],
                          contracts=a["contracts"], trade_date=a["trade_date"],
                          expiry=a["expiry"], term_years=term_years, deep_ratio=ratio["deep"],
                          buffer_start=ratio["buffer_start"], buffer_end=ratio["buffer_end"],
                          **_ids(a))


def ticket_b_structure() -> SetStructure:
    """Ticket B with the observed dollar strikes, reference 734.53 and L = 739.17 (INFERRED)."""
    b = TICKET_B
    legs = tuple(Leg(leg["strike"], leg["right"], SIDES[leg["side"]], role=leg["role"])
                 for leg in b["legs"])
    return SetStructure(legs=legs, reference=b["reference"], multiplier=b["multiplier"],
                        contracts=b["contracts"], trade_date=b["trade_date"], expiry=b["expiry"],
                        strike_setting_level=TICKET_B_STRIKE_SETTING_LEVEL, **_ids(b))


def ticket_b_terms(*, observed_strikes: bool = False) -> BufferCapTerms:
    """Ticket-B ratio terms: budget m x 734.53, L = 739.17, T = 367/365 by dates. Default: the
    spec ratios 0.01 / 1.00 / 0.90 off L (the D6 table); ``observed_strikes=True``: ratios
    K_obs / L, so ratio x L gives the traded 7.39 / 739.17 / 665.25 (the §11 harness)."""
    if not isinstance(observed_strikes, bool):
        raise ValueError(f"observed_strikes must be a bool, got {observed_strikes!r}")
    b = TICKET_B
    L = TICKET_B_STRIKE_SETTING_LEVEL
    ratios: dict[str, float] = {}
    if observed_strikes:
        K = _by_role(b, "strike")
        ratios = {"deep_ratio": K["deep"] / L, "buffer_start": K["buffer_start"] / L,
                  "buffer_end": K["buffer_end"] / L}
    return BufferCapTerms(reference=b["reference"], multiplier=b["multiplier"],
                          contracts=b["contracts"], trade_date=b["trade_date"],
                          expiry=b["expiry"], strike_setting_level=L, **ratios, **_ids(b))


# --------------------------------------------------------------------------------------------- #
# marks and pricers (lazy imports: structures.marks / structures.pricing)
# --------------------------------------------------------------------------------------------- #
def mock_skew(*, spot: float = MOCK_MARKET["spot"], T: float = MOCK_MARKET["term_years"]) -> Any:
    """The mock LogMoneynessSkew (0.16, 0.55, 0.09) with F = spot e^{(r - q) T} re-anchored at the
    given T (mock r, q): ``mock_skew(T=364/365)`` is the S3 informational Ticket-A-by-dates case;
    ``mock_skew(spot=s, T=367/365)`` the Ticket-B D6 marks."""
    from .marks import LogMoneynessSkew

    m, k = MOCK_MARKET, MOCK_MARKET["skew"]
    return LogMoneynessSkew.at_forward(atm=k["atm"], slope=k["slope"], floor=k["floor"],
                                       spot=spot, r=m["r"], q=m["q"], T=T)


def f5_skew(T: float) -> Any:
    """The F5 LogMoneynessSkew (0.155, 0.55, 0.09) with F frozen at 745.38 e^{(r - q) T}."""
    from .marks import LogMoneynessSkew

    f, k = F5_MARK, F5_MARK["skew"]
    return LogMoneynessSkew.at_forward(atm=k["atm"], slope=k["slope"], floor=k["floor"],
                                       spot=f["spot"], r=f["r"], q=f["q"], T=T)


def mock_pricers() -> dict[str, Any]:
    """The seven T1 pricers on the mock market (T = 1.0), keyed and named bs_flat, crr801, lr801,
    fdm301, bs_skew, merton, heston (contract §3.2, §5.1)."""
    from .marks import FlatVol
    from .pricing import (
        BSMarksPricer,
        FDMPricer,
        HestonPricer,
        LatticePricer,
        MertonPricer,
        variance_matched_sigma,
    )

    m = MOCK_MARKET
    mk = {"spot": m["spot"], "r": m["r"], "q": m["q"], "T": m["term_years"]}
    sig = m["flat_sigma"]
    lat, ctl, fdm, me, he = (m["lattice"], m["lattice_control"], m["fdm"], m["merton"],
                             m["heston"])
    sigma_diff = variance_matched_sigma(me["sigma_atm"], lam=me["lam"], mu_j=me["mu_j"],
                                        delta=me["delta"])
    return {
        "bs_flat": BSMarksPricer(**mk, marks=FlatVol(sigma=sig), name="bs_flat"),
        "crr801": LatticePricer(**mk, sigma=sig, steps=lat["steps"], method=lat["method"],
                                name="crr801"),
        "lr801": LatticePricer(**mk, sigma=sig, steps=ctl["steps"], method=ctl["method"],
                               name="lr801"),
        "fdm301": FDMPricer(**mk, sigma=sig, n_space=fdm["n_space"], n_time=fdm["n_time"],
                            scheme=fdm["scheme"], rannacher=fdm["rannacher"], name="fdm301"),
        "bs_skew": BSMarksPricer(**mk, marks=mock_skew(), name="bs_skew"),
        "merton": MertonPricer(**mk, sigma=sigma_diff, lam=me["lam"], mu_j=me["mu_j"],
                               delta=me["delta"], name="merton"),
        "heston": HestonPricer(**mk, kappa=he["kappa"], theta=he["theta"], xi=he["xi"],
                               rho=he["rho"], v0=he["v0"], name="heston"),
    }


def f5_pricer() -> Any:
    """The F5 BS-skew pricer: spot 745.38, r .042, q .0118, T = the Ticket-B remaining term at
    2026-07-18 (307/365), marks f5_skew(T)."""
    from .pricing import BSMarksPricer

    f = F5_MARK
    T = ticket_b_structure().remaining_at(f["valuation"])
    return BSMarksPricer(spot=f["spot"], r=f["r"], q=f["q"], T=T, marks=f5_skew(T), name="f5")


def ticket_b_d6_pricer(spot: float) -> Any:
    """The Ticket-B D6 mock pricer at a pricing spot: T = 367/365 (Ticket-B dates), marks
    mock_skew(spot=spot, T=T), mock r and q."""
    from .pricing import BSMarksPricer

    m = MOCK_MARKET
    T, _ = ticket_b_terms().term()
    return BSMarksPricer(spot=spot, r=m["r"], q=m["q"], T=T, marks=mock_skew(spot=spot, T=T),
                         name="ticket_b_d6")
