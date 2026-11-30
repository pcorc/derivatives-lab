"""Display-scaling hygiene of dlab/exposure and dlab/attribution (Phase 3 contract §0.4, §2).

Display scaling lives only in ``dlab.greeks.units``: code under ``dlab/exposure/`` and
``dlab/attribution/`` must contain no ``/365``, ``/252``, ``*100``, ``/100``, ``*0.01`` (etc.)
and no identifier ``gamma_usd``. The scan is tokenize-based, so strings (including f-string
literal parts) and comments are exempt; expressions inside f-string braces are code and are
scanned. One calendar day of time is spelled ``1.0 / dlab.core.daycount.DAYS_PER_YEAR``.
The same scan also refuses ``nansum`` / ``nanmean`` (contract L10, §12.4: missing values
propagate; diagnostic summaries use explicit finite masks).
"""
from __future__ import annotations

import io
import pathlib
import re
import sys
import tokenize

import pytest

import dlab

ROOT = pathlib.Path(dlab.__file__).resolve().parent
PATTERN = re.compile(r"[/*]\s*(365|252|100|0\.01)\b")
_SKIP = {tokenize.STRING, tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT,
         tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER}
for _name in ("FSTRING_MIDDLE",):                    # Python >= 3.12 tokenizes f-strings
    if hasattr(tokenize, _name):
        _SKIP.add(getattr(tokenize, _name))


def _code_lines(source: str) -> dict[int, str]:
    """line number -> the code tokens of that line joined by spaces (strings/comments removed)."""
    out: dict[int, list[str]] = {}
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type in _SKIP:
            continue
        out.setdefault(tok.start[0], []).append(tok.string)
    return {k: " ".join(v) for k, v in out.items()}


def violations(source: str) -> list[tuple[int, str]]:
    bad = []
    for line, code in _code_lines(source).items():
        if PATTERN.search(code) or re.search(r"\bgamma_usd\b", code):
            bad.append((line, code))
    return bad


def _files():
    files = []
    for sub in ("exposure", "attribution"):
        files += sorted((ROOT / sub).glob("*.py"))
    return files


def test_scanner_catches_and_exempts():
    assert violations("x = y / 365\n") and violations("x = y*0.01\n")
    assert violations("x = y / 365.0\n") and violations("v = gamma_usd + 1\n")
    assert violations("x = a * 100\n")
    if sys.version_info >= (3, 12):  # PEP 701: only 3.12+ tokenizes inside f-strings (3.11 sees one STRING token)
        assert violations("x = f'{a / 252}'\n")
    assert not violations("x = 'per / 365 day'  # y / 365\n")
    assert not violations("x = f'theta / 365: {a}'\n")
    assert not violations("x = y / 3650\nz = 1.0 / DAYS_PER_YEAR\nw = 100.0\n")
    assert not violations('"""docstring * 100 and gamma_usd"""\n')


def test_files_exist():
    names = {p.name for p in _files()}
    assert {"book.py", "pricing.py", "aggregation.py"} <= names


@pytest.mark.parametrize("path", _files(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_display_scaling_in_exposure_and_attribution(path):
    bad = violations(path.read_text(encoding="utf-8"))
    assert not bad, (f"{path.parent.name}/{path.name}: display scaling outside dlab.greeks.units "
                     f"(lines {[b[0] for b in bad]}): {bad[:3]}")


NAN_SUMS = re.compile(r"\bnan(sum|mean)\b")


@pytest.mark.parametrize("path", _files(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_no_nan_functions_in_exposure_and_attribution_sums(path):
    """L10: np.nansum / np.nanmean are banned (missing values propagate; diagnostic summaries
    use explicit finite masks and report n_missing)."""
    bad = [(ln, code) for ln, code in _code_lines(path.read_text(encoding="utf-8")).items()
           if NAN_SUMS.search(code)]
    assert not bad, f"{path.parent.name}/{path.name}: nan-function sums at lines {bad[:3]}"
