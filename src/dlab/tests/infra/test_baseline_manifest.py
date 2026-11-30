"""Committed figures, static notebook scripts and the tour notebook stay byte-identical (M02 WP1).

Project summary D.4: "Keep the static scripts notebooks/*.py and the committed docs/figures/**
byte-identical, unless the owner asks you to change them." Until M02 nothing tested this (the
script tests regenerate figures into a temporary folder and check only PNG magic bytes and size).

``tools/baseline_manifest.sha256`` holds SHA-256 hashes taken from the git blobs at 3e1c815. Text
files are compared with LF line endings, so a Windows checkout with ``core.autocrlf=true`` and a
Linux checkout give the same result. The test detects any change to a listed file and any new or
removed figure; it does not show that rerunning a script reproduces the same bytes.

Sources: docs/milestones/M02_visualization/PLAN.md section 2.3 and WP1 (finding F1).
"""
from __future__ import annotations

import hashlib
import pathlib

import pytest

import dlab

REPO = pathlib.Path(dlab.__file__).resolve().parents[2]
MANIFEST = REPO / "tools" / "baseline_manifest.sha256"

pytestmark = pytest.mark.skipif(not MANIFEST.is_file() or not (REPO / "docs" / "figures").is_dir(),
                                reason="repository checkout (tools/, docs/figures/) not available")


def _entries() -> dict[str, str]:
    out = {}
    for line in MANIFEST.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            digest, rel = line.split("  ", 1)
            out[rel] = digest
    return out


def _digest(path: pathlib.Path) -> str:
    data = path.read_bytes()
    if path.suffix.lower() != ".png":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def test_manifest_covers_the_m01_baseline():
    entries = _entries()
    assert sum(r.startswith("docs/figures/") for r in entries) == 102
    assert sum(r.startswith("notebooks/") and r.endswith(".py") for r in entries) == 19
    assert "notebooks/dlab_tour.ipynb" in entries


def test_every_listed_file_is_unchanged():
    changed = [rel for rel, digest in _entries().items()
               if not (REPO / rel).is_file() or _digest(REPO / rel) != digest]
    assert changed == [], "byte-identity baseline broken (D.4) for:\n" + "\n".join(changed)


def test_no_unlisted_figure_was_added():
    listed = set(_entries())
    on_disk = {p.relative_to(REPO).as_posix() for p in (REPO / "docs" / "figures").rglob("*") if p.is_file()}
    assert sorted(on_disk - listed) == []
