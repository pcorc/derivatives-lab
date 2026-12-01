"""The plain-language library map tools/library_map (M03 WP3b).

The words in packages.json are written by hand; the arrows and chart lists are computed from the code. These
tests keep the two in step: every part of dlab has an entry in a known column, every arrow is a real import,
core imports no other part, and the page (built without pictures) is self-contained.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (WP3b).
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import re

import pytest

import dlab

REPO = pathlib.Path(dlab.__file__).resolve().parents[2]
TOOL = REPO / "tools" / "library_map" / "build_library_map.py"

pytestmark = pytest.mark.skipif(not TOOL.is_file(), reason="repository checkout (tools/) not available")


@pytest.fixture(scope="module")
def lm():
    spec = importlib.util.spec_from_file_location("build_library_map", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_part_has_plain_words_in_a_known_column(lm):
    words = json.loads((TOOL.parent / "packages.json").read_text(encoding="utf-8"))
    cols = {c["id"] for c in words["columns"]}
    assert set(words["packages"]) == set(lm.parts())
    for name, e in words["packages"].items():
        assert e["column"] in cols, name
        for k in ("name", "does", "in", "out", "question"):
            assert e[k].strip(), (name, k)


def test_dependencies_are_imports_and_core_stands_alone(lm):
    names = lm.parts()
    deps = lm.dependencies(names)
    assert deps["core"] == []
    assert "core" in deps["calibration"] and "models" in deps["calibration"]
    for n, used in deps.items():
        assert n not in used and set(used) <= set(names), n


def test_page_without_pictures_is_self_contained(lm, tmp_path):
    info = lm.build(tmp_path, images=False)
    assert info["parts"] == len(lm.parts()) and info["failed"] == []
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<title>dlab Library Map</title>" in html
    assert not re.search(r"<script[^>]+src=", html)  # no external scripts; only Google Fonts may be linked
    assert all(h.startswith("https://fonts.") for h in re.findall(r'<link[^>]+href="(http[^"]+)"', html))
    m = re.search(r"const D = (\{.*?\});\n", html, re.S)
    data = json.loads(m.group(1).replace(r"<\/", "</"))
    assert data["parts"]["calibration"]["charts"], "calibration shows at least one chart"
    assert not list(tmp_path.glob("img/*"))
