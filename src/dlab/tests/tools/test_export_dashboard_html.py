"""The static dashboard export tools/export_dashboard_html.py (M03; project summary D.5 item 3).

Checked on a small subset of panels: the page is self-contained (images inline, no external
scripts or links), names each panel with its measure, writes nothing outside the chosen folder,
and a failing or unknown panel is reported in the exit code, never silently.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (WP3).
"""
from __future__ import annotations

import importlib.util
import pathlib
import re

import pytest

import dlab

REPO = pathlib.Path(dlab.__file__).resolve().parents[2]
TOOL = REPO / "tools" / "export_dashboard_html.py"

pytestmark = pytest.mark.skipif(not TOOL.is_file(), reason="repository checkout (tools/) not available")


@pytest.fixture(scope="module")
def ex():
    pytest.importorskip("matplotlib")
    spec = importlib.util.spec_from_file_location("export_dashboard_html", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_subset_page_is_self_contained_and_names_each_panel(ex, tmp_path):
    out = tmp_path / "dash"
    assert ex.main(["--out", str(out), "--panels", "sign_table,vs_payoff"]) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["dash"] and [p.name for p in out.iterdir()] == ["index.html"]
    page = (out / "index.html").read_text(encoding="utf-8")
    assert page.count("data:image/png;base64,") == 2
    assert 'id="sign_table"' in page and 'id="vs_payoff"' in page and "measure " in page
    assert not re.search(r"<script|<link|src=\"http|href=\"http", page), "no external resources"
    assert "failed to render" not in page


def test_unknown_panel_exits_with_usage_error(ex, tmp_path):
    assert ex.main(["--out", str(tmp_path / "x"), "--panels", "no_such_panel"]) == 2
    assert not (tmp_path / "x").exists()


def test_a_failing_panel_is_listed_and_fails_the_command(ex, tmp_path, monkeypatch):
    def boom(panel_id):
        raise RuntimeError("planted failure")
    monkeypatch.setattr(ex, "_render_png", boom)
    assert ex.main(["--out", str(tmp_path / "y"), "--panels", "sign_table"]) == 1
    page = (tmp_path / "y" / "index.html").read_text(encoding="utf-8")
    assert "1 panel(s) failed to render" in page and "planted failure" in page
