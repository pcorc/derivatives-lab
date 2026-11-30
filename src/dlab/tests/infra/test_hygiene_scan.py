"""No committed file leaks a local path, an e-mail address or a private chat link (M02, gap G15).

Runs ``tools/hygiene_scan.py`` in-process over every tracked file. The leaks planted below are
fictitious and this file is excluded from the scan by name (see ``ALLOW`` in the tool).

Sources: docs/milestones/M02_visualization/PLAN.md section 2.3 (leak scan) and WP1; BRIEF section 10.
"""
from __future__ import annotations

import importlib.util
import json
import pathlib
import shutil

import pytest

import dlab

REPO = pathlib.Path(dlab.__file__).resolve().parents[2]
TOOL = REPO / "tools" / "hygiene_scan.py"

pytestmark = [
    pytest.mark.skipif(not TOOL.is_file(), reason="repository checkout (tools/) not available"),
    pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(),
                       reason="git and a repository checkout are needed to list tracked files"),
]


def _tool():
    spec = importlib.util.spec_from_file_location("dlab_hygiene_scan", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PLANTED = {
    "drive-path": "python at D:\\tools\\py\\python.exe",
    "home-path": "cache in /home/someone/.cache",
    "appdata": "see the AppData folder",
    "site-packages": "from lib/site-packages/numpy",
    "email": "contact jane.doe@example.org",
    "chat-link": "https://claude.ai/chat/00000000-0000-0000-0000-000000000000",
}
CLEAN = [
    "use pathlib.Path(__file__).parents[2]",
    "x = a @ b  # matrix product",
    "ratio e:\\n stays",
    "decorated with @pytest.mark.slow",
    "the docs/figures/<area>/ folder",
]


def test_every_planted_leak_is_found_once_with_its_kind():
    tool = _tool()
    for kind, line in PLANTED.items():
        kinds = [k for _, _, k, _ in tool.scan_text(line, "x.md")]
        assert kinds == [kind], (kind, kinds)


def test_ordinary_lines_are_clean():
    tool = _tool()
    for line in CLEAN:
        assert tool.scan_text(line, "x.md") == [], line


def test_identity_mode_flags_given_words_only_when_asked():
    tool = _tool()
    line = "written by Someuser Example on a laptop"
    assert tool.scan_text(line, "x.md") == []
    assert [k for _, _, k, _ in tool.scan_text(line, "x.md", identity={"someuser"})] == ["identity"]


def test_notebook_strings_are_decoded_and_images_skipped():
    tool = _tool()
    nb = {"cells": [{"cell_type": "code", "source": ["print(1)\n"], "outputs": [
        {"output_type": "stream", "text": ["File \"C:\\Users\\x\\a.py\", line 1\n"]},
        {"output_type": "display_data", "data": {"image/png": "QUFBQUFBQUFBQUFBQUFB/home/zz"}}]}],
        "metadata": {}}
    kinds = sorted({k for _, _, k, _ in tool.scan_text(json.dumps(nb), "n.ipynb")})
    assert kinds == ["drive-path", "home-path"]


def test_allow_list_entries_have_reasons_and_match_by_path_kind_and_text():
    tool = _tool()
    assert all(len(entry) == 4 and entry[3].strip() for entry in tool.ALLOW)
    assert tool.allowed(("automation/README.md", 1, "email", "x noreply@anthropic.com"))
    assert not tool.allowed(("automation/README.md", 1, "email", "x jane.doe@example.org"))
    assert not tool.allowed(("README.md", 1, "email", "x noreply@anthropic.com"))


def test_scan_of_given_files(tmp_path):
    tool = _tool()
    leak = tmp_path / "story_standalone.html"
    leak.write_text("<a href=\"https://claude.ai/chat/abc\">c</a>\n", encoding="utf-8")
    ok = tmp_path / "ok.json"
    ok.write_text('{"a": 1}\n', encoding="utf-8")
    assert [k for _, _, k, _ in tool.scan([leak, ok])] == ["chat-link"]


def test_no_tracked_file_leaks():
    tool = _tool()
    files = tool.tracked_files()
    assert len(files) > 500
    findings = tool.scan()
    assert findings == [], "\n".join(f"{r}:{n} [{k}] {t}" for r, n, k, t in findings)
