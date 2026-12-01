"""The build-story extractor tools/quant_story/build_story_data.py (M02 WP2; gaps G2, G4, G11, G14).

The extractor parses git and five governance files by their markdown shapes, so it is tested in
three ways:

* anchors: the audits at f2f2233 and 3e1c815, as verified in the M02 brief (section 5), rebuilt
  through ``--rev`` (whole tree exported with git archive) from whatever is checked out;
* invariants at HEAD: the errata count matches the count ERRATA.md states, every package the
  traceability matrix names exists, the editorial curated.json stays consistent with the code;
* parser unit tests on small fixtures of each governance shape, and the command-line contract
  (exit codes, nothing written on failure, reproducible LF output, pinned CDN scripts).

Builds take 20-80 s each, so they are cached per revision and the tests that need them are slow.
Anchor tests skip when the revision is not in the clone (CI checks out with depth 1 by default).

Sources: docs/milestones/M02_visualization/PLAN.md section 2.2 and WP2; BRIEF sections 5, 6 and 10.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import urllib.request

import pytest

import dlab

REPO = pathlib.Path(dlab.__file__).resolve().parents[2]
TOOL = REPO / "tools" / "quant_story" / "build_story_data.py"
HERE = TOOL.parent

pytestmark = [
    pytest.mark.skipif(not TOOL.is_file(), reason="repository checkout (tools/quant_story/) not available"),
    pytest.mark.skipif(shutil.which("git") is None or not (REPO / ".git").exists(),
                       reason="git and a repository checkout are needed"),
]

# BRIEF section 5, verified during planning on Windows and Linux.
ANCHORS = {
    "f2f2233": dict(commits=20, version="0.8.0", suite_passed=18618, errata=320, errata_stated=320,
                    errata_in_code=304, errata_closed=311, components=229, trace_rows=225,
                    trace_status={"implemented": 200, "partial": 6, "deferred": 15, "planned": 3, "moved": 1},
                    src_files=174, src_loc=87061, test_files=665, test_loc=148311, test_funcs=7501,
                    stage_passed=[43, 53, 1115, 4494, 6140, 7345, 10293, 15465, 18618]),
    "3e1c815": dict(commits=23, version="0.9.0", suite_passed=22077, errata=321, errata_stated=321,
                    errata_in_code=305, errata_closed=312, components=229, trace_rows=271,
                    trace_status={"implemented": 246, "partial": 6, "deferred": 17, "moved": 1, "owner-gated": 1},
                    src_files=174, src_loc=87392, test_files=677, test_loc=149247, test_funcs=7562,
                    stage_passed=[43, 53, 1115, 4494, 6140, 7345, 10293, 15465, 18618, 22077]),
}
PINNED_SCRIPTS = {
    "https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js":
        "sha384-CjloA8y00+1SDAUkjs099PVfnY2KmDC2BZnws9kh8D/lX1s46w6EPhpXdqMfjK6i",
    "https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.3/plotly.min.js":
        "sha384-MqL7Cy3itNqCI1Wlc926K0XhyRKJ/NMqTaytIIEB+QIdInOploxqRIHRKLlhPykM",
    "https://cdnjs.cloudflare.com/ajax/libs/KaTeX/0.16.11/katex.min.js":
        "sha384-7zkQWkzuo3B5mTepMUcHkMB5jZaolc2xDwL6VFqjFALcbeS9Ggm/Yr2r3Dy4lfFg",
}


def _load():
    spec = importlib.util.spec_from_file_location("dlab_quant_story", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def qs():
    return _load()


_BUILDS: dict[str | None, dict] = {}


def _build(qs, rev):
    if rev not in _BUILDS:
        try:
            _BUILDS[rev] = qs.run(rev, REPO)
        except qs.StoryError as exc:
            pytest.skip(f"revision {rev} not available in this clone ({exc})")
    return _BUILDS[rev]


# ----------------------------------------------------------------------------- anchors (slow)

@pytest.mark.slow
@pytest.mark.parametrize("rev", sorted(ANCHORS))
def test_brief_anchor_reproduces_from_any_checkout(qs, rev):
    story = _build(qs, rev)
    a, want = story["audit"], ANCHORS[rev]
    got = {k: a[k] for k in want if k != "stage_passed"}
    got["stage_passed"] = [p["passed"] for p in story["phases"] if p["passed"] is not None]
    assert got == want
    assert a["head"] == rev and a["spec_files"] == 12 and a["spec_registers"] == 11
    assert qs.errata_mismatch(story) is None


@pytest.mark.slow
def test_committed_milestone_audits_rebuild_from_their_recorded_revision(qs):
    audits = sorted((REPO / "docs" / "milestones").glob("M*/audit.json"))
    if not audits:
        pytest.skip("no milestone audit.json committed yet")
    for path in audits:
        recorded = json.loads(path.read_text(encoding="utf-8"))
        story = _build(qs, recorded["rev"])
        rebuilt = json.loads(qs.render_audit(story))
        for key in ("tool_commit",):
            recorded.pop(key, None), rebuilt.pop(key, None)
        assert rebuilt == recorded, path.relative_to(REPO).as_posix()


# ----------------------------------------------------------------------------- invariants at HEAD (slow)

@pytest.mark.slow
def test_head_invariants(qs):
    story = _build(qs, None)
    a = story["audit"]
    assert qs.errata_mismatch(story) is None, "parsed errata count must equal the count ERRATA.md states"
    assert a["errata"] >= 321 and a["components"] >= 229 and a["trace_rows"] >= 271
    src = REPO / "src" / "dlab"
    missing = sorted({p for r in story["trace"] for p in r["pkgs"]
                      if not (src / p).is_dir() and not (src / f"{p}.py").is_file()})
    assert missing == [], "traceability rows name packages that do not exist"
    known = {e["id"] for e in story["errata"]}
    assert all(e in known for r in story["trace"] for e in r["errata"])
    assert len({e["id"] for e in story["errata"]}) == a["errata"], "errata ids are unique"


@pytest.mark.slow
def test_generated_story_leaks_nothing(qs):
    spec = importlib.util.spec_from_file_location("dlab_hygiene_scan", REPO / "tools" / "hygiene_scan.py")
    scan = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scan)
    data_js = qs.render_data_js(_build(qs, None))
    html = qs.render_standalone(data_js)
    for name, text in (("data.js", data_js), ("story_standalone.html", html)):
        findings = [f for f in scan.scan_text(text, name) if not scan.allowed(f)]
        assert findings == [], findings[:5]


@pytest.mark.slow
def test_two_builds_are_byte_identical_with_lf_endings(tmp_path):
    outs = []
    for seed in ("1", "2"):
        out = tmp_path / seed
        env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONDONTWRITEBYTECODE="1")
        proc = subprocess.run([sys.executable, str(TOOL), "--rev", "HEAD", "--out", str(out), "--standalone"],
                              capture_output=True, env=env, cwd=str(tmp_path))
        if proc.returncode == 3:
            pytest.skip("HEAD not resolvable")
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        outs.append({p.name: p.read_bytes() for p in out.iterdir()})
    assert outs[0].keys() == {"data.js", "story_standalone.html"}
    assert outs[0] == outs[1]
    assert all(b"\r\n" not in data for data in outs[0].values())


# ----------------------------------------------------------------------------- curated.json (fast)

def test_curated_layers_cover_every_package_and_name_only_real_ones():
    curated = json.loads((HERE / "curated.json").read_text(encoding="utf-8"))
    src = REPO / "src" / "dlab"
    on_disk = {p.name if p.is_dir() else p.stem for p in src.iterdir()
               if p.name not in ("tests", "__pycache__") and (p.is_dir() or p.suffix == ".py")}
    in_layers = [pkg for layer in curated["layers"] for pkg in layer["pkgs"]]
    assert len(in_layers) == len(set(in_layers)), "a package sits in two layers"
    assert sorted(set(in_layers) - on_disk) == [], "layer names a package that does not exist"
    assert sorted(on_disk - set(in_layers)) == [], "package missing from the layer taxonomy"


def test_curated_spotlights_cover_every_stage_and_cite_real_errata():
    curated = json.loads((HERE / "curated.json").read_text(encoding="utf-8"))
    assert {"pre", *map(str, range(9)), "post"} <= set(curated["spotlights"])
    errata = (REPO / "specs" / "ERRATA.md").read_text(encoding="utf-8")
    cited = set(re.findall(r"\b(?:DO|GP|GV|BS|ME|MS|HP|VS|RV|BA|MK)-\d{2}\b", json.dumps(curated)))
    assert cited and all(f"**{e}**" in errata for e in cited)


def test_chat_corpus_holds_no_links_and_labels_itself_hand_written():
    corpus = json.loads((HERE / "chat_corpus.json").read_text(encoding="utf-8"))
    assert len(corpus["sessions"]) == 12
    assert all("url" not in s for s in corpus["sessions"])
    assert "Hand-written" in corpus["_note"] and "inferred" in corpus["_note"]


# ----------------------------------------------------------------------------- page (fast)

def test_index_loads_only_pinned_cdn_scripts_with_integrity():
    html = (HERE / "index.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script\s+([^>]*)>", html)
    remote = {}
    for attrs in scripts:
        src = re.search(r'src="([^"]+)"', attrs)
        if src and src.group(1).startswith("http"):
            integ = re.search(r'integrity="([^"]+)"', attrs)
            remote[src.group(1)] = integ.group(1) if integ else None
            assert 'crossorigin="anonymous"' in attrs
    assert remote == PINNED_SCRIPTS
    assert not re.search(r"<link[^>]+href=\"https?:", html), "no remote stylesheets or fonts"
    assert "2.35.2" not in html.split("-->")[-1], "cdnjs never published plotly.js 2.35.2"


def test_standalone_inlines_data_and_app_and_the_data_parses(qs):
    story = {"audit": {"head": "abc"}, "text": "a </script> b"}
    html = qs.render_standalone(qs.render_data_js(story))
    assert '<script src="data.js">' not in html and '<script src="app.js">' not in html
    body = re.search(r"<script>window\.DLAB_STORY = (.*?);\n</script>", html, re.S).group(1)
    assert json.loads(body.replace("<\\/script", "</script")) == story
    srcs = set(re.findall(r'<script src="([^"]+)"', html))
    assert srcs == set(PINNED_SCRIPTS)


@pytest.mark.skipif(os.environ.get("DLAB_NETWORK_TESTS") != "1",
                    reason="opt-in network check; set DLAB_NETWORK_TESTS=1")
def test_pinned_cdn_scripts_resolve_and_match_their_hashes():
    import base64
    for url, integrity in PINNED_SCRIPTS.items():
        with urllib.request.urlopen(url, timeout=30) as resp:
            body = resp.read()
        assert "sha384-" + base64.b64encode(hashlib.sha384(body).digest()).decode() == integrity, url


# ----------------------------------------------------------------------------- command line (fast)

def test_errata_mismatch_fails_loudly_and_writes_nothing(qs, tmp_path, monkeypatch, capsys):
    story = {"audit": {"errata": 320, "errata_stated": 321}}
    assert "321" in qs.errata_mismatch(story) and "320" in qs.errata_mismatch(story)
    assert "does not state" in qs.errata_mismatch({"audit": {"errata": 3, "errata_stated": None}})
    monkeypatch.setattr(qs, "run", lambda rev, repo: story)
    monkeypatch.setattr(qs, "print_audit", lambda s: None)
    assert qs.main(["--out", str(tmp_path), "--standalone"]) == 2
    assert list(tmp_path.iterdir()) == []
    assert "nothing written" in capsys.readouterr().err


def test_unknown_revision_exits_with_code_three(qs, capsys):
    assert qs.main(["--rev", "no-such-revision-m02", "--check"]) == 3
    assert "unknown revision" in capsys.readouterr().err


def _git(cwd, *args):
    subprocess.run(["git", "-c", "user.name=story-test", "-c", "user.email=nobody", "-c", "commit.gpgsign=false",
                    *args], cwd=cwd, check=True, capture_output=True)


def test_commit_subjects_with_separators_parse_and_post_plan_commits_stage_as_post(qs, tmp_path):
    repo = tmp_path / "r"
    (repo / "src" / "dlab" / "tests").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    subjects = ["seed", "Phase 0: governance", "Phase 1: core | fixes", "docs @@ hand-off | notes"]
    for i, subject in enumerate(subjects):
        (repo / "src" / "dlab" / f"m{i}.py").write_text(f"x = {i}\n\ny = 1\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", subject)
    qs.use_tree(repo, repo)
    try:
        commits = qs.parse_commits("HEAD")
    finally:
        qs.use_tree(REPO, REPO)
    assert [c["subject"] for c in commits] == subjects
    assert [c["phase"] for c in commits] == ["pre", "0", "1", "post"]
    assert [c["src_loc"] for c in commits] == [2, 4, 6, 8], "per-commit size counts non-blank lines"


# ----------------------------------------------------------------------------- parsers on fixtures (fast)

ERRATA_FIXTURE = """# ERRATA
Intro. Sections below: 3 numbered entries in all.

## Headline errata
| Id | Topic | Correction | Plan |
|---|---|---|---|
| DO-01 | cap | **use the corrected cap** | P1 |

## DO — Defined outcome (SPEC_X)
Spec: `SPEC_X.md` · Plan phase(s): P1, P4
### Claims verified
- one
- two
**DO-01** · INCORRECT · §3 · C1
- *Claim:* the cap is 23.6%
- *Correction:* 13.8086%
- *Evidence:* lattice n=400
**DO-02** · CAVEAT · §4
- *Concern:* sticky strike

## Phase 8 additions
**DO-03** · ADDITIONAL (H) · §5
- *Evidence:* recomputed
"""

TRACE_FIXTURE = """# TRACEABILITY
## Phase 8 — labs
| ID | Source | Errata | Function | Tests | Output | Tag | Status |
|---|---|---|---|---|---|---|---|
| TR-P8-01 | spec §1; catalog DO.C01 | DO-01 | `dlab.models.black_scholes.price`; `dlab.price` | `a.py::t` | — | M | implemented — note |

## M02 — Visualization
| ID | Source | Errata | Function | Tests | Output | Tag | Status |
|---|---|---|---|---|---|---|---|
| TR-M02-01 | plan | — | `tools/hygiene_scan.py::scan` | `infra/x.py::t` | — | INFRA | implemented |

## Spec-internal phases → plan phases (approximate)
| Spec | a |
|---|---|
"""

CATALOG_FIXTURE = """# Catalog
### DO.C01 Cap solver
- **Status / kind:** `missing` · core · spec priority: Phase 1
- **Proposed path:** `dlab/structures/roll.py`
- **Purpose:** solve the plug
"""

PLAN_FIXTURE = """# Plan
## Phase tracker
| Phase | Scope | Status |
|---|---|---|
| 0 | Governance | **complete — approved** (2026-11-23, commit 4414b2d) |
| 8 | Labs | **complete** (2026-11-30, v0.9.0; 22077 passed / 7 skipped on numpy 2.5.5, 21573 passed / 70 skipped on 1.26.4) |

## Milestones after the plan
| M02 | not a phase row | in progress |
"""

CHANGELOG_FIXTURE = """# CHANGELOG
## 2026-11-23 — Spec integration, plan Phase 0: governance
**Suite:** 53 passed (2.1 s)
## 2026-07-14 — Phase 1: core pricing library
added 7 tests (43 total)
"""


@pytest.fixture
def fixture_tree(qs, tmp_path):
    (tmp_path / "specs").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "src" / "dlab" / "models").mkdir(parents=True)  # a real package; `dlab.price` is a function
    (tmp_path / "specs" / "ERRATA.md").write_text(ERRATA_FIXTURE, encoding="utf-8")
    (tmp_path / "specs" / "COMPONENT_CATALOG.md").write_text(CATALOG_FIXTURE, encoding="utf-8")
    (tmp_path / "docs" / "TRACEABILITY.md").write_text(TRACE_FIXTURE, encoding="utf-8")
    (tmp_path / "IMPLEMENTATION_PLAN.md").write_text(PLAN_FIXTURE, encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG_FIXTURE, encoding="utf-8")
    qs.use_tree(REPO, tmp_path)
    yield tmp_path
    qs.use_tree(REPO, REPO)


def test_parse_errata_fixture(qs, fixture_tree):
    e = qs.parse_errata()
    assert e["stated_total"] == 3
    assert [(x["id"], x["verdict"], x["sev"], x["origin"]) for x in e["entries"]] == [
        ("DO-01", "INCORRECT", "", "review"), ("DO-02", "CAVEAT", "", "review"), ("DO-03", "ADDITIONAL", "H", "P8")]
    first = e["entries"][0]
    assert first["headline"] and first["claim"] == "the cap is 23.6%" and first["correction"] == "13.8086%"
    assert e["specs"]["DO"]["files"] == ["SPEC_X.md"] and e["specs"]["DO"]["verified"] == 2


def test_parse_trace_fixture_reads_milestone_sections(qs, fixture_tree):
    rows = qs.parse_trace()
    assert [(r["id"], r["phase"], r["status"], r["tag"]) for r in rows] == [
        ("TR-P8-01", "8", "implemented", "M"), ("TR-M02-01", "M02", "implemented", "INFRA")]
    assert rows[0]["pkgs"] == ["models"] and rows[0]["errata"] == ["DO-01"] and rows[0]["components"] == ["DO.C01"]
    assert rows[1]["pkgs"] == []


def test_parse_catalog_fixture(qs, fixture_tree):
    (c,) = qs.parse_catalog()
    assert (c["id"], c["status"], c["kind"], c["path"]) == ("DO.C01", "missing", "core", "dlab/structures/roll.py")


def test_parse_plan_fixture_ignores_non_digit_rows(qs, fixture_tree):
    phases = qs.parse_plan([])
    by_id = {p["id"]: p for p in phases}
    assert list(by_id) == ["pre", "0", "8"]
    assert (by_id["8"]["passed"], by_id["8"]["passed_floor"], by_id["8"]["version"]) == (22077, 21573, "0.9.0")
    assert by_id["0"]["passed"] == 53 and by_id["0"]["commit"] == "4414b2d"
    assert by_id["pre"]["passed"] == 43


# ----------------------------------------------------------------------------- WP6: milestones, ranges, links (fast)

def test_component_ranges_expand_and_lists_still_parse(qs):
    assert qs.components_in("catalog BA.C01–BA.C03; HP.C04 / C05; MS.C19") == [
        "BA.C01", "BA.C02", "BA.C03", "HP.C04", "HP.C05", "MS.C19"]
    assert qs.components_in("GV.C06-C08 and GV.C10") == ["GV.C06", "GV.C07", "GV.C08", "GV.C10"]
    assert qs.components_in("no catalog id here, C01 alone") == []


MILESTONES_FIXTURE = """# Milestones
| Id | Branch | Range | Version | Suite (numpy 2.x / 1.26 floor) | Status | Folder |
|---|---|---|---|---|---|---|
| M01 | `spec-integration/auto` | `{start}` → `{end}` (3 commits) | 0.9.0 | 22,077 / 21,573 passed, 0 failed | complete | [M01_spec-integration](M01_spec-integration/MILESTONE.md) |
| M02 | `viz/m02-visualization` | — | — | — | in progress | [M02_visualization](M02_visualization/MILESTONE.md) |
"""


def test_commits_after_the_plan_stage_into_their_milestone(qs, tmp_path):
    repo = tmp_path / "r"
    (repo / "src" / "dlab").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    subjects = ["seed", "Phase 0: governance", "docs: hand-off", "M02 WP1: Phase 3 of nothing", "M02 WP2: more"]
    hashes = []
    for i, subject in enumerate(subjects):
        (repo / "src" / "dlab" / f"m{i}.py").write_text(f"x = {i}\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", subject)
        hashes.append(subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                                     text=True, check=True).stdout.strip())
    (repo / "docs" / "milestones").mkdir(parents=True)
    (repo / "docs" / "milestones" / "README.md").write_text(
        MILESTONES_FIXTURE.format(start=hashes[0], end=hashes[2]), encoding="utf-8")
    qs.use_tree(repo, repo)
    try:
        ms = qs.parse_milestones()
        commits = qs.parse_commits("HEAD", ms)
    finally:
        qs.use_tree(REPO, REPO)
    assert [m["id"] for m in ms] == ["M01", "M02"] and ms[0]["passed"] == 22077 and ms[0]["passed_floor"] == 21573
    assert [c["phase"] for c in commits] == ["pre", "0", "post", "M02", "M02"], "Phase N in a milestone subject is ignored"


def test_commits_after_the_last_milestone_range_stay_in_that_milestone(qs, tmp_path):
    """The close-out commit follows the range its own index row records; it must not fall back to "post"."""
    repo = tmp_path / "r"
    (repo / "src" / "dlab").mkdir(parents=True)
    _git(tmp_path, "init", "-q", str(repo))
    subjects = ["seed", "Phase 0: governance", "docs: hand-off", "M02 WP1: work", "M02 WP7: close-out"]
    hashes = []
    for i, subject in enumerate(subjects):
        (repo / "src" / "dlab" / f"m{i}.py").write_text(f"x = {i}\n", encoding="utf-8")
        _git(repo, "add", "-A")
        _git(repo, "commit", "-q", "-m", subject)
        hashes.append(subprocess.run(["git", "-C", str(repo), "rev-parse", "--short=7", "HEAD"], capture_output=True,
                                     text=True, check=True).stdout.strip())
    (repo / "docs" / "milestones").mkdir(parents=True)
    fixture = MILESTONES_FIXTURE.format(start=hashes[0], end=hashes[2]).replace(
        "| M02 | `viz/m02-visualization` | — |", f"| M02 | `viz/m02-visualization` | `{hashes[3]}` → `{hashes[3]}` |")
    (repo / "docs" / "milestones" / "README.md").write_text(fixture, encoding="utf-8")
    qs.use_tree(repo, repo)
    try:
        commits = qs.parse_commits("HEAD", qs.parse_milestones())
    finally:
        qs.use_tree(REPO, REPO)
    assert [c["phase"] for c in commits] == ["pre", "0", "post", "M02", "M02"]

def test_runbook_without_a_phase_number_takes_its_curated_stage(qs, tmp_path):
    (tmp_path / "docs" / "runbooks").mkdir(parents=True)
    (tmp_path / "docs" / "runbooks" / "phase5_data_gated.md").write_text("# Five\n## a\n", encoding="utf-8")
    (tmp_path / "docs" / "runbooks" / "ticket_b_reconciliation.md").write_text("# Ticket\n## b\n", encoding="utf-8")
    qs.use_tree(REPO, tmp_path)
    try:
        books = qs.parse_runbooks({"ticket_b_reconciliation.md": "4"})
    finally:
        qs.use_tree(REPO, REPO)
    assert [(b["file"].rsplit("/", 1)[1], b["phase"]) for b in books] == [
        ("phase5_data_gated.md", "5"), ("ticket_b_reconciliation.md", "4")]
    curated = json.loads((HERE / "curated.json").read_text(encoding="utf-8"))
    on_disk = {p.name for p in (REPO / "docs" / "runbooks").glob("*.md")}
    unnumbered = {n for n in on_disk if not re.search(r"phase\d+", n)}
    assert unnumbered <= set(curated["runbook_stages"]), "every runbook without a phase number has a stage"


def test_links_name_real_modules_folders_scripts_sections_and_tabs():
    curated = json.loads((HERE / "curated.json").read_text(encoding="utf-8"))
    src = REPO / "src" / "dlab"
    tour = json.loads((REPO / "notebooks" / "dlab_tour.ipynb").read_text(encoding="utf-8"))
    sections = {int(m.group(1)) for c in tour["cells"] if c["cell_type"] == "markdown"
                for m in [re.match(r"## (\d+)\. ", "".join(c["source"]))] if m}
    tabs = {"pricing", "exposure", "variance", "pmeasure", "qcal", "labs", "stats"}
    for pkg, link in curated["links"].items():
        assert (src / pkg).is_dir() or (src / f"{pkg}.py").is_file(), pkg
        assert set(link) <= {"viz", "figures", "scripts", "tour", "dashboard"}, pkg
        assert all((src / "viz" / f"{m}.py").is_file() for m in link.get("viz", ())), pkg
        assert all((REPO / "docs" / "figures" / f).is_dir() for f in link.get("figures", ())), pkg
        assert all((REPO / "notebooks" / s).is_file() for s in link.get("scripts", ())), pkg
        assert set(link.get("tour", ())) <= sections, pkg
        assert set(link.get("dashboard", ())) <= tabs, pkg


def test_dashboard_tab_ids_in_the_page_match_the_registry():
    pytest.importorskip("numpy")
    from dlab.viz import dashboard
    app = (HERE / "app.js").read_text(encoding="utf-8")
    for tab, _ in dashboard.TABS:
        assert f"{tab}: '" in app, tab


def test_standalone_root_is_relative_to_the_output_folder(qs, tmp_path):
    assert qs._rel_root(REPO, REPO / "tools" / "quant_story") == "../../"
    assert qs._rel_root(REPO, REPO / "docs" / "milestones" / "M02_visualization") == "../../../"
    html = qs.render_standalone(qs.render_data_js({"a": 1}), "../../../")
    assert 'window.DLAB_ROOT = "../../../";' in html
