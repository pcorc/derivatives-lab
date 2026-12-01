"""Build tools/quant_story/data.js from the repository itself.

    python tools/quant_story/build_story_data.py                        # working tree + HEAD history; writes data.js
    python tools/quant_story/build_story_data.py --rev 3e1c815 --check  # audit of a past commit; writes nothing
    python tools/quant_story/build_story_data.py --rev HEAD --snapshot docs/milestones/MNN_<slug>

Standard library only; needs ``git`` on PATH. Every number in data.js is parsed from git, the
governance documents or the source tree. The two hand-written inputs are chat_corpus.json (the
research chats, which are not in the repository) and curated.json (layer taxonomy and KaTeX
formulas); they are always read from beside this script.

Without ``--rev`` the files are read from the working tree and the history ends at HEAD. With
``--rev R`` the whole tree at R is exported with ``git archive`` into a temporary folder and read
from there, so any commit can be audited from any checkout (M02 WP2; before, ``--rev`` narrowed
the history only). Output is reproducible: ``generated`` is the commit date of the last commit,
files are written with LF endings, and nothing depends on the local folder name.

Exit codes: 0 ok; 2 the parsed errata count differs from the count ERRATA.md states (nothing is
written); 3 git is missing, the revision is unknown, or the tool runs outside the repository.

Sources: docs/milestones/M02_visualization/PLAN.md section 2.2 and WP2; BRIEF sections 5 and 6.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import ast
import collections
import datetime as dt
import json
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
from typing import Mapping

HERE = pathlib.Path(__file__).resolve().parent


REPO_NAME = "derivatives-lab"


class StoryError(Exception):
    """A failure the command line reports with a message and a non-zero exit code."""

    def __init__(self, message: str, code: int = 3):
        super().__init__(message)
        self.code = code


def find_repo(start: pathlib.Path) -> pathlib.Path:
    """Nearest ancestor that holds .git, so the tool runs from any folder inside the repo."""
    for d in [start, *start.parents]:
        if (d / ".git").exists():
            return d
    raise StoryError("build_story_data.py must run inside the derivatives-lab git repository (no .git found)")


# Set by use_tree(): REPO is where git runs; TREE is where files are read (the working tree, or an
# exported revision); SRC and TESTS follow TREE.
REPO: pathlib.Path = HERE
TREE: pathlib.Path = HERE
SRC: pathlib.Path = HERE
TESTS: pathlib.Path = HERE


def use_tree(repo: pathlib.Path, tree: pathlib.Path) -> None:
    global REPO, TREE, SRC, TESTS
    REPO, TREE = repo, tree
    SRC = TREE / "src" / "dlab"
    TESTS = SRC / "tests"
ERRATA_ID = re.compile(r"\b(DO|GP|GV|BS|ME|MS|HP|VS|RV|BA|MK)-(\d{1,3})\b")
FIELD_CAP = 900


def git(*args: str, binary: bool = False):
    try:
        out = subprocess.run(["git", "-C", str(REPO), "-c", "core.autocrlf=false", "-c", "core.quotepath=false",
                              *args], capture_output=True, check=True)
    except FileNotFoundError as exc:
        raise StoryError("git is not on PATH") from exc
    return out.stdout if binary else out.stdout.decode("utf-8", errors="replace")


def resolve_rev(rev: str) -> str:
    try:
        return git("rev-parse", "--verify", "--quiet", rev + "^{commit}").strip()
    except subprocess.CalledProcessError as exc:
        raise StoryError(f"unknown revision {rev!r}") from exc


@contextlib.contextmanager
def exported_tree(rev: str):
    """The whole tree at ``rev``, exported with git archive into a temporary folder (LF endings)."""
    data = git("archive", "--format=tar", rev, binary=True)
    with tempfile.TemporaryDirectory(prefix="quant_story_") as tmp:
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            if hasattr(tarfile, "data_filter"):
                tar.extractall(tmp, filter="data")
            else:  # older Python without extraction filters; the archive comes from this repository
                tar.extractall(tmp)
        yield pathlib.Path(tmp)


def read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def clip(text: str, cap: int = FIELD_CAP) -> str:
    text = text.strip().replace("\\|", "|")
    return text if len(text) <= cap else text[: cap - 1].rstrip() + "…"


def norm_id(code: str, num: str) -> str:
    return f"{code}-{int(num):02d}"


def ids_in(text: str) -> list[str]:
    return sorted({norm_id(c, n) for c, n in ERRATA_ID.findall(text)})


# ----------------------------------------------------------------------------- git

def parse_milestones() -> list[dict]:
    """Rows of the index table in docs/milestones/README.md (absent before M02: then no milestone stages)."""
    path = TREE / "docs" / "milestones" / "README.md"
    if not path.exists():
        return []
    out = []
    for row in table_rows(read(path).split("\n"))[1:]:
        if len(row) < 7 or not re.fullmatch(r"M\d{2}", row[0]):
            continue
        rng = re.search(r"`([0-9a-f]{7,40})`\s*→\s*`([0-9a-f]{7,40})`", row[2])
        suite = [int(x.replace(",", "")) for x in re.findall(r"(\d[\d,]*) (?:/|passed)", row[4])]
        folder = re.search(r"\[([^\]]+)\]", row[6])
        out.append(dict(id=row[0], branch=row[1].split("`")[1] if "`" in row[1] else row[1],
                        start=rng.group(1) if rng else None, end=rng.group(2) if rng else None,
                        version=row[3] if re.fullmatch(r"\d+\.\d+\.\d+", row[3]) else None,
                        passed=suite[0] if suite else None, passed_floor=suite[1] if len(suite) > 1 else None,
                        state="complete" if row[5].lower().startswith("complete") else "in progress",
                        scope=(folder.group(1).split("_", 1)[1].replace("-", " ") if folder and "_" in folder.group(1)
                               else row[0])))
    return out


def _milestone_of(commits: list[dict], milestones: list[dict]) -> dict[int, str]:
    """Index -> milestone id for commits after the first milestone's last commit (the end of the plan)."""
    if not milestones or not milestones[0]["end"]:
        return {}
    hashes = [c["hash"] for c in commits]
    first_end = next((i for i, h in enumerate(hashes) if milestones[0]["end"].startswith(h) or h.startswith(milestones[0]["end"])), None)
    if first_end is None:
        return {}
    out, i = {}, first_end + 1
    later = milestones[1:]
    for k, m in enumerate(later):
        end = next((j for j, h in enumerate(hashes) if m["end"] and (m["end"].startswith(h) or h.startswith(m["end"]))),
                   None) if m["end"] else None
        # the last milestone owns every later commit (its close-out commit follows the range its row records)
        stop = len(commits) - 1 if k == len(later) - 1 else (end if end is not None else i - 1)
        for j in range(i, stop + 1):
            out[j] = m["id"]
        i = stop + 1
    return out


def parse_commits(rev: str, milestones: list[dict] | None = None) -> list[dict]:
    raw = git("log", "--reverse", "--numstat", "--date=iso-strict",
              "--format=%x00%h%x1f%ad%x1f%s", rev)
    commits: list[dict] = []
    for block in raw.split("\0")[1:]:
        head, *lines = block.strip("\n").split("\n")
        h, date, subject = head.split("\x1f", 2)
        c = dict(hash=h, date=date, subject=subject, files=0, ins=0, dele=0,
                 src_ins=0, test_ins=0, doc_ins=0, other_ins=0)
        for line in lines:
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            a, d, path = parts
            a = int(a) if a.isdigit() else 0
            d = int(d) if d.isdigit() else 0
            c["files"] += 1
            c["ins"] += a
            c["dele"] += d
            if path.startswith("src/dlab/tests/"):
                c["test_ins"] += a
            elif path.startswith("src/"):
                c["src_ins"] += a
            elif path.endswith(".md"):
                c["doc_ins"] += a
            else:
                c["other_ins"] += a
        commits.append(c)

    # phase labels: commits before the governance commit are "pre"; an unlabelled
    # commit takes the phase of the next labelled one. Commits after the plan's last commit (the end of the first
    # milestone in docs/milestones/README.md) belong to their milestone; "Phase N" in their subject is ignored.
    in_milestone = _milestone_of(commits, milestones or [])
    started = False
    for i, c in enumerate(commits):
        if i in in_milestone:
            c["phase"], c["kind"] = in_milestone[i], ("wip" if c["subject"].startswith("WIP") else "milestone")
            continue
        m = re.search(r"Phase (\d+)", c["subject"])
        if not started and re.search(r"Phase 0\b", c["subject"]):
            started = True
        c["phase"] = "pre" if not started else (m.group(1) if m else None)
        c["kind"] = ("release" if re.match(r"Phase \d+:", c["subject"]) and started
                     else "wip" if c["subject"].startswith("WIP")
                     else "automation" if c["subject"].startswith("automation")
                     else "baseline" if c["phase"] == "pre" else "other")
    nxt = None
    for i in range(len(commits) - 1, -1, -1):
        c = commits[i]
        if i in in_milestone:          # a milestone never lends its id to the plan's unnumbered commits
            nxt = None
        elif c["phase"] is None:
            c["phase"] = nxt
        else:
            nxt = c["phase"]
    for c in commits:          # commits after the last numbered phase: the post-plan stage
        if c["phase"] is None:
            c["phase"] = "post"

    # size of the tree at every commit
    for c in commits:
        def count(pattern: str, *paths: str) -> int:
            try:
                out = git("grep", "-c", "-E", pattern, c["hash"], "--", *paths)
            except subprocess.CalledProcessError:
                return 0
            return sum(int(line.rsplit(":", 1)[1]) for line in out.splitlines() if ":" in line)
        c["test_funcs"] = count(r"^\s*(async )?def test_", "src/dlab/tests")
        c["src_loc"] = count("[^[:space:]]", "src/dlab/*.py", ":!src/dlab/tests")  # non-blank, as the KPI
        c["test_loc"] = count("[^[:space:]]", "src/dlab/tests/*.py")
    return commits


def file_history(rev: str, commits: list[dict]) -> dict[str, dict]:
    phase_of = {c["hash"]: c["phase"] for c in commits}
    raw = git("log", "--reverse", "--numstat", "--format=%x00%h", rev, "--", "src/dlab")
    hist: dict[str, dict] = {}
    for block in raw.split("\0")[1:]:
        h, *lines = block.strip("\n").split("\n")
        for line in lines:
            parts = line.split("\t")
            if len(parts) != 3:
                continue
            a, d, path = parts
            rec = hist.setdefault(path, dict(first=phase_of.get(h.strip()), commits=0, churn=0))
            rec["commits"] += 1
            rec["churn"] += (int(a) if a.isdigit() else 0) + (int(d) if d.isdigit() else 0)
    return hist


# ----------------------------------------------------------------------------- AST

BRANCH = (ast.If, ast.For, ast.While, ast.Try, ast.ExceptHandler, ast.With, ast.BoolOp,
          ast.IfExp, ast.comprehension, ast.AsyncFor, ast.Assert)


def subpkg(rel: pathlib.PurePosixPath) -> str:
    return rel.parts[0] if len(rel.parts) > 1 else rel.stem


def resolve_import(node: ast.AST, rel: pathlib.PurePosixPath) -> list[str]:
    """dlab subpackages imported by one import node (absolute or relative)."""
    found = []
    if isinstance(node, ast.Import):
        for a in node.names:
            p = a.name.split(".")
            if p[0] == "dlab" and len(p) > 1:
                found.append(p[1])
    elif isinstance(node, ast.ImportFrom):
        if node.level == 0:
            p = (node.module or "").split(".")
            if p[0] == "dlab":
                found += [p[1]] if len(p) > 1 else [a.name for a in node.names]
        else:
            base = list(rel.parts[:-1])
            base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
            full = base + ((node.module or "").split(".") if node.module else [])
            if full:
                found.append(full[0])
            else:
                found += [a.name for a in node.names]
    return found


def parse_modules(hist: dict[str, dict]) -> tuple[list[dict], dict]:
    modules, edges = [], collections.Counter()
    names = {p.name if p.is_dir() else p.stem for p in SRC.iterdir()}
    for path in sorted(SRC.rglob("*.py")):
        rel = pathlib.PurePosixPath(path.relative_to(SRC).as_posix())
        if rel.parts[0] == "tests":
            continue
        text = read(path)
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        sp = subpkg(rel)
        funcs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        classes = [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]
        public = None
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in n.targets):
                try:
                    public = [str(x) for x in ast.literal_eval(n.value)]
                except Exception:
                    public = None
        if public is None:
            public = [n.name for n in tree.body
                      if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")]
        deps = set()
        for n in ast.walk(tree):
            for d in resolve_import(n, rel):
                if d in names and d != sp:
                    deps.add(d)
        for d in deps:
            edges[(d, sp)] += 1
        doc = (ast.get_docstring(tree) or "").strip().splitlines()
        h = hist.get(f"src/dlab/{rel.as_posix()}", {})
        modules.append(dict(
            path=rel.as_posix(), pkg=sp,
            loc=sum(1 for line in text.splitlines() if line.strip()),
            funcs=len(funcs), classes=len(classes),
            cx=len(funcs) + sum(isinstance(n, BRANCH) for n in ast.walk(tree)),
            public=public[:40], n_public=len(public),
            doc=clip(doc[0], 160) if doc else "",
            errata=ids_in(text), deps=sorted(deps),
            first=h.get("first"), commits=h.get("commits", 0), churn=h.get("churn", 0)))
    return modules, edges


def parse_tests() -> list[dict]:
    groups: dict[str, dict] = {}
    for path in sorted(TESTS.rglob("*.py")):
        rel = path.relative_to(TESTS)
        key = rel.parts[0] if len(rel.parts) > 1 else "(top level)"
        text = read(path)
        g = groups.setdefault(key, dict(name=key, files=0, loc=0, tests=0, oracle=False))
        g["files"] += 1
        g["loc"] += sum(1 for line in text.splitlines() if line.strip())
        g["tests"] += len(re.findall(r"^\s*(?:async )?def test_", text, re.M))
        if "oracle" in key or "oracle" in path.name:
            g["oracle"] = g["oracle"] or "oracle" in key
    # top-level oracle helper modules (_p3_oracle.py …) reported as their own rows
    for path in sorted(TESTS.glob("*oracle*.py")):
        text = read(path)
        groups[path.stem] = dict(name=path.stem, files=1, tests=0, oracle=True,
                                 loc=sum(1 for line in text.splitlines() if line.strip()))
        groups["(top level)"]["files"] -= 1
        groups["(top level)"]["loc"] -= groups[path.stem]["loc"]
    return sorted(groups.values(), key=lambda g: -g["loc"])


# ----------------------------------------------------------------------------- governance docs

def table_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        if line.startswith("|") and not re.match(r"\|\s*-", line):
            rows.append([c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))])
    return rows


def parse_errata() -> dict:
    text = read(TREE / "specs" / "ERRATA.md")
    lines = text.split("\n")
    specs: dict[str, dict] = {}
    entries: list[dict] = []
    section = sub = None
    origin = "review"
    cur = None
    stated = re.search(r"(\d+) numbered entries", text)
    for line in lines:
        m = re.match(r"## ([A-Z]{2}) — (.+)", line)
        if m:
            section, origin, sub = m.group(1), "review", None
            specs[section] = dict(code=section, name=m.group(2).strip(), files=[], plan="",
                                  stale=0, flagged=0, verified=0)
            cur = None
            continue
        m = re.match(r"## Phase (\d+) additions", line)
        if m:
            section, origin, sub, cur = None, "P" + m.group(1), None, None
            continue
        if line.startswith("## "):
            section, sub, cur = None, None, None
            continue
        if line.startswith("### "):
            sub, cur = line[4:].strip(), None
            continue
        if section and line.startswith("Spec:"):
            specs[section]["files"] = re.findall(r"SPEC_[A-Za-z0-9_]+\.md", line)
            specs[section]["plan"] = line.split("Plan phase(s):")[-1].strip()
            continue
        m = re.match(r"\*\*([A-Z]{2})-(\d+)\*\* · (.+)", line)
        if m:
            bits = [b.strip() for b in m.group(3).split(" · ")]
            verdict = bits[0]
            sev = ""
            vm = re.match(r"ADDITIONAL \(([HML])\)", verdict)
            if vm:
                verdict, sev = "ADDITIONAL", vm.group(1)
            cur = dict(id=norm_id(m.group(1), m.group(2)), spec=m.group(1), verdict=verdict,
                       sev=sev, ref=clip(bits[1], 140) if len(bits) > 1 else "", origin=origin,
                       claim="", concern="", evidence="", correction="")
            entries.append(cur)
            continue
        m = re.match(r"- \*([^*:]+):\*\s*(.*)", line)
        if m and cur is not None:
            label = m.group(1).lower()
            key = ("claim" if "claim" in label else "correction" if "correction" in label
                   else "evidence" if "evidence" in label else "concern")
            cur[key] = clip((cur[key] + " " + m.group(2)).strip())
            continue
        if section and sub:
            if sub.startswith("Stale") and line.startswith("|") and not re.match(r"\|\s*(-|Claim in spec)", line):
                specs[section]["stale"] += 1
            elif sub.startswith("Reader-flagged") and line.startswith("- "):
                specs[section]["flagged"] += 1
            elif sub.startswith("Claims verified") and line.startswith("- "):
                specs[section]["verified"] += 1

    # headline table
    start = next(i for i, line in enumerate(lines) if line.startswith("## Headline errata"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## "))
    headline = {}
    for row in table_rows(lines[start:end])[1:]:
        if len(row) >= 4 and ERRATA_ID.search(row[0]):
            headline[ids_in(row[0])[0]] = dict(text=row[2].replace("**", ""), plan=row[3])
    for e in entries:
        hl = headline.get(e["id"])
        e["headline"] = bool(hl)
        if hl:
            e["hl_text"], e["hl_plan"] = hl["text"], hl["plan"]
    return dict(entries=entries, specs=specs, stated_total=int(stated.group(1)) if stated else None)


COMPONENT_REF = re.compile(r"\b([A-Z]{2})\.(C\d+[a-z]?(?:\s*/\s*C\d+[a-z]?)*)")
COMPONENT_RANGE = re.compile(r"\b([A-Z]{2})\.C(\d+)\s*[–-]\s*(?:\1\.)?C(\d+)\b")


def components_in(line: str) -> list[str]:
    """Catalog ids cited on a line: ``XX.Cnn``, ``XX.Cnn / Cmm`` and ranges ``XX.Cnn–XX.Cmm`` (M02 WP6)."""
    found = {f"{m.group(1)}.{c}" for m in COMPONENT_REF.finditer(line) for c in re.split(r"\s*/\s*", m.group(2))}
    for m in COMPONENT_RANGE.finditer(line):
        lo, hi, width = int(m.group(2)), int(m.group(3)), len(m.group(2))
        if lo < hi <= lo + 50:
            found.update(f"{m.group(1)}.C{n:0{width}d}" for n in range(lo, hi + 1))
    return sorted(found)


def parse_trace() -> list[dict]:
    rows, phase = [], None
    for line in read(TREE / "docs" / "TRACEABILITY.md").split("\n"):
        m = re.match(r"## (Baseline|Phase (\d+)|(M\d{2})\b)", line)
        if m:
            phase = "pre" if m.group(1) == "Baseline" else (m.group(2) or m.group(3))
            continue
        if line.startswith("## "):
            phase = None
        if not line.startswith("| TR-"):
            continue
        c = [x.strip() for x in re.split(r"(?<!\\)\|", line.strip().strip("|"))]
        if len(c) < 8:
            continue
        funcs = re.findall(r"`(dlab(?:\.[A-Za-z_][A-Za-z0-9_]*)+)`", c[3])
        rows.append(dict(id=c[0], phase=phase, source=clip(c[1], 220), errata=ids_in(c[2]),
                         funcs=funcs[:12], n_funcs=len(funcs), n_tests=c[4].count("::"),
                         output=clip(c[5].replace("`", ""), 120), tag=c[6],
                         status=re.split(r"[ —(,;]", c[7])[0], note=clip(c[7], 260),
                         pkgs=sorted({f.split(".")[1] for f in funcs if f.count(".") and f.split(".")[1] != "tests"
                                and ((SRC / f.split(".")[1]).is_dir() or (SRC / (f.split(".")[1] + ".py")).is_file())}),
                         components=components_in(line)))
    return rows


def parse_catalog() -> list[dict]:
    comps, cur = [], None
    for line in read(TREE / "specs" / "COMPONENT_CATALOG.md").split("\n"):
        m = re.match(r"### ([A-Z]{2})\.(C\d+[a-z]?) (.+)", line)
        if m:
            cur = dict(id=f"{m.group(1)}.{m.group(2)}", spec=m.group(1), title=clip(m.group(3), 140),
                       status="", kind="", priority="", path="", purpose="")
            comps.append(cur)
            continue
        if cur is None:
            continue
        if line.startswith("- **Status / kind:**"):
            bits = [b.strip().strip("`") for b in line.split(":**", 1)[1].split("·")]
            cur["status"], cur["kind"] = bits[0], bits[1] if len(bits) > 1 else ""
            cur["priority"] = bits[2].replace("spec priority:", "").strip() if len(bits) > 2 else ""
        elif line.startswith("- **Proposed path"):
            p = re.findall(r"`([^`]+)`", line)
            cur["path"] = p[0] if p else ""
        elif line.startswith("- **Purpose:**"):
            cur["purpose"] = clip(line.split(":**", 1)[1], 200)
    return comps


def parse_plan(commits: list[dict], milestones: list[dict] | None = None) -> list[dict]:
    text = read(TREE / "IMPLEMENTATION_PLAN.md").split("\n")
    start = next(i for i, line in enumerate(text) if line.startswith("## Phase tracker"))
    end = next(i for i in range(start + 1, len(text)) if text[i].startswith("## "))
    changelog = read(TREE / "CHANGELOG.md")
    sections = re.split(r"\n(?=## )", changelog)
    phases = []
    for row in table_rows(text[start:end])[1:]:
        if not row or not row[0].isdigit():
            continue
        status = row[2]
        passed = [int(x) for x in re.findall(r"(\d+) passed", status)]
        skipped = [int(x) for x in re.findall(r"(\d+) skipped", status)]
        ver = re.search(r"v(\d+\.\d+\.\d+)", status)
        com = re.search(r"\b([0-9a-f]{7})\b", status)
        date = re.search(r"(\d{4}-\d{2}-\d{2})", status)
        p = dict(id=row[0], scope=row[1], raw=status.replace("**", ""),
                 state=("complete" if "complete" in status else "not started"),
                 version=ver.group(1) if ver else None, commit=com.group(1) if com else None,
                 date=date.group(1) if date else None,
                 passed=passed[0] if passed else None, skipped=skipped[0] if skipped else None,
                 passed_floor=passed[1] if len(passed) > 1 else None)
        sec = next((s for s in sections if re.search(rf"plan Phase {row[0]}\b", s.split("\n")[0])), None)
        if sec:
            head = sec.split("\n")[0]
            if not p["version"]:
                v = re.search(r"v(\d+\.\d+\.\d+)", head)
                p["version"] = v.group(1) if v else None
            if p["passed"] is None:
                s = re.search(r"\*\*Suite:\*\* (\d+) passed", sec) or re.search(r"\*\*(\d+) tests", sec)
                p["passed"] = int(s.group(1)) if s else None
            rt = re.search(r"\((\d+(?:\.\d+)?) (s|min)\)", sec)
            p["suite_seconds"] = (float(rt.group(1)) * (60 if rt.group(2) == "min" else 1)) if rt else None
        mine = [c for c in commits if c["phase"] == row[0]]
        if not p["commit"]:
            rel = [c for c in mine if c["kind"] == "release"]
            p["commit"] = rel[-1]["hash"] if rel else None
        if p["state"] != "complete" and mine:
            p["state"] = "in progress"
        p["n_commits"] = len(mine)
        phases.append(p)
    post = [c for c in commits if c["phase"] == "post"]
    plan_closed = bool(milestones) and milestones[0]["state"] == "complete"
    if post:
        phases.append(dict(id="post", scope=("Plan close-out: summary and hand-off" if plan_closed
                                             else "After the plan: hand-off and follow-on milestones"),
                           raw="commits after the last numbered phase",
                           state="complete" if plan_closed else "in progress", version=None,
                           commit=None, date=post[-1]["date"][:10], passed=None, skipped=None,
                           passed_floor=None, n_commits=len(post)))
    for m in (milestones or [])[1:]:
        mine = [c for c in commits if c["phase"] == m["id"]]
        if not mine and m["state"] != "complete":
            continue
        phases.append(dict(id=m["id"], scope=f"Milestone {m['id']}: {m['scope']}", raw=f"branch {m['branch']}",
                           state=m["state"], version=m["version"], commit=(m["end"] or "")[:7] or None,
                           date=mine[-1]["date"][:10] if mine else None, passed=m["passed"], skipped=None,
                           passed_floor=m["passed_floor"], n_commits=len(mine)))
    pre = [c for c in commits if c["phase"] == "pre"]
    base = re.search(r"7 tests \((\d+) total\)", changelog)
    phases.insert(0, dict(id="pre", scope="Baseline library (original roadmap Phase 1 + measures)",
                          raw="pre-plan baseline", state="complete", version="0.1.0",
                          commit=pre[-1]["hash"] if pre else None,
                          date=pre[-1]["date"][:10] if pre else None,
                          passed=int(base.group(1)) if base else None, skipped=None,
                          passed_floor=None, n_commits=len(pre)))
    return phases


def parse_runbooks(stages: Mapping[str, str] | None = None) -> list[dict]:
    """Data-gated runbooks; the stage is the phase number in the file name, else ``curated.json`` runbook_stages."""
    out = []
    for path in sorted((TREE / "docs" / "runbooks").glob("*.md")):
        text = read(path)
        m = re.search(r"phase(\d+)", path.name)
        items = [re.sub(r"^\d+\.\s*", "", h) for h in re.findall(r"^## (.+)", text, re.M)]
        title = re.search(r"^# (.+)", text, re.M)
        out.append(dict(file=f"docs/runbooks/{path.name}",
                        phase=m.group(1) if m else (stages or {}).get(path.name),
                        title=title.group(1) if title else path.stem, items=[clip(i, 150) for i in items]))
    return out


def parse_automation() -> dict:
    state = TREE / "automation" / "STATE.md"
    if not state.exists():
        return {}
    text = read(state)
    status = re.search(r"STATUS:\s*(.+)", text)
    current = re.search(r"CURRENT:\s*(.+)", text)
    log = re.findall(r"^- (\d{4}-\d{2}-\d{2}(?: ~?\d{1,2}:\d{2}(?: [A-Z]+)?)?): (.+)", text, re.M)
    reports = {}
    for path in sorted((TREE / "automation" / "state").glob("*.json")):
        try:
            data = json.loads(read(path))
            reports[path.name] = len(data) if isinstance(data, (dict, list)) else 1
        except Exception:
            reports[path.name] = None
    return dict(status=status.group(1).strip() if status else "", current=current.group(1).strip() if current else "",
                log=[dict(when=w, what=clip(t, 220)) for w, t in log], reports=reports,
                contracts=sorted(p.name for p in (TREE / "automation" / "contracts").glob("*.md")))


# ----------------------------------------------------------------------------- assemble

def build(rev: str) -> dict:
    curated = json.loads(read(HERE / "curated.json"))
    chats = json.loads(read(HERE / "chat_corpus.json"))
    local_links = HERE / "chat_links.local.json"  # git-ignored, on the owner's machine only (decision O3)
    if local_links.exists():
        links = json.loads(read(local_links))
        for s in chats["sessions"]:
            if links.get(s["id"]):
                s["url"] = links[s["id"]]
    milestones = parse_milestones()
    commits = parse_commits(rev, milestones)
    hist = file_history(rev, commits)
    modules, edges = parse_modules(hist)
    tests = parse_tests()
    errata = parse_errata()
    trace = parse_trace()
    catalog = parse_catalog()
    phases = parse_plan(commits, milestones)
    order = [p["id"] for p in phases]

    layer_of = {pkg: layer["id"] for layer in curated["layers"] for pkg in layer["pkgs"]}
    last_layer = curated["layers"][-1]["id"]

    # errata ↔ code links
    cited = collections.defaultdict(set)
    for m in modules:
        for e in m["errata"]:
            cited[e].add(m["pkg"])
    traced = collections.defaultdict(set)
    trace_status = collections.defaultdict(set)
    for r in trace:
        for e in r["errata"]:
            traced[e].update(r["pkgs"])
            trace_status[e].add(r["status"])
    for e in errata["entries"]:
        e["pkgs"] = sorted(cited[e["id"]] | traced[e["id"]])
        e["in_code"] = bool(cited[e["id"]])
        e["in_trace"] = bool(trace_status[e["id"]])
        e["closed"] = e["in_code"] or bool(trace_status[e["id"]] & {"implemented", "partial"})

    # component status today: the best status among traceability rows citing the component
    rank = ["implemented", "partial", "planned", "owner-gated", "deferred", "moved"]
    seen = collections.defaultdict(set)
    for r in trace:
        for cid in r["components"]:
            seen[cid].add(r["status"])
    for c in catalog:
        c["now"] = next((k for k in rank if k in seen[c["id"]]), "no trace row")

    # packages
    pkgs: dict[str, dict] = {}
    for m in modules:
        p = pkgs.setdefault(m["pkg"], dict(id=m["pkg"], layer=layer_of.get(m["pkg"], last_layer), files=0,
                                           loc=0, cx=0, funcs=0, churn=0, commits=0, n_public=0,
                                           errata=set(), firsts=[], doc=""))
        p["files"] += 1
        for k in ("loc", "cx", "funcs", "churn", "n_public"):
            p[k] += m[k]
        p["commits"] = max(p["commits"], m["commits"])
        p["errata"].update(m["errata"])
        if m["first"] in order:
            p["firsts"].append(m["first"])
        if m["path"].endswith("__init__.py") or "/" not in m["path"]:
            p["doc"] = p["doc"] or m["doc"]
    state_of = {p["id"]: p["state"] for p in phases}
    for p in pkgs.values():
        p["first"] = min(p["firsts"], key=order.index) if p["firsts"] else None
        p["touched"] = sorted(set(p.pop("firsts")), key=order.index)
        p["errata"] = sorted(p["errata"] | {e["id"] for e in errata["entries"] if p["id"] in e["pkgs"]})
        rows = [r for r in trace if p["id"] in r["pkgs"]]
        p["trace"] = dict(collections.Counter(r["status"] for r in rows))
        p["tags"] = dict(collections.Counter(r["tag"] for r in rows))
        p["status"] = ("validated" if state_of.get(p["first"]) == "complete"
                       else "in progress" if state_of.get(p["first"]) == "in progress" else "spec only")
        p["formulas"] = curated["formulas"].get(p["id"], [])
        p["specs"] = sorted({e[:2] for e in p["errata"]})

    # specs
    cat_by = collections.Counter(c["spec"] for c in catalog)
    specs = []
    for code, s in errata["specs"].items():
        mine = [e for e in errata["entries"] if e["spec"] == code]
        s.update(components=cat_by.get(code, 0), errata=len(mine),
                 verdicts=dict(collections.Counter(e["verdict"] for e in mine)),
                 closed=sum(e["closed"] for e in mine),
                 lines=sum(len(read(TREE / "specs" / f).split("\n")) for f in s["files"]
                           if (TREE / "specs" / f).exists()),
                 plan_phases=sorted(set(re.findall(r"P(\d+)", s["plan"])), key=int),
                 chats=[c["id"] for c in chats["sessions"] if c["code"] == code])
        specs.append(s)
    for c in chats["sessions"]:
        s = errata["specs"].get(c["code"], {})
        c["plan_phases"] = s.get("plan_phases", [])
        c["errata"] = s.get("errata", 0)
        c["components"] = s.get("components", 0)

    # sankey: spec → verdict → package → validation tag
    links = collections.Counter()
    tag_of = collections.defaultdict(collections.Counter)
    for r in trace:
        for pk in r["pkgs"]:
            tag_of[pk][r["tag"]] += 1
    for e in errata["entries"]:
        links[("spec:" + e["spec"], "verdict:" + e["verdict"])] += 1
        targets = e["pkgs"] or ["(not yet in code)"]
        for pk in targets:
            links[("verdict:" + e["verdict"], "pkg:" + pk)] += 1 / len(targets)
            tags = tag_of.get(pk) or {"untraced": 1}
            tot = sum(tags.values())
            for tag, n in tags.items():
                links[("pkg:" + pk, "tag:" + tag)] += n / tot / len(targets)
    sankey = [dict(s=a, t=b, v=round(v, 3)) for (a, b), v in links.items()]

    head = commits[-1]
    version = re.search(r'__version__\s*=\s*"([^"]+)"', read(SRC / "_version.py"))
    src_files = [m for m in modules]
    audit = dict(
        commits=len(commits), head=head["hash"], head_subject=head["subject"],
        version=version.group(1) if version else None,
        spec_files=len(list((TREE / "specs").glob("SPEC_*.md"))), spec_registers=len(specs),
        components=len(catalog), errata=len(errata["entries"]), errata_stated=errata["stated_total"],
        errata_closed=sum(e["closed"] for e in errata["entries"]),
        errata_in_code=sum(e["in_code"] for e in errata["entries"]),
        trace_rows=len(trace), trace_status=dict(collections.Counter(r["status"] for r in trace)),
        trace_tags=dict(collections.Counter(r["tag"] for r in trace)),
        src_files=len(src_files), src_loc=sum(m["loc"] for m in modules),
        packages=sum(1 for k in pkgs if k not in ("__init__", "_version")), public_names=sum(m["n_public"] for m in modules),
        test_files=sum(t["files"] for t in tests), test_loc=sum(t["loc"] for t in tests),
        test_funcs=sum(t["tests"] for t in tests),
        suite_passed=next((p["passed"] for p in reversed(phases) if p["passed"]), None),
        chats=len(chats["sessions"]),
        figures=sum(1 for _ in (TREE / "docs" / "figures").rglob("*") if _.is_file()) if (TREE / "docs" / "figures").exists() else 0,
        notebooks=len(list((TREE / "notebooks").glob("*.py"))) if (TREE / "notebooks").exists() else 0,
        numpy=sorted(set(re.findall(r"numpy==(\d+\.\d+\.\d+)", read(TREE / "automation" / "STATE.md"))))
        if (TREE / "automation" / "STATE.md").exists() else [],
    )
    return dict(
        meta=dict(generated=dt.datetime.fromisoformat(head["date"]).astimezone(dt.timezone.utc)
                  .strftime("%Y-%m-%d %H:%M UTC"), rev=rev, commit=head["hash"], repo=REPO_NAME),
        audit=audit, commits=commits, phases=phases, layers=curated["layers"],
        packages=sorted(pkgs.values(), key=lambda p: (p["layer"], p["id"])),
        edges=[dict(s=a, t=b, w=w) for (a, b), w in sorted(edges.items())],
        modules=modules, tests=tests, errata=errata["entries"], specs=specs, trace=trace,
        catalog=catalog, sankey=sankey, chats=chats["sessions"], chat_note=chats.get("_note", ""),
        runbooks=parse_runbooks(curated.get("runbook_stages")), automation=parse_automation(),
        spotlights=curated["spotlights"], links=curated.get("links", {}), milestones=milestones)


def print_audit(story: dict) -> None:
    a = story["audit"]
    rows = [
        ("git", f"{a['commits']} commits, HEAD {a['head']} ({a['head_subject'][:48]})"),
        ("package version", a["version"]),
        ("specs", f"{a['spec_files']} SPEC files in {a['spec_registers']} errata registers"),
        ("COMPONENT_CATALOG", f"{a['components']} components"),
        ("ERRATA", f"{a['errata']} entries parsed (file states {a['errata_stated']}); "
                   f"{a['errata_in_code']} cited in src, {a['errata_closed']} wired (code or implemented trace row)"),
        ("TRACEABILITY", f"{a['trace_rows']} rows {a['trace_status']}"),
        ("src/dlab", f"{a['src_files']} files, {a['src_loc']:,} LOC, {a['packages']} packages, "
                     f"{a['public_names']:,} public names"),
        ("tests", f"{a['test_files']} files, {a['test_loc']:,} LOC, {a['test_funcs']:,} test functions; "
                  f"last recorded suite {a['suite_passed']:,} passed"),
        ("chat corpus", f"{a['chats']} sessions (chat_corpus.json)"),
    ]
    width = max(len(r[0]) for r in rows)
    print("\nDiscovery audit")
    for k, v in rows:
        print(f"  {k:<{width}}  {v}")
    print("  phases: " + "  ".join(f"{p['id']}:{p['passed'] or '-'}" for p in story["phases"]))
    problem = errata_mismatch(story)
    if problem:
        print(f"  ERROR: {problem}")


def errata_mismatch(story: dict) -> str | None:
    """A message when the parsed errata count differs from the count ERRATA.md states (BRIEF section 10)."""
    a = story["audit"]
    if a["errata_stated"] is None:
        return "specs/ERRATA.md does not state its entry count ('N numbered entries'); the parser cannot be checked"
    if a["errata_stated"] != a["errata"]:
        return f"specs/ERRATA.md states {a['errata_stated']} entries, the parser found {a['errata']}"
    return None


def run(rev: str | None = None, repo: pathlib.Path | None = None) -> dict:
    """Build the story. ``rev=None``: working tree and HEAD history. Otherwise the exported tree at ``rev``."""
    repo = find_repo(HERE) if repo is None else pathlib.Path(repo).resolve()
    use_tree(repo, repo)
    if rev is None:
        resolve_rev("HEAD")
        story = build("HEAD")
        story["meta"]["rev"] = "working tree"
    else:
        full = resolve_rev(rev)
        with exported_tree(full) as tree:
            use_tree(repo, tree)
            try:
                story = build(full)
            finally:
                use_tree(repo, repo)
        story["meta"]["rev"] = rev
    return story


def tool_commit() -> str | None:
    out = git("log", "-1", "--format=%h", "--", "tools/quant_story").strip()
    return out or None


def render_data_js(story: dict) -> str:
    payload = json.dumps(story, ensure_ascii=False, separators=(",", ":"), default=list)
    return "window.DLAB_STORY = " + payload + ";\n"


def render_standalone(data_js: str, root: str = "../../") -> str:
    """index.html with data.js and app.js inlined; ``root`` is the repository root relative to the output file."""
    html = read(HERE / "index.html")
    html = html.replace('<script src="data.js"></script>',
                        "<script>window.DLAB_ROOT = " + json.dumps(root) + ";</script>\n"
                        "<script>" + data_js.replace("</script", "<\\/script") + "</script>")
    return html.replace('<script src="app.js"></script>',
                        "<script>" + read(HERE / "app.js").replace("</script", "<\\/script") + "</script>")


def render_audit(story: dict) -> str:
    audit = dict(story["audit"], generated=story["meta"]["generated"], rev=story["meta"]["rev"],
                 data_commit=story["meta"]["commit"], tool_commit=tool_commit(),
                 phases=[{k: ph[k] for k in ("id", "state", "version", "commit", "passed", "passed_floor")}
                         for ph in story["phases"]])
    return json.dumps(audit, indent=1) + "\n"


def _rel_root(repo: pathlib.Path, target: pathlib.Path) -> str:
    """Repository root relative to the folder of an output file, with forward slashes and a trailing slash."""
    import os
    rel = os.path.relpath(repo.resolve(), pathlib.Path(target).resolve())
    return "" if rel == "." else rel.replace("\\", "/").rstrip("/") + "/"


def write(path: pathlib.Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {path.name} ({len(text.encode('utf-8')) / 1024:.0f} kB)")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--rev", default=None,
                    help="audit this commit from an exported tree (default: the working tree and HEAD history)")
    ap.add_argument("--repo", default=None, help="repository root (default: found from this script)")
    ap.add_argument("--check", action="store_true", help="print the audit and write nothing")
    ap.add_argument("--out", default=None, help="folder for data.js (default: beside this script)")
    ap.add_argument("--standalone", action="store_true", help="also write story_standalone.html beside data.js")
    ap.add_argument("--snapshot", metavar="DIR",
                    help="also write story_standalone.html and audit.json into DIR (a milestone folder)")
    args = ap.parse_args(argv)
    try:
        story = run(args.rev, pathlib.Path(args.repo) if args.repo else None)
    except StoryError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.code
    print_audit(story)
    problem = errata_mismatch(story)
    if problem:
        print(f"error: {problem}; nothing written", file=sys.stderr)
        return 2
    if args.check:
        return 0
    out = pathlib.Path(args.out) if args.out else HERE
    data_js = render_data_js(story)
    write(out / "data.js", data_js)
    if args.standalone or args.snapshot:
        repo = REPO
        if args.standalone:
            write(out / "story_standalone.html", render_standalone(data_js, _rel_root(repo, out)))
        if args.snapshot:
            snap = pathlib.Path(args.snapshot)
            write(snap / "story_standalone.html", render_standalone(data_js, _rel_root(repo, snap)))
            write(pathlib.Path(args.snapshot) / "audit.json", render_audit(story))
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.exit(main())
