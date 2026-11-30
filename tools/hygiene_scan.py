"""Leak scan for committed and generated files (M02, gap G15).

    python tools/hygiene_scan.py            # scan every tracked file; exit 1 on a finding
    python tools/hygiene_scan.py --local    # also look for this machine's user and git identity
    python tools/hygiene_scan.py PATH ...   # scan the given files instead (e.g. a generated story)

Standard library only. The repository rule (AGENTS.md, automation/README.md, project summary D.4)
is: no user names, e-mail addresses or absolute local paths in committed files. This scanner
enforces the machine-independent part of that rule inside the test suite
(src/dlab/tests/infra/test_hygiene_scan.py):

* ``drive-path``    an absolute Windows path: an uppercase drive letter, a colon, a slash, a word;
* ``home-path``     a Unix or macOS home folder (``/home/<name>``, ``/Users/<name>``) or a
                    Windows ``Users`` folder between backslashes;
* ``appdata``       the Windows per-user ``AppData`` folder;
* ``site-packages`` an installed-package path;
* ``email``         anything shaped like an e-mail address;
* ``chat-link``     a link to a private research chat (owner decision O3).

``--local`` adds ``identity``: the words of the git ``user.name`` / ``user.email`` and the OS user
name of the machine running the scan. It is not part of the suite, so the suite result does not
depend on the machine.

Notebooks are scanned on their decoded JSON strings (cell sources, text outputs, metadata);
embedded images are skipped. Files that are not UTF-8 text are skipped.

Pre-existing findings are listed in ``ALLOW`` with a reason. Anything not listed fails.
"""
from __future__ import annotations

import argparse
import fnmatch
import getpass
import json
import pathlib
import re
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]

PATTERNS: dict[str, re.Pattern[str]] = {
    "drive-path": re.compile(r"(?<![A-Za-z0-9])[A-Z]:[\\/]{1,2}[A-Za-z]"),
    "home-path": re.compile(r"/home/[a-z][a-z0-9_-]+|/Users/[A-Za-z][A-Za-z0-9_.-]+|\\{1,2}Users\\{1,2}"),
    "appdata": re.compile(r"\bAppData\b"),
    "site-packages": re.compile(r"\bsite-packages\b"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}"),
    "chat-link": re.compile(r"claude\.ai/chat/"),
}

# (path glob, kind or "*", substring that must appear in the matched line, reason)
ALLOW: tuple[tuple[str, str, str, str], ...] = (
    ("docs/contracts/phase6_contract.md", "drive-path", "ProgramData\\anaconda3",
     "pre-existing (M01): a shared system interpreter path, no user name"),
    ("docs/runbooks/phase6_data_gated.md", "drive-path", "ProgramData\\anaconda3",
     "pre-existing (M01): a shared system interpreter path, no user name"),
    ("automation/README.md", "email", "noreply@anthropic.com", "commit-trailer address, not a person"),
    ("automation/scratch/p7_design/surface_calib/probe4b_heston_se.py", "email", "sol.jac.T@sol.jac",
     "matrix product, not an e-mail address"),
    ("src/dlab/tests/infra/test_repo_hygiene.py", "email", "@pytest.mark", "decorator text, not an e-mail address"),
    ("specs/*", "identity", "", "pre-existing (M01): specs are immutable (owner decision D8)"),
    ("automation/scratch/p7_design/errata_2cc.md", "identity", "", "pre-existing (M01) research scratch note"),
    # Documents that describe the scan necessarily name what it looks for.
    ("docs/milestones/M02_visualization/PLAN.md", "*", "", "the approved M02 plan describes the scan and its findings"),
    ("tools/hygiene_scan.py", "*", "", "the scanner's own patterns and documentation"),
    ("src/dlab/tests/infra/test_hygiene_scan.py", "*", "", "planted leaks in the scanner's tests"),
)

BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".gz", ".ico", ".woff", ".woff2"}


def _git(*args: str) -> str:
    out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, check=True)
    return out.stdout.decode("utf-8", errors="replace")


def tracked_files() -> list[str]:
    return [p for p in _git("ls-files", "-z").split("\0") if p]


def identity_words() -> set[str]:
    """Words (4+ letters, lower case) of the local git identity and OS user name, plus e-mail domains."""
    raw = []
    for key in ("user.name", "user.email"):
        try:
            raw.append(_git("config", "--get", key))
        except (subprocess.CalledProcessError, OSError):
            pass
    try:
        raw.append(getpass.getuser())
    except Exception:  # noqa: BLE001 - no user name available is fine
        pass
    words: set[str] = set()
    for text in raw:
        local = text.split("@")[0]
        parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", local)  # split CamelCase and separators
        words.update(w.lower() for w in parts + re.split(r"[^A-Za-z]+", local) if len(w) >= 4)
        words.update(re.findall(r"@([a-z0-9.-]+\.[a-z]{2,})", text.lower()))
    return words


def _notebook_lines(text: str) -> list[str]:
    out: list[str] = []

    def walk(obj):
        if isinstance(obj, dict):
            for k, v in obj.items():
                if not k.startswith("image/"):
                    walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, str):
            out.append(obj)

    walk(json.loads(text))
    return "\n".join(out).splitlines()


def scan_text(text: str, rel: str, *, identity: set[str] | None = None) -> list[tuple[str, int, str, str]]:
    """Findings ``(path, line, kind, line text)`` in one file's text, before the allow-list."""
    lines = _notebook_lines(text) if rel.endswith(".ipynb") else text.splitlines()
    ident = (re.compile(r"(?i)(?<![A-Za-z])(" + "|".join(map(re.escape, sorted(identity))) + r")(?![A-Za-z])")
             if identity else None)
    found = []
    for i, line in enumerate(lines, 1):
        for kind, pat in PATTERNS.items():
            if pat.search(line):
                found.append((rel, i, kind, line.strip()[:200]))
        if ident is not None and ident.search(line):
            found.append((rel, i, "identity", line.strip()[:200]))
    return found


def allowed(finding: tuple[str, int, str, str]) -> bool:
    rel, _, kind, line = finding
    return any(fnmatch.fnmatch(rel, glob) and k in ("*", kind) and sub in line for glob, k, sub, _ in ALLOW)


def scan(paths: list[pathlib.Path] | None = None, *, local: bool = False) -> list[tuple[str, int, str, str]]:
    """Findings not covered by ``ALLOW``, over ``paths`` or every tracked file."""
    identity = identity_words() if local else None
    if paths is None:
        targets = [(REPO / rel, rel) for rel in tracked_files()]
    else:
        targets = []
        for p in paths:
            p = pathlib.Path(p).resolve()
            try:
                rel = p.relative_to(REPO).as_posix()
            except ValueError:
                rel = p.name
            targets.append((p, rel))
    findings = []
    for path, rel in targets:
        if path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data[:8192]:
            continue
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        findings += [f for f in scan_text(text, rel, identity=identity) if not allowed(f)]
    return findings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="*", help="files to scan instead of every tracked file")
    ap.add_argument("--local", action="store_true", help="also flag this machine's user and git identity")
    args = ap.parse_args(argv)
    findings = scan([pathlib.Path(p) for p in args.paths] or None, local=args.local)
    if findings:
        print(f"HYGIENE: {len(findings)} finding(s)")
        for rel, line, kind, text in findings:
            print(f"  {rel}:{line} [{kind}] {text}")
        return 1
    print("HYGIENE: OK")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main())
