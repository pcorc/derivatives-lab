"""The library map: a plain-language page of how dlab fits together (M03 WP3b, owner request 2026-12-01).

Every part of the library is a box, arranged left to right in the order data moves (foundations, pricing,
fitting to the market, risk and P&L, forecasting and statistics, portfolio and research). The arrows are the real
code dependencies: an arrow from A to B means B uses A. Clicking a box shows what it does in everyday words, what
goes in and what comes out, what it draws on and what it feeds, and pictures of its dashboard charts.

Computed from the code: the boxes (the packages of ``src/dlab`` plus ``dlab.measures``), the arrows (imports) and
the charts (the dashboard panels whose builder uses the package, most specific first). Written by hand:
``packages.json`` (the words). Nothing on the page is about tests, traceability or project history.

Usage::

    python tools/library_map/build_library_map.py            # -> build/library_map/index.html + img/*.png
    python tools/library_map/build_library_map.py --no-images

Needs the ``[notebook]`` extra (matplotlib) for the chart pictures. Output is generated and git-ignored.
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
SRC = REPO / "src" / "dlab"
MAX_CHARTS = 6
SKIP = {"viz", "tests", "_util", "_version", "api"}
EVERYWHERE = {"core", "data"}


def parts() -> list[str]:
    pk = [d.name for d in SRC.iterdir() if d.is_dir() and (d / "__init__.py").is_file()
          and not d.name.startswith("_") and d.name not in SKIP]
    return sorted(pk + ["measures"])


def _uses(path: pathlib.Path, known: set[str]) -> set[str]:
    """Parts of dlab that a source file imports (absolute or relative imports, also inside functions)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    rel = path.resolve().relative_to(SRC.resolve().parent).with_suffix("").parts  # ('dlab', 'pkg', ..., 'mod')
    pkg = list(rel[:-1]) if path.name != "__init__.py" else list(rel[:-1])
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = pkg[: len(pkg) - (node.level - 1)] if node.level > 1 else pkg
                mod = ".".join(base + ([node.module] if node.module else []))
                mods = [mod] if node.module else [mod + "." + a.name for a in node.names]
            else:
                mods = [node.module or ""]
                if node.module == "dlab":
                    mods = ["dlab." + a.name for a in node.names]
        else:
            continue
        for m in mods:
            bits = m.split(".")
            if len(bits) > 1 and bits[0] == "dlab" and bits[1] in known:
                found.add(bits[1])
    return found


def dependencies(names: list[str]) -> dict[str, list[str]]:
    """part -> the parts it uses (imports)."""
    known = set(names)
    out = {}
    for n in names:
        files = [SRC / "measures.py"] if n == "measures" else list((SRC / n).rglob("*.py"))
        used: set[str] = set()
        for f in files:
            used |= _uses(f, known)
        out[n] = sorted(used - {n})
    return out


def charts(names: list[str]) -> tuple[dict[str, list[str]], dict[str, dict]]:
    """part -> dashboard panel ids that show it (most specific first); panel id -> title and tab."""
    sys.path.insert(0, str(REPO / "src"))
    from dlab.viz import dashboard as D
    known = set(names)
    tabs = dict(D.TABS)
    meta, used_by_panel = {}, {}
    for i, p in enumerate(D.PANELS):
        used_by_panel[p.id] = (i, _uses(pathlib.Path(inspect.getsourcefile(D._resolve(p.builder))), known))
        meta[p.id] = {"title": p.title, "tab": tabs[p.tab].split(". ", 1)[-1].split(" (")[0]}
    out = {}
    for n in names:
        if n in EVERYWHERE:
            out[n] = []
            continue
        cands = [(len(u - EVERYWHERE), i, pid) for pid, (i, u) in used_by_panel.items() if n in u]
        out[n] = [pid for _, _, pid in sorted(cands)[:MAX_CHARTS]]
    return out, meta


def render_images(panel_ids: set[str], img_dir: pathlib.Path) -> list[str]:
    from dlab._util.compat import require_extra
    require_extra("matplotlib").use("Agg")
    plt = require_extra("matplotlib.pyplot")
    from dlab.viz import dashboard as D
    img_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for pid in sorted(panel_ids):
        try:
            fig = D.render(pid)
            fig.savefig(img_dir / f"{pid}.png", format="png", dpi=72, bbox_inches="tight", metadata={"Software": None})
            plt.close(fig)
        except Exception as exc:  # noqa: BLE001 - reported, and the chart is left off the page
            failed.append(f"{pid}: {type(exc).__name__}: {exc}")
    return failed


def build(out: pathlib.Path, images: bool = True) -> dict:
    words = json.loads((HERE / "packages.json").read_text(encoding="utf-8"))
    names = parts()
    missing = sorted(set(names) - set(words["packages"]))
    extra = sorted(set(words["packages"]) - set(names))
    if missing or extra:
        raise ValueError(f"packages.json out of date: missing {missing}, unknown {extra}")
    deps = dependencies(names)
    shown, meta = charts(names)
    failed = render_images({p for v in shown.values() for p in v}, out / "img") if images else []
    bad = {f.split(":")[0] for f in failed}
    shown = {k: [p for p in v if p not in bad] for k, v in shown.items()}
    used_by = {n: sorted(m for m in names if n in deps[m]) for n in names}
    data = {"columns": words["columns"],
            "parts": {n: {**words["packages"][n], "uses": deps[n], "used_by": used_by[n], "charts": shown[n]}
                      for n in names},
            "charts": {p: meta[p] for v in shown.values() for p in v},
            "n_panels": len(meta)}
    page = PAGE.replace("/*DATA*/", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8", newline="\n")
    return {"parts": len(names), "charts": len(data["charts"]), "failed": failed}


PAGE = r"""<title>dlab Library Map</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@400&display=swap">
<style>
/* Layout: a left-to-right flow of six columns (data moves left to right), arrows drawn over it, and a detail card below. */
:root {
  --bg: #f6f7f9; --panel: #ffffff; --ink: #18202b; --mute: #5d6878; --line: #d8dde5;
  --up: #1f7a8c; --down: #c46a1c; --sel: #18202b; --soft: #eef1f5;
  --display: "Space Grotesk", "Segoe UI", system-ui, sans-serif;
  --body: "Inter", "Segoe UI", system-ui, sans-serif;
  --mono: "JetBrains Mono", ui-monospace, Consolas, monospace;
}
@media (prefers-color-scheme: dark) { :root:not([data-theme="light"]) {
  --bg: #11151b; --panel: #18202a; --ink: #e7ebf1; --mute: #98a3b3; --line: #2a3442;
  --up: #49b6c9; --down: #e39a52; --sel: #e7ebf1; --soft: #1e2833; color-scheme: dark; } }
:root[data-theme="dark"] {
  --bg: #11151b; --panel: #18202a; --ink: #e7ebf1; --mute: #98a3b3; --line: #2a3442;
  --up: #49b6c9; --down: #e39a52; --sel: #e7ebf1; --soft: #1e2833; color-scheme: dark; }
body { background: var(--bg); color: var(--ink); font: 15px/1.55 var(--body); }
.wrap { max-width: 1240px; margin: 0 auto; padding-block: 28px 56px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px)); }
h1, h2, h3 { font-family: var(--display); text-wrap: balance; margin: 0; }
h1 { font-size: clamp(1.7rem, 3.2vw, 2.4rem); letter-spacing: -0.01em; }
.lede { color: var(--mute); max-width: 68ch; margin: 8px 0 0; }
.legend { display: flex; flex-wrap: wrap; gap: 18px; margin: 18px 0 10px; color: var(--mute); font-size: 13px; }
.legend span { display: inline-flex; align-items: center; gap: 8px; }
.legend i { width: 26px; height: 3px; border-radius: 2px; display: inline-block; }
.map { position: relative; overflow-x: auto; }
.cols { position: relative; display: grid; grid-template-columns: repeat(6, minmax(150px, 1fr)); gap: 26px; min-width: 980px; padding: 6px 2px 10px; z-index: 1; }
.col h2 { font-size: 14px; text-transform: uppercase; letter-spacing: 0.06em; }
.col p { color: var(--mute); font-size: 12.5px; margin: 2px 0 12px; min-height: 2.6em; }
.node { display: block; width: 100%; text-align: left; margin: 0 0 10px; padding: 9px 11px; border-radius: 8px;
  border: 1px solid var(--line); background: var(--panel); color: var(--ink); cursor: pointer; font: inherit; transition: border-color .15s, opacity .15s, box-shadow .15s; }
.node b { display: block; font-weight: 600; font-size: 13.5px; line-height: 1.3; }
.node code { font: 11.5px var(--mono); color: var(--mute); }
.node:hover { border-color: var(--mute); }
.node:focus-visible { outline: 2px solid var(--up); outline-offset: 2px; }
.node.sel { border-color: var(--sel); box-shadow: 0 0 0 2px var(--sel) inset; }
.node.up { border-color: var(--up); box-shadow: inset 3px 0 0 var(--up); }
.node.down { border-color: var(--down); box-shadow: inset 3px 0 0 var(--down); }
.map.focus .node:not(.sel):not(.up):not(.down) { opacity: .38; }
svg.edges { position: absolute; inset: 0; pointer-events: none; z-index: 0; overflow: visible; }
svg.edges path { fill: none; stroke: var(--line); stroke-width: 1.1; }
svg.edges path.up { stroke: var(--up); stroke-width: 2.2; }
svg.edges path.down { stroke: var(--down); stroke-width: 2.2; }
.map.focus svg.edges path:not(.up):not(.down) { opacity: .25; }
.detail { margin-top: 22px; background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: 22px; }
.detail .head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 6px 14px; }
.detail h3 { font-size: 1.5rem; }
.detail .head code { font: 13px var(--mono); color: var(--mute); }
.detail .does { font-size: 16px; max-width: 72ch; margin: 10px 0 16px; }
.facts { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }
.fact { background: var(--soft); border-radius: 8px; padding: 12px 14px; min-width: 0; }
.fact h4 { margin: 0 0 4px; font: 600 12px var(--body); text-transform: uppercase; letter-spacing: .06em; color: var(--mute); }
.fact p { margin: 0; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.chip { border: 1px solid currentColor; background: transparent; border-radius: 999px; padding: 2px 10px; font: 13px var(--body); cursor: pointer; }
.chip.up { color: var(--up); } .chip.down { color: var(--down); }
.none { color: var(--mute); font-size: 13.5px; }
.charts h4 { margin: 20px 0 10px; font: 600 12px var(--body); text-transform: uppercase; letter-spacing: .06em; color: var(--mute); }
.grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 14px; }
.card { border: 1px solid var(--line); border-radius: 8px; overflow: hidden; background: #fff; cursor: zoom-in; padding: 0; text-align: left; font: inherit; color: #18202b; }
.card img { display: block; width: 100%; height: 170px; object-fit: contain; background: #fff; }
.card span { display: block; padding: 8px 10px; font-size: 13px; border-top: 1px solid #e3e7ee; background: #fafbfc; }
.card small { display: block; color: #5d6878; font-size: 11.5px; }
dialog { border: none; border-radius: 12px; padding: 0; max-width: min(1100px, 94vw); background: #fff; }
dialog::backdrop { background: rgba(10, 14, 20, .7); }
dialog img { display: block; max-width: 100%; max-height: 80vh; }
dialog p { margin: 0; padding: 10px 14px; color: #18202b; font-size: 14px; display: flex; justify-content: space-between; gap: 12px; }
dialog button { font: inherit; border: 1px solid #c9d0da; background: #fff; border-radius: 6px; padding: 2px 10px; cursor: pointer; }
footer { margin-top: 28px; color: var(--mute); font-size: 13px; max-width: 80ch; }
@media (max-width: 760px) { .facts { grid-template-columns: 1fr; } }
@media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>

<div class="wrap">
  <h1>How dlab fits together</h1>
  <p class="lede">dlab is a toolkit for pricing options, measuring their risk and testing the models behind them. Data moves from left to right: market inputs are priced, models are fitted to what the market shows, the results feed risk and P&amp;L, and forecasting and research build on top. Click any box to see what it does.</p>
  <div class="legend" aria-hidden="true">
    <span><i style="background:var(--up)"></i>draws on (inputs it uses)</span>
    <span><i style="background:var(--down)"></i>feeds (parts that use it)</span>
  </div>
  <div class="map" id="map">
    <svg class="edges" id="edges"></svg>
    <div class="cols" id="cols"></div>
  </div>
  <section class="detail" id="detail" aria-live="polite"></section>
  <footer id="foot"></footer>
</div>
<dialog id="zoom"><img id="zimg" alt=""><p><span id="zcap"></span><button id="zclose" type="button">Close</button></p></dialog>

<script>
const D = /*DATA*/;
const cols = document.getElementById("cols"), svg = document.getElementById("edges"), map = document.getElementById("map");
const detail = document.getElementById("detail");
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
const label = (n) => (n === "measures" ? "dlab.measures" : "dlab." + n);
const nodes = {};
for (const c of D.columns) {
  const col = document.createElement("div");
  col.className = "col";
  col.innerHTML = `<h2>${esc(c.title)}</h2><p>${esc(c.blurb)}</p>`;
  for (const [n, p] of Object.entries(D.parts).filter(([, p]) => p.column === c.id)) {
    const b = document.createElement("button");
    b.className = "node"; b.type = "button"; b.id = "n-" + n;
    b.innerHTML = `<b>${esc(p.name)}</b><code>${esc(label(n))}</code>`;
    b.addEventListener("click", () => { location.hash = n; });
    col.appendChild(b); nodes[n] = b;
  }
  cols.appendChild(col);
}
const order = Object.fromEntries(D.columns.map((c, i) => [c.id, i]));
function drawEdges(sel) {
  const box = map.getBoundingClientRect(), sx = map.scrollLeft;
  svg.setAttribute("width", cols.scrollWidth); svg.setAttribute("height", cols.scrollHeight);
  const parts = [];
  for (const [b, p] of Object.entries(D.parts)) for (const a of p.uses) {
    const ra = nodes[a].getBoundingClientRect(), rb = nodes[b].getBoundingClientRect();
    const ax = ra.right - box.left + sx, ay = ra.top + ra.height / 2 - box.top;
    const bx = rb.left - box.left + sx, by = rb.top + rb.height / 2 - box.top;
    let d;
    if (order[D.parts[a].column] < order[D.parts[b].column]) {
      const k = Math.max(30, (bx - ax) * 0.45);
      d = `M${ax},${ay} C${ax + k},${ay} ${bx - k},${by} ${bx},${by}`;
    } else {  // same column or flowing back: a loop on the left side
      const lx = Math.min(ra.left, rb.left) - box.left + sx, k = 26;
      d = `M${lx},${ay} C${lx - k},${ay} ${lx - k},${by} ${lx},${by}`;
    }
    const cls = sel && b === sel ? "up" : sel && a === sel ? "down" : "";
    parts.push(`<path d="${d}" class="${cls}"/>`);
  }
  // highlighted paths last, so they draw on top
  parts.sort((x, y) => (x.includes('class=""') ? 0 : 1) - (y.includes('class=""') ? 0 : 1));
  svg.innerHTML = parts.join("");
}
function chips(list, cls) {
  if (!list.length) return `<span class="none">nothing</span>`;
  return `<div class="chips">${list.map((n) => `<button class="chip ${cls}" type="button" data-n="${n}">${esc(D.parts[n].name)}</button>`).join("")}</div>`;
}
function show(n) {
  if (!D.parts[n]) n = "calibration";
  const p = D.parts[n];
  for (const [m, b] of Object.entries(nodes)) {
    b.classList.toggle("sel", m === n);
    b.classList.toggle("up", p.uses.includes(m));
    b.classList.toggle("down", p.used_by.includes(m));
    b.setAttribute("aria-pressed", m === n ? "true" : "false");
  }
  map.classList.add("focus");
  drawEdges(n);
  const charts = p.charts.length
    ? `<div class="grid">${p.charts.map((c) => `<button class="card" type="button" data-c="${c}"><img loading="lazy" src="img/${c}.png" alt="${esc(D.charts[c].title)}"><span>${esc(D.charts[c].title)}<small>Dashboard tab: ${esc(D.charts[c].tab)}</small></span></button>`).join("")}</div>`
    : `<p class="none">Every other part is built on this one, so its work shows up inside all ${D.n_panels} dashboard charts rather than in charts of its own.</p>`;
  detail.innerHTML = `
    <div class="head"><h3>${esc(p.name)}</h3><code>${esc(label(n))}</code></div>
    <p class="does">${esc(p.does)}</p>
    <div class="facts">
      <div class="fact"><h4>You give it</h4><p>${esc(p.in)}</p></div>
      <div class="fact"><h4>You get back</h4><p>${esc(p.out)}</p></div>
      <div class="fact"><h4>A question it answers</h4><p>${esc(p.question)}</p></div>
      <div class="fact"><h4 style="color:var(--up)">Draws on</h4>${chips(p.uses, "up")}</div>
      <div class="fact"><h4 style="color:var(--down)">Feeds</h4>${chips(p.used_by, "down")}</div>
    </div>
    <div class="charts"><h4>What it looks like</h4>${charts}</div>`;
  detail.querySelectorAll(".chip").forEach((c) => c.addEventListener("click", () => { location.hash = c.dataset.n; }));
  detail.querySelectorAll(".card").forEach((c) => c.addEventListener("click", () => zoom(c.dataset.c)));
}
const dlg = document.getElementById("zoom");
function zoom(c) {
  document.getElementById("zimg").src = `img/${c}.png`;
  document.getElementById("zimg").alt = D.charts[c].title;
  document.getElementById("zcap").textContent = `${D.charts[c].title} (dashboard tab: ${D.charts[c].tab})`;
  if (dlg.showModal) dlg.showModal();
}
document.getElementById("zclose").addEventListener("click", () => dlg.close());
dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
const route = () => show(location.hash.slice(1) || "calibration");
window.addEventListener("hashchange", route);
window.addEventListener("resize", () => drawEdges(location.hash.slice(1) || "calibration"));
map.addEventListener("scroll", () => drawEdges(location.hash.slice(1) || "calibration"));
document.getElementById("foot").textContent =
  `The boxes and arrows are read from the code itself: an arrow from one box to another means the second uses the first. ` +
  `Charts come from the live dashboard (${D.n_panels} charts in all, notebooks/dlab_dashboard.ipynb), drawn here at their default settings with example data.`;
route();
if (document.fonts && document.fonts.ready) document.fonts.ready.then(route);
</script>
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(REPO / "build" / "library_map"))
    ap.add_argument("--no-images", action="store_true", help="skip drawing the chart pictures")
    args = ap.parse_args(argv)
    try:
        info = build(pathlib.Path(args.out), images=not args.no_images)
    except (ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    for f in info["failed"]:
        print(f"chart left off: {f}", file=sys.stderr)
    print(f"library map: {info['parts']} parts, {info['charts']} charts -> {args.out}")
    return 1 if info["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
