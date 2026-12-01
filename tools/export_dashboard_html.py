"""Static HTML export of the dashboard (M03; project summary D.5 item 3, optional).

Renders every panel of the registry ``dlab.viz.dashboard`` at its default parameters and writes one
self-contained HTML page: tabs as sections, each panel as an embedded PNG with its title, measure
label and source builder. No widgets, no network: the page opens from disk anywhere.

The output is generated, never committed (``build/`` is git-ignored). Panels that fail to render are
listed on the page and make the command exit with status 1, so a broken panel is never silent.

Usage::

    python tools/export_dashboard_html.py                  # all panels -> build/dashboard/index.html
    python tools/export_dashboard_html.py --out DIR        # another folder
    python tools/export_dashboard_html.py --panels a,b     # a subset (used by the tests)

Needs the ``[notebook]`` extra (matplotlib). Sources: docs/milestones/M03_visualization-complete/PLAN.md.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import pathlib
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]

_CSS = """
:root { --bg: #ffffff; --fg: #1d2230; --mute: #5b6475; --line: #d9dde5; --bad: #b3261e; }
@media (prefers-color-scheme: dark) { :root { --bg: #14171f; --fg: #e6e8ee; --mute: #9aa3b5; --line: #2c3342; --bad: #f2b8b5; } }
body { margin: 0 auto; max-width: 1200px; padding: 16px; background: var(--bg); color: var(--fg);
       font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
nav a { margin-right: 12px; color: inherit; }
section { border-top: 1px solid var(--line); margin-top: 24px; padding-top: 8px; }
figure { margin: 16px 0 28px; }
figure img { max-width: 100%; height: auto; background: #fff; border: 1px solid var(--line); }
figcaption, .mute { color: var(--mute); font-size: 13px; }
.bad { color: var(--bad); }
"""


def _render_png(panel_id: str) -> tuple[bytes, str, float]:
    from dlab._util.compat import require_extra
    from dlab.viz import dashboard as D
    plt = require_extra("matplotlib.pyplot")
    t0 = time.perf_counter()
    fig = D.render(panel_id)
    seconds = time.perf_counter() - t0
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=90, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    return buf.getvalue(), D.measure_text(D.build_data(panel_id)), seconds


def build_page(panel_ids: list[str] | None = None) -> tuple[str, list[tuple[str, str]]]:
    """The HTML page and the list of (panel id, error) for panels that failed to render."""
    from dlab._util.compat import require_extra
    from dlab.viz import dashboard as D
    require_extra("matplotlib").use("Agg")
    from dlab._version import __version__
    chosen = set(panel_ids) if panel_ids else None
    if chosen is not None:
        unknown = sorted(chosen - {p.id for p in D.PANELS})
        if unknown:
            raise ValueError(f"unknown panel id(s): {unknown}")
    failures: list[tuple[str, str]] = []
    sections, nav = [], []
    for tab, label in D.TABS:
        items = [p for p in D.panels(tab) if chosen is None or p.id in chosen]
        if not items:
            continue
        nav.append(f'<a href="#{tab}">{html.escape(label)}</a>')
        figs = []
        for p in items:
            try:
                png, measure, seconds = _render_png(p.id)
            except Exception as exc:  # noqa: BLE001 - every failure is reported on the page and in the exit code
                failures.append((p.id, f"{type(exc).__name__}: {exc}"))
                figs.append(f'<figure id="{p.id}"><p class="bad">{html.escape(p.title)}: failed to render '
                            f'({html.escape(type(exc).__name__)}: {html.escape(str(exc))})</p></figure>')
                continue
            src = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            figs.append(f'<figure id="{p.id}"><img alt="{html.escape(p.title)}" src="{src}">'
                        f'<figcaption><b>{html.escape(p.title)}</b> · panel <code>{p.id}</code> · '
                        f'measure {html.escape(measure)} · built in {seconds:.2f} s</figcaption></figure>')
        sections.append(f'<section id="{tab}"><h2>{html.escape(label)}</h2>{"".join(figs)}</section>')
    page = (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        f"<title>dlab dashboard export</title><style>{_CSS}</style></head><body>"
        f"<h1>dlab dashboard, static export</h1><p class=\"mute\">dlab {html.escape(__version__)} · every panel at "
        "its default parameters · synthetic or paper-parameter data, not a market view · the live version is "
        "<code>notebooks/dlab_dashboard.ipynb</code></p>"
        + (f'<p class="bad">{len(failures)} panel(s) failed to render.</p>' if failures else "")
        + f"<nav>{''.join(nav)}</nav>{''.join(sections)}</body></html>\n")
    return page, failures


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(REPO / "build" / "dashboard"), help="output folder (default build/dashboard)")
    ap.add_argument("--panels", default="", help="comma-separated panel ids (default: all)")
    args = ap.parse_args(argv)
    ids = [s for s in args.panels.split(",") if s] or None
    try:
        page, failures = build_page(ids)
    except (ImportError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8", newline="\n")
    for pid, err in failures:
        print(f"FAILED {pid}: {err}", file=sys.stderr)
    print(f"wrote {out / 'index.html'} ({len(page) // 1024} kB, {len(failures)} failure(s))")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
