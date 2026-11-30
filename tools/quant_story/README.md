# quant_story

Interactive storyboard of how `dlab` was built. Every number is parsed from this repository; the two hand-written
inputs are labelled as such. Moved here from the M02 hand-off prototype (`docs/milestones/M02_visualization/PLAN.md`,
work package WP1).

    python tools/quant_story/build_story_data.py                 # rebuild data.js beside the script, print the audit
    python tools/quant_story/build_story_data.py --standalone    # also write story_standalone.html (one file)
    python tools/quant_story/build_story_data.py --snapshot docs/milestones/MNN_<slug>
                                                                  # story_standalone.html + audit.json for a milestone

Then open `index.html` in a browser. No server is needed. d3, plotly.js and KaTeX load from cdnjs; plotly.js in this
page is an owner-approved exception to the matplotlib plotting policy (M02 decision O2) and adds no Python dependency.

| File | Origin | Role |
|---|---|---|
| `build_story_data.py` | hand-written | Extractor, standard library only: git log, AST of `src/dlab`, ERRATA, COMPONENT_CATALOG, TRACEABILITY, plan tracker, runbooks, automation state |
| `index.html`, `app.js` | hand-written | The dashboard |
| `curated.json` | hand-written | Layer taxonomy and KaTeX formulas (editorial) |
| `chat_corpus.json` | hand-written | The 12 research chats and the spec each produced; titles only, no links (M02 decision O3) |
| `data.js`, `story_standalone.html` | generated, git-ignored | Working copies. Only milestone snapshots under `docs/milestones/` are committed |
| `chat_links.local.json` | optional, git-ignored | Session id → chat link, on the owner's machine only |

Tests: `src/dlab/tests/tools/`. Leak scan: `tools/hygiene_scan.py`.
