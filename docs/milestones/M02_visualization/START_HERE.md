# M02 planning session: start here

You are planning, not coding. Do not create, edit, move or delete any file, and do not create a branch, a commit or
a tag, until the owner approves the plan.

## 1. Read, in this order

1. `AGENTS.md`, then the documents it tells you to read.
2. `PROJECT_SUMMARY_2026-11-30.md` at the repository root. The opening brief and Parts A, B, D and E in full; Part C
   as reference when you need the detail of a phase. **Part D is the binding brief for Track A.**
3. `docs/milestones/README.md` (the milestone convention) and `docs/milestones/M01_spec-integration/MILESTONE.md`.
4. `docs/milestones/M02_visualization/BRIEF.md` in full. It covers the branch, the milestone folder, both tracks,
   the prototype, and the open gaps G1 to G16.
5. The prototype: every file in `docs/milestones/M02_visualization/prototype/quant_story/` except `data.js` and
   `story_standalone.html` (generated, large; open them only to check a specific value).
6. `notebooks/dlab_tour.ipynb` and the `*_data` functions in `src/dlab/viz/`.

The folder `docs/milestones/` arrived as an unpacked hand-off archive. It is untracked. Do not treat anything in
it as approved repository content; where it should live is one of your questions (G1).

## 2. Verify before planning (read-only)

- `git status`, `git log --oneline -5`, `git branch -a`, `git tag`. Report the state. Expect `master` at `3e1c815`
  with no tags.
- Run the extractor's audit without leaving new files behind. It writes `data.js` beside itself, inside the
  untracked hand-off folder, so it will not dirty tracked files:
  `python docs/milestones/M02_visualization/prototype/quant_story/build_story_data.py`
  Compare the printed audit with BRIEF section 5 and report every difference.
- Say whether the three cdnjs script URLs in the prototype's `index.html` resolve.
- Do not run the full test suites during planning. Say how long you expect them to take and when the plan runs them.

## 3. Produce a plan that covers

1. **Branch and milestone mechanics** (BRIEF section 3): confirm or amend the branch name, the tag proposal, the
   folder convention, and what is committed first.
2. **Track A** (project summary Part D): sequence D.3 and D.5 into work packages. Decide the `[notebook]` extra, where
   the statistics module lives, how the notebook is tested headless under `nbclient`, and how notebook outputs are
   scanned for leaked paths.
3. **Track B** (BRIEF sections 4 to 8): where `quant_story` lives, its tests, generated files, the CDN, close-out
   wiring, and a do-now / defer / drop recommendation with a one-line reason for each gap G1 to G16.
4. **How the two tracks meet**: what the build story links to in the tour notebook and `docs/figures/`, and what is
   deliberately kept separate.
5. **Order and size**: work packages in order, each with files touched, tests written first, acceptance criteria,
   and what you will show the owner at the end of it. Say which packages can run in parallel.
6. **Close-out**: the M02 snapshot, the completed milestone card, CHANGELOG, TRACEABILITY, tag, and the merge request
   to the owner.

## 4. Constraints

- Everything in project summary D.4 holds: no change to library numerics or public signatures, static notebook
  scripts and committed figures stay byte-identical, both suites and `tools/trace_check.py` stay green, never commit
  user names, e-mail addresses or absolute local paths, commit on a branch and ask before pushing to `master`.
- `AGENTS.md` wins over this file and over the brief. Flag any conflict you find.
- The extractor stays standard-library only and must run on Windows and Linux.
- Every number the build story shows is parsed, not typed in. The two hand-written inputs (`chat_corpus.json`,
  `curated.json`) stay labelled as hand-written.
- Owner environment: Windows, PyCharm, `.venv` (numpy 2.x) and a numpy-1.26 floor venv; tests run with
  `python -m pytest`.

## 5. Output

1. Findings: repository state, audit comparison, anything in the prototype or in this hand-off you believe is wrong,
   with evidence.
2. The plan.
3. Numbered questions for the owner. Start from BRIEF section 11 and add your own.

Then stop and wait. When the plan is approved, the first action is to save it as
`docs/milestones/M02_visualization/PLAN.md` on the new branch.
