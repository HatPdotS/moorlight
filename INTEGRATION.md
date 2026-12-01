# Moorlight fork: features and integration

Working notes for the HatPdotS fork of Tobias Weinert's Moorlight (`MotivatedScientist/moorlight`). Features are
prototyped in parallel by several Claude sessions; one integration session merges them into `dev` and keeps them
consistent. This file lives on `dev` and is updated with every merge. It is not part of upstream PRs.

## Branches

| branch | what it is | who writes it |
|---|---|---|
| `main` | Tobias's upstream, tracks `origin/main` | nobody (only fast-forwarded) |
| `dev` | integration branch: upstream `main` plus every accepted feature; what we run | integration session only |
| `exp/<feature>` | one prototype per branch, cut from `dev` | one prototyping session, in its own worktree |
| `torchref-0.8`, `remote-ssh`, … | upstream PR branches, cut from `main`, only what the PR needs | the session that owns the PR |
| `wip/snapshot-*` | safety snapshots taken by the integrator | integration session; delete once split |

Rules:
1. One session per branch, one branch per worktree. Two sessions never edit the same folder.
2. Prototypes start from the current `dev` and are rebased or merged from `dev` before integration.
3. Only the integration session commits to `dev`. A feature lands as one merge commit `Integrate <feature>` after the
   checklist below passes.
4. Pushes go to the fork (`fork` remote), never to `origin` (no push access there anyway).
5. Upstream PRs are cut fresh from `main` with only the feature's commits; `INTEGRATION.md` never goes upstream.

## Features

| # | feature | branch / location | status | upstream |
|---|---|---|---|---|
| 1 | TorchRef 0.8 compatibility (`verbose`, C-beta dihedrals as own term) | `torchref-0.8` (7b869bd) | in `dev` | PR #5 open |
| 2 | SSH remote data (Open… browser, `host:/path`, cache, save back, API hardening) | `remote-ssh` (7989b0e) | in `dev` | PR #6 open |
| 3 | Reciprocal-space zone refinement (TorchRef full loss, only zone xyz optimised), Update phases | `exp/reciprocal-refine` (2c7bda1) | in `dev` | – |
| 4 | Reciprocal / Real space switch in the toolbar (`space=`) | `exp/space-switch` (db6e4c4) | in `dev` | – |
| 5 | Reciprocal engine on the GPU (Metal/CUDA, `--device`) and lean Adam while dragging | `exp/gpu-device` (6c2b4f4) | in `dev` | – |
| 6 | Session manifests (`*.moorlight.json`: `load_session`, `save_session`, `rename_molecule`, `set_map level_abs`, `load_model name=`), pinned observed data (`set_refinement_options data= columns=`), tours as manifests (`tour_save` / `tour_load`) | `exp/session-manifest` (15cac32, f7bf740; rebuilt with neutral examples) | in `dev` (d00dc44) | – |
| 7 | Model checkbox stays in step with visibility after a reload | `fix-molecule-checkbox` (61131fe, from `main`), worktree `.claude/worktrees/fix-molecule-checkbox` | in `dev` | PR #7 open |
| 8 | Mouse / trackpad / touch controls: pointer events, input type detected or chosen (Auto / Mouse / Trackpad / Touch in the `?` help), trackpad scroll sets the level, pinch zooms, two-finger pan, touch rotate / pinch / tap / double-tap; atom pulling unchanged; no server or API change | `exp/input-controls` (4a17ff1, 12c8808, 090ea11) | in `dev` (5615564) | – |
| 9 | Map blur / sharpen: `blur_map map_id= b=` (Fourier coefficients × exp(−B/4d²), never amplified past the data's resolution, kept through `reload` and Update phases); Sharpen / B / Blur / *as read* under each map's level slider | `exp/map-blur` (2ceee15, 19a0851) | in `dev` (d1497a7) | – |
| 10 | Fix: session manifests keep the `active` model and reuse files already open (matched by local path or origin) | `fix-manifest-active` (f56c9a9, from `dev`) | in `dev` (597e9ef) | – |
| 11 | Faster contouring: `chicken_wire()` (marching squares on grid planes, vectorised torch, CPU by default, `MOORLIGHT_CONTOUR_DEVICE`) replaces marching cubes + `np.unique` in `XMap.mesh()` (figures keep marching cubes); the viewer fetches all visible maps at once; 10 fine maps 4.3 s → 0.74 s | `exp/fast-contour` (1eaa325, 0a22174) | in `dev` (13a9fa0) | – |
| 12 | Fix: reciprocal engine builds TorchRef's loss targets on its own device (no CPU/Metal mismatch warnings; results unchanged) | `fix-metal-scaler` (from `dev`) | in `dev` | – |
| 13 | Side panel toggle: the panel is always the column on the right (the old stacking below 800 px is gone, no drawer); shown in landscape, hidden in portrait (`orientation` media query, re-applied when it changes); » / « at the right end of the toolbar and the `\` key override it, remembered per browser and orientation (`moorlight.sidePanel.landscape` / `.portrait`); `#side` at most 70 % of the width; web only | `exp/sidebar-toggle` (b091ae8, f2f52a3) | in `dev` (7f0c08f) | – |
| 14 | Blur controls redesign: per map a *B* button opens a B field with *Apply*; the server sends the allowed range (`b_limits`) | `exp/blur-panel` (726c21a, 4c0449f) | in `dev` (2be2d62) | – |
| 15 | Trackpad scroll changes the map level 1.5× faster (`TRACKPAD_LEVEL_RATE` 0.0007 → 0.00105); mouse wheel unchanged | `exp/scroll-speed` (edb842a, from `dev` 24989de) | in `dev` (dbc9b48) | – |
| 16 | Fix: a trackpad two-finger click-drag (and its momentum scroll) no longer changes the map level; pinch zoom unaffected | `exp/trackpad-drag-scroll` (3729628) | in `dev` (0bbb33c) | – |
| 17 | Toolbar as menus File / Build (Add: water, ion, ligand) / Refine / Figure, plus a quick bar of pinned tools (☆ in a menu pins, right-click removes), stored per user in `~/.moorlight/ui.json`; commands `quick_tools`, `set_quick_tools`; `ui.quick_tools` in `/api/state` and a `ui` broadcast; File > Save session…; the space switch, undo/redo, `?` and the panel toggle stay visible; menu items keep the old ids and `data-tool` | `exp/toolbar-menus` (a4b618b, f08d4ed) | in `dev` (33a07d7); its menu bar is replaced by the ribbon (18), the quick tools carry over | – |
| 18 | Ribbon instead of the menu bar (17): quick access row (compact undo/redo, quick tools), tabs File / Build / Refine / Figure with captioned groups below (the space switch in Refine > Space, Update phases in Refine > Maps); right-click adds to / removes from quick access; double-click a tab collapses the ribbon; `set_ribbon(tab, collapsed)` stored per user with the quick tools in `~/.moorlight/ui.json`; same button ids and `data-tool` | `exp/ribbon` (2126a12, 8be6d0b, 75bbee7) | in `dev` (04c2185) | – |
| 19 | Delete stays on until Esc or Delete again (Shift: atom, Alt: side chain; one Undo step each) | `exp/delete-continue` (104a65f) | in `dev` | – |
| 20 | Fix: the clicked atom, selection, labels and distances of a closed molecule (or of atoms gone after edits / a restart) are forgotten instead of staying on screen and making view updates throw | `fix-clicked-atom` (957f060, from `main`) | in `dev` (8237683) | PR #8 open |
| 21 | Fix for 16: trackpad detection also from a click-drag's scroll events, so a two-finger click-drag pans from the first gesture after a page load | `exp/trackpad-detect` (676712b) | in `dev` (afb3d81) | – |
| 22 | Ribbon top row: tabs on the left, quick access (undo, redo, quick tools) on the right next to `?` and the side panel toggle (still last); markup and styles only | `exp/ribbon-layout` (b8cf69e, 07c56ad) | in `dev` (f5db723) | – |
| 23 | Scroll wheel, trackpad scroll and + / − set the level of the only map shown; with several shown, the ● map's | `exp/scroll-only-map` (569e2fd) | in `dev` | – |

Sessions and their places: the main checkout is on `exp/session-manifest` (merged; next work there goes on a new `exp/` branch); every other feature gets its own
worktree under `.claude/worktrees/`; the integration session works in `.claude/worktrees/integration` (`dev`).

**Running a worktree's own code.** The `.venv` in the main checkout installs Moorlight in editable mode from the main
checkout, and `.claude/launch.json` there starts that copy. A viewer started that way (or with plain `moorlight`) from a
worktree runs the main checkout's code, not the worktree's. To run the worktree's code, put it first on the path and
pick a free port (8799 and 8800 belong to viewers the user is working in; never restart those without asking):

```bash
PYTHONPATH=$PWD <main checkout>/.venv/bin/python -P -m moorlight --no-browser --port 8810 MODEL MTZ
```

One session manages the `dev` viewer and its worktree (the original Moorlight session; a fork remembers it as its own, so check before moving it). A viewer of `dev` itself runs from `.claude/worktrees/dev-viewer`, a detached checkout (launch entry `moorlight-dev`, port 8802); after a merge it is updated with `git -C .claude/worktrees/dev-viewer checkout --detach dev` and a restart of that viewer.

The `moorlight-blur` entry in the main checkout's `.claude/launch.json` is a working template for the browser pane: `/usr/bin/env PYTHONPATH=<worktree> <venv python> -P -m moorlight --no-browser --port <port> …`.

Starting a viewer also rewrites `~/.moorlight/server.json`, which `moorlight cmd` and the MCP tools follow; pass
`--url http://127.0.0.1:<port>/` to `moorlight cmd` to reach a particular one.

## What each feature adds (the surface to keep consistent)

- **SSH (2):** commands `browse`, `open_path`, `remote_add`, `remotes_list`, `remote_remove`; any path may be
  `host:/path`, `ssh://host/path` or `name:path`; files `~/.moorlight/remotes.json`, cache `~/.moorlight/remote/`.
  Reading goes through `Session._input`, writing remote through `Remotes.upload`.
- **Reciprocal refinement (3–5):** `refine … space=`, `set_refinement_options space=`, `update_phases`;
  `rsr_settings` fields `space`, `space_choice`, `reciprocal_available`, `data`, `data_columns`, `device`; toolbar
  *Reciprocal* | *Real space* and *Update phases*; banner R/Rfree; map coefficients in `<workdir>/.moorlight/phases/`;
  `--device` / `MOORLIGHT_DEVICE`.
- **Session manifests (6):** `load_session`, `save_session`, `rename_molecule`, `set_map level_abs=`,
  `load_model name=`; Open dialog kind `session`; `moorlight/manifest.py` (standard library only, for cluster scripts).

## Integration checklist (every merge into `dev`)

1. **Commands:** each is a `@command` with a description and typed parameters; names follow `verb_object`
   (`load_*`, `save_*`, `set_*`); anything that reads a path accepts `host:/path` (use `Session._input`), anything that
   writes one goes through `Remotes.upload`.
2. **One source of truth for state:** what the panel shows comes from `state()` / `/api/state` and a broadcast, so
   the viewer, `moorlight cmd state` and Claude see the same thing.
3. **Settings stay together:** refinement options only in `set_refinement_options` / `rsr_settings`; a feature that
   needs a refinement setting (a manifest's `refinement` block, a CLI flag) uses the same names and the same rules.
4. **Docs in the same merge:** README section, CHANGELOG under *unreleased*, the command list in
   `claude-plugin/skills/moorlight/SKILL.md` (and the bundled skills if they mention it).
5. **Nothing private:** no personal paths, hosts or data in code or docs; `.venv/` and `.claude/` stay untracked.
6. **Checks:** `moorlight cmd --list` works; the headless smoke run passes on the branch and again on `dev` after the
   merge:

   ```bash
   PYTHONPATH=$PWD python tools/smoke.py MODEL.pdb DATA.mtz      # local paths or host:/path
   ```

   It loads the model and MTZ and, depending on which commands the branch has, refines in real and reciprocal space,
   flips the space switch, updates phases, pulls an atom in a live refinement and rejects it, browses a folder, and
   saves and reopens a session manifest. The MTZ needs map coefficients and observed data (e.g. a refmac or TorchRef
   `refined.mtz`). Then the viewer loads with no console errors.
7. **Ledger:** update the table above and the log below in the merge commit.

## Open questions

- **Tours vs session manifests:** decided, one format (6, commit 4680999): `tour_save` writes a session manifest with
  `tour.stops`, `tour_load` and `load_session` are one path, old tour files still open.
- **Remote folders.** Saving to `host:/path` (models, sessions, tours) needs the remote folder to exist: the SSH helper
  has no `mkdir`. Fine for now; add one if saving into new folders on a cluster becomes common.
- **Which MTZ is "the data".** Reciprocal space takes the first loaded MTZ with F/SIGF or I/SIGI. Difference-map MTZs
  from TorchRef also carry `Fo_dark/SIGFo_dark`, so *Reciprocal* lights up against the dark data. Being addressed in
  6: `set_refinement_options data= columns=` and a manifest's `refinement.data/columns` pin it, and a file with several
  observed sets (dark and light) is no longer picked without a choice.
- **Performance on large models.** Every evaluation computes F_calc for the whole model (17k atoms: ~0.12 s on Metal,
  ~0.25 s on CPU). Caching the frozen atoms' contribution in TorchRef would make zone refinement cost scale with the
  zone; that is a TorchRef change.
- **Contouring speed on fine maps.** At 0.9 Å with sampling 3 and a 14 Å radius, every recentre contours a large box per visible map on the CPU (scikit-image). Worth timing before changing anything (a side session offered to).
- **TorchRef: scaler targets ignore the refinement's device.** `ScalerURegularizationTarget` and `ScalerLogScaleTrendTarget` take no device and record TorchRef's global default. Worked around in Moorlight (12); the clean fix is in TorchRef's `_create_loss_state` (pass the refinement's device).
- **Test viewers and `~/.moorlight/server.json`.** Every viewer a session starts for testing rewrites (and on a clean exit removes) the file that `moorlight cmd` and the MCP tools follow, so sessions keep backing it up and restoring it by hand. A `--no-state-file` flag (or not writing it for `--port` other than the default) would end that.
- **Upstream.** Which of 3–6 go to Tobias as PRs, and in what order.

## Log

- 2026-11-30 22:49 — integration session set up: snapshot `wip/snapshot-20261130-2249` (0f226d3) of the shared
  checkout (features 4–6 mixed, uncommitted); worktree `.claude/worktrees/integration` on `dev`; this ledger.
- 2026-11-30 — split the snapshot by diff chunk (space switch / GPU / manifest; four mixed chunks split by line;
  space switch + GPU + manifest rebuild the snapshot byte for byte): `exp/space-switch` (db6e4c4) and
  `exp/gpu-device` (6c2b4f4), each 9/9 on the smoke run. The main checkout moved to `exp/session-manifest` at
  `exp/gpu-device` with only its index reset (files untouched), so its uncommitted changes are the manifest work alone.
- 2026-11-30 — integrated 3, 4 and 5 into `dev` (merges dbace08, c79f1ba, f5bb31a); `tools/smoke.py` added; `dev` 9/9
  on HEWL (Metal).
- 2026-11-30 — integrated 7 (fix-molecule-checkbox, PR #7) into `dev`; one-line conflict with the SSH tooltip, both kept.
- 2026-11-30 — reviewed 6 (exp/session-manifest 1951a15, incl. the observed-data column fix): smoke 10/10; held for neutral examples (README, manifest.py named the unpublished project). Tours vs manifests: the manifest session proposes one format (tour_save writes a manifest with tour.stops; tour_load an alias of load_session); waiting for the user.
- 2026-11-30 — recorded 8 (input controls, front end only) and how to run a worktree's own viewer: a preview started from a worktree had picked up the main checkout's launch.json and code.
- 2026-11-30 — reviewed 4680999 (tours are session manifests; user chose one format): smoke 11/11 with a new tour round-trip check, `dev` 10/10 with it; no code uses `tour_save`'s return value, both result-tour skills identical. Still held for the neutral examples.
- 2026-11-30 — integrated 6 (exp/session-manifest 15cac32 + f7bf740, rebuilt so the project paths never enter history): merge d00dc44, smoke 11/11 on the branch and on `dev`, `dev` viewer loads with no console errors (spare port 8811, `server.json` restored). Removed the `wip/snapshot-*` branch and the check worktree; no branch contains the project names. Recorded 9 (map blur).
- 2026-11-30 — reviewed 9 (exp/map-blur 2ceee15): merges cleanly onto `dev` 881edfc, smoke 11/11, but a blur is lost through save_session / load_session (B=60 reopens as 0). Held for that follow-up; added the round trip to `tools/smoke.py` (runs when `blur_map` exists).
- 2026-11-30 — integrated 9 (exp/map-blur 19a0851, with the manifest follow-up: `b_blur` saved and reapplied): merge d1497a7, smoke 12/12 incl. the blur round trip; front end identical to the branch's viewer-checked commit. Tour stops restore display only and do not carry B (fine for now).
- 2026-11-30 — integrated 10 (fix-manifest-active): `active` on a model entry was lost unless last (reported by the dev-viewer session), and reopening a manifest that names remote-cache files by their local path loaded them again (found while reproducing). New smoke check fails before, passes after; `dev` 13/13.
- 2026-11-30 — recorded 11 (fast contour, started from `dev` d1497a7). `exp/map-blur` has a one-line README follow-up (f98e892) on top of `dev` (merged below).
- 2026-11-30 — merged the map-blur README follow-up (f98e892).
- 2026-11-30 — recorded the fast-contour details (11) and the Metal scaler-target warning (open question on 5).
- 2026-11-30 — 11 (fast contour): contours the blurred grid the user sees, σ relative to it (HEWL 2mFo-DFc at 1.5 σ: as read 7608 points, B +80 6344, B −20 7147, back to 0 identical). Waiting for the user's go, then commit + merge dev.
- 2026-11-30 — integrated 12 (fix-metal-scaler): the Metal warning came from two TorchRef scaler targets recording the global default device (Moorlight pins it to the CPU); their values were on the device already. Engine now builds under TorchRef's default = its device, behind the real-space lock. Results identical within run-to-run spread; smoke 13/13 on the branch and on `dev`.
- 2026-11-30 — integrated 11 (fast contour, merge 13a9fa0) and 8 (input controls, merge 5615564). They overlapped in `contourAll()` (app.js): combined by hand, input controls' throttle (a pass at least every 150 ms during a scroll or pan, run again if something changed) with fast contour's parallel fetch of all visible maps. `dev` 14/14; a `dev` viewer on spare port 8811 loaded with no new console errors and, under a synthetic 1.5 s trackpad scroll, re-contoured every ~160 ms (only the scrolled map, as intended). Stopped it and restored `server.json`.
- 2026-11-30 — pushed `dev` to the fork (972b695..9887464). Recorded 13 (side panel toggle) and 14 (blur controls redesign); both touch `app.js` and `style.css` and will need a small merge with each other.
- 2026-11-30 — 14 (blur controls): out-of-range B in a manifest now opens clamped with a note (e.g. +1500 → +1000), not silently; the old −500…2000 range is gone from the command, README, CHANGELOG, skill and manifest docs. `load_session` returns `notes` (opened, but not exactly as written) next to `errors` (not opened).
- 2026-11-30 — integrated 15 (scroll speed, one line in app.js): merge dbc9b48, smoke 14/14. Since c63691c `dev` changed only app.js and this ledger, so the dev viewer can move to the new `dev` with a page reload; the blur controls redesign (14) changes Python files and will need a restart of that viewer when it lands.
- 2026-11-30 — user: the side panel always stays on the right and only hides or shows by aspect ratio (no layout moves); passed to the side-panel session.
- 2026-11-30 — 13 reworked as the user asked: always on the right, default by orientation, no layout moves (tested 1100×700 and 700×900 in its test viewer).
- 2026-11-30 — integrated 16 (trackpad drag scroll, app.js only): merge 0bbb33c, smoke 14/14. Still no Python change since c63691c, so the dev viewer can take it with a page reload.
- 2026-11-30 — integrated 13 (side panel, always on the right): merge 7f0c08f, app.js auto-merged with the trackpad fix; smoke 14/14; a `dev` viewer on 8811 started with the panel shown (landscape), the toolbar button and the `\` key each toggled it both ways (view 659 ↔ 1024 px wide), no script errors. Removed the stale `server.json` that viewer left behind (there was none before).
- 2026-12-01 — integrated 14 (blur controls redesign): merge 2be2d62, clean (README, CHANGELOG, app.js, style.css auto-merged with the side panel); smoke 14/14. `dev` viewer on 8811: B button per map, field hidden until opened, Apply 40 → server B = 40 (range −179.1…1000 at 1.8 Å), reset to 0, side panel still toggles, no script errors. This merge changes Python files: the user's `dev` viewer needs a restart, not just a reload, to show it.
- 2026-12-01 — the user's `dev` viewer (8803) already runs 2be2d62, no restart needed. Finished worktrees were removed by their sessions (branches kept). Recorded 17 (toolbar menus).
- 2026-12-01 — a reported smoke regression (active model) was the script importing the main checkout's older code (the editable install) when run without `PYTHONPATH`. `tools/smoke.py` now puts its own checkout first on the path and refuses to run against another copy; a plain run on `dev` passes 14/14.
- 2026-12-01 — integrated 17 (toolbar menus): merge 33a07d7, clean; smoke 14/14 (plain run, own checkout). `dev` viewer on 8811: menus File / Build / Refine / Figure, default quick bar (Refine triple, Refine zone), Refine > Refine triple starts the tool and Esc cancels it, side panel toggle last, space switch, Update phases and the B buttons present, no script errors; `~/.moorlight/ui.json` unchanged. The user's `dev` viewer on 8803 was found stopped; `server.json` removed again (it pointed at the stopped test viewer).
- 2026-12-01 — recorded 18 (ribbon, replaces the menu bar of 17 when it lands).
- 2026-12-01 — integrated 19 (delete stays on, front end only): smoke 14/14; the branch's real-click viewer test stands (`dev` differed only in this ledger). Note: test viewers now also use port 8811, so pick a free port before starting one.
- 2026-12-01 — integrated 18 (ribbon): merge 04c2185, clean (the branch had already taken the Delete change into its markup); smoke 14/14. `dev` viewer on 8812: tabs File / Build / Refine / Figure, Refine holds the space switch, the zone tools and Update phases, Build > Delete starts the stay-on tool and Esc ends it, ↶ / ↷ in quick access, the side panel toggle is the rightmost button of the top row and works, B buttons present, no script errors; `ui.json` and `server.json` (→ the user's dev viewer on 8802) as before.
- 2026-12-01 — pushed `dev` to the fork (9887464..bf4ccdc). Integrated 20 (fix-clicked-atom, PR #8): merge 8237683, clean; smoke 14/14; `dev` viewer with two models: a label pair and a distance on the second, then closing it: 3 overlays → 0, no page errors on the next view change. (Port 8812 was another session's test viewer; mine moved to 8813, so check the port a test viewer reports.)
- 2026-12-01 — integrated 21 (trackpad detection, web only): merge afb3d81, clean; smoke 14/14; the branch's fresh-page test (pan, not zoom; level unchanged; mouse wheel still switches to mouse) stands. The user's dev viewer on 8802 already runs the ribbon server code, so a page reload after moving its worktree is enough.
- 2026-12-01 — integrated 22 (ribbon layout): merge f5db723; the branch already contained the current `dev`, so its viewer check (one-line top row at 1280 and 768, right-click menu on screen, no script errors) stands; smoke 14/14.
- 2026-12-01 — integrated 23 (scroll sets the only shown map's level, web only); the branch contained the current `dev`, so its viewer test (both / one map shown, ● on either: exactly the expected map changes by 0.1 σ) stands; smoke 14/14.
