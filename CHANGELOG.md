# Changelog

## 0.4.0 (unreleased)

- **Component maps** (Refine: Component, `kinetic_component_map`): one light of a mixed model on its own, the light
  data with the observed dark and the other lights' Fcalc taken out, divided by its fraction (TorchRef's scaled data,
  ModelCollection and CollectionScaler); and component − model. With one light it equals TorchRef's FEXT_PHASED.
- Kinetic tab: the Mixed model section lists every mixed model (as Models does, foldable, the current one
  highlighted); a duplicate is listed right after its source and numbered on from it ("x (3)", not "x (2) (2)").
- Fold arrows (▸ / ▾) are larger, with a 22 px target and a hover highlight, and defined once (`.fold-btn` and
  `--fold-size` / `--fold-box` in style.css) for every fold button and foldable section.
- Mixed models are shown by their name (no "M1:"); Refine's group, data set and mixed model pickers list the real
  items with the current one selected (no "the current …" / "at the pointer" entries).
- Kinetic tab: the Mixed model section shows the current mixed model (no group picker); a group's mixed model is
  chosen in Refine (*mixed*).
- Models: double-click a model's or a mixed model's name to rename it (a model name already taken is refused); ⧉
  duplicates a mixed model sharing its models (`mixture_duplicate`). Fixes: a mixed model's second and further lights
  were listed again at the top of Models, and its tick showed / hid only the first light.
- Refine: **Δobs, Δcalc, Residual, Fcalc** and the extrapolated maps are maps of their own for the chosen group and data
  set (`kinetic_target_maps`), listed in the Refine section with the map controls; Δcalc (was "Calc") and the
  residual share the observed map's level in noise SD and follow the mixed model. A data set's own map has no ×
  (it went too easily; it goes with its data set).
- **Extrapolated maps** (Refine: Extrapolated map, `kinetic_extrapolate`): TorchRef's extrapolated light-state maps
  (shrunk FWT, phased, scalar) for a group's data set at a light's fraction, cached.
- Refine: the subset is optional (unticked: every atom of the unfrozen components; `subset` defaults to all).
- Fixes: closing a model that a mixed model uses failed ('light') and left the mixed model pointing at it (a closed
  light now leaves its mixed models, a closed dark is reported); choosing a dark reference with a mixed model failed
  the same way; moving a data set to another group dropped its map (it is now made again against the new reference,
  from the cache when it can); closing a map is logged (a data set's map: Compute difference maps brings it back).
- **Mixed models with several lights**, each with its own fraction, ❄ and ⊖ (`mixture_set new_light / add_light /
  remove_light / component`); New light copy adds a further light, L adds a model as a light; PDB writes all of them
  as altlocs; refinement refines all lights together (TorchRef ModelCollection over the dark and the lights).
- Refine chooses its group, data set and mixed model; Observed / Calc / Residual and the Fcalc map moved there and act
  on that group and data set (`kinetic_view_show`).
- Fix: morph frames no longer flicker (a frame's new values changed the level in map rms, which dropped the old
  contour before the new one was drawn).
- Kinetic tab: every section is a foldable block (remembered per browser); the Delay series block has a group
  picker.
- **Difference refinement of a mixed model** (Kinetic tab, Refine): against the current group's reference and the
  data set at the pointer, in reciprocal space with TorchRef's collection difference refinement (background, blocks
  5/3/2) or in real space (live); xyz / B / occupancy / α, a subset from the labelled atoms, ❄ to freeze the mixed
  model's dark or light; accept / reject; Residual shows the group's residual map.
- Models: mixed models are parents of their dark and light (indented under them, foldable); their models are not
  listed again at the top. A mixed model's name makes it current (no ● button).
- **map_combine**: a map that is a weighted sum of maps (e.g. 45 ps − 3.5 ps), on their Fourier coefficients when
  they have them, with a noise SD from the inputs' sigmas (a shared reference counted once); series level.
- Fix: opening a session with groups reported "kinetic: NameError" (the difference maps were computed all the same).
- **Groups of data sets** in the Kinetic tab, as TorchRef's kinetic refinement has them (an experiment with its own
  dark): each its own reference, difference maps and delay series; one current group (slider, traces, decomposition,
  calc / residual); foldable headings, rename, move a data set between groups, New group; per-group mixed model with
  its own phases and view (`kinetic_group_new`, `kinetic_group_set`, `kinetic_group_remove`, `group=` on
  `kinetic_add_data` / `kinetic_set_data`). Session files keep them (`kinetic.groups`, reference first; TorchRef's
  `{experiment: [dark, ...]}` is read too). Mixed models' structure factors come from TorchRef's `ModelCollection`.
- **Mixed models are session objects** (`mixture_new`, `mixture_set`, `mixture_close`, `mixture_write`): listed in
  Models after the models with their components, ● current, a tick for both models, α, PDB (one model with altlocs:
  dark at 1 − α, light at α where they differ) and close; several can exist and share models; D / L and the Kinetic tab
  use the current one; saved in the session file (`mixtures`). Model ticks stay in step between Models and the
  Kinetic tab. A saved session no longer lists the kinetic run's models (the run opens them), and a mixed model's dark
  is saved with its own style.
- **Models** (was Molecules): one model row for the Models list and the Kinetic tab's mixed model; D (dark state:
  difference refinement's reference and the mixed model's dark) and L (the mixed model's light) on every row, as R / Δ
  on maps. The mixed model's dark is drawn as lines and gets its own style back afterwards.
- **Mixed model** (Kinetic tab; `kinetic_mixture`, `kinetic_update_phases`, `kinetic_series_view`,
  `kinetic_fcalc_map`, `kinetic_mixture_off`): dark + light molecule with a light fraction α, F_mix = F_dark +
  α·KSCALE·(F_light − F_dark) on each data set's reflections. Re-phases the observed amplitudes (Update phases / Dark
  phases), shows the delay series as observed, calc or residual, and makes an Fcalc map; New copy makes the light
  molecule, difference refinement of it uses the dark as reference, the dark is drawn as lines. Saved with the session.
- **Difference refinement against any map:** Δ on every map's row (and every map in the Δ map choice), not only maps
  read as difference maps; Δ with the map target switches it to difference, Δ again stops. Recomputed or switched
  kinetic maps keep their Δ / R role; the log names the Δ map a refinement uses.
- **Morph map:** the morph frames are a map object (`kinetic_morph` / `kinetic_morph_off`), shown under the player
  and in the Maps list with the usual controls (●, level, blur, close), at the series level; the server-side
  mesh-only morph (`/api/morph/mesh`) is gone.
- Morph fix: a step no longer starts again from the previous delay during Play (the pointer moves at once), so the
  view does not jump back; frames are shown on a steady clock and a frame already on screen is not made again.
- **Morph smoothing:** besides linear, kernels tophat, triangle, Gaussian and Hann with a half-width or σ in steps, ps
  or decades of delay; the smoothed series stays on screen while stepping, playing and scrubbing.
- **Analysis tab** (after Fiji's ROI Manager, Measure, Results and Macro Recorder): sites, measurements of them over
  the delay series or the kinetic run, an index of results with versions (rerun keeps the old ones), plots, figures
  and CSV, decomposition runs and Claude's tables as results, and a recorder of every analysis command; stored in
  `.moorlight/analysis/`. Replaces the Plots tab. Decomposition modes open at 3 × map rms and keep their own level.
- Opening a kinetic run while a model is shown keeps the run's models hidden and the active model as it is.
- **select_atoms** command (and so a tool of the built-in Claude chat): select atoms as by clicking them, by atom or
  whole residue, replace / add / remove, optionally everything within N Å; the viewer labels them and tools that use the
  labelled atoms take them. clear_annotations now clears the selection with the labels.
- **Clear labels** (Build > Labels, in the default quick access; key L): removes the atom
  labels, the labelled-atom selection (which Decomp's region uses) and distance lines; Decomp shows how many atoms are
  labelled.
- **Kinetic morph:** steps, Play and the slider blend from one delay to the next (density and level interpolated,
  8 frames per step). Stepping also moves the ● map and an open data set row to the current delay.
- Kinetic: a level set on a series or run map becomes the series level (every delay keeps it), and a map whose
  level changes drops its old contour, so stepping no longer flashes a stale level.
- Kinetic run: its selection and the delay series' pointer follow each other by data set name (series steps move the
  run, run picks move the series); the run's map switches with them and has the Maps list's controls.
- Kinetic: the series pointer (slider, current delay, highlighted data set row and trace point) follows the maps
  ticked in the data set list, the Maps list or a map's controls; stepping updates the ticks.
- **Kinetic contour scale:** the level of the series, run and decomposition maps in noise SD (sigmas), map rms or
  × dark rms (the reference's density through the same weight), converted on a switch so the contour stays put; map
  rows show all three. κ from half-sets is now off by default (sigmas trusted).
- **Kinetic data set list as maps:** a row's tick shows its difference map (unticked to start); ▸ opens the map's
  controls and the data set's details; the list folds. **κ from half-sets** (`<name>_half1/_half2.mtz`) scales the
  sigmas of every data set and the reference for levels, trace errors and the decomposition (option `kappa`).
  The SVD tab is now **Decomp**, with one expandable section per method (SVD first).
- **SVD tab:** singular value decomposition of the delay series or a kinetic run's observed or residual maps (whole
  cell, or near the labelled atoms), in noise units, against a simulated-noise reference with the shared dark's error;
  singular values, time courses and component maps in noise SD. *Hide all* next to the Maps heading (`hide_maps`).
  Unticked data sets leave the series, traces and SVD. Component maps have the Maps list's controls; the Kinetic tab's
  maps start hidden.
- **Kinetic tab** for data along a delay axis: MTZs with observed data become data sets with delays (one by one, a
  folder by pattern, delays from names, a CSV or typed), one of them the reference. *Difference maps* runs TorchRef's
  difference-map pipeline (as `torchref.difference-map`, no light model) for each against the reference, in the
  background and cached in `.moorlight/kinetic/`, optionally without the scaler's bulk-solvent term. The maps form a
  delay series stepped with a slider, ◀ ▶, `[` `]` or Play, at one level in noise SD. *Trace site* (`T`) plots a site's
  sphere mean in every map against delay with its error and a step, decay or rise-and-decay fit. *Open run…* shows a
  kinetic refinement run: species models, scheme, time constants, populations, and per data set the observed, model
  and residual difference maps; traces from a run plot observed against model. Session manifests take a `kinetic`
  block (`Manifest.dataset()`, `Manifest.kinetic()`); commands `kinetic_*`.
- The scroll wheel, trackpad scroll and + / − set the level of the only map shown; with several maps shown, of the
  map marked ● (as before).
- **Delete one thing after another:** the Delete tool stays on after a deletion, like Fix atoms and Distance, until Esc
  or Delete again; Shift-click deletes an atom, Alt-click a side chain, Undo restores.
- **Ribbon and quick access:** the toolbar's 27 buttons become an Office-style ribbon: tabs *File*, *Build*, *Refine*
  and *Figure* whose tools are shown as buttons in captioned groups (Residue, Chain, Add; Space, Refine, Restraints,
  Maps; Measure, Figure), each with its key; the tab holding the active tool is lit. Double-click a tab to collapse the
  ribbon to its tab row (a tab then opens its tools over the view). A quick access row with undo, redo and the tools
  added by right-clicking a ribbon button, kept per user in `~/.moorlight/ui.json` with the last tab and the collapsed
  state (`set_quick_tools`, `set_ribbon`; default quick tools: refine triple, refine zone, rotamers, pepflip, water).
  *File > Save session…* writes a session manifest. Narrow windows get tighter groups; on phones the band scrolls.
- **Side panel toggle:** a » / « button at the right end of the toolbar (key `\`) hides the side panel or brings it back.
  The panel is always a column on the right (the layout that stacked it under the view in windows up to 800 px is
  gone); it starts hidden in portrait windows (taller than wide) and shown in landscape ones. A choice made with the
  button is remembered per browser, separately for landscape and portrait.
- **Faster map contours:** the chicken wire is now contoured directly as lines on the grid planes (marching squares in
  three orientations, as Coot draws it) with vectorised torch code, instead of marching cubes followed by a
  de-duplication of triangle edges that dominated the time. Same crossing points, about a third fewer lines: the
  diagonals inside the grid cubes are gone, so the wire now looks like Coot's (lines on grid planes). A 0.9 Å
  difference map with a 14 Å radius: 2.0 s -> 0.13 s per recentre; HEWL at 1.8 Å: 80 -> 6 ms. The viewer asks for
  all visible maps at once. `MOORLIGHT_CONTOUR_DEVICE` (cpu / mps / cuda) picks the device; the CPU is the default
  (Metal is slower for one box).
- **Blur / sharpen maps:** a **B** button on each map opens a row with a B field and *Apply* (or Enter); hidden by
  default, the button shows the B while one is applied. B is capped at +1000 Å² and at the larger of −300 Å² and a
  10⁶-fold boost at the data's resolution (map info `b_limits`); values outside are set to the limit. `blur_map map_id= b=`:
  the map's coefficients times exp(−B/(4d²)), applied to the map as read (B = 0 restores it); no amplification beyond
  the data's resolution; MTZ and CCP4 maps; kept through `reload` and *Update phases*; saved in session manifests
  (`b_blur`).
- **Refinement in reciprocal space:** *Reciprocal* | *Real space* switch in the toolbar (`set_refinement_options
  space=`, `refine space=`); *Reciprocal* is greyed out without observed data. In reciprocal space (F/SIGF or I/SIGI
  loaded), zone, triple, sphere and alternative-conformer refinement minimise TorchRef's full loss (ML against all reflections + geometry of the whole
  model) with only the zone's coordinates given to the optimiser; ADPs and occupancies fixed. Live and pullable as
  before (Adam while dragging, L-BFGS to settle); R/Rfree in the banner. The TorchRef refinement is kept and reused
  while the atoms stay the same. The real-space fit is the other choice, and the only one for data without amplitudes
  and for the difference target.
- **Update phases** (`update_phases`): new 2mFo-DFc and mFo-DFc from the current model, in place of the shown maps.
- **Session manifests** (`*.moorlight.json`, `load_session`, `save_session`): models, maps (columns with weights,
  names, σ or absolute levels, radius, visibility), dictionaries, view, tour and refinement data in one JSON file whose
  relative paths follow it, so a manifest written on a cluster opens locally or over SSH. `moorlight.manifest.Manifest`
  writes one with the standard library only. Also `load_model name=`, `rename_molecule`, `set_map level_abs=`, and
  `set_refinement_options data= columns=` for the observed data.
- **Tours are session manifests:** `tour_save` writes a manifest with the stops (opening on the first one; local or
  over SSH), `tour_load` and `load_session` are one path, older tour files still open, and models or maps already open
  are not loaded again. Scripts add stops with `Manifest.stop()`; a stop without a maps list leaves the maps as they are.
- Reciprocal-space refinement passes its columns to TorchRef explicitly, and never picks an MTZ with several observed
  data sets (e.g. dark and light) without being told which.
- Reciprocal-space refinement runs on the GPU when there is one (CUDA, then Metal; `--device`), about 2x faster than
  the CPU for 17k atoms; dragging uses a lean Adam step (~8 updates/s at 17k atoms on Metal).
- **Remote data over SSH:** *Open…* is now a file browser for this computer and for folders on other machines reached
  with the system `ssh` (named remotes in `~/.moorlight/remotes.json`; `~/.ssh/config`, ProxyJump and ControlMaster
  apply). One connection per host runs a small Python helper there, so listings are fast even where login shells are
  slow. Files are cached under `~/.moorlight/remote/` and fetched again when changed (also by `reload`); refinement
  folders copy only the files they use; models save back to the remote folder. `host:/path`, `ssh://host/path` and
  `name:path` work on the command line, in `moorlight cmd` and for Claude. New commands `browse`, `open_path`,
  `remote_add`, `remotes_list`, `remote_remove`.
- The command API takes only `application/json` and the websocket only the viewer's own page, so other web pages open
  in the browser cannot drive the viewer.
- **Publication figures:** *Figure…* button and `figure` command: the current view at journal size (89/120/183 mm or
  16:9; 300/600 dpi), orthographic, maps as nested transparent surfaces (1, 1.5, 2.25 × level; weaker more transparent),
  carved to the shown atoms with an uncarved companion and a warning when carving hides density, labels as editable SVG
  text, settings JSON and a draft legend. `figure_tour` makes one figure per tour stop; `pymol=true` writes a PyMOL
  script with the same view, levels and carving. Colour-blind-safe palette (`palette=cvd`).
- Figure labels placed automatically off the atoms (avoiding labels, atoms and edges), paper-style text, leader lines.
- **Mouse, trackpad and touch controls:** the viewer tells the input from what is used (wheel notches vs two-finger
  scrolling or click-dragging, touch) and switches between the Coot-style mouse controls and the controls of shared pages: on a trackpad
  two-finger scroll sets the level in proportion to the scroll instead of 0.1 σ per event, pinch zooms, two-finger
  click-drag pans; on a touch screen one finger rotates, two fingers pinch and pan, tap clicks, double-tap centres.
  The help (`?`) shows the controls in use and can fix the choice.
- `cartoon` molecule style (main chain as a tube, side chains from Cα); metal coordination drawn as dashes.
- `show_distance style=hbond` and `show_hbonds`; `show_zone` draws only residues near given atoms.
- Lighter density surfaces in figures (opacities 0.12, 0.2, 0.32: at most 0.52 where all three overlap); `opacity`
  sets them per figure. Difference maps keep 0.22, 0.38, 0.6.
- Figure folder: *Folder* in the Figure dialog or `set_figure_dir`; remembered for the data, used by every figure and
  tour export (a subfolder per tour).
- *Preview* toggle (`figure_preview`): the viewer as the figure will look; maps stay mesh until the render.
- Figures without scripting: *figure look* (default on: cartoon main chain, residues within 5 Å of the labelled atoms, for
  the render only); dialog fields for levels and legend text; *Export figures…* in the tour box; colour squares open a
  colour picker; *Show only near*, *Show all* and *H-bonds* buttons for the clicked atoms. Clicked labels and
  Distance-tool lines are kept in saved views and tour stops.
- **TorchRef 0.8:** real-space refinement works with TorchRef 0.8 (tested with 0.8.1; `Model` no longer takes
  `verbose`, which stopped every refinement). The C-beta dihedrals TorchRef 0.8 adds to the torsion restraints
  (N-C-CA-CB, C-N-CA-CB: the CB tilt the chiral volume cannot see) are a full-weight term of their own, not part of
  the down-weighted, switchable side-chain torsion term. TorchRef 0.7 still works.

## 0.3.0

### Shareable pages (`moorlight share`, by @HatPdotS, PR #4)
- One self-contained HTML viewer page with model, maps and tour stops; nothing is fetched (three.js 0.170.0 is vendored
  into the page). Runs on a phone, as a file, or as a claude.ai artifact (`--standalone` writes a full document; the default
  is an artifact fragment).
- Input from files, a TorchRef or phenix refinement folder, or a PDB id (PDB-REDO entry). Maps on their own grid
  (native, block or resampled box), limited to a region with `--around`.
- Mesh and Olex2-style slice modes, saved and preset planes (`--plane`, through atoms, copies at offsets), level sliders
  per map with rms shown, depth bar, hide residues in front, touch gestures.
- `.spec.json` and `.check.txt` next to every page; `moorlight share again page.spec.json …` rebuilds it with changes.
- `moorlight-share` skill for agents (also in the Claude Code plugin).

Review fixes before the merge:
- No local paths in pages (the command line stays in the `.spec.json` only); title, description and model names are
  escaped; pages declare UTF-8; non-finite values no longer blank a page.
- Coordination and planes use one conformer per residue; automatic planes stay near `--center` and inside `--around`,
  with a warning for requested planes outside it.
- A note in the summary when maps are resampled coarser than their grid (use `--around` for exact peak values).
- PDB-REDO downloads are announced and capped at 500 MB; `again` writes the page next to its spec only.

After the merge (from testing on real data):
- The "Unpacking maps…" overlay no longer stays over the view and blocks input.
- MTZ columns with labels that do not say the kind (e.g. `FDDCAT`) are classified from the map values;
  `file.mtz=name:F,PHI,diff`, `--diff MAP` / `--density MAP` set it; `again` keeps the kinds of the spec.
- `--slice` and `--open-plane NAME` open the page in Slice mode or on a plane.

### Viewer and agent API
- **Map slices** as in shared pages (*Maps as: Slice*): live plane facing the viewer, Fix plane, Depth, Thickness,
  plane through selected atoms; `slice` command for agents, with the strongest values on the plane. Kept in saved views.
- **Level sliders** per map as in shared pages (log scale up to the map's largest value, level in σ and map units).
- Maps whose labels do not tell the kind are classified from their values when first computed.
- TorchRef difference MTZ (new layout: `dF`, `FEXT`, `FWT` extrapolated map) detected with the right map names; a
  refinement folder with `*_dark.pdb` / `*_light.pdb` loads both models (light active, dark as reference) with the
  difference and extrapolated maps first.
- Saving keeps LINK records to atoms that exist only as alternate conformers (gemmi wrote them without atom name and
  distance, so refinement lost e.g. metal–carbamate restraints). Real-space refinement passes those links per conformer.
- A viewer tab opened while the browser pane is hidden sizes itself when shown; `screenshot` reports a clear error
  instead of an empty or 300×150 image.

### Claude Code plugin
- `claude-plugin/` with the `moorlight`, `moorlight-result-tour` and `moorlight-share` skills; the viewer opens in the
  session's built-in browser.

## 0.2.1
- Agent API: `moorlight cmd` CLI, display, framing and measurement commands, saved views and tours (PR #3); view radius.
