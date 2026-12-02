# Moorlight

A small Coot 0.9-style model-building viewer that runs in the browser, with zone refinement in reciprocal space
by TorchRef (a real-space fit where there are no observed data) and Claude built in. Made for TorchRef (difference) refinement results.

```bash
pip install moorlight                 # pulls in TorchRef, gemmi, torch (CPU is fine)
moorlight path/to/torchref/run/     # refined.pdb + refined.mtz, or D.pdb + L_refined.pdb + difference_data.mtz
moorlight model.pdb maps.mtz lig.cif  # or individual files
moorlight dark.pdb dark.mtz:dark light.mtz:light   # file.mtz:label names the maps
moorlight merlin:/data/user/me/run/   # a folder on another machine, over SSH (see "Remote data over SSH")
```

## What it does

- **Maps.** It recognises TorchRef columns automatically:
  - `FWT/PHWT` and `DELFWT/PHDELWT` from single-dataset refinement
  - `WDF`, `DF` and `DFc` with `PHIC_dark`, `mDFop-DFc/PHIC_diff`, and the extrapolated maps (with `PHIC_light`) from difference refinement
  - phenix `2FOFCWT`/`FOFCWT`, Fo-Fo (`FoFo/PHFc` from `phenix.fobs_minus_fobs_map`) and polder/omit maps
  - other `F/PHI` column pairs, or CCP4 maps

  `load_mtz` takes a `label` (map name), explicit `columns` (`F,PHI[,kind[,name]]`) and a `d_min` to compare data sets at
  matched resolution. Maps can be renamed (`rename_map`).
  Each map's **B** button opens a blur / sharpen row (hidden by default; the button shows the B while one is applied):
  type a B, positive or negative, and press *Apply* or Enter. It applies a B-factor to the map: its
  coefficients are multiplied by exp(−B/(4d²)), so B > 0 brings out weak, disordered features and B < 0 high-resolution
  detail; *as read* (B = 0) restores it (`blur_map map_id= b=`). B is applied to the map as read, the level stays in σ,
  and sharpening never amplifies beyond the data's resolution. B is capped: at most +1000 Å², and sharpening at most
  −300 Å² and no more than a 10⁶-fold boost at the data's resolution (−179 Å² at 1.8 Å, −45 Å² at 0.9 Å); a value
  outside is set to the limit and the status line says so. It works for MTZ and CCP4 maps, survives `reload` and
  *Update phases*, and is saved in session manifests (`b_blur`).

  Maps are drawn as Coot-style chicken wire within a 10 Å radius of the centre. The scroll wheel (trackpad: two-finger scroll; keys + / −) changes the level of the only map shown, or with several shown, of the map marked ●.
  Each map has a level slider (log scale up to the map's strongest value, as in shared pages), the level in σ and on the
  map's own scale. A map whose column labels do not say what it is (e.g. `FDDCAT`) is classified from its values when it
  is first computed: difference maps have noise below −2.5 σ, density maps almost none.
- **Map slices.** *Maps as: Slice* draws the map on a plane instead of mesh contours, as in shared pages: green +, red −
  (the map colour for density), brighter towards 3 × level, contour lines at 1, 2, 4 … × level. The live plane faces you
  through the centre and follows the view; *Fix plane* locks it to the molecule, *Depth* moves it along its normal,
  *Thickness* shows the strongest value within the slab, *Through selected atoms* lays it through the labelled atoms.
- **Refinement, in reciprocal or real space.** Choose a zone, the residue ±1 (R), a sphere (Shift-R), or a new
  alternative conformer. *Reciprocal* | *Real space* in the toolbar decides how every zone tool refines (`set_refinement_options
  space=`; `refine space=` for one call). *Reciprocal* needs observed data and is greyed out without them.
  In reciprocal space (an MTZ with F/SIGF or I/SIGI loaded, e.g. `refined.mtz`), the whole model goes into a
  TorchRef refinement and its full loss is minimised: the ML target against all reflections plus TorchRef's geometry
  restraints for the whole model. Only the zone's coordinates are given to the optimiser; B-factors and occupancies
  stay fixed, and every other atom still contributes to F_calc. The banner shows R and Rfree (start values in
  brackets). Drag an atom to pull it (a spring is added to the loss while you drag; Adam follows the drag, L-BFGS
  settles the zone); Enter accepts, Esc rejects. Fixed atoms never move. The first refinement of a model takes a few
  seconds to set up, later ones start at once while the atoms stay the same. *Update phases* computes new 2mFo-DFc
  and mFo-DFc from the current model (TorchRef, scaled and σA-weighted) and puts them in place of the shown maps of
  that data set (`update_phases`). *Real space* fits the zone to the refinement map (marked **R**) with TorchRef
  restraints for the moving residues and a shell around them; it is the only choice without observed data (CCP4 maps
  only) and for the difference target. The Refinement panel says which one is used.
- **Difference target.** Set the refinement target to *difference* (or *map + difference*), or click **Δ** on any map's row (Maps list, Kinetic, Decomp: a difference map of the data sets, the kinetic run's map, the morph map, a decomposition mode, a CCP4 map, ...), which also switches the map target to difference; Δ again stops using it. Moving atoms are then fitted so that the model's light-minus-dark density matches that map (WDF by default), with a fitted scale. A kinetic map that is recomputed or switched (data set maps, the run's observed / model / residual, decomposition modes) keeps its Δ role; when the morph map goes, the Δ map is cleared. The dark reference is D.pdb for TorchRef difference refinement, otherwise the residue's other alternative conformers, otherwise the starting coordinates. The banner shows the live difference CC.
- **Repulsion.** Non-bonded repulsion is off by default, so you can pull atoms on top of each other. Tick *atoms repel* to switch it on.
- **Building.** Alternative conformers, rotamers ranked by density, mutate, pepflip, adding residues at either terminus, renumbering, deleting (the Delete tool stays on until Esc: click one residue, atom (Shift) or side chain (Alt) after another), waters (W, or *Find water sites*), ions, ligands from a CIF that contains coordinates, occupancy/B, undo/redo, save.
- **Peaks tab.** Lists the strongest ± difference peaks with their nearest atom, after symmetry mapping. Click a peak to go there.
  Each peak carries its rank among all peaks of that sign in the cell ("15th of 560 above 3.5σ").
- **Tours.** A tour is a list of stops, each a saved view (centre, rotation, zoom, slab, visible molecules and maps with their
  levels, labels and distances) plus a short text. Claude builds one with `tour_add` and `tour_save`. You can step through it
  with ◀ ▶ in the Display tab. A saved tour is a session manifest (see below) that opens on its first stop: share the file,
  or write it next to the data on a cluster (`tour_save path=host:/…`), and opening it (*Open…*, `tour_load`,
  `load_session`, the command line) opens the models and maps that are not open yet. Older tour files still open.
  Single views can be saved with `save_view` / `restore_view`.
- **Publication figures without scripting.** Click the atoms that matter (they get labels), press *Figure…* and *Make
  figure*. *Preview* in the toolbar shows the view as the figure will look (white, figure look, placed labels;
  maps stay mesh and become surfaces in the figure). The *figure look* (on by default, for the render only) draws the main chain of stick models as cartoon and only
  the residues within 5 Å of the labelled atoms; your view stays as it is. The dialog also takes levels, legend text and
  the PyMOL option, and the *Folder* figures go to (remembered for the data in `.moorlight/settings.json`; Claude's
  figures and tour exports use it too). In the panel: click a molecule's colour square to change its carbon colour; *Show only near* / *Show
  all* / *H-bonds* act on the clicked atoms; the tour box has *Export figures…* (one figure per stop). Clicked labels and
  Distance-tool lines are kept in saved views and tour stops.
- **Publication figures.** *Figure…* (or the `figure` command) renders the current view at journal size (89, 120 or 183 mm,
  or a 16:9 slide; 300 or 600 dpi): orthographic, on white, maps as nested transparent surfaces at 1, 1.5 and 2.25 × the
  map's level (weaker levels more transparent), cut to within 2 Å of the shown atoms. It writes `figures/<name>.png`, a
  plain PNG, an SVG with the labels as editable text, `<name>_uncarved.png`, the settings (`<name>.json`) and a draft
  legend with maps, levels, resolution and carving. It warns when carving hides density stronger than the lowest level.
  Labels are placed next to their atoms where they cover least (other labels, atoms, the image edge), in paper style
  (Glu204, Zn, W721, RBD), with leader lines when they sit farther out.
  `figure_tour` makes one figure per tour stop, named after the stop, with the stop's text in its legend; `pymol=true`
  writes a PyMOL script with the same view, levels and carving.
- **Claude tab.** A chat running headless Claude Code with every viewer command as a tool. Each message carries your current view (visible maps and levels, centre, selected atoms), so "this map" means what you're looking at. Claude can take screenshots of the view. The *shell* box lets it run commands such as TorchRef refinements; it's off by default.

**Ribbon and quick access.** The toolbar is an Office-style ribbon. The tabs *File* (open, save model, save session),
*Build* (residue: alternative conformer, rotamers, mutate, pepflip; chain: add residue, delete, renumber; water, ion or
ligand at the screen centre), *Refine* (the *Reciprocal* | *Real space* switch; triple, zone, sphere; fix atoms; update
phases) and *Figure* (distance; preview, figure) show their tools as buttons in captioned groups below the tab row, each
with its key. The tab holding the active tool is lit. Double-click a tab to collapse the ribbon to its tab row; a tab
then opens its tools over the view until you pick one. The quick access row (top right, next to help) holds undo, redo and the tools
you add with a right-click on a ribbon button (right-click a quick button to remove it). Quick tools, the last tab and
the collapsed state are kept for you in `~/.moorlight/ui.json` (`set_quick_tools`, `set_ribbon`), so every viewer opens
the same way.

**Mouse, trackpad or touch.** The viewer tells from what you use which controls apply. A mouse gets the Coot-style
controls (left drag rotates, middle or Ctrl/⌘ drag translates, right drag zooms, one wheel notch = 0.1 σ). A trackpad
and a touch screen get the controls of shared pages: on a trackpad two-finger scrolling changes the level in proportion
to the scroll, pinch zooms and two-finger click-drag translates; on a touch screen one finger rotates, two fingers pinch
and translate, tap is a click and double-tap centres. Press `?` for keys and the controls in use; it also lets you fix
the choice.

**Side panel.** The side panel is always a column on the right of the view; only whether it is shown changes. It
starts shown when the window is wider than tall and hidden when it is taller than wide (a portrait phone or a narrow
browser pane). The » button at the right end of the toolbar (or the `\` key) hides it and gives the view the whole
width; « brings it back. A choice made with the button is remembered per browser, separately for landscape and portrait
windows.

## Sessions: process on a cluster, look locally

A session manifest (`*.moorlight.json`) says what to open and how to show it: models with names, colours and
visibility; maps with their columns (`F*W` weights such as `dF*W_InVa`), kind, name, contour level (in σ, or absolute
as in Coot), radius, visibility and blur / sharpening B (`b_blur`); restraint dictionaries; the view; tour stops; and the data for reciprocal-space
refinement. Paths in it are relative to the manifest, so a pipeline on a cluster writes one next to its results and
it opens locally or over SSH the same way:

```bash
moorlight cluster:/data/.../run1/session.moorlight.json     # files fetched over SSH as needed
moorlight cmd load_session path=run1/session.moorlight.json replace=true
moorlight cmd save_session path=cluster:/data/.../run1/review.moorlight.json   # the current state, written back
```

Writing one needs only the standard library (Python >= 3.6), so it runs in any cluster environment:

```python
from moorlight.manifest import Manifest
m = Manifest("ligand site", folder="/data/.../run1")
m.model("model.pdb", name="dark model")
m.map("maps/difference_map.mtz", f="dF*W_InVa", phi="PHDELWT", kind="diff",
      name="45 ps: observed", level_abs=0.004, visible=True, radius=14)
m.refinement(data="dark.mtz", columns="F,SIGF")       # only if reciprocal-space refinement should use these data
m.view(center=(12.0, 4.5, -8.2))
m.write("session.moorlight.json")
```

A script can add tour stops too (`m.stop("site 1", "text", center=(…), maps=["45 ps: observed"])`: the maps and
models named are shown there, the manifest's others hidden); the manifest then opens on the first stop. Or write the
JSON directly; [moorlight/manifest.py](moorlight/manifest.py) lists every field. *Open…* opens
manifests like any file, Moorlight tour files open the same way, and a file that cannot be read is reported while the
rest loads. An MTZ holding several observed data sets (dark and light in a difference file) is never picked for
reciprocal-space refinement on its own; name the data and columns in the manifest or with `set_refinement_options
data= columns=`.

## Kinetic tab: data along a delay axis

For time-resolved data: a set of MTZs (one per delay, plus the dark) becomes a delay series of difference maps,
traces of a site against delay, and a view of a kinetic refinement run.

- **Data sets** (Kinetic > Add data…): MTZs with observed F/SIGF (or I/SIGI), one by one or every file of a folder
  matching a pattern, with delays from the file names (`3p5ps`, `45ps`, `2ns`), from a CSV (a name or state column
  and `delay` with a unit, `delay_ps` or `delay_fs` / `delay_median_fs`) or typed in the panel. One data set is the
  reference (the dark); a file named dark / negative / reference is chosen if none is set.
- **Difference maps**: TorchRef's, exactly as `torchref.difference-map` makes them without a light model: dF after
  TorchRef's scaling of each data set against the reference, on the phases of a model fitted to the reference data,
  weighted by TorchRef's W_InVa or W_Q (or not). The scaler's bulk-solvent term can be switched off (crystals whose
  voids are modelled atom by atom). Results are cached in `<workdir>/.moorlight/kinetic/`; unchanged inputs are not
  computed again.
- **Data set list**: every row is its difference map: the tick shows it as in the Maps list (all unticked to start),
  ▸ opens the map's controls and the data set's name, delay, whether it is in the series / traces / decomposition,
  its κ² and removal; the heading folds the list.
- **Layout**: every section of the Kinetic tab (Data sets, Difference maps, Delay series, Mixed model, Refine,
  Kinetic run, Site trace) is a block that folds on its heading; which ones are open is remembered per browser. The
  Delay series block starts with the group it shows (a picker: each group with its number of maps and its reference).
- **Groups of data sets**: as the experiments of TorchRef's kinetic refinement (`{experiment: [dark, light, ...]}`,
  e.g. a scan against its dark and the 3.5 ps and 45 ps light/dark pairs each against their own dark). Each group has
  its own reference (● on a row), difference maps (against that reference, with the same TorchRef pipeline) and delay
  series; one is current (click its name): the slider, steps, morph, traces, decomposition and the calc / residual
  views act on it, and a kinetic run's selection switches to the group of the data set it picks. A group's heading
  folds it away (▾), its tick shows or hides all its maps (half-ticked when some are shown), double-click the name to
  rename it; a data set moves to another group from its details. *New group*
  makes one (Add data… fills the current group), `kinetic_add_data group=` adds straight into one. With several groups
  the maps' names carry the group. Each group uses a mixed model (the current one, or its own: *mixed* in the Refine
  section) with its own phases and view. A session file keeps the groups with TorchRef's layout
  (`kinetic.groups`, reference first); a run's `history.json` groups can be pasted in as they are.
- **Map combinations** (`map_combine`): a new map Σ wᵢ·mapᵢ, e.g. the 45 ps difference minus the 3.5 ps one
  (`terms [[45 ps map, 1], [3.5 ps map, -1]]`). Maps with Fourier coefficients are combined on them (each with its own
  phases, on the union of their reflections), so the result is again a map with amplitudes and phases; others on
  their grids. Its noise SD comes from the inputs' sigmas: independent data sets add in quadrature, a reference shared
  by several terms counts once with their summed weight (two scan maps: less than quadrature). It takes the series
  level in noise SD.
- **Delay series**: one map at a time, stepped with the slider, ◀ ▶, `[` `]` or Play. The series pointer (slider,
  current delay, highlighted row and trace point) follows maps ticked in any list; unticking the current one moves it to
  the nearest map still shown. A level set on any series or run map (scroll wheel, slider, ±) becomes the series
  level, so every delay keeps it. Stepping moves the map selection with it: the ● (the map the scroll wheel and ± set)
  and an open data set row follow the current delay.
- **Morph** (checkbox next to Play): steps and Play blend from one delay to the next, showing the density
  (1 − t)·map_i + t·map_j in 8 frames per step; the slider then also stops between delays to show the blend and
  settles on the nearest delay when released. With a smoothing kernel instead of linear (tophat, triangle, Gaussian,
  Hann; a half-width or σ in steps, ps or decades of delay), every frame is the series averaged with weights
  K(distance / width), also on the delays themselves, and the smoothed map stays on screen while stepping, playing
  and scrubbing. The frame is a map of its own, the **morph map** (`kinetic_morph`), shown under the player and in the
  Maps list with the usual controls (●, level, blur, close); each frame replaces its density in place, so a blur set
  on it stays. Its level is the series level: its noise is the maps' noise averaged with the same weights, so a level
  in noise SD is the same absolute contour as on the series maps (the averaged map's own noise is lower). Unticking
  morph removes it and shows the series map at the pointer (`kinetic_morph_off`).
- **Contour scale** (next to the level): *noise SD* from the reciprocal-space sigmas (trusted as they are), *map rms*
  (each map's own rms, Coot's σ) or *× dark rms* (the rms of the reference's density, |Fo_dark| on the same phases
  with the same weight). One level applies to the series, run and decomposition maps; switching the scale converts
  the level so the shown contour stays put (at 3.47 ps in the 40k scan: ±4 noise SD = ±2.99 map rms = ±0.119 × dark
  rms). Each map's row shows its level in all three.
- **κ from half-sets** (off by default): scales each data set's sigmas by κ measured from its `<name>_half1.mtz` /
  `<name>_half2.mtz`, for merges whose sigmas are not trusted; a manifest can give `kappa2` per data set.
- **Trace site** (`T`, then click an atom): the mean of every series map in a sphere at the atom, in noise SD, with
  the error of that sphere mean from SIGdF, plotted against delay (linear or log axis) and fitted with an
  error-function step, an exponential decay with a plateau, or both. Clicking a point shows that delay's map.
- **Mixed models**: session objects, as models and maps are: a dark model and one or more lights, each light with
  its own fraction αᵢ (e.g. two intermediates), F_mix = F_dark + Σ αᵢ·(F_lightᵢ − F_dark). **Models** lists them as
  parents of their models: the mixed model's row (▾ folds it, a tick showing or hiding all its models, its name, ⧉
  **Duplicate** (a new mixed model with the same models, fractions and freezes; no model is copied, e.g. to try other
  fractions or another group), PDB, ×)
  with its dark and its lights as model rows under it, each light with its own **α**, **❄** (frozen in refinement)
  and **⊖** (drop it from the mixed model; the model stays); a model in a mixed model is listed there rather than
  again at the top. Any number can exist and they can share models; one is current (click its name). Double-click
  a model's or a mixed model's name to rename it (model names must differ: sessions find models by name). **New mixed
  model** makes one from the dark state (else the phase model) and a copy of it as the light; **New light copy**
  (Kinetic tab) adds a further light, a copy of the dark with its own fraction. **D** sets the current mixed model's
  dark (also difference refinement's reference), **L** adds a model as a further light. **PDB** writes it as one
  model with alternative conformers (where lights differ from the dark: the dark's conformers at occupancy × (1 − their
  αs), each light's as further altlocs at × its α). The dark defaults to the phase model, since the difference maps'
  F_dark is computed from it (another dark is allowed, with a note). Saved with the session (`mixtures`, with
  `lights`; older files with one `light` and `alpha` still open).
- **Refine** (Kinetic tab, under the mixed model): difference refinement of a mixed model against a group's data: its
  reference (dark data) and one of its data sets (light data), e.g. the lights against the 3.5 ps pair. **group**,
  **data set** and **mixed** choose them (defaults: the current group, the data set at its pointer, the group's mixed
  model; another mixed model chosen becomes the group's). All lights refine together at their fractions (TorchRef's
  ModelCollection), each with its own restraints. *Reciprocal* is TorchRef's collection difference refinement
  (`torchref.cli.collection_difference_refine`: the dark and light models in a ModelCollection at fractions
  (1 − α, α), the two data sets scaled jointly, a CollectionScaler, the difference target with the light's geometry
  and ADP restraints and the dark/light similarity, in blocks with difference weights 5, 3, 2 and the scale and
  solvent refitted after each); it runs in the background and the models update after each block. *Real* fits the
  light to that data set's observed difference map (the difference target, live). What refines: **xyz**, **B**,
  **occupancy** (atoms below full occupancy, e.g. altlocs) and **α** (B, occupancy and α in reciprocal space), an
  optional **subset** (ticked: the labelled atoms, their residues or residues within N Å of them; unticked: every
  atom), and the mixed model's
  components: **❄** on its dark / light rows freezes one (default: the dark frozen; an unfrozen dark is refined
  against its own data with its own restraints; real space refines one light, the only unfrozen one). **Accept**
  keeps it (the fractions too) and the calc / residual maps follow, **Reject** puts the models back (also by undo).
  **Maps** (for the chosen group and data set, each a map of its own, listed under the buttons as map rows): **Δobs**
  (the data set's own difference map), **Δcalc** (the mixed model's calculated difference |F_mix| − |F_dark|, with the
  observed one's weight and phases), **Residual** (Δobs − Δcalc) and **Fcalc** (F_mix, a density map); Δobs, Δcalc and
  the residual share the series level in noise SD (same absolute contour), and Δcalc, residual and Fcalc follow the
  mixed model (fractions, refined lights). A data set's own map has no ×: it goes with its data set.
  **Extrapolated** makes TorchRef's extrapolated light-state maps of that data set (`write_results_mtz` of
  `collection_difference_refine` with the dark and the chosen light at fractions (1 − α, α) and the joint scaler):
  *shrunk* (FWT: the extrapolated amplitudes shrunk toward Fo_dark by each reflection's signal fraction; shown),
  *phased* (phase-aware, unshrunk) and *scalar* ((Fo_light − (1 − α)·Fo_dark) / α), each 2Fext − Fc with its own
  scale fit, at the light's α (with several lights, choose which); cached by models and data (after a refinement
  the button makes new ones). **Component** is the map of one light of the mixed model on its own: F_k =
  (|Fo_light|·e^{iφ_mix} − w_dark·|Fo_dark|·e^{iφ_dark} − Σ_{i≠k} w_i·Fc_i) / w_k, the light data with the dark
  (observed, on the dark model's phases, so the dark model's own errors cancel) and the other lights (their Fcalc,
  each scaled alone by the joint scaler) taken out (TorchRef's jointly scaled data, ModelCollection and
  CollectionScaler); with one light it equals TorchRef's phase-aware extrapolation (FEXT_PHASED). With it comes
  *component − model* (F_k − Fc_k: where that light's model and the data disagree). Only
  α × the shift is well determined: refining α with B free can run away, so hold the fractions unless something
  anchors them. Commands: `kinetic_refine` (group, dataset, mixture), `kinetic_refine_accept`, `kinetic_refine_reject`,
  `kinetic_refine_cancel`, `kinetic_view_show`, `kinetic_residual`, `kinetic_fcalc_map`, `kinetic_extrapolate`, `mixture_set freeze_dark /
  freeze_light component`.
- **Kinetic run** (Open run…): a kinetic refinement folder (`history.json`, `predictions.npz`, `dark.pdb`,
  `species_<X>.pdb`): its models, scheme, time constants and activations, the populations of every data set, and per
  data set the observed difference, the model's predicted difference and the residual (on the dark model's TorchRef
  phases), with the explained share of the signal. A trace from the run plots observed against model. The run's
  selection and the delay series' pointer follow each other by data set name, and the run's map has the Maps list's
  controls.

- **Decomp** (side tab, or Decomp in the Kinetic ribbon): one expandable section per method, so far **SVD**:
  singular value decomposition of the delay series or of a run's
  observed or residual maps, whole cell or only the density near the labelled atoms, each map in its own noise units.
  The singular values are compared with the same SVD of simulated errors drawn from the maps' sigmas (the shared dark's
  error included), scaled so its trailing half matches the data; the scale says whether the sigmas are too small. Time
  courses of the components against delay, and the map of any component, contoured in noise SD.
- Component maps have the same controls as the Maps list (show, level, blur, close) and are shown like any other map.
- The Kinetic tab's maps start hidden: computing the series or opening a run shows nothing until a delay or data set is
  picked; the series and the run then show one map at a time.
- Unticked data sets stay loaded but leave the series, traces and SVD. *Hide all* (Maps heading) hides every map.

- **Analysis** (side tab, after Fiji): **Sites** (as the ROI Manager): named regions, from the labelled atoms (one site,
  or one per atom) or a point, each with a radius. **Measure** (as Set Measurements + Multi Measure on a stack):
  mean (with its error), integral, min, max, positive and negative integral of every site in every map of the delay
  series or of the kinetic run (observed and model), in the Kinetic tab's contour scale, with an optional fit.
  **Results**: an index of tables, each with versions (Rerun / Rerun with… add a version, the old ones stay), its
  parameters and command, a plot of chosen columns, a summary, a note, Save figure (PNG + SVG with matplotlib, CSV)
  and Copy CSV. Decomposition runs and tables from Claude (`analysis_put`) are results too. **Recorder** (as the Macro
  Recorder): every analysis command with who sent it; Copy as script. Kept in `<workdir>/.moorlight/analysis/`
  (index.json and a CSV per version), so it survives restarts. Commands `analysis_*` for Claude and scripts.
- Decomposition modes open at 3 × their map rms and keep their own level (not the series level).

All of it is in session manifests: a `kinetic` block lists the data sets (paths, delays, the reference), the model for
the phases, the options and a run; Moorlight computes the difference maps when the session opens. From a script:

```python
from moorlight.manifest import Manifest
m = Manifest("delay scan", folder="/data/.../run1")
m.model("dark.pdb", name="dark")
m.dataset("states/dark.mtz", reference=True)
for name, delay in states:                       # e.g. ("state_013", "3.47 ps")
    m.dataset(f"states/{name}.mtz", delay=delay, name=name)
m.kinetic(phase_model="dark", weight="W_InVa", solvent=False, level=4)
m.write("scan.moorlight.json")
```

The same as commands (`kinetic_add_data`, `kinetic_add_folder`, `kinetic_difference_maps`, `kinetic_series`,
`kinetic_trace`, `kinetic_open_run`, `kinetic_run_show`, `kinetic_svd`, `kinetic_svd_map`, `hide_maps`) for
Claude and scripts.

## Remote data over SSH

Data on a cluster or beamline machine opens without copying it by hand. *Open…* lists folders on this computer or on a
remote one: pick a remote under *Location* (or *Add a remote folder (SSH)…*: a name, the host and a start folder), click
through folders, click a model, MTZ, map, CIF or tour to open it, or *Open this folder* for a whole refinement run
(TorchRef, phenix or refmac output: only the files it uses are copied).

- Moorlight uses your own `ssh`, so `~/.ssh/config` (aliases, ProxyJump, keys, agent, Kerberos, ControlMaster) applies.
  Logins must not need typing: for a host that asks for a password or a one-time code, open a shared connection once
  in a terminal (`ssh -fN host` with ControlMaster set up; the error message gives the full command) and Moorlight
  uses it.
- One connection per host runs a small Python helper on the remote side (sent over the connection; nothing is
  installed; python 2.7 or 3 must be there). Login shells on clusters can take seconds to start; this is paid once,
  then folder listings take a fraction of a second. The connection closes when Moorlight exits or after 15 minutes
  unused.
- Files are copied to `~/.moorlight/remote/<host>/<remote path>` and fetched again only when they changed.
  `reload` fetches a changed model or MTZ again (e.g. after a refinement job on the cluster finished).
- *Save* offers the remote folder for a model opened from there (`…_coot.pdb`) and writes it back over SSH.
- Remote paths work wherever a path does: on the command line, in `moorlight cmd` and for Claude, as `host:/path`,
  `host:~/path`, `ssh://user@host:port/path`, or `name:path` for a remote added under a name (kept in
  `~/.moorlight/remotes.json`). Commands: `browse`, `open_path`, `remote_add`, `remotes_list`, `remote_remove`.

```bash
moorlight merlin:~/runs/lig42/                       # alias from ~/.ssh/config
moorlight cmd remote_add name=merlin host=merlin path=/data/user/me
moorlight cmd open_path path=merlin:runs/lig42/refined.mtz label=lig42
```

## Using it from any Claude Code session (MCP)

The viewer writes its address to `~/.moorlight/server.json`. To attach the tools to any Claude Code session:

```bash
claude mcp add moorlight -- python -m moorlight.mcp
```

Claude can then call `state`, `screenshot`, `goto`, `set_map`, `peaks`, `map_correlation`, `refine`, `add_altconf` and the other commands directly.

## Driving it from a shell or an already-running agent session

MCP servers cannot be added to a Claude Code session that is already running. The same commands are available from the shell:

```bash
moorlight cmd --list                                   # every command with its parameters
moorlight cmd state compact=true
moorlight cmd solo mol=2
moorlight cmd frame_atoms atoms='["A/381 SG", "B/901 C1"]'
moorlight cmd density_profile a="A/381 SG" b="B/901 C1" maps=3,4
moorlight cmd screenshot width=800
```

Values are read as JSON when possible (numbers, `true`, lists), otherwise as strings, and the result is printed as JSON. The viewer
is found through `--url`, `$MOORLIGHT_URL` or `~/.moorlight/server.json`, and you get an error if that file points at a viewer
that is no longer running. `moorlight --no-browser` prints `Moorlight ready: <url>` once the port is open.

Underneath is a small HTTP API:

| endpoint | |
|---|---|
| `GET /api/commands` | all commands, with descriptions and parameter types |
| `POST /api/cmd` | `{"cmd": "goto", "args": {"chain": "A", "resseq": 85}}` → `{"ok": true, "result": ...}` or `{"ok": false, "error": ...}` |
| `GET /api/state` | everything the browser needs to draw (models, maps, view, tour) |

**Atom specs.** Commands that take atoms accept `A/85 CA`, `A/85 LYS CA:B` (altloc B), `2#A/85 SG` (molecule 2), `A/85`
(residue centroid) or `{"chain": "A", "resseq": 85, "atom": "CA"}`.

**Commands for presenting and measuring:**
- **Display:** `set_molecule` (visible, colour, style, hydrogens), `solo`. The panel checkboxes use the same commands, so `state` reports what you see.
- **Framing:** `goto` (residue), `goto_atom`, `frame_atoms` (fits the atoms and lays the first pair horizontally in the screen plane), and `set_center` on an atom or the midpoint of several.
- **Measuring:**
  - `distance`, across molecules; without altlocs, every conformer pair.
  - `density_profile` along a line, with the lowest value relative to the ends.
  - `density_at_point`.
  - `density_at_atoms`, with `maps=[...]` independent of visibility.
- **Annotation:** `label_atoms`, `show_distance`, `clear_annotations`. Labels and distances are drawn into screenshots.
- **Slices:** `slice` (style `slice`/`mesh`, `atoms=[...]` for a plane through atoms, `fix`, `depth`, `thickness`, `map_id`)
  returns where the plane is and its strongest positive and negative values with the nearest atoms. Saved views and tour
  stops keep the slice.
- **Styles:** `set_molecule style=cartoon` draws the main chain as a tube with side chains as sticks from Cα (ligands,
  metals and waters in full); metal coordination is drawn as grey dashes in every style.
- **H-bonds:** `show_distance a b style=hbond` (thin blue dashes, value optional); `show_hbonds atoms=[...]` finds and draws
  the N/O contacts of residues within 3.3 Å.
- **Zone:** `show_zone atoms=[...] radius=5` draws only whole residues near those atoms (like PyMOL's `byres … within`); `clear=true` undoes it.
- **Figures:** `set_figure_dir`, `figure_preview on=true/false`, `figure` (preset, dpi, background, style, levels, carve, palette `cvd`, pymol) and `figure_tour`.
- **Screenshots:** `screenshot` waits until the view has settled and its map contours are computed. It takes `width`, `crop` and `path`.

## Claude skill: guided result tours

`moorlight --install-skill` copies the bundled `moorlight-result-tour` skill to `~/.claude/skills` (or give a directory). It tells Claude how to
walk you through results (difference maps, moving residues, waters): plan the stops from the analysis, show one map at a time, frame each target with
`goto` (residue plus ~5 Å context, depth slab), back every statement with `density_at_atoms` numbers and stop after each stop. The built-in chat uses
the same rules.

`goto` takes `radius` (Å of context around the residue, default 5; 0 = only centre) and `slab` (depth half-thickness in Å).

## Shareable pages (no server)

`moorlight-share` (or `moorlight share`) writes one self-contained HTML viewer page. It runs on a phone, as a
claude.ai artifact, or as a file opened locally. The page holds the models, their symmetry neighbours, the maps on
their own grids, and preset slice planes. The browser contours the maps itself (mesh, or an Olex2-style slice).

The page fetches nothing: three.js 0.170.0 (MIT, vendored in `moorlight/web/vendor`) is written into it and it uses
system fonts. A `--standalone` page can be sent by e-mail or messenger or deposited with a paper and opens offline in
any current browser with WebGL 2 (on an iPhone, open a link rather than a file preview). Its "About this file" section
lists the input files with SHA-256 checksums, the Moorlight version and commit, and the build time.

```
moorlight-share model.pdb maps.mtz --title "Ligand site" --center A/401 --plane "Ring=A/401 C1, A/401 C2, A/401 C3" -o page.html
moorlight-share /path/to/refinement_folder --title "Dark vs light" --center RET -o page.html   # TorchRef layouts
moorlight-share 3hs4 --center ZN --plane "Zn site=ZN" -o page.html --standalone            # PDB-REDO entry
moorlight-share again page.spec.json --plane "Second=A/85; copies=-1,1"                     # same page, more
```

One command builds the page in a few seconds and prints what it shows (maps, the strongest difference features
near the centre, each plane with the features in it). Atom specs also take residue names (`RET`, `ZN C1`). Plane
options: `copies`, `toward`, `perpendicular-to`, `thickness`, `center`, `offset`, `axis`. The bundled
`moorlight-share` skill, installed with `moorlight --install-skill`, has the agent workflow.

## Notes / limits (v0.1)

- The real-space fit (no observed data) uses trilinear interpolation of the map and a simple non-bonded repulsion.
  Ramachandran restraints are not used there.
- Hydrogens are left out of refinement and follow their parent atom afterwards.
- Ligands need coordinates in the CIF (from acedrg, grade or eLBOW). There's no RDKit conformer generation yet.
- Rotamers come from the Penultimate library (modal χ values), ranked by mean density at the side-chain atoms.
