"""Session state and the command table shared by the UI, the HTTP API and the MCP tools."""
from __future__ import annotations

import asyncio
import base64
import glob
import inspect
import json
import os
import re
import threading
import time
import uuid

import gemmi
import numpy as np
from scipy.spatial import cKDTree

from . import edit
from .maps import XMap, detect_columns, check_columns, guess_kind, label_tells_kind, split_weight, DEFAULT_VISIBLE
from .model import BondOrders, Molecule
from .remote import Remotes, RemoteError, spec as remote_spec

from .commands import COMMANDS, command  # noqa: E402,F401  (COMMANDS is imported from here by the server)
from .kinetic import KineticMixin  # noqa: E402
from .analysis import AnalysisMixin  # noqa: E402
from .mixture import MixtureMixin  # noqa: E402
from .diffrefine import DiffRefineMixin  # noqa: E402


RES = {"chain": ("string", "chain id"), "resseq": ("integer", "residue number")}
RANGE = {"chain": ("string", "chain id"), "start": ("integer", "first residue number"),
         "end": ("integer", "last residue number (inclusive)")}
MOL = {"mol": ("integer", "molecule id (default: active molecule)")}
ATOM_SPEC = ("atom spec: 'A/85 CA', 'A/85 LYS CA:B' (altloc B), '2#A/85 SG' (molecule 2), 'A/85' (residue centroid), "
             "or {chain, resseq, atom, altloc, mol}")
MAPS = {"maps": ("array", "map ids (default: the visible maps)")}
UI_FILE = os.path.expanduser("~/.moorlight/ui.json")      # viewer preferences of this user (all data, all viewers)
DEFAULT_QUICK_TOOLS = ["refine_triple", "refine_zone", "rotamers", "flip", "btn-water", "btn-clear-labels"]
RIBBON_TABS = ("file", "build", "refine", "figure", "kinetic")


def parse_atom_spec(spec):
    """'A/85 CA', 'A/85A LYS CA:B', '2#A/85/SG', 'A 85 CA' or a dict -> dict(mol, chain, resseq, icode, atom, altloc)."""
    if isinstance(spec, dict):
        d = dict(spec)
        d.setdefault("resseq", d.pop("res", None))
        return {"mol": d.get("mol"), "chain": str(d["chain"]), "resseq": int(d["resseq"]),
                "icode": (d.get("icode") or "").strip(), "atom": d.get("atom") or d.get("name"),
                "altloc": d.get("altloc") or None}
    t = str(spec).strip()
    mol = None
    m = re.match(r"^(\d+)\s*#\s*(.*)$", t)
    if m:
        mol, t = int(m.group(1)), m.group(2)
    if "/" in t:
        chain, rest = t.split("/", 1)
        toks = rest.replace("/", " ").split()
    else:
        toks = t.split()
        chain, toks = (toks[0], toks[1:]) if toks else ("", [])
    if not chain or not toks:
        raise ValueError(f"cannot read atom spec {spec!r}; use e.g. 'A/85 CA', 'A/85 LYS CA:B' or '2#A/85 SG'")
    m = re.match(r"^(-?\d+)([A-Za-z]?)$", toks[0])
    if not m:
        raise ValueError(f"bad residue number in atom spec {spec!r}")
    atom, alt = None, None
    rest = toks[1:]
    if rest:
        a = rest[-1]                       # [resname] atom[:altloc]
        if ":" in a:
            a, alt = a.split(":", 1)
        atom = a
    return {"mol": mol, "chain": chain.strip(), "resseq": int(m.group(1)), "icode": m.group(2),
            "atom": atom, "altloc": alt or None}


def _device_name(dev):
    return {"mps": "Metal (GPU)", "cuda": "CUDA (GPU)", "cpu": "CPU"}.get(dev.type, str(dev))


def _is_model_cif(path):
    """mmCIF with atom coordinates (a model), not only a restraint dictionary."""
    try:
        doc = gemmi.cif.read(path)
        return any(b.find_value("_atom_site.id") is not None or b.find_loop("_atom_site.id") for b in doc)
    except Exception:
        return False


def _file_kind(name, is_dir):
    """What the Open dialog shows a file as (None: nothing Moorlight opens)."""
    if is_dir:
        return "folder"
    low = name.lower()
    for ext, kind in (((".pdb", ".ent"), "model"), ((".cif", ".mmcif"), "cif"), ((".mtz",), "mtz"),
                      ((".map", ".ccp4", ".mrc"), "map"), ((".json",), "session")):
        if low.endswith(ext):
            return kind
    return None


def _looks_like_difference_map(path, ccp4):
    """Guess whether a CCP4 map is a difference map: name hint, else mean ~ 0 with comparable positive and negative extremes."""
    import re
    base = os.path.basename(path).lower()
    if re.search(r"(^|[_\-.])(ded|diff|difference|fofo|fo-fo|fofc|mfo-dfc|delfwt|wdf|df)([_\-.]|$)", base) \
            and not re.search(r"(^|[_\-.])(2fofc|2mfo)", base):
        return True
    a = np.asarray(ccp4.grid)
    sd = float(a.std())
    if sd == 0:
        return False
    return abs(float(a.mean())) < 0.1 * sd and a.min() < -0.5 * a.max() and a.max() > 3.5 * sd and a.min() < -3.5 * sd


class Session(KineticMixin, MixtureMixin, DiffRefineMixin, AnalysisMixin):
    def __init__(self, workdir=None, sample_rate=3.0, remotes=None):
        self.workdir = workdir or os.getcwd()
        self.sample_rate = sample_rate
        self.molecules: dict[int, Molecule] = {}
        self.maps: dict[int, XMap] = {}
        self.active_mol: int | None = None
        self.refinement_map: int | None = None
        self.cif_paths: list[str] = []
        self.bond_orders = BondOrders(self.cif_paths)
        self.view = {"center": [0, 0, 0], "zoom": 30, "selection": [], "clicked": None}
        # map slices: style 'slice' draws maps as a plane (as in shared pages) instead of mesh contours. lock: the plane
        # fixed in the molecule {center, orient} (orient: view quaternion whose z row is the plane normal), else the
        # plane faces the viewer through the centre. map: map id shown (None: the first visible map).
        self.slice = {"style": "mesh", "map": None, "lock": None, "depth": 0.0, "thickness": 0.0}
        self.preview = None        # figure preview: {saved display state, note, radius} while on
        self.rsr = None
        self.rsr_thread = None
        self.rsr_weight = 60.0
        # refinement target: "map" (density of the refinement map), "difference" (model light-dark
        # difference density vs a difference map) or "both"
        self.rsr_target = "map"
        self.rsr_diff_weight = 60.0
        self.rsr_nonbonded = False  # atoms may be pulled on top of each other unless switched on
        self.diff_map: int | None = None
        self.dark_model: int | None = None  # None: other altlocs / start coordinates are the dark state
        self.log: list[str] = []
        self.lock = threading.RLock()
        self.broadcast = lambda msg: None  # set by server
        self.pending: dict[str, asyncio.Future] = {}
        self.loop: asyncio.AbstractEventLoop | None = None
        self.views: dict[str, dict] = self._read_json("views.json", {})
        self.figure_dir = self._read_json("settings.json", {}).get("figure_dir")   # chosen figure folder (None: <workdir>/figures)
        self.tour = {"title": "", "stops": []}
        self.tour_index = -1
        self.annotations = {"labels": [], "distances": []}   # atom specs set through the API (kept in views / tour stops)
        self.remotes = remotes or Remotes()     # SSH file systems (host:/path), with a local cache of fetched files
        self._recip = None               # TorchRef refinement of a molecule against its data (reused while atoms are unchanged)
        self.rsr_space = "reciprocal"    # chosen refinement space; reciprocal needs observed data and the map target
        self.data_file = None            # MTZ with observed data for reciprocal space, when not one of the maps' files
        self.data_file_columns = None    # its observed columns ('F/SIGF'), chosen when the file has several sets
        self.session_title = ""          # title of the last session manifest opened (kept when saving)
        self._data_cols = {}             # MTZ path -> observed-data columns ('F/SIGF', ...) or None
        self.remotes.progress = lambda text: self.broadcast({"type": "status", "text": text})
        self.remotes.note = self.say
        self._kinetic_init()
        self._mixture_init()
        self._diffrefine_init()
        self._analysis_init()

    # ------------------------------------------------------------ plumbing
    def say(self, text):
        line = time.strftime("%H:%M:%S ") + text
        self.log.append(line)
        del self.log[:-300]
        self.broadcast({"type": "log", "text": line})

    def mol(self, mol=None) -> Molecule:
        mid = mol if mol is not None else self.active_mol
        if mid not in self.molecules:
            raise ValueError("no molecule loaded" if not self.molecules else f"no molecule {mid}")
        return self.molecules[mid]

    def figure_folder(self, out_dir=None, remember=True):
        """Folder for figures: out_dir (then remembered for this data, in .moorlight/settings.json), else the chosen
        one, else <workdir>/figures."""
        if out_dir:
            d = os.path.abspath(self._path(str(out_dir)))
            try:
                os.makedirs(d, exist_ok=True)
            except OSError as e:
                raise ValueError(f"cannot use {d} for figures: {e}") from None
            if remember and d != self.figure_dir:
                self.figure_dir = d
                st = self._read_json("settings.json", {})
                st["figure_dir"] = d
                self._write_json("settings.json", st)
                self.broadcast({"type": "figure_dir", "dir": d})
            return d
        return self.figure_dir or os.path.join(self.workdir, "figures")

    @command("Set the folder figures are written to (remembered for this data). Without path: back to <workdir>/figures.",
             {"path": ("string", "folder; ~ and paths relative to the work folder work")}, view_only=True)
    def set_figure_dir(self, path=None):
        if path:
            return {"figure_dir": self.figure_folder(path)}
        self.figure_dir = None
        st = self._read_json("settings.json", {})
        st.pop("figure_dir", None)
        self._write_json("settings.json", st)
        d = self.figure_folder()
        self.broadcast({"type": "figure_dir", "dir": d})
        return {"figure_dir": d}

    # ------------------------------------------------------------ viewer preferences (per user)
    def _ui(self):
        try:
            with open(UI_FILE) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return {}

    def quick_tools(self):
        q = self._ui().get("quick_tools")
        return q if isinstance(q, list) else list(DEFAULT_QUICK_TOOLS)

    def ui_prefs(self):
        """What the viewer's toolbar needs from the per-user settings (in /api/state as `ui`)."""
        ui = self._ui()
        return {"quick_tools": self.quick_tools(), "ribbon_collapsed": bool(ui.get("ribbon_collapsed", False)),
                "ribbon_tab": ui.get("ribbon_tab") if ui.get("ribbon_tab") in RIBBON_TABS else "refine"}

    def _set_ui(self, **kv):
        ui = self._ui()
        ui.update(kv)
        os.makedirs(os.path.dirname(UI_FILE), exist_ok=True)
        tmp = UI_FILE + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(ui, fh, indent=1)
        os.replace(tmp, UI_FILE)
        self.broadcast({"type": "ui", **kv})

    @command("Set the viewer's ribbon: which tab is shown and whether the ribbon is collapsed to its tab row (in the viewer: "
             "click a tab; double-click a tab to collapse or expand). Kept for this user in ~/.moorlight/ui.json, so every "
             "viewer opens the same way.",
             {"tab": ("string", "file | build | refine | figure"), "collapsed": ("boolean", "only the tab row is shown")},
             view_only=True)
    def set_ribbon(self, tab=None, collapsed=None):
        kv = {}
        if tab is not None:
            if tab not in RIBBON_TABS:
                raise ValueError(f"tab must be one of {', '.join(RIBBON_TABS)}")
            kv["ribbon_tab"] = tab
        if collapsed is not None:
            kv["ribbon_collapsed"] = bool(collapsed)
        if kv:
            self._set_ui(**kv)
        return self.ui_prefs()

    @command("Set the quick access row: the tools shown as buttons next to undo / redo above the ribbon (in the viewer, "
             "right-click a ribbon button to add it, right-click a quick button to remove it). Kept for this user in "
             "~/.moorlight/ui.json, so every viewer shows the same row. Without tools: back to the default.",
             {"tools": ("array", "tool keys in order: a tool name such as 'refine_triple', 'rotamers', 'flip', "
                                 "'distance', or a button such as 'btn-water', 'btn-phases', 'btn-figure'")},
             view_only=True)
    def set_quick_tools(self, tools=None):
        if tools is None:
            tools = list(DEFAULT_QUICK_TOOLS)
        if isinstance(tools, str):
            tools = [t.strip() for t in tools.split(",") if t.strip()]
        if not isinstance(tools, list) or len(tools) > 24 or \
                not all(isinstance(t, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,40}", t) for t in tools):
            raise ValueError("tools: a list of up to 24 tool keys such as 'refine_triple' or 'btn-water'")
        tools = list(dict.fromkeys(tools))
        self._set_ui(quick_tools=tools)
        return tools

    def _path(self, p):
        p = os.path.expanduser(p)
        return p if os.path.isabs(p) else os.path.join(self.workdir, p)

    def _input(self, p):
        """Local path of a file to read: remote files (host:/path over SSH) are fetched into the cache first."""
        if self.remotes.is_remote(p):
            return self.remotes.fetch(p)
        return self._path(p)

    def _origin(self, local):
        """Where a loaded file came from: its remote path, or the local path."""
        return (self.remotes.origin(local) or local) if local else local

    def _can_open(self, p):
        """A file listed in a tour or view that can be opened: an existing local file, or a remote path."""
        return self.remotes.is_remote(p) or os.path.exists(self._path(p))

    def push_model(self, m: Molecule):
        self.broadcast({"type": "model", "mol": m.to_json()})

    def push_maps(self):
        self.broadcast({"type": "maps", "maps": [x.info() for x in self.maps.values()],
                        "refinement_map": self.refinement_map})

    def _require_no_rsr(self):
        if self.rsr is not None:
            raise RuntimeError("a refinement is in progress: accept (Enter) or reject (Esc) it first")

    def _edited(self, m, msg):
        self.push_model(m)
        self.say(msg)
        return msg

    # ------------------------------------------------------- atoms and maps
    def atoms(self, spec, mol=None, all_altlocs=True):
        """Resolve an atom spec -> (Molecule, [atom indices]). A residue spec gives its heavy atoms. Without an altloc all
        conformers match (all_altlocs) or only the first one (blank or lowest altloc)."""
        d = parse_atom_spec(spec)
        m = self.mol(d["mol"] if d["mol"] is not None else mol)
        res = [i for i, k in enumerate(m.keys) if k[0] == d["chain"] and k[1] == d["resseq"] and k[2] == d["icode"]]
        if d["atom"] and res and d["atom"] == m.info[res[0]][3] and not any(m.keys[i][3] == d["atom"] for i in res):
            d["atom"] = None                  # 'A/85 LYS': a residue name, not an atom
        idx = [i for i in res if (m.keys[i][3] == d["atom"] if d["atom"] else m.elements[i] != "H")
               and (d["altloc"] is None or m.keys[i][4] in (d["altloc"], ""))]
        if not idx:
            raise ValueError(f"no atom matches {spec!r} in molecule {m.id} ({m.name})")
        if d["altloc"] is None and not all_altlocs:
            alts = sorted({m.keys[i][4] for i in idx} - {""})
            idx = [i for i in idx if m.keys[i][4] in ("", alts[0] if alts else "")]
        return m, idx

    def point(self, spec, mol=None):
        """Coordinates of an atom spec (first conformer) or residue centroid; a list of specs gives their centroid."""
        if isinstance(spec, (list, tuple)) and spec and not isinstance(spec[0], (int, float)):
            return np.mean([self.point(s, mol) for s in spec], axis=0)
        if isinstance(spec, (list, tuple)):
            return np.asarray(spec, float)
        m, idx = self.atoms(spec, mol, all_altlocs=False)
        return m.xyz[idx].mean(0)

    def map_list(self, maps=None):
        """Map ids (list, '3,4' or single) -> XMap list; default: visible maps (all maps if none is visible)."""
        if maps is None or maps == []:
            out = [x for x in self.maps.values() if x.visible]
            return out or list(self.maps.values())
        if isinstance(maps, (str, int)):
            maps = str(maps).replace(",", " ").split()
        out = []
        for i in maps:
            if int(i) not in self.maps:
                raise ValueError(f"no map {i}; maps: {sorted(self.maps)}")
            out.append(self.maps[int(i)])
        return out

    @staticmethod
    def sigma(x, xyz):
        return round(float((x.value_at(xyz) - x.mean) / x.rms), 2)

    @staticmethod
    def map_key(x):
        return f"[{x.id}] {x.name}"

    def _read_json(self, name, default):
        try:
            with open(os.path.join(self.workdir, ".moorlight", name)) as fh:
                return json.load(fh)
        except Exception:
            return default

    def _write_json(self, name, data):
        d = os.path.join(self.workdir, ".moorlight")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name), "w") as fh:
            json.dump(data, fh, indent=1)

    def run(self, name, args, source=None):
        """Execute a command synchronously (called in a worker thread). source: who sent it (ui, claude, ...)."""
        if name not in COMMANDS:
            raise ValueError(f"unknown command {name}")
        spec = COMMANDS[name]
        fn = spec["fn"]
        sig = inspect.signature(fn)
        clean = {k: v for k, v in (args or {}).items() if k in sig.parameters and v is not None}
        with self.lock:
            self.cmd_source = source
            return fn(self, **clean)

    # ----------------------------------------------------------- awaiting UI
    def ask_client(self, kind, payload, timeout=10):
        """Request something from the browser (e.g. a screenshot) and wait for the reply."""
        if self.loop is None:
            raise RuntimeError("no event loop")
        rid = uuid.uuid4().hex
        fut = asyncio.run_coroutine_threadsafe(self._ask(rid, kind, payload, timeout), self.loop)
        return fut.result(timeout + 1)

    async def _ask(self, rid, kind, payload, timeout):
        f = self.loop.create_future()
        self.pending[rid] = f
        self.broadcast({"type": kind, "id": rid, **payload})
        try:
            return await asyncio.wait_for(f, timeout)
        finally:
            self.pending.pop(rid, None)

    def reply(self, rid, data):
        f = self.pending.get(rid)
        if f and not f.done():
            f.set_result(data)

    # ================================================================ state
    @command("Describe what the user currently sees: molecules, maps (visible, contour level), view centre "
             "and nearest residue, selected atoms, refinement in progress, fixed atoms, recent log. compact=true gives one line "
             "per molecule and map.", {"compact": ("boolean", "one line per molecule / map")}, view_only=True)
    def state(self, compact=False):
        if compact:
            v = self.view
            return {"molecules": [f"{m.id}: {m.name} {'visible' if m.visible else 'hidden'}{' ACTIVE' if m.id == self.active_mol else ''}"
                                  f" {len(m.keys)} atoms" for m in self.molecules.values()],
                    "maps": [f"{x.id}: {x.name} | {x.source} | {x.kind} | {'visible' if x.visible else 'hidden'} | "
                             f"{x.level_sigma:g}σ{' | R' if x.id == self.refinement_map else ''}" for x in self.maps.values()],
                    "view": {k: v.get(k) for k in ("center", "zoom", "slab")},
                    "views": list(self.views), "tour": f"{self.tour_index + 1}/{len(self.tour['stops'])}" if self.tour["stops"] else None,
                    "slice": self.slice if self.slice["style"] == "slice" else None}
        out = {"workdir": self.workdir, "molecules": [], "maps": [], "view": {}}
        for m in self.molecules.values():
            chains = [(ch.name, len(ch)) for ch in m.st[0]]
            out["molecules"].append({"id": m.id, "name": m.name, "path": self._origin(m.path), "atoms": len(m.keys),
                                     "visible": m.visible, "active": m.id == self.active_mol,
                                     "chains": chains, "fixed_atoms": len(m.fixed),
                                     "spacegroup": m.st.spacegroup_hm, "undo_depth": len(m.undo_stack)})
        for x in self.maps.values():
            i = x.info()
            i["refinement_map"] = x.id == self.refinement_map
            out["maps"].append(i)
        v = dict(self.view)
        c = v.get("center")
        if c and self.molecules and self.active_mol in self.molecules:
            m = self.mol()
            if len(m.xyz):
                d, i = cKDTree(m.xyz).query(c)
                k = m.info[i]
                v["nearest_atom"] = f"{k[0]}/{k[1]}{k[2]} {k[3]} {k[4]}{(':' + k[5]) if k[5] else ''} ({d:.1f} Å)"
        sel = v.get("selection") or []
        if sel and self.active_mol in self.molecules:
            m = self.mol()
            v["selection_atoms"] = [self._atom_label(m, i) for i in sel if i < len(m.info)]
        out["view"] = v
        out["refinement_settings"] = self.rsr_settings()
        out["slice"] = self.slice
        out["figure_dir"] = self.figure_folder()
        if self.rsr is not None:
            out["refinement"] = {"running": True, "moving_atoms": len(self.rsr.moving_mol),
                                 "altloc": self.rsr.altloc, **self.rsr.geometry_stats()}
        out["log"] = self.log[-15:]
        out["views"] = list(self.views)
        if self.tour["stops"]:
            out["tour"] = {"title": self.tour["title"], "stops": len(self.tour["stops"]), "current": self.tour_index}
        return out

    @staticmethod
    def _atom_label(m, i):
        k = m.info[i]
        return f"{k[0]}/{k[1]}{k[2]} {k[3]} {k[4]}{(':' + k[5]) if k[5] else ''}"

    @command("Take a screenshot of the 3D view, with atom labels and distances drawn in. Returns the path of a PNG file you can "
             "Read. By default it waits until the view has stopped moving and the map contours for it are computed.",
             {"width": ("integer", "output width in pixels (default: as on screen, at most 1000)"),
              "crop": ("array", "[x, y, w, h] as fractions of the view, e.g. [0.2, 0.1, 0.6, 0.8]"),
              "wait": ("boolean", "wait for pending map contours (default true)"),
              "labels": ("boolean", "draw labels and distances (default true)"),
              "path": ("string", "output PNG path (default .moorlight/screenshots/)")}, view_only=True)
    def screenshot(self, width=None, crop=None, wait=True, labels=True, path=None):
        data = self.ask_client("screenshot_request", {"width": width, "crop": crop, "wait": wait, "labels": labels},
                               timeout=120 if wait else 15)
        if not isinstance(data, str) or "," not in data:
            raise RuntimeError(f"screenshot failed: {data}")
        png = base64.b64decode(data.split(",", 1)[1])
        d = os.path.join(self.workdir, ".moorlight", "screenshots")
        os.makedirs(d, exist_ok=True)
        p = self._path(path) if path else os.path.join(d, time.strftime("view_%Y%m%d_%H%M%S.png"))
        with open(p, "wb") as fh:
            fh.write(png)
        return p

    # ============================================================= figures
    @command("Publication figure of the current view: maps as nested transparent surfaces (weaker levels more "
             "transparent), cut to the shown atoms (carve), on white, orthographic, at journal size. Writes <name>.png "
             "(labels drawn in), <name>_plain.png, <name>.svg (labels as editable text), <name>_uncarved.png, "
             "<name>.json (to make it again) and <name>_legend.md (draft legend with levels and carving); "
             "pymol=true adds a PyMOL script with the same view. Returns the paths and warnings, e.g. density that "
             "carving hides.",
             {"name": ("string", "file name stem (default: figure_<time>, or the tour stop's name)"),
              "preset": ("string", "single (89 mm, default), one-and-half (120 mm), double (183 mm), slide (16:9)"),
              "width_mm": ("number", "width in mm (overrides the preset)"),
              "aspect": ("number", "width / height (default: as on screen; slide: 16/9)"),
              "dpi": ("integer", "dots per inch (default 300)"),
              "background": ("string", "white (default), black or transparent"),
              "style": ("string", "surfaces (default), slice (the current slice plane) or none (no maps)"),
              "maps": ("array", "map ids (default: the visible maps)"),
              "levels": ("array", "sigma levels for every map (default: each map's level x 1, 1.5, 2.25)"),
              "carve": ("number", "show density within this many Å of the shown atoms (default 2; 0: no carving)"),
              "uncarved": ("boolean", "also write the uncarved image (default true when carving)"),
              "palette": ("string", "standard (green/red) or cvd (blue/orange, readable with red-green colour blindness)"),
              "font_pt": ("number", "label size in points (default 7)"),
              "title": ("string", "figure title for the legend"),
              "text": ("string", "what the figure shows, for the legend (default: the tour stop's text)"),
              "out_dir": ("string", "folder (default: the chosen figure folder, else <workdir>/figures); remembered"),
              "pymol": ("boolean", "also write a PyMOL script and cut maps"),
              "look": ("boolean", "figure look (default true): only for the render, main chain of stick models as "
                                  "cartoon and only residues near the labelled atoms (or the centre); off: as on screen"),
              "look_radius": ("number", "Å around the labelled atoms for the figure look (default 5)"),
              "opacity": ("array", "surface opacities, outer (weakest level) to inner, e.g. [0.1, 0.2, 0.3] (default: "
                                   "density maps 0.12, 0.2, 0.32; difference maps 0.22, 0.38, 0.6)")}, view_only=True)
    def figure(self, name=None, preset="single", width_mm=None, aspect=None, dpi=300, background="white",
               style="surfaces", maps=None, levels=None, carve=2.0, uncarved=None, palette="standard", font_pt=7.0,
               title=None, text=None, out_dir=None, pymol=False, look=True, look_radius=5.0, remember=True, opacity=None):
        """look: only while rendering, draw the main chain of stick models as cartoon and only residues within
        look_radius of the labelled atoms (or of the centre); the view is restored afterwards."""
        if self.preview is not None:          # figure preview on: the look is already applied
            return self._figure(name, preset, width_mm, aspect, dpi, background, style, maps, levels, carve, uncarved,
                                palette, font_pt, title, text, out_dir, pymol, self.preview["note"], remember, opacity)
        saved, note = self._apply_look(look_radius) if look else ({}, None)
        try:
            return self._figure(name, preset, width_mm, aspect, dpi, background, style, maps, levels, carve, uncarved,
                                palette, font_pt, title, text, out_dir, pymol, note, remember, opacity)
        finally:
            self._restore_look(saved)

    def _apply_look(self, radius):
        """Figure look: stick models get a cartoon main chain, only residues within `radius` of the labelled atoms (or
        of the centre) are drawn. Returns (saved display state, note for the legend)."""
        focus, around = [], "labelled atoms"
        for mid, i in self.view.get("labelled") or []:          # atoms labelled by clicking in the viewer
            m = self.molecules.get(int(mid))
            if m is not None and 0 <= int(i) < len(m.xyz):
                focus.append(m.xyz[int(i)])
        for spec in self.annotations.get("labels", []) + [x for d in self.annotations.get("distances", []) for x in d[:2]]:
            try:
                focus.append(self.point(spec))
            except Exception:
                pass
        if not focus:
            focus, around = [np.asarray(self.view.get("center") or [0, 0, 0], float)], "centre of the view"
        tree = cKDTree(np.array(focus))
        saved, cartooned = {}, []
        for m in self.molecules.values():
            if not m.visible or not len(m.xyz):
                continue
            saved[m.id] = (m.style, m.zone)
            if m.zone is None:
                d = tree.query(m.xyz)[0]
                m.zone = sorted({k[:3] for k, dd in zip(m.keys, d) if dd <= float(radius)})
            if (m.style or "sticks") == "sticks" and any(i[4] == "CA" and not i[8] for i in m.info):
                m.style = "cartoon"
                cartooned.append(m.name)
            self.push_display(m)
        return saved, {"cartoon": cartooned, "radius": float(radius), "around": around}

    def _restore_look(self, saved):
        for mid, (st, zn) in saved.items():
            m = self.molecules.get(mid)
            if m is not None:
                m.style, m.zone = st, zn
                self.push_display(m)

    @command("Figure preview in the viewer: shows what a figure will show (figure look: cartoon main chain, only "
             "residues near the labelled atoms; white background, figure atoms, placed labels). Maps stay as mesh; "
             "they become surfaces in the figure. on=true again refreshes the zone after new labels.",
             {"on": ("boolean", "preview on (default true) or off"),
              "look_radius": ("number", "Å around the labelled atoms (default 5)")}, view_only=True)
    def figure_preview(self, on=True, look_radius=5.0):
        if self.preview is not None:
            self._restore_look(self.preview["saved"])
            self.preview = None
        if on:
            saved, note = self._apply_look(look_radius)
            self.preview = {"saved": saved, "note": note, "radius": float(look_radius)}
        self.broadcast({"type": "figure_preview", "on": bool(on), "radius": float(look_radius)})
        return {"preview": bool(on), **({"look": self.preview["note"]} if on else {})}

    def _figure(self, name, preset, width_mm, aspect, dpi, background, style, maps, levels, carve, uncarved, palette,
                font_pt, title, text, out_dir, pymol, look_note, remember=True, opacity=None):
        from . import figure as F
        if preset not in F.PRESETS:
            raise ValueError(f"preset: one of {list(F.PRESETS)}")
        if style not in ("surfaces", "slice", "none"):
            raise ValueError("style: surfaces, slice or none")
        if background not in ("white", "black", "transparent"):
            raise ValueError("background: white, black or transparent")
        if palette not in F.PALETTES:
            raise ValueError(f"palette: one of {list(F.PALETTES)}")
        try:
            v = self.ask_client("view_request", {}, timeout=5)
        except Exception as e:
            raise RuntimeError(f"figure needs the viewer open in a browser tab ({e})") from None
        self.view.update({k: v[k] for k in ("center", "orient", "zoom", "slab") if k in v})
        screen_aspect = float(v.get("aspect") or 1.0)
        w_mm = float(width_mm or F.PRESETS[preset][0])
        asp = float(aspect or F.PRESETS[preset][1] or min(2.5, max(0.5, screen_aspect)))
        dpi = int(dpi)
        W = int(round(w_mm / 25.4 * dpi))
        H = int(round(W / asp))
        center = np.asarray(v["center"], dtype=float)
        axes = F.view_axes(v.get("orient"))
        slab = float(v.get("slab") or 10)
        half_w, half_h = F.frame(v, W / H, screen_aspect)
        atoms, _ = F.shown_atoms(self, center, axes, half_w, half_h, slab)
        carve = float(carve or 0)
        if uncarved is None:
            uncarved = carve > 0
        stop = self.tour["stops"][self.tour_index] if self.tour["stops"] and 0 <= self.tour_index < len(self.tour["stops"]) else None
        at_stop = stop is not None and np.linalg.norm(np.asarray(stop["view"].get("center") or [1e9] * 3) - center) < 0.5
        if text is None and at_stop:
            text = stop.get("text", "")
        if title is None and at_stop:
            title = stop.get("name", "")
        name = F.slug(name or (title if at_stop else None) or time.strftime("figure_%Y%m%d_%H%M%S"))
        xs = [] if style != "surfaces" else self.map_list(maps) if maps else [x for x in self.maps.values() if x.visible]
        map_levels = []
        for x in xs:
            lv = [float(l) for l in levels] if levels else [round(x.level_sigma * k, 2) for k in F.LEVEL_STEPS]
            map_levels.append((x, lv))
        radius = float(min(25.0, max(half_w, half_h, slab) + 1.5))
        self._figure_job = {"center": center.tolist(), "radius": radius, "carve_xyz": atoms, "carve": carve,
                            "levels": {x.id: lv for x, lv in map_levels}}
        cols = F.PALETTES[palette]
        payload = {"width": W, "height": H, "background": background, "style": style, "half_w": half_w,
                   "half_h": half_h, "font_px": font_pt / 72 * dpi, "uncarved": bool(uncarved and carve > 0 and map_levels),
                   "maps": [{"id": x.id, "kind": x.kind, "levels": lv,
                             "colors": [cols["pos"], cols["neg"]] if x.kind == "diff" else [x.color],
                             "opacity": F.opacities(x.kind, len(lv), opacity)} for x, lv in map_levels]}
        res = self.ask_client("figure_request", payload, timeout=300)
        if not isinstance(res, dict) or "png" not in res:
            raise RuntimeError(f"figure failed: {res}")
        carbon = res.get("carbon", {})
        spec = {"name": name, "title": title or "", "text": text or "", "preset": preset, "size_mm": [w_mm, w_mm / asp],
                "size_px": [W, H], "dpi": dpi, "background": background, "style": style, "palette": palette,
                "carve": carve, "uncarved": bool(payload["uncarved"]), "opacity": opacity, "center": center.tolist(), "orient": v.get("orient"),
                "zoom": v.get("zoom"), "slab": slab, "carbon": carbon,
                "maps": [{"id": x.id, "name": x.name, "kind": x.kind, "levels": lv, "source": x.source,
                          "f": x.f, "phi": x.phi} for x, lv in map_levels],
                "models": [{"id": m.id, "name": m.name, "path": m.path} for m in self.molecules.values() if m.visible],
                "distances": bool(any(lb.get("kind") == "distance" for lb in res.get("labels", []))),
                "hbonds": bool(res.get("hbonds")), "coordination": bool(res.get("coordination")),
                "look": look_note,
                "view": self._snapshot()}
        d = self.figure_folder(out_dir, remember=remember)
        paths = F.write_files(d, name, {**res, "width": W, "height": H}, spec)
        maps_info = [{"name": x.name, "kind": x.kind, "levels": lv, "source": x.source, "rms": x.rms,
                      "resolution": round(x.resolution, 2) if x.resolution else None} for x, lv in map_levels]
        models_info = [{"name": m.name, "carbon": carbon.get(str(m.id), "?")} for m in self.molecules.values() if m.visible]
        with open(os.path.join(d, name + "_legend.md"), "w") as fh:
            fh.write(F.legend(spec, maps_info, models_info))
        paths["legend"] = os.path.join(d, name + "_legend.md")
        warnings = []
        if carve > 0:
            for x, lv in map_levels:
                hid = F.hidden_by_carving(x, center, axes, half_w, half_h, slab, atoms, carve)
                if hid and abs(hid[0]) >= min(lv):
                    see = f"see {name}_uncarved.png" if payload["uncarved"] else "make it with uncarved=true to see it"
                    warnings.append(f"map {x.name!r}: carving hides {hid[0]:+.1f} σ at {hid[1]}, more than {carve:g} Å "
                                    f"from the shown atoms ({see})")
        if pymol:
            paths["pymol"] = F.pymol_script(self, d, name, spec, map_levels, half_w, half_h)
        self.say(f"figure {name}: {W}×{H} px ({w_mm:g} mm at {dpi} dpi) in {d}")
        return {"files": paths, "size_px": [W, H], "size_mm": [round(w_mm, 1), round(w_mm / asp, 1)],
                "maps": [{"name": x.name, "levels": lv} for x, lv in map_levels], "warnings": warnings}

    @command("Publication figures of every stop of the current tour (see figure): one set of files per stop, named "
             "after the stop, with its text in the legend, plus figures.md with all legends in order. Takes the "
             "options of figure.",
             {"out_dir": ("string", "folder; the figures go to <folder>/<tour title> (default: the figure folder); remembered"),
              "options": ("object", "options passed to figure for every stop (preset, dpi, carve, ...)")}, view_only=True)
    def figure_tour(self, out_dir=None, options=None):
        from . import figure as F
        if not self.tour["stops"]:
            raise ValueError("no tour loaded (tour_load) or built (tour_add)")
        d = os.path.join(self.figure_folder(out_dir), F.slug(self.tour["title"], "tour"))
        opts = {k: v for k, v in (options or {}).items() if k not in ("out_dir", "name", "title", "text")}
        prev = self.preview
        if prev is not None:                  # each stop applies the look around its own labels
            self.figure_preview(on=False)
            opts.setdefault("look_radius", prev["radius"])
        out, legends = [], [f"# {self.tour['title'] or 'Figures'}\n"]
        for i, st in enumerate(self.tour["stops"]):
            self.tour_goto(index=i)
            time.sleep(0.6)
            nm = f"fig{i + 1:02d}_{F.slug(st.get('name'), 'stop')}"
            r = self.figure(name=nm, title=st.get("name", ""), text=st.get("text", ""), out_dir=d, remember=False, **opts)
            out.append({"stop": st.get("name"), **r})
            with open(r["files"]["legend"]) as fh:
                legends.append(f"## Figure {i + 1}: {st.get('name', '')}\n\n" + fh.read())
        with open(os.path.join(d, "figures.md"), "w") as fh:
            fh.write("\n".join(legends))
        if prev is not None:
            self.figure_preview(on=True, look_radius=prev["radius"])
        return {"folder": d, "figures": out}

    # ============================================================== loading
    @command("Load a model (PDB or mmCIF).", {"path": ("string", "file path (remote: host:/path over SSH)"),
                                              "name": ("string", "name shown in the panel (default: file name)")})
    def load_model(self, path, name=None):
        self._require_no_rsr()
        p = self._input(path)
        m = Molecule(p, name=name or None, bond_orders=self.bond_orders)
        m.origin = self.remotes.origin(p)
        self.molecules[m.id] = m
        self.active_mol = m.id
        self.push_model(m)
        self.say(f"loaded model {m.name} ({len(m.keys)} atoms) as molecule {m.id}"
                 + (f" from {m.origin}" if m.origin else ""))
        if m.origin and p.lower().endswith((".pdb", ".ent")):     # phenix writes <stem>.cif with the dictionaries
            try:
                self.remotes.fetch(os.path.splitext(m.origin)[0] + ".cif")
            except (RemoteError, ValueError):
                pass
        self._import_dictionaries(p)
        if len(self.molecules) == 1 and len(m.xyz):
            self.set_center(*m.xyz.mean(0).tolist())
        return {"mol": m.id, "atoms": len(m.keys)}

    def _import_dictionaries(self, model_path):
        """Pick up ligand/modified-residue dictionaries embedded in refinement output mmCIF
        (the model itself, or phenix's <stem>.cif written next to <stem>.pdb)."""
        from . import dicts

        stem = os.path.splitext(model_path)[0]
        have = {os.path.splitext(os.path.basename(p))[0] for p in self.cif_paths}
        for src in dict.fromkeys([model_path, stem + ".cif"]):
            if not (src.lower().endswith(".cif") and os.path.exists(src)) or not dicts.comp_ids(src):
                continue
            out = os.path.join(self.workdir, ".moorlight", "dicts", os.path.basename(stem))
            try:
                paths = dicts.extract_all(src, out)
            except Exception as e:
                self.say(f"could not read dictionaries from {os.path.basename(src)}: {e}")
                continue
            new = [p for p in paths if os.path.splitext(os.path.basename(p))[0] not in have]
            self.cif_paths += new
            if new:
                self.say("restraint dictionaries from " + os.path.basename(src) + ": " +
                         ", ".join(os.path.splitext(os.path.basename(p))[0] for p in new))

    @command("Load maps from an MTZ. TorchRef (FWT/PHWT, DELFWT/PHDELWT) and TorchRef difference-refinement "
             "(WDF, DF, DFc with PHIC_dark, mDFop-DFc/PHIC_diff, extrapolated maps) columns are detected "
             "automatically, as are phenix maps (2FOFCWT/FOFCWT, Fo-Fo FoFo/PHFc, polder/omit). Optionally give explicit columns as "
             "'F,PHI', 'F,PHI,kind' or 'F,PHI,kind,name' strings (kind 'diff' or '2fofc'). label names the maps (one map: the "
             "name; several: a prefix). d_min truncates the data, to compare data sets at matched resolution.",
             {"path": ("string", "MTZ path (remote: host:/path over SSH)"),
              "columns": ("array", "optional list of 'F,PHI[,kind[,name]]' strings"),
              "label": ("string", "map name (or prefix if several maps are loaded), e.g. 'pH 7 2mFo-DFc'"),
              "d_min": ("number", "resolution cut-off in Å (default: all data)"),
              "show_all": ("boolean", "make all detected maps visible")})
    def load_mtz(self, path, columns=None, show_all=False, label=None, d_min=None):
        p = self._input(path)
        mtz = gemmi.read_mtz_file(p)
        open_kind = set()          # F labels whose kind is only a guess (decided from the values when computed)
        if columns:
            found = []
            if isinstance(columns, str):
                columns = [columns]
            for c in columns:
                parts = [s.strip() for s in c.split(",")]
                if len(parts) < 2:
                    raise ValueError(f"columns entry {c!r}: expected 'F,PHI[,kind[,name]]'")
                check_columns(mtz, parts[0], parts[1])
                kind = parts[2] if len(parts) > 2 and parts[2] else guess_kind(parts[0])
                if not (len(parts) > 2 and parts[2]) and not label_tells_kind(parts[0]):
                    open_kind.add(parts[0])
                if kind not in ("diff", "2fofc"):
                    raise ValueError(f"kind must be 'diff' or '2fofc', not {kind!r}")
                found.append((parts[0], parts[1], kind, parts[3] if len(parts) > 3 else f"{parts[0]}/{parts[1]}"))
        else:
            found = detect_columns(mtz)
            open_kind = {f for f, phi, kind, name in found if kind == "2fofc" and f == name.split("/")[0]
                         and not label_tells_kind(f)}
        if label:
            found = [(f, phi, kind, label if len(found) == 1 else f"{label} {name}") for f, phi, kind, name in found]
        if d_min:
            d_min = float(d_min)
            found = [(f, phi, kind, f"{name} (d_min {d_min:g} Å)") for f, phi, kind, name in found]
        if not found:
            raise ValueError(f"no map coefficient columns recognised in {p}: "
                             f"{[c.label for c in mtz.columns]}")
        new = []
        first_vis = not self.maps
        for f, phi, kind, label in found:
            vis = show_all or (first_vis and f in DEFAULT_VISIBLE)
            x = XMap.from_mtz(mtz, f, phi, kind, label, os.path.basename(p), self.sample_rate, lazy=not vis, d_min=d_min)
            x.path = p
            x.visible = vis
            if f in open_kind:
                x.kind_open = True
                if x.computed:                  # already computed (visible): decide now
                    x.kind_open = False
                    from .maps import kind_from_values
                    k = kind_from_values(np.array(x.grid, copy=False))
                    if k != x.kind:
                        from .maps import COLORS, DEFAULT_LEVEL
                        x.kind, x.level_sigma, x.color = k, DEFAULT_LEVEL[k], COLORS[k]
            self.maps[x.id] = x
            new.append(x)
            if self.refinement_map is None and kind == "2fofc" and f not in ("F-model", "Fc_dark", "Fc_light"):
                self.refinement_map = x.id
            if self.diff_map is None and split_weight(f)[0] in ("WDF", "DF", "dF"):
                self.diff_map = x.id
        self.push_maps()
        self.push_rsr_settings()
        self.say(f"{os.path.basename(p)}: " + ", ".join(f"[{x.id}] {x.name}" for x in new))
        return [x.info() for x in new]

    @command("Load a CCP4/MRC map file.", {"path": ("string", "map path (remote: host:/path over SSH)"),
                                            "difference": ("boolean", "contour at +/- level; omit to auto-detect "
                                                                  "(file name or symmetric +/- density)"),
                                            "label": ("string", "map name (default: file name)")})
    def load_map(self, path, difference=None, label=None):
        p = self._input(path)
        ccp4 = gemmi.read_ccp4_map(p, setup=True)
        if difference is None:
            difference = _looks_like_difference_map(p, ccp4)
        x = XMap(label or os.path.basename(p), ccp4.grid, "diff" if difference else "2fofc", os.path.basename(p))
        x.path = p
        x.visible = True
        self.maps[x.id] = x
        self.push_maps()
        return x.info()

    @command("Open a TorchRef result directory: loads refined.pdb + refined.mtz, or for difference "
             "refinement D.pdb, L_refined.pdb and difference_data.mtz.",
             {"path": ("string", "directory (remote: host:/path over SSH; only the files used are copied)")})
    def load_torchref(self, path):
        rem = self.remotes.resolve(path)
        if rem:
            host, port, rpath = rem
            ls = self.remotes.listdir(host, rpath, port)
            rdir = ls["path"].rstrip("/") or "/"
            entries = {e["name"]: e for e in ls["entries"] if not e["dir"]}
            names = set(entries)
            d = self.remotes.local_path(host, rdir, port)

            def get(n):        # copy one file of the folder into the cache (only if it changed)
                rp = rdir.rstrip("/") + "/" + n
                return self.remotes.fetch(remote_spec(host, rp, port), info={**entries[n], "path": rp})
        else:
            d = self._path(path)
            names = set(os.listdir(d))
            get = None
        models = [n for n in ("D.pdb", "L_refined.pdb", "refined.pdb") if n in names]
        pre = next((n[:-len("difference_data.mtz")] for n in sorted(names) if n.endswith("difference_data.mtz")), None)
        if not models and pre is not None and pre + "dark.pdb" in names and pre + "light.pdb" in names:
            models = [pre + "dark.pdb", pre + "light.pdb"]      # current TorchRef layout: <prefix>_dark/_light.pdb
        if not models:
            # e.g. <prefix>_refined.pdb; fall back to the only model in the folder
            models = sorted(n for n in names if n.endswith("refined.pdb")) or \
                sorted(n for n in names if n.endswith(".pdb"))[:1]
        if not models:
            models = sorted(n for n in names if n.endswith(("refined.cif", ".mmcif")))[:1]
        mtzs = [n for n in ("refined.mtz", "difference_data.mtz") if n in names] or \
            sorted(n for n in names if n.endswith(".mtz"))
        if pre is not None and pre + "difference_data.mtz" in mtzs:   # difference maps first: shown, and their extrapolated
            mtzs.remove(pre + "difference_data.mtz")                     # light map is the refinement map for the light model
            mtzs.insert(0, pre + "difference_data.mtz")
        # dictionaries: CIFs in the folder, plus the ones named in TorchRef logs ("CIF file: ...")
        cif_names = [n for n in sorted(names) if n.endswith(".cif") and "refined" not in n]
        logs = sorted(n for n in names if n.endswith(".log"))
        if get:
            if not models:
                raise ValueError(f"no models found in {path}")
            for n in models + mtzs + cif_names + [n for n in logs if entries[n]["size"] < 50e6]:
                get(n)
        cifs = [os.path.join(d, n) for n in cif_names]
        for log in logs:
            try:
                with open(os.path.join(d, log), errors="ignore") as fh:
                    for line in fh:
                        if "CIF file:" in line:
                            f = line.split("CIF file:", 1)[1].strip()
                            if get and f:          # a path on the remote machine
                                try:
                                    f = self.remotes.fetch(remote_spec(host, f if f.startswith("/") else
                                                                       rdir.rstrip("/") + "/" + f, port))
                                except (RemoteError, ValueError):
                                    continue
                            cifs.append(f)
            except OSError:
                pass
        for f in dict.fromkeys(cifs):
            if f in self.cif_paths or not os.path.exists(f):
                continue
            try:
                if any(b.name.startswith("comp_") for b in gemmi.cif.read(f)):
                    self.cif_paths.append(f)
                    self.say(f"restraint dictionary {self._origin(f)}")
            except Exception:
                pass
        ids = {n: self.load_model(os.path.join(d, n))["mol"] for n in models}
        for n in mtzs:
            self.load_mtz(os.path.join(d, n))
        pair = next(((d, l) for d, l in (("D.pdb", "L_refined.pdb"), (f"{pre}dark.pdb", f"{pre}light.pdb"))
                     if d in ids and l in ids), None)
        if pair:
            self.dark_model = ids[pair[0]]
            self.set_active_molecule(ids[pair[1]])
            self.say(f"difference refinement: edits go to {pair[1]}, {pair[0]} is the dark reference")
        self.push_rsr_settings()
        if not models:
            raise ValueError(f"no models found in {d}")
        return self.state()

    @command("Re-read a molecule and all maps from disk (e.g. after a refinement run finished). Files opened from a "
             "remote machine are fetched again if they changed there.",
             {"mol": MOL["mol"], "maps": ("boolean", "also reload maps (default true)")})
    def reload(self, mol=None, maps=True):
        self._require_no_rsr()
        m = self.mol(mol)
        self.remotes.refresh(m.path)
        m.checkpoint()
        m.st = gemmi.read_structure(m.path)
        m.rebuild()
        self.push_model(m)
        if maps:
            for p in {getattr(x, "path", None) for x in self.maps.values()} - {None}:
                try:
                    self.remotes.refresh(p)
                except (RemoteError, ValueError) as e:
                    self.say(f"could not fetch {self._origin(p)} again: {e}")
            by_src = {}
            for x in self.maps.values():
                by_src.setdefault(x.source, []).append(x)
            for src, xs in by_src.items():
                path = next((os.path.join(os.path.dirname(mm.path), src) for mm in self.molecules.values()
                             if os.path.exists(os.path.join(os.path.dirname(mm.path), src))), None)
                if not path:
                    continue
                mtz = gemmi.read_mtz_file(path)
                for x in xs:
                    if x.f:
                        new = XMap.from_mtz(mtz, x.f, x.phi, x.kind, x.name, src, self.sample_rate, d_min=x.d_min)
                        x.set_base(new.grid)        # keeps a blur / sharpening B
            self.push_maps()
            self.broadcast({"type": "maps_changed"})
        self.say(f"reloaded {m.name}")
        return "ok"

    @command("Register a restraint dictionary (CIF) for ligands / modified residues used in refinement.",
             {"path": ("string", "CIF path (remote: host:/path over SSH)")})
    def add_dictionary(self, path):
        p = self._input(path)
        if p not in self.cif_paths:
            self.cif_paths.append(p)
        return self.cif_paths

    @command("Save a molecule to PDB or mmCIF, on this machine or on a remote one (host:/path over SSH).",
             {"path": ("string", "output path (.pdb or .cif); remote: host:/path"), **MOL})
    def save_model(self, path, mol=None):
        m = self.mol(mol)
        if self.remotes.is_remote(path):
            import tempfile
            ext = ".cif" if path.endswith((".cif", ".mmcif")) else ".pdb"
            fd, tmp = tempfile.mkstemp(suffix=ext, prefix="moorlight-save-")
            os.close(fd)
            try:
                m.write(tmp)
                p = self.remotes.upload(tmp, path)
            finally:
                os.remove(tmp)
        else:
            p = m.write(self._path(path))
        self.say(f"saved {m.name} -> {p}")
        return p

    # ============================================================== files
    @command("Open a session manifest (JSON, e.g. written by a script on a cluster, or a tour saved with tour_save): "
             "models, maps with their columns, names, levels and visibility, restraint dictionaries, the view and tour "
             "stops. Relative paths in it are relative to the manifest, so a manifest on a remote machine (host:/path) "
             "opens its files there over SSH. Models and maps already open (same name and file) are not loaded again. "
             "A tour opens at its start stop. Files that cannot be opened are reported, the rest still load.",
             {"path": ("string", "manifest (.moorlight.json) or tour, local or host:/path"),
              "replace": ("boolean", "close the open models and maps first (default false: add to them)"),
              "load_files": ("boolean", "open the models and maps it lists (default true; false: only the tour and view)")})
    def load_session(self, path, replace=False, load_files=True):
        from . import manifest as MF
        self._require_no_rsr()
        local = self._input(path)
        with open(local) as fh:
            obj = json.load(fh)
        if not MF.is_manifest(obj):
            raise ValueError(f"{path} is not a Moorlight session manifest or tour")
        man = MF.normalise(obj)
        legacy = bool(man.get("legacy_tour"))        # old tour files: what is open is matched by name only
        where = self.remotes.origin(local) or os.path.abspath(local)
        base = MF.split_base(where)
        R = lambda p: MF.resolve(p, base)
        if replace:
            for mid in list(self.molecules):
                self.close_molecule(mid)
            for xid in list(self.maps):
                self.close_map(xid)
        done, kept, errors = {"models": [], "maps": []}, {"models": [], "maps": []}, []
        notes = []                       # things opened, but not exactly as written (e.g. a B outside the limits)
        if load_files:
            for d in man.get("dictionaries", []):
                try:
                    self.add_dictionary(R(d))
                except Exception as e:
                    errors.append(f"dictionary {d}: {e}")
            # a file already open: the manifest names it by its local path or by where it came from (host:/path)
            is_file = lambda local, p: bool(local) and p in (local, self._origin(local))
            active = None
            for e in man.get("models", []):
                try:
                    p, name = R(e["path"]), e.get("name")
                    same = next((m for m in self.molecules.values() if name and m.name == name
                                 and (legacy or is_file(m.path, p))), None)
                    if same is not None:
                        mid = same.id
                        kept["models"].append(mid)
                    else:
                        mid = self.load_model(p, name=name)["mol"]
                        done["models"].append(mid)
                    kw = {k: e[k] for k in ("visible", "color", "style") if k in e}
                    if kw:
                        self.set_molecule(mid, **kw)
                    if e.get("active"):
                        active = mid
                except Exception as ex:
                    errors.append(f"model {e.get('path')}: {type(ex).__name__}: {ex}")
            if active is not None:          # after the loop: every load_model makes its own model active
                self.set_active_molecule(active)
            maps = man.get("maps", [])
            any_shown = any("visible" in e for e in maps)
            for i, e in enumerate(maps):
                try:
                    p, name, kind = R(e["path"]), e.get("name"), e.get("kind")
                    same = next((x for x in self.maps.values() if name and x.name == name
                                 and (legacy or (is_file(getattr(x, "path", None), p)
                                                 and (x.f or None) == (e.get("f") or None)))), None)
                    if same is not None:
                        infos = [same.info()]
                        kept["maps"].append(same.id)
                    elif p.lower().rstrip("/").endswith(".mtz"):
                        if e.get("f"):
                            kind = kind or guess_kind(split_weight(e["f"])[0])
                            infos = self.load_mtz(p, columns=[f"{e['f']},{e['phi']},{kind}"], d_min=e.get("d_min"))
                        else:
                            infos = self.load_mtz(p, label=name, d_min=e.get("d_min"))
                    else:
                        infos = [self.load_map(p, difference=None if kind is None else kind == "diff", label=name)]
                    for info in infos:
                        x = self.maps[info["id"]]
                        if name and len(infos) == 1:
                            x.name = str(name)
                        shown = e.get("visible", False) if any_shown else i == 0
                        if e.get("b_blur") is not None and float(e["b_blur"]) != x.b_blur:
                            want = float(e["b_blur"])
                            with self.lock:          # before the level: level_abs refers to the map as shown
                                got = x.blur(want)
                            if round(want, 2) != got:
                                lo, hi = x.b_limits()
                                notes.append(f"map {x.name}: B {want:+g} Å² clamped to {got:+g} Å² "
                                             f"(this map allows {lo:+g} to {hi:+g})")
                        self.set_map(x.id, visible=bool(shown), level_sigma=e.get("level_sigma"),
                                     level_abs=e.get("level_abs"), radius=e.get("radius"), color=e.get("color"),
                                     refinement_map=bool(e.get("refinement_map")) or None)
                        if same is None:
                            done["maps"].append(x.id)
                except Exception as ex:
                    errors.append(f"map {e.get('path')}: {type(ex).__name__}: {ex}")
            ref = man.get("refinement") or {}
            try:
                if ref.get("data"):
                    self.set_refinement_options(data=R(ref["data"]), columns=ref.get("columns"))
                if ref.get("space"):
                    self.set_refinement_options(space=ref["space"])
            except Exception as ex:
                errors.append(f"refinement: {ex}")
            if man.get("mixtures"):
                try:
                    self._mixtures_from_manifest(man["mixtures"], errors)
                except Exception as ex:
                    errors.append(f"mixed models: {type(ex).__name__}: {ex}")
            if man.get("kinetic"):
                try:
                    self._kinetic_from_manifest(man["kinetic"], R, errors)
                except Exception as ex:
                    errors.append(f"kinetic: {type(ex).__name__}: {ex}")
        title = man.get("title") or os.path.basename(where)
        self.session_title = man.get("title") or self.session_title
        out = {"title": title, "models": done["models"], "maps": done["maps"], "already_open": kept, "errors": errors,
               "notes": notes}
        tour = man.get("tour") or {}
        self.push_maps()
        if tour.get("stops"):
            self.tour = {"title": tour.get("title") or man.get("title", ""), "stops": tour["stops"]}
            self.tour_index = -1
            start = tour.get("start")
            if start is not None and 0 <= int(start) < len(tour["stops"]):
                out["tour"] = self.tour_goto(int(start))
            else:
                self._apply_view(man.get("view") or {})
                self.push_tour()
                out["tour"] = {"stops": len(tour["stops"])}
        else:
            self._apply_view(man.get("view") or {})
        self.say(f"session {title}: {len(done['models'])} models, {len(done['maps'])} maps opened"
                 + (f", {len(kept['models']) + len(kept['maps'])} already open" if kept["models"] or kept["maps"] else "")
                 + (f", tour of {len(tour['stops'])} stops" if tour.get("stops") else "")
                 + (f"; {len(errors)} not opened: " + "; ".join(errors) if errors else "")
                 + ("; note: " + "; ".join(notes) if notes else ""))
        return out

    def _apply_view(self, v):
        msg = {"type": "view_cmd"}
        for k in ("center", "orient", "zoom", "slab"):
            if v.get(k) is not None:
                msg[k] = [float(t) for t in v[k]] if isinstance(v[k], (list, tuple)) else float(v[k])
        if len(msg) > 1:
            self.view.update({k: msg[k] for k in msg if k != "type"})
            self.broadcast(msg)

    @command("Save the open models and maps, their names, levels, colours and visibility, the view and the tour as a "
             "session manifest. Paths of files below the manifest's folder are written relative (manifest and files "
             "can move together); a manifest saved to host:/path is written there over SSH. It opens on the saved "
             "view (tour_save writes the same file, opening on the first stop).",
             {"path": ("string", "manifest to write (.moorlight.json), local or host:/path"),
              "title": ("string", "title (default: the tour title)")}, view_only=True)
    def save_session(self, path, title=None):
        return self._write_session(path, title)

    def _write_session(self, path, title=None, tour_start=None):
        from . import manifest as MF
        if not path.endswith(".json"):
            path += MF.SUFFIX
        remote = self.remotes.resolve(path)
        if remote:
            host, port, rpath = remote
            where = remote_spec(host, rpath, port)
        else:
            where = os.path.abspath(self._path(path))
        base = MF.split_base(where)
        rel = lambda p: MF.relativise(self._origin(p), base)
        v = self._fresh_view()
        out = {"moorlight_session": MF.FORMAT, "title": title or self.session_title or self.tour.get("title") or "",
               "models": [], "maps": []}
        run_models = set((self.kin["run"] or {}).get("models", {}).values())     # the kinetic run opens them again
        dark_styles = {mx["dark"]: mx["dark_style"] for mx in self.mixtures.values() if mx.get("dark_style")}
        for m in self.molecules.values():
            if not m.path or m.id in run_models:
                continue
            e = {"path": rel(m.path), "name": m.name, "visible": bool(m.visible)}
            if m.color:
                e["color"] = m.color
            style = dark_styles.get(m.id, m.style)      # a mixed model's dark: its own style, not the lines it is drawn as
            if style:
                e["style"] = style
            if m.id == self.active_mol:
                e["active"] = True
            out["models"].append(e)
        for x in self.maps.values():
            if not getattr(x, "path", None) or x.series or getattr(x, "kin_run", False) or getattr(x, "kin_svd", None) or getattr(x, "kin_morph", False):   # Kinetic tab: its data sets and run are saved instead
                continue
            e = {"path": rel(x.path), "name": x.name, "kind": x.kind, "visible": bool(x.visible),
                 "level_sigma": round(float(x.level_sigma), 6), "radius": x.radius, "color": x.color}
            if x.f:
                e.update(f=x.f, phi=x.phi)
            if x.d_min:
                e["d_min"] = x.d_min
            if x.b_blur:
                e["b_blur"] = x.b_blur
            if x.id == self.refinement_map:
                e["refinement_map"] = True
            out["maps"].append(e)
        mine = os.path.join(self.workdir, ".moorlight")
        dicts = [rel(p) for p in self.cif_paths if not os.path.abspath(p).startswith(mine)]
        if dicts:
            out["dictionaries"] = dicts
        out["view"] = {k: v.get(k) for k in ("center", "orient", "zoom", "slab") if v.get(k) is not None}
        out["refinement"] = {"space": self.rsr_space}
        if self.data_file:
            out["refinement"]["data"] = rel(self.data_file)
            if self.data_file_columns:
                out["refinement"]["columns"] = self.data_file_columns
        mixtures = self._mixtures_to_manifest()
        if mixtures:
            out["mixtures"] = mixtures
        kin = self._kinetic_to_manifest(rel)
        if kin:
            out["kinetic"] = kin
        if self.tour["stops"]:
            out["tour"] = {"title": self.tour["title"], "stops": self.tour["stops"]}
            if tour_start is not None:
                out["tour"]["start"] = int(tour_start)
        text = json.dumps(out, indent=1)
        if remote:
            import tempfile
            fd, tmp = tempfile.mkstemp(suffix=".json", prefix="moorlight-session-")
            with os.fdopen(fd, "w") as fh:
                fh.write(text)
            try:
                p = self.remotes.upload(tmp, path)
            finally:
                os.remove(tmp)
        else:
            p = where
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "w") as fh:
                fh.write(text)
        what = f"tour of {len(self.tour['stops'])} stops" if tour_start is not None else "session"
        self.say(f"{what} saved: {p} ({len(out['models'])} models, {len(out['maps'])} maps)")
        return {"path": p, "models": len(out["models"]), "maps": len(out["maps"]), "stops": len(self.tour["stops"])}

    @command("Open a file or folder by its type: a TorchRef / refinement folder, a model (PDB/mmCIF), an MTZ, a CCP4/MRC "
             "map, a restraint CIF or a tour JSON. Paths may be local or remote (host:/path or a named remote, "
             "name:path, over SSH).",
             {"path": ("string", "file or folder"), "label": ("string", "map name for an MTZ or map file")})
    def open_path(self, path, label=None):
        rem = self.remotes.resolve(path)
        if rem:
            is_dir = self.remotes.stat(rem[0], rem[2], rem[1]).get("dir")
        else:
            is_dir = os.path.isdir(self._path(path))
        low = path.lower().rstrip("/")
        if is_dir:
            return self.load_torchref(path)
        if low.endswith((".pdb", ".ent")):
            return self.load_model(path)
        if low.endswith((".cif", ".mmcif")):
            p = self._input(path)
            return self.load_model(p) if _is_model_cif(p) else self.add_dictionary(p)
        if low.endswith(".mtz"):
            return self.load_mtz(path, label=label)
        if low.endswith((".map", ".ccp4", ".mrc")):
            return self.load_map(path, label=label)
        if low.endswith(".json"):
            return self.load_session(path)
        raise ValueError(f"cannot open {path}: not a model, MTZ, map, CIF, tour or folder")

    @command("List a folder for opening files: local (default: the work folder) or remote (host:/path, or name: for a "
             "named remote). Hidden files are left out.", {"path": ("string", "folder")}, view_only=True)
    def browse(self, path=None):
        rem = self.remotes.resolve(path) if path else None
        if rem:
            host, port, rpath = rem
            ls = self.remotes.listdir(host, rpath, port)
            base = ls["path"]
            ents = ls["entries"]
            here = remote_spec(host, base, port)
            parent = remote_spec(host, os.path.dirname(base.rstrip("/")) or "/", port) if base != "/" else None
        else:
            base = os.path.abspath(self._path(path or self.workdir))
            if not os.path.isdir(base):
                raise ValueError(f"{base} is not a folder")
            ents = []
            with os.scandir(base) as it:
                for e in it:
                    if e.name.startswith("."):
                        continue
                    try:
                        st = e.stat()
                        ents.append({"name": e.name, "dir": e.is_dir(), "size": st.st_size, "mtime": int(st.st_mtime)})
                    except OSError:
                        pass
            ents.sort(key=lambda e: e["name"])
            here = base
            parent = os.path.dirname(base) if base != "/" else None
        sep = "" if here.endswith("/") else "/"
        for e in ents:
            e["path"] = here + sep + e["name"]
            e["kind"] = _file_kind(e["name"], e["dir"])
        return {"path": here, "parent": parent, "remote": bool(rem), "entries": ents}

    @command("Named remote file systems (SSH), as set with remote_add.", view_only=True)
    def remotes_list(self):
        return [{"name": n, **r} for n, r in sorted(self.remotes.named.items())]

    @command("Add a remote file system over SSH under a short name, after checking that it can be reached. host is an "
             "alias from ~/.ssh/config or user@host; logins must work without typing (keys, agent, Kerberos, or a "
             "shared connection opened once from a terminal). Its files are then name:path, e.g. merlin:run1/refined.mtz.",
             {"name": ("string", "short name, e.g. 'merlin'"), "host": ("string", "ssh host or alias"),
              "path": ("string", "start folder on the remote machine (default ~)"),
              "port": ("integer", "ssh port (default from ~/.ssh/config)")}, view_only=True)
    def remote_add(self, name, host, path="~", port=None):
        r = self.remotes.add(name, host, path, port)
        self.say(f"remote {name}: {remote_spec(r['host'], r['path'], r.get('port'))}")
        return r

    @command("Forget a named remote file system (files already fetched stay in the cache).",
             {"name": ("string", "remote name")}, view_only=True)
    def remote_remove(self, name):
        self.remotes.remove(name)
        return self.remotes_list()

    # ================================================================= view
    @command("Centre the view on a residue and frame it: centred on the side chain (whole residue for waters/ions), zoomed so the "
             "side chain plus `radius` Å of context fits the screen, with a depth slab of +/- `slab` Å so only the relevant atoms are "
             "drawn (default 2.8 Å; the framed radius is capped at 9 Å for large residues). The view is rotated so the long axis of the "
             "side chain is horizontal (CA on the left) and its flat face looks at the viewer (orient=false keeps the current rotation). "
             "radius=0 only centres the view (on CA; zoom, slab and rotation unchanged).",
             {**RES, "icode": ("string", "insertion code"), **MOL,
              "radius": ("number", "Å of context around the side chain (default 4.5)"),
              "slab": ("number", "half-thickness in depth, Å (default 2.8)"),
              "orient": ("boolean", "rotate the view: long axis of the side chain horizontal (default true)"),
              "roll": ("number", "extra roll about the viewing axis in degrees (default 0)")}, view_only=True)
    def goto(self, chain, resseq, icode="", mol=None, radius=4.5, slab=None, orient=True, roll=0.0):
        m = self.mol(mol)
        if not radius:
            c = m.residue_center(chain, int(resseq), icode)
            self.set_center(*c)
            return c
        c, extent = m.residue_extent(chain, int(resseq), icode)
        user_slab = float(slab) if slab else None
        fit = min(extent + float(radius), max(9.0, float(radius)))   # large modified residues: do not zoom out beyond ~9 Å
        slab = user_slab or 2.8
        if extent < 0.1:   # single atom (water, ion): include its hydrogen-bond / coordination partners
            reach = m.polar_reach(c, 3.4, exclude_key=(chain, int(resseq), (icode or "").strip())) or 2.8
            fit = max(6.0, reach + 4.1)
            slab = user_slab or reach + 0.6
        self.view["center"] = c
        q = m.residue_orientation(chain, int(resseq), icode, float(roll)) if orient else None
        self.broadcast({"type": "view_cmd", "center": c, "fit_radius": fit, "slab": slab, **({"orient": q} if q else {})})
        return {"center": [round(v, 3) for v in c], "fit_radius": round(fit, 2), "slab": round(slab, 2), "oriented": q is not None}

    @command("Centre the view on coordinates, on an atom, or on the centroid of several atoms (e.g. the midpoint of S and C: "
             "atom=['A/85 SG', 'B/501 C1']). Zoom, slab and rotation are kept.",
             {"x": ("number", ""), "y": ("number", ""), "z": ("number", ""),
              "atom": ("array", "atom spec or list of atom specs; " + ATOM_SPEC), **MOL}, view_only=True)
    def set_center(self, x=None, y=None, z=None, atom=None, mol=None):
        if atom is not None:
            x, y, z = (float(v) for v in self.point(atom if isinstance(atom, list) else [atom], mol))
        if x is None or y is None or z is None:
            raise ValueError("give x, y, z or atom")
        x, y, z = float(x), float(y), float(z)
        self.view["center"] = [x, y, z]
        self.broadcast({"type": "view_cmd", "center": [x, y, z]})
        return [round(x, 3), round(y, 3), round(z, 3)]

    @command("Centre on one atom and zoom so `radius` Å around it fits the screen; the rotation is kept.",
             {"atom": ("string", ATOM_SPEC), **MOL, "radius": ("number", "Å of context (default 6)"),
              "slab": ("number", "depth half-thickness in Å (default 4)")}, view_only=True)
    def goto_atom(self, atom, mol=None, radius=6.0, slab=4.0):
        m, idx = self.atoms(atom, mol, all_altlocs=False)
        c = m.xyz[idx[0]].tolist()
        self.view["center"] = c
        self.broadcast({"type": "view_cmd", "center": c, "fit_radius": float(radius), "slab": float(slab)})
        return {"atom": self._atom_label(m, idx[0]), "center": [round(v, 3) for v in c]}

    @command("Frame a set of atoms (e.g. a reaction site): centre on their centroid, zoom so all fit with `padding` Å to spare, and "
             "rotate so the first two atoms lie in the screen plane on a horizontal line (first atom on the left) with the "
             "plane of all atoms facing the viewer. The slab covers the atoms' depth plus `padding`/2.",
             {"atoms": ("array", "list of atom specs (at least one); " + ATOM_SPEC), **MOL,
              "padding": ("number", "Å of context around the atoms (default 4)"),
              "slab": ("number", "depth half-thickness in Å (default: atoms' depth + 2 Å, at least 3)"),
              "orient": ("boolean", "rotate the view (default true)"),
              "roll": ("number", "extra roll about the viewing axis in degrees")}, view_only=True)
    def frame_atoms(self, atoms, mol=None, padding=4.0, slab=None, orient=True, roll=0.0):
        from scipy.spatial.transform import Rotation
        if isinstance(atoms, str):
            atoms = [atoms]
        pts = np.array([self.point(a, mol) for a in atoms])
        c = pts.mean(0)
        extent = float(np.linalg.norm(pts - c, axis=1).max()) if len(pts) > 1 else 0.0
        q = None
        cur = self.view.get("orient")
        view_z = Rotation.from_quat(cur).as_matrix()[2] if cur else np.array([0.0, 0.0, 1.0])
        z = view_z
        if orient and len(pts) >= 2 and np.linalg.norm(pts[1] - pts[0]) > 1e-3:
            x = (pts[1] - pts[0]) / np.linalg.norm(pts[1] - pts[0])
            z = None
            if len(pts) >= 3:
                _, sv, vt = np.linalg.svd(pts - c)
                if sv[1] > 0.2:                       # not collinear: look at the plane of the atoms
                    z = vt[2]
            if z is None:                             # keep the current viewing direction as far as possible
                z = view_z
            z = z - x * (z @ x)
            if np.linalg.norm(z) < 1e-3:
                z = np.cross(x, [0.0, 1.0, 0.0] if abs(x[1]) < 0.9 else [1.0, 0.0, 0.0])
            z = z / np.linalg.norm(z)
            if z @ view_z < 0:
                z = -z
            y = np.cross(z, x)
            r = Rotation.from_euler("z", float(roll or 0), degrees=True) * Rotation.from_matrix(np.array([x, y, z]))
            q = [float(v) for v in r.as_quat()]
        depth = float(np.abs((pts - c) @ z).max()) if len(pts) > 1 else 0.0
        slab = float(slab) if slab else max(3.0, depth + 2.0)
        fit = extent + float(padding)
        self.view["center"] = c.tolist()
        if q:
            self.view["orient"] = q
        self.broadcast({"type": "view_cmd", "center": c.tolist(), "fit_radius": fit, "slab": slab, **({"orient": q} if q else {})})
        out = {"center": [round(float(v), 3) for v in c], "fit_radius": round(fit, 2), "slab": round(slab, 2), "oriented": q is not None}
        if len(pts) >= 2:
            out["distance_first_pair"] = round(float(np.linalg.norm(pts[1] - pts[0])), 3)
        return out

    @command("Change a map's display: visibility, contour level (sigma), radius (Å), colour; or make it "
             "the map used for real-space refinement.",
             {"map_id": ("integer", "map id"), "visible": ("boolean", ""), "level_sigma": ("number", ""),
              "radius": ("number", "contour box half width"), "color": ("string", "css colour"),
              "refinement_map": ("boolean", "use for real-space refinement"),
              "level_abs": ("number", "contour level in map units (as Coot's absolute level), instead of level_sigma")},
             view_only=True)
    def set_map(self, map_id, visible=None, level_sigma=None, radius=None, color=None, refinement_map=None,
                level_abs=None):
        x = self.maps[int(map_id)]
        if visible is not None:
            x.visible = bool(visible)
        if level_sigma is not None:
            x.level_sigma = float(level_sigma)
        if level_abs is not None:           # in map units, as Coot's absolute level: the map's exact rms needs its grid
            x.grid
            x.level_sigma = abs(float(level_abs)) / x.rms
        if radius is not None:
            x.radius = float(radius)
        if color:
            x.color = color
        if refinement_map:
            self.refinement_map = x.id
        self.push_maps()
        return x.info()

    @command("Rename a map (the name shown in the panel, state and results).",
             {"map_id": ("integer", ""), "name": ("string", "new name")}, view_only=True)
    def rename_map(self, map_id, name):
        x = self.maps[int(map_id)]
        x.name = str(name)
        self.push_maps()
        return x.info()

    @command("Blur or sharpen a map by a B-factor: its Fourier coefficients are multiplied by exp(-B/(4 d^2)). "
             "B > 0 blurs (weak, disordered features come out), B < 0 sharpens (detail at high resolution), 0 restores "
             "the map as read. Applied to the map as read, not added to the current B; the level stays in sigma. "
             "B is capped (map info b_limits): at most +1000 Å², and sharpening at most -300 Å² and no more than a "
             "10^6-fold boost at the data's resolution (e.g. -179 Å² at 1.8 Å); a value outside is set to the limit.",
             {"map_id": ("integer", "map id"), "b": ("number", "B in Å² (e.g. 50 to blur, -30 to sharpen, 0 to reset)")},
             view_only=True)
    def blur_map(self, map_id, b):
        x = self.maps.get(int(map_id))
        if x is None:
            raise ValueError(f"no map {map_id}")
        try:
            want = float(b)
        except (TypeError, ValueError):
            raise ValueError(f"B must be a number, not {b!r}") from None
        if want != want or want in (float("inf"), float("-inf")):
            raise ValueError("B must be a finite number")
        with self.lock:                  # one blur at a time (requests run in threads)
            got = x.blur(want)
        self.push_maps()
        self.broadcast({"type": "maps_changed"})
        what = "as read" if not got else ("blurred" if got > 0 else "sharpened") + f" by B = {got:+g} Å²"
        capped = round(want, 2) != got
        if capped:
            lo, hi = x.b_limits()
            d = x.data_d_min()
            why = (f"sharpening limit for {d:.2f} Å data" if got == lo and lo > -300 and d else
                   "lowest B allowed" if got == lo else "highest B allowed")
            what += f" (asked {want:+g}: capped at the {why})"
        self.say(f"map [{x.id}] {x.name} {what} (rms {x.rms:.3g})")
        return {**x.info(), "requested_b": want, "capped": capped}

    @command("Close a map.", {"map_id": ("integer", "")})
    def close_map(self, map_id):
        self._require_no_rsr()
        map_id = int(map_id)
        x = self.maps.pop(map_id, None)
        if x is None:
            raise ValueError(f"no map {map_id}")
        self.say(f"closed map [{map_id}] {x.name}" + (" (Compute difference maps in the Kinetic tab brings it back "
                                                      "from the cache)" if getattr(x, "kin_ds", None) else ""))
        if self.refinement_map == map_id:
            self.refinement_map = None
        if self.diff_map == map_id:
            self.diff_map = None
        self.push_maps()
        self.push_rsr_settings()
        return "ok"

    @command("Hide every map, or the given ones (they stay loaded; show them again from the map list).",
             {"maps": ("array", "map ids (default: all)")}, view_only=True)
    def hide_maps(self, maps=None):
        xs = list(self.maps.values()) if not maps else [self.maps[int(i)] for i in maps]
        for x in xs:
            x.visible = False
        self.push_maps()
        return [x.id for x in xs]

    @command("Rename a molecule (the name shown in the panel, state and results).",
             {"mol": ("integer", "molecule id"), "name": ("string", "new name")}, view_only=True)
    def rename_molecule(self, mol, name):
        m = self.mol(int(mol))
        name = str(name).strip()
        if not name:
            raise ValueError("give a name")
        if any(o.name == name for o in self.molecules.values() if o is not m):
            raise ValueError(f"there is a model called {name!r} already (sessions find models by name)")
        m.name = name
        self.push_model(m)
        if any(m.id in [mx["dark"]] + [c["mol"] for c in mx["lights"]] for mx in self.mixtures.values()):
            self.push_mixtures()             # its mixed models show its name
        return {"mol": m.id, "name": m.name}

    @command("Close a molecule.", {**MOL})
    def close_molecule(self, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        del self.molecules[m.id]
        self.active_mol = next(iter(self.molecules), None)
        self.broadcast({"type": "close_molecule", "mol": m.id})
        hit = False
        for mx in self.mixtures.values():        # a closed light leaves its mixed models; a closed dark is reported
            n = len(mx["lights"])
            mx["lights"] = [c for c in mx["lights"] if c["mol"] in self.molecules]
            if len(mx["lights"]) != n or mx["dark"] == m.id:
                hit = True
                self.say(f"{mx['name']}: " + ("its dark model is closed: D on another model" if mx["dark"] == m.id
                                              else f"{m.name} is no longer one of its lights"))
        if hit:
            self.push_mixtures()
            self.push_kinetic()
        return "ok"

    @command("Set which molecule edits apply to.", {"mol": ("integer", "molecule id")}, view_only=True)
    def set_active_molecule(self, mol):
        self.mol(mol)
        self.active_mol = int(mol)
        self.broadcast({"type": "active_molecule", "mol": self.active_mol})
        return self.active_mol

    def push_display(self, m):
        self.broadcast({"type": "mol_display", "mol": m.id, **m.display()})

    @command("Draw only whole residues within `radius` Å of the given atoms (in every visible molecule, or in `mols`), "
             "like PyMOL's byres ... within: for figures and uncluttered views. clear=true draws everything again. Saved "
             "views and tour stops keep the zone.",
             {"atoms": ("array", "atom specs the zone is around"), "radius": ("number", "Å (default 5)"),
              "mols": ("array", "molecule ids (default: all visible)"), "clear": ("boolean", "draw all residues again")},
             view_only=True)
    def show_zone(self, atoms=None, radius=5.0, mols=None, clear=False):
        targets = [self.molecules[int(i)] for i in mols] if mols else [m for m in self.molecules.values() if m.visible]
        if clear:
            for m in targets if mols else self.molecules.values():
                m.zone = None
                self.push_display(m)
            return {"zone": None}
        if not atoms:
            raise ValueError("give atoms (or clear=true)")
        pts = np.array([self.point(a) for a in ([atoms] if isinstance(atoms, str) else atoms)])
        out = {}
        for m in targets:
            if not len(m.xyz):
                continue
            d = cKDTree(pts).query(m.xyz)[0]
            m.zone = sorted({k[:3] for k, dd in zip(m.keys, d) if dd <= float(radius)})
            self.push_display(m)
            out[m.name] = [f"{c}/{n}{i}" for c, n, i in m.zone]
        return {"radius": radius, "residues": out}

    @command("Show or hide a molecule, set its carbon colour, drawing style or hydrogens. The panel checkboxes call this too, so "
             "`state` always reports what the user sees.",
             {"mol": ("integer", "molecule id"), "visible": ("boolean", ""), "color": ("string", "css colour for carbons, "
              "e.g. '#ff80c0' or 'cyan'; 'default' resets"), "style": ("string", "'sticks', 'lines' or 'cartoon' (main chain as a tube, side chains as sticks)"),
              "hydrogens": ("boolean", "show hydrogens")}, view_only=True)
    def set_molecule(self, mol, visible=None, color=None, style=None, hydrogens=None):
        m = self.mol(mol)
        if visible is not None:
            m.visible = bool(visible)
        if color:
            m.color = None if color == "default" else str(color)
        if style:
            if style not in ("sticks", "lines", "cartoon"):
                raise ValueError("style must be 'sticks', 'lines' or 'cartoon' (main chain as a tube, side chains as sticks)")
            m.style = style
        if hydrogens is not None:
            m.hydrogens = bool(hydrogens)
        self.push_display(m)
        return {"mol": m.id, **m.display()}

    @command("Show only this molecule (hide all others).", {"mol": ("integer", "molecule id")}, view_only=True)
    def solo(self, mol):
        keep = self.mol(mol).id
        for m in self.molecules.values():
            m.visible = m.id == keep
            self.push_display(m)
        return {m.id: m.visible for m in self.molecules.values()}

    # ====================================================== map analysis
    @command("List strongest peaks (positive and negative) of a map, with the nearest atom of the active "
             "molecule. Useful for difference maps in time-resolved work.",
             {"map_id": ("integer", ""), "sigma": ("number", "threshold (default 3.5)"),
              "max_peaks": ("integer", "default 30"), "max_distance": ("number", "only peaks within this "
                                                                                 "distance of the model (default 4 Å; 0 = anywhere)"),
              **MOL},
             view_only=True)
    def peaks(self, map_id, sigma=3.5, max_peaks=30, max_distance=4.0, mol=None):
        """Each peak carries its rank among all peaks of the same sign in the whole cell ('rank' of 'of'), so a peak can be
        judged against the noise ("the 15th of 560 peaks above 3.5σ")."""
        from .maps import SymMapper

        x = self.maps[int(map_id)]
        m = self.mol(mol)
        sym = SymMapper(m.st, m.xyz, mask=np.array([e != "H" for e in m.elements]))
        out, totals = [], {}
        for neg in ([False, True] if x.kind == "diff" else [False]):
            found = x.peaks(sigma, negative=neg)
            totals["negative" if neg else "positive"] = len(found)
            n_sign = 0
            for rank, (xyz, h) in enumerate(found, 1):
                pos, d, ai = sym.nearest(xyz)
                if (max_distance and d > max_distance) or any(np.linalg.norm(np.array(o["xyz"]) - pos) < 0.7 for o in out):
                    continue
                out.append({"height_sigma": round(-h if neg else h, 2), "xyz": [round(float(v), 2) for v in pos],
                            "nearest": self._atom_label(m, ai), "distance": round(d, 2),
                            "rank": rank, "of": len(found)})
                n_sign += 1
                if n_sign >= 2 * max_peaks:
                    break
        out.sort(key=lambda p: -abs(p["height_sigma"]))
        self.say(f"peaks in [{x.id}] {x.name} above {sigma}σ, whole cell: " + ", ".join(f"{n} {k}" for k, n in totals.items()))
        return out[:max_peaks]

    @command("List ligands (non-polymer, non-water residues) with a guess whether each is relevant: common "
             "additives (PEG, EDO, GOL, SO4, buffers, Na/Cl, detergents, lipids/alkanes) and uncoordinated metals are flagged not "
             "relevant.", {**MOL, "relevant_only": ("boolean", "only the relevant ones")}, view_only=True)
    def ligands(self, mol=None, relevant_only=False):
        out = edit.list_ligands(self.mol(mol))
        return [l for l in out if l["relevant"]] if relevant_only else out

    @command("Correlation between two maps around residues (e.g. compare an Fo-Fo map with an Fc-Fc map). "
             "Computed on a grid within radius of the residues' atoms.",
             {"map_a": ("integer", ""), "map_b": ("integer", ""), **RANGE,
              "radius": ("number", "Å around atoms (default 2.5)")}, view_only=True)
    def map_correlation(self, map_a, map_b, chain, start, end, radius=2.5):
        m = self.mol()
        idx = [i for i, k in enumerate(m.keys) if k[0] == chain and start <= k[1] <= end]
        if not idx:
            raise ValueError("no atoms in range")
        pts = m.xyz[idx]
        a, b = self.maps[int(map_a)], self.maps[int(map_b)]
        lo, hi = pts.min(0) - radius, pts.max(0) + radius
        g = np.mgrid[lo[0]:hi[0]:0.4, lo[1]:hi[1]:0.4, lo[2]:hi[2]:0.4].reshape(3, -1).T
        d, _ = cKDTree(pts).query(g)
        g = g[d < radius]
        va = np.array([a.value_at(p) for p in g])
        vb = np.array([b.value_at(p) for p in g])
        return {"cc": float(np.corrcoef(va, vb)[0, 1]), "n_points": int(len(g)),
                "rms_a_sigma": float(va.std() / a.rms), "rms_b_sigma": float(vb.std() / b.rms)}

    @command("Map value (in sigma of each map's whole-cell rms) at each atom of a residue range, for the given maps (default: "
             "the visible maps). Visibility is not changed. Give `atoms` instead of a range to sample a list of atom specs.",
             {"chain": RANGE["chain"], "start": RANGE["start"], "end": RANGE["end"], **MAPS, **MOL,
              "atoms": ("array", "list of atom specs instead of a residue range; " + ATOM_SPEC)}, view_only=True)
    def density_at_atoms(self, chain=None, start=None, end=None, maps=None, mol=None, atoms=None):
        m = self.mol(mol)
        if atoms:
            pairs = []
            for a in ([atoms] if isinstance(atoms, (str, dict)) else atoms):
                mm, idx = self.atoms(a, mol)
                pairs += [(mm, i) for i in idx]
        else:
            if chain is None or start is None:
                raise ValueError("give chain, start (and end), or atoms")
            end = start if end is None else end
            pairs = [(m, i) for i, k in enumerate(m.keys) if k[0] == chain and int(start) <= k[1] <= int(end)]
            if not pairs:
                raise ValueError(f"no atoms in {chain}/{start}-{end} of molecule {m.id}")
        out = {}
        for x in self.map_list(maps):
            out[self.map_key(x)] = {(self._atom_label(mm, i) if mm is m else f"{mm.id}#{self._atom_label(mm, i)}"):
                                    self.sigma(x, mm.xyz[i]) for mm, i in pairs}
        return out

    @command("Distance between two atoms, possibly in different molecules. Without altlocs, every pair of conformers is listed.",
             {"a": ("string", ATOM_SPEC), "b": ("string", ATOM_SPEC), **MOL}, view_only=True)
    def distance(self, a, b, mol=None):
        ma, ia = self.atoms(a, mol)
        mb, ib = self.atoms(b, mol)
        lab = lambda mm, i: f"{mm.id}#{self._atom_label(mm, i)}"
        pairs = [{"a": lab(ma, i), "b": lab(mb, j), "distance": round(float(np.linalg.norm(ma.xyz[i] - mb.xyz[j])), 3)}
                 for i in ia for j in ib if not (ma is mb and i == j)]
        if not pairs:
            raise ValueError("no atom pairs")
        if len(pairs) == 1:
            return pairs[0]
        return {"pairs": pairs, "min": min(p["distance"] for p in pairs), "max": max(p["distance"] for p in pairs)}

    @command("Density profile along the line between two atoms (or points): map values in σ at n evenly spaced points, the "
             "lowest value between the ends and its ratio to the mean of the two end values (≈1: continuous density, a bond; "
             "≪1: a gap). Uses the first conformer unless an altloc is given.",
             {"a": ("string", ATOM_SPEC), "b": ("string", ATOM_SPEC), **MAPS, **MOL,
              "n": ("integer", "number of points including the ends (default 11)")}, view_only=True)
    def density_profile(self, a, b, maps=None, mol=None, n=11):
        pa, pb = self.point(a, mol), self.point(b, mol)
        n = max(3, int(n))
        ts = np.linspace(0, 1, n)
        pts = pa[None] + ts[:, None] * (pb - pa)[None]
        out = {"a": str(a), "b": str(b), "distance": round(float(np.linalg.norm(pb - pa)), 3),
               "t": [round(float(t), 3) for t in ts], "maps": {}}
        for x in self.map_list(maps):
            v = [self.sigma(x, p) for p in pts]
            inner = v[1:-1]
            k = int(np.argmin(inner))
            ends = (v[0] + v[-1]) / 2
            out["maps"][self.map_key(x)] = {
                "values": v, "min_between": inner[k], "min_at_t": round(float(ts[k + 1]), 3), "ends_mean": round(ends, 2),
                "min_over_ends": round(inner[k] / ends, 2) if abs(ends) > 1e-6 else None}
        return out

    @command("Map values (σ) at a point: x, y, z, or an atom spec plus an optional offset [dx, dy, dz] in Å.",
             {"x": ("number", ""), "y": ("number", ""), "z": ("number", ""), "atom": ("string", ATOM_SPEC),
              "offset": ("array", "[dx, dy, dz] in Å added to the atom position"), **MAPS, **MOL}, view_only=True)
    def density_at_point(self, x=None, y=None, z=None, atom=None, offset=None, maps=None, mol=None):
        if atom is not None:
            p = self.point(atom, mol)
        elif None not in (x, y, z):
            p = np.array([float(x), float(y), float(z)])
        else:
            raise ValueError("give x, y, z or atom")
        if offset:
            p = p + np.asarray([float(v) for v in offset])
        return {"xyz": [round(float(v), 3) for v in p], "values": {self.map_key(xm): self.sigma(xm, p) for xm in self.map_list(maps)}}

    # ================================================= views, tours, labels
    def _fresh_view(self):
        """Ask the browser for its current view (messages are ordered, so a preceding goto is already applied)."""
        try:
            v = self.ask_client("view_request", {}, timeout=3)
            if isinstance(v, dict):
                self.view.update({k: v[k] for k in ("center", "orient", "zoom", "slab") if k in v})
        except Exception:
            pass          # no browser connected: use the last reported view
        return self.view

    def _real_display(self, m):
        """Display state without the figure preview's look."""
        if self.preview is not None and m.id in self.preview["saved"]:
            st, zn = self.preview["saved"][m.id]
            return m.display(style=st, zone=zn)
        return m.display()

    def _annotations_with_clicks(self):
        """API labels plus the labels the user made by clicking atoms in the viewer (so views and tour stops keep them)."""
        ann = json.loads(json.dumps(self.annotations))
        for mid, i in self.view.get("labelled") or []:
            m = self.molecules.get(int(mid))
            if m is not None and 0 <= int(i) < len(m.keys):
                spec = f"{m.id}#{self._atom_label(m, int(i))}"
                if spec not in ann["labels"]:
                    ann["labels"].append(spec)
        return ann

    def _snapshot(self):
        v = self._fresh_view()
        return {
            "center": v.get("center"), "orient": v.get("orient"), "zoom": v.get("zoom"), "slab": v.get("slab"),
            "active_mol": {"id": self.active_mol, "name": self.molecules[self.active_mol].name} if self.active_mol in self.molecules else None,
            "molecules": [{"id": m.id, "name": m.name, **self._real_display(m)} for m in self.molecules.values()],
            "maps": [{"id": x.id, "name": x.name, "visible": x.visible, "level_sigma": x.level_sigma, "radius": x.radius,
                      "color": x.color} for x in self.maps.values()],
            "annotations": self._annotations_with_clicks(),
            "slice": json.loads(json.dumps(self.slice)),
        }

    @staticmethod
    def _match(items, d, used=()):
        """Object with the saved id if it still has the saved name, else the first unused one with that name (tours in a new
        session)."""
        x = items.get(d.get("id"))
        if x is not None and x.name == d.get("name") and x.id not in used:
            return x
        return next((y for y in items.values() if y.name == d.get("name") and y.id not in used), None)

    def _apply_snapshot(self, snap):
        used = set()
        for d in snap.get("molecules", []):
            m = self._match(self.molecules, d, used)
            if m:
                used.add(m.id)
                m.visible, m.color, m.style, m.hydrogens = d.get("visible", True), d.get("color"), d.get("style"), d.get("hydrogens")
                zr = d.get("zone_residues")
                m.zone = None if zr is None else [tuple(k) for k in zr]
                self.push_display(m)
        named = set()
        for d in snap.get("maps", []):
            x = self._match(self.maps, d, named)
            if x:
                named.add(x.id)
                x.visible, x.level_sigma = d.get("visible", x.visible), d.get("level_sigma", x.level_sigma)
                x.radius, x.color = d.get("radius", x.radius), d.get("color") or x.color
        if "maps" in snap:                    # maps not in the snapshot are hidden (a stop without a maps list
            for x in self.maps.values():      # leaves the maps as they are)
                if x.id not in named:
                    x.visible = False
        self.push_maps()
        act = snap.get("active_mol")
        if isinstance(act, dict) and self._match(self.molecules, act) is not None:
            self.set_active_molecule(self._match(self.molecules, act).id)
        ann = snap.get("annotations")
        if ann is not None:
            self.clear_annotations()
            for a in ann.get("labels", []):
                try:
                    self.label_atoms([a])
                except ValueError:
                    pass
            for e in ann.get("distances", []):
                try:
                    self.show_distance(e[0], e[1], style=e[2] if len(e) > 2 else "distance",
                                       label=e[3] if len(e) > 3 else None)
                except ValueError:
                    pass
        if isinstance(snap.get("slice"), dict):
            self._set_slice(snap["slice"])
        msg = {"type": "view_cmd"}
        for k in ("center", "orient", "zoom", "slab"):
            if snap.get(k) is not None:
                msg[k] = snap[k]
        self.view.update({k: msg[k] for k in ("center", "orient", "zoom", "slab") if k in msg})
        self.broadcast(msg)

    # ------------------------------------------------------------- map slices
    def _set_slice(self, d):
        sl = self.slice
        if d.get("style") in ("mesh", "slice"):
            sl["style"] = d["style"]
        if "map" in d:
            sl["map"] = None if d["map"] is None else int(d["map"])
        if "lock" in d:
            lk = d["lock"]
            sl["lock"] = None if not lk else {"center": [float(v) for v in lk["center"]],
                                              "orient": [float(v) for v in lk["orient"]]}
        for k in ("depth", "thickness"):
            if d.get(k) is not None:
                sl[k] = float(d[k])
        self.broadcast({"type": "slice", **sl})

    def slice_from_client(self, m):
        """The user changed the slice in the viewer."""
        self._set_slice({k: m[k] for k in ("style", "map", "lock", "depth", "thickness") if k in m})

    def _slice_map(self):
        sl = self.slice
        if sl["map"] in self.maps:
            return self.maps[sl["map"]]
        return next((x for x in self.maps.values() if x.visible), None)

    def _slice_plane(self):
        """(centre on the plane, axes rows x, y, normal) of the slice as drawn."""
        from scipy.spatial.transform import Rotation
        sl = self.slice
        if sl["lock"]:
            c, q = np.array(sl["lock"]["center"]), sl["lock"]["orient"]
        else:
            v = self.view
            c, q = np.array(v.get("center") or [0, 0, 0], float), v.get("orient")
        axes = Rotation.from_quat(q).as_matrix() if q else np.eye(3)
        return c + sl["depth"] * axes[2], axes

    def _slice_stats(self, x):
        """Strongest positive and negative value on the slice (with thickness: within it), with the nearest atoms."""
        c, axes = self._slice_plane()
        r, sl = x.radius, self.slice
        step = 0.25
        n = int(2 * r / step) + 1
        nt = 13 if sl["thickness"] > 0.01 else 1
        dt = sl["thickness"] / 12 if nt > 1 else 0.0
        arr = np.zeros((n, n, nt), dtype=np.float32)
        tr = gemmi.Transform()
        tr.mat.fromlist(np.column_stack([axes[0] * step, axes[1] * step, axes[2] * dt]).tolist())
        tr.vec.fromlist((c - r * axes[0] - r * axes[1] - (sl["thickness"] / 2 if nt > 1 else 0) * axes[2]).tolist())
        x.grid.interpolate_values(arr, tr)
        sig = (arr - x.mean) / x.rms
        mols = [m for m in self.molecules.values() if m.visible and len(m.xyz)]
        out = {}
        for label, idx in (("max", np.unravel_index(np.argmax(sig), sig.shape)),
                           ("min", np.unravel_index(np.argmin(sig), sig.shape))):
            i, j, k = (int(v) for v in idx)
            p = tr.apply(gemmi.Vec3(i, j, k))
            p = np.array([p.x, p.y, p.z])
            e = {"sigma": round(float(sig[i, j, k]), 2), "xyz": [round(float(v), 2) for v in p]}
            best = None
            for m in mols:
                d, ai = cKDTree(m.xyz).query(p)
                if best is None or d < best[0]:
                    best = (d, m, ai)
            if best:
                e["nearest"] = (f"{best[1].id}#" if len(mols) > 1 else "") + self._atom_label(best[1], best[2])
                e["distance"] = round(float(best[0]), 2)
            out[label] = e
        return {"map": self.map_key(x), "center": [round(float(v), 3) for v in c],
                "normal": [round(float(v), 4) for v in axes[2]], "half_width": r, **out}

    @command("Map slices, as in shared pages: style='slice' draws the map as a plane (green +, red -; blue for density "
             "maps; brighter towards 3x level, contour lines at 1, 2, 4... x level) instead of mesh contours. The plane faces "
             "the viewer through the centre and follows the view, unless it is fixed in the molecule (fix=true, or atoms=...). "
             "Returns where the plane is and the strongest positive / negative value on it, with the nearest atoms.",
             {"style": ("string", "'slice' or 'mesh'"),
              "map_id": ("integer", "map drawn on the slice (default: the first visible map; 0 = back to that default)"),
              "atoms": ("array", "plane through these atoms (3 or more: best plane; 2: the plane holding that line that "
                                 "faces the viewer most); turns the view onto it and fixes it; implies style='slice'"),
              "fix": ("boolean", "true: fix the plane where it is now; false: let it follow the view again"),
              "depth": ("number", "move the plane along its normal (Å)"),
              "thickness": ("number", "show the strongest value within ± thickness/2 of the plane (Å; 0 = the plane)"),
              **MOL}, view_only=True)
    def slice(self, style=None, map_id=None, atoms=None, fix=None, depth=None, thickness=None, mol=None):
        d = {}
        if style is not None:
            if style not in ("slice", "mesh"):
                raise ValueError("style: 'slice' or 'mesh'")
            d["style"] = style
        if map_id is not None:
            if int(map_id) and int(map_id) not in self.maps:
                raise ValueError(f"no map {map_id}; maps: {list(self.maps)}")
            d["map"] = int(map_id) or None
        if atoms:
            self.frame_atoms(atoms, mol)
            d["lock"] = {"center": list(self.view["center"]), "orient": self.view.get("orient") or [0, 0, 0, 1]}
            d.setdefault("style", "slice")
            d["depth"] = 0.0
        elif fix is True:
            v = self._fresh_view()
            d["lock"] = {"center": list(v["center"]), "orient": v.get("orient") or [0, 0, 0, 1]}
        elif fix is False:
            d["lock"] = None
        if depth is not None:
            d["depth"] = depth
        if thickness is not None:
            d["thickness"] = max(0.0, float(thickness))
        if not atoms:
            self._fresh_view()
        self._set_slice(d)
        out = {"slice": self.slice}
        x = self._slice_map()
        if x is None:
            out["note"] = "no map is visible: the plane is drawn empty"
        elif self.slice["style"] == "slice":
            out["plane"] = self._slice_stats(x)
        return out

    @command("Save the current view under a name: centre, rotation, zoom, slab, visible molecules (and colours), visible maps "
             "and their levels, labels/distances set through the API. Stored in <workdir>/.moorlight/views.json.",
             {"name": ("string", "view name")}, view_only=True)
    def save_view(self, name):
        self.views[str(name)] = self._snapshot()
        self._write_json("views.json", self.views)
        return {"saved": name, "views": list(self.views)}

    @command("Restore a saved view (see save_view). Maps and molecules are matched by name.",
             {"name": ("string", "view name")}, view_only=True)
    def restore_view(self, name):
        if name not in self.views:
            raise ValueError(f"no view {name!r}; saved views: {list(self.views)}")
        self._apply_snapshot(self.views[name])
        return {"restored": name}

    @command("List saved views.", view_only=True)
    def list_views(self):
        return list(self.views)

    def push_tour(self):
        self.broadcast({"type": "tour", "title": self.tour["title"], "index": self.tour_index,
                        "stops": [{"name": st.get("name", ""), "text": st.get("text", "")} for st in self.tour["stops"]]})

    @command("Add the current view as a stop of the tour, with a short text shown to the user next to the view. A tour can be "
             "saved (tour_save) and stepped through in the viewer with ◀ ▶ without an agent.",
             {"text": ("string", "what to look at, one to three sentences"), "name": ("string", "short stop name"),
              "index": ("integer", "insert at this position (default: append)"),
              "replace": ("boolean", "replace the stop at `index` instead of inserting"),
              "title": ("string", "tour title (optional)")}, view_only=True)
    def tour_add(self, text="", name=None, index=None, replace=False, title=None):
        stop = {"name": name or f"stop {len(self.tour['stops']) + 1}", "text": text, "view": self._snapshot()}
        stops = self.tour["stops"]
        if title:
            self.tour["title"] = title
        if index is None:
            stops.append(stop)
            self.tour_index = len(stops) - 1
        else:
            index = int(index)
            if replace:
                stops[index] = stop
            else:
                stops.insert(index, stop)
            self.tour_index = index
        self.push_tour()
        return {"stops": len(stops), "index": self.tour_index}

    @command("Go to a tour stop: index (0-based) or step (+1 next, -1 previous).",
             {"index": ("integer", "stop index"), "step": ("integer", "+1 / -1")}, view_only=True)
    def tour_goto(self, index=None, step=None):
        stops = self.tour["stops"]
        if not stops:
            raise ValueError("no tour loaded")
        i = int(index) if index is not None else self.tour_index + int(step or 1)
        i = max(0, min(len(stops) - 1, i))
        self.tour_index = i
        self._apply_snapshot(stops[i]["view"])
        self.push_tour()
        return {"index": i, "of": len(stops), "name": stops[i].get("name"), "text": stops[i].get("text")}

    @command("Save the tour: a session manifest (as save_session) with the stops, their views and texts, and the models "
             "and maps they show, opening on the first stop. Local or host:/path; the user and co-reviewers step through "
             "it with ◀ ▶, no agent needed.",
             {"path": ("string", "output .json path (.moorlight.json added if it has no .json)"),
              "title": ("string", "tour title")}, view_only=True)
    def tour_save(self, path, title=None):
        if not self.tour["stops"]:
            raise ValueError("the tour has no stops (tour_add)")
        if title:
            self.tour["title"] = title
        return self._write_session(path, title=self.tour["title"] or None, tour_start=0)

    @command("Open a tour (a session manifest with stops, or an older tour file) and go to its first stop. Models and "
             "maps it needs that are not open yet are opened first.",
             {"path": ("string", "tour .json, local or host:/path"),
              "load_files": ("boolean", "open the models/maps it lists that are missing (default true)")},
             view_only=True)
    def tour_load(self, path, load_files=True):
        r = self.load_session(path, load_files=load_files)
        if not self.tour["stops"]:
            raise ValueError(f"{path} has no tour stops")
        if self.tour_index < 0:
            r["tour"] = self.tour_goto(0)
        return r

    @command("Remove all tour stops.", view_only=True)
    def tour_clear(self):
        self.tour = {"title": "", "stops": []}
        self.tour_index = -1
        self.push_tour()
        return "ok"

    def _ref(self, spec, mol=None):
        m, idx = self.atoms(spec, mol, all_altlocs=False)
        if len({m.keys[i][3] for i in idx}) > 1:
            raise ValueError(f"{spec!r} names a residue; give an atom")
        return m, idx[0]

    @command("Label atoms in the 3D view (labels also appear in screenshots).",
             {"atoms": ("array", "list of atom specs; " + ATOM_SPEC), **MOL,
              "clear": ("boolean", "remove existing labels first")}, view_only=True)
    def label_atoms(self, atoms, mol=None, clear=False):
        if isinstance(atoms, (str, dict)):
            atoms = [atoms]
        refs = [self._ref(a, mol) for a in atoms]
        if clear:
            self.annotations["labels"] = []
        self.annotations["labels"] += [f"{m.id}#{self._atom_label(m, i)}" for m, i in refs]
        self.broadcast({"type": "annotate", "clear_labels": bool(clear), "labels": [{"mol": m.id, "idx": i} for m, i in refs]})
        return [self._atom_label(m, i) for m, i in refs]

    @command("Select atoms in the viewer, as the user does by clicking them: they get labels and become the labelled atoms "
             "that tools take (the decomposition around the labelled atoms, H-bonds, Show only near, the figure look). "
             "mode: replace (default), add or remove. Atom specs, or whole residues ('A/85': its heavy atoms); within: also "
             "every heavy atom within that many Å of them (same molecule). An empty list with mode replace clears the "
             "selection. At most 200 atoms.",
             {"atoms": ("array", "atom or residue specs; " + ATOM_SPEC), "mode": ("string", "replace, add or remove"),
              "within": ("number", "also the atoms within this many Å of them"), **MOL}, view_only=True)
    def select_atoms(self, atoms=None, mode="replace", within=None, mol=None):
        if mode not in ("replace", "add", "remove"):
            raise ValueError("mode must be replace, add or remove")
        atoms = [] if atoms is None else ([atoms] if isinstance(atoms, (str, dict)) else list(atoms))
        picked = []
        for spec in atoms:
            m, idx = self.atoms(spec, mol, all_altlocs=False)
            picked += [(m.id, i) for i in idx]
        if within and picked:
            by = {}
            for mid, i in picked:
                by.setdefault(mid, []).append(i)
            for mid, idx in by.items():
                m = self.molecules[mid]
                near = set()
                for js in cKDTree(m.xyz).query_ball_point(m.xyz[idx], float(within)):
                    near.update(js)
                picked += [(mid, i) for i in sorted(near) if m.elements[i] != "H"]
        picked = list(dict.fromkeys(picked))
        if len(picked) > 200:
            raise ValueError(f"{len(picked)} atoms: too many to select (at most 200); use fewer atoms or a smaller radius")
        self.broadcast({"type": "select", "mode": mode, "atoms": [{"mol": a, "idx": b} for a, b in picked]})
        if mode == "replace":
            self.annotations["labels"] = []
        return {"mode": mode, "atoms": [f"{mid}#{self._atom_label(self.molecules[mid], i)}" for mid, i in picked]}

    @command("Draw a dashed line between two atoms (also in screenshots and figures): style 'distance' (with its value) or "
             "'hbond' (thinner, blue, no value unless label=true).",
             {"a": ("string", ATOM_SPEC), "b": ("string", ATOM_SPEC),
              "style": ("string", "'distance' (default) or 'hbond'"),
              "label": ("boolean", "show the value (default: true for distance, false for hbond)"), **MOL}, view_only=True)
    def show_distance(self, a, b, mol=None, style="distance", label=None):
        if style not in ("distance", "hbond"):
            raise ValueError("style: 'distance' or 'hbond'")
        label = (style == "distance") if label is None else bool(label)
        (ma, ia), (mb, ib) = self._ref(a, mol), self._ref(b, mol)
        self.annotations["distances"].append([f"{ma.id}#{self._atom_label(ma, ia)}", f"{mb.id}#{self._atom_label(mb, ib)}",
                                              style, label])
        self.broadcast({"type": "annotate", "distances": [{"a": {"mol": ma.id, "idx": ia}, "b": {"mol": mb.id, "idx": ib},
                                                            "style": style, "label": label}]})
        return round(float(np.linalg.norm(ma.xyz[ia] - mb.xyz[ib])), 3)

    @command("Find and draw hydrogen bonds of the given residues or atoms: N/O pairs within max_dist Å to other residues "
             "(of the same molecule, waters included). Drawn as 'hbond' dashes; returns the list with distances.",
             {"atoms": ("array", "residue or atom specs, e.g. ['A/85', 'A/401']"),
              "max_dist": ("number", "Å (default 3.3)"), "label": ("boolean", "show the distances (default false)"),
              **MOL}, view_only=True)
    def show_hbonds(self, atoms, max_dist=3.3, label=False, mol=None):
        if isinstance(atoms, str):
            atoms = [atoms]
        found, seen = [], set()
        for spec in atoms:
            m, idx = self.atoms(spec, mol)
            polar = [i for i in idx if m.elements[i] in ("N", "O")]
            own = {m.keys[i][:3] for i in idx}
            tree = cKDTree(m.xyz)
            for i in polar:
                for j in tree.query_ball_point(m.xyz[i], float(max_dist)):
                    if m.elements[j] not in ("N", "O") or m.keys[j][:3] in own:
                        continue
                    ai, aj = m.keys[i][4], m.keys[j][4]
                    if ai and aj and ai != aj:                 # different conformers do not bond
                        continue
                    key = (m.id, min(i, j), max(i, j))
                    if key in seen:
                        continue
                    seen.add(key)
                    d = float(np.linalg.norm(m.xyz[i] - m.xyz[j]))
                    self.show_distance(f"{m.id}#{self._atom_label(m, i)}", f"{m.id}#{self._atom_label(m, j)}",
                                       style="hbond", label=label)
                    found.append({"a": self._atom_label(m, i), "b": self._atom_label(m, j), "distance": round(d, 2)})
        return sorted(found, key=lambda x: x["distance"])

    @command("Remove all labels and distance lines.", view_only=True)
    def clear_annotations(self):
        self.annotations = {"labels": [], "distances": []}
        self.view["labelled"] = []
        self.broadcast({"type": "annotate", "clear_labels": True, "clear_distances": True})
        return "ok"

    # ========================================================= refinement
    def _recip_data(self):
        """MTZ with observed data (F/SIGF or I/SIGI) for reciprocal-space refinement: the refinement map's file first,
        then any other loaded MTZ. Returns (path, columns) or (None, None)."""
        from .recip import data_columns
        if self.data_file:
            cols = self.data_file_columns or data_columns(self.data_file)
            if cols:
                return self.data_file, cols
        order = ([self.maps[self.refinement_map]] if self.refinement_map in self.maps else []) + list(self.maps.values())
        for x in order:
            p = getattr(x, "path", None)
            if not p or not p.lower().endswith(".mtz") or p.endswith("difference_data.mtz"):
                continue
            if p not in self._data_cols:
                self._data_cols[p] = data_columns(p)
            if self._data_cols[p]:
                return p, self._data_cols[p]
        return None, None

    def _recip_engine(self, m):
        """TorchRef refinement of molecule m against the observed data (None without data), built when needed."""
        from .recip import RecipEngine
        data, cols = self._recip_data()
        if not data:
            return None
        e = self._recip
        if e is None or not e.fits(m, data, self.cif_paths, cols):
            self.broadcast({"type": "status", "text": f"setting up TorchRef refinement of {m.name} against "
                                                      f"{os.path.basename(data)} ({cols})…"})
            self._recip = None
            e = self._recip = RecipEngine(m, data, self.cif_paths, columns=cols)
            self.say(f"TorchRef refinement of {m.name}: {e.n} atoms, {e.reflections} reflections ({cols}) on "
                     f"{_device_name(e.device)}, set up in {e.build_time:.1f} s" + (f" – {e.note}" if e.note else ""))
        return e

    def _space(self, space=None):
        """Refinement space for the next job: the given one, else the chosen one; reciprocal only where possible."""
        chosen = space is None
        space = space or self.rsr_space
        if space not in ("reciprocal", "real"):
            raise ValueError("space must be 'reciprocal' or 'real'")
        if space == "reciprocal" and not self._reciprocal_available():
            if chosen:                       # the switch says reciprocal but there are no data: real space (button greyed)
                return "real"
            raise ValueError("reciprocal-space refinement needs observed data (an MTZ with F/SIGF or I/SIGI) and the "
                             "map target")
        return space

    def _reciprocal_available(self):
        return self.rsr_target == "map" and self._recip_data()[0] is not None

    def _start_rsr(self, m, idx, altloc=None, weight=None, space=None):
        from .rsr import RSRJob
        from .recip import RecipJob
        last = [0.0]

        def on_update(job):
            now = time.time()
            if now - last[0] > 0.04:
                last[0] = now
                self.broadcast({"type": "rsr_coords", "mol": m.id, "idx": job.moving_mol.tolist(),
                                "xyz": np.round(job.moving_coords(), 3).ravel().tolist()})

        if self._space(space) == "reciprocal":
            # TorchRef's full loss (ML against all reflections + geometry of the whole model); only the zone's
            # coordinates are given to the optimiser
            try:
                eng = self._recip_engine(m)
            except Exception as e:
                raise RuntimeError(f"reciprocal-space refinement could not be set up ({type(e).__name__}: {e}); "
                                   "choose Real space to fit the map instead") from None
            if eng is not None:
                job = RecipJob(eng, m, idx, altloc=altloc, on_update=on_update)
                self.rsr = job
                self.broadcast({"type": "rsr_start", "mol": m.id, "idx": job.moving_mol.tolist(), "altloc": job.altloc,
                                "space": "reciprocal"})
                return job
        use_map = self.rsr_target in ("map", "both")
        use_diff = self.rsr_target in ("difference", "both")
        xmap = self.maps.get(self.refinement_map) if (use_map and self.refinement_map) else None
        dmap = self.maps.get(self.diff_map) if (use_diff and self.diff_map) else None
        if use_diff and dmap is None:
            raise ValueError("the difference target needs a Δ map: any map (Δ on its row in a map list, the Δ map "
                             "choice under Refinement, or set_refinement_options diff_map=)")
        if xmap is None and dmap is None:
            self.say("warning: no refinement map set – regularising geometry only")
        if dmap is not None:
            self.say(f"difference target: map [{dmap.id}] {dmap.name}")
        dark = self.molecules.get(self.dark_model) if self.dark_model not in (None, m.id) else None
        job = RSRJob(m, xmap, idx, weight=weight or self.rsr_weight, altloc=altloc,
                     cif_paths=self.cif_paths, on_update=on_update, nonbonded=self.rsr_nonbonded,
                     diff_map=dmap, diff_weight=self.rsr_diff_weight, dark_mol=dark)
        job.space = "real"
        self.rsr = job
        self.broadcast({"type": "rsr_start", "mol": m.id, "idx": job.moving_mol.tolist(), "altloc": job.altloc,
                        "space": "real"})
        return job

    @staticmethod
    def _refine_summary(st):
        if st.get("space") == "reciprocal":
            msg = (f"R {st['r_work_start']:.4f} → {st['r_work']:.4f}, Rfree {st['r_free_start']:.4f} → {st['r_free']:.4f}"
                   f", bond rmsd {st.get('bond_rmsd', 0):.3f} Å")
        else:
            msg = f"real-space fit: bond rmsd {st.get('bond_rmsd', 0):.3f} Å"
            if "mean_density_sigma" in st:
                msg += f", density {st['mean_density_sigma']:.2f}σ"
            if "diff_cc" in st:
                msg += f", difference CC {st['diff_cc']:.2f}"
        if "max_shift" in st:
            msg += f", max shift {st['max_shift']:.2f} Å"
        return msg

    def _rsr_loop(self, job):
        while self.rsr is job:
            job.run(max_steps=400)
            st = job.status
            self.broadcast({"type": "rsr_coords", "mol": job.mol.id, "idx": job.moving_mol.tolist(),
                            "xyz": np.round(job.moving_coords(), 3).ravel().tolist()})
            self.broadcast({"type": "rsr_status", **{k: v for k, v in st.items() if k != "terms"}})
            # idle until a pull arrives or the job is finished
            while self.rsr is job and not job.pulls:
                time.sleep(0.03)

    @command("Refine a residue range (or a sphere around one residue) in the chosen space (set_refinement_options "
             "space=, or space= here). 'reciprocal' (needs observed data: an MTZ with F/SIGF or I/SIGI): TorchRef's full "
             "loss (ML target against all reflections plus geometry of the whole model), with only the zone's "
             "coordinates given to the optimiser (B-factors and occupancies fixed). 'real': a fit to the refinement "
             "map with TorchRef restraints (also the difference target). With accept=false (default) the refinement "
             "stays live so the user can pull atoms; call accept_refinement / reject_refinement afterwards.",
             {**RANGE, "altloc": ("string", "refine only this alternative conformer"),
              "sphere_radius": ("number", "instead of a range: refine all residues within this radius of 'start'"),
              "weight": ("number", "map weight of the real-space fit (default 60; not used in reciprocal space)"),
              "space": ("string", "'reciprocal' or 'real' for this refinement (default: the chosen space)"),
              "accept": ("boolean", "accept automatically when converged"), **MOL})
    def refine(self, chain, start, end=None, altloc=None, sphere_radius=None, weight=None, accept=False, mol=None,
               space=None):
        self._require_no_rsr()
        m = self.mol(mol)
        end = start if end is None else end
        if sphere_radius:
            ch, ri, res = m.find_residue(chain, int(start))
            keys = m.neighbours_of_residues({(chain, int(start), "")}, float(sphere_radius))
            idx = [i for i, k in enumerate(m.keys) if k[:3] in keys and m.info[i][3] not in ("HOH",)]
        else:
            idx = [i for i, k in enumerate(m.keys) if k[0] == chain and int(start) <= k[1] <= int(end)]
        if not idx:
            raise ValueError("nothing to refine")
        job = self._start_rsr(m, idx, altloc, weight, space=space)
        if accept:
            st = {"space": job.space, **job.run()}
            self.rsr = None
            m.checkpoint()
            job.apply()
            self.push_model(m)
            self.broadcast({"type": "rsr_end"})
            self.say(f"refined {chain}/{start}-{end}: {self._refine_summary(st)}")
            return st
        self.rsr_thread = threading.Thread(target=self._rsr_loop, args=(job,), daemon=True)
        self.rsr_thread.start()
        where = ("in reciprocal space against " + os.path.basename(job.engine.data_path) if job.space == "reciprocal"
                 else "by real-space fit")
        self.say(f"refining {len(job.moving_mol)} atoms ({chain}/{start}-{end}{' alt ' + job.altloc if job.altloc else ''})"
                 f" {where} – drag atoms to pull, Enter accepts, Esc rejects")
        return {"moving_atoms": len(job.moving_mol), "space": job.space, "setup_s": round(job.build_time, 2)}

    def refine_atoms(self, idx, altloc=None):
        """UI entry: refine the residues containing these atom indices."""
        self._require_no_rsr()
        m = self.mol()
        res = {m.keys[i][:3] for i in idx}
        all_idx = [i for i, k in enumerate(m.keys) if k[:3] in res]
        job = self._start_rsr(m, all_idx, altloc)
        self.rsr_thread = threading.Thread(target=self._rsr_loop, args=(job,), daemon=True)
        self.rsr_thread.start()
        return {"moving_atoms": len(job.moving_mol)}

    def pull(self, atom, xyz):
        job = self.rsr
        if job is not None:
            job.set_pull(int(atom), xyz)

    @command("Accept the running refinement.")
    def accept_refinement(self):
        job = self.rsr
        if job is None:
            return "nothing to accept"
        job.running = False
        self.rsr = None
        if self.rsr_thread:
            self.rsr_thread.join(5)
        job.pulls.clear()
        st = job.run(max_steps=5)  # settle after the last pull
        st = {"space": job.space, **{k: v for k, v in st.items() if k != "terms"}}
        job.mol.checkpoint()
        job.apply()
        self.push_model(job.mol)
        self.broadcast({"type": "rsr_end"})
        self.say("accepted: " + self._refine_summary(st))
        return st

    @command("Update phases: compute new 2mFo-DFc and mFo-DFc maps from the current model with TorchRef (scaled to "
             "the observed data, sigma-A weighted) and put them in place of the shown maps from that data set, keeping "
             "their levels and colours. Use after rebuilding or refining so the maps carry the model's phases. Needs an "
             "MTZ with observed data (F/SIGF or I/SIGI).", {**MOL})
    def update_phases(self, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        eng = self._recip_engine(m)
        if eng is None:
            raise ValueError("updating phases needs an MTZ with observed data (F/SIGF or I/SIGI) loaded")
        eng.sync(m)
        d = os.path.join(self.workdir, ".moorlight", "phases")
        os.makedirs(d, exist_ok=True)
        out = os.path.join(d, os.path.splitext(m.name)[0] + "_phases.mtz")
        eng.write_map_coefficients(out)
        rw, rf = eng.rfactors()
        mtz = gemmi.read_mtz_file(out)
        mine = [x for x in self.maps.values() if getattr(x, "path", None) == eng.data_path and x.f]
        main = {"2fofc": ("FWT", "2FOFCWT", "2FOFCWT_no_fill", "FWT_fill"), "diff": ("DELFWT", "FOFCWT")}
        done = []
        for kind, f, phi, label in (("2fofc", "FWT", "PHWT", "2mFo-DFc"), ("diff", "DELFWT", "PHDELWT", "mFo-DFc")):
            cands = [x for x in mine if x.kind == kind]
            x = next((x for x in cands if x.id == self.refinement_map and kind == "2fofc"), None) \
                or next((x for x in cands if x.f in main[kind]), None) \
                or next((x for x in cands if x.visible), None)
            new = XMap.from_mtz(mtz, f, phi, kind, label if x is None else x.name, os.path.basename(out),
                                self.sample_rate, d_min=None if x is None else x.d_min)
            if x is None:                      # nothing from this data set shown yet: add the map
                new.path, new.visible = out, True
                self.maps[new.id] = new
                x = new
            else:
                x.resolution = new.resolution
                x.set_base(new.grid)          # keeps a blur / sharpening B
            done.append(f"[{x.id}] {x.name}")
        self.push_maps()
        self.broadcast({"type": "maps_changed"})
        self.say(f"phases updated from {m.name}: R {rw:.4f}, Rfree {rf:.4f}; " + ", ".join(done) +
                 f" recomputed (coefficients in {out})")
        return {"r_work": rw, "r_free": rf, "maps": done, "mtz": out}

    @command("Reject the running refinement.")
    def reject_refinement(self):
        job = self.rsr
        if job is None:
            return "nothing to reject"
        job.running = False
        self.rsr = None
        self.broadcast({"type": "rsr_end"})
        self.push_model(job.mol)
        self.say("refinement rejected")
        return "rejected"

    def rsr_settings(self):
        data, cols = self._recip_data()
        from .recip import pick_device
        dev = self._recip.device if self._recip is not None else pick_device()
        return {"target": self.rsr_target, "device": _device_name(dev), "weight": self.rsr_weight, "diff_weight": self.rsr_diff_weight,
                "nonbonded": self.rsr_nonbonded, "refinement_map": self.refinement_map,
                "diff_map": self.diff_map, "dark_model": self.dark_model,
                "space": self._space(), "space_choice": self.rsr_space,
                "reciprocal_available": bool(data) and self.rsr_target == "map",
                "data": os.path.basename(data) if data else None, "data_columns": cols}

    def push_rsr_settings(self):
        self.broadcast({"type": "rsr_settings", "settings": self.rsr_settings()})

    @command("Refinement settings. space: 'reciprocal' (against the observed data; needs an MTZ with F/SIGF and the "
             "map target) or 'real' (fit to the refinement map). target: 'map' (fit atoms into the refinement map), "
             "'difference' (fit the model's light-minus-dark difference density to a difference map such as "
             "WDF; dark reference = dark_model, else other altlocs of the residue, else starting coordinates) "
             "or 'both'. nonbonded: atoms repel each other (default off). dark_model 0 clears it.",
             {"space": ("string", "reciprocal | real"),
              "data": ("string", "MTZ with observed data for reciprocal space when it is not one of the maps' files "
                                 "(local or host:/path); empty string: back to the maps' files"),
              "columns": ("string", "observed columns in that MTZ, e.g. 'Fo_dark,SIGFo_dark' (needed when it has "
                                    "several data sets)"),
              "target": ("string", "map | difference | both"), "weight": ("number", "map weight (60)"),
              "diff_weight": ("number", "difference weight (60)"), "nonbonded": ("boolean", "atoms repel"),
              "refinement_map": ("integer", "map id for the map target"),
              "diff_map": ("integer", "map id for the difference target: any map (a difference map of the data "
                                      "sets, the kinetic run's, the morph map, a decomposition mode, a CCP4 map, ...); 0 "
                                      "clears it"),
              "dark_model": ("integer", "molecule id of the dark state (0 = none)")})
    def set_refinement_options(self, target=None, weight=None, diff_weight=None, nonbonded=None,
                               refinement_map=None, diff_map=None, dark_model=None, space=None, data=None,
                               columns=None):
        if data is not None:
            if not data:
                self.data_file = self.data_file_columns = None
            else:
                from .recip import data_columns, column_names, observed_sets
                p = self._input(data)
                if columns:
                    column_names(p, columns)                 # raises with the sets that are there
                    columns = columns.replace(",", "/")
                elif not data_columns(p):
                    sets = observed_sets(p)
                    raise ValueError(f"{data}: " + (f"several observed data sets ({', '.join(sets)}): choose one with "
                                                    "columns=" if sets else "no observed data (F/SIGF or I/SIGI)"))
                self.data_file, self.data_file_columns = p, columns or None
        if space is not None:
            if space not in ("reciprocal", "real"):
                raise ValueError("space must be reciprocal or real")
            self.rsr_space = space
        if target is not None:
            if target not in ("map", "difference", "both"):
                raise ValueError("target must be map, difference or both")
            self.rsr_target = target
        if weight is not None:
            self.rsr_weight = float(weight)
        if diff_weight is not None:
            self.rsr_diff_weight = float(diff_weight)
        if nonbonded is not None:
            self.rsr_nonbonded = bool(nonbonded)
        if refinement_map is not None:
            self.refinement_map = int(refinement_map) or None
            self.push_maps()
        if diff_map is not None:
            if int(diff_map) and int(diff_map) not in self.maps:
                raise ValueError(f"no map {diff_map}")
            self.diff_map = int(diff_map) or None
        if dark_model is not None:
            self.dark_model = int(dark_model) or None
            mx = self._mixc()
            if mx and self.dark_model and self.dark_model not in [mx["dark"]] + [c["mol"] for c in mx["lights"]]:
                self.mixture_set(dark=self.dark_model)          # one dark state: the current mixed model's follows
        self.push_rsr_settings()
        return self.rsr_settings()

    @command("Set the default map weight for real-space refinement (Coot-like, default 60).",
             {"weight": ("number", "")})
    def set_refinement_weight(self, weight):
        self.rsr_weight = float(weight)
        return self.rsr_weight

    @command("Fix atoms so real-space refinement does not move them.",
             {**RANGE, "atom": ("string", "only this atom name"), **MOL})
    def fix_atoms(self, chain, start, end=None, atom=None, mol=None):
        m = self.mol(mol)
        end = start if end is None else end
        n = 0
        for k in m.keys:
            if k[0] == chain and start <= k[1] <= end and (atom is None or k[3] == atom):
                m.fixed.add(k)
                n += 1
        self.push_model(m)
        return f"fixed {n} atoms"

    def fix_indices(self, idx, fix=True):
        m = self.mol()
        for i in idx:
            (m.fixed.add if fix else m.fixed.discard)(m.keys[i])
        self.push_model(m)

    @command("Release fixed atoms (all if no range given).", {"chain": RANGE["chain"], "start": RANGE["start"],
                                                               "end": RANGE["end"], **MOL})
    def unfix_atoms(self, chain=None, start=None, end=None, mol=None):
        m = self.mol(mol)
        if chain is None:
            m.fixed.clear()
        else:
            end = start if end is None else end
            m.fixed = {k for k in m.fixed if not (k[0] == chain and start <= k[1] <= end)}
        self.push_model(m)
        return f"{len(m.fixed)} atoms still fixed"

    # ============================================================ building
    @command("Add an alternative conformer to a residue (side chain + CA, or whole residue). Returns the new "
             "altloc; then refine with altloc=<new> to move it.",
             {**RES, "whole_residue": ("boolean", ""), "occupancy": ("number", "occupancy of new conformer (0.5)"),
              **MOL})
    def add_altconf(self, chain, resseq, whole_residue=False, occupancy=0.5, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        new = edit.add_altconf(m, chain, int(resseq), whole_residue=whole_residue, occ_new=float(occupancy))
        self._edited(m, f"{chain}/{resseq}: added conformer {new}")
        return new

    @command("Delete one alternative conformer of a residue.", {**RES, "altloc": ("string", ""), **MOL})
    def remove_altconf(self, chain, resseq, altloc, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        edit.remove_altconf(m, chain, int(resseq), altloc)
        return self._edited(m, f"{chain}/{resseq}: removed conformer {altloc}")

    @command("List library rotamers of a residue, ranked by fit to the refinement map.",
             {**RES, "altloc": ("string", ""), **MOL}, view_only=True)
    def rotamers(self, chain, resseq, altloc="", mol=None):
        m = self.mol(mol)
        return edit.rotamer_list(m, chain, int(resseq), altloc=altloc, xmap=self.maps.get(self.refinement_map))

    @command("Set a residue's side chain to a named library rotamer.",
             {**RES, "name": ("string", "rotamer name, e.g. mt or m-85"), "altloc": ("string", ""), **MOL})
    def set_rotamer(self, chain, resseq, name, altloc="", mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        edit.apply_rotamer(m, chain, int(resseq), name, altloc=altloc)
        return self._edited(m, f"{chain}/{resseq}: rotamer {name}")

    @command("Mutate a residue (ideal side chain, old chi angles kept where possible).",
             {**RES, "resname": ("string", "new residue name, e.g. LEU"), **MOL})
    def mutate(self, chain, resseq, resname, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        edit.mutate(m, chain, int(resseq), resname)
        return self._edited(m, f"{chain}/{resseq} -> {resname.upper()}")

    @command("Flip the peptide between resseq and resseq+1.", {**RES, **MOL})
    def flip_peptide(self, chain, resseq, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        edit.flip_peptide(m, chain, int(resseq))
        return self._edited(m, f"flipped peptide {chain}/{resseq}-{int(resseq) + 1}")

    def _pos(self, x, y, z):
        return [x, y, z] if x is not None else list(self.view["center"])

    @command("Add a water at given coordinates (default: the screen centre, like Coot's 'place atom at pointer').",
             {"x": ("number", ""), "y": ("number", ""), "z": ("number", ""), **MOL})
    def add_water(self, x=None, y=None, z=None, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        r = edit.add_single_atom(m, self._pos(x, y, z))
        self._edited(m, f"water {r['chain']}/{r['resseq']}")
        return r

    @command("Add an ion (single atom) at coordinates (default: screen centre).",
             {"element": ("string", "e.g. MG, NA, CL, ZN, CA, K"), "x": ("number", ""), "y": ("number", ""),
              "z": ("number", ""), **MOL})
    def add_ion(self, element, x=None, y=None, z=None, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        el = element.upper()
        r = edit.add_single_atom(m, self._pos(x, y, z), resname=el, element=el.capitalize(), atom_name=el)
        self._edited(m, f"{el} {r['chain']}/{r['resseq']}")
        return r

    @command("Find candidate water sites: difference-map peaks at H-bond distance from N/O. With add=true they "
             "are added to the model.",
             {"map_id": ("integer", "difference map (default: first visible diff map)"),
              "sigma": ("number", "default 3.0"), "add": ("boolean", ""), **MOL})
    def find_waters(self, map_id=None, sigma=3.0, add=False, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        if map_id is None:
            map_id = next((x.id for x in self.maps.values() if x.kind == "diff" and x.visible), None)
        if map_id is None:
            raise ValueError("no difference map")
        sites = edit.find_water_sites(m, self.maps[int(map_id)], sigma)
        if add and sites:
            m.checkpoint()
            for s in sites:
                edit.add_single_atom(m, s["xyz"])
            self._edited(m, f"added {len(sites)} waters")
        return sites

    @command("Add a ligand from a restraint CIF (needs coordinates in the CIF, e.g. from acedrg/grade/eLBOW) at "
             "coordinates or the screen centre. The CIF is also used for refinement restraints.",
             {"cif": ("string", "CIF path"), "comp_id": ("string", "component id if several"),
              "x": ("number", ""), "y": ("number", ""), "z": ("number", ""), **MOL})
    def add_ligand(self, cif, comp_id=None, x=None, y=None, z=None, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        p = self._input(cif)
        m.checkpoint()
        r = edit.add_ligand(m, p, self._pos(x, y, z), comp_id)
        if p not in self.cif_paths:
            self.cif_paths.append(p)
        self._edited(m, f"ligand {r['comp_id']} {r['chain']}/{r['resseq']}")
        return r

    @command("Add a residue at the N or C terminus of a chain with ideal geometry.",
             {"chain": RES["chain"], "terminus": ("string", "N or C"), "resname": ("string", "default ALA"),
              "phi": ("number", "default -60"), "psi": ("number", "default -45"), **MOL})
    def add_residue(self, chain, terminus="C", resname="ALA", phi=-60.0, psi=-45.0, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        r = edit.add_residue(m, chain, terminus, resname, float(phi), float(psi))
        self._edited(m, f"added {resname} {chain}/{r['resseq']}")
        return r

    @command("Renumber residues start..end of a chain by an offset.",
             {**RANGE, "offset": ("integer", ""), **MOL})
    def renumber(self, chain, start, end, offset, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        n = edit.renumber(m, chain, int(start), int(end), int(offset))
        return self._edited(m, f"renumbered {n} residues of {chain} by {offset:+d}")

    @command("Delete residues, an atom, one altloc, or side chains.",
             {**RANGE, "atom": ("string", ""), "altloc": ("string", ""),
              "side_chain_only": ("boolean", ""), **MOL})
    def delete(self, chain, start, end=None, atom=None, altloc=None, side_chain_only=False, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        m.checkpoint()
        n = edit.delete(m, chain, int(start), end and int(end), atom, altloc, side_chain_only)
        return self._edited(m, f"deleted {n} {'residues' if atom is None and not side_chain_only and not altloc else 'atoms'}")

    @command("Set occupancy for a residue range (optionally one altloc).",
             {**RANGE, "occupancy": ("number", ""), "altloc": ("string", ""), **MOL})
    def set_occupancy(self, chain, start, end, occupancy, altloc=None, mol=None):
        m = self.mol(mol)
        m.checkpoint()
        edit.set_occupancy(m, chain, int(start), int(end), float(occupancy), altloc)
        return self._edited(m, f"occupancy {occupancy} for {chain}/{start}-{end}")

    @command("Set isotropic B for a residue range.", {**RANGE, "b": ("number", ""), **MOL})
    def set_bfactor(self, chain, start, end, b, mol=None):
        m = self.mol(mol)
        m.checkpoint()
        edit.set_bfactor(m, chain, int(start), int(end), float(b))
        return self._edited(m, f"B={b} for {chain}/{start}-{end}")

    @command("Undo the last model change. While a refinement is open, this rejects it.", {**MOL})
    def undo(self, mol=None):
        if self.rsr is not None:
            return self.reject_refinement()
        m = self.mol(mol)
        ok = m.undo()
        if ok:
            self.push_model(m)
        return "undone" if ok else "nothing to undo"

    @command("Redo.", {**MOL})
    def redo(self, mol=None):
        self._require_no_rsr()
        m = self.mol(mol)
        ok = m.redo()
        if ok:
            self.push_model(m)
        return "redone" if ok else "nothing to redo"
