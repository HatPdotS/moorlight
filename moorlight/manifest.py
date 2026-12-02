"""Moorlight session manifests: what to open and how to show it, written by any script (e.g. on a cluster).

A manifest is a JSON file. Relative paths in it are relative to the manifest's own folder, so a manifest written next
to its results opens the same way locally (``moorlight run/session.moorlight.json``) and over SSH
(``moorlight cluster:/data/.../run/session.moorlight.json``): the files are found next to it, on the same machine.
Absolute paths are paths on the machine the manifest is on; ``host:/path`` names another machine.

Minimal example::

    {
      "moorlight_session": 1,
      "title": "ligand site",
      "models": [{"path": "model.pdb", "name": "dark model"}],
      "maps": [{"path": "maps/difference_map.mtz", "f": "dF*W_InVa", "phi": "PHDELWT",
                "kind": "diff", "name": "45 ps: observed", "level_abs": 0.004}],
      "view": {"center": [12.0, 4.5, -8.2]}
    }

Fields (all optional except a path per entry):

- ``models``: ``path``, ``name``, ``visible`` (default true), ``color`` (carbons, css), ``style`` (sticks / lines /
  cartoon), ``active`` (edits go here).
- ``maps``: ``path`` (MTZ or CCP4/MRC). For an MTZ, ``f`` and ``phi`` (``F*W`` = amplitudes F weighted by column W)
  and ``kind`` (``diff`` or ``2fofc``); without ``f`` Moorlight picks the columns it recognises. ``name``,
  ``visible`` (default: false, except the first map), ``level_abs`` (contour in map units, as Coot's absolute level)
  or ``level_sigma``, ``radius`` (Å around the centre), ``color``, ``d_min``, ``refinement_map`` (true: the R map),
  ``b_blur`` (B in Å² applied to the map: > 0 blurred, < 0 sharpened; ``level_abs`` then refers to that map; a B
  outside the map's ``b_limits`` is set to the limit and reported when the session opens).
- ``dictionaries``: restraint CIFs (ligands).
- ``view``: ``center`` [x, y, z], and as saved by Moorlight ``zoom``, ``orient`` (quaternion), ``slab``.
- ``refinement``: ``space`` (reciprocal / real), ``data`` (MTZ with observed data for reciprocal space) and
  ``columns`` (e.g. ``Fo_dark,SIGFo_dark``; needed when that MTZ holds several data sets). Without ``data``, an MTZ of
  the maps with exactly one observed data set is used; files with several (dark and light) are never guessed.
- ``kinetic``: data sets along a delay axis for the Kinetic tab. ``datasets``: list of ``path`` (MTZ with observed
  F/SIGF or I/SIGI), ``delay`` (number in ps, or text such as ``"3.5 ps"``, ``"500 fs"``, ``"2 ns"``; default: read
  from the file name), ``name``, ``group`` (the group it belongs to; default ``series``), ``reference`` (true for the
  dark of its group), ``use`` (false: not used), ``columns``
  (``F/SIGF`` when a file holds several sets). ``phase_model``: the name of a model of this manifest (or a path) whose
  phases carry the difference maps. ``weight`` (``W_InVa``, ``W_Q`` or ``none``), ``solvent`` (bulk-solvent term in
  the scaler, default true), ``d_min``, ``level`` (series contour in noise SD), ``radius`` (trace sphere, Å), ``fit``
  (``step``, ``decay``, ``rise_decay`` or ``none``), ``compute`` (default true: the difference maps are computed with
  TorchRef when the session opens, from the cache when the inputs are unchanged). Only the MTZs and the model are
  needed; Moorlight makes the difference maps itself. ``groups``: list of ``name``, ``datasets`` (data set names,
  the reference first, as TorchRef's kinetic refinement lists an experiment), ``current`` (true for the current group),
  ``mixture`` (name of the mixed model it uses; default: the current one), ``phases`` and ``view`` (``observed``,
  ``calc`` or ``residual``); TorchRef's ``{"scan": ["scan_dark", ...], "p3p5": [...]}`` is read too. Every group's
  data sets are compared with its own reference.
- ``mixtures``: mixed models, each ``name``, ``dark`` and ``light`` (names of models of this manifest), ``alpha``
  (light fraction, 0 to 1) and ``current`` (true for the one D / L and the Kinetic tab use).
- ``tour``: ``title``, ``stops`` and ``start`` (the stop it opens on; without it, the manifest opens on ``view``).
  A stop is ``{"name", "text", "view"}``; ``view`` holds ``center``/``zoom``/``orient``/``slab`` and optionally
  ``maps`` / ``molecules`` lists of ``{"name", "visible", "level_sigma", ...}`` (with a ``maps`` list, maps not in it are
  hidden at that stop). ``tour_save`` writes exactly this format; older Moorlight tour files open too.

Writing one from Python (this module needs nothing but the standard library, Python >= 3.6)::

    from moorlight.manifest import Manifest
    m = Manifest("ligand site", folder="/data/.../run1")
    m.model("model.pdb", name="dark model")
    m.map("maps/difference_map.mtz", f="dF*W_InVa", phi="PHDELWT", kind="diff",
          name="45 ps: observed", level_abs=0.004, visible=True)
    m.view(center=(12.0, 4.5, -8.2))
    m.write("session.moorlight.json")      # relative to folder
"""
import json
import os
import posixpath
import re

FORMAT = 1
SUFFIX = ".moorlight.json"

_REMOTE = re.compile(r"^(ssh://[^/]+|[A-Za-z0-9_][A-Za-z0-9_.+@-]*:)(/|~)")


def is_manifest(obj):
    """A parsed JSON object that is a session manifest (or a Moorlight tour file, which lists its files too)."""
    return isinstance(obj, dict) and ("moorlight_session" in obj or "models" in obj or "maps" in obj
                                      or "files" in obj and "stops" in obj)


def split_base(spec):
    """'host:/dir/x.json' -> ('host:', '/dir'); '/dir/x.json' -> ('', '/dir'). Remote specs keep their prefix."""
    m = _REMOTE.match(spec)
    if m:
        prefix, rest = m.group(1), spec[len(m.group(1)):]
        return prefix, posixpath.dirname(rest)
    return "", os.path.dirname(os.path.abspath(os.path.expanduser(spec)))


def resolve(path, base):
    """A path from a manifest -> a path Moorlight opens. base = split_base(manifest location)."""
    prefix, folder = base
    p = str(path)
    if _REMOTE.match(p):                       # names its own machine
        return p
    p = os.path.expanduser(p) if not prefix else p
    if prefix:                                 # the manifest is on another machine: so are its files
        if prefix.startswith("ssh://") and p.startswith("~"):
            raise ValueError(f"{p}: a manifest at an ssh:// address needs absolute or relative paths, not ~")
        if not (p.startswith("/") or p.startswith("~")):
            p = posixpath.normpath(posixpath.join(folder, p))
        return prefix + p
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(folder, p))


def relativise(path, base):
    """Inverse of resolve: a path below the manifest's folder (same machine) becomes relative, others stay as they
    are, so the manifest and the files in its folder can be moved or opened from another machine together."""
    prefix, folder = base
    p = str(path)
    if prefix:
        if not p.startswith(prefix):
            return p
        p = p[len(prefix):]
        rel = posixpath.relpath(p, folder) if p.startswith("/") else None
    else:
        if _REMOTE.match(p):
            return p
        rel = os.path.relpath(p, folder) if os.path.isabs(p) else None
    if rel is None or rel == ".." or rel.startswith("../") or rel.startswith(".." + os.sep):
        return path
    return rel


def normalise(obj):
    """Manifest or tour file -> manifest dict (models, maps, dictionaries, view, refinement, tour)."""
    if "files" in obj and "stops" in obj and "models" not in obj:       # a Moorlight tour file
        f = obj.get("files") or {}
        maps = []
        for x in f.get("maps", []):
            e = {k: x[k] for k in ("path", "name", "kind", "d_min") if x.get(k) is not None}
            if x.get("f"):
                e.update(f=x["f"], phi=x["phi"])
            maps.append(e)
        return {"title": obj.get("title", ""), "models": list(f.get("models", [])), "maps": maps, "legacy_tour": True,
                "tour": {"title": obj.get("title", ""), "stops": obj.get("stops", []), "start": 0}}
    if obj.get("moorlight_session", FORMAT) > FORMAT:
        raise ValueError(f"manifest format {obj['moorlight_session']} is newer than this Moorlight reads ({FORMAT})")
    return obj


class Manifest:
    """Build a manifest in a script. Paths given relative are relative to ``folder`` (default: where it is written);
    absolute paths under ``folder`` are written relative, so the manifest and its files can move together."""

    def __init__(self, title="", folder=None):
        self.data = {"moorlight_session": FORMAT, "title": title, "models": [], "maps": [], "dictionaries": []}
        self.folder = folder

    def model(self, path, name=None, visible=True, color=None, style=None, active=None):
        self.data["models"].append(_clean(path=path, name=name, visible=visible, color=color, style=style,
                                          active=active))
        return self

    def map(self, path, f=None, phi=None, kind=None, name=None, visible=None, level_abs=None, level_sigma=None,
            radius=None, color=None, d_min=None, refinement_map=None, b_blur=None):
        if (f is None) != (phi is None):
            raise ValueError("give both f and phi, or neither")
        if kind not in (None, "diff", "2fofc"):
            raise ValueError("kind must be 'diff' or '2fofc'")
        self.data["maps"].append(_clean(path=path, f=f, phi=phi, kind=kind, name=name, visible=visible,
                                        level_abs=level_abs, level_sigma=level_sigma, radius=radius, color=color,
                                        d_min=d_min, refinement_map=refinement_map, b_blur=b_blur))
        return self

    def dictionary(self, path):
        self.data["dictionaries"].append(path)
        return self

    def view(self, center=None, zoom=None, orient=None, slab=None):
        self.data["view"] = _clean(center=list(center) if center is not None else None, zoom=zoom, orient=orient,
                                   slab=slab)
        return self

    def stop(self, name, text="", center=None, zoom=None, orient=None, slab=None, maps=None, models=None):
        """A tour stop. maps / models: names (as given to map() / model()) to show there, the others of this manifest
        are hidden; None leaves them as they are."""
        view = _clean(center=list(center) if center is not None else None, zoom=zoom, orient=orient, slab=slab)
        for key, names, entries in (("maps", maps, self.data["maps"]), ("molecules", models, self.data["models"])):
            if names is not None:                       # every entry of this manifest, shown or not
                known = [e.get("name") for e in entries if e.get("name")]
                missing = [n for n in names if n not in known]
                if missing:
                    raise ValueError(f"stop {name!r}: no {key} named {missing} in this manifest (add them first)")
                view[key] = [{"name": n, "visible": n in names} for n in known]
        tour = self.data.setdefault("tour", {"title": self.data.get("title", ""), "stops": [], "start": 0})
        tour["stops"].append({"name": name, "text": text, "view": view})
        return self

    def dataset(self, path, delay=None, name=None, reference=None, use=None, columns=None):
        """A data set of the Kinetic tab (see the module doc, ``kinetic``)."""
        k = self.data.setdefault("kinetic", {"datasets": []})
        k["datasets"].append(_clean(path=path, delay=delay, name=name, reference=reference, use=use, columns=columns))
        return self

    def kinetic(self, phase_model=None, weight=None, solvent=None, d_min=None, level=None, radius=None, fit=None,
                compute=None):
        """Options of the Kinetic tab: the model (name given to model()) whose phases carry the difference maps, the
        weight, bulk solvent, resolution, series level (noise SD), trace sphere and fit, and whether to compute."""
        if weight not in (None, "W_InVa", "W_Q", "none"):
            raise ValueError("weight must be W_InVa, W_Q or none")
        k = self.data.setdefault("kinetic", {"datasets": []})
        k.update(_clean(phase_model=phase_model, weight=weight, solvent=solvent, d_min=d_min, level=level,
                        radius=radius, fit=fit, compute=compute))
        return self

    def refinement(self, space=None, data=None, columns=None):
        self.data["refinement"] = _clean(space=space, data=data, columns=columns)
        return self

    def write(self, path):
        folder = self.folder or os.path.dirname(os.path.abspath(path))
        if not os.path.isabs(path) and self.folder:
            path = os.path.join(self.folder, path)
        here = os.path.dirname(os.path.abspath(path))
        out = dict(self.data)

        def rel(p):
            if _REMOTE.match(str(p)):
                return p
            a = os.path.normpath(p if os.path.isabs(p) else os.path.join(folder, p))
            return relativise(a, ("", here))

        out["models"] = [dict(e, path=rel(e["path"])) for e in self.data["models"]]
        out["maps"] = [dict(e, path=rel(e["path"])) for e in self.data["maps"]]
        out["dictionaries"] = [rel(p) for p in self.data["dictionaries"]]
        if out.get("kinetic"):
            out["kinetic"] = dict(out["kinetic"], datasets=[dict(e, path=rel(e["path"])) for e in out["kinetic"]["datasets"]])
        if out.get("refinement", {}).get("data"):
            out["refinement"] = dict(out["refinement"], data=rel(out["refinement"]["data"]))
        if not out["dictionaries"]:
            del out["dictionaries"]
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
        return path


def _clean(**kw):
    return {k: v for k, v in kw.items() if v is not None}
