"""The Analysis tab, after Fiji's ROI Manager, Set Measurements, Multi Measure, Results and Macro Recorder.

- Sites (ROI Manager): named regions of the model to measure: atoms (each a sphere of the site's radius; several
  atoms are the union of their spheres) or a point with a radius.
- Quantities (Set Measurements): mean (with its error), integral, min, max, positive and negative integral of a map
  in a site, in the Kinetic tab's contour scale (noise SD, map rms or dark rms) or in map units.
- Measure over delays (Multi Measure on a stack): every site in every map of the delay series, or of the kinetic run
  (observed and model), gives one results table, with a fit per site if asked.
- Results (the Results window): an index of tables. Each entry has versions: a rerun adds a version and keeps the
  others. A version holds its table, the parameters and the command that made it, a plot of chosen columns and a
  summary (fits, singular values, ...). Decomposition runs and tables Claude computes itself (analysis_put) are
  entries too.
- Recorder (Macro Recorder): every analysis command with its arguments and who sent it; an entry reruns exactly, and
  the list can be copied as a script.

Everything is kept in <workdir>/.moorlight/analysis/index.json, with one CSV per result version beside it.

Errors of a mean: for a site of one atom, the error of the sphere mean from the sigmas (the sphere's transform per
reflection, as the Kinetic tab's traces). For a site of several atoms the region is not a sphere; its error is that of
a sphere of the same volume, an approximation (marked in the column's unit).
"""
from __future__ import annotations

import csv
import json
import os
import re
import time

import gemmi
import numpy as np

from .commands import command

QUANTITIES = ("mean", "integral", "min", "max", "pos", "neg")
QUANTITY_TEXT = {"mean": "mean", "integral": "integral (sum x voxel volume)", "min": "minimum", "max": "maximum",
                 "pos": "integral of the positive part", "neg": "integral of the negative part"}
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#c03ea8", "#e0a21a", "#6b5bd6", "#d6402a", "#1a9fb0", "#7a8a2a",
           "#8a8985"]
BY = {"ui": "you", "claude": "Claude"}


def region_points(centres, radius, step):
    """Points on a lattice of the given step inside the union of spheres of radius around centres."""
    centres = np.atleast_2d(np.asarray(centres, float))
    g = np.arange(-radius, radius + 1e-9, step)
    offs = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    offs = offs[(offs ** 2).sum(1) <= radius * radius]
    if not len(offs):
        offs = np.zeros((1, 3))
    pts = np.unique(np.round((centres[:, None, :] + offs[None]).reshape(-1, 3) / step).astype(np.int64), axis=0)
    return pts.astype(float) * step


def region_values(xmap, pts):
    return np.asarray(xmap.grid.interpolate_position_array(np.ascontiguousarray(pts, dtype=np.float64)),
                      dtype=float) - xmap.mean


def quantities_of(v, step, unit, quantities):
    dv = step ** 3
    out = {}
    for q in quantities:
        if q == "mean":
            out[q] = float(v.mean()) / unit
        elif q == "integral":
            out[q] = float(v.sum()) * dv / unit
        elif q == "min":
            out[q] = float(v.min()) / unit
        elif q == "max":
            out[q] = float(v.max()) / unit
        elif q == "pos":
            out[q] = float(v[v > 0].sum()) * dv / unit
        elif q == "neg":
            out[q] = float(v[v < 0].sum()) * dv / unit
    return out


def _slug(t):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(t)).strip("_")[:60] or "result"


def _clean_json(o):
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, (np.floating,)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, dict):
        return {k: _clean_json(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean_json(v) for v in o]
    return o


class AnalysisMixin:
    def _analysis_init(self):
        self.ana = {"sites": {}, "next_site": 1, "results": {}, "next_result": 1, "current": None, "recorder": [],
                    "quantities": ["mean"], "source": "series", "fit": "none"}
        self.cmd_source = None
        try:
            with open(self._ana_file()) as fh:
                saved = json.load(fh)
            for key in ("next_site", "next_result", "current", "recorder", "quantities", "source", "fit"):
                if key in saved:
                    self.ana[key] = saved[key]
            self.ana["sites"] = {int(k): v for k, v in saved.get("sites", {}).items()}
            self.ana["results"] = {int(k): v for k, v in saved.get("results", {}).items()}
        except FileNotFoundError:
            pass
        except Exception as e:
            self.say(f"analysis: could not read {self._ana_file()}: {e}")

    def _ana_dir(self):
        return os.path.join(self.workdir, ".moorlight", "analysis")

    def _ana_file(self):
        return os.path.join(self._ana_dir(), "index.json")

    def _ana_save(self):
        os.makedirs(self._ana_dir(), exist_ok=True)
        tmp = self._ana_file() + ".part"
        with open(tmp, "w") as fh:
            json.dump(_clean_json(self.ana), fh)
        os.replace(tmp, self._ana_file())

    # ---------------------------------------------------------------- state
    def analysis_state(self):
        a = self.ana
        return {"sites": list(a["sites"].values()), "current": a["current"], "quantities": a["quantities"],
                "source": a["source"], "fit": a["fit"], "recorder": a["recorder"][-200:],
                "results": [self._res_brief(r) for r in sorted(a["results"].values(), key=lambda r: -r["id"])],
                "open": self._res_full(a["results"][a["current"]]) if a["current"] in a["results"] else None,
                "dir": self._ana_dir()}

    def push_analysis(self):
        self.broadcast({"type": "analysis", "state": self.analysis_state()})

    @staticmethod
    def _ver(r, v=None):
        vs = r["versions"]
        if v is None:
            v = r["current"]
        found = next((x for x in vs if x["v"] == int(v)), None)
        if found is None:
            raise ValueError(f"result {r['id']} has no version {v} (versions {', '.join(str(x['v']) for x in vs)})")
        return found

    def _res_brief(self, r):
        ver = self._ver(r)
        return {"id": r["id"], "name": r["name"], "kind": r["kind"], "star": r.get("star", False), "current": r["current"],
                "versions": len(r["versions"]), "rows": len(ver["rows"]), "columns": len(ver["columns"]),
                "by": ver.get("by"), "created": ver.get("created")}

    def _res_full(self, r):
        out = dict(self._res_brief(r))
        out["version"] = self._ver(r)
        out["version_list"] = [{"v": x["v"], "created": x.get("created"), "by": x.get("by"), "note": x.get("note", "")}
                               for x in r["versions"]]
        return out

    def _record(self, name, args, result=None):
        self.ana["recorder"].append({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                     "by": BY.get(self.cmd_source, self.cmd_source or "script"),
                                     "command": name, "args": _clean_json(args), "result": result})
        del self.ana["recorder"][:-1000]

    def _result(self, spec=None):
        a = self.ana
        if spec in (None, "", "current"):
            if a["current"] in a["results"]:
                return a["results"][a["current"]]
            raise ValueError("no result open (analysis_list)")
        if str(spec).isdigit() and int(spec) in a["results"]:
            return a["results"][int(spec)]
        r = next((r for r in a["results"].values() if r["name"] == spec), None)
        if r is None:
            raise ValueError(f"no result {spec!r} (results: "
                             + ", ".join(f"{r['id']}: {r['name']}" for r in a["results"].values()) + ")")
        return r

    def _store(self, kind, name, columns, rows, units=None, plot=None, summary=None, params=None, command_=None,
               into=None, note=""):
        """A new result, or a new version of result `into` (a rerun). Returns (result, version)."""
        a = self.ana
        ver = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "by": BY.get(self.cmd_source, self.cmd_source or "script"),
               "command": command_, "params": params or {}, "columns": list(columns),
               "units": units or {}, "rows": [list(r) for r in rows], "plot": plot or {}, "summary": summary or {},
               "note": note}
        if into is not None:
            r = self._result(into)
            ver["v"] = max(x["v"] for x in r["versions"]) + 1
            r["versions"].append(ver)
            r["current"] = ver["v"]
        else:
            r = {"id": a["next_result"], "name": name or f"{kind} {a['next_result']}", "kind": kind, "star": False,
                 "current": 1, "versions": []}
            a["next_result"] += 1
            ver["v"] = 1
            r["versions"].append(ver)
            a["results"][r["id"]] = r
        a["current"] = r["id"]
        if command_:
            self._record(command_["name"], command_["args"], r["id"])
        self._write_csv(r, ver)
        self._ana_save()
        self.push_analysis()
        return r, ver

    def _write_csv(self, r, ver):
        os.makedirs(self._ana_dir(), exist_ok=True)
        path = os.path.join(self._ana_dir(), f"r{r['id']}_{_slug(r['name'])}_v{ver['v']}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(ver["columns"])
            for row in ver["rows"]:
                w.writerow(["" if v is None else v for v in row])
        ver["csv"] = path

    # ---------------------------------------------------------------- sites
    @command("Analysis: add a site (Fiji's ROI Manager): atoms (each a sphere of the radius; several atoms are one site, "
             "the union of their spheres), or x/y/z. Without atoms or a point: the atoms the user has labelled. "
             "each=true adds one site per atom.",
             {"atoms": ("array", "atom specs (default: the labelled atoms)"), "name": ("string", "site name"),
              "radius": ("number", "Å (default: the Kinetic tab's trace radius)"), "x": ("number", ""),
              "y": ("number", ""), "z": ("number", ""), "each": ("boolean", "one site per atom"),
              "mol": ("integer", "molecule of the atom specs")}, view_only=True)
    def analysis_site_add(self, atoms=None, name=None, radius=None, x=None, y=None, z=None, each=False, mol=None):
        r = float(radius) if radius is not None else self.kin["radius"]
        made = []
        if None not in (x, y, z):
            made.append(self._new_site(name or f"point ({float(x):.2f}, {float(y):.2f}, {float(z):.2f})", [],
                                       [float(x), float(y), float(z)], r))
        else:
            if atoms is None:
                lab = self.view.get("labelled") or []
                atoms = [f"{int(m)}#{self._atom_label(self.molecules[int(m)], int(i))}" for m, i in lab
                         if int(m) in self.molecules and int(i) < len(self.molecules[int(m)].keys)]
                if not atoms:
                    raise ValueError("no atoms given and none labelled: click atoms, or give atoms or x/y/z")
            if isinstance(atoms, str):
                atoms = [atoms]
            specs = []
            for a in atoms:                 # resolve now: a site keeps its atoms' names and molecules
                m, idx = self.atoms(a, mol, all_altlocs=False)
                specs += [f"{m.id}#{self._atom_label(m, i)}" for i in idx]
            if each:
                for sp in specs:
                    made.append(self._new_site(sp.split("#", 1)[1], [sp], None, r))
            else:
                made.append(self._new_site(name or (specs[0].split("#", 1)[1] if len(specs) == 1 else
                                                    f"{len(specs)} atoms: {specs[0].split('#', 1)[1]} …"), specs, None, r))
        self._record("analysis_site_add", {"atoms": atoms, "name": name, "radius": radius, "x": x, "y": y, "z": z,
                                           "each": each, "mol": mol})
        self._ana_save()
        self.push_analysis()
        return made

    def _new_site(self, name, atoms, xyz, radius):
        a = self.ana
        s = {"id": a["next_site"], "name": str(name), "atoms": atoms, "xyz": xyz, "radius": float(radius), "use": True}
        a["next_site"] += 1
        a["sites"][s["id"]] = s
        return s

    def _site(self, spec):
        s = self.ana["sites"]
        if str(spec).isdigit() and int(spec) in s:
            return s[int(spec)]
        found = next((x for x in s.values() if x["name"] == spec), None)
        if found is None:
            raise ValueError(f"no site {spec!r} (sites: {', '.join(x['name'] for x in s.values()) or 'none'})")
        return found

    @command("Analysis: change a site (name, radius, whether Measure uses it).",
             {"site": ("string", "site id or name"), "name": ("string", ""), "radius": ("number", "Å"),
              "use": ("boolean", "measured by default")}, view_only=True)
    def analysis_site_set(self, site, name=None, radius=None, use=None):
        s = self._site(site)
        if name:
            s["name"] = str(name)
        if radius is not None:
            s["radius"] = float(radius)
        if use is not None:
            s["use"] = bool(use)
        self._ana_save()
        self.push_analysis()
        return s

    @command("Analysis: remove sites ('all' for all).", {"sites": ("array", "site ids or names, or 'all'")},
             view_only=True)
    def analysis_site_remove(self, sites):
        if sites == "all" or sites == ["all"]:
            self.ana["sites"] = {}
        else:
            for sp in ([sites] if isinstance(sites, (str, int)) else sites):
                self.ana["sites"].pop(self._site(sp)["id"], None)
        self._ana_save()
        self.push_analysis()
        return list(self.ana["sites"].values())

    @command("Analysis: show a site: centre the view on it and label its atoms (as a selection).",
             {"site": ("string", "site id or name")}, view_only=True)
    def analysis_site_show(self, site):
        s = self._site(site)
        if s["atoms"]:
            self.select_atoms(atoms=s["atoms"])
            self.set_center(*np.mean([self.point(a) for a in s["atoms"]], axis=0).tolist())
        elif s["xyz"]:
            self.set_center(*s["xyz"])
        return s

    def _site_centres(self, s):
        if s["atoms"]:
            return np.array([np.asarray(self.point(a), float) for a in s["atoms"]])
        return np.array([s["xyz"]], float)

    # ---------------------------------------------------------------- measure
    @command("Analysis: measure sites over the delays (Fiji's Multi Measure on a stack): every site in every map of the "
             "delay series (source series) or of the kinetic run (source run: observed and model), the chosen "
             "quantities in the Kinetic tab's contour scale; optionally a fit per site of its first quantity. Makes a "
             "new result (or, with into, a new version of that result).",
             {"sites": ("array", "site ids or names (default: the sites in use)"),
              "quantities": ("array", f"of {', '.join(QUANTITIES)} (default: the tab's choice)"),
              "source": ("string", "series or run"), "fit": ("string", "none, step, decay or rise_decay"),
              "scale": ("string", "noise, rms, dark or map (default: the Kinetic tab's scale)"),
              "t_min": ("string", ""), "t_max": ("string", ""), "name": ("string", "result name"),
              "into": ("string", "result to add a version to (a rerun)")}, view_only=True)
    def analysis_measure(self, sites=None, quantities=None, source=None, fit=None, scale=None, t_min=None, t_max=None,
                         name=None, into=None):
        from .kinetic import fit_trace, fmt_delay, parse_delay, sphere_noise
        from .maps import XMap, _rms_estimate

        a = self.ana
        ss = [self._site(x) for x in sites] if sites else [s for s in a["sites"].values() if s.get("use", True)]
        if not ss:
            raise ValueError("no sites: add some (analysis_site_add, or Add in the Analysis tab)")
        qs = [q for q in (quantities or a["quantities"]) if q in QUANTITIES] or ["mean"]
        src = source or a["source"]
        fit = fit or a["fit"]
        scale = scale or self.kin["scale"]
        lo, hi = parse_delay(t_min), parse_delay(t_max)
        args = {"sites": [s["name"] for s in ss], "quantities": qs, "source": src, "fit": fit, "scale": scale,
                "t_min": t_min, "t_max": t_max, "name": name}
        geo = [(s, self._site_centres(s)) for s in ss]
        cols = ["delay_ps", "data_set"]
        unit_name = {"noise": "noise SD", "rms": "map rms", "dark": "dark rms", "map": "map units"}[scale]
        units = {"delay_ps": "ps"}
        for s, cen in geo:
            for q in qs:
                cols.append(f"{s['name']}:{q}")
                units[cols[-1]] = unit_name + (" x Å³" if q in ("integral", "pos", "neg") else "")
                if q == "mean":
                    cols.append(f"{s['name']}:mean_err")
                    units[cols[-1]] = unit_name + ("" if len(cen) == 1 else " (approximate: sphere of equal volume)")
                if src == "run":
                    cols.append(f"{s['name']}:{q}:model")
                    units[cols[-1]] = units[f"{s['name']}:{q}"]
        if src == "run":
            cols.append("experiment")

        def unit_of(x, mtz, sig):
            if scale == "map":
                return 1.0
            if scale == "rms":
                return x.rms
            if scale == "dark" and getattr(x, "dark_rms", None):
                return x.dark_rms
            return x.noise or x.rms

        rows = []
        if src == "series":
            series = self._series()
            if not series:
                raise ValueError("no delay series (Kinetic tab: Compute difference maps)")
            items = []
            for xm in series:
                d = self.kin["datasets"][xm.kin_ds]
                if d["delay"] is None or (lo is not None and d["delay"] < lo) or (hi is not None and d["delay"] > hi):
                    continue
                items.append((d["delay"], d["name"], xm, None))
        else:
            run = self.kin["run"]
            if not run:
                raise ValueError("no kinetic run open")
            w = "" if run["weight"] == "none" else "*W_InVa"
            items = []
            for q in run["keys"]:
                if q["delay"] is None or (lo is not None and q["delay"] < lo) or (hi is not None and q["delay"] > hi):
                    continue
                items.append((q["delay"], q["key"], q, w))
        for delay, dname, item, w in items:
            if src == "series":
                xm, mtz = item, gemmi.read_mtz_file(item.path)
                model = None
                sig, kap = item.sig, getattr(item, "kappa2", 1.0) or 1.0
            else:
                mtz = gemmi.read_mtz_file(item["mtz"])
                xm = XMap.from_mtz(mtz, "dF_obs" + w, "PHI", "diff", "obs", "", self.sample_rate)
                model = XMap.from_mtz(mtz, "dF_model" + w, "PHI", "diff", "model", "", self.sample_rate)
                xm.noise = model.noise = _rms_estimate(mtz, "SIGdF" + w)
                labels = [c.label for c in mtz.columns]
                xm.dark_rms = model.dark_rms = _rms_estimate(mtz, "Fo_dark" + w) if "Fo_dark" in labels else None
                sig, kap = "SIGdF" + w, 1.0
            unit = unit_of(xm, mtz, sig)
            row = [delay, dname]
            for s, cen in geo:
                step = xm.spacing()
                pts = region_points(cen, s["radius"], step)
                vals = quantities_of(region_values(xm, pts), step, unit, qs)
                mvals = quantities_of(region_values(model, pts), step, unit, qs) if model is not None else None
                for q in qs:
                    row.append(vals[q])
                    if q == "mean":
                        r_eff = s["radius"] if len(cen) == 1 else (3 * len(pts) * step ** 3 / (4 * np.pi)) ** (1 / 3)
                        row.append(sphere_noise(mtz, sig, r_eff) * np.sqrt(kap) / unit)
                    if model is not None:
                        row.append(mvals[q])
            if src == "run":
                row.append(item["experiment"])
            rows.append(row)
        rows.sort(key=lambda r: r[0])
        if not rows:
            raise ValueError("no maps with a delay in that range")
        # fits: the first quantity of each site (the main experiment of a run)
        curves, fits, ys = {}, {}, []
        q0 = qs[0]
        for s, cen in geo:
            col = f"{s['name']}:{q0}"
            ys.append(col)
            if fit in (None, "none"):
                continue
            ci, ei = cols.index(col), (cols.index(f"{s['name']}:mean_err") if q0 == "mean" else None)
            use = rows
            if src == "run":
                exps = [r[-1] for r in rows]
                main = max(set(exps), key=exps.count)
                use = [r for r in rows if r[-1] == main]
            try:
                f = fit_trace([r[0] for r in use], [r[ci] for r in use],
                              [r[ei] for r in use] if ei is not None else [1.0] * len(use), fit)
                curves[col] = {"x": f["curve"]["t"], "y": f["curve"]["y"]}
                fits[s["name"]] = {"formula": f["formula"], "chi2_per_dof": f["chi2_per_dof"],
                                   "params": {k: v for k, v in f["params"].items()}}
            except ValueError as e:
                fits[s["name"]] = {"error": str(e)}
        err = {c: f"{c.split(':')[0]}:mean_err" for c in ys if c.endswith(":mean")}
        plot = {"x": "delay_ps", "y": ys + ([f"{c}:model" for c in ys] if src == "run" else []), "err": err,
                "curves": curves, "options": {"normalize": False, "errors": True, "fits": True, "xlog": None},
                "delay_axis": True, "ylabel": f"{QUANTITY_TEXT[q0]} ({units[ys[0]]})"}
        summary = {"maps": len(rows), "source": src, "scale": unit_name, "fits": fits,
                   "text": "; ".join(f"{k}: " + (", ".join(f"{p} {fmt_delay(v['value']) if p in ('t0', 'width', 'tau') else format(v['value'], '.3g')}"
                                                           for p, v in f['params'].items() if not v.get('fixed'))
                                                 if "params" in f else f["error"]) for k, f in fits.items())}
        title = name or (f"{len(ss)} site{'s' if len(ss) > 1 else ''}: {', '.join(s['name'] for s in ss[:3])}"
                         + (" …" if len(ss) > 3 else "") + f" ({src})")
        r, ver = self._store("measure", title, cols, rows, units, plot, summary, args,
                             {"name": "analysis_measure", "args": args}, into=into)
        return {"result": r["id"], "version": ver["v"], "name": r["name"], "rows": len(rows), "columns": cols,
                "summary": summary}

    # ---------------------------------------------------------------- tables from outside
    @command("Analysis: put a table into the results (for numbers computed outside the built-in analyses, e.g. by "
             "Claude): columns and rows, or data as {column: values}; optionally which columns to plot.",
             {"name": ("string", "result name"), "columns": ("array", "column names"),
              "rows": ("array", "rows (lists, as many values as columns)"),
              "data": ("object", "alternatively {column: [values]}"), "units": ("object", "{column: unit}"),
              "x": ("string", "column for the x axis (default: the first)"), "y": ("array", "columns to plot"),
              "err": ("object", "{y column: its error column}"), "description": ("string", "how the numbers were made"),
              "delay_axis": ("boolean", "x is a delay in ps"), "into": ("string", "result to add a version to")},
             view_only=True)
    def analysis_put(self, name=None, columns=None, rows=None, data=None, units=None, x=None, y=None, err=None,
                     description="", delay_axis=None, into=None):
        if data:
            columns = list(data)
            n = max(len(v) for v in data.values())
            rows = [[data[c][i] if i < len(data[c]) else None for c in columns] for i in range(n)]
        if not columns or rows is None:
            raise ValueError("give columns and rows, or data")
        for rw in rows:
            if len(rw) != len(columns):
                raise ValueError(f"a row has {len(rw)} values for {len(columns)} columns")
        x = x or columns[0]
        num = [c for c in columns if c != x and all(isinstance(r[columns.index(c)], (int, float)) or r[columns.index(c)] is None
                                                   for r in rows)]
        plot = {"x": x, "y": list(y) if y else num[:6], "err": dict(err or {}), "curves": {},
                "options": {"normalize": False, "errors": True, "fits": True, "xlog": None},
                "delay_axis": bool(delay_axis) if delay_axis is not None else x.lower().startswith(("delay", "t_", "time")),
                "ylabel": ""}
        args = {"name": name, "columns": columns, "units": units, "x": x, "y": y, "err": err, "description": description}
        r, ver = self._store("table", name or "table", columns, rows, units, plot, {"text": description}, args,
                             {"name": "analysis_put", "args": {**args, "rows": f"<{len(rows)} rows>"}}, into=into)
        return {"result": r["id"], "version": ver["v"], "name": r["name"], "rows": len(rows)}

    # ---------------------------------------------------------------- results
    @command("Analysis: list the results (id, name, kind, versions, size, who made them).", {}, view_only=True)
    def analysis_list(self):
        return [self._res_brief(r) for r in sorted(self.ana["results"].values(), key=lambda r: r["id"])]

    @command("Analysis: one result: its table (columns, units, rows), parameters, command, plot and summary.",
             {"result": ("string", "id or name (default: the open one)"), "version": ("integer", "default: current"),
              "max_rows": ("integer", "at most this many rows (default all)")}, view_only=True)
    def analysis_get(self, result=None, version=None, max_rows=None):
        r = self._result(result)
        ver = self._ver(r, version)
        out = {k: v for k, v in ver.items()}
        if max_rows:
            out["rows"] = ver["rows"][:int(max_rows)]
        return {"id": r["id"], "name": r["name"], "kind": r["kind"], "versions": [x["v"] for x in r["versions"]],
                **out}

    @command("Analysis: run a result again from its recorded command, with changed arguments if given; the result gets "
             "a new version (the earlier ones stay).",
             {"result": ("string", "id or name (default: the open one)"), "version": ("integer", "its command (default: current)"),
              "args": ("object", "arguments to change, e.g. {\"fit\": \"decay\"} or {\"t_min\": \"2 ps\"}")})
    def analysis_rerun(self, result=None, version=None, args=None):
        r = self._result(result)
        ver = self._ver(r, version)
        cmd = ver.get("command") or {}
        if cmd.get("name") not in ("analysis_measure", "kinetic_svd"):
            raise ValueError(f"result {r['id']} ({r['kind']}) has no command that can run again")
        a = {k: v for k, v in (cmd.get("args") or {}).items() if v is not None}
        a.update(args or {})
        a["into"] = str(r["id"])
        a.pop("name", None)
        return getattr(self, cmd["name"])(**a)

    @command("Analysis: change a result: name, star, note of the version, which version is current, or its plot "
             "(x column, y columns, error columns, options log x / normalise / error bars / fits).",
             {"result": ("string", "id or name (default: the open one)"), "name": ("string", ""),
              "star": ("boolean", ""), "note": ("string", "note of the current version"),
              "version": ("integer", "make this version current"), "x": ("string", "x column"),
              "y": ("array", "y columns"), "err": ("object", "{y column: error column}"),
              "xlog": ("boolean", ""), "normalize": ("boolean", ""), "errors": ("boolean", ""), "fits": ("boolean", ""),
              "open": ("boolean", "show it in the Analysis tab")}, view_only=True)
    def analysis_set(self, result=None, name=None, star=None, note=None, version=None, x=None, y=None, err=None,
                     xlog=None, normalize=None, errors=None, fits=None, open=None):
        r = self._result(result)
        if name:
            r["name"] = str(name)
        if star is not None:
            r["star"] = bool(star)
        if version is not None:
            r["current"] = self._ver(r, version)["v"]
        ver = self._ver(r)
        if note is not None:
            ver["note"] = str(note)
        p = ver.setdefault("plot", {})
        if x is not None:
            if x not in ver["columns"]:
                raise ValueError(f"no column {x}")
            p["x"] = x
        if y is not None:
            bad = [c for c in y if c not in ver["columns"]]
            if bad:
                raise ValueError(f"no columns {bad}")
            p["y"] = list(y)
        if err is not None:
            p["err"] = dict(err)
        o = p.setdefault("options", {})
        for k, v in (("xlog", xlog), ("normalize", normalize), ("errors", errors), ("fits", fits)):
            if v is not None:
                o[k] = bool(v)
        if open or open is None:
            self.ana["current"] = r["id"]
        self._ana_save()
        self.push_analysis()
        return self._res_brief(r)

    @command("Analysis: delete a result, or one of its versions.",
             {"result": ("string", "id or name"), "version": ("integer", "only this version")}, view_only=True)
    def analysis_remove(self, result, version=None):
        r = self._result(result)
        if version is not None and len(r["versions"]) > 1:
            r["versions"] = [x for x in r["versions"] if x["v"] != int(version)]
            if r["current"] == int(version):
                r["current"] = r["versions"][-1]["v"]
        else:
            self.ana["results"].pop(r["id"], None)
            if self.ana["current"] == r["id"]:
                self.ana["current"] = max(self.ana["results"]) if self.ana["results"] else None
        self._ana_save()
        self.push_analysis()
        return self.analysis_list()

    @command("Analysis: the tab's defaults for Measure: quantities, source (series or run) and fit.",
             {"quantities": ("array", f"of {', '.join(QUANTITIES)}"), "source": ("string", "series or run"),
              "fit": ("string", "none, step, decay or rise_decay")}, view_only=True)
    def analysis_options(self, quantities=None, source=None, fit=None):
        if quantities is not None:
            self.ana["quantities"] = [q for q in quantities if q in QUANTITIES] or ["mean"]
        if source in ("series", "run"):
            self.ana["source"] = source
        if fit in ("none", "step", "decay", "rise_decay"):
            self.ana["fit"] = fit
        self._ana_save()
        self.push_analysis()
        return {k: self.ana[k] for k in ("quantities", "source", "fit")}

    @command("Analysis: the recorder (every analysis command with its arguments and who sent it), as a list, or as a "
             "script of commands for `moorlight cmd`.", {"script": ("boolean", "as a script")}, view_only=True)
    def analysis_recorder(self, script=False):
        rec = self.ana["recorder"]
        if not script:
            return rec
        return "\n".join(f"moorlight cmd {e['command']} '{json.dumps({k: v for k, v in e['args'].items() if v is not None})}'"
                         for e in rec)

    # ---------------------------------------------------------------- figures
    def _series_of(self, ver):
        """Plot series of a result version: (label, x, y, err, curve) for its plotted columns."""
        cols = ver["columns"]
        p = ver.get("plot") or {}
        xi = cols.index(p.get("x") or cols[0])
        out = []
        for c in p.get("y") or []:
            if c not in cols:
                continue
            yi = cols.index(c)
            ec = (p.get("err") or {}).get(c)
            ei = cols.index(ec) if ec in cols else None
            xs, ysv, es = [], [], []
            for r in ver["rows"]:
                xv, yv = r[xi], r[yi]
                if isinstance(xv, (int, float)) and isinstance(yv, (int, float)) and xv == xv and yv == yv:
                    xs.append(float(xv))
                    ysv.append(float(yv))
                    es.append(float(r[ei]) if ei is not None and isinstance(r[ei], (int, float)) else None)
            out.append((c, xs, ysv, es if ei is not None else None, (p.get("curves") or {}).get(c)))
        return out

    @command("Analysis: save a result's plot as a figure: PNG (300 dpi) and SVG made with matplotlib, and its table as "
             "CSV, in the figure folder.",
             {"result": ("string", "id or name (default: the open one)"), "version": ("integer", ""),
              "name": ("string", "file name"), "width_mm": ("number", "default 89"), "height_mm": ("number", "default 65"),
              "xlog": ("boolean", "log x (default: the plot's option)"), "out_dir": ("string", "")}, view_only=True)
    def analysis_figure(self, result=None, version=None, name=None, width_mm=89, height_mm=65, xlog=None, out_dir=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        r = self._result(result)
        ver = self._ver(r, version)
        p = ver.get("plot") or {}
        o = p.get("options") or {}
        xlog = bool(xlog) if xlog is not None else bool(o.get("xlog"))
        series = self._series_of(ver)
        if not series:
            raise ValueError("nothing to plot: choose y columns")
        folder = self.figure_folder(out_dir)
        os.makedirs(folder, exist_ok=True)
        stem = f"{_slug(name or r['name'])}_v{ver['v']}_{time.strftime('%Y%m%d_%H%M%S')}"
        with plt.rc_context({"font.size": 7, "axes.linewidth": 0.6, "font.family": "sans-serif", "svg.fonttype": "none"}):
            fig, ax = plt.subplots(figsize=(float(width_mm) / 25.4, float(height_mm) / 25.4))
            for k, (label, xs, ysv, es, curve) in enumerate(series):
                color = PALETTE[k % len(PALETTE)]
                arr = np.array(ysv, float)
                nrm = 1.0
                if o.get("normalize"):
                    src = np.abs(np.array(curve["y"], float)) if curve else np.abs(arr)
                    nrm = float(src.max()) if len(src) and src.max() > 0 else 1.0
                x = np.array(xs, float)
                keep = x > 0 if xlog else np.isfinite(x)
                model = label.endswith(":model")
                e = (np.array([v if v is not None else 0 for v in es], float) / nrm) if es and o.get("errors", True) else None
                if model:
                    ax.plot(x[keep], arr[keep] / nrm, color=color, lw=1.0, ls="--", label=label)
                else:
                    ax.errorbar(x[keep], arr[keep] / nrm, yerr=None if e is None else e[keep], fmt="o", ms=2.6, lw=0.7,
                                capsize=0, color=color, label=label)
                if curve and o.get("fits", True):
                    cx, cy = np.array(curve["x"], float), np.array(curve["y"], float) / nrm
                    kk = cx > 0 if xlog else np.isfinite(cx)
                    ax.plot(cx[kk], cy[kk], color=color, lw=0.9)
            if xlog:
                ax.set_xscale("log")
            ax.axhline(0, color="#8a8985", lw=0.5, ls=(0, (3, 3)), zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            xl = p.get("x") or ver["columns"][0]
            ax.set_xlabel("delay (ps)" if p.get("delay_axis") else xl)
            ax.set_ylabel(("normalised " if o.get("normalize") else "") + (p.get("ylabel") or ""))
            ax.set_title(r["name"], fontsize=7)
            ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
            fig.tight_layout()
            png, svg = os.path.join(folder, stem + ".png"), os.path.join(folder, stem + ".svg")
            fig.savefig(png, dpi=300, bbox_inches="tight")
            fig.savefig(svg, bbox_inches="tight")
            plt.close(fig)
        csv_path = os.path.join(folder, stem + ".csv")
        with open(csv_path, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(ver["columns"])
            for row in ver["rows"]:
                w.writerow(["" if v is None else v for v in row])
        self.say(f"analysis figure {r['name']} v{ver['v']}: {png}")
        return {"png": png, "svg": svg, "csv": csv_path}
