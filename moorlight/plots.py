"""Plots: x/y data sent to the viewer (by the user, the built-in Claude chat or a script) and shown in the Plots tab.

A plot holds series (points with optional errors, and an optional curve such as a fit), a title and axis labels. The
Plots tab overlays a plot's series with a legend (show / hide, labels, log axis, normalise, error bars, fits); Save
writes a publication-style PNG and SVG (matplotlib) and the numbers as CSV into the figure folder.

Delay axes are in ps (as the Kinetic tab's traces); the axis label says so.
"""
from __future__ import annotations

import csv
import os
import re
import time

import numpy as np

from .commands import command

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#c03ea8", "#e0a21a", "#6b5bd6", "#d6402a", "#1a9fb0", "#7a8a2a",
           "#8a8985"]


def _floats(v, n=None, name="values"):
    if v is None:
        return None
    a = [float(t) if t is not None else float("nan") for t in v]
    if n is not None and len(a) != n:
        raise ValueError(f"{name}: {len(a)} values for {n} points")
    return a


def norm_factor(s):
    """What a series is divided by when normalised: the largest |value| of its curve if it has one, else of its
    points."""
    src = s["curve"]["y"] if s.get("curve") else s["y"]
    a = np.abs(np.asarray([v for v in src if v == v], float))
    return float(a.max()) if len(a) and a.max() > 0 else 1.0


class PlotsMixin:
    def _plots_init(self):
        self.plots = {"items": {}, "next": 1, "current": None}

    # ---------------------------------------------------------------- state
    def plots_state(self):
        p = self.plots
        return {"current": p["current"], "plots": [self._plot_info(x) for x in p["items"].values()]}

    def push_plots(self):
        self.broadcast({"type": "plots", "state": self.plots_state()})

    @staticmethod
    def _plot_info(pl):
        return {k: pl[k] for k in ("id", "title", "xlabel", "ylabel", "xlog", "delay_axis", "options", "series")}

    def _plot(self, plot=None, create_title=None):
        p = self.plots
        if plot in (None, "", "current"):
            if p["current"] in p["items"]:
                return p["items"][p["current"]]
            if create_title is not None:
                return self._new_plot(create_title)
            raise ValueError("no plot yet (plot_new)")
        if plot == "new":
            return self._new_plot(create_title or "")
        key = int(plot) if str(plot).isdigit() else next((i for i, x in p["items"].items() if x["title"] == plot), None)
        if key not in p["items"]:
            known = ", ".join(str(x["id"]) + ": " + x["title"] for x in p["items"].values()) or "none"
            raise ValueError(f"no plot {plot!r} (plots: {known})")
        return p["items"][key]

    def _new_plot(self, title="", xlabel="delay", ylabel="", delay_axis=True, xlog=None):
        p = self.plots
        pl = {"id": p["next"], "title": title or f"plot {p['next']}", "xlabel": xlabel, "ylabel": ylabel,
              "delay_axis": bool(delay_axis), "xlog": xlog, "series": [], "next": 1,
              "options": {"normalize": False, "errors": True, "fits": True}}
        p["next"] += 1
        p["items"][pl["id"]] = pl
        p["current"] = pl["id"]
        return pl

    def _add_series(self, pl, label, x, y, err=None, curve=None, kind="points", color=None, meta=None):
        x = _floats(x, name="x")
        y = _floats(y, len(x), "y")
        err = _floats(err, len(x), "err")
        s = {"id": pl["next"], "label": str(label or f"series {pl['next']}"), "x": x, "y": y, "err": err,
             "curve": curve, "kind": kind, "visible": True,
             "color": color or PALETTE[(len(pl["series"])) % len(PALETTE)], "meta": meta or {}}
        pl["next"] += 1
        pl["series"].append(s)
        return s

    # ---------------------------------------------------------------- commands
    @command("Plots: make a new plot (shown in the Plots tab; later plot_add / plot_traces go to it).",
             {"title": ("string", ""), "xlabel": ("string", "default: delay"), "ylabel": ("string", ""),
              "delay_axis": ("boolean", "x is a delay in ps (default true)"),
              "xlog": ("boolean", "log x axis (default: as the Kinetic tab)")}, view_only=True)
    def plot_new(self, title="", xlabel="delay", ylabel="", delay_axis=True, xlog=None):
        pl = self._new_plot(title, xlabel, ylabel, delay_axis, xlog)
        self.push_plots()
        return {"plot": pl["id"], "title": pl["title"]}

    @command("Plots: add a series of points (optionally with errors and a curve, e.g. a fit) to a plot (default: the "
             "current one; a new one if there is none). x in ps when the plot's x is a delay.",
             {"x": ("array", "x values"), "y": ("array", "y values"), "err": ("array", "errors of y (optional)"),
              "label": ("string", "legend label"), "curve_x": ("array", "curve x (optional)"),
              "curve_y": ("array", "curve y"), "kind": ("string", "points (default) or line"),
              "color": ("string", "css colour (default: the next of the palette)"),
              "plot": ("string", "plot id or title, 'new', or omitted for the current one")}, view_only=True)
    def plot_add(self, x, y, err=None, label=None, curve_x=None, curve_y=None, kind="points", color=None, plot=None):
        pl = self._plot(plot, create_title="")
        curve = None
        if curve_x is not None and curve_y is not None:
            cx = _floats(curve_x, name="curve_x")
            curve = {"x": cx, "y": _floats(curve_y, len(cx), "curve_y")}
        s = self._add_series(pl, label, x, y, err, curve, kind, color)
        self.push_plots()
        return {"plot": pl["id"], "series": s["id"], "points": len(s["x"])}

    def _trace_series(self, pl, tr, label=None):
        rows = tr["points"]
        c = tr["fit"]["curve"] if tr.get("fit") else None
        curve = {"x": c.get("x", c.get("t")), "y": c["y"]} if c else None     # fits give their curve as t, y
        meta = {"source": tr.get("source"), "radius": tr.get("radius"), "xyz": tr.get("xyz"),
                "fit": {k: v for k, v in tr["fit"].items() if k != "curve"} if tr.get("fit") else None}
        s = self._add_series(pl, label or tr["label"], [q["delay"] for q in rows], [q["value"] for q in rows],
                             [q["error"] for q in rows], curve, "points", None, meta)
        if not pl["ylabel"]:
            pl["ylabel"] = "mean in sphere (noise SD)"
        return s

    @command("Plots: add the Kinetic tab's current trace (the last kinetic_trace) to a plot (default: the current one; "
             "a new one if there is none).", {"label": ("string", "legend label (default: the traced site)"),
                                              "plot": ("string", "plot id or title, 'new', or omitted")}, view_only=True)
    def plot_add_trace(self, label=None, plot=None):
        tr = self.kin.get("trace") if hasattr(self, "kin") else None
        if not tr:
            raise ValueError("no trace yet (Trace site, or kinetic_trace)")
        pl = self._plot(plot, create_title=f"traces, r {tr['radius']:g} Å")
        s = self._trace_series(pl, tr, label)
        self.push_plots()
        return {"plot": pl["id"], "series": s["id"], "label": s["label"]}

    @command("Plots: trace several sites over the delay series (as kinetic_trace, each with its fit) and put them all "
             "in one plot: a new plot unless one is given. The way to show traces of several atoms side by side.",
             {"atoms": ("array", "atom specs, one trace each"), "labels": ("array", "legend labels (default: the specs)"),
              "radius": ("number", "sphere radius in Å (default: the Kinetic tab's)"),
              "fit": ("string", "step, decay, rise_decay or none (default: the Kinetic tab's)"),
              "source": ("string", "series or run"), "t_min": ("string", ""), "t_max": ("string", ""),
              "title": ("string", "plot title"), "plot": ("string", "add to this plot instead of a new one"),
              "mol": ("integer", "molecule of the atom specs")}, view_only=True)
    def plot_traces(self, atoms, labels=None, radius=None, fit=None, source=None, t_min=None, t_max=None, title=None,
                    plot=None, mol=None):
        if isinstance(atoms, str):
            atoms = [atoms]
        labels = list(labels or [])
        r = float(radius) if radius is not None else self.kin["radius"]
        pl = self._plot(plot) if plot not in (None, "", "new") else \
            self._new_plot(title or f"traces, r {r:g} Å")
        if title and plot not in (None, "", "new"):
            pl["title"] = title
        out, errors = [], []
        for i, a in enumerate(atoms):
            try:
                tr = self.kinetic_trace(atom=a, radius=r, fit=fit, source=source, t_min=t_min, t_max=t_max, mol=mol)
                s = self._trace_series(pl, tr, labels[i] if i < len(labels) and labels[i] else str(a))
                f = tr.get("fit")
                out.append({"series": s["id"], "label": s["label"],
                            "fit": {k: round(v["value"], 4) for k, v in f["params"].items()} if f else None,
                            "chi2_per_dof": round(f["chi2_per_dof"], 2) if f else None})
            except Exception as e:
                errors.append(f"{a}: {e}")
        self.push_plots()
        return {"plot": pl["id"], "title": pl["title"], "series": out, "errors": errors}

    @command("Plots: change a plot (title, axis labels, log x, normalise, error bars, fits) or one of its series "
             "(label, shown, colour).",
             {"plot": ("string", "plot id or title (default: current)"), "series": ("integer", "series id"),
              "label": ("string", "series label"), "visible": ("boolean", "series shown"), "color": ("string", ""),
              "title": ("string", ""), "xlabel": ("string", ""), "ylabel": ("string", ""),
              "xlog": ("boolean", ""), "normalize": ("boolean", "each series divided by its largest |value| (of its "
                                                                 "fit curve if it has one)"),
              "errors": ("boolean", "error bars"), "fits": ("boolean", "fit curves"),
              "current": ("boolean", "make it the plot the Plots tab shows")}, view_only=True)
    def plot_set(self, plot=None, series=None, label=None, visible=None, color=None, title=None, xlabel=None,
                 ylabel=None, xlog=None, normalize=None, errors=None, fits=None, current=None):
        pl = self._plot(plot)
        if series is not None:
            s = next((s for s in pl["series"] if s["id"] == int(series)), None)
            if s is None:
                raise ValueError(f"no series {series} in plot {pl['id']}")
            if label is not None:
                s["label"] = str(label)
            if visible is not None:
                s["visible"] = bool(visible)
            if color:
                s["color"] = color
        for k, v in (("title", title), ("xlabel", xlabel), ("ylabel", ylabel)):
            if v is not None:
                pl[k] = str(v)
        if xlog is not None:
            pl["xlog"] = bool(xlog)
        for k, v in (("normalize", normalize), ("errors", errors), ("fits", fits)):
            if v is not None:
                pl["options"][k] = bool(v)
        if current:
            self.plots["current"] = pl["id"]
        self.push_plots()
        return self._plot_info(pl)

    @command("Plots: remove a series from a plot, or the whole plot (without series).",
             {"plot": ("string", "plot id or title (default: current)"), "series": ("integer", "series id")},
             view_only=True)
    def plot_remove(self, plot=None, series=None):
        pl = self._plot(plot)
        if series is not None:
            pl["series"] = [s for s in pl["series"] if s["id"] != int(series)]
        else:
            self.plots["items"].pop(pl["id"], None)
            if self.plots["current"] == pl["id"]:
                self.plots["current"] = next(reversed(self.plots["items"]), None) if self.plots["items"] else None
        self.push_plots()
        return self.plots_state()

    @command("Plots: list the plots and their series.", {}, view_only=True)
    def plot_list(self):
        return [{"plot": x["id"], "title": x["title"], "series": [f"{s['id']}: {s['label']}" for s in x["series"]]}
                for x in self.plots["items"].values()]

    @command("Plots: save a plot as a figure in the figure folder: PNG (300 dpi) and SVG made with matplotlib, and the "
             "numbers as CSV. Shown series only; the plot's options (log x, normalise, error bars, fits) apply.",
             {"plot": ("string", "plot id or title (default: current)"), "name": ("string", "file name (default: title)"),
              "width_mm": ("number", "default 89 (one column)"), "height_mm": ("number", "default 65"),
              "out_dir": ("string", "folder (default: the figure folder)"),
              "xlog": ("boolean", "log x axis (default: the plot's setting)")}, view_only=True)
    def plot_save(self, plot=None, name=None, width_mm=89, height_mm=65, out_dir=None, xlog=None):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pl = self._plot(plot)
        folder = self.figure_folder(out_dir)
        os.makedirs(folder, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name or pl["title"] or f"plot_{pl['id']}").strip("_") or "plot"
        stem = f"{stem}_{time.strftime('%Y%m%d_%H%M%S')}"
        opts = pl["options"]
        xlog = bool(xlog) if xlog is not None else bool(pl["xlog"])
        shown = [s for s in pl["series"] if s["visible"]]
        if not shown:
            raise ValueError("no series shown in this plot")
        with plt.rc_context({"font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                             "ytick.major.width": 0.6, "font.family": "sans-serif", "svg.fonttype": "none"}):
            fig, ax = plt.subplots(figsize=(float(width_mm) / 25.4, float(height_mm) / 25.4))
            for s in shown:
                f = norm_factor(s) if opts["normalize"] else 1.0
                x, y = np.asarray(s["x"], float), np.asarray(s["y"], float) / f
                e = np.asarray(s["err"], float) / f if s["err"] and opts["errors"] else None
                keep = x > 0 if xlog else np.isfinite(x)
                if s["kind"] == "line":
                    ax.plot(x[keep], y[keep], color=s["color"], lw=1.0, label=s["label"])
                else:
                    ax.errorbar(x[keep], y[keep], yerr=None if e is None else e[keep], fmt="o", ms=2.6, lw=0.7,
                                color=s["color"], capsize=0, label=s["label"])
                if s.get("curve") and opts["fits"]:
                    cx, cy = np.asarray(s["curve"]["x"], float), np.asarray(s["curve"]["y"], float) / f
                    k = cx > 0 if xlog else np.isfinite(cx)
                    ax.plot(cx[k], cy[k], color=s["color"], lw=0.9, alpha=0.9)
            if xlog:
                ax.set_xscale("log")
            ax.axhline(0, color="#8a8985", lw=0.5, ls=(0, (3, 3)), zorder=0)
            ax.spines[["top", "right"]].set_visible(False)
            xl = pl["xlabel"] or "delay"
            ax.set_xlabel(f"{xl} (ps)" if pl["delay_axis"] and "(" not in xl else xl)
            ax.set_ylabel(("normalised " if opts["normalize"] else "") + (pl["ylabel"] or ""))
            if pl["title"]:
                ax.set_title(pl["title"], fontsize=7)
            # legend beside the axes (never over the data); the saved figure grows to hold it
            ax.legend(frameon=False, fontsize=6, loc="upper left", bbox_to_anchor=(1.01, 1.0),
                      ncol=2 if len(shown) > 14 else 1, handletextpad=0.3, borderaxespad=0.0)
            fig.tight_layout()
            png, svg = os.path.join(folder, stem + ".png"), os.path.join(folder, stem + ".svg")
            fig.savefig(png, dpi=300, bbox_inches="tight")
            fig.savefig(svg, bbox_inches="tight")
            plt.close(fig)
        path_csv = os.path.join(folder, stem + ".csv")
        with open(path_csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["series", "label", "x", "y", "err"])
            for s in shown:
                for i, (xv, yv) in enumerate(zip(s["x"], s["y"])):
                    w.writerow([s["id"], s["label"], xv, yv, s["err"][i] if s["err"] else ""])
        self.say(f"plot {pl['title']} saved: {png}")
        return {"png": png, "svg": svg, "csv": path_csv}
