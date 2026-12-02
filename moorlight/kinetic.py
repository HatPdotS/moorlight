"""Kinetic analysis: data sets along a delay axis, difference maps against a reference, the delay series of those
maps, density traces at a site with rise / decay fits.

Data sets are observed data (an MTZ with F/SIGF or I/SIGI) with a delay each. One of them is the reference (the
dark). A difference map is TorchRef's, exactly as ``torchref.difference-map`` makes it without a light model:
dF = |Fo| - |Fo_reference| after TorchRef's scaling of the two sets (``DatasetCollection.scale``), on the phases of
the phase model fitted to the reference data alone, shown weighted by one of TorchRef's weights (W_InVa: inverse
variance, W_Q) or unweighted. Nothing here weights or scales data itself. Optionally the scaler has no bulk-solvent
term (for crystals whose voids are modelled atom by atom).

Results are cached under ``<workdir>/.moorlight/kinetic/<key>/difference_map.mtz``; the key covers the contents of
both data files, the phase model's coordinates, the dictionaries and the options, so changing any of them computes
again and nothing else does.

Levels of the series are in noise SD: each map's noise rms from SIGdF (times the weight) by Parseval, so one level
is the same significance at every delay. The sigmas are trusted as they are (TorchSX merges). Optionally (``kappa``,
off by default) a factor kappa^2 on each data set's variance is measured from its random half-set merges
(``<name>_half1.mtz`` / ``<name>_half2.mtz`` next to it) and the noise uses sigma x kappa.

Contour scale (``scale``): the series, run and decomposition maps are contoured at one level in one of three units:
``noise`` (noise SD from the reciprocal-space sigmas), ``rms`` (each map's own rms, Coot's sigma) or ``dark`` (the rms
of the reference's density, |Fo_dark| on the same phases with the same weight, so the level is a fraction of the dark
density). A trace is the mean of a map in a sphere at a site, in the same noise SD,
with the error of that sphere mean from SIGdF (the sphere's transform per reflection), for every map of the series.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import warnings

import gemmi
import numpy as np

from .commands import command
from .maps import XMap, _rms_estimate, split_weight

WEIGHTS = ("W_InVa", "W_Q", "none")
SCALES = ("noise", "rms", "dark")
FITS = ("none", "step", "decay", "rise_decay")
CACHE_VERSION = 1

_UNITS = {"fs": 1e-3, "ps": 1.0, "ns": 1e3, "us": 1e6, "µs": 1e6, "μs": 1e6, "ms": 1e9}
_DELAY_TEXT = re.compile(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)\s*(fs|ps|ns|us|µs|μs|ms)?\s*$", re.I)
# in a file or state name: 3p5ps, 45ps, 2ns, 3.5us, m1ps / minus1ps (negative)
_DELAY_NAME = re.compile(r"(?<![A-Za-z0-9])(m|minus|neg)?(\d+(?:[.p]\d+)?)(fs|ps|ns|us|µs|μs|ms)(?![A-Za-z])", re.I)
_REF_NAME = re.compile(r"(dark|negative|reference|ground|off)", re.I)


def parse_delay(v):
    """Delay in ps from a number (ps) or text ('3.5 ps', '500 fs', '2ns', '3.5 µs'); None for empty."""
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = _DELAY_TEXT.match(str(v))
    if not m:
        raise ValueError(f"cannot read the delay {v!r}; use e.g. 3.5 ps, 500 fs, 2 ns or a number in ps")
    return float(m.group(1)) * _UNITS[(m.group(2) or "ps").lower().replace("μ", "µ")]


def delay_from_name(name):
    """The delay a file or state name states (the last one in it), in ps; None if it names none."""
    found = list(_DELAY_NAME.finditer(os.path.basename(str(name))))
    if not found:
        return None
    m = found[-1]
    v = float(m.group(2).replace("p", ".")) * _UNITS[m.group(3).lower().replace("μ", "µ")]
    return -v if m.group(1) else v


def fmt_delay(ps):
    """3.47 ps, 146 fs, 2 ns, 3.5 µs."""
    if ps is None:
        return "no delay"
    a = abs(ps)
    for unit, f in (("fs", 1e-3), ("ps", 1.0), ("ns", 1e3), ("µs", 1e6)):
        if a < 1000 * f:
            return f"{ps / f:.3g} {unit}"
    return f"{ps / 1e9:.3g} ms"


def _digest(path):
    h = hashlib.sha1()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ fits
def _phi(x):
    from scipy.special import ndtr
    return ndtr(x)


def _grid(lo, hi, n, log=False):
    if log:
        return np.exp(np.linspace(np.log(lo), np.log(hi), n))
    return np.linspace(lo, hi, n)


def _bases(model, t, p):
    """Basis functions (nb, n) of a model at nonlinear parameters p (dict) for times t."""
    if model == "step":
        return np.stack([_phi((t - p["t0"]) / p["width"])])
    if model == "decay":
        d = np.exp(-(t - p["t_start"]) / p["tau"])
        return np.stack([d, np.ones_like(d)])
    if model == "rise_decay":
        s = _phi((t - p["t0"]) / p["width"])
        return np.stack([s * np.exp(-np.clip(t - p["t0"], 0, None) / p["tau"]), s])
    raise ValueError(f"fit must be one of {', '.join(FITS)}")


LINEAR = {"step": ["amplitude"], "decay": ["amplitude", "plateau"], "rise_decay": ["amplitude", "plateau"]}
FORMULA = {"step": "A·Φ((t − t0)/w)", "decay": "A·exp(−(t − t1)/τ) + C", "rise_decay": "Φ((t − t0)/w)·(A·exp(−(t − t0)/τ) + C)"}


def fit_trace(t, y, e, model="step"):
    """Weighted least-squares fit of a trace: a grid over the nonlinear parameters (rise time t0 and width w of an
    error-function step, decay time τ), amplitudes solved exactly at each grid point. Ranges are where
    χ² ≤ χ²_min + max(1, χ²_min/dof) (profile over the grid). Returns the best parameters, ranges, χ² and a curve."""
    t, y, e = (np.asarray(v, float) for v in (t, y, e))
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(e) & (e > 0)
    t, y, e = t[ok], y[ok], e[ok]
    nb = len(LINEAR[model])
    n_nonlin = {"step": 2, "decay": 1, "rise_decay": 3}[model]
    if len(t) < nb + n_nonlin + 1:
        raise ValueError(f"a {model} fit needs at least {nb + n_nonlin + 1} points with errors, not {len(t)}")
    tmin, tmax = float(t.min()), float(t.max())
    span = (tmax - tmin) or 1.0
    ut = np.unique(t)
    dmin = float(np.diff(ut).min()) if len(ut) > 1 else span
    grids = {}
    if model in ("step", "rise_decay"):
        # onsets: an even grid plus every delay and every midpoint, so delays from fs to ns are all covered
        extra = np.concatenate([ut, (ut[1:] + ut[:-1]) / 2, ut[:1] - (np.diff(ut)[:1] if len(ut) > 1 else [span])])
        grids["t0"] = np.unique(np.concatenate([_grid(tmin - 0.1 * span, tmax, 41 if model == "step" else 25), extra]))
        grids["width"] = _grid(max(dmin / 8, span * 1e-4), span, 41 if model == "step" else 25, log=True)
    if model in ("decay", "rise_decay"):
        grids["tau"] = _grid(max(dmin / 4, span * 1e-3), 20 * span, 61 if model == "decay" else 41, log=True)
    names = list(grids)
    logs = {"width", "tau"}
    w = 1 / e ** 2

    def scan(grid):
        mesh = np.meshgrid(*[grid[k] for k in names], indexing="ij")
        combos = np.stack([m.ravel() for m in mesh], 1)        # (K, n_nonlin)
        chi = np.empty(len(combos))
        best = (np.inf, None, None, None)
        for i0 in range(0, len(combos), 4096):
            c = combos[i0:i0 + 4096]
            p = {k: c[:, j, None] for j, k in enumerate(names)}
            p["t_start"] = tmin
            B = _bases(model, t[None, :], p)                   # (nb, k, n)
            A = np.einsum("akn,bkn,n->kab", B, B, w)           # normal matrices (k, nb, nb)
            r = np.einsum("akn,n->ka", B, w * y)
            A = A + np.eye(nb)[None] * 1e-12 * np.trace(A, axis1=1, axis2=2)[:, None, None]
            coef = np.linalg.solve(A, r[..., None])[..., 0]      # (k, nb)
            res = y[None, :] - np.einsum("ka,akn->kn", coef, B)
            chi[i0:i0 + len(c)] = (res ** 2 * w).sum(1)
            k = int(np.argmin(chi[i0:i0 + len(c)]))
            if chi[i0 + k] < best[0]:
                best = (float(chi[i0 + k]), c[k], coef[k], np.linalg.inv(A[k]))
        return combos, chi, best

    combos, chi, best = scan(grids)
    dof = max(1, len(t) - nb - n_nonlin)
    # second pass: a fine grid over the region the first pass allows (one coarse step beyond it on each side), so the
    # best values and their ranges are not limited by the spacing of the first grid
    near1 = chi <= best[0] + max(1.0, best[0] / dof)
    fine = {}
    for j, k in enumerate(names):
        g = grids[k]
        v = combos[near1, j]
        ilo, ihi = int(np.searchsorted(g, v.min())), int(np.searchsorted(g, v.max()))
        lo, hi = g[max(ilo - 1, 0)], g[min(ihi + 1, len(g) - 1)]
        fine[k] = _grid(lo, hi, 31 if len(names) < 3 else 21, log=k in logs and lo > 0)
    c2, chi2s, best2 = scan(fine)
    combos, chi = np.concatenate([combos, c2]), np.concatenate([chi, chi2s])
    if best2[0] < best[0]:
        best = best2
    chi2, cbest, coef, cov = best
    scale = max(1.0, chi2 / dof)
    near = chi <= chi2 + scale
    params = {}
    for j, k in enumerate(names):
        v = combos[near, j]
        params[k] = {"value": float(cbest[j]), "low": float(v.min()), "high": float(v.max()),
                     "at_grid_edge": bool(np.isclose(cbest[j], grids[k][0]) or np.isclose(cbest[j], grids[k][-1]))}
    for j, k in enumerate(LINEAR[model]):
        sd = float(np.sqrt(cov[j, j] * scale))
        params[k] = {"value": float(coef[j]), "low": float(coef[j] - sd), "high": float(coef[j] + sd)}
    tc = np.linspace(tmin, tmax, 240)
    pc = {k: cbest[j] for j, k in enumerate(names)}
    pc["t_start"] = tmin
    curve = coef @ _bases(model, tc, pc)
    if model == "decay":
        params["t1"] = {"value": tmin, "low": tmin, "high": tmin, "fixed": True}
    return {"model": model, "formula": FORMULA[model], "params": params, "chi2": chi2, "dof": dof,
            "chi2_per_dof": chi2 / dof, "n": int(len(t)), "curve": {"t": tc.tolist(), "y": curve.tolist()}}


# ------------------------------------------------------------------------------------------------ sphere
def sphere_mean(xmap, center, radius):
    """Mean of a map in a sphere (grid points within radius of center; the nearest point for a tiny sphere)."""
    arr, origin, step = xmap.box(center, max(radius, xmap.spacing()))
    n = arr.shape[0]
    ax = origin[:, None] + np.arange(n)[None, :] * step              # (3, n)
    d2 = ((ax[0][:, None, None] - center[0]) ** 2 + (ax[1][None, :, None] - center[1]) ** 2
          + (ax[2][None, None, :] - center[2]) ** 2)
    m = d2 <= radius ** 2
    if not m.any():
        m = d2 == d2.min()
    return float(arr[m].mean())


def sphere_noise(mtz, sig, radius):
    """SD of the mean of a map in a sphere of the given radius from per-reflection errors (column sig, may be 'S*W'):
    the sphere's transform G(u) = 3(sin u - u cos u)/u^3, u = 2 pi r / d, per reflection, then Parseval."""
    c, _, w = sig.partition("*")
    a = np.array(mtz.column_with_label(c), dtype=float)
    if w:
        a = a * np.array(mtz.column_with_label(w), dtype=float)
    d = np.array(mtz.make_d_array(), dtype=float)
    ok = np.isfinite(a) & np.isfinite(d) & (d > 0)
    a, d = a[ok], d[ok]
    u = 2 * np.pi * radius / d
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.where(u < 1e-3, 1.0, 3 * (np.sin(u) - u * np.cos(u)) / u ** 3)
    n_p1 = len(mtz.spacegroup.operations()) * 2
    return float(np.sqrt(n_p1 * ((a * g) ** 2).sum()) / mtz.cell.volume)


# ------------------------------------------------------------------------------------------------ TorchRef
def _hkl_key(h):
    h = np.asarray(h, dtype=np.int64)
    return ((h[:, 0] + 512) * 1024 + h[:, 1] + 512) * 1024 + h[:, 2] + 512


def kappa2_halves(full, half1, half2, columns):
    """Factor on the variance of a merge's sigmas from its two random halves: the mean chi^2 per reflection of the
    halves' difference over their sigmas, after each half is put on the full merge's scale (one factor, inverse-variance
    weighted) and the scale, resolution-trend and pedestal directions are removed from the difference."""
    f, _, sig = columns.replace(",", "/").partition("/")
    mf = gemmi.read_mtz_file(full)
    kf = _hkl_key(mf.make_miller_array())
    R = np.asarray(mf.column_with_label(f), dtype=float)
    halves = []
    for path in (half1, half2):
        m = gemmi.read_mtz_file(path)
        k = _hkl_key(m.make_miller_array())
        order = np.argsort(k)
        pos = np.searchsorted(k, kf, sorter=order)
        pos = np.clip(pos, 0, len(k) - 1)
        idx = order[pos]
        found = k[idx] == kf
        F = np.where(found, np.asarray(m.column_with_label(f), dtype=float)[idx], np.nan)
        S = np.where(found, np.asarray(m.column_with_label(sig), dtype=float)[idx], np.nan)
        halves.append((F, S))
    (F1, S1), (F2, S2) = halves
    ok = np.isfinite(R) & np.isfinite(F1) & np.isfinite(F2) & (S1 > 0) & (S2 > 0)
    R, F1, S1, F2, S2 = R[ok], F1[ok], S1[ok], F2[ok], S2[ok]
    k1 = (F1 * R / S1 ** 2).sum() / (F1 ** 2 / S1 ** 2).sum()
    k2 = (F2 * R / S2 ** 2).sum() / (F2 ** 2 / S2 ** 2).sum()
    d, vh = k1 * F1 - k2 * F2, (k1 * S1) ** 2 + (k2 * S2) ** 2
    s2 = mf.cell.calculate_1_d2_array(np.asarray(mf.make_miller_array(), dtype=np.int32)[ok])
    B = np.stack([R, R * s2, np.ones_like(R)], 1)                 # scale, resolution trend, pedestal
    w = 1 / vh
    coef = np.linalg.lstsq(B * np.sqrt(w)[:, None], d * np.sqrt(w), rcond=None)[0]
    res = d - B @ coef
    return float(np.mean(res ** 2 / vh))


def compute_difference(ref_path, ref_cols, path, cols, model_path, cifs, d_min, solvent, out_mtz):
    """TorchRef's difference map of one data set against the reference (``torchref.difference-map`` without a light
    model): writes out_mtz and returns the dark model's R-factors."""
    import torch
    from torchref.cli._common import load_model
    from torchref.cli.collection_difference_refine import compute_rfactors, setup_dataset_collection, write_results_mtz
    from torchref.scaling.scaler import Scaler

    from . import recip

    class NoSolventScaler(Scaler):        # as the protocol's component_refine: no bulk-solvent term
        def setup_solvent(self):
            self.solvent = None

    cpu = torch.device("cpu")
    with recip._lock, recip._torchref_default_device(cpu), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dc = setup_dataset_collection(ref_path, path, d_min, "cpu", column_names_dark=recip.column_names(ref_path, ref_cols),
                                      column_names_light=recip.column_names(path, cols))
        res = d_min or min(dc["dark"].d_min, dc["light"].d_min)
        model = load_model(model_path, max_res=res, device="cpu", cif=list(cifs) or None)
        scaler = (Scaler if solvent else NoSolventScaler)(model, dc["dark"], device="cpu")
        scaler.initialize().refine_lbfgs()
        r_work, r_free = compute_rfactors(model, dc["dark"], scaler)
        tmp = out_mtz + ".part"
        with torch.no_grad():
            write_results_mtz(dc, model, scaler, tmp, program="difference-map")
        os.replace(tmp, out_mtz)
    return {"r_work": float(r_work), "r_free": float(r_free), "d_min": float(res)}


def model_fcalc(model_path, cifs, hkl, d_min):
    """A model's TorchRef structure factors at hkl (complex, as the model computes them: no scale, no solvent)."""
    import torch
    from torchref.cli._common import load_model

    from . import recip

    with recip._lock, recip._torchref_default_device(torch.device("cpu")), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = load_model(model_path, max_res=d_min, device="cpu", cif=list(cifs) or None)
        with torch.no_grad():
            f = model(torch.as_tensor(np.asarray(hkl), dtype=torch.int64))
    return f.cpu().numpy().astype(np.complex128)


def model_phases(model_path, cifs, hkl, d_min):
    """Phases (degrees) of a model's TorchRef structure factors at hkl."""
    return np.degrees(np.angle(model_fcalc(model_path, cifs, hkl, d_min))).astype(np.float32)


def inverse_variance_weights(sig):
    """TorchRef's inverse-variance difference weight (W_InVa): 1/sigma^2, sigma floored, normalised to mean one."""
    import torch
    from torchref.maps.ded_weights import _inverse_variance, normalise_mean_one

    return normalise_mean_one(_inverse_variance(torch.as_tensor(np.asarray(sig, dtype=np.float64)))).numpy()


def write_run_mtz(path, cell, sg, hkl, obs, mod, sig_light, sig_dark, phi, f_dark):
    """Map coefficients of one data set of a kinetic run: observed, model and residual differences, their sigma (and
    the light and dark sigmas it is made of), TorchRef's inverse-variance weight, and the dark model's phases."""
    sig = np.sqrt(sig_light ** 2 + sig_dark ** 2)
    mtz = gemmi.Mtz(with_base=True)
    mtz.spacegroup = sg
    mtz.set_cell_for_all(cell)
    mtz.add_dataset("kinetic run")
    for label, typ in (("dF_obs", "F"), ("dF_model", "F"), ("dF_resid", "F"), ("SIGdF", "Q"), ("SIG_light", "Q"),
                       ("SIG_dark", "Q"), ("W_InVa", "W"), ("PHI", "P"), ("Fo_dark", "F")):
        mtz.add_column(label, typ)
    data = np.column_stack([hkl.astype(np.float32), obs, mod, obs - mod, sig, sig_light, sig_dark,
                            inverse_variance_weights(sig), phi, f_dark])
    mtz.set_data(data.astype(np.float32))
    mtz.update_reso()
    tmp = path + ".part"
    mtz.write_to_file(tmp)
    os.replace(tmp, path)


def _pair_delay(key):
    """'p3p5_light' -> 3.5 ps, 'p45_light' -> 45 ps, 'p2ns_light' -> 2 ns (fixed light/dark pairs of a run)."""
    m = re.match(r"^p(\d+(?:p\d+)?)(fs|ps|ns|us)?_", key)
    if not m:
        return None
    return float(m.group(1).replace("p", ".")) * _UNITS[(m.group(2) or "ps").lower()]


# ------------------------------------------------------------------------------------------------ commands
DS = ("string", "data set: its id, name or file")


class KineticMixin:
    """Kinetic tab: the Session's data sets, difference maps, delay series and traces (see the module doc)."""

    def _kinetic_init(self):
        # groups (as TorchRef's kinetic refinement has them, {experiment: [dark, light, ...]}): each its own reference
        # (dark), difference maps and delay series; one is current (the slider, traces, decomposition, mixed model)
        self.kin = {"datasets": {}, "next": 1, "groups": {}, "group": None, "next_group": 1, "phase_model": None,
                    "weight": "W_InVa", "d_min": None, "solvent": True, "level": 4.0, "radius": 0.6, "fit": "step",
                    "job": None, "trace": None, "trace_source": None, "run": None, "svd": None, "kappa": False,
                    "scale": "noise"}
        self._svd = None
        self._kin_thread = None

    # ---------------------------------------------------------------- state
    def kinetic_state(self):
        k = self.kin
        series = self._series()
        cur = self._current(series)
        job = dict(k["job"]) if k["job"] else None
        if job:
            job.pop("cancel", None)
        g = self._grp_or_none()
        return {"datasets": [self._ds_info(d) for d in self._datasets()], "reference": g["reference"] if g else None,
                "groups": [self._group_info(x) for x in k["groups"].values()], "group": g["id"] if g else None,
                "kappa": k["kappa"], "scale": k["scale"],
                "phase_model": k["phase_model"], "weight": k["weight"], "d_min": k["d_min"], "solvent": k["solvent"],
                "level": k["level"], "radius": k["radius"], "fit": k["fit"],
                "series": [{"dataset": x.kin_ds, "map": x.id, "delay": self.kin["datasets"][x.kin_ds]["delay"],
                            "label": fmt_delay(self.kin["datasets"][x.kin_ds]["delay"]),
                            "name": self.kin["datasets"][x.kin_ds]["name"], "noise": x.noise} for x in series],
                "index": cur, "job": job, "trace": k["trace"], "trace_source": self._trace_source(),
                "run": self._run_info(), "svd": self.kin["svd"], "mix": self._mix_info(),
                "refine": {kk: v for kk, v in (k.get("refine") or {}).items() if kk != "started"} or None,
                "extrap": k.get("extrap"), "component": k.get("component")}

    def push_kinetic(self):
        self.broadcast({"type": "kinetic", "state": self.kinetic_state()})

    def _ds_info(self, d):
        return {"id": d["id"], "name": d["name"], "file": self._origin(d["path"]), "columns": d["columns"],
                "delay": d["delay"], "delay_text": fmt_delay(d["delay"]) if d["delay"] is not None else "",
                "use": d["use"], "reference": d["id"] == self._group_of(d)["reference"], "group": d["group"],
                "kappa2": d.get("kappa2"),
                "kappa2_source": d.get("kappa2_source"),
                "map": next((x.id for x in self.maps.values() if getattr(x, "kin_ds", None) == d["id"]), None)}

    def _datasets(self):
        return sorted(self.kin["datasets"].values(),
                      key=lambda d: (d["delay"] is None, d["delay"] if d["delay"] is not None else 0, d["name"]))

    def _ds(self, spec):
        """A data set by id, name or file (local or remote path)."""
        ds = self.kin["datasets"]
        if spec is None:
            raise ValueError("no data set given")
        if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
            if int(spec) in ds:
                return ds[int(spec)]
        for d in ds.values():
            if spec in (d["name"], d["path"], self._origin(d["path"])) or os.path.basename(d["path"]) == spec:
                return d
        raise ValueError(f"no data set {spec!r} (data sets: {', '.join(d['name'] for d in self._datasets()) or 'none'})")

    def _series(self, group=None):
        """The delay series of a group (default: the current one): its used data sets' maps, by delay."""
        g = self._grp_or_none() if group is None else group
        if g is None:
            return []
        xs = [x for x in self.maps.values() if getattr(x, "kin_ds", None) in self.kin["datasets"]
              and self.kin["datasets"][x.kin_ds]["use"]             # unticked data sets leave series, traces and SVD
              and self.kin["datasets"][x.kin_ds]["group"] == g["id"]]
        order = {d["id"]: i for i, d in enumerate(self._datasets())}
        return sorted(xs, key=lambda x: order[x.kin_ds])

    def _current(self, series, group=None):
        """The series pointer of a group (slider, current delay, highlighted trace point); maps are shown or hidden
        separately."""
        if not series:
            return None
        g = self._grp_or_none() if group is None else group
        return min(max(int(g["index"] if g else 0), 0), len(series) - 1)

    # ---------------------------------------------------------------- groups
    def _grp_or_none(self):
        return self.kin["groups"].get(self.kin["group"])

    def _grp(self, spec=None, create=False):
        """A group by id or name (default: the current one, made when there is none and create is set). create: a
        new group of that name if there is none."""
        k = self.kin
        if spec is None or spec == "":
            g = self._grp_or_none()
            if g is None:
                g = next(iter(k["groups"].values()), None)
                if g is None:
                    if not create:
                        raise ValueError("no group of data sets yet")
                    g = self._group_new("series")
                k["group"] = g["id"]
            return g
        if isinstance(spec, int) or (isinstance(spec, str) and spec.isdigit()):
            if int(spec) in k["groups"]:
                return k["groups"][int(spec)]
        g = next((x for x in k["groups"].values() if x["name"] == spec), None)
        if g is None:
            if not create:
                raise ValueError(f"no group {spec!r} (groups: {', '.join(x['name'] for x in k['groups'].values()) or 'none'})")
            g = self._group_new(str(spec))
        return g

    def _group_new(self, name):
        k = self.kin
        g = {"id": k["next_group"], "name": name, "reference": None, "index": 0, "mixture": None, "mix_phases": False,
             "mix_view": "observed", "mix_updated": None}
        k["next_group"] += 1
        k["groups"][g["id"]] = g
        if k["group"] not in k["groups"]:
            k["group"] = g["id"]
        return g

    def _group_of(self, d):
        return self.kin["groups"][d["group"]]

    def _members(self, g):
        return [d for d in self._datasets() if d["group"] == g["id"]]

    def _group_ref(self, g):
        d = self.kin["datasets"].get(g["reference"])
        return d if d is not None and d["group"] == g["id"] else None

    def _group_auto_ref(self, g):
        if self._group_ref(g) is None:
            ref = next((d for d in self._members(g) if _REF_NAME.search(d["name"])), None)
            g["reference"] = ref["id"] if ref else None

    def _group_info(self, g):
        ref = self._group_ref(g)
        maps = [x for x in self._series_all() if self.kin["datasets"][x.kin_ds]["group"] == g["id"]]
        return {"id": g["id"], "name": g["name"], "reference": g["reference"], "reference_name": ref["name"] if ref else None,
                "shown": sum(1 for x in maps if x.visible),
                "datasets": len(self._members(g)), "maps": len(self._series(g)), "current": g["id"] == self.kin["group"],
                "mixture": g["mixture"], "mix_phases": g["mix_phases"], "mix_view": g["mix_view"]}

    @command("Kinetic: a new group of data sets (an experiment of TorchRef's kinetic refinement: its own reference, its "
             "own difference maps and delay series), e.g. a scan against its dark and a light/dark pair against its "
             "dark. Data sets given move into it; it becomes the current group.",
             {"name": ("string", "group name, e.g. scan, p3p5, p45"),
              "datasets": ("array", "data sets to move into it (ids, names or files)"),
              "reference": ("string", "its reference (dark): one of its data sets")})
    def kinetic_group_new(self, name, datasets=None, reference=None):
        if any(g["name"] == name for g in self.kin["groups"].values()):
            raise ValueError(f"there is a group {name!r} already")
        g = self._group_new(str(name))
        self.kin["group"] = g["id"]
        return self.kinetic_group_set(group=str(g["id"]), add=datasets, reference=reference)

    @command("Kinetic: change a group: name, reference (one of its data sets), add (data sets moved into it), current "
             "(make it the group the slider, traces, decomposition and mixed model use), mixture (the mixed model its "
             "phases and calc / residual views come from; 0: the current mixed model), visible (show or hide all its "
             "difference maps).",
             {"group": ("string", "id or name (default: the current)"), "name": ("string", ""),
              "reference": ("string", "data set"), "add": ("array", "data sets to move into it"),
              "current": ("boolean", ""), "mixture": ("string", "mixed model id or name; 0 for the current one"),
              "visible": ("boolean", "show / hide all its difference maps")})
    def kinetic_group_set(self, group=None, name=None, reference=None, add=None, current=None, mixture=None,
                          visible=None):
        g = self._grp(group)
        if name:
            if any(x["name"] == name and x is not g for x in self.kin["groups"].values()):
                raise ValueError(f"there is a group {name!r} already")
            g["name"] = str(name)
        moved = []
        for spec in ([add] if isinstance(add, (str, int)) else (add or [])):
            d = self._ds(spec)
            old = self._group_of(d)
            if old is not g:
                d["group"] = g["id"]
                if old["reference"] == d["id"]:
                    old["reference"] = None
                moved.append(d["id"])
        if reference is not None:
            d = self._ds(reference)
            if d["group"] != g["id"]:
                raise ValueError(f"{d['name']} is in group {self._group_of(d)['name']}, not {g['name']}")
            g["reference"] = d["id"]
        self._group_auto_ref(g)
        if current:
            self.kin["group"] = g["id"]
        if mixture is not None:
            g["mixture"] = None if str(mixture) in ("0", "") else self._mixture(mixture)["id"]
        for x in [x for x in self.maps.values() if getattr(x, "kin_ds", None) in moved]:
            self.close_map(x.id)                # its map was against the old group's reference
        if moved and self._group_ref(g) is not None and not (self._kin_thread and self._kin_thread.is_alive()):
            try:                                 # ... and is made again against the new one (from the cache if it can)
                self.kinetic_difference_maps(datasets=[str(i) for i in moved if i != g["reference"]])
            except ValueError:
                pass
        if visible is not None:
            with self.lock:
                for x in self._series_all():
                    if self.kin["datasets"][x.kin_ds]["group"] == g["id"]:
                        x.visible = bool(visible)
                if visible:
                    self._apply_level()
        for x in self._series_all():
            x.name = self._series_name(self.kin["datasets"][x.kin_ds])
        if mixture is not None or current:
            self._mix_apply()
        self.push_maps()
        self.push_kinetic()
        return self._group_info(g)

    @command("Kinetic: remove a group with its data sets and their difference maps.",
             {"group": ("string", "id or name")})
    def kinetic_group_remove(self, group):
        g = self._grp(group)
        ids = [d["id"] for d in self._members(g)]
        if ids:
            self.kinetic_remove_data([str(i) for i in ids])
        self.kin["groups"].pop(g["id"], None)
        if self.kin["group"] == g["id"]:
            self.kin["group"] = next(iter(self.kin["groups"]), None)
        self.push_maps()
        self.push_kinetic()
        return [self._group_info(x) for x in self.kin["groups"].values()]

    # ---------------------------------------------------------------- data sets
    @command("Kinetic: add data sets (MTZs with observed F/SIGF or I/SIGI), each with a delay. Delays are numbers in ps "
             "or text ('3.5 ps', '500 fs', '2 ns'); without one, a delay in the file name is used (3p5ps, 45ps, 2ns). "
             "A file named dark / negative / reference becomes the reference if none is set.",
             {"paths": ("array", "MTZ files (local, host:/path or a named remote)"),
              "delays": ("array", "delays, one per file (number in ps or text); null for none"),
              "names": ("array", "names, one per file (default: the file name without merged_ and .mtz)"),
              "columns": ("string", "observed columns 'F/SIGF' when a file has several sets"),
              "reference": ("string", "the file or name that is the reference (dark) of their group"),
              "group": ("string", "the group they go into (id or name; a new name makes a new group; default: the "
                                  "current group)")})
    def kinetic_add_data(self, paths, delays=None, names=None, columns=None, reference=None, group=None):
        from .recip import observed_sets

        g = self._grp(group, create=True)

        if isinstance(paths, str):
            paths = [paths]
        delays = list(delays or [])
        names = list(names or [])
        added, errors = [], []
        for i, p in enumerate(paths):
            try:
                local = self._input(p)
                sets = observed_sets(local)
                cols = columns if columns else (sets[0] if len(sets) == 1 else None)
                if not cols:
                    raise ValueError(f"{'no' if not sets else 'several'} observed data sets "
                                     f"({', '.join(sets) or 'none'}); give columns=")
                if columns and columns.replace(",", "/") not in sets:
                    raise ValueError(f"no observed columns {columns} (there: {', '.join(sets) or 'none'})")
                stem = os.path.basename(str(p))
                stem = re.sub(r"\.mtz$", "", stem, flags=re.I)
                stem = re.sub(r"^merged_", "", stem)
                name = str(names[i]) if i < len(names) and names[i] else stem
                delay = parse_delay(delays[i]) if i < len(delays) and delays[i] is not None else delay_from_name(stem)
                same = next((d for d in self.kin["datasets"].values()
                             if self._origin(d["path"]) == self._origin(local)), None)
                if same:
                    same.update(name=name, delay=delay if delay is not None else same["delay"], columns=cols)
                    if group is not None and same["group"] != g["id"]:
                        self.kinetic_group_set(group=str(g["id"]), add=[str(same["id"])])
                    added.append(same["id"])
                    continue
                d = {"id": self.kin["next"], "name": name, "path": local, "columns": cols.replace(",", "/"),
                     "delay": delay, "use": True, "group": g["id"]}
                self.kin["next"] += 1
                self.kin["datasets"][d["id"]] = d
                added.append(d["id"])
            except Exception as e:
                errors.append(f"{p}: {e}")
        if reference is not None:
            r = self._ds(reference)
            if r["group"] != g["id"]:
                self.kinetic_group_set(group=str(g["id"]), add=[str(r["id"])])
            g["reference"] = r["id"]
        self._group_auto_ref(g)
        self.push_kinetic()
        self.say(f"kinetic: {len(added)} data sets added to {g['name']}"
                 + (f"; not added: {'; '.join(errors)}" if errors else ""))
        return {"added": [self._ds_info(self.kin["datasets"][i]) for i in added], "errors": errors,
                "group": g["name"], "reference": g["reference"]}

    @command("Kinetic: add every MTZ in a folder whose name matches a pattern (glob, e.g. 'merged_scan_positive_*.mtz') "
             "as data sets, delays from the names unless given in a CSV (columns name or file, and delay with a "
             "unit or delay_ps / delay_fs).",
             {"folder": ("string", "folder (local or host:/path)"), "pattern": ("string", "glob (default *.mtz)"),
              "delays_csv": ("string", "optional CSV with delays"), "reference": ("string", "reference file or name"),
              "group": ("string", "the group they go into (default: the current group)")})
    def kinetic_add_folder(self, folder, pattern="*.mtz", delays_csv=None, reference=None, group=None):
        import fnmatch

        rem = self.remotes.resolve(folder)
        if rem:
            host, port, rpath = rem
            ls = self.remotes.listdir(host, rpath, port)
            base = ls["path"].rstrip("/")
            from .remote import spec as remote_spec
            files = [remote_spec(host, f"{base}/{e['name']}", port) for e in ls["entries"]
                     if not e["dir"] and fnmatch.fnmatch(e["name"], pattern)]
        else:
            d = self._path(folder)
            files = [os.path.join(d, n) for n in os.listdir(d) if fnmatch.fnmatch(n, pattern)]
        files.sort()
        if not files:
            raise ValueError(f"no files matching {pattern} in {folder}")
        delays = [None] * len(files)
        if delays_csv:
            import csv
            with open(self._input(delays_csv)) as fh:
                rows = list(csv.DictReader(fh))
            table = {}
            for r in rows:
                key = r.get("name") or r.get("state") or r.get("training_state") or r.get("file")
                if key is None:
                    continue
                if r.get("delay"):
                    v = parse_delay(r["delay"])
                elif r.get("delay_ps"):
                    v = float(r["delay_ps"])
                elif r.get("delay_fs") or r.get("delay_median_fs"):
                    v = float(r.get("delay_fs") or r["delay_median_fs"]) / 1000
                else:
                    continue
                table[os.path.basename(key)] = v
            for i, f in enumerate(files):
                n = os.path.basename(f)
                stem = re.sub(r"^merged_", "", re.sub(r"\.mtz$", "", n, flags=re.I))
                delays[i] = table.get(n, table.get(stem, table.get(re.sub(r"\.mtz$", "", n))))
        return self.kinetic_add_data(files, delays=delays, reference=reference, group=group)

    @command("Kinetic: change a data set: name, delay, whether it is used, make it the reference of its group, or move "
             "it to another group.",
             {"dataset": DS, "name": ("string", ""), "delay": ("string", "number in ps or text with a unit"),
              "use": ("boolean", "used for difference maps"), "reference": ("boolean", "make it its group's reference"),
              "group": ("string", "move it to this group (id or name; a new name makes a new group)")})
    def kinetic_set_data(self, dataset, name=None, delay=None, use=None, reference=None, group=None):
        d = self._ds(dataset)
        if group is not None and str(group) not in (str(d["group"]), self._group_of(d)["name"]):
            self.kinetic_group_set(group=str(self._grp(group, create=True)["id"]), add=[str(d["id"])])
        if name:
            d["name"] = str(name)
        if delay is not None:
            d["delay"] = parse_delay(delay)
        if use is not None:
            d["use"] = bool(use)
            if not d["use"]:
                for x in self.maps.values():
                    if getattr(x, "kin_ds", None) == d["id"]:
                        x.visible = False
        if reference:
            self._group_of(d)["reference"] = d["id"]
        for x in self.maps.values():          # the series map keeps its data set's name and delay
            if getattr(x, "kin_ds", None) == d["id"]:
                x.name = self._series_name(d)
        self.push_maps()
        self.push_kinetic()
        return self._ds_info(d)

    @command("Kinetic: remove data sets (and their difference maps).",
             {"datasets": ("array", "data sets (ids, names or files); 'all' for all")})
    def kinetic_remove_data(self, datasets):
        if datasets == "all" or datasets == ["all"]:
            ids = list(self.kin["datasets"])
        else:
            ids = [self._ds(s)["id"] for s in ([datasets] if isinstance(datasets, (str, int)) else datasets)]
        for i in ids:
            for x in [x for x in self.maps.values() if getattr(x, "kin_ds", None) == i]:
                self.close_map(x.id)
            self.kin["datasets"].pop(i, None)
        for g in self.kin["groups"].values():
            if g["reference"] not in self.kin["datasets"]:
                g["reference"] = None
        self.push_kinetic()
        return [self._ds_info(d) for d in self._datasets()]

    @command("Kinetic: options of the difference maps and the series. phase_model: the molecule whose phases (fitted to "
             "the reference data) carry the maps (default: the active one). weight: W_InVa (inverse variance), W_Q or "
             "none. solvent: bulk-solvent term in the scaler. level: series contour in noise SD. radius: trace sphere (Å).",
             {"phase_model": ("integer", "molecule id"), "weight": ("string", "W_InVa, W_Q or none"),
              "d_min": ("number", "resolution cut-off (Å); 0 for all data"), "solvent": ("boolean", ""),
              "level": ("number", "level of the series, run and decomposition maps, in the units of scale"), "radius": ("number", "trace sphere radius (Å)"),
              "fit": ("string", f"trace fit: {', '.join(FITS)}"),
              "trace_source": ("string", "traces from the delay series or from the kinetic run"),
              "kappa": ("boolean", "scale the sigmas by kappa from the data sets' half-set merges (default false: the "
                                   "sigmas are trusted)"),
              "scale": ("string", "contour scale of the series, run and decomposition maps: noise (noise SD from the "
                                  "sigmas), rms (each map's rms) or dark (rms of the reference's density); the level is "
                                  "converted so the shown contour stays where it is")})
    def kinetic_options(self, phase_model=None, weight=None, d_min=None, solvent=None, level=None, radius=None, fit=None,
                        trace_source=None, kappa=None, scale=None):
        k = self.kin
        if scale is not None and scale != k["scale"]:
            if scale not in SCALES:
                raise ValueError(f"scale must be one of {', '.join(SCALES)}")
            maps = self._kin_maps(svd=True)
            ref = next((x for x in maps if x.visible), maps[0] if maps else None)
            if ref is not None:            # the shown contour stays where it is
                old, new = self._unit(ref), self._unit(ref, scale)
                if old and new:
                    k["level"] = float(f"{k['level'] * old / new:.3g}")
            k["scale"] = scale
            if level is None:
                self._apply_level()
                self.push_maps()
        if kappa is not None and bool(kappa) != k["kappa"]:
            k["kappa"] = bool(kappa)
            self._apply_kappa()
        if trace_source is not None:
            if trace_source not in ("series", "run"):
                raise ValueError("trace_source must be series or run")
            k["trace_source"] = trace_source
        if phase_model is not None:
            self.mol(int(phase_model))
            k["phase_model"] = int(phase_model)
        if weight is not None:
            if weight not in WEIGHTS:
                raise ValueError(f"weight must be one of {', '.join(WEIGHTS)}")
            k["weight"] = weight
        if d_min is not None:
            k["d_min"] = float(d_min) or None
        if solvent is not None:
            k["solvent"] = bool(solvent)
        if radius is not None:
            k["radius"] = max(0.05, float(radius))
        if fit is not None:
            if fit not in FITS:
                raise ValueError(f"fit must be one of {', '.join(FITS)}")
            k["fit"] = fit
        if level is not None:
            k["level"] = max(1e-3, float(level))
            self._apply_level()
            for x in self._kin_maps():
                self._set_level(x)
            self.push_maps()
        self.push_kinetic()
        return {key: k[key] for key in ("phase_model", "weight", "d_min", "solvent", "level", "radius", "fit")}

    # ---------------------------------------------------------------- difference maps
    @command("Kinetic: difference maps of the used data sets, each against the reference of its group, with TorchRef "
             "(as torchref.difference-map, no light model), on the phase model's phases. Runs in the background; maps "
             "appear one by one as each group's delay series (cached: unchanged inputs are not computed again). "
             "wait=true returns when all are done.",
             {"datasets": ("array", "data sets (default: all used ones except the references)"),
              "wait": ("boolean", "return only when done")})
    def kinetic_difference_maps(self, datasets=None, wait=False):
        k = self.kin
        if self._kin_thread is not None and self._kin_thread.is_alive():
            raise ValueError("difference maps are being computed; wait or cancel (kinetic_cancel)")
        refs = {g["id"]: self._group_ref(g) for g in k["groups"].values()}
        todo = [self._ds(s) for s in datasets] if datasets else [d for d in self._datasets() if d["use"]]
        todo = [d for d in todo if refs.get(d["group"]) is not None and d is not refs[d["group"]]]
        if not todo:
            missing = [g["name"] for g in k["groups"].values() if refs[g["id"]] is None and self._members(g)]
            raise ValueError("no data sets besides the references" + (
                f"; no reference in {', '.join(missing)}: choose its dark (kinetic_set_data reference=true)" if missing else ""))
        mol = self.mol(k["phase_model"]) if k["phase_model"] in self.molecules else self.mol()
        k["phase_model"] = mol.id
        cache = os.path.join(self.workdir, ".moorlight", "kinetic")
        os.makedirs(cache, exist_ok=True)
        model_path = os.path.join(cache, f"phase_model_{mol.id}.pdb")
        mol.write(model_path)
        model_digest = _digest(model_path)
        final = os.path.join(cache, f"phase_model_{model_digest[:12]}.pdb")
        os.replace(model_path, final)
        try:
            import torchref
            tr_version = getattr(torchref, "__version__", "")
        except Exception:
            tr_version = ""
        job = {"total": len(todo), "done": 0, "cached": 0, "failed": [], "current": None, "started": time.time(),
               "cancel": False, "running": True, "message": ""}
        k["job"] = job
        opts = dict(weight=k["weight"], d_min=k["d_min"], solvent=k["solvent"], cifs=list(self.cif_paths))
        cif_digests = [_digest(c) for c in opts["cifs"] if os.path.exists(c)]
        ref_digests = {}

        def run():
            kds = {}
            for d in todo:
                if job["cancel"]:
                    break
                job["current"] = d["name"]
                self.push_kinetic()
                ref = refs[d["group"]]
                if ref["id"] not in kds:
                    kds[ref["id"]] = self._kappa2(ref) if self.kin["kappa"] else None
                kd = kds[ref["id"]]
                try:
                    ref_digest = ref_digests.setdefault(ref["id"], _digest(ref["path"]))
                    key = hashlib.sha1(json.dumps({
                        "v": CACHE_VERSION, "torchref": tr_version, "ref": ref_digest, "ref_cols": ref["columns"],
                        "data": _digest(d["path"]), "cols": d["columns"], "model": model_digest, "cif": cif_digests,
                        "d_min": opts["d_min"], "solvent": opts["solvent"]}, sort_keys=True).encode()).hexdigest()[:20]
                    out = os.path.join(cache, key, "difference_map.mtz")
                    if os.path.exists(out):
                        job["cached"] += 1
                    else:
                        os.makedirs(os.path.dirname(out), exist_ok=True)
                        r = compute_difference(ref["path"], ref["columns"], d["path"], d["columns"], final, opts["cifs"],
                                               opts["d_min"], opts["solvent"], out)
                        with open(os.path.join(os.path.dirname(out), "inputs.json"), "w") as fh:
                            json.dump({"reference": self._origin(ref["path"]), "reference_columns": ref["columns"],
                                       "data": self._origin(d["path"]), "columns": d["columns"],
                                       "phase_model": final, "dictionaries": opts["cifs"], "d_min": opts["d_min"],
                                       "bulk_solvent": opts["solvent"], "torchref": tr_version, **r}, fh, indent=1)
                    self._add_series_map(d, out, opts["weight"], self._kappa2(d) if self.kin["kappa"] else None, kd)
                except Exception as e:
                    job["failed"].append(f"{d['name']}: {type(e).__name__}: {e}")
                job["done"] += 1
                self.push_kinetic()
            job["running"] = False
            job["current"] = None
            took = time.time() - job["started"]
            known = [d for d in todo if d.get("kappa2")]
            kd = next((v for v in kds.values() if v), None)
            kap = (f"; κ² from half-sets: reference{'s' if len(kds) > 1 else ''} "
                   f"{', '.join(f'{v:.2f}' for v in kds.values() if v)}, data sets {min(d['kappa2'] for d in known):.2f} "
                   f"to {max(d['kappa2'] for d in known):.2f}" if kd and known else
                   "; no half-set merges found: sigmas as given" if self.kin["kappa"] and not known else "")
            job["message"] = (f"{job['done'] - len(job['failed'])} of {job['total']} difference maps "
                              f"({job['cached']} from the cache) in {took:.0f} s{kap}"
                              + (" (cancelled)" if job["cancel"] else "")
                              + (f"; failed: {'; '.join(job['failed'])}" if job["failed"] else ""))
            with self.lock:                      # nothing is shown until a delay is picked
                self._apply_level()
                self.push_maps()
            if any(self._mix_active(g) for g in self.kin["groups"].values()):   # mixed model phases / views again
                try:
                    self._mix_apply()
                except Exception as e:
                    self.say(f"kinetic: mixed model not applied: {type(e).__name__}: {e}")
            self.push_kinetic()
            self.say("kinetic: " + job["message"])

        self._kin_thread = threading.Thread(target=run, daemon=True, name="kinetic-difference-maps")
        self._kin_thread.start()
        names = sorted({refs[d["group"]]["name"] for d in todo})
        self.say(f"kinetic: difference maps of {len(todo)} data sets against {', '.join(names)} "
                 f"(phases of {mol.name}, {opts['weight']}, bulk solvent {'on' if opts['solvent'] else 'off'})")
        if wait:
            self.lock.release()              # commands run under the session lock; the worker needs it per map
            try:
                self._kin_thread.join()
            finally:
                self.lock.acquire()
            return self.kinetic_state()
        return {"started": len(todo), "references": names}

    @command("Kinetic: stop computing difference maps after the current data set.", {})
    def kinetic_cancel(self):
        if self.kin["job"]:
            self.kin["job"]["cancel"] = True
        return "ok"

    def _halves(self, d):
        """The data set's half-set merges (<name>_half1.mtz, <name>_half2.mtz next to it), fetched if remote; None."""
        if d.get("halves") is None:
            origin = self._origin(d["path"])
            stem = origin[:-4] if origin.lower().endswith(".mtz") else origin
            out = []
            for tag in ("_half1", "_half2"):
                p = stem + tag + ".mtz"
                try:
                    out.append(self._input(p) if self.remotes.is_remote(p) else (p if os.path.exists(p) else None))
                except Exception:
                    out.append(None)
            d["halves"] = out if all(out) else []
        return d["halves"] or None

    def _kappa2(self, d):
        """kappa^2 of a data set: given (manifest / command), else from its half-set merges, else None."""
        if d.get("kappa2_source") == "set":
            return d["kappa2"]
        if d.get("kappa2") is None:
            h = self._halves(d)
            if h:
                try:
                    d["kappa2"], d["kappa2_source"] = kappa2_halves(d["path"], h[0], h[1], d["columns"]), "halves"
                except Exception as e:
                    d["kappa2"], d["kappa2_source"] = None, f"failed: {e}"
        return d.get("kappa2")

    def _noise_factor(self, x):
        """kappa^2 of a series map: (kappa_l^2 sigma_l^2 + kappa_d^2 sigma_d^2) / (sigma_l^2 + sigma_d^2), median over
        the reflections (as the protocol's Coot sessions); 1 with kappa off or not known."""
        if not self.kin["kappa"]:
            return 1.0
        kl, kd = getattr(x, "kappa_l", None), getattr(x, "kappa_d", None)
        if kl is None and kd is None:
            return 1.0
        kl, kd = kl or 1.0, kd or 1.0
        mtz = gemmi.read_mtz_file(x.path)
        sl = np.asarray(mtz.column_with_label("SIGFo_light"), dtype=float)
        sd = np.asarray(mtz.column_with_label("SIGFo_dark"), dtype=float)
        ok = np.isfinite(sl) & np.isfinite(sd) & (sl ** 2 + sd ** 2 > 0)
        return float(np.median((kl * sl[ok] ** 2 + kd * sd[ok] ** 2) / (sl[ok] ** 2 + sd[ok] ** 2)))

    def _apply_kappa(self):
        """The series maps' noise after a change of the kappa option (levels in noise SD follow)."""
        for x in self._series_all():
            if self.kin["kappa"]:
                d = self.kin["datasets"][x.kin_ds]
                ref = self._group_ref(self._group_of(d))
                x.kappa_l = self._kappa2(d)
                x.kappa_d = self._kappa2(ref) if ref else None
            x.kappa2 = self._noise_factor(x)
            x.noise = x.noise_sigmas * np.sqrt(x.kappa2)
        self._apply_level()
        self.push_maps()

    def _series_all(self):
        return [x for x in self.maps.values() if getattr(x, "kin_ds", None) in self.kin["datasets"]]

    def _series_name(self, d):
        name = f"Δ {fmt_delay(d['delay'])} · {d['name']}" if d["delay"] is not None else f"Δ {d['name']}"
        return name + (f" [{self._group_of(d)['name']}]" if len(self.kin["groups"]) > 1 else "")

    def _add_series_map(self, d, mtz_path, weight, kl=None, kd=None):
        mtz = gemmi.read_mtz_file(mtz_path)
        f = "dF" if weight == "none" else f"dF*{weight}"
        sig = "SIGdF" if weight == "none" else f"SIGdF*{weight}"
        x = XMap.from_mtz(mtz, f, "PHDELWT", "diff", self._series_name(d), os.path.basename(d["path"]),
                          self.sample_rate)
        x.path = mtz_path
        x.base_path = mtz_path          # TorchRef's map; the mixed model's phases / views are written next to it
        x.kin_ds = d["id"]
        x.series = True
        x.sig = sig
        x.kappa_l, x.kappa_d = kl, kd
        x.noise_sigmas = _rms_estimate(mtz, sig)
        x.dark_rms = _rms_estimate(mtz, "Fo_dark" if weight == "none" else f"Fo_dark*{weight}")
        x.kappa2 = self._noise_factor(x)
        x.noise = x.noise_sigmas * np.sqrt(x.kappa2)
        x.visible = False
        with self.lock:
            for old in [o for o in self.maps.values() if getattr(o, "kin_ds", None) == d["id"]]:
                x.visible = old.visible
                x.radius = old.radius
                self._replace_map(old, x)
            self.maps[x.id] = x
            self._set_level(x)
            self.push_maps()

    def _kin_maps(self, svd=False):
        """The Kinetic tab's difference maps: the series and the run's map (one of them shown at a time), and with svd
        the SVD component maps (shown and hidden like any other map)."""
        return [x for x in self.maps.values() if getattr(x, "kin_ds", None) is not None or getattr(x, "kin_run", False)
                or getattr(x, "kin_morph", False) or getattr(x, "kin_combo", False)
                or (svd and getattr(x, "kin_svd", None) is not None)]

    def _show_only(self, shown):
        for x in self._kin_maps():
            x.visible = x is shown

    def _unit(self, x, scale=None):
        """What one unit of the Kinetic tab's level is for map x, in map units: its noise SD (from the sigmas), its rms,
        or the rms of the dark density (noise SD for maps without one, e.g. decomposition components)."""
        scale = scale or self.kin["scale"]
        if scale == "rms":
            return x.rms
        if scale == "dark" and getattr(x, "dark_rms", None):
            return x.dark_rms
        return x.noise or x.rms

    def _replace_map(self, old, new=None):
        """Take a kinetic map out of the session (it is recomputed, switched or dropped); refinement settings that
        named it move to its replacement, or are cleared."""
        self.maps.pop(old.id, None)
        moved = []
        for attr, what in (("diff_map", "Δ map"), ("refinement_map", "R map")):
            if getattr(self, attr) == old.id:
                setattr(self, attr, new.id if new is not None else None)
                moved.append(what)
        if moved:
            self.push_rsr_settings()
            if new is None:
                self.say(f"{' and '.join(moved)} [{old.id}] {old.name} is gone: choose another for refinement")

    def _set_level(self, x):
        u = self._unit(x)
        if u and x.rms:
            x.level_sigma = self.kin["level"] * u / x.rms

    def _apply_level(self):
        for x in self._kin_maps():           # series and run maps; decomposition modes keep their own level
            self._set_level(x)
        for x in self.maps.values():         # a mixed model's Δcalc / residual: the same level as the observed
            if getattr(x, "kin_refmap", None) in ("dcalc", "residual"):
                self._set_level(x)

    def _show_index(self, series, i):
        for j, x in enumerate(series):
            x.visible = j == i

    # ---------------------------------------------------------------- series
    @command("Kinetic: show one map of the delay series (the others of the series are hidden): by index, by a step "
             "from the current one (+1 / -1), or the one nearest a delay. level sets the series contour in noise SD.",
             {"index": ("integer", "0-based position in the series (sorted by delay)"),
              "step": ("integer", "+1 next delay, -1 previous"), "delay": ("string", "nearest to this delay"),
              "level": ("number", "contour of every map of the series, in the units of the scale option"),
              "show": ("boolean", "show that map alone among the series and run maps (default true); false only moves "
                                  "the pointer, e.g. to follow a map ticked in a list")}, view_only=True)
    def kinetic_series(self, index=None, step=None, delay=None, level=None, show=True):
        series = self._series()
        if not series:
            raise ValueError("no difference maps yet (kinetic_difference_maps)")
        cur = self._current(series) or 0
        if index is not None:
            i = int(index)
        elif step is not None:
            i = cur + int(step) if any(x.visible for x in series) else cur
        elif delay is not None:
            t = parse_delay(delay)
            ds = [self.kin["datasets"][x.kin_ds]["delay"] for x in series]
            i = int(np.argmin([abs((v if v is not None else 1e30) - t) for v in ds]))
        else:
            i = cur
        i = min(max(i, 0), len(series) - 1)
        if level is not None:
            self.kin["level"] = max(1e-3, float(level))
        self._grp()["index"] = i
        if show:
            self._show_only(series[i])         # one kinetic difference map at a time
        run_changed = self._run_follow(series[i])
        if show or level is not None or run_changed:   # a pointer-only move that changes no map sends no map list
            self._apply_level()                          # (it could undo a tick the server has not heard of yet)
            self.push_maps()
        self.push_kinetic()
        x = series[i]
        d = self.kin["datasets"][x.kin_ds]
        return {"index": i, "of": len(series), "map": x.id, "name": d["name"], "delay": d["delay"],
                "delay_text": fmt_delay(d["delay"]), "level": self.kin["level"], "scale": self.kin["scale"],
                "level_abs": self.kin["level"] * self._unit(x)}

    # ---------------------------------------------------------------- morph
    @command("Kinetic: the morph map: a map of its own that is the series maps averaged with weights (the viewer's morph "
             "frames: two neighbouring delays blended, or the series smoothed with a kernel). It has all the controls "
             "of a map and the series' level; shown alone among the series and run maps. Updated in place each frame.",
             {"weights": ("object", "{map id: weight}; normalised to sum 1"), "label": ("string", "what it shows"),
              "show": ("boolean", "show it (default true)")}, view_only=True)
    def kinetic_morph(self, weights, label=None, show=True):
        ws = {int(k): float(v) for k, v in (weights or {}).items() if float(v) != 0.0}
        if not ws:
            raise ValueError("no weights")
        missing = [k for k in ws if k not in self.maps]
        if missing:
            raise ValueError(f"no maps {missing}")
        total = sum(ws.values())
        ws = {k: v / total for k, v in ws.items()}
        maps = [(self.maps[k], w) for k, w in ws.items()]
        g0 = maps[0][0].grid
        arr = np.zeros(np.array(g0, copy=False).shape, dtype=np.float32)
        for x, w in maps:
            a = np.array(x.grid, copy=False)
            if a.shape != arr.shape:
                raise ValueError(f"map {x.id} is on another grid ({a.shape} against {arr.shape})")
            arr += np.float32(w) * (a - np.float32(x.mean))
        grid = gemmi.FloatGrid(arr, g0.unit_cell, g0.spacegroup)
        noise = sum(w * (x.noise or 0) for x, w in maps) or None
        dark = sum(w * (getattr(x, "dark_rms", None) or 0) for x, w in maps) or None
        with self.lock:
            x = next((m for m in self.maps.values() if getattr(m, "kin_morph", False)), None)
            if x is None:
                x = XMap(label or "morph", grid, "diff", "morph")
                x.kin_morph = True
                x.radius = maps[0][0].radius
                x.resolution = maps[0][0].resolution
                self.maps[x.id] = x
            else:
                x.set_base(grid)            # keeps a blur B set on the morph map
            if label:
                x.name = label
            x.noise, x.dark_rms = noise, dark
            x.morph_weights = ws
            self._set_level(x)
            if show:
                x.visible = True
                self._show_only(x)
        self.push_maps()
        return {"map": x.id, "maps": len(ws), "version": x.version}

    @command("Kinetic: remove the morph map; the series map at the current delay is shown instead.", {}, view_only=True)
    def kinetic_morph_off(self):
        x = next((m for m in self.maps.values() if getattr(m, "kin_morph", False)), None)
        if x is not None:
            self._replace_map(x)
        series = self._series()
        if series:
            self._show_only(series[self._current(series)])
        self.push_maps()
        self.push_kinetic()
        return "ok"

    # ---------------------------------------------------------------- map arithmetic
    @command("Maps: a new map that is a weighted sum of maps, sum_i w_i map_i, e.g. the 45 ps difference minus the "
             "3.5 ps one: terms [[45 ps map id, 1], [3.5 ps map id, -1]]. Maps with Fourier coefficients (the data "
             "sets' difference maps, the kinetic run's, decomposition modes, MTZ maps) are combined on their "
             "coefficients (each with its own phases, on the union of their reflections), so the result is again a "
             "map with amplitudes and phases; other maps on their grids. Its noise SD comes from the inputs' sigmas: "
             "independent data sets add in quadrature, a reference shared by several terms counts once with their "
             "summed weight. It takes the series level (in noise SD) like the series maps.",
             {"terms": ("array", "[[map id, weight], ...]"), "name": ("string", "default: from the terms"),
              "show": ("boolean", "show it (default true)")})
    def map_combine(self, terms, name=None, show=True):
        ts = []
        for t in terms or []:
            mid, w = (t.get("map"), t.get("weight", 1)) if isinstance(t, dict) else (t[0], t[1] if len(t) > 1 else 1)
            x = self.maps.get(int(mid))
            if x is None:
                raise ValueError(f"no map {mid}")
            if float(w) != 0.0:
                ts.append((x, float(w)))
        if not ts:
            raise ValueError("give terms [[map id, weight], ...]")

        def short(x):
            d = self.kin["datasets"].get(getattr(x, "kin_ds", None))
            if d is not None:
                lab = fmt_delay(d["delay"]) if d["delay"] is not None else d["name"]
                return lab + (f" [{self._group_of(d)['name']}]" if len(self.kin["groups"]) > 1 else "")
            return f"[{x.id}]"

        label = name or " ".join(
            (("+ " if w > 0 else "− ") if i else ("" if w > 0 else "−")) + (f"{abs(w):g}·" if abs(w) != 1 else "")
            + short(x) for i, (x, w) in enumerate(ts))
        if all(getattr(x, "path", None) and x.f and x.phi for x, _ in ts):
            x, noise = self._combine_coefficients(ts, label)
        else:
            x, noise = self._combine_grids(ts, label)
        x.noise = noise
        x.dark_rms = getattr(ts[0][0], "dark_rms", None)
        x.kin_combo = True
        x.combo_terms = [(t.id, w) for t, w in ts]
        x.radius = ts[0][0].radius
        x.resolution = ts[0][0].resolution
        with self.lock:
            self.maps[x.id] = x
            if noise:
                self._set_level(x)
            if show:
                x.visible = True
        self.push_maps()
        self.say(f"map [{x.id}] {label}: rms {x.rms:.4g}" + (f", noise SD {noise:.4g} (rms {x.rms / noise:.2f} × noise)"
                                                               if noise else ""))
        return {"map": x.id, "name": label, "rms": x.rms, "noise": noise}

    def _combine_coefficients(self, ts, label):
        from .mixture import hkl_keys
        rows = []
        for x, w in ts:
            mtz = gemmi.read_mtz_file(x.path)
            col = lambda c: np.asarray(mtz.column_with_label(c), dtype=float)  # noqa: E731
            labels = {c.label for c in mtz.columns}
            f, wc = split_weight(x.f)
            W = col(wc) if wc else 1.0
            amp = col(f) * W
            ph = np.deg2rad(col(x.phi))
            ok = np.isfinite(amp) & np.isfinite(ph)
            hkl = np.asarray(mtz.make_miller_array(), dtype=np.int64)
            Wv = (W if np.ndim(W) else np.full(len(amp), W))
            if {"SIGFo_light", "SIGFo_dark"} <= labels:       # a data set's difference map: light and dark sigmas
                ds = self.kin["datasets"].get(getattr(x, "kin_ds", None))
                ref = self._group_ref(self._group_of(ds)) if ds else None
                sig = ("pair", Wv * col("SIGFo_light"), Wv * col("SIGFo_dark"), ("ref", ref["id"]) if ref else ("map", x.id))
            elif {"SIG_light", "SIG_dark"} <= labels:         # the kinetic run's
                sig = ("pair", Wv * col("SIG_light"), Wv * col("SIG_dark"), ("map", x.id))
            elif getattr(x, "sig", None):
                sc, sw = split_weight(x.sig)
                sig = ("one", col(sc) * (col(sw) if sw else 1.0))
            else:
                sig = None
            rows.append((w, hkl[ok], (amp * np.exp(1j * ph))[ok], sig, ok, mtz))
        keys = np.unique(np.concatenate([hkl_keys(r[1]) for r in rows]))
        total = np.zeros(len(keys), complex)
        var = np.zeros(len(keys))
        darks = {}
        known = True
        for w, hkl, vals, sig, ok, _ in rows:
            idx = np.searchsorted(keys, hkl_keys(hkl))
            total[idx] += w * vals
            if sig is None:
                known = False
            elif sig[0] == "one":
                var[idx] += (w * sig[1][ok]) ** 2
            else:
                var[idx] += (w * sig[1][ok]) ** 2
                darks.setdefault(sig[3], np.zeros(len(keys)))[idx] += w * sig[2][ok]
        for v in darks.values():
            var += v ** 2
        m0 = rows[0][5]
        n_p1 = len(m0.spacegroup.operations()) * 2
        noise = float(np.sqrt(n_p1 * np.nansum(var)) / m0.cell.volume) if known else None
        out = gemmi.Mtz(with_base=True)
        out.spacegroup = m0.spacegroup
        out.set_cell_for_all(m0.cell)
        out.add_dataset("combination")
        out.add_column("F", "F")
        out.add_column("PHI", "P")
        out.add_column("SIG", "Q")
        hkl = np.column_stack([keys // (1024 * 1024) - 512, (keys // 1024) % 1024 - 512, keys % 1024 - 512])
        out.set_data(np.column_stack([hkl, np.abs(total), np.degrees(np.angle(total)), np.sqrt(var)]).astype(np.float32))
        out.update_reso()
        cache = os.path.join(self.workdir, ".moorlight", "kinetic", "combined")
        os.makedirs(cache, exist_ok=True)
        key = hashlib.sha1(json.dumps([[getattr(x, "path", ""), x.f, x.phi, w] for x, w in ts]).encode()).hexdigest()[:16]
        path = os.path.join(cache, f"combination_{key}.mtz")
        out.write_to_file(path)
        x = XMap.from_mtz(out, "F", "PHI", "diff", label, "combination", self.sample_rate)
        x.path = path
        x.sig = "SIG"
        return x, noise

    def _combine_grids(self, ts, label):
        g0 = ts[0][0].grid
        arr = np.zeros(np.array(g0, copy=False).shape, dtype=np.float32)
        for x, w in ts:
            a = np.array(x.grid, copy=False)
            if a.shape != arr.shape:
                raise ValueError(f"map {x.id} is on another grid ({a.shape} against {arr.shape})")
            arr += np.float32(w) * (a - np.float32(x.mean))
        noises = [getattr(x, "noise", None) for x, _ in ts]
        noise = float(np.sqrt(sum((w * n) ** 2 for (x, w), n in zip(ts, noises)))) if all(noises) else None
        return XMap(label, gemmi.FloatGrid(arr, g0.unit_cell, g0.spacegroup), "diff", "combination"), noise

    # ---------------------------------------------------------------- traces
    @command("Kinetic: trace of a site over the delay series: the mean of every series map in a sphere at an atom (or "
             "the centroid of several, or x/y/z), in noise SD of each map, with the error of that sphere mean, and a fit "
             "(step: error-function rise; decay: exponential plus plateau; rise_decay: both).",
             {"atom": ("string", "atom spec, or a list of specs for their centroid"), "x": ("number", ""),
              "y": ("number", ""), "z": ("number", ""), "offset": ("array", "[dx, dy, dz] Å added to the point"),
              "radius": ("number", "sphere radius in Å (default: the Kinetic tab's)"),
              "fit": ("string", f"{', '.join(FITS)} (default: the Kinetic tab's)"),
              "t_min": ("string", "only delays from this one (number in ps or text)"),
              "t_max": ("string", "only delays up to this one"), "mol": ("integer", "molecule of the atom spec"),
              "source": ("string", "series (the difference maps of the data sets) or run (the kinetic run's observed "
                                   "and model differences; default: the run when one is open and there is no series)")},
             view_only=True)
    def kinetic_trace(self, atom=None, x=None, y=None, z=None, offset=None, radius=None, fit=None, t_min=None,
                      t_max=None, mol=None, source=None):
        if source is not None:
            if source not in ("series", "run"):
                raise ValueError("source must be series or run")
            self.kin["trace_source"] = source
        source = self._trace_source()
        series = self._series()
        if source == "series" and not series:
            raise ValueError("no difference maps yet (kinetic_difference_maps)")
        if source == "run" and not self.kin["run"]:
            raise ValueError("no kinetic run open (kinetic_open_run)")
        if atom is not None:
            p = np.asarray(self.point(atom, mol), float)
            label = atom if isinstance(atom, str) else " + ".join(map(str, atom))
        elif None not in (x, y, z):
            p = np.array([float(x), float(y), float(z)])
            label = f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})"
        else:
            raise ValueError("give an atom (or atoms) or x, y, z")
        if offset:
            p = p + np.asarray([float(v) for v in offset])
            label += f" + [{', '.join(f'{float(v):g}' for v in offset)}] Å"
        r = float(radius) if radius is not None else self.kin["radius"]
        model = fit or self.kin["fit"]
        if model not in FITS:
            raise ValueError(f"fit must be one of {', '.join(FITS)}")
        lo, hi = parse_delay(t_min), parse_delay(t_max)
        rows = []
        if source == "run":
            rows = self._run_trace(p, r, lo, hi)
        for xm in (series if source == "series" else []):
            d = self.kin["datasets"][xm.kin_ds]
            if d["delay"] is None or (lo is not None and d["delay"] < lo) or (hi is not None and d["delay"] > hi):
                continue
            v = sphere_mean(xm, p, r)
            mtz = gemmi.read_mtz_file(xm.path)
            e = sphere_noise(mtz, xm.sig, r) * np.sqrt(getattr(xm, "kappa2", 1.0) or 1.0)
            rows.append({"dataset": d["id"], "name": d["name"], "delay": d["delay"], "value": v / xm.noise,
                         "error": e / xm.noise, "map": xm.id})
        if not rows:
            raise ValueError("no series maps with a delay in that range")
        out = {"label": label, "xyz": [round(float(v), 3) for v in p], "radius": r, "points": rows, "fit": None,
               "source": source, "units": "noise SD of each map (sphere mean / map noise rms)"}
        if source == "run":
            out["run"] = self.kin["run"]["name"]
            out["units"] = "noise SD of each observed map; the model's value in the same units"
        fitted = rows
        if source == "run":          # experiments have their own activation: the fit takes the one with most delays
            exps = [q["experiment"] for q in rows]
            main = max(set(exps), key=exps.count)
            fitted = [q for q in rows if q["experiment"] == main]
            for q in rows:
                q["fitted"] = q["experiment"] == main
            out["fit_experiment"] = main
        if model != "none":
            try:
                out["fit"] = fit_trace([q["delay"] for q in fitted], [q["value"] for q in fitted],
                                       [q["error"] for q in fitted], model)
            except ValueError as e:
                out["fit_error"] = str(e)
        self.kin["trace"] = out
        self.push_kinetic()
        if out["fit"]:
            f = out["fit"]
            parts = []
            for name, v in f["params"].items():
                if not v.get("fixed"):
                    parts.append(f"{name} {fmt_delay(v['value']) if name in ('t0', 'width', 'tau') else format(v['value'], '.3g')}")
            self.say(f"kinetic trace {label} (r {r:g} Å): {model} {', '.join(parts)}; χ²/dof {f['chi2_per_dof']:.2f}")
        return out

    # ---------------------------------------------------------------- kinetic runs
    def _trace_source(self):
        src = self.kin["trace_source"]
        if src == "run" and self.kin["run"]:
            return "run"
        if src == "series" and self._series():
            return "series"
        return "run" if self.kin["run"] and not self._series() else "series"

    @command("Kinetic: open a kinetic refinement run (a folder with history.json, predictions.npz, dark.pdb and "
             "species_<X>.pdb, as kinetic_refine.py writes it): its models, scheme, time constants, activations and the "
             "populations of every data set, and per data set the observed difference (light - its dark), the model's "
             "predicted difference and the residual, on the dark model's phases (TorchRef structure factors of "
             "dark.pdb; exact for a model without bulk solvent), weighted by TorchRef's inverse-variance weight or not.",
             {"path": ("string", "run folder (local, host:/path or a named remote)")})
    def kinetic_open_run(self, path):
        import posixpath

        rem = self.remotes.resolve(path)
        if rem:
            host, port, rpath = rem
            from .remote import spec as remote_spec
            folder = self.remotes.listdir(host, rpath, port)["path"].rstrip("/")
            def get(name, required=True):
                p = posixpath.normpath(posixpath.join(folder, name))
                try:
                    return self.remotes.fetch(remote_spec(host, p, port))
                except Exception:
                    if required:
                        raise ValueError(f"no {name} in {path}")
                    return None
            origin = remote_spec(host, folder, port)
        else:
            folder = os.path.abspath(self._path(path))
            def get(name, required=True):
                p = os.path.normpath(os.path.join(folder, name))
                if not os.path.exists(p):
                    if required:
                        raise ValueError(f"no {name} in {folder}")
                    return None
                return p
            origin = folder
        with open(get("history.json")) as fh:
            hist = json.load(fh)
        pred_path = get("predictions.npz")
        pred = np.load(pred_path)
        score_path = get("score.json", required=False)
        inputs_path = get("../data/inputs.json", required=False)
        species = list(hist.get("species") or [])
        last = (hist.get("history") or [{}])[-1]
        name = os.path.basename(str(origin).rstrip("/"))
        # models: dark and every species (only the dark shown)
        dark_local = get("dark.pdb")
        if self.kin["run"]:
            self.kinetic_close_run()
        before = self.active_mol if any(m.visible for m in self.molecules.values()) else None
        models = {"dark": self.load_model(dark_local, name=f"{name}: dark")["mol"]}
        if before is not None:              # a model is already shown: the run's models stay hidden, the active one stays
            self.set_molecule(models["dark"], visible=False)
        for sp in species:
            p = get(f"species_{sp}.pdb", required=False)
            if p:
                mid = self.load_model(p, name=f"{name}: species {sp}")["mol"]
                self.set_molecule(mid, visible=False)
                models[sp] = mid
        self.set_active_molecule(before if before is not None else models["dark"])
        # delays: a Kinetic data set of the same name, else the run's inputs.json (scan states), else the key's name
        delays = {}
        if inputs_path:
            with open(inputs_path) as fh:
                inp = json.load(fh)
            for st in inp.get("states", []):
                if st.get("delay_median_fs") is not None:
                    delays[st["state"]] = float(st["delay_median_fs"]) / 1000
        keys = [str(k) for k in pred["keys"]]
        groups = hist.get("groups") or {}
        exp_of = {k: e for e, ks in groups.items() for k in ks}
        dark_of = {k: ks[0] for e, ks in groups.items() for k in ks}
        score = {}
        if score_path:
            with open(score_path) as fh:
                score = (json.load(fh).get("sets") or {}).get("refined") or {}
        hkl = np.asarray(pred["hkl"], dtype=np.int32)
        st = gemmi.read_structure(dark_local)
        st.setup_entities()
        cell, sg = st.cell, st.find_spacegroup() or gemmi.SpaceGroup("P 1")
        d = 1 / np.sqrt(cell.calculate_1_d2_array(hkl))
        phases = model_phases(dark_local, list(self.cif_paths), hkl, float(d.min()))
        cache = os.path.join(self.workdir, ".moorlight", "kinetic", "run_" + _digest(pred_path)[:16])
        os.makedirs(cache, exist_ok=True)
        weight = "none" if self.kin["weight"] == "none" else "W_InVa"
        index = {k: i for i, k in enumerate(keys)}
        rows = []
        for k in keys:
            if k not in dark_of or dark_of[k] == k:
                continue                              # the darks themselves
            i, j = index[k], index[dark_of[k]]
            obs = pred["f_obs"][i] - pred["f_obs"][j]
            mod = pred["model"][i] - pred["model"][j]
            sig = np.sqrt(pred["sigma"][i] ** 2 + pred["sigma"][j] ** 2)
            ok = np.isfinite(obs) & np.isfinite(mod) & np.isfinite(sig) & (sig > 0)
            expl = {}
            for part in ("work", "free"):
                m = ok & pred[part][i] & pred[part][j] if part in pred.files else ok
                xo, xr, n = ((obs[m] / sig[m]) ** 2).sum(), (((obs[m] - mod[m]) / sig[m]) ** 2).sum(), int(m.sum())
                expl[part] = float((xo - xr) / (xo - n)) if xo > n else None
            out = os.path.join(cache, f"{k}.mtz")
            write_run_mtz(out, cell, sg, hkl[ok], obs[ok], mod[ok], pred["sigma"][i][ok], pred["sigma"][j][ok],
                          phases[ok], pred["f_obs"][j][ok])
            delay = next((dd["delay"] for dd in self.kin["datasets"].values() if dd["name"] == k), None)
            if delay is None:
                delay = delays.get(k, _pair_delay(k))
            if delay is None:
                delay = delay_from_name(k)
            sc = score.get(k) or {}
            rows.append({"key": k, "experiment": exp_of.get(k), "dark": dark_of[k], "delay": delay,
                         "fractions": [float(v) for v in pred["fractions"][i]], "explained": expl, "mtz": out,
                         "x2": (sc.get("work") or {}).get("X")})
        rows.sort(key=lambda q: (q["delay"] is None, q["delay"] or 0, q["key"]))
        self.kin["run"] = {"name": name, "path": origin, "species": species, "scheme": (hist.get("args") or {}).get("scheme"),
                           "tau_ps": last.get("tau_ps") or {}, "activation": last.get("activation") or {},
                           "round": last.get("label"), "models": models, "keys": rows, "index": 0,
                           "view": "observed", "weight": weight, "map": None}
        self.kinetic_run_show(index=0, show=False)
        self.say(f"kinetic run {name}: {', '.join(species)} ({self.kin['run']['scheme']}), "
                 + ", ".join(f"τ {k_} {fmt_delay(v)}" for k_, v in (last.get("tau_ps") or {}).items())
                 + f"; {len(rows)} data sets")
        return self._run_info()

    @command("Kinetic: show one data set of the open kinetic run: its observed difference, the model's predicted "
             "difference or the residual (observed - model), by index, step or nearest delay.",
             {"index": ("integer", "0-based, sorted by delay"), "step": ("integer", "+1 / -1"),
              "delay": ("string", "nearest to this delay"), "key": ("string", "data set name in the run"),
              "view": ("string", "observed, model or residual"),
              "show": ("boolean", "show the map (default true; false only prepares it)")}, view_only=True)
    def kinetic_run_show(self, index=None, step=None, delay=None, key=None, view=None, show=True):
        run = self.kin["run"]
        if not run:
            raise ValueError("no kinetic run open (kinetic_open_run)")
        rows = run["keys"]
        if not rows:
            raise ValueError("the run has no light data sets")
        i = run["index"]
        if key is not None:
            i = next((n for n, q in enumerate(rows) if q["key"] == key), None)
            if i is None:
                raise ValueError(f"no data set {key} in the run")
        elif index is not None:
            i = int(index)
        elif step is not None:
            i = (i + int(step)) % len(rows)
        elif delay is not None:
            t = parse_delay(delay)
            i = int(np.argmin([abs((q["delay"] if q["delay"] is not None else 1e30) - t) for q in rows]))
        i = min(max(i, 0), len(rows) - 1)
        if view is not None:
            if view not in ("observed", "model", "residual"):
                raise ValueError("view must be observed, model or residual")
            run["view"] = view
        run["index"] = i
        q = rows[i]
        with self.lock:
            x = self._run_map(i, bool(show))
            if show:
                self._show_only(x)             # one kinetic difference map at a time
            self._series_follow_run(q["key"])  # the series pointer follows (by data set name)
        self.push_maps()
        self.push_kinetic()
        return {"index": i, "of": len(rows), "key": q["key"], "delay": q["delay"], "view": run["view"], "map": x.id,
                "fractions": q["fractions"], "explained": q["explained"]}

    def _run_map(self, i, visible):
        """The run's map for data set i in the current view (replacing the previous one, keeping its radius)."""
        run = self.kin["run"]
        q = run["keys"][i]
        run["index"] = i
        col = {"observed": "dF_obs", "model": "dF_model", "residual": "dF_resid"}[run["view"]]
        w = "" if run["weight"] == "none" else "*W_InVa"
        mtz = gemmi.read_mtz_file(q["mtz"])
        label = f"{run['name']}: {run['view']} · {fmt_delay(q['delay'])} {q['key']}"
        x = XMap.from_mtz(mtz, col + w, "PHI", "diff", label, os.path.basename(q["mtz"]), self.sample_rate)
        x.path = q["mtz"]
        x.noise = _rms_estimate(mtz, "SIGdF" + w)
        x.sig = "SIGdF" + w
        x.dark_rms = _rms_estimate(mtz, "Fo_dark" + w) if "Fo_dark" in [c.label for c in mtz.columns] else None
        x.kin_run = True
        x.visible = bool(visible)
        with self.lock:
            old = self.maps.get(run["map"]) if run["map"] is not None else None
            if old is not None:
                x.radius = old.radius
                self._replace_map(old, x)
            self.maps[x.id] = x
            run["map"] = x.id
            self._set_level(x)
        return x

    def _series_follow_run(self, key):
        """The series pointer moves to the data set of the same name as the run's selection, in whichever group it is
        (that group becomes current; maps untouched)."""
        for g in self.kin["groups"].values():
            series = self._series(g)
            j = next((n for n, x in enumerate(series) if self.kin["datasets"][x.kin_ds]["name"] == key), None)
            if j is not None:
                g["index"] = j
                self.kin["group"] = g["id"]
                return

    def _run_follow(self, x):
        """The run's selection moves to the data set of the same name as series map x; its map switches to that data
        set and keeps being shown or hidden. True when the run's map changed."""
        run = self.kin["run"]
        if not run:
            return False
        name = self.kin["datasets"][x.kin_ds]["name"]
        j = next((n for n, q in enumerate(run["keys"]) if q["key"] == name), None)
        if j is None or (j == run["index"] and run["map"] in self.maps):
            return False
        old = self.maps.get(run["map"])
        self._run_map(j, bool(old and old.visible))
        return True

    @command("Kinetic: close the open kinetic run (its map; its models stay open).", {})
    def kinetic_close_run(self):
        run = self.kin["run"]
        if run and run["map"] in self.maps:
            self.close_map(run["map"])
        self.kin["run"] = None
        self.push_kinetic()
        return "ok"

    def _run_info(self):
        run = self.kin["run"]
        if not run:
            return None
        return {k: run[k] for k in ("name", "path", "species", "scheme", "tau_ps", "activation", "round", "models",
                                    "index", "view", "weight", "map")} | {
            "keys": [{k: q[k] for k in ("key", "experiment", "delay", "fractions", "explained")} | {
                "label": fmt_delay(q["delay"])} for q in run["keys"]]}

    def _run_trace(self, p, r, lo, hi):
        """Observed and model sphere means at p for every data set of the run, in noise SD of the observed map."""
        run = self.kin["run"]
        w = "" if run["weight"] == "none" else "*W_InVa"
        rows = []
        for q in run["keys"]:
            if q["delay"] is None or (lo is not None and q["delay"] < lo) or (hi is not None and q["delay"] > hi):
                continue
            mtz = gemmi.read_mtz_file(q["mtz"])
            noise = _rms_estimate(mtz, "SIGdF" + w)
            vals = {}
            for view, col in (("value", "dF_obs"), ("model", "dF_model")):
                xm = XMap.from_mtz(mtz, col + w, "PHI", "diff", view, "", self.sample_rate)
                vals[view] = sphere_mean(xm, p, r) / noise
            rows.append({"name": q["key"], "delay": q["delay"], "value": vals["value"], "model": vals["model"],
                         "error": sphere_noise(mtz, "SIGdF" + w, r) / noise, "experiment": q["experiment"],
                         "run_index": run["keys"].index(q)})
        return rows

    # ---------------------------------------------------------------- SVD
    def _svd_rows(self, source, lo, hi, experiment):
        """The maps an SVD takes: per map its MTZ, columns, delay and the dark it is against."""
        rows = []
        if source == "series":
            w = None if self.kin["weight"] == "none" else self.kin["weight"]
            for x in self._series():
                d = self.kin["datasets"][x.kin_ds]
                on = self.kin["kappa"]
                rows.append(dict(name=d["name"], delay=d["delay"], mtz=x.path, f="dF", w=w, sl="SIGFo_light",
                                 sd="SIGFo_dark", phi="PHDELWT", dark=f"reference of {self._group_of(d)['name']}",
                                 experiment=None,
                                 kl=(getattr(x, "kappa_l", None) or 1.0) if on else 1.0,
                                 kd=(getattr(x, "kappa_d", None) or 1.0) if on else 1.0))
        else:
            run = self.kin["run"]
            if not run:
                raise ValueError("no kinetic run open")
            w = None if run["weight"] == "none" else "W_InVa"
            f = {"run_observed": "dF_obs", "run_residual": "dF_resid"}[source]
            for q in run["keys"]:
                if experiment and q["experiment"] != experiment:
                    continue
                rows.append(dict(name=q["key"], delay=q["delay"], mtz=q["mtz"], f=f, w=w, sl="SIG_light", sd="SIG_dark",
                                 phi="PHI", dark=q["dark"], experiment=q["experiment"]))
        rows = [r for r in rows if not ((lo is not None or hi is not None) and r["delay"] is None)
                and not (lo is not None and r["delay"] < lo) and not (hi is not None and r["delay"] > hi)]
        if len(rows) < 2:
            raise ValueError(f"an SVD needs at least 2 maps; {len(rows)} in this selection")
        return rows

    @command("Kinetic: singular value decomposition of a set of difference maps: the delay series, or the open kinetic "
             "run's observed or residual differences. Each map is divided by its noise rms (from its sigmas), so the "
             "singular values compare with a noise reference: the same SVD of simulated noise (light and dark errors "
             "drawn from the maps' own sigmas, one dark error shared by all maps against the same dark). Whole cell (in "
             "reciprocal space, on the reflections every map has) or around atoms (grid values within radius Å). "
             "Gives singular values, the time course of every component (projection of each map) and component "
             "maps on request (kinetic_svd_map).",
             {"source": ("string", "series, run_observed or run_residual"),
              "atoms": ("array", "atom specs: only the density within radius Å of them (default: the whole cell)"),
              "radius": ("number", "Å around the atoms (default 2)"),
              "t_min": ("string", "only maps from this delay"), "t_max": ("string", "only maps up to this delay"),
              "experiment": ("string", "run sources: only this experiment (e.g. scan)"),
              "into": ("string", "analysis result to add this as a version of (a rerun)")})
    def kinetic_svd(self, source="series", atoms=None, radius=2.0, t_min=None, t_max=None, experiment=None, into=None):
        if source not in ("series", "run_observed", "run_residual"):
            raise ValueError("source must be series, run_observed or run_residual")
        rows = self._svd_rows(source, parse_delay(t_min), parse_delay(t_max), experiment)
        mtzs = [gemmi.read_mtz_file(r["mtz"]) for r in rows]
        keys = []
        for m in mtzs:
            h = np.asarray(m.make_miller_array(), dtype=np.int64)
            keys.append(((h[:, 0] + 512) * 1024 + h[:, 1] + 512) * 1024 + h[:, 2] + 512)
        common = keys[0]
        for k in keys[1:]:
            common = np.intersect1d(common, k)
        cols = {"f": [], "w": [], "sl": [], "sd": []}
        phi = None
        for r, m, k in zip(rows, mtzs, keys):
            order = np.argsort(k)
            idx = order[np.searchsorted(k, common, sorter=order)]
            col = lambda c: np.asarray(m.column_with_label(c), dtype=float)[idx]  # noqa: E731
            cols["f"].append(col(r["f"]))
            cols["w"].append(col(r["w"]) if r["w"] else np.ones(len(idx)))
            cols["sl"].append(col(r["sl"]) * np.sqrt(r.get("kl", 1.0)))       # sigmas times kappa (run data: 1)
            cols["sd"].append(col(r["sd"]) * np.sqrt(r.get("kd", 1.0)))
            if phi is None:
                phi = col(r["phi"])
                hkl = np.asarray(m.make_miller_array(), dtype=np.int32)[idx]
        F, W, SL, SD = (np.array(cols[c]) for c in ("f", "w", "sl", "sd"))
        ok = np.isfinite(F).all(0) & np.isfinite(W).all(0) & np.isfinite(SL).all(0) & np.isfinite(SD).all(0) & np.isfinite(phi)
        F, W, SL, SD, phi, hkl = F[:, ok], W[:, ok], SL[:, ok], SD[:, ok], phi[ok], hkl[ok]
        cell, sg = mtzs[0].cell, mtzs[0].spacegroup
        n_p1 = len(sg.operations()) * 2
        noise = np.sqrt(n_p1 * ((W * np.sqrt(SL ** 2 + SD ** 2)) ** 2).sum(1)) / cell.volume     # each map's noise rms
        A = F * W / noise[:, None]                                       # maps in noise units (reciprocal space)
        darks = sorted({r["dark"] for r in rows})
        dark_of = np.array([darks.index(r["dark"]) for r in rows])
        rng = np.random.default_rng(20261202)

        def noise_matrix():
            zd = rng.standard_normal((len(darks), A.shape[1]))
            zl = rng.standard_normal(A.shape)
            return (SL * zl - SD * zd[dark_of]) * W / noise[:, None]

        region = None
        if atoms:
            centres = np.array([np.asarray(self.point(a), float) for a in atoms])
            r = float(radius)
            step = 0.3
            g = np.arange(-r, r + 1e-9, step)
            offs = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
            offs = offs[(offs ** 2).sum(1) <= r * r]
            pts = np.unique(np.round((centres[:, None, :] + offs[None]).reshape(-1, 3) / step).astype(np.int64), axis=0) * step
            region = {"atoms": [str(a) for a in atoms], "radius": r, "points": int(len(pts))}

            def to_region(M):
                out = np.empty((M.shape[0], len(pts)))
                ph = np.exp(1j * np.deg2rad(phi))
                for j in range(M.shape[0]):
                    asu = gemmi.ComplexAsuData(cell, sg, hkl, (M[j] * ph).astype(np.complex64))
                    grid = asu.transform_f_phi_to_map(sample_rate=self.sample_rate)
                    out[j] = grid.interpolate_position_array(pts)
                return out
            X = to_region(A)
            Ns = [to_region(noise_matrix()) for _ in range(2)]
        else:
            X = A
            Ns = [noise_matrix() for _ in range(2)]
        U, S, Vt = np.linalg.svd(X, full_matrices=False)
        noise_s = np.mean([np.linalg.svd(N, compute_uv=False) for N in Ns], axis=0)
        for k in range(U.shape[1]):                  # sign: the largest projection of each component is positive
            if U[np.argmax(np.abs(U[:, k])), k] < 0:
                U[:, k] *= -1
        # the sigmas may be off by a common factor (e.g. merges whose errors are too small): the trailing half of the
        # singular values is taken as noise and scales the reference; components count against the scaled reference
        tail = slice(len(S) // 2, len(S))
        scale = float(np.median(S[tail] / noise_s[tail])) if len(S) >= 4 else 1.0
        ratio = S / (scale * noise_s)
        # above the noise: beyond the largest ratio the noise-like tail itself reaches (at least 5 %)
        threshold = max(1.05, float(ratio[tail].max())) if len(S) >= 4 else 1.05
        above = 0
        while above < len(S) and ratio[above] > threshold:
            above += 1
        K = min(len(S), 8)
        for old in [x for x in self.maps.values() if getattr(x, "kin_svd", None) is not None]:
            self._replace_map(old)         # component maps of an earlier SVD do not belong to this one
        self.push_maps()
        self._svd = {"U": U, "A": A, "W": W, "SL": SL, "SD": SD, "noise": noise, "dark_of": dark_of, "phi": phi,
                     "hkl": hkl, "cell": cell, "sg": sg}
        label = {"series": "delay series", "run_observed": f"run {self.kin['run']['name'] if self.kin['run'] else ''}: observed",
                 "run_residual": f"run {self.kin['run']['name'] if self.kin['run'] else ''}: residual"}[source]
        self.kin["svd"] = {
            "source": source, "label": label + (f" ({experiment})" if experiment else ""), "region": region,
            "n_maps": len(rows), "n_points": int(X.shape[1]), "names": [r["name"] for r in rows],
            "delays": [r["delay"] for r in rows], "experiments": [r["experiment"] for r in rows],
            "s": S.tolist(), "noise_s": noise_s.tolist(), "noise_scale": scale, "threshold": threshold, "above": above,
            "share": (S ** 2 / (S ** 2).sum()).tolist(),
            "courses": (U[:, :K] * S[:K]).T.tolist(), "maps": {}}
        self.push_kinetic()
        # the time courses join the analysis index (a rerun adds a version)
        args = {"source": source, "atoms": [str(a) for a in atoms] if atoms else None, "radius": radius,
                "t_min": t_min, "t_max": t_max, "experiment": experiment}
        tab_cols = ["delay_ps", "data_set"] + [f"C{k + 1}" for k in range(K)]
        tab_rows = [[r["delay"], r["name"]] + [float(U[j, k] * S[k]) for k in range(K)] for j, r in enumerate(rows)]
        tab_rows.sort(key=lambda r: (r[0] is None, r[0] or 0))
        shown = [f"C{k + 1}" for k in range(min(K, max(2, above)))]
        self._store("svd", f"SVD of {label}" + (f" ({experiment})" if experiment else "")
                    + (f", {region['points']} points around {len(region['atoms'])} atoms" if region else ", whole cell"),
                    tab_cols, tab_rows, {"delay_ps": "ps", **{c: "projection (noise units)" for c in tab_cols[2:]}},
                    {"x": "delay_ps", "y": shown, "err": {}, "curves": {}, "delay_axis": True, "ylabel": "projection",
                     "options": {"normalize": False, "errors": False, "fits": False, "xlog": None}},
                    {"singular_values": S.tolist(), "noise": (noise_s * scale).tolist(), "above_noise": above,
                     "noise_scale": scale, "text": f"{above} components above the noise; singular values "
                     + ", ".join(f"{v:.0f}" for v in S[:6])},
                    args, {"name": "kinetic_svd", "args": args}, into=into)
        self.say(f"kinetic SVD of {len(rows)} maps ({label}{', ' + str(region['points']) + ' points around ' + ', '.join(region['atoms']) if region else ', whole cell'}): "
                 f"{above} components above the noise; singular values {', '.join(f'{v:.0f}' for v in S[:5])} "
                 f"(noise from the sigmas {', '.join(f'{v:.0f}' for v in noise_s[:5])}, scaled by {scale:.2f} to the "
                 f"trailing half)")
        return self.kin["svd"]

    @command("Kinetic: the map of one SVD component (1 = the strongest): the maps combined with that component's "
             "weights over the whole cell, in noise units; its noise from the maps' sigmas (shared dark included), so "
             "it opens at 3 x its map rms and keeps its own level. Shown like any other map (other maps stay as they are).",
             {"component": ("integer", "1-based")})
    def kinetic_svd_map(self, component=1):
        sv = self._svd
        if sv is None or not self.kin["svd"]:
            raise ValueError("no SVD yet (kinetic_svd)")
        k = int(component) - 1
        if not 0 <= k < sv["U"].shape[1]:
            raise ValueError(f"component must be 1 to {sv['U'].shape[1]}")
        u = sv["U"][:, k]
        coef = u @ sv["A"]
        a = (u / sv["noise"])[:, None] * sv["W"]
        var = ((a * sv["SL"]) ** 2).sum(0)
        for dk in np.unique(sv["dark_of"]):
            m = sv["dark_of"] == dk
            var += ((a[m] * sv["SD"][m]).sum(0)) ** 2
        info = self.kin["svd"]
        cache = os.path.join(self.workdir, ".moorlight", "kinetic", "svd")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, f"svd_{info['source']}_c{k + 1}.mtz")
        mtz = gemmi.Mtz(with_base=True)
        mtz.spacegroup = sv["sg"]
        mtz.set_cell_for_all(sv["cell"])
        mtz.add_dataset("svd")
        for label, typ in (("C", "F"), ("SIGC", "Q"), ("PHI", "P")):
            mtz.add_column(label, typ)
        mtz.set_data(np.column_stack([sv["hkl"].astype(np.float32), coef, np.sqrt(var), sv["phi"]]).astype(np.float32))
        mtz.update_reso()
        mtz.write_to_file(path)
        mtz = gemmi.read_mtz_file(path)
        name = f"SVD C{k + 1} · {info['label']}" + (" · region" if info["region"] else "")
        x = XMap.from_mtz(mtz, "C", "PHI", "diff", name, os.path.basename(path), self.sample_rate)
        x.path = path
        x.noise = _rms_estimate(mtz, "SIGC")
        x.sig = "SIGC"
        x.kin_svd = k + 1
        with self.lock:
            x.visible = True
            x.level_sigma = 3.0                # modes open at 3 x their map rms, and keep their own level
            for old in [o for o in self.maps.values() if getattr(o, "kin_svd", None) == k + 1]:
                x.radius, x.level_sigma = old.radius, old.level_sigma
                self._replace_map(old, x)
            self.maps[x.id] = x
            info["maps"] = {str(c): xm.id for xm in self.maps.values() for c in [getattr(xm, "kin_svd", None)] if c}
        self.push_maps()
        self.push_kinetic()
        return {"map": x.id, "component": k + 1, "noise": x.noise, "rms": x.rms}

    # ---------------------------------------------------------------- manifests
    def _kinetic_from_manifest(self, k, R, errors):
        """The manifest's "kinetic" block: groups of data sets (each with its reference), phase model, options; compute
        (default true). groups may also be TorchRef's {name: [dark, light, ...]} (as in a kinetic run's history.json)."""
        ds = k.get("datasets") or []
        groups = k.get("groups") or []
        if isinstance(groups, dict):                       # TorchRef: {experiment: [dark, light, ...]}
            groups = [{"name": n, "datasets": list(v)} for n, v in groups.items()]
        member = {}                                        # data set name -> (group, is its reference)
        for ge in groups:
            for i, n in enumerate(ge.get("datasets") or []):
                member[n] = (ge["name"], i == 0)
        if ds:
            by_group = {}
            for e in ds:
                g = e.get("group") or member.get(e.get("name"), (None,))[0] or "series"
                by_group.setdefault(g, []).append(e)
            for gname, es in by_group.items():
                res = self.kinetic_add_data([R(e["path"]) for e in es], delays=[e.get("delay") for e in es],
                                            names=[e.get("name") for e in es], columns=k.get("columns"), group=gname)
                errors += [f"kinetic data set {m}" for m in res["errors"]]
            for e in ds:
                try:
                    d = self._ds(R(e["path"]))
                except ValueError:
                    continue
                if e.get("columns"):
                    d["columns"] = e["columns"].replace(",", "/")
                if e.get("use") is False:
                    d["use"] = False
                if e.get("kappa2") is not None:
                    d["kappa2"], d["kappa2_source"] = float(e["kappa2"]), "set"
                if e.get("reference") or member.get(d["name"], (None, False))[1]:
                    self._group_of(d)["reference"] = d["id"]
        if k.get("reference") is not None:                 # older sessions: one reference
            try:
                d = self._ds(R(k["reference"]) if "/" in str(k["reference"]) else k["reference"])
                self._group_of(d)["reference"] = d["id"]
            except ValueError as e:
                errors.append(f"kinetic reference: {e}")
        for ge in groups:                                  # current group and its use of a mixed model
            g = next((x for x in self.kin["groups"].values() if x["name"] == ge["name"]), None)
            if g is None:
                continue
            if ge.get("mixture"):
                try:
                    g["mixture"] = self._mixture(ge["mixture"])["id"]
                except ValueError as e:
                    errors.append(f"kinetic group {g['name']}: {e}")
            g["mix_phases"], g["mix_view"] = bool(ge.get("phases")), ge.get("view", "observed")
            if ge.get("current"):
                self.kin["group"] = g["id"]
        pm = k.get("phase_model")
        if pm is not None:
            m = next((m for m in self.molecules.values() if m.name == pm), None)
            if m is None:
                p = R(pm)
                m = next((m for m in self.molecules.values() if p in (m.path, self._origin(m.path))), None)
                if m is None:
                    m = self.molecules[self.load_model(p)["mol"]]
            self.kin["phase_model"] = m.id
        opts = {key: k[key] for key in ("weight", "d_min", "solvent", "level", "radius", "fit", "kappa", "scale")
                if key in k}
        if opts:
            self.kinetic_options(**opts)
        if k.get("run"):
            try:
                self.kinetic_open_run(R(k["run"]))
            except Exception as e:
                errors.append(f"kinetic run {k['run']}: {type(e).__name__}: {e}")
        if k.get("mixture"):                     # older sessions: one series' use of the mixed model
            mx = k["mixture"]
            if mx.get("dark") and mx.get("light"):          # ... and the mixed model itself
                self._mixtures_from_manifest([{**mx, "current": True}], errors)
            g = self._grp_or_none()
            if g is not None and self._mixc():
                g["mix_phases"], g["mix_view"] = bool(mx.get("phases")), mx.get("view", "observed")
        self.push_kinetic()
        ready = any(self._group_ref(g) and len(self._members(g)) > 1 for g in self.kin["groups"].values())
        if k.get("compute", True) and ready:
            if self.kin["phase_model"] is None and not self.molecules:
                errors.append("kinetic: no model for the phases; difference maps not computed")
            else:
                self.kinetic_difference_maps()

    def _kinetic_to_manifest(self, rel):
        k = self.kin
        if not k["datasets"] and not k["run"]:
            return None
        out = {"datasets": [], "weight": k["weight"], "solvent": k["solvent"], "level": k["level"], "kappa": k["kappa"],
               "scale": k["scale"],
               "radius": k["radius"], "fit": k["fit"]}
        if k["d_min"]:
            out["d_min"] = k["d_min"]
        for d in self._datasets():
            g = self._group_of(d)
            e = {"path": rel(d["path"]), "name": d["name"], "delay": d["delay"], "columns": d["columns"],
                 "group": g["name"]}
            if d["id"] == g["reference"]:
                e["reference"] = True
            if not d["use"]:
                e["use"] = False
            if d.get("kappa2_source") == "set":
                e["kappa2"] = d["kappa2"]
            out["datasets"].append(e)
        # groups as TorchRef's kinetic refinement lists them (reference first), with how each uses a mixed model
        out["groups"] = []
        for g in k["groups"].values():
            ref = self._group_ref(g)
            ge = {"name": g["name"], "datasets": ([ref["name"]] if ref else [])
                  + [d["name"] for d in self._members(g) if d is not ref]}
            if g["id"] == k["group"]:
                ge["current"] = True
            if g["mixture"] in self.mixtures:
                ge["mixture"] = self.mixtures[g["mixture"]]["name"]
            if g["mix_phases"] or g["mix_view"] != "observed":
                ge["phases"], ge["view"] = g["mix_phases"], g["mix_view"]
            out["groups"].append(ge)
        if k["phase_model"] in self.molecules:
            out["phase_model"] = self.molecules[k["phase_model"]].name
        if k["run"]:
            out["run"] = rel(k["run"]["path"])
        return out
