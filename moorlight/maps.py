"""Map handling: MTZ column detection, FFT maps, local contour meshes, peak search."""
from __future__ import annotations

import itertools
import os
import struct
import json

import gemmi
import numpy as np

# (F, PHI, kind, label). kind "2fofc" = sigma map contoured at +level,
# kind "diff" = contoured at +level (green) and -level (red).
# Order matters: first match of each kind is shown by default.
PRESETS = [
    # TorchRef / phenix / refmac single-dataset refinement
    ("FWT", "PHWT", "2fofc", "2mFo-DFc"),
    ("2FOFCWT", "PH2FOFCWT", "2fofc", "2mFo-DFc"),
    ("DELFWT", "PHDELWT", "diff", "mFo-DFc"),
    ("FOFCWT", "PHFOFCWT", "diff", "mFo-DFc"),
    ("2FOFCWT_no_fill", "PH2FOFCWT_no_fill", "2fofc", "2mFo-DFc (no fill)"),
    ("2FOFCWT_fill", "PH2FOFCWT_fill", "2fofc", "2mFo-DFc (filled)"),
    ("FWT_no_fill", "PHWT_no_fill", "2fofc", "2mFo-DFc (no fill)"),
    ("F-model", "PHIF-model", "2fofc", "Fmodel"),
    ("FC", "PHIC", "2fofc", "Fc"),
    # TorchRef difference refinement (difference_data.mtz)
    ("WDF", "PHIC_dark", "diff", "WDF (weighted Fo-Fo, dark phases)"),
    ("DF", "PHIC_dark", "diff", "DF (Fo-Fo, dark phases)"),
    ("DFc", "PHIC_dark", "diff", "DFc (Fc-Fc, dark phases)"),
    ("mDFop-DFc", "PHIC_diff", "diff", "mDFo-DFc residual"),
    ("2mDFop-DFc", "PHIC_diff", "diff", "2mDFo-DFc"),
    ("2Fextc-Fc", "PHIC_light", "2fofc", "2Fext-Fc (c)"),
    ("Fextc-Fc", "PHIC_light", "diff", "Fext-Fc (c)"),
    ("2Fextp-Fc", "PHIC_light", "2fofc", "2Fext-Fc (p)"),
    ("Fextp-Fc", "PHIC_light", "diff", "Fext-Fc (p)"),
    ("2Fextb-Fc", "PHIC_light", "2fofc", "2Fext-Fc (b)"),
    ("Fextb-Fc", "PHIC_light", "diff", "Fext-Fc (b)"),
    ("F-model", "PH-model", "2fofc", "Fmodel"),
    ("Fc_dark", "PHIC_dark", "2fofc", "Fc dark"),
    ("Fc_light", "PHIC_light", "2fofc", "Fc light"),
    # phenix.fobs_minus_fobs_map, phenix.polder
    ("FoFo", "PHFc", "diff", "Fo-Fo"),
    ("mFo-DFc_polder", "PHImFo-DFc_polder", "diff", "polder mFo-DFc"),
    ("mFo-DFc_bias_omit", "PHImFo-DFc_bias_omit", "diff", "bias-omit mFo-DFc"),
    ("mFo-DFc_omit", "PHImFo-DFc_omit", "diff", "omit mFo-DFc"),
]

# TorchRef difference refinement, current layout (difference_data.mtz with dF, PHDELWT and FEXT): dF on the dark
# phases PHDELWT, weighted by W_Q or W_InVa ("F*W" = amplitudes F times weight column W), and FWT/PHWT there is
# the extrapolated light map, not 2mFo-DFc. Matched before PRESETS when the file has this layout.
TORCHREF_DIFFERENCE = [
    ("dF*W_Q", "PHDELWT", "diff", "light - dark (q-weighted)"),
    ("dF*W_InVa", "PHDELWT", "diff", "light - dark (W_InVa)"),
    ("dF", "PHDELWT", "diff", "light - dark (unweighted)"),
    ("FWT", "PHWT", "2fofc", "extrapolated light (2Fext-Fc)"),
    ("FC", "PHIC", "2fofc", "Fc (dark + light model)"),
]

DEFAULT_LEVEL = {"2fofc": 1.5, "diff": 3.0}
COLORS = {"2fofc": "#3d7fff", "diff": "#00e000"}
# Shown by default when present (one 2fofc-like and one diff-like, or the WDF map).
DEFAULT_VISIBLE = {"FWT", "2FOFCWT", "DELFWT", "FOFCWT", "WDF", "dF*W_Q", "FoFo", "mFo-DFc_polder"}


def split_weight(f):
    """'F*W' -> ('F', 'W'): amplitudes F weighted by column W. 'F' -> ('F', None)."""
    col, _, w = f.partition("*")
    return col.strip(), w.strip() or None


def weighted_f_phi(mtz, f, phi):
    """gemmi ComplexAsuData of F*W (see split_weight) with phases phi; reflections missing a value are left out."""
    col, w = split_weight(f)
    amp = np.array(mtz.column_with_label(col), dtype=float)
    if w:
        amp = amp * np.array(mtz.column_with_label(w), dtype=float)
    ph = np.deg2rad(np.array(mtz.column_with_label(phi), dtype=float))
    ok = np.isfinite(amp) & np.isfinite(ph)
    hkl = np.array(mtz.make_miller_array(), dtype=np.int32)[ok]
    return gemmi.ComplexAsuData(mtz.cell, mtz.spacegroup, hkl, (amp * np.exp(1j * ph))[ok].astype(np.complex64))


def map_from_mtz(mtz, f, phi, sample_rate=3.0, d_min=None):
    """FFT map of columns f (may be weighted, 'F*W') and phi; d_min leaves out reflections beyond it."""
    if not d_min and not split_weight(f)[1]:
        return mtz.transform_f_phi_to_map(f, phi, sample_rate=sample_rate)
    a = weighted_f_phi(mtz, f, phi) if split_weight(f)[1] else mtz.get_f_phi(f, phi)
    if d_min:
        a.value_array[a.make_d_array() < d_min] = 0
    return a.transform_f_phi_to_map(sample_rate=sample_rate)


# Blur / sharpen limits (Å^2). Blurring is capped at a B no map needs; sharpening also so that no term is amplified
# more than SHARPEN_MAX_GAIN (at the data's resolution limit), which keeps float32 maps far from overflow.
B_MIN, B_MAX = -300.0, 1000.0
SHARPEN_MAX_GAIN = 1e6


def _fphi_s2(grid):
    """Fourier coefficients of a map (half-l grid) and 1/d^2 for each of them."""
    fphi = gemmi.transform_map_to_f_phi(grid, half_l=True)
    arr = np.array(fphi, copy=False)
    nu, nv, nw = arr.shape
    h = np.fft.fftfreq(nu, 1 / nu)[:, None, None]
    k = np.fft.fftfreq(nv, 1 / nv)[None, :, None]
    l = np.arange(nw)[None, None, :]                        # half_l: l = 0 .. nw-1 only
    fr = np.array(grid.unit_cell.frac.mat.tolist())          # s (Å^-1, Cartesian) = h_row @ frac
    s2 = sum((h * fr[0, j] + k * fr[1, j] + l * fr[2, j]) ** 2 for j in range(3))
    return fphi, arr, s2


def _data_s2_max(arr, s2):
    """1/d_min^2 of the data in a map: beyond it the coefficients are only FFT round-off (|F| < 1e-4 of the peak)."""
    mag = np.abs(arr)
    sig = mag > 1e-4 * mag.max()
    return float(s2[sig].max()) if sig.any() else 0.0


def b_limits(d_min):
    """(lowest, highest) B for a map whose data reach d_min Å (None: unknown, only the fixed caps)."""
    lo = B_MIN
    if d_min:
        lo = max(B_MIN, -4.0 * np.log(SHARPEN_MAX_GAIN) * d_min ** 2)
    return round(float(lo), 1), B_MAX


def blur_grid(grid, b, d_min=None):
    """The map with its Fourier coefficients multiplied by exp(-B s^2 / 4), s = 1/d: B > 0 blurs, B < 0 sharpens.
    Works from the map itself (forward and back FFT), so it needs no MTZ. When sharpening, terms beyond d_min (the
    data's resolution, if known; else where the coefficients end) are left out instead of amplified."""
    fphi, arr, s2 = _fphi_s2(grid)
    if b < 0:
        # never amplify beyond the data: past their resolution the coefficients are only FFT round-off, and
        # exp(|B| s^2 / 4) would blow it up
        s2_max = 1.0 / d_min ** 2 if d_min else _data_s2_max(arr, s2)
        factor = np.where(s2 <= s2_max * 1.0001, np.exp(np.minimum(-float(b) / 4.0 * s2, 80.0)), 0.0)
    else:
        factor = np.exp(-float(b) / 4.0 * s2)
    arr *= factor.astype(arr.dtype)
    out = gemmi.transform_f_phi_grid_to_map(fphi)
    out.spacegroup = grid.spacegroup
    return out


def detect_columns(mtz: gemmi.Mtz):
    """Return list of (f, phi, kind, label) found in the MTZ, plus unpaired F/P columns."""
    labels = {c.label: c.type for c in mtz.columns}
    found = []
    used = set()
    presets = PRESETS
    if {"dF", "PHDELWT", "FEXT"} <= labels.keys():
        presets = TORCHREF_DIFFERENCE + PRESETS
    for f, phi, kind, label in presets:
        if f not in used and all(c in labels for c in split_weight(f) + (phi,) if c):
            found.append((f, phi, kind, label))
            used.add(f)
    # Generic fallback: any F column followed directly by a P column (cad-style pairs)
    cols = list(mtz.columns)
    for a, b in zip(cols, cols[1:]):
        if a.type == "F" and b.type == "P" and a.label not in used:
            kind, name = guess_kind(a.label), f"{a.label}/{b.label}"
            up = a.label.upper()
            for key, nice in (("BIAS_OMIT", "bias-omit"), ("POLDER", "polder"), ("OMIT", "omit")):
                if key in up:
                    name = f"{nice} {a.label}"
                    break
            found.append((a.label, b.label, kind, name))
            used.add(a.label)
    return found


def guess_kind(f_label):
    """'diff' for difference-map amplitudes (DELFWT, FOFCWT, mFo-DFc*, FoFo, DF...), else '2fofc'."""
    up = f_label.upper()
    if up.startswith("2"):
        return "2fofc"
    return "diff" if ("DEL" in up or up.startswith(("FOFC", "FOFO", "FO-FO", "DF", "WDF")) or "MFO-DFC" in up
                      or "POLDER" in up or "OMIT" in up) else "2fofc"


def is_density_label(f):
    """Amplitude labels known to be density (not difference) map coefficients."""
    up = f.upper()
    return up.startswith(("2", "FWT", "FEXT", "F-MODEL", "FMODEL")) or \
        up in ("F", "FO", "FP", "FOBS", "FC", "FCALC", "FC_ALL", "FWT_FILL")


def label_tells_kind(f):
    """True if the column label says what kind of map it is (else the values have to)."""
    return guess_kind(f) == "diff" or is_density_label(f)


def kind_from_values(arr):
    """'diff' or '2fofc' from map values: density maps have almost nothing below mean - 2.5 rms (< 0.004 % of the
    grid in 2mFo-DFc maps), difference maps have noise there (0.4-1.4 %)."""
    v = np.asarray(arr).ravel()
    v = v[:: max(1, v.size // 1_000_000)].astype(np.float64)
    return "2fofc" if np.mean(v < v.mean() - 2.5 * v.std()) < 0.001 else "diff"


def check_columns(mtz, f, phi):
    """Raise a readable error unless f is an amplitude-like and phi a phase column of the MTZ."""
    cols = {c.label: c.type for c in mtz.columns}
    missing = [c for c in split_weight(f) + (phi,) if c and c not in cols]
    if missing:
        raise ValueError(f"column(s) {missing} not in the MTZ; available: {list(cols)} "
                         "(note: MTZ labels cannot contain spaces)")
    if cols[phi] != "P":
        raise ValueError(f"column {phi} has type {cols[phi]}, expected a phase (P)")


class XMap:
    _ids = itertools.count(1)

    def __init__(self, name, grid: gemmi.FloatGrid | None, kind="2fofc", source="", f=None, phi=None,
                 compute=None, rms=None):
        """grid=None with compute=callable makes the map lazy: the FFT runs when first needed."""
        self.id = next(self._ids)
        self.name = name
        self._grid = None
        self._compute = compute
        self.kind = kind
        self.source = source
        self.f, self.phi = f, phi
        self.mean, self.rms = 0.0, rms or 1.0
        self.max_sigma = None      # largest |value - mean| / rms in the cell (known once the map is computed)
        self.kind_open = False     # kind only guessed from an unknown label: decided from the values when computed
        if grid is not None:
            self.grid = grid
        self.level_sigma = DEFAULT_LEVEL[kind]
        self.visible = False
        self.color = COLORS[kind]
        self.resolution = 2.0  # d_min of the map coefficients (set from the MTZ)
        self.d_min = None      # user resolution cut-off (None: all data)
        self.radius = 10.0  # contour box half-width in Å (Coot's "map radius")
        self.style = "mesh"
        self.b_blur = 0.0      # B (Å^2) applied to the map: > 0 blurred, < 0 sharpened, 0 as read
        self._base = None      # the values as read while a B is applied
        self._d_est = None     # CCP4 maps: data resolution read off the coefficients (for the sharpening limit)
        self.series = False    # a map of the Kinetic tab's delay series (kinetic.py)
        self.noise = None      # noise rms in map units (difference maps of the Kinetic tab), for levels in noise SD
        self.dark_rms = None   # rms of the dark density through the same weight (Kinetic tab), for levels relative to it

    @property
    def grid(self) -> gemmi.FloatGrid:
        if self._grid is None:
            self.grid = self._compute()
            self._compute = None
        return self._grid

    @grid.setter
    def grid(self, g):
        self._grid = g
        arr = np.array(g, copy=False)
        self.mean = float(arr.mean())
        self.rms = float(arr.std())
        self.max_sigma = float(max(arr.max() - self.mean, self.mean - arr.min()) / self.rms) if self.rms else None
        if self.kind_open:
            self.kind_open = False
            kind = kind_from_values(arr)
            if kind != self.kind:
                self.kind, self.level_sigma, self.color = kind, DEFAULT_LEVEL[kind], COLORS[kind]

    @property
    def computed(self):
        return self._grid is not None

    @classmethod
    def from_mtz(cls, mtz, f, phi, kind, label, source, sample_rate=3.0, lazy=False, d_min=None):
        """d_min: leave out reflections beyond this resolution (to compare data sets at matched resolution)."""
        compute = lambda: map_from_mtz(mtz, f, phi, sample_rate, d_min)
        # map rms without the FFT (Parseval): sqrt(sum |F|^2 over P1 / V^2), good enough for display
        x = cls(label, None if lazy else compute(), kind, source, f, phi, compute=compute if lazy else None,
                rms=_rms_estimate(mtz, f, d_min) if lazy else None)
        x.resolution = max(float(mtz.resolution_high()), d_min or 0)
        x.d_min = d_min
        return x

    def data_d_min(self, estimate=True):
        """Resolution of the data behind the map: an MTZ map's own; for a CCP4 map read off its coefficients (once;
        None if not estimated yet and estimate=False)."""
        if self.f:
            return self.resolution
        if self._d_est is None and estimate:
            _, arr, s2 = _fphi_s2(self._base if self._base is not None else self.grid)
            s2_max = _data_s2_max(arr, s2)
            self._d_est = 1.0 / np.sqrt(s2_max) if s2_max > 0 else 0.0
        return self._d_est or None

    def b_limits(self, estimate=True):
        return b_limits(self.data_d_min(estimate))

    def blur(self, b):
        """Apply B (Å^2) to the map as read: > 0 blurs, < 0 sharpens, 0 restores it. Levels stay in sigma.
        B outside b_limits() is clamped to them; returns the B applied. A result that is not finite (or empty) is
        not kept."""
        lo, hi = self.b_limits()
        b = round(min(max(float(b), lo), hi), 2)
        if self._base is None:
            self._base = self.grid                # the values as read
        if b == 0:
            self.grid, self._base, self.b_blur = self._base, None, 0.0
            return 0.0
        g = blur_grid(self._base, b, self.data_d_min())
        a = np.array(g, copy=False)
        if not np.isfinite(a).all() or float(a.std()) <= 0:
            raise ValueError(f"B = {b:+g} Å² gives no usable map here; the map is unchanged")
        self.b_blur = b
        self.grid = g
        return b

    def set_base(self, grid):
        """New values as read (e.g. reloaded): the current B is applied to them."""
        self._base = None
        self.grid = grid
        if self.b_blur:
            self.blur(self.b_blur)

    def info(self):
        return {
            "id": self.id, "name": self.name, "kind": self.kind, "source": self.source,
            "f": self.f, "phi": self.phi, "rms": self.rms, "mean": self.mean, "level_sigma": self.level_sigma,
            "level_abs": self.level_sigma * self.rms, "visible": self.visible,
            "color": self.color, "radius": self.radius, "resolution": round(self.resolution, 2), "d_min": self.d_min,
            "max_sigma": None if self.max_sigma is None else round(self.max_sigma, 2),
            "b_blur": self.b_blur,
            "b_limits": list(self.b_limits(estimate=False)),
            "series": self.series, "noise": self.noise, "dark_rms": self.dark_rms,
            "kin": "series" if getattr(self, "kin_ds", None) is not None else "run" if getattr(self, "kin_run", False)
                   else "svd" if getattr(self, "kin_svd", None) is not None else None,
        }

    def spacing(self):
        uc = self.grid.unit_cell
        return min(uc.a / self.grid.nu, uc.b / self.grid.nv, uc.c / self.grid.nw)

    def box(self, center, radius):
        """Resample the map on an orthogonal cube around center. Returns (arr, origin, step)."""
        step = self.spacing()
        n = int(np.ceil(2 * radius / step)) + 1
        origin = np.asarray(center, dtype=float) - radius
        arr = np.zeros((n, n, n), dtype=np.float32)
        tr = gemmi.Transform()
        tr.mat.fromlist([[step, 0, 0], [0, step, 0], [0, 0, step]])
        tr.vec.fromlist(origin.tolist())
        self.grid.interpolate_values(arr, tr)
        return arr, origin, step

    def sigma_box(self, center, radius, max_n=96):
        """Values in sigma ((v - mean) / rms) on an orthogonal cube around center, at the map's grid spacing (coarser
        if the cube would have more than max_n points a side). Returns (arr float32 [i, j, k], origin, step);
        position of [i, j, k] = origin + step * (i, j, k)."""
        step = max(self.spacing(), 2 * radius / (max_n - 1))
        n = int(np.ceil(2 * radius / step)) + 1
        origin = np.asarray(center, dtype=float) - radius
        arr = np.zeros((n, n, n), dtype=np.float32)
        tr = gemmi.Transform()
        tr.mat.fromlist([[step, 0, 0], [0, step, 0], [0, 0, step]])
        tr.vec.fromlist(origin.tolist())
        self.grid.interpolate_values(arr, tr)
        arr -= self.mean
        arr /= self.rms
        return arr, origin, step

    def surfaces(self, center, radius, levels, carve_xyz=None, carve=None, step=0.33):
        """Smooth closed contour surfaces for figures: tricubic resampling at `step` Å, marching cubes at each level
        (sigma; difference maps at + and -). carve: keep only triangles whose corners all lie within `carve` Å of
        carve_xyz. Returns list of (sign, level, verts f32 (n,3), normals f32 (n,3), faces u32 (m,3))."""
        from skimage.measure import marching_cubes

        step = max(float(step), 2 * radius / 200)
        n = int(np.ceil(2 * radius / step)) + 1
        origin = np.asarray(center, dtype=float) - radius
        arr = np.zeros((n, n, n), dtype=np.float32)
        tr = gemmi.Transform()
        tr.mat.fromlist([[step, 0, 0], [0, step, 0], [0, 0, step]])
        tr.vec.fromlist(origin.tolist())
        self.grid.interpolate_values(arr, tr, order=3)
        arr = (arr - self.mean) / self.rms
        tree = None
        if carve and carve_xyz is not None and len(carve_xyz):
            from scipy.spatial import cKDTree
            tree = cKDTree(np.asarray(carve_xyz, dtype=float))
        out = []
        for sign in ([1, -1] if self.kind == "diff" else [1]):
            a = arr if sign > 0 else -arr
            for lev in levels:
                if a.max() < lev:
                    continue
                verts, faces, normals, _ = marching_cubes(a, float(lev), allow_degenerate=False)
                verts = verts * step + origin
                if tree is not None:
                    d, _ = tree.query(verts, distance_upper_bound=float(carve))
                    keep = np.isfinite(d)
                    faces = faces[keep[faces].all(1)]
                    used = np.unique(faces)
                    remap = np.full(len(verts), -1, np.int64)
                    remap[used] = np.arange(len(used))
                    verts, normals, faces = verts[used], normals[used], remap[faces]
                out.append((sign, float(lev), verts.astype(np.float32), (-normals).astype(np.float32),
                            faces.astype(np.uint32)))
        return out

    def value_at(self, xyz):
        return self.grid.interpolate_value(gemmi.Position(*xyz))

    def mesh(self, center, radius=None, level_sigma=None):
        """Chicken-wire contour(s) around center (see chicken_wire). Returns list of (sign, verts f32, edges u32)."""
        radius = radius or self.radius
        level_sigma = self.level_sigma if level_sigma is None else level_sigma
        arr, origin, step = self.box(center, radius)
        out = []
        signs = [1, -1] if self.kind == "diff" else [1]
        for sign in signs:
            level = self.mean + sign * level_sigma * self.rms
            a = arr if sign > 0 else -arr
            lev = level if sign > 0 else -level
            if a.max() < lev or a.min() > lev:
                out.append((sign, np.zeros((0, 3), np.float32), np.zeros((0,), np.uint32)))
                continue
            verts, e = chicken_wire(a, lev)
            out.append((sign, (verts * step + origin).astype(np.float32), e))
        return out

    def peaks(self, sigma=3.0, negative=False):
        """Local maxima above sigma (whole cell). Returns list of (xyz, height_sigma)."""
        from scipy.ndimage import maximum_filter

        arr = np.array(self.grid, copy=False)
        a = -arr if negative else arr
        thr = self.mean * (-1 if negative else 1) + sigma * self.rms
        mx = maximum_filter(a, size=3, mode="wrap")
        idx = np.argwhere((a == mx) & (a > thr))
        uc = self.grid.unit_cell
        res = []
        for u, v, w in idx:
            frac = gemmi.Fractional(u / self.grid.nu, v / self.grid.nv, w / self.grid.nw)
            pos = uc.orthogonalize(frac)
            res.append(((pos.x, pos.y, pos.z), float((a[u, v, w] - self.mean * (-1 if negative else 1)) / self.rms)))
        res.sort(key=lambda p: -p[1])
        return res


_CONTOUR_DEVICE = None


def contour_device():
    """Device for chicken-wire contouring: MOORLIGHT_CONTOUR_DEVICE (cpu / mps / cuda), else CUDA if there is one, else
    the CPU (torch, multi-threaded). Metal is not the default: for one map box the CPU is as fast once the copies to and
    from the GPU are counted (see chicken_wire)."""
    global _CONTOUR_DEVICE
    if _CONTOUR_DEVICE is None:
        import torch
        pref = os.environ.get("MOORLIGHT_CONTOUR_DEVICE", "auto").lower()
        if pref == "auto":
            pref = "cuda" if torch.cuda.is_available() else "cpu"
        _CONTOUR_DEVICE = torch.device(pref)
    return _CONTOUR_DEVICE


def chicken_wire(arr, level, device=None):
    """Coot's chicken wire: the contour lines of arr at `level` on the grid planes in all three orientations
    (marching squares on every grid face).

    The vertices are where the map crosses the level along grid edges (linear interpolation), the same points marching
    cubes puts its vertices on; the lines are the triangle edges that lie on grid faces, without the diagonals inside
    the cubes. Each vertex is numbered from its grid edge, so no sorting or de-duplication is needed and everything is
    elementwise tensor work (torch: multi-threaded on the CPU, or on a GPU). Ambiguous faces (all four edges crossed)
    are split by the asymptotic decider, as in marching cubes (Lewiner).

    Returns (verts float32 (n, 3) in grid units [i, j, k], edges uint32 (2m,) vertex index pairs)."""
    import torch

    dev = device or contour_device()
    v = torch.as_tensor(np.ascontiguousarray(arr, dtype=np.float32)).to(dev) - float(level)   # crossing at 0
    shape = v.shape
    stride = (shape[1] * shape[2], shape[2], 1)
    vf = v.reshape(-1)
    above = v > 0
    xf, ids, verts, off = [], [], [], 0
    for a in range(3):
        # x[p]: the grid edge from voxel p along axis a is crossed (False on the last layer, where there is no edge)
        x = torch.zeros_like(above)
        lo = [slice(None)] * 3
        hi = [slice(None)] * 3
        lo[a], hi[a] = slice(0, -1), slice(1, None)
        x[tuple(lo)] = above[tuple(lo)] != above[tuple(hi)]
        x = x.reshape(-1)
        q = torch.nonzero(x).squeeze(1)                  # flat index of each crossed edge's first voxel
        v0, v1 = vf[q], vf[q + stride[a]]
        p = torch.stack([q // stride[0], (q // stride[1]) % shape[1], q % shape[2]], 1).to(torch.float32)
        p[:, a] += v0 / (v0 - v1)
        xf.append(x)
        ids.append(torch.cumsum(x.to(torch.int32), 0) + (off - 1))   # vertex number of the edge starting at p
        verts.append(p)
        off += len(q)
    segs = []
    for a, b in ((0, 1), (0, 2), (1, 2)):                # faces spanned by axes a and b, at voxel p
        xa3, xb3 = xf[a].reshape(shape), xf[b].reshape(shape)

        def view(t, da, db):
            s = [slice(None)] * 3
            s[a] = slice(da, shape[a] - 1 + da)
            s[b] = slice(db, shape[b] - 1 + db)
            return t[tuple(s)]
        # face edges: E0 = a-edge at p, E1 = b-edge at p+e_a, E2 = a-edge at p+e_b, E3 = b-edge at p
        cut = view(xa3, 0, 0) | view(xb3, 1, 0) | view(xa3, 0, 1) | view(xb3, 0, 0)
        c = torch.nonzero(cut)                           # faces the contour passes through
        if not len(c):
            continue
        q = c[:, 0] * stride[0] + c[:, 1] * stride[1] + c[:, 2] * stride[2]
        sa, sb = stride[a], stride[b]
        qe = (q, q + sa, q + sb, q)
        f = [xf[a][qe[0]], xf[b][qe[1]], xf[a][qe[2]], xf[b][qe[3]]]
        e = [ids[a][qe[0]], ids[b][qe[1]], ids[a][qe[2]], ids[b][qe[3]]]
        n = f[0].to(torch.int8) + f[1] + f[2] + f[3]
        two = n == 2                                     # one line between the two crossed edges
        first = torch.where(f[0], e[0], torch.where(f[1], e[1], e[2]))
        second = torch.where(f[3], e[3], torch.where(f[2], e[2], e[1]))
        segs.append(torch.stack([first[two], second[two]], 1))
        four = n == 4
        if bool(four.any()):                             # saddle: which diagonal pair of corners is joined
            q4 = q[four]
            c00, c10, c01, c11 = vf[q4], vf[q4 + sa], vf[q4 + sb], vf[q4 + sa + sb]
            den = c00 + c11 - c10 - c01
            safe = torch.where(den != 0, den, torch.ones_like(den))
            saddle = torch.where(den != 0, (c00 * c11 - c10 * c01) / safe, (c00 + c11 + c10 + c01) / 4)
            join00 = (saddle > 0) == (c00 > 0)           # c00 and c11 connected: cut off corners c10 and c01
            e4 = [t[four] for t in e]
            segs.append(torch.stack([e4[0], torch.where(join00, e4[1], e4[3])], 1))
            segs.append(torch.stack([torch.where(join00, e4[2], e4[1]), torch.where(join00, e4[3], e4[2])], 1))
    verts_t = torch.cat(verts) if verts else torch.zeros((0, 3))
    segs_t = torch.cat(segs) if segs else torch.zeros((0, 2), dtype=torch.int32)
    return verts_t.cpu().numpy(), segs_t.cpu().numpy().astype(np.uint32).ravel()


def _rms_estimate(mtz, f, d_min=None):
    """Real-space rms of a map from its amplitudes (Parseval, F000 excluded)."""
    c, w = split_weight(f)
    col = np.array(mtz.column_with_label(c), dtype=float)
    if w:
        col = col * np.array(mtz.column_with_label(w), dtype=float)
    if d_min:
        col = col[np.array(mtz.make_d_array()) >= d_min]
    col = col[np.isfinite(col)]
    hkl = np.array(mtz.make_miller_array())
    ops = mtz.spacegroup.operations()
    # multiplicity: each ASU reflection stands for |G|/|stabiliser| P1 reflections, x2 for Friedel mates
    n_p1 = len(ops) * 2
    return float(np.sqrt(n_p1 * (col ** 2).sum()) / mtz.cell.volume) if len(col) else 1.0


def morph_mesh(maps, weights, center, radius):
    """Chicken-wire contours of a weighted sum of difference maps around center: the density sum_k w_k (map_k - mean_k),
    contoured at sum_k w_k L_k with L = level_sigma x rms of each map (both signs). Two maps with weights (1 - t, t)
    blend linearly between them; four with Catmull-Rom weights give a cubic path through neighbouring maps. All maps are
    sampled on one cube at the finest of their spacings."""
    step = min(x.spacing() for x in maps)
    n = int(np.ceil(2 * radius / step)) + 1
    origin = np.asarray(center, dtype=float) - radius
    tr = gemmi.Transform()
    tr.mat.fromlist([[step, 0, 0], [0, step, 0], [0, 0, step]])
    tr.vec.fromlist(origin.tolist())
    arr = np.zeros((n, n, n), dtype=np.float32)
    tmp = np.zeros((n, n, n), dtype=np.float32)
    level = 0.0
    for x, w in zip(maps, weights):
        if w == 0:
            continue
        x.grid.interpolate_values(tmp, tr)
        arr += np.float32(w) * (tmp - np.float32(x.mean))
        level += w * x.level_sigma * x.rms
    level = abs(level) or 1e-12
    out = []
    for sign in (1, -1):
        av = arr if sign > 0 else -arr
        if av.max() < level:
            out.append((sign, np.zeros((0, 3), np.float32), np.zeros((0,), np.uint32)))
            continue
        verts, e = chicken_wire(av, level)
        out.append((sign, (verts * step + origin).astype(np.float32), e))
    return out, level


def pack_meshes(header: dict, meshes):
    """Binary payload: u32 header length, JSON header, then f32 vertices / u32 edges per mesh."""
    parts = []
    header = dict(header)
    header["meshes"] = []
    for sign, verts, edges in meshes:
        header["meshes"].append({"sign": sign, "nverts": int(len(verts)), "nedges": int(len(edges))})
        parts.append(np.ascontiguousarray(verts, np.float32).tobytes())
        parts.append(np.ascontiguousarray(edges, np.uint32).tobytes())
    hj = json.dumps(header).encode()
    pad = (-len(hj)) % 4
    hj += b" " * pad
    return struct.pack("<I", len(hj)) + hj + b"".join(parts)


class SymMapper:
    """Bring arbitrary positions to the symmetry/lattice image closest to a model."""

    def __init__(self, st: gemmi.Structure, xyz: np.ndarray, mask=None):
        from scipy.spatial import cKDTree

        self.cell = st.cell
        sg = st.find_spacegroup() or gemmi.SpaceGroup("P 1")
        self.ops = list(sg.operations())
        self.idx = np.arange(len(xyz)) if mask is None else np.nonzero(mask)[0]
        pts = xyz[self.idx]
        self.tree = cKDTree(pts)
        frac = np.array([self.cell.fractionalize(gemmi.Position(*p)).tolist() for p in pts[:: max(1, len(pts) // 500)]])
        self.centre = frac.mean(0) if len(frac) else np.zeros(3)
        self.shifts = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], float)
        self.orth = np.array(self.cell.orth.mat.tolist())

    def nearest(self, xyz):
        """(position_near_model, distance, model_atom_index)."""
        f0 = gemmi.Fractional(*self.cell.fractionalize(gemmi.Position(*xyz)).tolist())
        cands = []
        for op in self.ops:
            f = np.array(op.apply_to_xyz(f0.tolist()))
            f -= np.round(f - self.centre)
            cands.append(f + self.shifts)
        cands = np.concatenate(cands) @ self.orth.T
        d, i = self.tree.query(cands)
        k = int(np.argmin(d))
        return cands[k], float(d[k]), int(self.idx[i[k]])
