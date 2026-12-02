"""Mixed model of the Kinetic tab: a dark and a light molecule with one light fraction alpha.

On every data set's reflections (the TorchRef difference-map MTZ of that data set)

    F_mix = F_dark + alpha * KSCALE * (F_light - F_dark)

F_dark is the MTZ's scaled model (Fc_dark, PHDELWT: the phase model through TorchRef's scaler, bulk solvent included),
KSCALE the scaler's multiplicative scale and F_light - F_dark the two molecules' unscaled structure factors (TorchRef),
so the bulk solvent, which both states share, cancels. Its uses:

* phases: the observed amplitudes (dF x weight) are re-phased with arg F_mix; nothing is re-scaled or recomputed, and
  every map, the morph, the decomposition and the traces read the re-phased MTZ;
* the calculated difference dF_calc = |F_mix| - |F_dark| (what the data set's dF measures, for the model) and the
  residual dF - dF_calc, as views of the delay series (same weight, same phases);
* an Fcalc map: |F_mix| with its phases.

Each data set's MTZ is written again next to TorchRef's (mixture.mtz) with dF_calc, dF_resid, Fc_mix, PH_mix and the
TorchRef phases kept as PHDELWT_dark; PHDELWT holds the phases in use. Difference refinement of the light molecule
takes the dark one as its reference.
"""

from __future__ import annotations

import hashlib
import os
import time

import gemmi
import numpy as np

from .commands import command
from .kinetic import _digest, model_fcalc
from .maps import XMap, map_from_mtz

VIEWS = ("observed", "calc", "residual")
VIEW_COL = {"observed": "dF", "calc": "dF_calc", "residual": "dF_resid"}


def hkl_keys(hkl):
    h = np.asarray(hkl, dtype=np.int64)
    return ((h[:, 0] + 512) * 1024 + h[:, 1] + 512) * 1024 + h[:, 2] + 512


def keys_hkl(keys):
    keys = np.asarray(keys, dtype=np.int64)
    return np.column_stack([keys // (1024 * 1024) - 512, (keys // 1024) % 1024 - 512, keys % 1024 - 512])


def write_mixture_mtz(src, dst, keys, dfc, alpha, phases):
    """The difference-map MTZ src again as dst with the mixed model's columns (see the module doc). keys (sorted) and
    dfc: unscaled F_light - F_dark at those reflections. phases: PHDELWT becomes arg F_mix (else TorchRef's stays).
    Returns the mean phase shift (degrees, weighted by |F_dark|)."""
    mtz = gemmi.read_mtz_file(src)
    k = hkl_keys(mtz.make_miller_array())
    idx = np.searchsorted(keys, k)
    idx = np.clip(idx, 0, len(keys) - 1)
    if not np.array_equal(keys[idx], k):
        raise ValueError(f"{src}: reflections missing from the model calculation")

    def col(c):
        return np.asarray(mtz.column_with_label(c), dtype=np.float64)

    phi0 = col("PHDELWT")
    fc = col("Fc_dark")
    fd = fc * np.exp(1j * np.radians(phi0))
    fm = fd + alpha * col("KSCALE") * dfc[idx]
    calc = np.abs(fm) - np.abs(fd)
    ph_mix = np.degrees(np.angle(fm))
    new = {"dF_calc": ("F", calc), "dF_resid": ("F", col("dF") - calc), "Fc_mix": ("F", np.abs(fm)),
           "PH_mix": ("P", ph_mix), "PHDELWT_dark": ("P", phi0)}
    for label, (typ, _) in new.items():
        mtz.add_column(label, typ)
    data = np.array(mtz, copy=True)
    labels = [c.label for c in mtz.columns]
    for label, (_, v) in new.items():
        data[:, labels.index(label)] = v
    if phases:
        data[:, labels.index("PHDELWT")] = ph_mix
    mtz.set_data(data.astype(np.float32))
    tmp = dst + ".part"
    mtz.write_to_file(tmp)
    os.replace(tmp, dst)
    dphi = np.abs((ph_mix - phi0 + 180.0) % 360.0 - 180.0)
    return float((dphi * fc).sum() / fc.sum()) if fc.sum() > 0 else 0.0


class MixtureMixin:
    """The Session's mixed model (self.kin["mix"]); see the module doc."""

    def _mix_active(self):
        mix = self.kin.get("mix")
        return bool(mix and (mix["phases"] or mix["view"] != "observed"))

    def _mix_info(self):
        mix = self.kin.get("mix")
        if not mix:
            return None
        name = lambda i: self.molecules[i].name if i in self.molecules else None  # noqa: E731
        return {**{k: mix[k] for k in ("dark", "light", "alpha", "phases", "view", "fcalc_map", "updated", "note")},
                "dark_name": name(mix["dark"]), "light_name": name(mix["light"])}

    def _mix_default_alpha(self):
        run = self.kin.get("run") or {}
        act = list((run.get("activation") or {}).values())
        return float(act[0]) if act else 0.10

    @command("Kinetic: the mixed model, a dark and a light molecule with one light fraction alpha: F_mix = F_dark + "
             "alpha (F_light - F_dark). It gives the difference maps phases (kinetic_update_phases), calculated and "
             "residual views of the delay series (kinetic_series_view) and an Fcalc map (kinetic_fcalc_map); "
             "difference refinement of the light molecule takes the dark one as reference. Without a light molecule "
             "(and with new_light) a copy of the dark is made to refine into the light state. The dark defaults to "
             "the phase model of the difference maps (their F_dark is computed from it).",
             {"dark": ("integer", "model (molecule id) of the dark state (default: the dark model of difference "
                                  "refinement, else the phase model)"),
              "light": ("integer", "model (molecule id) of the light state"),
              "alpha": ("number", "light fraction, 0 to 1 (default: the kinetic run's activation, else 0.1)"),
              "new_light": ("boolean", "make a copy of the dark as the light molecule")})
    def kinetic_mixture(self, dark=None, light=None, alpha=None, new_light=False):
        k = self.kin
        mix = dict(k["mix"] or {"dark": None, "light": None, "alpha": None, "phases": False, "view": "observed",
                                "fcalc_map": None, "updated": None, "note": ""})
        before = mix["dark"]
        if dark is not None:
            mix["dark"] = self.mol(int(dark)).id
        if light is not None:
            mix["light"] = self.mol(int(light)).id
        if mix["dark"] not in self.molecules:     # the dark state of difference refinement, else the phase model
            mix["dark"] = next((i for i in (self.dark_model, k["phase_model"]) if i in self.molecules
                                and i != mix["light"]), None) or self.mol().id
        if new_light or mix["light"] not in self.molecules:
            mix["light"] = self._mix_new_light(self.molecules[mix["dark"]])
        if mix["light"] == mix["dark"]:
            raise ValueError("the light and the dark model must differ")
        if alpha is not None:
            a = float(alpha)
            if not 0.0 < a <= 1.0:
                raise ValueError("alpha is a fraction between 0 and 1")
            mix["alpha"] = a
        if mix["alpha"] is None:
            mix["alpha"] = self._mix_default_alpha()
        if k["phase_model"] in self.molecules and mix["dark"] != k["phase_model"]:
            mix["note"] = (f"the difference maps' F_dark is computed from {self.molecules[k['phase_model']].name}; "
                           f"the mixed model's dark is {self.molecules[mix['dark']].name}")
        else:
            mix["note"] = ""
        k["mix"] = mix
        # difference refinement of the light state against this dark; the dark drawn as lines under the light
        self.dark_model = mix["dark"]
        self.push_rsr_settings()
        if before != mix["dark"]:
            self._mix_restore_style(before, mix)
        d = self.molecules[mix["dark"]]
        if d.style != "lines":                   # drawn as lines under the light; its own style comes back after
            mix["dark_style"] = d.style or "sticks"
            self.set_molecule(d.id, visible=True, style="lines")
        if self._mix_active() or mix["fcalc_map"] in self.maps:
            self._mix_apply()
        self.push_kinetic()
        return self._mix_info()

    def _mix_restore_style(self, mol_id, mix):
        m = self.molecules.get(mol_id)
        style = mix.pop("dark_style", None)
        if m is not None and style and m.style == "lines":
            self.set_molecule(m.id, style=style)

    def _mix_new_light(self, dark):
        cache = os.path.join(self.workdir, ".moorlight", "kinetic")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, f"light_{time.strftime('%Y%m%d_%H%M%S')}_{dark.id}.pdb")
        dark.write(path)
        r = self.load_model(path, name=f"light · {dark.name}")
        self.say(f"kinetic: model {r['mol']} is a copy of {dark.name} to refine into the light state "
                 "(difference refinement uses the dark as reference)")
        return r["mol"]

    @command("Kinetic: stop using the mixed model; the delay series goes back to TorchRef's maps (phase model phases, "
             "observed) and its Fcalc map is closed. The molecules stay.", {})
    def kinetic_mixture_off(self):
        mix = self.kin["mix"]
        if not mix:
            return "no mixed model"
        fc = self.maps.get(mix.get("fcalc_map"))
        self.kin["mix"] = None
        self._mix_restore_style(mix["dark"], mix)
        self._mix_apply()
        if fc is not None:
            with self.lock:
                self._replace_map(fc)
        self.push_maps()
        self.push_kinetic()
        return "ok"

    @command("Kinetic: re-phase the difference maps of the delay series. source 'mixture': the phases of the mixed "
             "model F_dark + alpha (F_light - F_dark) with its current coordinates (the observed amplitudes stay as "
             "they are; nothing is re-scaled); 'dark': back to the phase model's phases, as TorchRef computed the maps.",
             {"source": ("string", "mixture (default) or dark")})
    def kinetic_update_phases(self, source="mixture"):
        if source not in ("mixture", "dark"):
            raise ValueError("source is mixture or dark")
        mix = self.kin["mix"]
        if source == "mixture":
            if not mix:
                raise ValueError("no mixed model: set one up first (kinetic_mixture)")
            mix["phases"] = True
        elif mix:
            mix["phases"] = False
        t = time.time()
        shift = self._mix_apply()
        if mix:
            mix["updated"] = time.strftime("%H:%M")
        msg = (f"phases of the mixed model (α {100 * mix['alpha']:.3g} %): mean phase shift {shift:.2f}° (weighted by "
               f"|F_dark|) over {len(self._series_all())} maps in {time.time() - t:.1f} s" if source == "mixture"
               else "phases of the phase model again")
        self.say("kinetic: " + msg)
        self.push_kinetic()
        return {"message": msg, "phase_shift": shift}

    @command("Kinetic: what the delay series maps show: observed (the data set's difference), calc (the mixed model's "
             "|F_mix| - |F_dark|, same weight and phases) or residual (observed - calc). Levels and traces follow.",
             {"view": ("string", "observed | calc | residual")})
    def kinetic_series_view(self, view):
        if view not in VIEWS:
            raise ValueError(f"view is one of {', '.join(VIEWS)}")
        mix = self.kin["mix"]
        if view != "observed" and not mix:
            raise ValueError("calc and residual need the mixed model (kinetic_mixture)")
        if mix:
            mix["view"] = view
            self._mix_apply()
        self.push_kinetic()
        return {"view": view}

    @command("Kinetic: a map of the mixed model's structure factors F_mix (scaled to the data, with their phases), "
             "for the data set at the series pointer; one such map, updated with the mixture.",
             {"show": ("boolean", "show it (default true)")}, view_only=True)
    def kinetic_fcalc_map(self, show=True):
        mix = self.kin["mix"]
        if not mix:
            raise ValueError("no mixed model (kinetic_mixture)")
        x = self._mix_fcalc_map()
        if show:
            x.visible = True
        self.push_maps()
        self.push_kinetic()
        return {"map": x.id}

    # ------------------------------------------------------------------ internals
    def _mix_dfc(self, paths):
        """Unscaled F_light - F_dark on the union of the reflections of these MTZs (sorted keys), cached while the
        molecules and reflections stay the same."""
        mix = self.kin["mix"]
        dark, light = self.molecules.get(mix["dark"]), self.molecules.get(mix["light"])
        if dark is None or light is None:
            raise ValueError("the mixed model needs its dark and light models (kinetic_mixture)")
        cache = os.path.join(self.workdir, ".moorlight", "kinetic")
        os.makedirs(cache, exist_ok=True)
        files = []
        for m, tag in ((dark, "dark"), (light, "light")):
            p = os.path.join(cache, f"mixture_{tag}.pdb")
            m.write(p)
            files.append(p)
        keys, d_min = [], None
        for p in sorted(set(paths)):
            mtz = gemmi.read_mtz_file(p)
            keys.append(hkl_keys(mtz.make_miller_array()))
            d_min = min(d_min or 99.0, float(mtz.resolution_high()))
        keys = np.unique(np.concatenate(keys))
        cifs = list(self.cif_paths)
        key = hashlib.sha1("|".join([_digest(files[0]), _digest(files[1]), hashlib.sha1(keys.tobytes()).hexdigest(),
                                     *[_digest(c) for c in cifs if os.path.exists(c)]]).encode()).hexdigest()
        c = self._mix_calc
        if c is None or c["key"] != key:
            hkl = keys_hkl(keys)
            dfc = model_fcalc(files[1], cifs, hkl, d_min) - model_fcalc(files[0], cifs, hkl, d_min)
            c = self._mix_calc = {"key": key, "keys": keys, "dfc": dfc}
        return c["keys"], c["dfc"]

    def _series_reload(self, x, path, column):
        """The series map x from another MTZ / column, in place (same id, visibility, blur, Δ role)."""
        w = x.f.split("*", 1)[1] if x.f and "*" in x.f else None
        f = f"{column}*{w}" if w else column
        grid = map_from_mtz(gemmi.read_mtz_file(path), f, "PHDELWT", self.sample_rate)
        with self.lock:
            x.path, x.f = path, f
            x.set_base(grid)
            self._set_level(x)

    def _mix_apply(self):
        """Every series map from its MTZ for the mixed model's phases and view (or TorchRef's again without one);
        the morph and Fcalc maps follow. Returns the mean phase shift of the mixture (degrees)."""
        mix = self.kin["mix"]
        series = self._series_all()
        for x in series:
            if not getattr(x, "base_path", None):
                x.base_path = x.path
        shifts = []
        need = mix and (self._mix_active() or mix["fcalc_map"] in self.maps)
        if need:
            keys, dfc = self._mix_dfc([x.base_path for x in series])
        for x in series:
            if need:
                dst = os.path.join(os.path.dirname(x.base_path), "mixture.mtz")
                shifts.append(write_mixture_mtz(x.base_path, dst, keys, dfc, mix["alpha"], mix["phases"]))
                x.mix_path = dst
            if mix and self._mix_active():
                self._series_reload(x, x.mix_path, VIEW_COL[mix["view"]])
            elif x.path != x.base_path or (x.f or "").split("*")[0] != "dF":
                self._series_reload(x, x.base_path, "dF")
        mm = next((m for m in self.maps.values() if getattr(m, "kin_morph", False)), None)
        if mm is not None and getattr(mm, "morph_weights", None):
            try:
                self.kinetic_morph(mm.morph_weights, label=mm.name, show=False)
            except Exception:
                pass
        if mix and mix["fcalc_map"] in self.maps:
            self._mix_fcalc_map()
        self.push_maps()
        return float(np.mean(shifts)) if shifts else 0.0

    def _mix_fcalc_map(self):
        mix = self.kin["mix"]
        series = self._series()
        if not series:
            raise ValueError("no difference maps yet (kinetic_difference_maps)")
        cur = series[self._current(series) or 0]
        if not getattr(cur, "mix_path", None) or not os.path.exists(cur.mix_path):
            keys, dfc = self._mix_dfc([getattr(x, "base_path", x.path) for x in series])
            cur.mix_path = os.path.join(os.path.dirname(cur.base_path), "mixture.mtz")
            write_mixture_mtz(cur.base_path, cur.mix_path, keys, dfc, mix["alpha"], mix["phases"])
        grid = map_from_mtz(gemmi.read_mtz_file(cur.mix_path), "Fc_mix", "PH_mix", self.sample_rate)
        name = f"Fcalc · mixed model α {100 * mix['alpha']:.3g} % ({self.kin['datasets'][cur.kin_ds]['name']})"
        with self.lock:
            x = self.maps.get(mix["fcalc_map"])
            if x is None:
                x = XMap(name, grid, "2fofc", "mixed model")
                x.kin_fcalc = True
                x.resolution = cur.resolution
                x.radius = cur.radius
                self.maps[x.id] = x
                mix["fcalc_map"] = x.id
            else:
                x.set_base(grid)
                x.name = name
        return x
