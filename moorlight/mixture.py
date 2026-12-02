"""Mixed models: session objects (as models and maps are) of a dark and a light model with one light fraction alpha.

Any number can exist; one is current: D / L on a model's row and the Kinetic tab act on it.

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
TorchRef phases kept as PHDELWT_dark; PHDELWT holds the phases in use. Difference refinement of the light model
takes the current mixed model's dark as its reference. mixture_write writes a mixed model as one model with
alternative conformers (dark occupancies times 1 - alpha, the light's times alpha, where the two differ).
"""

from __future__ import annotations

import hashlib
import os
import time

import gemmi
import numpy as np

from .commands import command
from .kinetic import _digest
from .maps import XMap, map_from_mtz

ALTLOCS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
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


def component_fcalcs(model_paths, cifs, hkl, d_min):
    """TorchRef's ModelCollection over these models (the base models a mixed model shares): their structure factors
    at hkl, as the models compute them (no scale, no solvent), shape (models, reflections)."""
    import warnings

    import torch
    from torchref.cli._common import load_model
    from torchref.model.model_collection import ModelCollection

    from . import recip

    with recip._lock, recip._torchref_default_device(torch.device("cpu")), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mc = ModelCollection([load_model(p, max_res=d_min, device="cpu", cif=list(cifs) or None) for p in model_paths])
        with torch.no_grad():
            f = mc.compute_component_fcalcs(torch.as_tensor(np.asarray(hkl), dtype=torch.int64))
    return f.cpu().numpy().astype(np.complex128)


def mixed_structure(dark: gemmi.Structure, light: gemmi.Structure, alpha: float, tol=1e-3):
    """One structure with alternative conformers for the residues where light differs from dark (positions, B or
    occupancies): the dark's conformers (a residue without altlocs becomes A) at occupancy x (1 - alpha), the light's
    as further letters at occupancy x alpha. Returns (structure, number of residues mixed)."""
    st = dark.clone()
    lres = {}
    for ch in light[0]:
        for r in ch:
            lres[(ch.name, r.seqid.num, r.seqid.icode, r.name)] = r
    mixed = 0
    for ch in st[0]:
        for r in ch:
            lr = lres.get((ch.name, r.seqid.num, r.seqid.icode, r.name))
            if lr is None:
                continue
            da = {(a.name, a.altloc): a for a in r}
            la = {(a.name, a.altloc): a for a in lr}
            if da.keys() == la.keys() and all(da[k].pos.dist(la[k].pos) < tol and abs(da[k].b_iso - la[k].b_iso) < 1e-3
                                              and abs(da[k].occ - la[k].occ) < 1e-4 for k in da):
                continue
            mixed += 1
            used = {a.altloc for a in r if a.altloc != "\0"}
            free = (c for c in ALTLOCS if c not in used)
            dmap = {"\0": next(free)} if any(a.altloc == "\0" for a in r) else {}
            lmap = {alt: next(free) for alt in sorted({a.altloc for a in lr})}
            for a in r:
                a.altloc = dmap.get(a.altloc, a.altloc)
                a.occ *= 1.0 - alpha
            for a in lr:
                b = a.clone()
                b.altloc = lmap[a.altloc]
                b.occ = a.occ * alpha
                r.add_atom(b)
    st.setup_entities()
    return st, mixed


class MixtureMixin:
    """The Session's mixed models (self.mixtures, the current one self.mix_current); see the module doc. Each group of
    data sets (Kinetic tab) uses one: its own (group["mixture"]) or the current one, with its own phases / view."""

    def _mixture_init(self):
        self.mixtures: dict[int, dict] = {}
        self.mix_current = None
        self._mix_next = 1

    # ------------------------------------------------------------------ state
    def _mixc(self):
        return self.mixtures.get(self.mix_current)

    def _mixture(self, spec=None):
        if spec is None:
            mx = self._mixc()
            if mx is None:
                raise ValueError("no mixed model (mixture_new)")
            return mx
        if isinstance(spec, int) or (isinstance(spec, str) and str(spec).isdigit()):
            if int(spec) in self.mixtures:
                return self.mixtures[int(spec)]
        mx = next((m for m in self.mixtures.values() if m["name"] == spec), None)
        if mx is None:
            raise ValueError(f"no mixed model {spec}")
        return mx

    def _group_mixture(self, g):
        """The mixed model a group uses: its own, else the current one."""
        if g is None:
            return None
        return self.mixtures.get(g["mixture"]) if g["mixture"] in self.mixtures else self._mixc()

    def _mix_active(self, g=None):
        g = self._grp_or_none() if g is None else g
        return bool(g and self._group_mixture(g) and (g["mix_phases"] or g["mix_view"] != "observed"))

    def _mx_info(self, mx):
        name = lambda i: self.molecules[i].name if i in self.molecules else None  # noqa: E731
        comps = [self.molecules.get(mx["dark"]), self.molecules.get(mx["light"])]
        return {"id": mx["id"], "name": mx["name"], "dark": mx["dark"], "light": mx["light"], "alpha": mx["alpha"],
                "fcalc_map": mx["fcalc_map"] if mx["fcalc_map"] in self.maps else None, "note": mx["note"],
                "dark_name": name(mx["dark"]), "light_name": name(mx["light"]), "current": mx["id"] == self.mix_current,
                "frozen": dict(mx.get("frozen") or {"dark": True, "light": False}),
                "visible": all(m is not None and m.visible for m in comps)}

    def mixtures_state(self):
        return {"mixtures": [self._mx_info(mx) for mx in self.mixtures.values()], "current": self.mix_current}

    def push_mixtures(self):
        self.broadcast({"type": "mixtures", **self.mixtures_state()})

    def _mix_info(self):
        """The current group's mixed model with the group's use of it (for the kinetic state)."""
        g = self._grp_or_none()
        mx = self._group_mixture(g)
        if mx is None:
            return None
        return {**self._mx_info(mx), "phases": bool(g["mix_phases"]), "view": g["mix_view"],
                "updated": g["mix_updated"], "own": g["mixture"] in self.mixtures}

    def _mix_default_alpha(self):
        run = self.kin.get("run") or {}
        act = list((run.get("activation") or {}).values())
        return float(act[0]) if act else 0.10

    # ------------------------------------------------------------------ commands
    @command("Mixed model: a new session object of a dark and a light model with one light fraction alpha, F_mix = "
             "F_dark + alpha (F_light - F_dark); it becomes the current mixed model (D / L on model rows, the Kinetic "
             "tab: phases, calc / residual views, Fcalc map; difference refinement of the light takes its dark as "
             "reference). Without light (or with new_light) a copy of the dark is made to refine into the light "
             "state. The dark defaults to the dark model of difference refinement, else the phase model of the "
             "difference maps (their F_dark is computed from it).",
             {"dark": ("integer", "model id of the dark state"), "light": ("integer", "model id of the light state"),
              "alpha": ("number", "light fraction, 0 to 1 (default: the kinetic run's activation, else 0.1)"),
              "new_light": ("boolean", "make a copy of the dark as the light model"),
              "name": ("string", "name shown in the Models list")})
    def mixture_new(self, dark=None, light=None, alpha=None, new_light=False, name=None):
        mid = self._mix_next
        mx = {"id": mid, "name": name or f"mixed model {mid}", "dark": None, "light": None, "alpha": None,
              "fcalc_map": None, "note": "", "frozen": {"dark": True, "light": False}}
        prev = self.mix_current
        self._mix_configure(mx, dark, light, alpha, new_light or light is None)
        self._mix_next += 1
        self.mixtures[mid] = mx
        self.mix_current = mid
        self.say(f"mixed model {mid} ({mx['name']}): dark {self.molecules[mx['dark']].name}, light "
                 f"{self.molecules[mx['light']].name}, α {100 * mx['alpha']:.3g} %")
        self._mix_changed(prev != mid)
        return self._mx_info(mx)

    @command("Mixed model: change one (default: the current): its dark, light, alpha, name; visible shows or hides "
             "both its models; current=true makes it the current mixed model; new_light copies its dark as a new "
             "light model; freeze_dark / freeze_light: a frozen component does not change in difference refinement "
             "(default: the dark frozen, the light refined).",
             {"mixture": ("string", "id or name (default: the current)"), "dark": ("integer", "model id"),
              "light": ("integer", "model id"), "alpha": ("number", "light fraction, 0 to 1"),
              "name": ("string", ""), "visible": ("boolean", "show / hide its dark and light"),
              "current": ("boolean", "make it the current mixed model"),
              "new_light": ("boolean", "a copy of the dark as the light"),
              "freeze_dark": ("boolean", ""), "freeze_light": ("boolean", "")})
    def mixture_set(self, mixture=None, dark=None, light=None, alpha=None, name=None, visible=None, current=None,
                    new_light=False, freeze_dark=None, freeze_light=None):
        mx = self._mixture(mixture)
        fz = mx.setdefault("frozen", {"dark": True, "light": False})
        if freeze_dark is not None:
            fz["dark"] = bool(freeze_dark)
        if freeze_light is not None:
            fz["light"] = bool(freeze_light)
        switched = bool(current) and self.mix_current != mx["id"]
        if switched:
            self.mix_current = mx["id"]
        if name:
            mx["name"] = str(name)
        changed = any(v is not None for v in (dark, light, alpha)) or new_light
        if changed or switched:
            self._mix_configure(mx, dark, light, alpha, new_light)
        if visible is not None:
            for i in (mx["dark"], mx["light"]):
                if i in self.molecules:
                    self.set_molecule(i, visible=bool(visible))
        self._mix_changed(switched or (changed and mx["id"] == self.mix_current), mx if changed else None)
        return self._mx_info(mx)

    @command("Mixed model: close it (default: the current); its models stay. If it was current, the Kinetic tab's "
             "series goes back to TorchRef's maps unless another mixed model becomes current.",
             {"mixture": ("string", "id or name")})
    def mixture_close(self, mixture=None):
        mx = self._mixture(mixture)
        self._mix_restore_style(mx)
        fc = self.maps.get(mx["fcalc_map"])
        if fc is not None:
            with self.lock:
                self._replace_map(fc)
        del self.mixtures[mx["id"]]
        was = self.mix_current == mx["id"]
        if was:
            self.mix_current = next(reversed(self.mixtures), None) if self.mixtures else None
        self._mix_changed(was)
        return "ok"

    @command("Mixed model: write it (default: the current) as one model with alternative conformers: where the light "
             "differs from the dark, the dark's conformers at occupancy x (1 - alpha) and the light's as further "
             "altlocs at x alpha (e.g. for refinement elsewhere or as a phase model). load=true opens it as a model.",
             {"mixture": ("string", "id or name"), "path": ("string", "PDB or mmCIF file (default: <name>.pdb in the "
                                                                      "working directory)"),
              "load": ("boolean", "open the written model")})
    def mixture_write(self, mixture=None, path=None, load=False):
        mx = self._mixture(mixture)
        dark, light = self.molecules.get(mx["dark"]), self.molecules.get(mx["light"])
        if dark is None or light is None:
            raise ValueError(f"{mx['name']}: its dark or light model is closed")
        st, n = mixed_structure(dark.st, light.st, mx["alpha"])
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in mx["name"]).strip("_") or f"mixed_model_{mx['id']}"
        out = self._path(path) if path else os.path.join(self.workdir, f"{safe}.pdb")
        if out.endswith((".cif", ".mmcif")):
            st.make_mmcif_document().write_file(out)
        else:
            st.write_pdb(out)
        msg = (f"{mx['name']}: {n} residues as dark + light conformers (α {100 * mx['alpha']:.3g} %) → "
               f"{os.path.basename(out)}")
        self.say(msg)
        r = {"path": out, "residues_mixed": n, "message": msg}
        if load:
            r["mol"] = self.load_model(out, name=f"{mx['name']} (altlocs)")["mol"]
        return r

    # Kinetic tab: the current mixed model in the delay series
    @command("Kinetic: set up or change the current mixed model (as mixture_new / mixture_set): dark, light, alpha, "
             "new_light. See mixture_new.",
             {"dark": ("integer", "model id of the dark state"), "light": ("integer", "model id of the light state"),
              "alpha": ("number", "light fraction, 0 to 1"),
              "new_light": ("boolean", "make a copy of the dark as the light model")})
    def kinetic_mixture(self, dark=None, light=None, alpha=None, new_light=False):
        if self._mixc() is None:
            self.mixture_new(dark=dark, light=light, alpha=alpha, new_light=new_light)
        else:
            self.mixture_set(dark=dark, light=light, alpha=alpha, new_light=new_light)
        return self._mix_info()

    @command("Kinetic: the current group's delay series stops using a mixed model: TorchRef's maps again (phase model "
             "phases, observed). The mixed models and their models stay.", {})
    def kinetic_mixture_off(self):
        g = self._grp()
        g["mix_phases"], g["mix_view"], g["mix_updated"] = False, "observed", None
        self._mix_apply()
        self.push_kinetic()
        return "ok"

    @command("Kinetic: re-phase the difference maps of the current group's delay series. source 'mixture': the phases "
             "of its mixed model F_dark + alpha (F_light - F_dark) with the current coordinates (the observed "
             "amplitudes stay as they are; nothing is re-scaled); 'dark': back to the phase model's phases, as "
             "TorchRef computed them.",
             {"source": ("string", "mixture (default) or dark")})
    def kinetic_update_phases(self, source="mixture"):
        if source not in ("mixture", "dark"):
            raise ValueError("source is mixture or dark")
        g = self._grp()
        mx = self._group_mixture(g)
        if source == "mixture" and mx is None:
            raise ValueError("no mixed model: set one up first (mixture_new)")
        g["mix_phases"] = source == "mixture"
        t = time.time()
        shift = self._mix_apply()
        g["mix_updated"] = time.strftime("%H:%M") if source == "mixture" else None
        msg = (f"phases of {mx['name']} (α {100 * mx['alpha']:.3g} %): mean phase shift {shift:.2f}° (weighted by "
               f"|F_dark|) over the {len(self._series(g))} maps of {g['name']} in {time.time() - t:.1f} s"
               if source == "mixture"
               else "phases of the phase model again")
        self.say("kinetic: " + msg)
        self.push_kinetic()
        return {"message": msg, "phase_shift": shift}

    @command("Kinetic: what the current group's delay series maps show: observed (the data set's difference), calc "
             "(its mixed model's |F_mix| - |F_dark|, same weight and phases) or residual (observed - calc). Levels and "
             "traces follow.", {"view": ("string", "observed | calc | residual")})
    def kinetic_series_view(self, view):
        if view not in VIEWS:
            raise ValueError(f"view is one of {', '.join(VIEWS)}")
        g = self._grp()
        if view != "observed" and self._group_mixture(g) is None:
            raise ValueError("calc and residual need a mixed model (mixture_new)")
        g["mix_view"] = view
        self._mix_apply()
        self.push_kinetic()
        return {"view": view}

    @command("Kinetic: a map of a mixed model's structure factors F_mix (scaled to the data, with their phases) for "
             "the data set at the series pointer; one such map per mixed model, updated with it.",
             {"mixture": ("string", "id or name (default: the current)"), "show": ("boolean", "show it (default true)")},
             view_only=True)
    def kinetic_fcalc_map(self, mixture=None, show=True):
        mx = self._mixture(mixture) if mixture is not None else self._group_mixture(self._grp())
        if mx is None:
            raise ValueError("no mixed model (mixture_new)")
        x = self._mix_fcalc_map(mx)
        if show:
            x.visible = True
        self.push_maps()
        self.push_mixtures()
        self.push_kinetic()
        return {"map": x.id}

    # ------------------------------------------------------------------ internals
    def _mix_configure(self, mx, dark, light, alpha, new_light):
        k = self.kin
        before = mx["dark"]
        if dark is not None:
            mx["dark"] = self.mol(int(dark)).id
        if light is not None:
            mx["light"] = self.mol(int(light)).id
        if mx["dark"] not in self.molecules:     # the dark state of difference refinement, else the phase model
            mx["dark"] = next((i for i in (self.dark_model, k["phase_model"]) if i in self.molecules
                               and i != mx["light"]), None) or self.mol().id
        if new_light or mx["light"] not in self.molecules:
            mx["light"] = self._mix_new_light(self.molecules[mx["dark"]])
        if mx["light"] == mx["dark"]:
            raise ValueError("the light and the dark model must differ")
        if alpha is not None:
            a = float(alpha)
            if not 0.0 < a <= 1.0:
                raise ValueError("alpha is a fraction between 0 and 1")
            mx["alpha"] = a
        if mx["alpha"] is None:
            mx["alpha"] = self._mix_default_alpha()
        pm = k["phase_model"]
        mx["note"] = (f"the difference maps' F_dark is computed from {self.molecules[pm].name}; the dark here is "
                      f"{self.molecules[mx['dark']].name}" if pm in self.molecules and mx["dark"] != pm else "")
        if before is not None and before != mx["dark"]:
            self._mix_restore_style(mx, before)
        d = self.molecules[mx["dark"]]
        if d.style != "lines":                   # drawn as lines under the light; its own style comes back after
            mx["dark_style"] = d.style or "sticks"
            self.set_molecule(d.id, visible=True, style="lines")
        elif not mx.get("dark_style"):           # shared with another mixed model: its style to give back
            mx["dark_style"] = next((o["dark_style"] for o in self.mixtures.values()
                                     if o is not mx and o["dark"] == mx["dark"] and o.get("dark_style")), None)

    def _mix_changed(self, series_too, mx=None):
        """After a mixed model changed: difference refinement's dark follows the current one; the groups' series that
        use a mixed model and the Fcalc maps are redone."""
        cur = self._mixc()
        if cur is not None and self.dark_model != cur["dark"]:
            self.dark_model = cur["dark"]
        self.push_rsr_settings()
        if series_too or any(self._mix_active(g) for g in self.kin["groups"].values()):
            self._mix_apply()
        for m in ([mx] if mx is not None and mx is not cur else []):
            if m["fcalc_map"] in self.maps:
                self._mix_fcalc_map(m)
        self.push_maps()
        self.push_mixtures()
        self.push_kinetic()

    def _mix_restore_style(self, mx, mol_id=None):
        """mx no longer has this dark: its own style comes back, unless another mixed model shares that dark (which
        then keeps the style to give back)."""
        mol_id = mx["dark"] if mol_id is None else mol_id
        style = mx.pop("dark_style", None)
        other = next((o for o in self.mixtures.values() if o is not mx and o["dark"] == mol_id), None)
        if other is not None:
            if style and not other.get("dark_style"):
                other["dark_style"] = style
            return
        m = self.molecules.get(mol_id)
        if m is not None and style and m.style == "lines":
            self.set_molecule(m.id, style=style)

    def _mix_new_light(self, dark):
        cache = os.path.join(self.workdir, ".moorlight", "kinetic")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, f"light_{time.strftime('%Y%m%d_%H%M%S')}_{dark.id}.pdb")
        dark.write(path)
        r = self.load_model(path, name=f"light · {dark.name}")
        self.say(f"model {r['mol']} is a copy of {dark.name} to refine into the light state (difference refinement "
                 "uses the dark as reference)")
        return r["mol"]

    def _mix_dfc(self, paths, mx):
        """Unscaled F_light - F_dark of mixed model mx on the union of the reflections of these MTZs (sorted keys),
        cached while its models and the reflections stay the same."""
        dark, light = self.molecules.get(mx["dark"]), self.molecules.get(mx["light"])
        if dark is None or light is None:
            raise ValueError(f"{mx['name']}: its dark or light model is closed")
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
        cache_d = getattr(self, "_mix_calcs", None)
        if cache_d is None:
            cache_d = self._mix_calcs = {}
        c = cache_d.get(key)
        if c is None:
            f = component_fcalcs(files, cifs, keys_hkl(keys), d_min)      # [dark, light]
            dfc = f[1] - f[0]
            if len(cache_d) > 8:
                cache_d.clear()
            c = cache_d[key] = {"keys": keys, "dfc": dfc}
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
        """Every group's series maps from their MTZs for the group's mixed model's phases and view (or TorchRef's
        again); the morph and the current group's Fcalc map follow. Returns the current group's mean phase shift
        (degrees)."""
        everything = self._series_all()
        for x in everything:
            if not getattr(x, "base_path", None):
                x.base_path = x.path
        cur = self._grp_or_none()
        shift = 0.0
        for g in self.kin["groups"].values():
            maps = [x for x in everything if self.kin["datasets"][x.kin_ds]["group"] == g["id"]]
            mx, active = self._group_mixture(g), self._mix_active(g)
            shifts = []
            if active:      # the reflections of every group, so groups sharing a mixed model share one calculation
                keys, dfc = self._mix_dfc([x.base_path for x in everything], mx)
            for x in maps:
                if active:
                    dst = os.path.join(os.path.dirname(x.base_path), f"mixture_g{g['id']}.mtz")
                    shifts.append(write_mixture_mtz(x.base_path, dst, keys, dfc, mx["alpha"], g["mix_phases"]))
                    self._series_reload(x, dst, VIEW_COL[g["mix_view"]])
                elif x.path != x.base_path or (x.f or "").split("*")[0] != "dF":
                    self._series_reload(x, x.base_path, "dF")
            if g is cur and shifts:
                shift = float(np.mean(shifts))
        mm = next((m for m in self.maps.values() if getattr(m, "kin_morph", False)), None)
        if mm is not None and getattr(mm, "morph_weights", None):
            try:
                self.kinetic_morph(mm.morph_weights, label=mm.name, show=False)
            except Exception:
                pass
        mx = self._group_mixture(cur)
        if mx is not None and mx["fcalc_map"] in self.maps:
            self._mix_fcalc_map(mx)
        self.push_maps()
        return shift

    def _mix_fcalc_map(self, mx):
        series = self._series()
        if not series:
            raise ValueError("no difference maps yet (kinetic_difference_maps)")
        cur = series[self._current(series) or 0]
        base = getattr(cur, "base_path", None) or cur.path
        keys, dfc = self._mix_dfc([getattr(x, "base_path", None) or x.path for x in series], mx)
        path = os.path.join(os.path.dirname(base), f"fcalc_mixture_{mx['id']}.mtz")
        write_mixture_mtz(base, path, keys, dfc, mx["alpha"], False)
        grid = map_from_mtz(gemmi.read_mtz_file(path), "Fc_mix", "PH_mix", self.sample_rate)
        name = f"Fcalc · {mx['name']} α {100 * mx['alpha']:.3g} % ({self.kin['datasets'][cur.kin_ds]['name']})"
        with self.lock:
            x = self.maps.get(mx["fcalc_map"])
            if x is None:
                x = XMap(name, grid, "2fofc", mx["name"])
                x.kin_fcalc = True
                x.resolution = cur.resolution
                x.radius = cur.radius
                self.maps[x.id] = x
                mx["fcalc_map"] = x.id
            else:
                x.set_base(grid)
                x.name = name
        return x

    # ------------------------------------------------------------------ session file
    def _mixtures_to_manifest(self):
        out = []
        for mx in self.mixtures.values():
            if mx["dark"] in self.molecules and mx["light"] in self.molecules:
                e = {"name": mx["name"], "dark": self.molecules[mx["dark"]].name,
                     "light": self.molecules[mx["light"]].name, "alpha": mx["alpha"]}
                if mx.get("frozen") and mx["frozen"] != {"dark": True, "light": False}:
                    e["frozen"] = mx["frozen"]
                if mx["id"] == self.mix_current:
                    e["current"] = True
                out.append(e)
        return out

    def _mixtures_from_manifest(self, entries, errors):
        byname = lambda n: next((m.id for m in self.molecules.values() if m.name == n), None)  # noqa: E731
        current = None
        for e in entries or []:
            dark, light = byname(e.get("dark")), byname(e.get("light"))
            if dark is None or light is None:
                errors.append(f"mixed model {e.get('name')}: no model {e.get('dark') if dark is None else e.get('light')}")
                continue
            try:
                info = self.mixture_new(dark=dark, light=light, alpha=e.get("alpha"), name=e.get("name"))
            except Exception as ex:
                errors.append(f"mixed model {e.get('name')}: {ex}")
                continue
            if e.get("frozen"):
                self.mixtures[info["id"]]["frozen"] = {"dark": bool(e["frozen"].get("dark", True)),
                                                       "light": bool(e["frozen"].get("light", False))}
            if e.get("current"):
                current = info["id"]
        if current is not None:
            self.mix_current = current
            self._mix_changed(True)
