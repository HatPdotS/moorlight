"""Mixed models: session objects (as models and maps are) of a dark model and one or more light models, each light
with its own fraction alpha_i (e.g. two intermediates).

Any number can exist; one is current: D / L on a model's row and the Kinetic tab act on it.

On every data set's reflections (the TorchRef difference-map MTZ of that data set)

    F_mix = F_dark + KSCALE * sum_i alpha_i (F_light_i - F_dark)

F_dark is the MTZ's scaled model (Fc_dark, PHDELWT: the phase model through TorchRef's scaler, bulk solvent included),
KSCALE the scaler's multiplicative scale and F_light - F_dark the two molecules' unscaled structure factors (TorchRef),
so the bulk solvent, which both states share, cancels. Its uses:

* phases: the observed amplitudes (dF x weight) are re-phased with arg F_mix; nothing is re-scaled or recomputed, and
  every map, the morph, the decomposition and the traces read the re-phased MTZ;
* the calculated difference dF_calc = |F_mix| - |F_dark| (what the data set's dF measures, for the model) and the
  residual dF - dF_calc, as views of the delay series (same weight, same phases);
* an Fcalc map: |F_mix| with its phases.

Each data set's MTZ is written again next to TorchRef's (mixture.mtz) with dF_calc, dF_resid, Fc_mix, PH_mix and the
TorchRef phases kept as PHDELWT_dark; PHDELWT holds the phases in use. Difference refinement of the lights takes
the dark as reference. mixture_write writes a mixed model as one model with alternative conformers (where lights
differ from the dark: the dark's occupancies times 1 - their alphas, each light's times its alpha).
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
# maps of a mixed model against a data set: column, a difference (weighted, the data set's phases) or not, label
TARGET_MAPS = {"dcalc": ("dF_calc", True, "Δcalc"), "residual": ("dF_resid", True, "residual"),
               "fcalc": ("Fc_mix", False, "Fcalc")}


def hkl_keys(hkl):
    h = np.asarray(hkl, dtype=np.int64)
    return ((h[:, 0] + 512) * 1024 + h[:, 1] + 512) * 1024 + h[:, 2] + 512


def keys_hkl(keys):
    keys = np.asarray(keys, dtype=np.int64)
    return np.column_stack([keys // (1024 * 1024) - 512, (keys // 1024) % 1024 - 512, keys % 1024 - 512])


def write_mixture_mtz(src, dst, keys, dfc, alpha, phases):
    """The difference-map MTZ src again as dst with the mixed model's columns (see the module doc). keys (sorted) and
    dfc: unscaled sum_i alpha_i (F_light_i - F_dark) at those reflections (times alpha, 1 when the fractions are in
    dfc already). phases: PHDELWT becomes arg F_mix (else TorchRef's stays). Returns the mean phase shift (degrees,
    weighted by |F_dark|)."""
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


def mixed_structure(dark: gemmi.Structure, lights, tol=1e-3):
    """One structure with alternative conformers where lights differ from the dark (positions, B or occupancies).
    lights: [(structure, alpha)]. Per residue the dark's conformers (a residue without altlocs becomes A) get occupancy
    x (1 - the alphas of the lights that differ there), and every such light its own further letters at x its alpha.
    Returns (structure, number of residues mixed)."""
    st = dark.clone()
    lres = []
    for lst, a in lights:
        m = {}
        for ch in lst[0]:
            for r in ch:
                m[(ch.name, r.seqid.num, r.seqid.icode, r.name)] = r
        lres.append((m, float(a)))
    mixed = 0
    for ch in st[0]:
        for r in ch:
            key = (ch.name, r.seqid.num, r.seqid.icode, r.name)
            da = {(a.name, a.altloc): a for a in r}
            differ = []
            for m, a in lres:
                lr = m.get(key)
                if lr is None:
                    continue
                la = {(x.name, x.altloc): x for x in lr}
                same = da.keys() == la.keys() and all(
                    da[k].pos.dist(la[k].pos) < tol and abs(da[k].b_iso - la[k].b_iso) < 1e-3
                    and abs(da[k].occ - la[k].occ) < 1e-4 for k in da)
                if not same:
                    differ.append((lr, a))
            if not differ:
                continue
            mixed += 1
            used = {a.altloc for a in r if a.altloc != "\0"}
            free = (c for c in ALTLOCS if c not in used)
            dmap = {"\0": next(free)} if any(a.altloc == "\0" for a in r) else {}
            keep = 1.0 - sum(a for _, a in differ)
            for at in r:
                at.altloc = dmap.get(at.altloc, at.altloc)
                at.occ *= keep
            for lr, a in differ:
                lmap = {alt: next(free) for alt in sorted({x.altloc for x in lr})}
                for x in lr:
                    b = x.clone()
                    b.altloc = lmap[x.altloc]
                    b.occ = x.occ * a
                    r.add_atom(b)
    st.setup_entities()
    return st, mixed


class MixtureMixin:
    """The Session's mixed models (self.mixtures, the current one self.mix_current); see the module doc. Each group of
    data sets (Kinetic tab) uses one: its own (group["mixture"]) or the current one, with its own phases / view.
    A mixed model: {"id", "name", "dark", "lights": [{"mol", "alpha", "frozen"}], "frozen_dark", ...}."""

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

    @staticmethod
    def _alpha_total(mx):
        return float(sum(c["alpha"] for c in mx["lights"]))

    def _mx_info(self, mx):
        name = lambda i: self.molecules[i].name if i in self.molecules else None  # noqa: E731
        comps = [self.molecules.get(i) for i in [mx["dark"]] + [c["mol"] for c in mx["lights"]]]
        lights = [{"mol": c["mol"], "name": name(c["mol"]), "alpha": c["alpha"], "frozen": bool(c.get("frozen"))}
                  for c in mx["lights"]]
        first = lights[0] if lights else {"mol": None, "name": None, "frozen": False}
        return {"id": mx["id"], "name": mx["name"], "dark": mx["dark"], "dark_name": name(mx["dark"]),
                "lights": lights, "alpha": self._alpha_total(mx), "light": first["mol"], "light_name": first["name"],
                "frozen": {"dark": bool(mx.get("frozen_dark", True)), "light": bool(first["frozen"])},
                "fcalc_map": mx["fcalc_map"] if mx["fcalc_map"] in self.maps else None, "note": mx["note"],
                "current": mx["id"] == self.mix_current, "visible": all(m is not None and m.visible for m in comps)}

    def mixtures_state(self):
        return {"mixtures": [self._mx_info(mx) for mx in self.mixtures.values()], "current": self.mix_current}

    def push_mixtures(self):
        self.broadcast({"type": "mixtures", **self.mixtures_state()})

    def _mix_info(self, g=None):
        """A group's (default: the current group's) mixed model with the group's use of it (for the kinetic state)."""
        g = self._grp_or_none() if g is None else g
        mx = self._group_mixture(g)
        if mx is None:
            return None
        return {**self._mx_info(mx), "phases": bool(g["mix_phases"]), "view": g["mix_view"],
                "updated": g["mix_updated"], "own": g["mixture"] in self.mixtures, "group": g["id"]}

    def _mix_default_alpha(self):
        run = self.kin.get("run") or {}
        act = list((run.get("activation") or {}).values())
        return float(act[0]) if act else 0.10

    # ------------------------------------------------------------------ commands
    @command("Mixed model: a new session object of a dark model and a light model with a light fraction alpha, F_mix "
             "= F_dark + alpha (F_light - F_dark); more lights, each with its own fraction, are added with mixture_set "
             "new_light / add_light. It becomes the current mixed model (D / L on model rows, the Kinetic tab: "
             "phases, calc / residual views, Fcalc map, refinement; difference refinement of the lights takes its "
             "dark as reference). Without light a copy of the dark is made to refine into the light state. The dark "
             "defaults to the dark model of difference refinement, else the phase model of the difference maps "
             "(their F_dark is computed from it).",
             {"dark": ("integer", "model id of the dark state"), "light": ("integer", "model id of the light state"),
              "alpha": ("number", "light fraction, 0 to 1 (default: the kinetic run's activation, else 0.1)"),
              "new_light": ("boolean", "make a copy of the dark as the light model"),
              "name": ("string", "name shown in the Models list")})
    def mixture_new(self, dark=None, light=None, alpha=None, new_light=False, name=None):
        mid = self._mix_next
        mx = {"id": mid, "name": name or f"mixed model {mid}", "dark": None, "lights": [], "frozen_dark": True,
              "fcalc_map": None, "note": ""}
        prev = self.mix_current
        self._mix_configure(mx, dark=dark, add_light=light, alpha=alpha, new_light=new_light or light is None)
        self._mix_next += 1
        self.mixtures[mid] = mx
        self.mix_current = mid
        self.say(f"mixed model {mid} ({mx['name']}): dark {self.molecules[mx['dark']].name}, "
                 + ", ".join(f"light {self.molecules[c['mol']].name} α {100 * c['alpha']:.3g} %" for c in mx["lights"]))
        self._mix_changed(prev != mid)
        return self._mx_info(mx)

    @command("Mixed model: change one (default: the current). dark: its dark model. Lights (each with its own fraction): "
             "new_light adds a copy of the dark as a further light, add_light adds a model as a light, remove_light "
             "drops one (the model stays), light replaces one; alpha and freeze_light act on the light given as "
             "component (default: the first). freeze_dark / freeze_light: a frozen component does not change in "
             "difference refinement (default: the dark frozen, the lights refined). visible shows or hides all its "
             "models; current=true makes it the current mixed model.",
             {"mixture": ("string", "id or name (default: the current)"), "dark": ("integer", "model id"),
              "light": ("integer", "model id: replaces the component's model"),
              "component": ("integer", "model id of the light that alpha / freeze_light / light act on"),
              "alpha": ("number", "that light's fraction, 0 to 1 (the lights' sum at most 1)"),
              "new_light": ("boolean", "add a copy of the dark as a further light"),
              "add_light": ("integer", "add this model as a further light"),
              "remove_light": ("integer", "drop this light (the model stays)"),
              "name": ("string", ""), "visible": ("boolean", "show / hide its models"),
              "current": ("boolean", "make it the current mixed model"),
              "freeze_dark": ("boolean", ""), "freeze_light": ("boolean", "")})
    def mixture_set(self, mixture=None, dark=None, light=None, alpha=None, name=None, visible=None, current=None,
                    new_light=False, freeze_dark=None, freeze_light=None, component=None, add_light=None,
                    remove_light=None):
        mx = self._mixture(mixture)
        comp = self._light_of(mx, component)
        if freeze_dark is not None:
            mx["frozen_dark"] = bool(freeze_dark)
        if freeze_light is not None and comp is not None:
            comp["frozen"] = bool(freeze_light)
        switched = bool(current) and self.mix_current != mx["id"]
        if switched:
            self.mix_current = mx["id"]
        if name:
            mx["name"] = str(name)
        if remove_light is not None:
            c = self._light_of(mx, remove_light)
            if len(mx["lights"]) <= 1:
                raise ValueError(f"{mx['name']} needs a light (add another before removing this one)")
            mx["lights"].remove(c)
        changed = any(v is not None for v in (dark, light, alpha, add_light, remove_light)) or new_light
        if changed or switched:
            self._mix_configure(mx, dark=dark, light=light, component=comp, alpha=alpha, new_light=new_light,
                                add_light=add_light)
        if visible is not None:
            for i in [mx["dark"]] + [c["mol"] for c in mx["lights"]]:
                if i in self.molecules:
                    self.set_molecule(i, visible=bool(visible))
        self._mix_changed(switched or (changed and mx["id"] == self.mix_current), mx if changed else None)
        return self._mx_info(mx)

    @command("Mixed model: duplicate one (default: the current) as a new mixed model that shares its models (none is "
             "copied): the same dark and lights, fractions and freezes; the duplicate becomes current. E.g. to try "
             "other fractions, or to use the same models for another group.",
             {"mixture": ("string", "id or name (default: the current)"), "name": ("string", "default: '<name> (2)'")})
    def mixture_duplicate(self, mixture=None, name=None):
        src = self._mixture(mixture)
        names = {m["name"] for m in self.mixtures.values()}
        if name:
            if name in names:
                raise ValueError(f"there is a mixed model called {name!r} already")
        else:
            import re
            base = re.sub(r" \(\d+\)$", "", src["name"])     # a copy of "x (2)" is "x (3)", not "x (2) (2)"
            k = 2
            name = f"{base} ({k})"
            while name in names:
                k += 1
                name = f"{base} ({k})"
        mid = self._mix_next
        self._mix_next += 1
        mx = {"id": mid, "name": name, "dark": src["dark"], "lights": [dict(c) for c in src["lights"]],
              "frozen_dark": src.get("frozen_dark", True), "fcalc_map": None, "note": src.get("note", "")}
        order = {}                        # listed right after its source (the dark is drawn as lines already)
        for k, v in self.mixtures.items():
            order[k] = v
            if v is src:
                order[mid] = mx
        self.mixtures.clear()
        self.mixtures.update(order)
        prev = self.mix_current
        self.mix_current = mid
        self.say(f"mixed model {mid} ({name}): a duplicate of {src['name']}, sharing its models")
        self._mix_changed(prev != mid)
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

    @command("Mixed model: write it (default: the current) as one model with alternative conformers: where lights "
             "differ from the dark, the dark's conformers at occupancy x (1 - their alphas) and each light's as "
             "further altlocs at x its alpha (e.g. for refinement elsewhere or as a phase model). load=true opens it.",
             {"mixture": ("string", "id or name"), "path": ("string", "PDB or mmCIF file (default: <name>.pdb in the "
                                                                      "working directory)"),
              "load": ("boolean", "open the written model")})
    def mixture_write(self, mixture=None, path=None, load=False):
        mx = self._mixture(mixture)
        dark = self.molecules.get(mx["dark"])
        lights = [(self.molecules.get(c["mol"]), c["alpha"]) for c in mx["lights"]]
        if dark is None or any(m is None for m, _ in lights):
            raise ValueError(f"{mx['name']}: one of its models is closed")
        st, n = mixed_structure(dark.st, [(m.st, a) for m, a in lights])
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in mx["name"]).strip("_") or f"mixed_model_{mx['id']}"
        out = self._path(path) if path else os.path.join(self.workdir, f"{safe}.pdb")
        if out.endswith((".cif", ".mmcif")):
            st.make_mmcif_document().write_file(out)
        else:
            st.write_pdb(out)
        msg = (f"{mx['name']}: {n} residues as dark + light conformers ("
               + ", ".join(f"α {100 * a:.3g} %" for _, a in lights) + f") → {os.path.basename(out)}")
        self.say(msg)
        r = {"path": out, "residues_mixed": n, "message": msg}
        if load:
            r["mol"] = self.load_model(out, name=f"{mx['name']} (altlocs)")["mol"]
        return r

    # Kinetic tab: the current mixed model in the delay series
    @command("Kinetic: set up or change the current mixed model (as mixture_new / mixture_set): dark, light, alpha, "
             "new_light (adds a further light). See mixture_new.",
             {"dark": ("integer", "model id of the dark state"), "light": ("integer", "model id of the light state"),
              "alpha": ("number", "light fraction, 0 to 1"),
              "new_light": ("boolean", "add a copy of the dark as a further light")})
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
             "of its mixed model F_dark + sum alpha_i (F_light_i - F_dark) with the current coordinates (the observed "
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
        msg = (f"phases of {mx['name']} (α {100 * self._alpha_total(mx):.3g} % in {len(mx['lights'])} light"
               f"{'s' if len(mx['lights']) > 1 else ''}): mean phase shift {shift:.2f}° (weighted by |F_dark|) over "
               f"the {len(self._series(g))} maps of {g['name']} in {time.time() - t:.1f} s"
               if source == "mixture" else "phases of the phase model again")
        self.say("kinetic: " + msg)
        self.push_kinetic()
        return {"message": msg, "phase_shift": shift}

    @command("Kinetic: what a group's delay series maps show: observed (the data set's difference), calc (its mixed "
             "model's |F_mix| - |F_dark|, same weight and phases) or residual (observed - calc). Levels and traces "
             "follow.", {"view": ("string", "observed | calc | residual"),
                         "group": ("string", "id or name (default: the current group)")})
    def kinetic_series_view(self, view, group=None):
        if view not in VIEWS:
            raise ValueError(f"view is one of {', '.join(VIEWS)}")
        g = self._grp(group)
        if view != "observed" and self._group_mixture(g) is None:
            raise ValueError("calc and residual need a mixed model (mixture_new)")
        g["mix_view"] = view
        self._mix_apply()
        self.push_kinetic()
        return {"view": view, "group": g["name"]}

    @command("Kinetic: maps of a mixed model against one of a group's data sets, as map objects of their own (one of "
             "each kind per data set, updated when the mixed model changes): dcalc (Δcalc: the calculated difference "
             "|F_mix| - |F_dark|, with the observed difference's weight and phases), residual (Δobs - Δcalc) and "
             "fcalc (F_mix, scaled to the data, with its phases). Δcalc and residual take the series level in noise "
             "SD, so they compare with the data set's own difference map (Δobs). group / dataset / mixture as "
             "kinetic_refine.",
             {"kinds": ("array", "dcalc, residual, fcalc (default [dcalc])"),
              "group": ("string", "id or name (default: the current group)"),
              "dataset": ("string", "data set of that group (default: the one at its pointer)"),
              "mixture": ("string", "mixed model (default: the group's)"), "show": ("boolean", "show them (default true)")},
             view_only=True)
    def kinetic_target_maps(self, kinds=None, group=None, dataset=None, mixture=None, show=True):
        g, mx, ref, d, x = self._refine_target(group, dataset, mixture)
        made = []
        for kind in kinds or ["dcalc"]:
            if kind not in TARGET_MAPS:
                raise ValueError(f"kinds are {', '.join(TARGET_MAPS)}")
            xm = self._target_map(kind, g, mx, x)
            if show:
                xm.visible = True
            made.append({"map": xm.id, "kind": kind, "name": xm.name})
        self.push_maps()
        self.push_kinetic()
        return made

    @command("Kinetic: the Fcalc map (F_mix with its phases) of a group's data set: kinetic_target_maps kinds=[fcalc].",
             {"mixture": ("string", "id or name (default: the group's)"), "show": ("boolean", "show it (default true)"),
              "group": ("string", "id or name (default: the current group)"),
              "dataset": ("string", "data set of that group (default: the one at its pointer)")},
             view_only=True)
    def kinetic_fcalc_map(self, mixture=None, show=True, group=None, dataset=None):
        r = self.kinetic_target_maps(kinds=["fcalc"], group=group, dataset=dataset, mixture=mixture, show=show)
        return {"map": r[0]["map"]}

    # ------------------------------------------------------------------ internals
    def _light_of(self, mx, spec):
        """A light component of mx by its model id (None: the first)."""
        if spec is None:
            return mx["lights"][0] if mx["lights"] else None
        if isinstance(spec, dict):
            return spec
        c = next((c for c in mx["lights"] if c["mol"] == int(spec)), None)
        if c is None:
            raise ValueError(f"model {spec} is not a light of {mx['name']}")
        return c

    def _mix_configure(self, mx, dark=None, light=None, component=None, alpha=None, new_light=False, add_light=None):
        k = self.kin
        before = mx["dark"]
        if dark is not None:
            mx["dark"] = self.mol(int(dark)).id
        light_ids = [c["mol"] for c in mx["lights"]]
        if mx["dark"] not in self.molecules:     # the dark state of difference refinement, else the phase model
            avoid = set(light_ids) | ({int(add_light)} if add_light is not None else set())
            mx["dark"] = next((i for i in (self.dark_model, k["phase_model"]) if i in self.molecules
                               and i not in avoid), None) or self.mol().id
        a_new = None
        if alpha is not None:
            a_new = float(alpha)
            if not 0.0 < a_new <= 1.0:
                raise ValueError("alpha is a fraction between 0 and 1")
        comp = self._light_of(mx, component) if isinstance(component, (int, str)) else component
        if light is not None:
            mid = self.mol(int(light)).id
            if comp is None:
                mx["lights"].append({"mol": mid, "alpha": a_new or self._mix_default_alpha(), "frozen": False})
                comp = mx["lights"][-1]
            else:
                comp["mol"] = mid
        added = None
        if add_light is not None:
            mid = self.mol(int(add_light)).id
            if any(c["mol"] == mid for c in mx["lights"]):
                raise ValueError(f"model {mid} is a light of {mx['name']} already")
            added = {"mol": mid, "alpha": None, "frozen": False}
        if new_light:
            added = {"mol": self._mix_new_light(self.molecules[mx["dark"]], len(mx["lights"]) + 1), "alpha": None,
                     "frozen": False}
        if added is not None:
            added["alpha"] = a_new if a_new is not None else (self._mix_default_alpha() if not mx["lights"] else
                                                             min(0.05, max(0.0, 1.0 - self._alpha_total(mx)) / 2))
            mx["lights"].append(added)
        elif a_new is not None and comp is not None:
            comp["alpha"] = a_new
        mx["lights"] = [c for c in mx["lights"] if c["mol"] in self.molecules]
        if not mx["lights"]:
            mx["lights"].append({"mol": self._mix_new_light(self.molecules[mx["dark"]], 1),
                                 "alpha": a_new or self._mix_default_alpha(), "frozen": False})
        if any(c["mol"] == mx["dark"] for c in mx["lights"]):
            raise ValueError("a light and the dark must be different models")
        if self._alpha_total(mx) > 1.0 + 1e-9:
            raise ValueError(f"the lights' fractions add up to {100 * self._alpha_total(mx):.3g} % (at most 100 %)")
        pm = k["phase_model"]
        mx["note"] = (f"the difference maps' F_dark is computed from {self.molecules[pm].name}; the dark here is "
                      f"{self.molecules[mx['dark']].name}" if pm in self.molecules and mx["dark"] != pm else "")
        if before is not None and before != mx["dark"]:
            self._mix_restore_style(mx, before)
        d = self.molecules[mx["dark"]]
        if d.style != "lines":                   # drawn as lines under the lights; its own style comes back after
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
        if not (series_too or any(self._mix_active(g) for g in self.kin["groups"].values())):
            self._target_maps_update()           # _mix_apply does it otherwise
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

    def _mix_new_light(self, dark, n=1):
        cache = os.path.join(self.workdir, ".moorlight", "kinetic")
        os.makedirs(cache, exist_ok=True)
        path = os.path.join(cache, f"light_{time.strftime('%Y%m%d_%H%M%S')}_{dark.id}_{n}.pdb")
        dark.write(path)
        name = f"light{' ' + str(n) if n > 1 else ''} · {dark.name}"
        names = {m.name for m in self.molecules.values()}
        base, k = name, 2
        while name in names:                     # sessions find models by name: keep them apart
            name, k = f"{base} ({k})", k + 1
        r = self.load_model(path, name=name)
        self.say(f"model {r['mol']} is a copy of {dark.name} to refine into a light state (difference refinement "
                 "uses the dark as reference)")
        return r["mol"]

    def _mix_dfc(self, paths, mx):
        """sum_i alpha_i (F_light_i - F_dark), unscaled, of mixed model mx on the union of the reflections of these
        MTZs (sorted keys); the models' structure factors (TorchRef's ModelCollection) are cached while the models and
        the reflections stay the same, so a change of the fractions costs nothing."""
        mols = [self.molecules.get(mx["dark"])] + [self.molecules.get(c["mol"]) for c in mx["lights"]]
        if any(m is None for m in mols):
            raise ValueError(f"{mx['name']}: one of its models is closed")
        cache = os.path.join(self.workdir, ".moorlight", "kinetic")
        os.makedirs(cache, exist_ok=True)
        files = []
        for m in mols:
            p = os.path.join(cache, f"mixture_model_{m.id}.pdb")
            m.write(p)
            files.append(p)
        keys, d_min = [], None
        for p in sorted(set(paths)):
            mtz = gemmi.read_mtz_file(p)
            keys.append(hkl_keys(mtz.make_miller_array()))
            d_min = min(d_min or 99.0, float(mtz.resolution_high()))
        keys = np.unique(np.concatenate(keys))
        cifs = list(self.cif_paths)
        key = hashlib.sha1("|".join([*(_digest(f) for f in files), hashlib.sha1(keys.tobytes()).hexdigest(),
                                     *[_digest(c) for c in cifs if os.path.exists(c)]]).encode()).hexdigest()
        cache_d = getattr(self, "_mix_calcs", None)
        if cache_d is None:
            cache_d = self._mix_calcs = {}
        c = cache_d.get(key)
        if c is None:
            f = component_fcalcs(files, cifs, keys_hkl(keys), d_min)      # [dark, light 1, light 2, ...]
            if len(cache_d) > 8:
                cache_d.clear()
            c = cache_d[key] = {"keys": keys, "f": f}
        f = c["f"]
        dfc = sum(comp["alpha"] * (f[i + 1] - f[0]) for i, comp in enumerate(mx["lights"]))
        return c["keys"], dfc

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
                    shifts.append(write_mixture_mtz(x.base_path, dst, keys, dfc, 1.0, g["mix_phases"]))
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
        self._target_maps_update()
        self.push_maps()
        return shift

    def _target_map(self, kind, g, mx, x):
        """The map of a kind (TARGET_MAPS) of mixed model mx against series map x of group g: made, or updated in
        place (one per data set and kind)."""
        col, diff, label = TARGET_MAPS[kind]
        series = self._series_all()
        for s_ in series:
            if not getattr(s_, "base_path", None):
                s_.base_path = s_.path
        base = getattr(x, "base_path", None) or x.path
        keys, dfc = self._mix_dfc([s_.base_path for s_ in series], mx)
        path = os.path.join(os.path.dirname(base), f"target_g{g['id']}_m{mx['id']}.mtz")
        write_mixture_mtz(base, path, keys, dfc, 1.0, g["mix_phases"])
        w = x.f.split("*", 1)[1] if x.f and "*" in x.f else None
        f = (f"{col}*{w}" if w else col) if diff else col
        grid = map_from_mtz(gemmi.read_mtz_file(path), f, "PHDELWT" if diff else "PH_mix", self.sample_rate)
        d = self.kin["datasets"][x.kin_ds]
        name = (f"{label} · {d['name']} · {mx['name']} (α {' + '.join(f'{100 * c['alpha']:.3g}' for c in mx['lights'])}"
                f" %)")
        with self.lock:
            xm = next((m for m in self.maps.values() if getattr(m, "kin_refmap", None) == kind
                       and getattr(m, "target_ds", None) == d["id"]), None)
            if xm is None:
                xm = XMap(name, grid, "diff" if diff else "2fofc", mx["name"], f, "PHDELWT" if diff else "PH_mix")
                xm.kin_refmap, xm.target_ds = kind, d["id"]
                xm.resolution, xm.radius = x.resolution, x.radius
                if diff:
                    xm.visible = False
                self.maps[xm.id] = xm
            else:
                xm.set_base(grid)
                xm.name = name
            xm.target_group, xm.target_mix = g["id"], mx["id"]
            if diff:                     # the observed difference's noise: one level in noise SD for Δobs, Δcalc, residual
                xm.noise, xm.dark_rms = x.noise, getattr(x, "dark_rms", None)
                self._set_level(xm)
        return xm

    def _target_maps_update(self):
        """Every Δcalc / residual / Fcalc map again with its group's mixed model as it is now (a map whose data set,
        group or mixed model is gone is closed)."""
        for xm in [m for m in self.maps.values() if getattr(m, "kin_refmap", None)]:
            g = self.kin["groups"].get(getattr(xm, "target_group", None))
            mx = self._group_mixture(g) if g else None
            x = next((s_ for s_ in self._series_all() if s_.kin_ds == getattr(xm, "target_ds", None)), None)
            try:
                if g is None or mx is None or x is None:
                    raise ValueError("gone")
                self._target_map(xm.kin_refmap, g, mx, x)
            except Exception:
                with self.lock:
                    self._replace_map(xm)

    # ------------------------------------------------------------------ session file
    def _mixtures_to_manifest(self):
        out = []
        for mx in self.mixtures.values():
            ids = [mx["dark"]] + [c["mol"] for c in mx["lights"]]
            if all(i in self.molecules for i in ids):
                e = {"name": mx["name"], "dark": self.molecules[mx["dark"]].name,
                     "lights": [{"model": self.molecules[c["mol"]].name, "alpha": c["alpha"],
                                 **({"frozen": True} if c.get("frozen") else {})} for c in mx["lights"]]}
                if not mx.get("frozen_dark", True):
                    e["frozen_dark"] = False
                if mx["id"] == self.mix_current:
                    e["current"] = True
                out.append(e)
        return out

    def _mixtures_from_manifest(self, entries, errors):
        byname = lambda n: next((m.id for m in self.molecules.values() if m.name == n), None)  # noqa: E731
        current = None
        for e in entries or []:
            lights = e.get("lights") or ([{"model": e.get("light"), "alpha": e.get("alpha"),
                                           "frozen": (e.get("frozen") or {}).get("light", False)}] if e.get("light") else [])
            dark = byname(e.get("dark"))
            ids = [byname(c.get("model")) for c in lights]
            if dark is None or not lights or None in ids:
                missing = e.get("dark") if dark is None else next((c.get("model") for c, i in zip(lights, ids) if i is None), "light")
                errors.append(f"mixed model {e.get('name')}: no model {missing}")
                continue
            try:
                info = self.mixture_new(dark=dark, light=ids[0], alpha=lights[0].get("alpha"), name=e.get("name"))
                mx = self.mixtures[info["id"]]
                for c, i in zip(lights[1:], ids[1:]):
                    mx["lights"].append({"mol": i, "alpha": float(c.get("alpha") or 0.05), "frozen": False})
                for c, comp in zip(lights, mx["lights"]):
                    comp["frozen"] = bool(c.get("frozen"))
                mx["frozen_dark"] = bool(e.get("frozen_dark", (e.get("frozen") or {}).get("dark", True)))
            except Exception as ex:
                errors.append(f"mixed model {e.get('name')}: {ex}")
                continue
            if e.get("current"):
                current = info["id"]
        if current is not None or entries:
            if current is not None:
                self.mix_current = current
            self._mix_changed(True)
