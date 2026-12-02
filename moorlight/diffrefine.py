"""Difference refinement of a mixed model against a group of data sets (Kinetic tab, Refine).

Reciprocal space is TorchRef's collection difference refinement (``torchref.cli.collection_difference_refine``):
the mixed model's dark and light models in a ModelCollection with fractions (1 - alpha, alpha), the group's
reference (dark data) and the data set at the series pointer (light data) in a DatasetCollection scaled jointly, a
CollectionScaler, and TorchRef's loss state (difference target, the light's geometry and ADP restraints, dark/light
coordinate similarity), optimised in TorchRef's blocks (difference weight schedule 5, 3, 2; L-BFGS; solvent and scale
refitted after each block). Moorlight chooses what refines: the mixed model's unfrozen components (the light; the dark
too when it is not frozen, then with its own geometry and ADP restraints and the absolute ML target on the data), the
parameter types (xyz, B, occupancy), the atoms (a subset) and alpha.

Real space is Moorlight's real-space difference target (rsr.RSRJob): the light fitted to the observed difference map
of that data set (dark reference: the mixed model's dark), live as any real-space refinement.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import warnings

import gemmi
import numpy as np

from . import recip
from .commands import command

PARAMS = {"xyz": ("xyz",), "b": ("adp", "u"), "occupancy": ("occupancy",)}
SUBSETS = ("labelled", "residues", "near", "all")


def _keys_of(model):
    cols = model.ctx.topology.columns()
    return [(str(c), int(n), str(ic or "").strip(), str(nm), str(al or "").strip())
            for c, n, ic, nm, al in zip(cols["chain"], cols["resseq"], cols["icode"], cols["name"], cols["altloc"])]


class DiffRefinement:
    """TorchRef's collection difference refinement of one dark / light pair of models against one dark / light pair
    of data sets, with Moorlight's choice of what refines (see the module doc)."""

    def __init__(self, dark_mol, light_mol, alpha, dark_data, light_data, cifs=(), *, d_min=None, refine_dark=False,
                 refine_light=True, params=("xyz",), refine_alpha=False, subset=None, similarity=1.0,
                 schedule=(5.0, 3.0, 2.0)):
        import torch
        from torchref.cli.collection_difference_refine import (DEFAULT_TARGET_WEIGHTS, setup_dataset_collection,
                                                                setup_loss_state, setup_model_collection,
                                                                setup_scaler)
        from torchref.refinement.targets import TotalADPTarget, TotalGeometryTarget

        self.t0 = time.time()
        self.schedule = tuple(float(w) for w in schedule)
        self.mols = {"dark": dark_mol, "light": light_mol}
        self.refining = [c for c, on in (("dark", refine_dark), ("light", refine_light)) if on]
        if not self.refining and not refine_alpha:
            raise ValueError("nothing to refine: both components are frozen and alpha is not refined")
        self.types = [t for p in params for t in PARAMS[p]]
        self.refine_alpha = refine_alpha
        self.device = torch.device("cpu")
        tmp = []
        try:
            for m in (dark_mol, light_mol):
                fd, p = tempfile.mkstemp(suffix=".pdb", prefix="moorlight_diff_")
                os.close(fd)
                m.write(p)
                tmp.append(p)
            with recip._lock, recip._torchref_default_device(self.device), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dc = setup_dataset_collection(dark_data[0], light_data[0], d_min, "cpu",
                                              column_names_dark=recip.column_names(*dark_data),
                                              column_names_light=recip.column_names(*light_data))
                res = d_min or min(dc["dark"].d_min, dc["light"].d_min)
                mc = setup_model_collection(tmp[0], tmp[1], [1.0 - alpha, alpha], list(cifs) or None, res, "cpu")
                scaler = setup_scaler(dc, mc, "cpu")
                tw = dict(DEFAULT_TARGET_WEIGHTS)
                tw.update({"xray/difference": self.schedule[0], "xray/difference_sd": 0.0, "similarity": similarity})
                state = setup_loss_state(dc, mc, scaler, tw, "cpu")
                model_dark, model_light = mc.base_models[0], mc.base_models[1]
                if refine_dark:          # the dark against its own data, with its own restraints
                    state.register_target("geometry_dark", TotalGeometryTarget(model_dark))
                    state.register_target("adp_dark", TotalADPTarget(model_dark))
                    state.set_weights({"xray/ml": 1.0, "geometry_dark": 1.0, "adp_dark": 1.0})
                self.models = {"dark": model_dark, "light": model_light}
                self.maps = {}
                self.n_moving = {"dark": 0, "light": 0}
                for comp, m in self.models.items():
                    lut = {k: i for i, k in enumerate(self.mols[comp].keys)}
                    tr_to_mol = np.array([lut.get(k, -1) for k in _keys_of(m)])
                    if (tr_to_mol < 0).any():
                        raise RuntimeError(f"{comp}: TorchRef atoms not found in the model")
                    self.maps[comp] = tr_to_mol
                    if comp not in self.refining:
                        m.freeze_all()
                        continue
                    sel = subset.get(comp) if subset else None
                    want = torch.ones(m.n_atoms, dtype=torch.bool)
                    if sel is not None:
                        s = set(int(i) for i in sel)
                        want = torch.tensor([int(j) in s for j in tr_to_mol], dtype=torch.bool)
                    self.n_moving[comp] = int(want.sum())
                    for t in m.PARAM_TYPES:
                        if t in self.types:
                            natural = getattr(m, f"{t}_mask", torch.ones(m.n_atoms, dtype=torch.bool))
                            getattr(m, t).update_refinable_mask(natural.to(torch.bool) & want)
                        else:
                            m.freeze(t)
                mixed = mc["light"]
                (mixed.unfreeze_fractions if refine_alpha else mixed.freeze_fractions)()
                params_ = []
                for comp in self.refining:
                    params_ += self.models[comp].parameters_of_types(self.types)
                if refine_alpha:
                    params_ += list(mc.fraction_parameters())
                if not params_:
                    raise ValueError("nothing to refine in that subset")
                refresh = getattr(state, "refresh_loss_leaves", None)
                if callable(refresh):
                    refresh()
                self.dc, self.mc, self.scaler, self.state, self.params = dc, mc, scaler, state, params_
                self.r0 = self.rfactors(locked=True)
                self.alpha0 = self.alpha()
        finally:
            for p in tmp:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        self.build_time = time.time() - self.t0

    def rfactors(self, locked=False):
        from torchref.cli.collection_difference_refine import compute_rfactors

        import contextlib
        with (contextlib.nullcontext() if locked else recip._lock):
            rd = compute_rfactors(self.mc.dark_model, self.dc["dark"], self.scaler)
            rl = compute_rfactors(self.mc["light"], self.dc["light"], self.scaler)
        return {"dark": [float(rd[0]), float(rd[1])], "light": [float(rl[0]), float(rl[1])]}

    def alpha(self):
        return float(self.mc["light"].fractions[1].detach().cpu())

    def run(self, cycles=1, nsteps=2, max_iter=100, on_block=None, cancelled=lambda: False):
        from torchref.cli.collection_difference_refine import optimize_lbfgs

        n = cycles * len(self.schedule)
        k = 0
        for _ in range(cycles):
            for w in self.schedule:
                if cancelled():
                    return k
                with recip._lock, recip._torchref_default_device(self.device), warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.state.set_weights({"xray/difference": w})
                    optimize_lbfgs(self.state, self.params, max_iter=max_iter, nsteps=nsteps, n_clean=2)
                    self.scaler.update_solvent()
                    self.scaler.refine_lbfgs_joint()
                k += 1
                if on_block:
                    on_block(k, n)
        return k

    def values(self, comp):
        """Refined coordinates, B and occupancies of a component, in its molecule's atom order (index arrays)."""
        import torch
        m = self.models[comp]
        with torch.no_grad():
            xyz = m.xyz().detach().cpu().numpy().astype(float)
            b = m.adp().detach().cpu().numpy().astype(float)
            occ = m.occupancy().detach().cpu().numpy().astype(float)
        return self.maps[comp], xyz, b, occ

    def apply(self, comp):
        """Write the component's refined values into its molecule (the caller checkpointed it)."""
        mol = self.mols[comp]
        idx, xyz, b, occ = self.values(comp)
        pos = {mol.keys[j]: i for i, j in enumerate(idx)}
        do_b, do_occ = "adp" in self.types, "occupancy" in self.types
        start = mol.xyz.copy()
        for ch in mol.st[0]:
            for res in ch:
                for at in res:
                    i = pos.get(mol.atom_key(ch, res, at))
                    if i is None:
                        continue
                    at.pos = gemmi.Position(*map(float, xyz[i]))
                    if do_b and np.isfinite(b[i]):
                        at.b_iso = float(b[i])
                    if do_occ and np.isfinite(occ[i]):
                        at.occ = float(occ[i])
        mol.rebuild()
        moved = np.linalg.norm(mol.xyz - start, axis=1) if len(start) == len(mol.xyz) else np.zeros(0)
        return float(moved.max()) if len(moved) else 0.0


class DiffRefineMixin:
    """Kinetic tab, Refine: the current group's mixed model against the group's data."""

    def _diffrefine_init(self):
        self._drf = None                 # {"job": DiffRefinement or None, "thread", "cancel", ...}
        self.kin["refine"] = None        # state for the panel

    def _subset(self, mol, subset, radius):
        """Molecule indices of the subset, from the labelled atoms (matched by atom / residue on any molecule)."""
        if subset == "all":
            return None
        lab = []
        for mid, i in self.view.get("labelled") or []:
            m = self.molecules.get(int(mid))
            if m is not None and 0 <= int(i) < len(m.keys):
                lab.append(m.keys[int(i)])
        if not lab:
            raise ValueError("no labelled atoms: click the atoms (or a residue's atoms) to refine, or subset=all")
        if subset == "labelled":
            names = {k[:4] for k in lab}
            return [j for j, k in enumerate(mol.keys) if k[:4] in names]
        res = {k[:3] for k in lab}
        if subset == "near":
            res = mol.neighbours_of_residues(res, float(radius))
        return [j for j, k in enumerate(mol.keys) if k[:3] in res]

    def _refine_target(self):
        g = self._grp()
        mx = self._group_mixture(g)
        if mx is None:
            raise ValueError("the current group has no mixed model (mixture_new, or its group's mixed model)")
        dark, light = self.molecules.get(mx["dark"]), self.molecules.get(mx["light"])
        if dark is None or light is None:
            raise ValueError(f"{mx['name']}: its dark or light model is closed")
        ref = self._group_ref(g)
        series = self._series(g)
        if ref is None or not series:
            raise ValueError(f"group {g['name']} needs a reference and a difference map (kinetic_difference_maps)")
        x = series[self._current(series, g) or 0]
        d = self.kin["datasets"][x.kin_ds]
        return g, mx, dark, light, ref, d, x

    @command("Kinetic: difference-refine the current group's mixed model against the group's data: its reference (dark "
             "data) and the data set at the series pointer (light data). space 'reciprocal': TorchRef's collection "
             "difference refinement (difference target, geometry and ADP restraints, dark/light similarity; blocks "
             "with difference weights 5, 3, 2, scale and solvent refitted after each), in the background; "
             "kinetic_refine_accept / kinetic_refine_reject afterwards. space 'real': the light fitted to the observed "
             "difference map of that data set (live; accept / reject as any refinement). params: xyz, b, occupancy "
             "(b and occupancy reciprocal only); alpha=true refines the light fraction (reciprocal only). subset: "
             "labelled (the labelled atoms), residues (their residues), near (residues within radius Å of them) or "
             "all. The mixed model's frozen components (mixture_set freeze) do not change; by default the dark is "
             "frozen.",
             {"space": ("string", "reciprocal (default) or real"),
              "params": ("array", "xyz, b, occupancy (default [xyz])"), "alpha": ("boolean", "refine alpha"),
              "subset": ("string", "labelled, residues (default), near or all"),
              "radius": ("number", "Å for subset near (default 5)"),
              "cycles": ("integer", "macro-cycles of the weight schedule (default 1)"),
              "wait": ("boolean", "return when done (reciprocal)")})
    def kinetic_refine(self, space="reciprocal", params=None, alpha=False, subset="residues", radius=5.0, cycles=1,
                       wait=False):
        if self._drf and self._drf.get("thread") and self._drf["thread"].is_alive():
            raise ValueError("a difference refinement is running (kinetic_refine_cancel)")
        if self.kin.get("refine") and self.kin["refine"].get("pending"):
            raise ValueError("accept or reject the last difference refinement first")
        self._require_no_rsr()
        params = [p.lower() for p in (params or ["xyz"])]
        for p in params:
            if p not in PARAMS:
                raise ValueError(f"params are {', '.join(PARAMS)}")
        if subset not in SUBSETS:
            raise ValueError(f"subset is one of {', '.join(SUBSETS)}")
        g, mx, dark, light, ref, d, x = self._refine_target()
        frozen = mx.setdefault("frozen", {"dark": True, "light": False})
        refine_dark, refine_light = not frozen.get("dark", True), not frozen.get("light", False)
        info = {"space": space, "group": g["name"], "mixture": mx["name"], "dark_data": ref["name"],
                "light_data": d["name"], "params": params, "alpha_refined": bool(alpha), "subset": subset,
                "components": [c for c, on in (("dark", refine_dark), ("light", refine_light)) if on]}
        if space == "real":
            return self._refine_real(mx, dark, light, d, x, subset, radius, info, refine_dark)
        if space != "reciprocal":
            raise ValueError("space is reciprocal or real")
        subsets = {}
        for comp, mol, on in (("dark", dark, refine_dark), ("light", light, refine_light)):
            if on:
                subsets[comp] = self._subset(mol, subset, radius)
        st = self.kin["refine"] = {**info, "running": True, "pending": False, "block": 0, "blocks": 3 * int(cycles),
                                   "message": "setting up TorchRef's difference refinement…", "r0": None, "r": None,
                                   "alpha0": mx["alpha"], "alpha": mx["alpha"], "started": time.time()}
        self._drf = {"cancel": False, "mols": [m for c, m in (("dark", dark), ("light", light)) if c in info["components"]],
                     "mx": mx["id"]}
        for m in self._drf["mols"]:
            m.checkpoint()                           # reject = undo
        self.push_kinetic()

        def work():
            try:
                job = DiffRefinement(dark, light, mx["alpha"], (ref["path"], ref["columns"]), (d["path"], d["columns"]),
                                     list(self.cif_paths), d_min=self.kin["d_min"], refine_dark=refine_dark,
                                     refine_light=refine_light, params=params, refine_alpha=bool(alpha),
                                     subset=subsets)
                self._drf["job"] = job
                st["r0"] = job.r0
                st["moving"] = job.n_moving
                st["message"] = (f"refining {', '.join(f'{n} atoms of the {c}' for c, n in job.n_moving.items() if n)}"
                                 f"{' and alpha' if alpha else ''} (set up in {job.build_time:.0f} s)")
                self.push_kinetic()

                def block(k, n):
                    st["block"], st["blocks"] = k, n
                    st["r"] = job.rfactors()
                    st["alpha"] = job.alpha()
                    with self.lock:
                        for c in info["components"]:
                            st.setdefault("shift", {})[c] = job.apply(c)
                            self.push_model(job.mols[c])
                    st["message"] = (f"block {k}/{n}: R light {st['r']['light'][0]:.4f} / free {st['r']['light'][1]:.4f}"
                                     + (f", α {100 * st['alpha']:.2f} %" if alpha else ""))
                    self.push_kinetic()

                job.run(cycles=int(cycles), on_block=block, cancelled=lambda: self._drf["cancel"])
                st["pending"] = True
                r0, r = st["r0"], st["r"] or st["r0"]
                st["message"] = (f"done in {time.time() - st['started']:.0f} s: R light {r0['light'][0]:.4f} → "
                                 f"{r['light'][0]:.4f}, free {r0['light'][1]:.4f} → {r['light'][1]:.4f}"
                                 + (f", α {100 * st['alpha0']:.2f} → {100 * st['alpha']:.2f} %" if alpha else "")
                                 + "; accept or reject")
            except Exception as e:
                st["message"] = f"failed: {type(e).__name__}: {e}"
                for m in self._drf["mols"]:
                    if m.undo():
                        self.push_model(m)
                st["pending"] = False
            st["running"] = False
            self.push_kinetic()
            self.say("kinetic refine: " + st["message"])

        th = threading.Thread(target=work, daemon=True, name="kinetic-diff-refine")
        self._drf["thread"] = th
        th.start()
        if wait:
            self.lock.release()
            try:
                th.join()
            finally:
                self.lock.acquire()
        return dict(st)

    def _refine_real(self, mx, dark, light, d, x, subset, radius, info, refine_dark):
        from .maps import XMap
        from .rsr import RSRJob

        if mx.get("frozen", {}).get("light", False):
            raise ValueError("real space refines the light: it is frozen")
        path = x.path
        col = "dF" + ("*" + x.f.split("*", 1)[1] if x.f and "*" in x.f else "")
        obs = XMap.from_mtz(gemmi.read_mtz_file(path), col, "PHDELWT", "diff", f"observed {d['name']}", "refine",
                            self.sample_rate)
        idx = self._subset(light, subset, radius)
        idx = list(range(len(light.keys))) if idx is None else idx
        job = RSRJob(light, None, idx, weight=self.rsr_weight, cif_paths=self.cif_paths, nonbonded=self.rsr_nonbonded,
                     diff_map=obs, diff_weight=self.rsr_diff_weight, dark_mol=dark)
        job.space = "real"
        self.rsr = job
        self.broadcast({"type": "rsr_start", "mol": light.id, "idx": job.moving_mol.tolist(), "altloc": job.altloc,
                        "space": "real"})
        self.rsr_thread = threading.Thread(target=self._rsr_loop, args=(job,), daemon=True)
        self.rsr_thread.start()
        self.kin["refine"] = {**info, "running": False, "pending": True, "live": True,
                              "message": f"real space: {len(job.moving_mol)} atoms of {light.name} fitted to the observed "
                                         f"difference of {d['name']}" + (" (the dark refines in reciprocal space only)"
                                                                          if refine_dark else "")
                                         + "; accept or reject"}
        self.push_kinetic()
        self.say("kinetic refine: " + self.kin["refine"]["message"])
        return dict(self.kin["refine"])

    @command("Kinetic: keep the difference refinement's result (alpha too when it was refined); the mixed model's calc "
             "and residual views follow.", {})
    def kinetic_refine_accept(self):
        st = self.kin.get("refine")
        if not st or not st.get("pending"):
            return "nothing to accept"
        if st.get("live"):
            r = self.accept_refinement()
        else:
            if st.get("alpha_refined") and self._drf and self._drf.get("mx") in self.mixtures:
                self.mixtures[self._drf["mx"]]["alpha"] = float(st["alpha"])
                self.push_mixtures()
            r = st["message"]
        self.kin["refine"] = {**st, "pending": False, "message": "accepted: " + st["message"].replace("; accept or reject", "")}
        self._drf = None
        self._mix_apply()                 # calc / residual from the refined light
        self.push_kinetic()
        return r

    @command("Kinetic: discard the difference refinement (the models go back to before it).", {})
    def kinetic_refine_reject(self):
        st = self.kin.get("refine")
        if not st or not st.get("pending"):
            return "nothing to reject"
        if st.get("live"):
            self.reject_refinement()
        else:
            for m in (self._drf or {}).get("mols", []):
                if m.undo():
                    self.push_model(m)
        self.kin["refine"] = {**st, "pending": False, "message": "rejected"}
        self._drf = None
        self.push_kinetic()
        return "rejected"

    @command("Kinetic: stop a running difference refinement after the current block (its result can be accepted or "
             "rejected).", {})
    def kinetic_refine_cancel(self):
        if self._drf:
            self._drf["cancel"] = True
        return "ok"

    @command("Kinetic: show the current group's residual maps (observed minus its mixed model's calculated difference) "
             "at the series pointer, or back to the observed (residual=false).",
             {"residual": ("boolean", "default true")}, view_only=True)
    def kinetic_residual(self, residual=True):
        self.kinetic_series_view("residual" if residual else "observed")
        series = self._series()
        if series:
            self.kinetic_series(index=self._current(series) or 0)
        return {"view": "residual" if residual else "observed"}
