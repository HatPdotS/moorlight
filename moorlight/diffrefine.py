"""Difference refinement of a mixed model against a group of data sets (Kinetic tab, Refine).

Reciprocal space is TorchRef's collection difference refinement (``torchref.cli.collection_difference_refine``):
the mixed model's dark and light models in a ModelCollection with fractions (1 - sum alpha_i, alpha_1, ...), the group's
reference (dark data) and the data set at the series pointer (light data) in a DatasetCollection scaled jointly, a
CollectionScaler, and TorchRef's loss state (difference target, the light's geometry and ADP restraints, dark/light
coordinate similarity), optimised in TorchRef's blocks (difference weight schedule 5, 3, 2; L-BFGS; solvent and scale
refitted after each block); every further light gets the same geometry, ADP and similarity restraints. Moorlight
chooses what refines: the mixed model's unfrozen components (the lights; the dark too when it is not frozen, then with
its own geometry and ADP restraints and the absolute ML target on the data), the parameter types (xyz, B, occupancy),
the atoms (a subset) and the fractions.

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
    """TorchRef's collection difference refinement of a dark model and its lights against one dark / light pair of
    data sets, with Moorlight's choice of what refines (see the module doc). lights: [(molecule, alpha, refine)]."""

    def __init__(self, dark_mol, lights, dark_data, light_data, cifs=(), *, d_min=None, refine_dark=False,
                 params=("xyz",), refine_alpha=False, subset=None, similarity=1.0, schedule=(5.0, 3.0, 2.0)):
        import torch
        from torchref.cli._common import load_model
        from torchref.cli.collection_difference_refine import (DEFAULT_TARGET_WEIGHTS, setup_dataset_collection,
                                                                setup_loss_state, setup_scaler)
        from torchref.model.model_collection import ModelCollection
        from torchref.refinement.targets import TotalADPTarget, TotalGeometryTarget
        from torchref.refinement.targets.similarity import CoordinateSimilarityTarget

        self.t0 = time.time()
        self.schedule = tuple(float(w) for w in schedule)
        self.comps = ["dark"] + [f"light{i + 1}" for i in range(len(lights))]
        self.mols = dict(zip(self.comps, [dark_mol] + [m for m, _, _ in lights]))
        self.refining = (["dark"] if refine_dark else []) + [c for c, (_, _, on) in zip(self.comps[1:], lights) if on]
        if not self.refining and not refine_alpha:
            raise ValueError("nothing to refine: every component is frozen and the fractions are not refined")
        self.types = [t for p in params for t in PARAMS[p]]
        self.refine_alpha = refine_alpha
        self.device = torch.device("cpu")
        alphas = [float(a) for _, a, _ in lights]
        tmp = []
        try:
            for m in self.mols.values():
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
                cif = list(cifs) or None
                mc = ModelCollection([load_model(p, max_res=res, device="cpu", cif=cif) for p in tmp], dark_key="dark")
                mc.add_dark()
                mc.add_timepoint("light", fractions=[1.0 - sum(alphas)] + alphas)
                scaler = setup_scaler(dc, mc, "cpu")
                tw = dict(DEFAULT_TARGET_WEIGHTS)
                tw.update({"xray/difference": self.schedule[0], "xray/difference_sd": 0.0, "similarity": similarity})
                state = setup_loss_state(dc, mc, scaler, tw, "cpu")        # restraints of the first light
                self.models = dict(zip(self.comps, mc.base_models))
                extra = {}
                for c in self.comps[2:]:                                    # the same for every further light
                    state.register_target(f"geometry_{c}", TotalGeometryTarget(self.models[c]))
                    state.register_target(f"adp_{c}", TotalADPTarget(self.models[c]))
                    state.register_target(f"similarity_{c}", CoordinateSimilarityTarget(
                        model_dark=self.models["dark"], model_light=self.models[c], alpha=2.0))
                    extra.update({f"geometry_{c}": 1.0, f"adp_{c}": 1.0, f"similarity_{c}": similarity})
                if refine_dark:          # the dark against its own data, with its own restraints
                    state.register_target("geometry_dark", TotalGeometryTarget(self.models["dark"]))
                    state.register_target("adp_dark", TotalADPTarget(self.models["dark"]))
                    extra.update({"xray/ml": 1.0, "geometry_dark": 1.0, "adp_dark": 1.0})
                if extra:
                    state.set_weights(extra)
                self.maps = {}
                self.n_moving = {c: 0 for c in self.comps}
                for comp, m in self.models.items():
                    lut = {k: i for i, k in enumerate(self.mols[comp].keys)}
                    tr_to_mol = np.array([lut.get(k, -1) for k in _keys_of(m)])
                    if (tr_to_mol < 0).any():
                        raise RuntimeError(f"{comp}: TorchRef atoms not found in the model")
                    self.maps[comp] = tr_to_mol
                    if comp not in self.refining:
                        m.freeze_all()
                        continue
                    sel = subset.get(self.mols[comp].id) if subset else None
                    want = torch.ones(m.n_atoms, dtype=torch.bool)
                    if sel is not None:
                        s_ = set(int(i) for i in sel)
                        want = torch.tensor([int(j) in s_ for j in tr_to_mol], dtype=torch.bool)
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
                self.alphas0 = self.alphas()
        finally:
            for p in tmp:
                try:
                    os.unlink(p)
                except OSError:
                    pass
        self.build_time = time.time() - self.t0

    def rfactors(self, locked=False):
        import contextlib

        from torchref.cli.collection_difference_refine import compute_rfactors

        with (contextlib.nullcontext() if locked else recip._lock):
            rd = compute_rfactors(self.mc.dark_model, self.dc["dark"], self.scaler)
            rl = compute_rfactors(self.mc["light"], self.dc["light"], self.scaler)
        return {"dark": [float(rd[0]), float(rd[1])], "light": [float(rl[0]), float(rl[1])]}

    def alphas(self):
        return [float(v) for v in self.mc["light"].fractions[1:].detach().cpu()]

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


EXTRAPOLATED = (("shrunk", "FWT", "PHWT"), ("phased", "2FEXT_PHASED-Fc", "PHFEXT_PHASED"),
                ("scalar", "2FEXT_SCALAR-Fc", "PHFEXT_SCALAR"))


def write_extrapolated(dark_mol, light_mol, alpha, dark_data, light_data, cifs, out, d_min=None):
    """TorchRef's extrapolated light-state maps (torchref.cli.collection_difference_refine.write_results_mtz with the
    dark / light ModelCollection at fractions (1 - alpha, alpha) and its joint scaler, all columns): FWT / PHWT (the
    extrapolated amplitudes shrunk toward Fo_dark by each reflection's signal fraction), 2FEXT_PHASED-Fc (phase-aware,
    unshrunk) and 2FEXT_SCALAR-Fc ((Fo_light - (1 - alpha) Fo_dark) / alpha), each 2 Fext - Fc with its own scale fit;
    with the difference columns on the dark model's phases. Returns TorchRef's diagnostics."""
    import torch
    from torchref.cli.collection_difference_refine import (setup_dark_scaler, setup_dataset_collection,
                                                            setup_model_collection, setup_scaler, write_results_mtz)

    tmp = []
    try:
        for m in (dark_mol, light_mol):
            fd, p = tempfile.mkstemp(suffix=".pdb", prefix="moorlight_extr_")
            os.close(fd)
            m.write(p)
            tmp.append(p)
        with recip._lock, recip._torchref_default_device(torch.device("cpu")), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dc = setup_dataset_collection(dark_data[0], light_data[0], d_min, "cpu",
                                          column_names_dark=recip.column_names(*dark_data),
                                          column_names_light=recip.column_names(*light_data))
            res = d_min or min(dc["dark"].d_min, dc["light"].d_min)
            mc = setup_model_collection(tmp[0], tmp[1], [1.0 - alpha, alpha], list(cifs) or None, res, "cpu")
            joint = setup_scaler(dc, mc, "cpu")
            dark_scaler = setup_dark_scaler(mc.base_models[0], dc["dark"], "cpu")
            part = out + ".part"
            with torch.no_grad():
                diag = write_results_mtz(dc, mc.base_models[0], dark_scaler, part, mc=mc, joint_scaler=joint,
                                         all_columns=True)
            os.replace(part, out)
        return diag or {}
    finally:
        for p in tmp:
            try:
                os.unlink(p)
            except OSError:
                pass


COMPONENT_PHASES = {"FCOMP": "PHCOMP", "DFCOMP": "PHDFCOMP", "FC_K": "PHC_K"}


def write_component_maps(dark_mol, lights, k, dark_data, light_data, cifs, out, d_min=None):
    """The map of one light state of a mixed model on its own (TorchRef's pieces: the jointly scaled data sets, the
    ModelCollection of the dark and the lights at fractions (1 - sum alpha, alpha_1, ...), the CollectionScaler):

        F_k = (|Fo_light| e^{i phi_mix} - w_dark |Fo_dark| e^{i phi_dark} - sum_{i != k} w_i Fc_i) / w_k

    with phi_mix, phi_dark the phases of the scaled mixed and dark models and Fc_i each other light scaled alone
    (forward_mixed(F_i, e_i); the scaled components add up to the scaled mixture). The observed dark stands for the
    dark state, so the dark model's own errors cancel; for one light this is TorchRef's phase-aware extrapolation.
    Writes FCOMP / PHCOMP (F_k), DFCOMP / PHDFCOMP (F_k - Fc_k: where the light's model and its data disagree) and
    FC_K / PHC_K (Fc_k). lights: [(molecule, alpha)]; k: index of the light (0-based)."""
    import torch
    from torchref.cli._common import load_model
    from torchref.cli.collection_difference_refine import setup_dataset_collection, setup_scaler
    from torchref.model.model_collection import ModelCollection

    tmp = []
    try:
        for m in [dark_mol] + [m for m, _ in lights]:
            fd, p = tempfile.mkstemp(suffix=".pdb", prefix="moorlight_comp_")
            os.close(fd)
            m.write(p)
            tmp.append(p)
        alphas = [float(a) for _, a in lights]
        with recip._lock, recip._torchref_default_device(torch.device("cpu")), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dc = setup_dataset_collection(dark_data[0], light_data[0], d_min, "cpu",
                                          column_names_dark=recip.column_names(*dark_data),
                                          column_names_light=recip.column_names(*light_data))
            res = d_min or min(dc["dark"].d_min, dc["light"].d_min)
            mc = ModelCollection([load_model(p, max_res=res, device="cpu", cif=list(cifs) or None) for p in tmp],
                                 dark_key="dark")
            mc.add_dark()
            mc.add_timepoint("light", fractions=[1.0 - sum(alphas)] + alphas)
            scaler = setup_scaler(dc, mc, "cpu")
            data_dark, data_light = dc["dark"], dc["light"]
            hkl_all = data_dark.hkl
            fo_d, _ = data_dark.get_corrected_data()
            fo_l, _ = data_light.get_corrected_data()
            mask = data_dark.masks().to(torch.bool) & data_light.masks().to(torch.bool)
            with torch.no_grad():
                w = mc["light"].fractions.detach()
                n = len(mc.base_models)

                def alone(i):
                    e = torch.zeros(n, dtype=w.dtype)
                    e[i] = 1.0
                    return scaler.forward_mixed(mc.base_models[i](hkl_all), e)[mask]

                f_dark = scaler.forward_mixed(mc.dark_model(hkl_all), mc.dark_model.fractions)[mask]
                f_mix = scaler.forward_mixed(mc["light"](hkl_all), w)[mask]
                obs_l = fo_l[mask] * torch.exp(1j * torch.angle(f_mix))
                obs_d = fo_d[mask] * torch.exp(1j * torch.angle(f_dark))
                others = sum((w[i + 1] * alone(i + 1) for i in range(len(lights)) if i != k),
                             torch.zeros_like(obs_l))
                fc_k = alone(k + 1)
                f_k = (obs_l - w[0] * obs_d - others) / w[k + 1]
            hkl = hkl_all[mask].cpu().numpy()
            cols = {"FCOMP": f_k, "DFCOMP": f_k - fc_k, "FC_K": fc_k}
        src = gemmi.read_mtz_file(light_data[0])             # cell and space group of the light data
        mtz = gemmi.Mtz(with_base=True)
        mtz.spacegroup = src.spacegroup
        mtz.set_cell_for_all(src.cell)
        mtz.add_dataset("component")
        data = [hkl.astype(np.float32)]
        for label, v in cols.items():
            v = v.cpu().numpy()
            mtz.add_column(label, "F")
            mtz.add_column(COMPONENT_PHASES[label], "P")
            data += [np.abs(v)[:, None].astype(np.float32), np.degrees(np.angle(v))[:, None].astype(np.float32)]
        mtz.set_data(np.hstack(data))
        mtz.update_reso()
        part = out + ".part"
        mtz.write_to_file(part)
        os.replace(part, out)
        return {"reflections": int(len(hkl)), "fractions": [float(x) for x in w]}
    finally:
        for p in tmp:
            try:
                os.unlink(p)
            except OSError:
                pass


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

    def _refine_target(self, group=None, dataset=None, mixture=None):
        """The group (default: the current one), the light data set (default: the one at its pointer), its reference
        and the mixed model (default: the group's; another one given becomes the group's, so its calc / residual and
        phases follow the refinement)."""
        g = self._grp(group)
        if mixture not in (None, "", "0", 0):
            mx = self._mixture(mixture)
            if self._group_mixture(g) is not mx:
                g["mixture"] = mx["id"]
                self._mix_apply()
        mx = self._group_mixture(g)
        if mx is None:
            raise ValueError(f"group {g['name']} has no mixed model (mixture_new)")
        mols = [self.molecules.get(mx["dark"])] + [self.molecules.get(c["mol"]) for c in mx["lights"]]
        if any(m is None for m in mols):
            raise ValueError(f"{mx['name']}: one of its models is closed")
        ref = self._group_ref(g)
        series = self._series(g)
        if ref is None or not series:
            raise ValueError(f"group {g['name']} needs a reference and a difference map (kinetic_difference_maps)")
        if dataset not in (None, ""):
            d = self._ds(dataset)
            x = next((m for m in series if m.kin_ds == d["id"]), None)
            if x is None:
                raise ValueError(f"{d['name']} has no difference map in group {g['name']}")
        else:
            x = series[self._current(series, g) or 0]
        d = self.kin["datasets"][x.kin_ds]
        return g, mx, ref, d, x

    @command("Kinetic: difference-refine a mixed model against a group's data: the group's reference (dark data) and "
             "one of its data sets (light data). group: default the current group; dataset: default the one at its "
             "pointer; mixture: default the group's mixed model (another one becomes the group's). space "
             "'reciprocal': TorchRef's collection difference refinement of the dark and all lights at their "
             "fractions (difference target, geometry and ADP restraints and dark/light similarity for every light; "
             "blocks with difference weights 5, 3, 2, scale and solvent refitted after each), in the background; "
             "kinetic_refine_accept / kinetic_refine_reject afterwards. space 'real': one light (the only unfrozen "
             "one) fitted to the observed difference map of that data set (live). params: xyz, b, occupancy (b and "
             "occupancy reciprocal only); alpha=true refines the lights' fractions (reciprocal only). subset "
             "(optional): all atoms (default), or labelled (the labelled atoms), residues (their residues), near "
             "(residues within radius Å of them). Frozen components (mixture_set freeze_dark / freeze_light) do not change; by default the dark "
             "is frozen.",
             {"space": ("string", "reciprocal (default) or real"),
              "params": ("array", "xyz, b, occupancy (default [xyz])"), "alpha": ("boolean", "refine the fractions"),
              "subset": ("string", "all (default), labelled, residues or near"),
              "radius": ("number", "Å for subset near (default 5)"),
              "cycles": ("integer", "macro-cycles of the weight schedule (default 1)"),
              "group": ("string", "id or name (default: the current group)"),
              "dataset": ("string", "a data set of that group (default: the one at its pointer)"),
              "mixture": ("string", "mixed model id or name (default: the group's)"),
              "wait": ("boolean", "return when done (reciprocal)")})
    def kinetic_refine(self, space="reciprocal", params=None, alpha=False, subset="all", radius=5.0, cycles=1,
                       group=None, dataset=None, mixture=None, wait=False):
        subset = subset or "all"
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
        g, mx, ref, d, x = self._refine_target(group, dataset, mixture)
        dark = self.molecules[mx["dark"]]
        lights = [(self.molecules[c["mol"]], c["alpha"], not c.get("frozen")) for c in mx["lights"]]
        refine_dark = not mx.get("frozen_dark", True)
        names = ["dark"] if refine_dark else []
        names += [m.name for m, _, on in lights if on]
        info = {"space": space, "group": g["name"], "group_id": g["id"], "dataset": d["id"], "mixture": mx["name"],
                "mixture_id": mx["id"], "dark_data": ref["name"], "light_data": d["name"], "params": params,
                "alpha_refined": bool(alpha), "subset": subset, "components": names}
        if space == "real":
            return self._refine_real(mx, dark, lights, d, x, subset, radius, info, refine_dark)
        if space != "reciprocal":
            raise ValueError("space is reciprocal or real")
        subsets = {}
        for mol, on in [(dark, refine_dark)] + [(m, on) for m, _, on in lights]:
            if on:
                subsets[mol.id] = self._subset(mol, subset, radius)
        st = self.kin["refine"] = {**info, "running": True, "pending": False, "block": 0, "blocks": 3 * int(cycles),
                                   "message": "setting up TorchRef's difference refinement…", "r0": None, "r": None,
                                   "alphas0": [c["alpha"] for c in mx["lights"]], "alphas": [c["alpha"] for c in mx["lights"]],
                                   "started": time.time()}
        moving = [dark] if refine_dark else []
        moving += [m for m, _, on in lights if on]
        self._drf = {"cancel": False, "mols": moving, "mx": mx["id"]}
        for m in moving:
            m.checkpoint()                           # reject = undo
        self.push_kinetic()

        def work():
            try:
                job = DiffRefinement(dark, lights, (ref["path"], ref["columns"]), (d["path"], d["columns"]),
                                     list(self.cif_paths), d_min=self.kin["d_min"], refine_dark=refine_dark,
                                     params=params, refine_alpha=bool(alpha), subset=subsets)
                self._drf["job"] = job
                st["r0"] = job.r0
                st["moving"] = {job.mols[c].name: n for c, n in job.n_moving.items() if n}
                st["message"] = (f"refining {', '.join(f'{n} atoms of {name}' for name, n in st['moving'].items())}"
                                 f"{' and the fractions' if alpha else ''} (set up in {job.build_time:.0f} s)")
                self.push_kinetic()

                def block(k, n):
                    st["block"], st["blocks"] = k, n
                    st["r"] = job.rfactors()
                    st["alphas"] = job.alphas()
                    with self.lock:
                        for c in job.refining:
                            st.setdefault("shift", {})[job.mols[c].name] = job.apply(c)
                            self.push_model(job.mols[c])
                    st["message"] = (f"block {k}/{n}: R light {st['r']['light'][0]:.4f} / free {st['r']['light'][1]:.4f}"
                                     + (f", α {', '.join(f'{100 * a:.2f}' for a in st['alphas'])} %" if alpha else ""))
                    self.push_kinetic()

                job.run(cycles=int(cycles), on_block=block, cancelled=lambda: self._drf["cancel"])
                st["pending"] = True
                r0, r = st["r0"], st["r"] or st["r0"]
                st["message"] = (f"done in {time.time() - st['started']:.0f} s: R light {r0['light'][0]:.4f} → "
                                 f"{r['light'][0]:.4f}, free {r0['light'][1]:.4f} → {r['light'][1]:.4f}"
                                 + (f", α {', '.join(f'{100 * a:.2f}' for a in st['alphas0'])} → "
                                    f"{', '.join(f'{100 * a:.2f}' for a in st['alphas'])} %" if alpha else "")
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

    def _refine_real(self, mx, dark, lights, d, x, subset, radius, info, refine_dark):
        from .maps import XMap
        from .rsr import RSRJob

        free = [m for m, _, on in lights if on]
        if len(free) != 1:
            raise ValueError("real space refines one light: freeze all lights but one (❄)" if free
                             else "real space refines a light: they are all frozen")
        light = free[0]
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
                for c, a in zip(self.mixtures[self._drf["mx"]]["lights"], st.get("alphas") or []):
                    c["alpha"] = float(a)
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

    @command("Kinetic: extrapolated light-state maps for one of a group's data sets (TorchRef's difference-refine "
             "output: the dark / light models at fractions (1 - alpha, alpha), the two data sets scaled jointly): "
             "'shrunk' (FWT: the extrapolated amplitudes shrunk toward Fo_dark by each reflection's signal fraction, "
             "shown), 'phased' (phase-aware, unshrunk) and 'scalar' ((Fo_light - (1 - alpha) Fo_dark) / alpha), each "
             "2 Fext - Fc. group / dataset / mixture as kinetic_refine; light: which light of the mixed model (model "
             "id, default the first) and alpha (default its fraction). In the background; cached.",
             {"group": ("string", "id or name (default: the current group)"),
              "dataset": ("string", "data set of that group (default: the one at its pointer)"),
              "mixture": ("string", "mixed model (default: the group's)"),
              "light": ("integer", "model id of the light (default: the mixed model's first)"),
              "alpha": ("number", "fraction to extrapolate with (default: that light's)"),
              "wait": ("boolean", "return when done")})
    def kinetic_extrapolate(self, group=None, dataset=None, mixture=None, light=None, alpha=None, wait=False):
        import hashlib
        import json

        from .kinetic import _digest
        from .maps import XMap

        g, mx, ref, d, x = self._refine_target(group, dataset, mixture)
        comp = self._light_of(mx, light)
        a = float(alpha) if alpha not in (None, "", 0) else float(comp["alpha"])
        if not 0.0 < a < 1.0:
            raise ValueError("alpha must be between 0 and 1")
        dark, lm = self.molecules[mx["dark"]], self.molecules[comp["mol"]]
        old = self.kin.get("extrap")
        if old and old.get("running"):
            raise ValueError("extrapolated maps are being made")
        st = self.kin["extrap"] = {"running": True, "dataset": d["name"], "light": lm.name, "alpha": a,
                                   "message": f"extrapolating {d['name']} to {lm.name} at α {100 * a:.3g} %…"}
        self.push_kinetic()
        cache = os.path.join(self.workdir, ".moorlight", "kinetic", "extrapolated")
        os.makedirs(cache, exist_ok=True)

        def work():
            t0 = time.time()
            try:
                files = []
                for m, tag in ((dark, "dark"), (lm, "light")):
                    p = os.path.join(cache, f"model_{tag}_{m.id}.pdb")
                    m.write(p)
                    files.append(p)
                key = hashlib.sha1(json.dumps({"models": [_digest(f) for f in files], "dark": _digest(ref["path"]),
                                               "dark_cols": ref["columns"], "light": _digest(d["path"]),
                                               "light_cols": d["columns"], "alpha": round(a, 6), "d_min": self.kin["d_min"],
                                               "cif": [_digest(c) for c in self.cif_paths if os.path.exists(c)]},
                                              sort_keys=True).encode()).hexdigest()[:16]
                out = os.path.join(cache, f"extrapolated_{key}.mtz")
                cached = os.path.exists(out)
                if not cached:
                    write_extrapolated(dark, lm, a, (ref["path"], ref["columns"]), (d["path"], d["columns"]),
                                       list(self.cif_paths), out, d_min=self.kin["d_min"])
                mtz = gemmi.read_mtz_file(out)
                labels = {c.label for c in mtz.columns}
                made = []
                with self.lock:
                    for kind, f, phi in EXTRAPOLATED:
                        if f not in labels or phi not in labels:
                            continue
                        name = f"extrapolated {kind} · {d['name']} · {lm.name} α {100 * a:.3g} %"
                        xm = XMap.from_mtz(mtz, f, phi, "2fofc", name, os.path.basename(out), self.sample_rate)
                        xm.path = out
                        xm.kin_extrap = (d["id"], kind)
                        xm.target_ds = d["id"]
                        for o in [o for o in self.maps.values() if getattr(o, "kin_extrap", None) == xm.kin_extrap]:
                            xm.radius, xm.level_sigma = o.radius, o.level_sigma
                            self._replace_map(o, xm)
                        xm.visible = kind == "shrunk"
                        self.maps[xm.id] = xm
                        made.append(f"[{xm.id}] {kind}")
                self.push_maps()
                st["message"] = (f"extrapolated maps of {d['name']} ({lm.name}, α {100 * a:.3g} %): {', '.join(made)}"
                                 f" ({'from the cache' if cached else f'{time.time() - t0:.0f} s'}; the shrunk one shown)")
            except Exception as e:
                st["message"] = f"extrapolation failed: {type(e).__name__}: {e}"
            st["running"] = False
            self.push_kinetic()
            self.say("kinetic: " + st["message"])

        th = threading.Thread(target=work, daemon=True, name="kinetic-extrapolate")
        th.start()
        if wait:
            self.lock.release()
            try:
                th.join()
            finally:
                self.lock.acquire()
        return dict(st)

    @command("Kinetic: the component map of one light of a mixed model against one of a group's data sets: the light "
             "data with the dark (observed, on the dark model's phases, so the dark model's own errors cancel) and the "
             "other lights (their scaled Fcalc) taken out, divided by the light's fraction: F_k = (|Fo_light| "
             "e^{i phi_mix} - w_dark |Fo_dark| e^{i phi_dark} - sum_{i != k} w_i Fc_i) / w_k (TorchRef: the jointly "
             "scaled data sets, the ModelCollection, the CollectionScaler). Two maps: the component map (F_k, shown) "
             "and the component difference (F_k - Fc_k: where that light's model and the data disagree). group / "
             "dataset / mixture as kinetic_refine; light: which light (model id, default the first). In the "
             "background; cached.",
             {"group": ("string", "id or name (default: the current group)"),
              "dataset": ("string", "data set of that group (default: the one at its pointer)"),
              "mixture": ("string", "mixed model (default: the group's)"),
              "light": ("integer", "model id of the light (default: the mixed model's first)"),
              "wait": ("boolean", "return when done")})
    def kinetic_component_map(self, group=None, dataset=None, mixture=None, light=None, wait=False):
        import hashlib
        import json

        from .kinetic import _digest
        from .maps import XMap

        g, mx, ref, d, x = self._refine_target(group, dataset, mixture)
        comp = self._light_of(mx, light)
        k = mx["lights"].index(comp)
        dark = self.molecules[mx["dark"]]
        lights = [(self.molecules[c["mol"]], c["alpha"]) for c in mx["lights"]]
        lm = lights[k][0]
        old = self.kin.get("component")
        if old and old.get("running"):
            raise ValueError("a component map is being made")
        st = self.kin["component"] = {"running": True, "message": f"component map of {lm.name} in {d['name']}…"}
        self.push_kinetic()
        cache = os.path.join(self.workdir, ".moorlight", "kinetic", "component")
        os.makedirs(cache, exist_ok=True)

        def work():
            t0 = time.time()
            try:
                files = []
                for m in [dark] + [m for m, _ in lights]:
                    p = os.path.join(cache, f"model_{m.id}.pdb")
                    m.write(p)
                    files.append(p)
                key = hashlib.sha1(json.dumps({"models": [_digest(f) for f in files], "alphas": [round(a, 6) for _, a in lights],
                                               "k": k, "dark": _digest(ref["path"]), "dark_cols": ref["columns"],
                                               "light": _digest(d["path"]), "light_cols": d["columns"],
                                               "d_min": self.kin["d_min"],
                                               "cif": [_digest(c) for c in self.cif_paths if os.path.exists(c)]},
                                              sort_keys=True).encode()).hexdigest()[:16]
                out = os.path.join(cache, f"component_{key}.mtz")
                cached = os.path.exists(out)
                if not cached:
                    write_component_maps(dark, lights, k, (ref["path"], ref["columns"]), (d["path"], d["columns"]),
                                         list(self.cif_paths), out, d_min=self.kin["d_min"])
                mtz = gemmi.read_mtz_file(out)
                alpha_txt = " + ".join(f"{100 * a:.3g}" for _, a in lights)
                made = []
                with self.lock:
                    for kind, f, kmap, label in (("map", "FCOMP", "2fofc", "component"),
                                                 ("diff", "DFCOMP", "diff", "component − model")):
                        name = f"{label} · {lm.name} · {d['name']} · {mx['name']} ({alpha_txt} %)"
                        xm = XMap.from_mtz(mtz, f, COMPONENT_PHASES[f], kmap, name, os.path.basename(out), self.sample_rate)
                        xm.path = out
                        xm.kin_comp = (d["id"], lm.id, kind)
                        xm.target_ds = d["id"]
                        if kmap == "diff":
                            xm.level_sigma = 3.0         # a new one; one made again keeps the level it had
                        for o in [o for o in self.maps.values() if getattr(o, "kin_comp", None) == xm.kin_comp]:
                            xm.radius, xm.level_sigma = o.radius, o.level_sigma
                            self._replace_map(o, xm)
                        xm.visible = kind == "map"
                        self.maps[xm.id] = xm
                        made.append(f"[{xm.id}] {label}")
                self.push_maps()
                st["message"] = (f"component maps of {lm.name} in {d['name']} ({mx['name']}): {', '.join(made)}"
                                 f" ({'from the cache' if cached else f'{time.time() - t0:.0f} s'}; the component map shown)")
            except Exception as e:
                st["message"] = f"component map failed: {type(e).__name__}: {e}"
            st["running"] = False
            self.push_kinetic()
            self.say("kinetic: " + st["message"])

        th = threading.Thread(target=work, daemon=True, name="kinetic-component")
        th.start()
        if wait:
            self.lock.release()
            try:
                th.join()
            finally:
                self.lock.acquire()
        return dict(st)

    @command("Kinetic: show a group's residual map (observed minus its mixed model's calculated difference) for one of "
             "its data sets, or back to the observed (residual=false).",
             {"residual": ("boolean", "default true"), "group": ("string", "id or name (default: the current group)"),
              "dataset": ("string", "data set of that group (default: the one at its pointer)")}, view_only=True)
    def kinetic_residual(self, residual=True, group=None, dataset=None):
        return self.kinetic_view_show("residual" if residual else "observed", group=group, dataset=dataset)

    @command("Kinetic: set what a group's maps show (observed, calc or residual) and show the map of one of its data "
             "sets alone (default: the one at its pointer).",
             {"view": ("string", "observed | calc | residual"), "group": ("string", "id or name (default: current)"),
              "dataset": ("string", "data set of that group")}, view_only=True)
    def kinetic_view_show(self, view, group=None, dataset=None):
        g = self._grp(group)
        self.kinetic_series_view(view, group=str(g["id"]))
        series = self._series(g)
        if series:
            if dataset not in (None, ""):
                d = self._ds(dataset)
                x = next((m for m in series if m.kin_ds == d["id"]), series[0])
            else:
                x = series[self._current(series, g) or 0]
            with self.lock:
                self._show_only(x)
                self._apply_level()
            self.push_maps()
        self.push_kinetic()
        return {"view": view, "group": g["name"]}
