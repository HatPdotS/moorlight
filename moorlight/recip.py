"""Reciprocal-space refinement of a zone with TorchRef: coordinates only, against the observed data.

The whole model goes into a TorchRef ``LBFGSRefinement`` (ML target against F/SIGF of the data MTZ, with TorchRef's
own geometry restraints). ADPs and occupancies are frozen; the xyz refinable mask is set to the zone, so only the
zone's atoms move while every atom contributes to F_calc. Unlike the real-space fit (rsr.py) nothing is fitted to a
fixed map: the phases follow the model at every step.

``RecipEngine`` holds one TorchRef refinement per molecule and data set and is reused while the molecule's atoms,
occupancies and B-factors stay the same (only coordinates are copied in), so a refinement starts in a fraction of a
second after the first one. ``RecipJob`` has the interface of ``rsr.RSRJob`` (live steps, pulls, accept/reject).

Optimisers: while an atom is dragged the target moves with every mouse event, so Adam takes one bounded step per
gradient (~60 ms on CPU for a small protein, smooth to follow); with nothing pulled, L-BFGS settles the zone (about
3x faster to converge than Adam). Both minimise the same loss; only the optimiser changes.

Device: the best available one (CUDA, then Metal/MPS, then CPU), or MOORLIGHT_DEVICE / ``moorlight --device``. On
Metal the few operations PyTorch lacks there (lstsq in the scaler set-up) run on the CPU; a full loss and gradient for
17k atoms against 124k reflections takes ~0.12 s on an Apple M-series GPU against ~0.25 s on its CPU.
"""
from __future__ import annotations

import contextlib
import os
import tempfile
import threading
import time
import warnings

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")    # before torch: ops Metal lacks run on the CPU

import gemmi
import numpy as np
import torch

_lock = threading.RLock()        # one TorchRef refinement at a time
PULL_K = 2000.0                  # pull spring constant (per Å²) against the ML + geometry loss
ADAM_LR = 0.05                   # Å per step while an atom is dragged
MAINTAIN_EVERY = 10              # Adam steps between TorchRef maintenance hooks (e.g. the non-bonded pair list)


def observed_sets(path):
    """Observed data sets in an MTZ: ['F/SIGF', 'Fo_light/SIGFo_light', 'IMEAN/SIGIMEAN', ...] (amplitude or intensity
    columns followed by their sigma). Difference amplitudes (dF, DF, WDF, FEXT...) are not observed data."""
    try:
        mtz = gemmi.read_mtz_file(path, with_data=False)
    except Exception:
        return []
    cols = list(mtz.columns)
    out = []
    for i, c in enumerate(cols):
        if c.type in ("F", "J") and i + 1 < len(cols) and cols[i + 1].type == "Q" \
                and c.label.split("_")[0].upper() not in ("DF", "WDF", "FEXT", "DELFWT", "FWT"):
            out.append(f"{c.label}/{cols[i + 1].label}")
    return out


def data_columns(path):
    """The observed data an MTZ can be refined against without asking: its one observed set, else None (none, or
    several, e.g. dark and light data in a difference file: then the columns must be chosen explicitly)."""
    sets = observed_sets(path)
    return sets[0] if len(sets) == 1 else None


def column_names(path, columns):
    """'F/SIGF' or 'F,SIGF' -> TorchRef's column_names ({'F': .., 'SIGF': ..} or {'I': .., 'SIGI': ..}), checked."""
    f, _, sig = columns.replace(",", "/").partition("/")
    mtz = gemmi.read_mtz_file(path, with_data=False)
    types = {c.label: c.type for c in mtz.columns}
    if types.get(f) not in ("F", "J") or types.get(sig) != "Q":
        raise ValueError(f"{columns}: not an amplitude or intensity column with its sigma in {path} "
                         f"(observed data there: {', '.join(observed_sets(path)) or 'none'})")
    return {"I": f, "SIGI": sig} if types[f] == "J" else {"F": f, "SIGF": sig}


def pick_device(pref=None):
    """'auto' (default): CUDA, else Metal (MPS), else CPU; or 'cpu' / 'mps' / 'cuda[:n]'."""
    pref = (pref or os.environ.get("MOORLIGHT_DEVICE") or "auto").lower()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(pref)


@contextlib.contextmanager
def _torchref_default_device(device):
    """TorchRef's default device set to `device` while TorchRef objects are built, then restored.

    Moorlight pins TorchRef's default to the CPU (TORCHREF_DEVICE=cpu) for the real-space path. A few TorchRef targets
    take no device argument (the scaler regularisers in the loss state) and record the default, so on Metal the loss
    state warned that they were on the CPU (their values were computed on the device all the same). The real-space
    path builds its TorchRef objects under rsr's lock, so it never sees the changed default."""
    import torchref.config as C
    from .rsr import _torchref_lock
    with _torchref_lock:
        old = C.device.current
        try:
            if device != old:
                with warnings.catch_warnings():
                    warnings.filterwarnings("ignore", message=".*MPS does not support float64.*")
                    C.device.current = device
            yield
        finally:
            C.device.current = old


def _signature(mol):
    """Atoms, occupancies and B-factors of a molecule: a refinement built for one signature fits only that."""
    occ = np.round([i[6] for i in mol.info], 3)
    b = np.round([i[7] for i in mol.info], 2)
    return hash((tuple(mol.keys), occ.tobytes(), b.tobytes()))


class RecipEngine:
    """A TorchRef LBFGSRefinement of one molecule against one data set, coordinates only."""

    def __init__(self, mol, data_path, cif_paths=(), device=None, columns=None):
        from torchref.refinement.lbfgs_refinement import LBFGSRefinement

        self.mol_id, self.data_path, self.cifs = mol.id, data_path, tuple(cif_paths)
        self.columns = columns or data_columns(data_path)
        if not self.columns:
            raise ValueError(f"{os.path.basename(data_path)}: choose the observed data columns "
                             f"({', '.join(observed_sets(data_path)) or 'none found'})")
        self.sig = _signature(mol)
        self.device = pick_device(device)
        self.note = None
        t0 = time.time()
        fd, tmp = tempfile.mkstemp(suffix=".pdb", prefix="moorlight_recip_")
        os.close(fd)
        try:
            mol.write(tmp)
            kw = dict(data_file=data_path, pdb=tmp, adp_mode="preserve",
                      column_names=column_names(data_path, self.columns))    # exactly the data the panel names
            if self.cifs:
                kw["cif"] = list(self.cifs)
            with _lock:
                try:
                    with _torchref_default_device(self.device):
                        self.r = LBFGSRefinement(device=self.device, **kw)
                        self.r.loss_state           # built now, so its targets are made on this device
                except (NotImplementedError, RuntimeError) as e:
                    if self.device.type == "cpu":
                        raise
                    self.note = f"{self.device.type} failed ({type(e).__name__}: {str(e)[:120]}), running on the CPU"
                    self.device = torch.device("cpu")
                    self.r = LBFGSRefinement(device=self.device, **kw)
        finally:
            os.unlink(tmp)
        m = self.r.model
        for p in ("adp", "u", "occupancy"):
            m.freeze(p)
        cols = m.ctx.topology.columns()
        keys = [(str(c), int(n), str(ic or "").strip(), str(nm), str(al or "").strip())
                for c, n, ic, nm, al in zip(cols["chain"], cols["resseq"], cols["icode"], cols["name"], cols["altloc"])]
        lut = {k: i for i, k in enumerate(mol.keys)}
        self.tr_to_mol = np.array([lut.get(k, -1) for k in keys])
        if (self.tr_to_mol < 0).any():
            missing = [keys[i] for i in np.flatnonzero(self.tr_to_mol < 0)[:3]]
            raise RuntimeError(f"TorchRef atoms not found in the model, e.g. {missing}")
        self.mol_to_tr = {int(j): i for i, j in enumerate(self.tr_to_mol)}
        self.n = len(keys)
        self.build_time = time.time() - t0
        self.reflections = int(self.r.reflection_data.hkl.shape[0]) if hasattr(self.r, "reflection_data") else None

    def fits(self, mol, data_path, cif_paths, columns=None):
        return (mol.id == self.mol_id and data_path == self.data_path and tuple(cif_paths) == self.cifs
                and (columns or data_columns(data_path)) == self.columns and _signature(mol) == self.sig)

    def sync(self, mol):
        """Copy the molecule's current coordinates into the TorchRef model (all atoms)."""
        m = self.r.model
        xyz = torch.tensor(mol.xyz[self.tr_to_mol], dtype=m.xyz().dtype, device=self.device)
        every = torch.ones(self.n, dtype=torch.bool, device=self.device)
        m.xyz.update_refinable_mask(every)
        m.xyz.set(xyz, every)

    def rfactors(self):
        with _lock, torch.no_grad():
            rw, rf = self.r.get_rfactor()
        return float(rw), float(rf)

    def write_map_coefficients(self, path):
        """2mFo-DFc (FWT/PHWT) and mFo-DFc (DELFWT/PHDELWT) from the current model, after rescaling."""
        with _lock:
            self.r.refine_scaler()
            self.r.write_out_mtz(path)
        return path


class RecipJob:
    """A live zone refinement in reciprocal space (interface of rsr.RSRJob)."""

    space = "reciprocal"

    def __init__(self, engine: RecipEngine, mol, moving_idx, *, altloc=None, on_update=None):
        self.engine, self.mol, self.on_update = engine, mol, on_update
        self.pulls: dict[int, np.ndarray] = {}
        self.lock = threading.Lock()
        self.running = False
        self.done = False
        self.status = {}
        self.pull_k = PULL_K
        moving_idx = [i for i in moving_idx if mol.keys[i] not in mol.fixed]
        if altloc:
            moving_idx = [i for i in moving_idx if mol.keys[i][4] in ("", altloc)]
        if not moving_idx:
            raise ValueError("no movable atoms (all fixed?)")
        self.altloc = altloc or ""
        t0 = time.time()
        engine.sync(mol)
        self.moving_mol = np.array(sorted(moving_idx))
        self.mol_to_moving = {int(j): k for k, j in enumerate(self.moving_mol)}
        dev = engine.device
        self.moving_tr = torch.tensor([engine.mol_to_tr[int(i)] for i in self.moving_mol], dtype=torch.long, device=dev)
        m = engine.r.model
        mask = torch.zeros(engine.n, dtype=torch.bool, device=dev)
        mask[self.moving_tr] = True
        with _lock:
            m.xyz.update_refinable_mask(mask)
            engine.r.refine_scaler()
            self.state = engine.r.complete_loss_state()       # TorchRef's full, persistent loss
            self.state.register_target("pull", self._pull_loss, probe=False)
            self.state.refresh_loss_leaves()                  # the refinable xyz set changed
        self.start_xyz = m.xyz().detach()[self.moving_tr].clone()
        self._pull_version = 0
        self._opt, self._opt_mode, self._opt_version = None, None, -1
        self._adam_steps = 0
        self.r0 = engine.rfactors()
        self.build_time = time.time() - t0 + engine.build_time
        engine.build_time = 0.0          # paid once

    # ------------------------------------------------------------- loss
    def _pull_loss(self):
        with self.lock:
            pulls = dict(self.pulls)
        xyz = self.engine.r.model.xyz()
        if not pulls:
            return xyz.sum() * 0.0
        idx = torch.tensor([self.engine.mol_to_tr[i] for i in pulls], dtype=torch.long, device=xyz.device)
        tgt = torch.tensor(np.array(list(pulls.values())), dtype=xyz.dtype, device=xyz.device)
        return self.pull_k * ((xyz[idx] - tgt) ** 2).sum()

    def set_pull(self, mol_idx, target):
        if mol_idx not in self.mol_to_moving:
            return False
        with self.lock:
            if target is None:
                self.pulls.pop(mol_idx, None)
            else:
                self.pulls[mol_idx] = np.asarray(target, dtype=float)
            self._pull_version += 1
        return True

    # ------------------------------------------------------------- optimisation
    def step(self):
        mode = "adam" if self.pulls else "lbfgs"
        # Adam keeps its moments for the whole drag; L-BFGS starts with fresh curvature whenever the target changed
        if self._opt is None or mode != self._opt_mode or (mode == "lbfgs" and self._opt_version != self._pull_version):
            params = self.engine.r.model.parameters_of_types(("xyz",))
            if mode == "adam":
                self._opt = torch.optim.Adam(params, lr=ADAM_LR)
            else:
                self._opt = torch.optim.LBFGS(params, lr=1.0, max_iter=5, history_size=20, line_search_fn="strong_wolfe")
            self._opt_mode, self._opt_version = mode, self._pull_version
        if mode == "adam":
            return self._adam_step()
        with _lock:
            loss = self.state.step(self._opt, context="moorlight.recip")
        return float(loss.detach()) if loss is not None else float("nan")

    def _adam_step(self):
        """One Adam step on the same full loss, without LossState.run's per-step maintenance: the pair-list checks
        cost more than the loss itself for a large model, and a dragged zone moves at most ~ADAM_LR Å per step, so
        they run every MAINTAIN_EVERY steps."""
        try:
            from torchref.refinement.loss_state import _freeze_graph_extras as guard   # prune gradients we do not need
        except ImportError:
            import contextlib
            guard = lambda *a: contextlib.nullcontext()
        with _lock, guard(self.state, self._opt):
            self._opt.zero_grad()
            loss = self.state.aggregate()
            ok = bool(torch.isfinite(loss))
            if ok:
                loss.backward()
                self._opt.step()
        self._adam_steps += 1
        if self._adam_steps % MAINTAIN_EVERY == 0:
            with _lock:
                for t in self.state.targets.values():
                    hook = getattr(t, "maintenance", None)
                    if callable(hook):
                        hook()
        return float(loss.detach()) if ok else float("nan")

    def run(self, max_steps=200, until_converged=True):
        self.running = True
        it, prev = 0, self.moving_coords()
        try:
            while self.running and it < max_steps:
                it += 1
                self.step()
                cur = self.moving_coords()
                moved = float(np.abs(cur - prev).max()) if len(cur) else 0.0
                prev = cur
                pulled = bool(self.pulls)
                if self.on_update:
                    self.on_update(self)
                if until_converged and not pulled and moved < 0.002:
                    break
                if pulled:
                    time.sleep(0.01)
        finally:
            self.running = False
        rw, rf = self.engine.rfactors()
        with torch.no_grad():
            parts = self.state.get_group_totals()
        self.status = {"space": "reciprocal", "r_work": rw, "r_free": rf, "r_work_start": self.r0[0],
                       "r_free_start": self.r0[1], "terms": {k: float(v) for k, v in parts.items()},
                       **self.geometry_stats(), "steps": it}
        return self.status

    def moving_coords(self):
        return self.engine.r.model.xyz().detach()[self.moving_tr].cpu().numpy().astype(np.float64)

    def geometry_stats(self):
        """Bond and angle deviations of the restraints that touch moving atoms, and the largest shift."""
        out = {}
        with torch.no_grad():         # on the CPU in float64 (Metal has no float64)
            xyz = self.engine.r.model.xyz().detach().cpu().double()
            mt = self.moving_tr.cpu()
            moving = torch.zeros(self.engine.n, dtype=torch.bool)
            moving[mt] = True
            rr = self.engine.r.model.restraints.restraints
            b = rr.get("bond", {}).get("all")
            if b is not None and len(b["indices"]):
                bi = b["indices"].long().cpu()
                sel = moving[bi].any(1)
                if sel.any():
                    d = (xyz[bi[sel, 0]] - xyz[bi[sel, 1]]).norm(dim=1)
                    dev = d - b["references"].cpu().double()[sel]
                    out["bond_rmsd"] = float(dev.pow(2).mean().sqrt())
                    out["bond_max_z"] = float((dev / b["sigmas"].cpu().double()[sel]).abs().max())
            a = rr.get("angle", {}).get("all")
            if a is not None and len(a["indices"]):
                ai = a["indices"].long().cpu()
                sel = moving[ai].any(1)
                if sel.any():
                    v1 = xyz[ai[sel, 0]] - xyz[ai[sel, 1]]
                    v2 = xyz[ai[sel, 2]] - xyz[ai[sel, 1]]
                    cos = (v1 * v2).sum(1) / (v1.norm(dim=1) * v2.norm(dim=1))
                    ang = torch.rad2deg(torch.acos(cos.clamp(-1, 1)))
                    out["angle_rmsd_deg"] = float((ang - a["references"].cpu().double()[sel]).pow(2).mean().sqrt())
            out["max_shift"] = float((xyz[mt] - self.start_xyz.cpu().double()).norm(dim=1).max())
        return out

    def apply(self):
        """Write the refined coordinates into the molecule (caller checkpoints first)."""
        mol = self.mol
        new = {mol.keys[mi]: p for mi, p in zip(self.moving_mol, self.moving_coords())}
        for ch in mol.st[0]:
            for res in ch:
                for at in res:
                    p = new.get(mol.atom_key(ch, res, at))
                    if p is not None:
                        at.pos = gemmi.Position(*map(float, p))
        mol.rebuild()
