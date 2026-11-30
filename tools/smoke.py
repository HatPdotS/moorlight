"""Headless smoke check for integration: drive a Session through the features this checkout has.

    python tools/smoke.py MODEL MTZ [--workdir DIR]      # checks the checkout this script is in

MODEL and MTZ may be local paths or host:/path. The MTZ needs map coefficients and, for the reciprocal-space checks,
observed data (F/SIGF or I/SIGI). Features are detected from the command table, so the same script runs on every
branch: checks for a feature that is not there are skipped. Exit status 1 if any check fails.

Not part of upstream PRs (it lives on the fork's integration branch, see INTEGRATION.md).
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
import traceback

os.environ.setdefault("TORCHREF_DEVICE", "cpu")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

# Test the checkout this script is in. The shared .venv installs Moorlight in editable mode from the main checkout,
# so a plain `python tools/smoke.py` in a worktree would otherwise import (and check) the main checkout's code.
CHECKOUT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CHECKOUT)

RESULTS = []


def check(name, fn, *, needs=()):
    from moorlight.session import COMMANDS
    missing = [c for c in needs if c not in COMMANDS and not hasattr(Session, c)]
    if missing:
        RESULTS.append((name, "skip", f"no {', '.join(missing)}"))
        return None
    t0 = time.time()
    try:
        out = fn()
        RESULTS.append((name, "ok", f"{time.time() - t0:.1f} s" + (f" · {out}" if out else "")))
        return out
    except Exception as e:
        RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}"))
        traceback.print_exc()
        return None


def has_param(cmd, param):
    from moorlight.session import COMMANDS
    return cmd in COMMANDS and param in COMMANDS[cmd]["params"]


def main():
    global Session
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("mtz")
    ap.add_argument("--workdir", default=None)
    a = ap.parse_args()
    import moorlight
    from moorlight.session import Session, COMMANDS
    work = a.workdir or tempfile.mkdtemp(prefix="moorlight_smoke_")
    where = os.path.dirname(os.path.dirname(os.path.abspath(moorlight.__file__)))
    print(f"moorlight from {os.path.dirname(moorlight.__file__)}; {len(COMMANDS)} commands; workdir {work}")
    if os.path.realpath(where) != os.path.realpath(CHECKOUT):
        print(f"ERROR: this checks {where}, not the checkout the script is in ({CHECKOUT})")
        return 1
    s = Session(workdir=work)
    s.say = lambda t: print("  log:", t[:160])
    m = check("load model", lambda: s.load_model(a.model)["atoms"])
    check("load mtz", lambda: len(s.load_mtz(a.mtz)))
    if m is None:
        return report()
    mol = s.mol()
    ch, r0 = mol.keys[0][0], mol.keys[0][1]

    def contours():
        """Map meshes as the viewer asks for them: lines on both sides of the level, valid indices, and the same crossing
        points as marching cubes (where the branch has the chicken-wire contour)."""
        import numpy as np
        from skimage.measure import marching_cubes
        out = []
        for x in [x for x in s.maps.values() if x.f][:2] + [x for x in s.maps.values() if x.kind == "diff"][:1]:
            centre = mol.xyz.mean(0)
            t0 = time.perf_counter()
            meshes = x.mesh(centre, 8.0, 1.0 if x.kind != "diff" else 2.5)
            dt = time.perf_counter() - t0
            for sign, verts, edges in meshes:
                assert len(edges) % 2 == 0 and (not len(edges) or int(edges.max()) < len(verts)), "bad line indices"
            arr, origin, step = x.box(centre, 8.0)
            lev = x.mean + 1.0 * x.rms if x.kind != "diff" else x.mean + 2.5 * x.rms
            mv = marching_cubes(arr, lev)[0] if arr.max() > lev else np.zeros((0, 3))
            n_plus = len(meshes[0][1])
            assert abs(n_plus - len(mv)) <= max(5, 0.01 * len(mv)), f"{n_plus} crossing points, marching cubes {len(mv)}"
            out.append(f"{x.name} {n_plus} pts {1000 * dt:.0f} ms")
        return "; ".join(out)
    check("map contours", contours)
    settings = check("refinement settings", lambda: {k: v for k, v in s.rsr_settings().items()
                                                     if k in ("space", "device", "data", "data_columns")})
    if has_param("set_refinement_options", "space"):
        check("refine, real space", lambda: s.refine(chain=ch, start=r0 + 10, end=r0 + 11, accept=True, space="real")
              .get("bond_rmsd"))
        check("space switch", lambda: (s.set_refinement_options(space="real")["space"],
                                       s.set_refinement_options(space="reciprocal")["space"]))
    else:
        check("refine (default space)", lambda: s.refine(chain=ch, start=r0 + 10, end=r0 + 11, accept=True).get("bond_rmsd"))
    recip = settings and settings.get("space") == "reciprocal"
    if recip:
        check("refine, reciprocal space", lambda: {k: round(v, 4) for k, v in
                                                   s.refine(chain=ch, start=r0 + 20, end=r0 + 21, accept=True).items()
                                                   if k in ("r_work", "r_free")})
        check("update phases", lambda: round(s.update_phases()["r_free"], 4), needs=("update_phases",))

        def live():
            s.refine(chain=ch, start=r0 + 30, end=r0 + 30)
            job = s.rsr
            time.sleep(0.5)
            mi = int(job.moving_mol[0])
            x0 = mol.xyz[mi].copy()
            s.pull(mi, (x0 + [0.8, 0, 0]).tolist())
            time.sleep(3)
            moved = float(((job.moving_coords()[0] - x0) ** 2).sum() ** 0.5)
            s.pull(mi, None)
            s.reject_refinement()
            assert moved > 0.2, f"pulled atom moved only {moved:.2f} Å"
            return f"pulled atom followed {moved:.2f} Å"
        check("live refinement with a pull, reject", live)
    check("browse work folder", lambda: len(s.browse(work)["entries"]), needs=("browse",))
    if "save_session" in COMMANDS and "load_session" in COMMANDS:
        def roundtrip():
            p = os.path.join(work, "smoke.moorlight.json")
            s.save_session(p, title="smoke")
            n_mol, n_map = len(s.molecules), len(s.maps)
            r = s.load_session(p, replace=True)
            assert len(s.molecules) == n_mol and len(s.maps) == n_map, (n_mol, n_map, len(s.molecules), len(s.maps))
            return f"{len(r['models'])} models, {len(r['maps'])} maps"
        check("save and reopen session manifest", roundtrip)

        def active_and_reuse():
            import json
            man = {"moorlight_session": 1, "title": "smoke: active model",
                   "models": [{"path": os.path.abspath(a.model) if ":" not in a.model else a.model,
                               "name": "smoke first", "active": True},
                              {"path": os.path.abspath(a.model) if ":" not in a.model else a.model,
                               "name": "smoke second"}]}
            p = os.path.join(work, "smoke_active.moorlight.json")
            json.dump(man, open(p, "w"))
            n = len(s.molecules)
            s.load_session(p)
            name = lambda: s.molecules[s.active_mol].name
            assert name() == "smoke first", f"active after opening: {name()} (the entry marked active is 'smoke first')"
            s.load_session(p)
            assert len(s.molecules) == n + 2, f"reopening loaded models again: {len(s.molecules) - n} new instead of 2"
            assert name() == "smoke first", f"active after reopening: {name()}"
            return "active entry kept, open models reused"
        check("manifest: active model, reopen reuses open files", active_and_reuse)
    if all(c in COMMANDS for c in ("blur_map", "save_session", "load_session")):
        def blur():
            x = next(iter(s.maps.values()))
            s.blur_map(map_id=x.id, b=60)
            p = os.path.join(work, "smoke_blur.moorlight.json")
            s.save_session(p)
            s.load_session(p, replace=True)
            y = next(m for m in s.maps.values() if m.name == x.name)
            b = y.info().get("b_blur")
            assert b == 60, f"a map blurred to B=60 reopens with B={b}: save_session/load_session must keep the blur"
            s.blur_map(map_id=y.id, b=0)
            return "B kept through save and reopen"
        check("blurred map through a session manifest", blur)
    if all(c in COMMANDS for c in ("tour_add", "tour_save", "tour_load", "tour_clear")):
        def tour():
            s.tour_clear()
            s.tour_add(text="first", name="one", title="smoke tour")
            s.tour_add(text="second", name="two")
            p = os.path.join(work, "smoke_tour.json")
            s.tour_save(p)
            n_mol, n_map = len(s.molecules), len(s.maps)
            s.tour_clear()
            s.tour_load(p)
            assert len(s.tour["stops"]) == 2, s.tour
            assert len(s.molecules) == n_mol and len(s.maps) == n_map, "reopening the tour loaded files twice"
            return f"{len(s.tour['stops'])} stops, nothing loaded twice"
        check("save and reopen a tour", tour)
    return report()


def report():
    print()
    width = max(len(n) for n, _, _ in RESULTS)
    for name, status, detail in RESULTS:
        print(f"{status:4s}  {name:{width}s}  {detail}")
    fails = [r for r in RESULTS if r[1] == "FAIL"]
    print(f"\n{len(RESULTS) - len(fails)} of {len(RESULTS)} passed or skipped" + (f", {len(fails)} FAILED" if fails else ""))
    return 1 if fails else 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)          # gemmi's bindings print leak warnings at normal interpreter exit
