"""Workspace map against full validation, and the drag preview's cost (stage 1 measurements).

For a target grid wider than the demo's (some targets on purpose out of reach), the initial path from the start pose
is (a) checked against the map and (b) fully validated (all 12 checks incl. the dry rollout), so the map's answer can
be compared with the authority. "map inside but validation FAIL" is allowed (the map knows nothing about timing,
torque, the spline between nodes) but must be explained; "map outside but validation PASS" is the map's conservatism.

Then a vertical drag of the middle point is replayed (60 updates of the editor, as the mouse / pinch would) and the
time of the editor update + current_path + map check per frame is measured (the preview budget is p95 < 100 ms).

Usage: python scripts/workspace_map_eval.py [--real-arm] [--out logs/workspace_map_eval_<profile>.json]
"""
from __future__ import annotations

import argparse
import json
import time

import mujoco
import numpy as np

from pinch_sim.editing import PathEdit
from pinch_sim.kinematics import Kinematics
from pinch_sim.model import ROOT, ready_q
from pinch_sim.paths import PathGenerationError, initial_path
from pinch_sim.targets import make_target
from pinch_sim.validation import Goal, PlanningContext, validate
from pinch_sim.workspace_map import _load_profile, load_for


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-arm", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    m, idx, cfg = _load_profile(a.real_arm)
    from pinch_sim.model import file_sha
    sha = file_sha(ROOT / cfg["model"]["generated_scene"])
    wmap = load_for(m, idx, cfg)
    ctx = PlanningContext(m, idx, sha, cfg)
    kin = Kinematics(m, idx, cfg["ik"])
    d = mujoco.MjData(m)
    d.qpos[:] = ready_q(m)
    mujoco.mj_forward(m, d)
    q0 = d.qpos[idx.qpos].copy()
    start = kin.fk(q0)
    tc = cfg["target"]
    th_lo, th_hi = tc.get("theta_range_deg", [-tc["theta_max_deg"], tc["theta_max_deg"]])
    rows = []
    t0 = time.time()
    for r in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45):
        for th in np.arange(th_lo - 45, th_hi + 45 + 1e-9, 15.0):
            t = make_target(r, np.radians(th), tc, allow_out_of_range=True)
            try:
                p = initial_path(start, q0, t, cfg)
            except PathGenerationError as exc:
                rows.append({"r_m": r, "theta_deg": float(th), "path": f"none: {exc}"})
                continue
            ws = wmap.check_path(p.points_m)
            rep = validate(ctx, p, d.qpos.copy(), d.qvel.copy(), d.time, Goal(t.tcp_goal_m, t.tool_axis))
            first = next((c for c in rep.checks if c.status != "PASS"), None)
            rows.append({"r_m": r, "theta_deg": float(th), "map_inside": ws.inside, "map_outside_segments": ws.n_outside,
                         "valid": rep.execution_allowed, "summary": rep.summary(),
                         "first_fail": None if first is None else f"{first.kind}: {first.message[:90]}"})
            print(f"r={r:.2f} th={th:+6.1f}  map {'inside ' if ws.inside else 'OUTSIDE'} ({ws.n_outside:3d})  "
                  f"{rep.summary()}", flush=True)
    done = [x for x in rows if "valid" in x]
    conf = {"map_in_valid_pass": sum(x["map_inside"] and x["valid"] for x in done),
            "map_in_valid_fail": sum(x["map_inside"] and not x["valid"] for x in done),
            "map_out_valid_pass": sum(not x["map_inside"] and x["valid"] for x in done),
            "map_out_valid_fail": sum(not x["map_inside"] and not x["valid"] for x in done),
            "no_path": len(rows) - len(done)}

    # drag preview cost on a reachable demo-range target
    t = make_target(float(np.mean([tc["r_min_m"], tc["r_max_m"]])), np.radians((th_lo + th_hi) / 2), tc)
    p = initial_path(start, q0, t, cfg)
    ed = PathEdit(p, cfg["editor"])
    k = len(p.points_m) // 2
    p0 = p.points_m[k].copy()
    ed.begin(k, p0, free=True)
    upd, chk, n_out = [], [], []
    for i in range(1, 61):
        t1 = time.perf_counter()
        ed.update(p0 + np.array([0.0, 0.0, 0.10 * i / 60]))
        cur = ed.current_path()
        t2 = time.perf_counter()
        r_ = wmap.check_path(cur.points_m)
        t3 = time.perf_counter()
        upd.append(t2 - t1)
        chk.append(t3 - t2)
        n_out.append(r_.n_outside)
    ed.cancel()
    ms = lambda v: {"p50": round(float(np.percentile(v, 50)) * 1000, 3),        # noqa: E731
                    "p95": round(float(np.percentile(v, 95)) * 1000, 3), "max": round(float(np.max(v)) * 1000, 3)}
    out = {"profile": wmap.meta["profile"], "map": {k: wmap.meta[k] for k in ("shape", "nodes_reachable",
                                                                           "cells_inside", "build_s", "created")},
           "digest": wmap.digest, "confusion": conf, "elapsed_s": round(time.time() - t0, 1),
           "drag": {"path_points": len(p.points_m), "editor_update_ms": ms(upd), "map_check_ms": ms(chk),
                    "total_ms": ms(np.array(upd) + np.array(chk)), "outside_segments_at_end": n_out[-1],
                    "first_update_outside": next((i + 1 for i, n in enumerate(n_out) if n), None)},
           "rows": rows}
    path = ROOT / (a.out or f"logs/workspace_map_eval_{wmap.meta['profile']}.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
