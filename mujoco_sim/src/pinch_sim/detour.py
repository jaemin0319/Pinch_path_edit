"""First path to a goal above an object, around the obstacles the camera saw, for the WHOLE arm (stage 4).

Candidates are ordinary CartesianPaths (tool axis down, stops at their waypoints), so the chosen one goes into PathEdit
as the base the user edits by pinch / voice, and into validation unchanged:
  direct        rise if needed -> above the goal (approach) -> down to the goal (= paths.initial_path's shape)
  over          rise to above the tallest obstacle box + over_clear_m -> across -> down
  side ±d       through a via point beside the straight line (both sides, several distances, two heights)
  rrt           goal-biased RRT in TCP position space (tool down) grown from the start only, every edge followed by
                IK continuation, so the whole tree stays on the start's IK branch; then shortcut
The first candidate that passes is `direct` if it does; otherwise the shortest passing one. None passing: no path
(PlanResult.path None with the reasons): nothing is invented.

quick_check is the validator's own path -> timing -> continuous IK (trajectory.time_path / track_ik), then on every
IK sample: the workspace map (if given), self / desk / plate contacts (CollisionChecker) and the camera obstacles
for every arm body (obstacles.EnvironmentChecker) with clearance + plan_margin_m, stricter than validation, so a plan
does not fail validation by a fraction of a millimetre between IK samples. It only ranks and filters candidates; the
full validation (with environment_collision) still decides about the chosen and every edited path.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .frames import DOWN, WORLD
from .paths import CartesianPath, PathGenerationError, waypoint_path
from .trajectory import time_path, track_ik


@dataclass(frozen=True)
class DetourConfig:
    approach_up_m: float = 0.06           # approach point above the goal; the last move is straight down
    over_clear_m: float = 0.06            # TCP above the tallest obstacle box when going over
    side_offsets_m: tuple = (0.08, 0.12, 0.16, 0.20, 0.24, 0.28)
    ik_stride: int = 1                    # env clearance on every n-th IK sample
    plan_margin_m: float = 0.003          # the planner asks for clearance + this: validation samples the executed
                                          # spline more densely than the IK samples here (a 9.9 mm < 10 mm FAIL
                                          # after a 10.0 mm plan, measured 2026-11-23)
    rrt_iters: int = 1500
    rrt_step_m: float = 0.04
    rrt_goal_bias: float = 0.15
    rrt_time_s: float = 30.0
    z_range_m: tuple = (0.05, 0.40)
    seed: int = 0


@dataclass
class PlanResult:
    path: object | None
    chosen: str
    reason: str
    candidates: list = field(default_factory=list)
    elapsed_s: float = 0.0

    def summary(self) -> dict:
        return {"chosen": self.chosen, "reason": self.reason, "elapsed_s": round(self.elapsed_s, 2),
                "candidates": self.candidates}


class Planner:
    def __init__(self, cfg: dict, kin, col, env, wmap=None, dcfg: DetourConfig | None = None):
        self.cfg, self.kin, self.col, self.env, self.wmap = cfg, kin, col, env, wmap
        self.dc = dcfg or DetourConfig()
        vc = cfg["validation"]
        self.ik_tol = (float(vc["ik_pos_tol_m"]), float(vc["ik_axis_tol_deg"]), float(vc["ik_jump_rad"]))

    # ------------------------------------------------------------------ checks
    def quick_check(self, path, q0) -> dict:
        if self.wmap is not None:
            ws = self.wmap.check_path(path.points_m)
            if not ws.inside:
                return {"ok": False, "why": f"workspace map: {ws.n_outside} segment(s) outside"}
        timing = time_path(path, self.cfg)
        ik = track_ik(self.kin, timing, q0)
        tol_p, tol_a, tol_j = self.ik_tol
        bad = np.flatnonzero((ik.pos_err_m > tol_p) | (ik.axis_err_deg > tol_a) | (ik.jump_rad > tol_j))
        if bad.size:
            return {"ok": False, "why": f"continuous IK fails at t={timing.t_s[bad[0]]:.2f} s"}
        for k, q in enumerate(ik.q):
            r = self.col.check(q, clearance=False)
            if r.in_contact:
                return {"ok": False, "why": f"contact {r.contacts[0][0]}-{r.contacts[0][1]} at t={timing.t_s[k]:.2f} s"}
        ok, worst, first = self.env.check_many(ik.q, stride=self.dc.ik_stride, extra_m=self.dc.plan_margin_m)
        if not ok:
            r = self.env.check(ik.q[first])
            what = "contact" if r.contact else f"{r.slack_m * 1000:+.1f} mm from its clearance"
            return {"ok": False, "why": f"{r.slack_body or r.body} - {r.slack_obstacle or r.obstacle} {what}"
                    f" at t={timing.t_s[first]:.2f} s", "body": r.slack_body or r.body}
        return {"ok": True, "why": "", "min_dist_m": worst.min_dist_m, "body": worst.body, "obstacle": worst.obstacle,
                "length_m": path.length_m, "duration_s": float(timing.t_s[-1]), "q_end": ik.q[-1]}

    def _edge_ok(self, p_a, q_a, p_b, step_m: float = 0.01):
        """IK continuation from (p_a, q_a) to p_b; q at p_b or None."""
        n = max(1, int(np.ceil(np.linalg.norm(p_b - p_a) / step_m)))
        q = q_a
        tol_p, tol_a, _ = self.ik_tol
        for i in range(1, n + 1):
            p = p_a + (p_b - p_a) * i / n
            if self.wmap is not None and not self.wmap.points_inside([p])[0]:
                return None
            r = self.kin.solve_ik(p, DOWN, q, q_ref=q)
            if r.pos_err_m > tol_p or r.axis_err_deg > tol_a or np.max(np.abs(r.q - q)) > 0.5 * step_m / 0.01:
                return None
            if self.col.check(r.q, clearance=False).in_contact or not self.env.check(r.q).ok(self.dc.plan_margin_m):
                return None
            q = r.q
        return q

    # ------------------------------------------------------------------ candidates
    def _path(self, name, start, q0, wps):
        try:
            return waypoint_path("to_target", "initial", start, q0, wps, self.cfg, meta={"planner": name})
        except PathGenerationError:
            return None

    def candidates(self, start, q0, goal):
        dc, up = self.dc, np.array([0.0, 0.0, self.dc.approach_up_m])
        approach = goal + up
        cruise = max(float(approach[2]), float(start.p_m[2]))
        tops = [float(hi[2]) for _, lo, hi in self.env.boxes] or [0.0]
        over = max(max(tops) + dc.over_clear_m, float(approach[2]))
        s = start.p_m

        def rise(z):
            return [(np.array([s[0], s[1], z]), DOWN)] if s[2] < z - 1e-6 else []
        yield "direct", rise(float(approach[2])) + [(approach, DOWN), (goal, DOWN)]
        yield "over", rise(over) + [(np.array([approach[0], approach[1], over]), DOWN), (approach, DOWN),
                                    (goal, DOWN)]
        d = approach[:2] - s[:2]
        nrm = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-9)
        mid = (approach[:2] + s[:2]) / 2
        for z in sorted({cruise, over}):
            for off in dc.side_offsets_m:
                for sign in (1, -1):
                    via = np.array([*(mid + sign * off * nrm), z])
                    yield f"side{'+' if sign > 0 else '-'}{off * 100:.0f}cm@z{z * 100:.0f}", \
                        rise(z) + [(via, DOWN), (np.array([approach[0], approach[1], z]), DOWN), (approach, DOWN),
                                   (goal, DOWN)]

    def plan(self, start, q0, goal) -> PlanResult:
        t0 = time.monotonic()
        goal = np.asarray(goal, float)
        rows, passing = [], []
        if not self.env.check(q0).ok():
            return PlanResult(None, "", "the robot's present pose is already within the clearance of an obstacle "
                              "(nothing is planned from there)", [], time.monotonic() - t0)
        r = self.kin.solve_ik(goal, DOWN, q0)
        e = self.env.check(r.q) if r.pos_err_m <= self.ik_tol[0] else None
        if e is not None and not e.ok():
            return PlanResult(None, "", f"the goal pose itself is too close to an obstacle ({e.slack_obstacle}, "
                              f"{e.slack_body}) (raise the standoff)", [], time.monotonic() - t0)
        # the choice is "direct" if it passes, else the shortest passing candidate: so the paths (cheap) are made
        # first and checked (about 2 s each) direct first, then shortest first, stopping at the first that passes.
        # Same choice as checking all of them (2026-11-23: 26 candidates a leg, 147 s for "테이프 찍고 빨간 큐브로")
        made = []
        for name, wps in self.candidates(start, q0, goal):
            path = self._path(name, start, q0, wps)
            if path is None:
                rows.append({"name": name, "ok": False, "why": "path generation"})
            else:
                made.append((name, path))
        made.sort(key=lambda np_: (np_[0] != "direct", float(np_[1].length_m)))
        for name, path in made:
            c = self.quick_check(path, q0)
            rows.append({"name": name, **{k: v for k, v in c.items() if k != "q_end"}})
            if c["ok"]:
                passing.append((name, path, c))
                break
        if not passing:
            path, why = self._rrt(start, q0, goal, rows)
            if path is not None:
                passing.append(("rrt", path, rows[-1]))
        if not passing:
            return PlanResult(None, "", "no candidate passed (" + "; ".join(
                f"{r_['name']}: {r_['why']}" for r_ in rows[:4]) + ")", rows, time.monotonic() - t0)
        name, path, c = passing[0] if passing[0][0] == "direct" else min(passing, key=lambda x: x[2]["length_m"])
        return PlanResult(path, name, "", rows, time.monotonic() - t0)

    # ------------------------------------------------------------------ fallback
    def _rrt(self, start, q0, goal, rows):
        dc = self.dc
        rng = np.random.default_rng(dc.seed)
        approach = goal + np.array([0.0, 0.0, dc.approach_up_m])
        nodes_p, nodes_q, parent = [start.p_m.copy()], [np.asarray(q0, float)], [-1]
        if self.wmap is not None:
            lo = self.wmap.origin
            hi = self.wmap.origin + self.wmap.h * (np.array(self.wmap.cell_ok.shape))
        else:
            lo, hi = np.array([-0.45, -0.45, 0.0]), np.array([0.45, 0.45, 0.45])
        lo, hi = lo.copy(), hi.copy()
        lo[2], hi[2] = max(lo[2], dc.z_range_m[0]), min(hi[2], dc.z_range_m[1])
        t_end = time.monotonic() + dc.rrt_time_s
        found = None
        for it in range(dc.rrt_iters):
            if time.monotonic() > t_end:
                break
            x = approach if rng.random() < dc.rrt_goal_bias else rng.uniform(lo, hi)
            k = int(np.argmin(np.linalg.norm(np.array(nodes_p) - x, axis=1)))
            d = x - nodes_p[k]
            dist = float(np.linalg.norm(d))
            if dist < 1e-6:
                continue
            p_new = nodes_p[k] + d * min(1.0, dc.rrt_step_m / dist)
            q_new = self._edge_ok(nodes_p[k], nodes_q[k], p_new)
            if q_new is None:
                continue
            nodes_p.append(p_new)
            nodes_q.append(q_new)
            parent.append(k)
            if np.linalg.norm(p_new - approach) <= dc.rrt_step_m:
                q_a = self._edge_ok(p_new, q_new, approach)
                if q_a is not None:
                    nodes_p.append(approach.copy())
                    nodes_q.append(q_a)
                    parent.append(len(nodes_p) - 2)
                    found = len(nodes_p) - 1
                    break
        if found is None:
            rows.append({"name": "rrt", "ok": False, "why": f"no path in {len(nodes_p)} nodes"})
            return None, "rrt"
        chain = []
        k = found
        while k != -1:
            chain.append(k)
            k = parent[k]
        chain = chain[::-1]
        # shortcut: from each kept node jump to the farthest node it reaches directly
        keep, i = [chain[0]], 0
        while i < len(chain) - 1:
            j = len(chain) - 1
            while j > i + 1 and self._edge_ok(nodes_p[chain[i]], nodes_q[chain[i]], nodes_p[chain[j]]) is None:
                j -= 1
            keep.append(chain[j])
            i = j
        wps = [(nodes_p[k], DOWN) for k in keep[1:]] + [(goal, DOWN)]
        path = self._path("rrt", start, q0, wps)
        if path is None:
            rows.append({"name": "rrt", "ok": False, "why": "path generation"})
            return None, "rrt"
        c = self.quick_check(path, q0)
        rows.append({"name": "rrt", "nodes": len(nodes_p), "waypoints": len(wps),
                     **{k_: v for k_, v in c.items() if k_ != "q_end"}})
        return (path if c["ok"] else None), "rrt"


def concat_paths(legs: list, start_q) -> CartesianPath:
    """One path through several legs (each starts where the one before ends): a stop at every leg's end."""
    P, A, wp = [legs[0].points_m], [legs[0].tool_axis], list(legs[0].waypoint_index)
    n = len(legs[0].points_m)
    for leg in legs[1:]:
        P.append(leg.points_m[1:])
        A.append(leg.tool_axis[1:])
        wp += [n - 1 + w for w in leg.waypoint_index[1:]]
        n += len(leg.points_m) - 1
    meta = {"planner": [leg.meta.get("planner", "") for leg in legs], "legs": len(legs)}
    return CartesianPath(legs[0].path_id, "initial", WORLD, np.vstack(P), np.vstack(A), tuple(sorted(set(wp))),
                         np.asarray(start_q, float).copy(), meta)


def lift_goal(planner: Planner, q0, goal, max_extra_m: float = 0.04, step_m: float = 0.01):
    """The lowest stop over a target the arm can stand at: the goal itself, else up to max_extra_m higher in step_m
    steps (2026-11-23: 1 cm above the red cube, the forearm came within ~1 cm of the 17 cm bottle beside it; from
    3-4 cm up it clears). -> (goal, extra_m, what blocked the goal itself or "")."""
    goal = np.asarray(goal, float)
    blocker = ""
    for k in range(int(round(max_extra_m / step_m)) + 1):
        g = goal + [0.0, 0.0, k * step_m]
        r = planner.kin.solve_ik(g, DOWN, q0)
        if r.pos_err_m > planner.ik_tol[0]:
            continue
        e = planner.env.check(r.q)
        if e.ok(planner.dc.plan_margin_m):
            return g, k * step_m, blocker
        blocker = blocker or e.slack_obstacle
    return goal, 0.0, blocker


def plan_route(planner: Planner, start, q0, goals) -> PlanResult:
    """Through every goal in order (stopping at each: "A 찍고 B로"), ending at the last. Each leg is planned like
    Planner.plan from where the one before ends (its IK solution), then the whole route is checked once more the way
    validation will follow it."""
    t0 = time.monotonic()
    rows, legs, names = [], [], []
    pose, q = start, np.asarray(q0, float)
    for i, g in enumerate(goals):
        res = planner.plan(pose, q, np.asarray(g, float))
        rows += [dict(c, leg=i + 1) for c in res.candidates]
        if res.path is None:
            return PlanResult(None, "", f"leg {i + 1}: {res.reason}", rows, time.monotonic() - t0)
        legs.append(res.path)
        names.append(res.chosen)
        q = track_ik(planner.kin, time_path(res.path, planner.cfg), q).q[-1]
        pose = planner.kin.fk(q)
    path = concat_paths(legs, q0) if len(legs) > 1 else legs[0]
    if len(legs) > 1:
        c = planner.quick_check(path, q0)
        rows.append({"name": "route", **{k: v for k, v in c.items() if k != "q_end"}})
        if not c["ok"]:
            return PlanResult(None, "", f"whole route: {c['why']}", rows, time.monotonic() - t0)
    return PlanResult(path, " + ".join(names), "", rows, time.monotonic() - t0)
