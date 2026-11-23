"""Obstacles seen by the camera in a separate PLANNING model, and the whole-arm clearance check against them (stage 4).

The generated scene file is never changed (its sha is what the real arm program compares at connect). The planning
model is that scene loaded in memory (model.load_scene(cfg, edit_spec)) plus one static body with a box geom per
obstacle of a SceneSnapshot (the conservative boxes of scene_objects.py, already inflated by the perception margins).
It is compiled once per scene version, never per camera frame.

EnvironmentChecker.check(q) looks at EVERY collision geom of the arm and the gripper (RobotIndex.robot_geoms), not only
the TCP: contacts with any obstacle box, and the smallest distance from each arm body to each box (mj_geomDistance,
the convex hulls of the CAD meshes, conservative). A configuration passes only with no contact and every distance
>= clearance_m. Joint values are the same in the planning model and the simulator's model (a static body adds no
joint), so q from either can be checked here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

BODY = "scene_obstacles"


@dataclass
class EnvResult:
    contact: bool
    min_dist_m: float
    body: str = ""                     # arm body of the smallest distance
    obstacle: str = ""                 # obstacle of the smallest distance
    per_body: dict = field(default_factory=dict)      # arm body -> smallest distance to any obstacle

    def ok(self, clearance_m: float) -> bool:
        return not self.contact and self.min_dist_m >= clearance_m


def add_boxes(spec: mujoco.MjSpec, boxes, rgba=(1.0, 0.2, 0.2, 0.25)) -> None:
    """boxes: [(name, lo xyz, hi xyz)] axis-aligned in world."""
    body = spec.worldbody.add_body(name=BODY, pos=[0.0, 0.0, 0.0])
    for name, lo, hi in boxes:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        body.add_geom(name=f"obs_{name}", type=mujoco.mjtGeom.mjGEOM_BOX, size=((hi - lo) / 2).tolist(),
                      pos=((hi + lo) / 2).tolist(), rgba=list(rgba))


class EnvironmentChecker:
    def __init__(self, cfg: dict, boxes, *, clearance_m: float = 0.01, version: str = "", distmax_m: float = 0.2):
        from .model import load_scene
        self.boxes = [(n, np.asarray(lo, float), np.asarray(hi, float)) for n, lo, hi in boxes]
        self.clearance_m, self.version, self.distmax = float(clearance_m), version, float(distmax_m)
        self.m, self.idx, _ = load_scene(cfg, lambda spec: add_boxes(spec, self.boxes) if self.boxes else None)
        self.d = mujoco.MjData(self.m)
        self.obs = np.array([self.m.geom(f"obs_{n}").id for n, _, _ in self.boxes], int)
        self.obs_names = [n for n, _, _ in self.boxes]
        self.robot = np.asarray(self.idx.robot_geoms, int)
        self._obs_set = set(self.obs.tolist())

    @classmethod
    def from_snapshot(cls, cfg: dict, snapshot, **kw) -> "EnvironmentChecker":
        return cls(cfg, snapshot.boxes(), version=snapshot.version, **kw)

    def check(self, q, distance: bool = True) -> EnvResult:
        m, d = self.m, self.d
        d.qpos[self.idx.qpos] = q
        mujoco.mj_fwdPosition(m, d)
        contact = any((c.geom1 in self._obs_set) != (c.geom2 in self._obs_set) for c in d.contact[:d.ncon])
        res = EnvResult(contact, np.inf)
        if not distance or len(self.obs) == 0:
            return res
        for g in self.robot:
            b = m.body(m.geom_bodyid[g]).name
            for k, o in enumerate(self.obs):
                dist = float(mujoco.mj_geomDistance(m, d, int(g), int(o), self.distmax, None))
                if dist < res.per_body.get(b, np.inf):
                    res.per_body[b] = dist
                if dist < res.min_dist_m:
                    res.min_dist_m, res.body, res.obstacle = dist, b, self.obs_names[k]
        return res

    def check_many(self, qs, stride: int = 1, clearance_m: float | None = None) -> tuple[bool, EnvResult, int | None]:
        """All configurations (every `stride`-th, always the last): (ok, the worst result, index of the first
        failure or None). clearance_m: a stricter threshold than self.clearance_m (the planner's margin)."""
        need = self.clearance_m if clearance_m is None else float(clearance_m)
        worst, first_bad = EnvResult(False, np.inf), None
        idx = list(range(0, len(qs), max(stride, 1)))
        if idx and idx[-1] != len(qs) - 1:
            idx.append(len(qs) - 1)
        for k in idx:
            r = self.check(qs[k])
            for b, v in r.per_body.items():
                worst.per_body[b] = min(worst.per_body.get(b, np.inf), v)
            if r.contact or r.min_dist_m < worst.min_dist_m:
                worst.contact |= r.contact
                if r.min_dist_m < worst.min_dist_m:
                    worst.min_dist_m, worst.body, worst.obstacle = r.min_dist_m, r.body, r.obstacle
            if first_bad is None and not r.ok(need):
                first_bad = k
        return first_bad is None, worst, first_bad
