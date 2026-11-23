"""Task-specific workspace map: where the TCP can be with the tool pointing DOWN, computed offline (stage 1).

This is NOT the arm's full dexterous workspace. It covers one tool attitude (the demo's tool axis straight down, roll
about it free, as the 5-D IK leaves it) and says, for a 3-D grid of TCP positions, whether this model can hold that
pose with margins ABOVE the validation thresholds:
  IK converges (validation's IK tolerances), joints inside [lo + margin + extra, hi - margin - extra],
  sigma_min(Jp) >= sigma_factor x limits.sigma_min_m_per_rad, 0 contacts, floor (desk + plate) and self clearance
  >= the validation clearances + extra.

How the grid is filled: breadth-first from the start pose (ready / the real arm's HOME). Every node is solved with the
solution of the neighbour it was reached from as the IK seed (up to `seeds_per_node` neighbours try), the way
validation's track_ik follows a path sample by sample. A solution that jumps more than edge_jump_rad from that
neighbour is a branch switch and is not taken. So the map holds the nodes reachable on ONE continuous IK branch from the
start, not every point with some IK solution; an isolated node or a second branch is never marked reachable.

A grid CELL (cube between 8 nodes) is inside only if all 8 nodes are reachable AND all 12 cell edges are continuous
(|dq| <= edge_jump_rad = validation's branch-switch rate x node spacing). A query point is inside only if every cell it touches is inside (points on a face or an edge
touch 2-8 cells). A segment is inside only if every cell it passes through is inside (exact traversal: one midpoint
between consecutive grid-plane crossings). Anything outside the grid is outside. Unclear = outside.

The map is a fast preview (drag colouring, quick rejection). It does not prove a path safe between nodes or along the
executed spline: pinch_sim.validation stays the only thing that allows execution. It knows nothing about obstacles
other than the desk, the plate and the robot itself.

Versioning: the file name and header carry a digest of everything the result depends on (the compiled model's
collision geometry, joint ranges and TCP, the IK / limit / clearance config, the start pose, this module's spec and
MAP_VERSION). A map whose digest differs from the running simulator's is refused, never reused.

    python -m pinch_sim.workspace_map                  # demo profile -> workspace_maps/<digest>.npz
    python -m pinch_sim.workspace_map --real-arm       # the real arm's profile (robot.yaml ranges, HOME)
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from .collision import CollisionChecker
from .frames import DOWN
from .kinematics import Kinematics
from .model import ROOT, RobotIndex, ready_q

MAP_VERSION = 1
DEFAULT_DIR = ROOT / "workspace_maps"
NEIGHBOURS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
FACE_EPS = 1e-6          # fraction of a cell: a point this close to a grid plane touches the cells on both sides


class StaleMap(ValueError):
    """The map was made for another model / config / start pose than the running one."""


@dataclass(frozen=True)
class MapSpec:
    h_m: float = 0.01                      # node spacing
    x_m: tuple = (-0.46, 0.46)             # node range (world, m)
    y_m: tuple = (-0.46, 0.46)
    z_m: tuple = (0.0, 0.46)
    tool_axis: tuple = (0.0, 0.0, -1.0)    # the one tool attitude this map is for (DOWN)
    joint_extra_rad: float = 0.02          # beyond limits.joint_margin_rad
    sigma_factor: float = 1.1              # node sigma_min >= this x limits.sigma_min_m_per_rad
    floor_extra_m: float = 0.005           # beyond validation.floor_clearance_m
    self_extra_m: float = 0.003            # beyond validation.self_clearance_m
    edge_jump_rate: float | None = None    # rad per m between neighbouring nodes on one IK branch; None = validation's
                                           # own rate: ik_jump_rad per IK sample of at most v_max_m_s x dt_plan_s
    seeds_per_node: int = 3                # neighbours that may try to solve a node
    ik_max_iter: int = 60                  # a neighbour seed converges in ~4 iterations; failures stop early

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(self).items()}


def _thresholds(cfg: dict, spec: MapSpec) -> dict:
    lim, vc, pc = cfg["limits"], cfg["validation"], cfg["path"]
    return {"joint_margin_rad": float(lim["joint_margin_rad"]) + spec.joint_extra_rad,
            "sigma_min": float(lim["sigma_min_m_per_rad"]) * spec.sigma_factor,
            "floor_clearance_m": float(vc["floor_clearance_m"]) + spec.floor_extra_m,
            "self_clearance_m": float(vc["self_clearance_m"]) + spec.self_extra_m,
            "ik_pos_tol_m": float(vc["ik_pos_tol_m"]), "ik_axis_tol_deg": float(vc["ik_axis_tol_deg"]),
            "tcp_z_min_m": float(pc["tcp_z_min_m"]), "radial_max_m": float(pc["radial_max_m"]),
            "edge_jump_rad": edge_jump_rate(cfg, spec) * spec.h_m}


def edge_jump_rate(cfg: dict, spec: MapSpec) -> float:
    """Largest joint change per metre of TCP motion still counted as one continuous IK branch. Validation's track_ik
    samples the path at dt_plan_s with a peak speed v_max_m_s (<= v_max x dt_plan per sample) and calls a sample a
    branch switch beyond ik_jump_rad; the map uses the same rate over its node spacing."""
    if spec.edge_jump_rate is not None:
        return float(spec.edge_jump_rate)
    tc = cfg["timing"]
    return float(cfg["validation"]["ik_jump_rad"]) / (float(tc["v_max_m_s"]) * float(tc["dt_plan_s"]))


def model_digest(m: mujoco.MjModel, idx: RobotIndex) -> str:
    """Digest of what the map depends on in the COMPILED model (the real-arm profile moves the desk at load time, so
    the XML file's sha is not enough): collision geometry, kinematic tree, joint ranges in use, TCP site."""
    h = hashlib.sha256()
    arrays = (m.geom_type, m.geom_size, m.geom_pos, m.geom_quat, m.geom_bodyid, m.geom_contype, m.geom_conaffinity,
              m.geom_dataid, m.body_pos, m.body_quat, m.body_parentid, m.jnt_axis, m.jnt_pos, m.jnt_qposadr,
              m.site_pos[idx.tcp_site], m.site_quat[idx.tcp_site], m.mesh_vert, m.mesh_face, idx.lo, idx.hi,
              idx.robot_geoms, idx.support_geoms, np.array([idx.base_geom]), m.exclude_signature)
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def map_digest(m: mujoco.MjModel, idx: RobotIndex, cfg: dict, spec: MapSpec, start_q) -> str:
    doc = {"v": MAP_VERSION, "model": model_digest(m, idx), "ik": cfg["ik"], "thresholds": _thresholds(cfg, spec),
           "spec": spec.to_dict(), "start_q": np.round(np.asarray(start_q, float), 9).tolist()}
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


@dataclass
class PathWorkspace:
    """One path against the map: per segment P[i] -> P[i+1], True = inside."""
    seg_inside: np.ndarray
    point_inside: np.ndarray

    @property
    def n_outside(self) -> int:
        return int((~self.seg_inside).sum())

    @property
    def inside(self) -> bool:
        return bool(self.seg_inside.all()) and bool(self.point_inside.all())

    @property
    def first_outside(self) -> int | None:
        bad = np.flatnonzero(~self.seg_inside)
        return int(bad[0]) if bad.size else None


@dataclass
class WorkspaceMap:
    origin: np.ndarray               # world position of node (0, 0, 0)
    h: float
    node_ok: np.ndarray              # (nx, ny, nz) bool: reached on the start's IK branch with all margins
    cell_ok: np.ndarray              # (nx-1, ny-1, nz-1) bool
    q: np.ndarray                    # (nx, ny, nz, 6) float32 IK solution of reachable nodes (NaN elsewhere)
    metrics: dict                    # name -> (nx, ny, nz) float32: sigma, joint margin, floor / self clearance
    digest: str
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ queries
    def _cells_all_ok(self, f: np.ndarray) -> np.ndarray:
        """f: (M, 3) positions in cell units. True where every cell the point touches is inside."""
        lo = np.floor(f - FACE_EPS).astype(np.int64)
        hi = np.floor(f + FACE_EPS).astype(np.int64)
        shape = np.array(self.cell_ok.shape)
        ok = np.ones(len(f), bool)
        for sx in (lo[:, 0], hi[:, 0]):
            for sy in (lo[:, 1], hi[:, 1]):
                for sz in (lo[:, 2], hi[:, 2]):
                    c = np.column_stack([sx, sy, sz])
                    inb = np.all((c >= 0) & (c < shape), axis=1)
                    v = np.zeros(len(f), bool)
                    v[inb] = self.cell_ok[c[inb, 0], c[inb, 1], c[inb, 2]]
                    ok &= v
        return ok

    def points_inside(self, points) -> np.ndarray:
        P = np.atleast_2d(np.asarray(points, float))
        return self._cells_all_ok((P - self.origin) / self.h)

    def segments_inside(self, points) -> np.ndarray:
        """(N-1,) for the polyline points (N, 3): every cell each segment passes through is inside."""
        P = np.atleast_2d(np.asarray(points, float))
        if len(P) < 2:
            return np.zeros(0, bool)
        fa, fb = (P[:-1] - self.origin) / self.h, (P[1:] - self.origin) / self.h
        d = fb - fa
        lo, hi = np.minimum(fa, fb), np.maximum(fa, fb)
        i0, i1 = np.ceil(lo), np.floor(hi)                        # integer planes strictly crossed (per axis)
        n_cross = np.where(np.abs(d) > 1e-12, np.maximum(i1 - i0 + 1, 0), 0).astype(int)
        kmax = int(n_cross.sum(axis=1).max()) if len(n_cross) else 0
        S = len(fa)
        ts = np.full((S, kmax + 2), np.nan)
        ts[:, 0], ts[:, 1] = 0.0, 1.0
        col = np.full(S, 2)
        for ax in range(3):
            for j in range(int(n_cross[:, ax].max()) if S else 0):
                has = n_cross[:, ax] > j
                plane = i0[has, ax] + j
                t = (plane - fa[has, ax]) / d[has, ax]
                rows = np.flatnonzero(has)
                ts[rows, col[rows]] = t
                col[rows] += 1
        ts = np.sort(ts, axis=1)                                  # NaN last
        mid = 0.5 * (ts[:, :-1] + ts[:, 1:])
        good = np.isfinite(mid)
        r, k = np.nonzero(good)
        pts = fa[r] + mid[r, k][:, None] * d[r]
        ok_mid = self._cells_all_ok(pts)
        seg_ok = np.ones(S, bool)
        np.logical_and.at(seg_ok, r, ok_mid)
        seg_ok &= self._cells_all_ok(fa) & self._cells_all_ok(fb)
        return seg_ok

    def check_path(self, points) -> PathWorkspace:
        P = np.atleast_2d(np.asarray(points, float))
        return PathWorkspace(self.segments_inside(P), self.points_inside(P))

    # ------------------------------------------------------------------ files
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, version=MAP_VERSION, origin=self.origin, h=self.h, node_ok=self.node_ok,
                            cell_ok=self.cell_ok, q=self.q, digest=self.digest,
                            meta=json.dumps(self.meta, ensure_ascii=False),
                            **{f"metric_{k}": v for k, v in self.metrics.items()})
        return path

    @classmethod
    def load(cls, path: str | Path, expect_digest: str | None = None) -> "WorkspaceMap":
        with np.load(path, allow_pickle=False) as z:
            if int(z["version"]) != MAP_VERSION:
                raise StaleMap(f"{path}: map version {int(z['version'])} != {MAP_VERSION}")
            digest = str(z["digest"])
            if expect_digest is not None and digest != expect_digest:
                raise StaleMap(f"{path}: made for another model/config/start pose ({digest[:12]} != "
                               f"{expect_digest[:12]})")
            metrics = {k[len("metric_"):]: z[k] for k in z.files if k.startswith("metric_")}
            return cls(z["origin"].astype(float), float(z["h"]), z["node_ok"], z["cell_ok"], z["q"], metrics, digest,
                       json.loads(str(z["meta"])))


def map_path(digest: str, directory: str | Path = DEFAULT_DIR) -> Path:
    return Path(directory) / f"workspace_{digest[:16]}.npz"


def load_for(m, idx, cfg, start_q=None, spec: MapSpec | None = None, directory=DEFAULT_DIR) -> WorkspaceMap:
    """The map made for exactly this model / config / start pose, or StaleMap / FileNotFoundError."""
    spec = spec or MapSpec()
    start_q = ready_q(m)[idx.qpos] if start_q is None else start_q
    digest = map_digest(m, idx, cfg, spec, start_q)
    path = map_path(digest, directory)
    if not path.exists():
        raise FileNotFoundError(f"no workspace map {path.name} for this model/config (build it: "
                                f"python -m pinch_sim.workspace_map{' --real-arm' if cfg.get('real_arm') else ''})")
    return WorkspaceMap.load(path, digest)


# ---------------------------------------------------------------------------------------------- build
def build(m: mujoco.MjModel, idx: RobotIndex, cfg: dict, spec: MapSpec | None = None, start_q=None,
          progress=None) -> WorkspaceMap:
    spec = spec or MapSpec()
    th = _thresholds(cfg, spec)
    start_q = ready_q(m)[idx.qpos] if start_q is None else np.asarray(start_q, float)
    ik_cfg = dict(cfg["ik"], max_iter=spec.ik_max_iter)
    kin, col = Kinematics(m, idx, ik_cfg), CollisionChecker(m, idx)
    axis = np.asarray(spec.tool_axis, float)
    h = float(spec.h_m)
    origin = np.array([spec.x_m[0], spec.y_m[0], spec.z_m[0]], float)
    shape = tuple(int(round((r[1] - r[0]) / h)) + 1 for r in (spec.x_m, spec.y_m, spec.z_m))
    node_ok = np.zeros(shape, bool)
    tries = np.zeros(shape, np.int8)
    Q = np.full(shape + (6,), np.nan, np.float32)
    metrics = {k: np.full(shape, np.nan, np.float32) for k in ("sigma", "joint_margin", "floor_clr", "self_clr")}
    fail = {k: 0 for k in ("prefilter", "ik", "branch_jump", "joint_margin", "sigma", "contact", "floor", "self")}
    t0 = time.perf_counter()

    def pos(n) -> np.ndarray:
        return origin + h * np.asarray(n, float)

    def prefilter(p) -> bool:
        return p[2] >= th["tcp_z_min_m"] - 1e-12 and np.hypot(p[0], p[1]) <= th["radial_max_m"] + 1e-12

    def evaluate(n, seed) -> str:
        """'' = node reachable from this seed (stored), else the reason."""
        p = pos(n)
        r = kin.solve_ik(p, axis, seed, q_ref=seed)
        if r.pos_err_m > th["ik_pos_tol_m"] or r.axis_err_deg > th["ik_axis_tol_deg"]:
            return "ik"
        q = r.q
        if np.max(np.abs(q - seed)) > th["edge_jump_rad"]:
            return "branch_jump"
        jm = float(np.min(np.minimum(q - idx.lo, idx.hi - q)))
        if jm < th["joint_margin_rad"]:
            return "joint_margin"
        s = kin.sigma_min(q)
        if s < th["sigma_min"]:
            return "sigma"
        c = col.check(q)
        if c.in_contact:
            return "contact"
        if c.floor_clearance_m < th["floor_clearance_m"]:
            return "floor"
        if c.self_clearance_m < th["self_clearance_m"]:
            return "self"
        node_ok[n], Q[n] = True, q
        metrics["sigma"][n], metrics["joint_margin"][n] = s, jm
        metrics["floor_clr"][n], metrics["self_clr"][n] = c.floor_clearance_m, c.self_clearance_m
        return ""

    # root: the node nearest the start TCP, solved from the start pose itself
    p_start = kin.fk(start_q).p_m
    root = tuple(int(v) for v in np.clip(np.round((p_start - origin) / h), 0, np.array(shape) - 1))
    if np.linalg.norm(pos(root) - p_start) > h * np.sqrt(3) / 2 + 1e-9:
        raise RuntimeError(f"start TCP {p_start.round(3).tolist()} is outside the grid {spec.x_m} x {spec.y_m} x "
                           f"{spec.z_m}: the start node must be the one around it")
    queue: deque = deque()
    why = evaluate(root, start_q) if prefilter(pos(root)) else "prefilter"
    if why:
        raise RuntimeError(f"start node {root} at {pos(root).round(3).tolist()} is not reachable ({why})")
    queue.append(root)
    n_ik = 1
    while queue:
        n = queue.popleft()
        seed = Q[n].astype(float)
        for dn in NEIGHBOURS:
            nb = tuple(int(v) for v in np.asarray(n) + dn)
            if any(c < 0 or c >= s for c, s in zip(nb, shape)) or node_ok[nb] or tries[nb] >= spec.seeds_per_node:
                continue
            if not prefilter(pos(nb)):
                tries[nb] = spec.seeds_per_node
                fail["prefilter"] += 1
                continue
            tries[nb] += 1
            n_ik += 1
            why = evaluate(nb, seed)
            if why:
                fail[why] += 1
            else:
                queue.append(nb)
        if progress is not None and n_ik % 5000 == 0:
            progress(n_ik, int(node_ok.sum()), time.perf_counter() - t0)

    # continuity of the 3 x 4 edges of every cell, then the cells
    def edge(axis_: int) -> np.ndarray:
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis_], b[axis_] = slice(0, -1), slice(1, None)
        both = node_ok[tuple(a)] & node_ok[tuple(b)]
        dq = np.max(np.abs(Q[tuple(a)] - Q[tuple(b)]), axis=-1)       # NaN (unreached node) -> not continuous
        return both & (np.nan_to_num(dq, nan=np.inf) <= th["edge_jump_rad"])

    ex, ey, ez = edge(0), edge(1), edge(2)            # (nx-1, ny, nz), (nx, ny-1, nz), (nx, ny, nz-1)
    cell = np.ones(tuple(s - 1 for s in shape), bool)
    for dy in (0, 1):
        for dz in (0, 1):
            cell &= ex[:, dy:dy + shape[1] - 1, dz:dz + shape[2] - 1]
    for dx in (0, 1):
        for dz in (0, 1):
            cell &= ey[dx:dx + shape[0] - 1, :, dz:dz + shape[2] - 1]
    for dx in (0, 1):
        for dy in (0, 1):
            cell &= ez[dx:dx + shape[0] - 1, dy:dy + shape[1] - 1, :]
    elapsed = time.perf_counter() - t0
    meta = {"spec": spec.to_dict(), "thresholds": th, "start_q": start_q.round(9).tolist(),
            "start_tcp_m": p_start.round(6).tolist(), "root": list(root), "shape": list(shape),
            "nodes_reachable": int(node_ok.sum()), "cells_inside": int(cell.sum()), "ik_solves": n_ik,
            "failures": fail, "build_s": round(elapsed, 2), "profile": "real_arm" if cfg.get("real_arm") else "demo",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return WorkspaceMap(origin, h, node_ok, cell, Q, metrics, map_digest(m, idx, cfg, spec, start_q), meta)


# ---------------------------------------------------------------------------------------------- CLI
def _load_profile(real: bool, robot_yaml: str | None = None):
    from .model import load_config, load_scene
    cfg = load_config()
    if real:
        from .real_arm import RealArm, apply_profile
        cfg = apply_profile(cfg, RealArm.load(robot_yaml))
    m, idx, _ = load_scene(cfg)
    return m, idx, cfg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build the task-specific workspace map (tool axis down)")
    ap.add_argument("--real-arm", action="store_true", help="the real arm's profile (robot.yaml ranges and HOME)")
    ap.add_argument("--robot-yaml", help="--real-arm: robot.yaml (default manipulator_control_ws/config/robot.yaml)")
    ap.add_argument("--h", type=float, default=MapSpec.h_m, help="node spacing, m")
    ap.add_argument("--out", default=str(DEFAULT_DIR), help="directory for the map files")
    a = ap.parse_args(argv)
    m, idx, cfg = _load_profile(a.real_arm, a.robot_yaml)
    spec = dataclasses.replace(MapSpec(), h_m=a.h)
    wmap = build(m, idx, cfg, spec, progress=lambda n, ok, t: print(f"  {n} IK solves, {ok} nodes, {t:.0f} s",
                                                                       flush=True))
    path = wmap.save(map_path(wmap.digest, a.out))
    print(json.dumps({"file": str(path), **{k: wmap.meta[k] for k in ("profile", "shape", "nodes_reachable",
                                                                       "cells_inside", "ik_solves", "failures",
                                                                       "build_s")}}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
