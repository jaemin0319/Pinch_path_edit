"""Simulated test scene for the vision experiments: random everyday objects on the desk, seen by a simulated Astra.

Only for self-tests without the camera and the arm. The generated scene file is not touched: the objects and the
camera are added to the MjSpec in memory (model.load_scene(cfg, edit_spec)).

The camera stands where the real one is calibrated (pac_vision cam2base.yaml + robot_pose.yaml: optical frame ->
base_ref -> world) with the Astra's intrinsics (640 x 480, fx = fy = 570, i.e. fovy 45.7 deg). Colour is rendered as
BGR uint8, depth as uint16 mm like pac_vision's reader: optical Z, 0 below min_m (0.6 m), with distance-dependent noise
and a few dropped pixels. MuJoCo puts pixel centres at W/2 - 0.5, which CameraModel.from_mujoco reproduces: that model
is the "calibration" the perception code gets.

Ground truth (object poses and sizes, the segmentation render) is returned separately and is ONLY for scoring the
perception results; the perception code never sees it.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from .camera_model import CameraModel

SIM_CAM = "astra_sim"
ASTRA_W, ASTRA_H, ASTRA_F = 640, 480, 570.0

# (kind, label shown to people, rgba); sizes are drawn per kind in random_objects
PALETTE = (("red", (0.85, 0.12, 0.10, 1)), ("blue", (0.12, 0.30, 0.85, 1)), ("green", (0.15, 0.65, 0.20, 1)),
           ("yellow", (0.95, 0.80, 0.10, 1)), ("orange", (0.95, 0.45, 0.05, 1)), ("purple", (0.50, 0.20, 0.70, 1)),
           ("white", (0.92, 0.92, 0.92, 1)), ("black", (0.08, 0.08, 0.08, 1)))
KINDS = ("box", "cup", "ball", "bowl", "bottle")


@dataclass
class SimObject:
    name: str
    kind: str                     # box | cup | ball | bowl | bottle
    color: str
    rgba: tuple
    xy: np.ndarray                # world, desk position of the centre
    yaw: float                    # rad (boxes)
    size: np.ndarray              # MuJoCo geom size: box (hx, hy, hz); cylinder (r, hz); sphere (r,)

    @property
    def geom_type(self):
        return {"box": mujoco.mjtGeom.mjGEOM_BOX, "ball": mujoco.mjtGeom.mjGEOM_SPHERE}.get(
            self.kind, mujoco.mjtGeom.mjGEOM_CYLINDER)

    @property
    def height(self) -> float:
        return float(2 * self.size[0] if self.kind == "ball" else 2 * self.size[-1] if self.kind != "box" else
                     2 * self.size[2])

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.xy[0], self.xy[1], self.height / 2])

    @property
    def radius_xy(self) -> float:
        """Radius of the circle around the footprint."""
        if self.kind == "box":
            return float(np.hypot(self.size[0], self.size[1]))
        return float(self.size[0])

    @property
    def top_centre(self) -> np.ndarray:
        return np.array([self.xy[0], self.xy[1], self.height])

    def aabb(self) -> tuple[np.ndarray, np.ndarray]:
        if self.kind == "box":
            c, s = np.cos(self.yaw), np.sin(self.yaw)
            ex = abs(c) * self.size[0] + abs(s) * self.size[1]
            ey = abs(s) * self.size[0] + abs(c) * self.size[1]
        else:
            ex = ey = self.size[0]
        return (np.array([self.xy[0] - ex, self.xy[1] - ey, 0.0]),
                np.array([self.xy[0] + ex, self.xy[1] + ey, self.height]))

    def label(self) -> str:
        return f"{self.color} {self.kind}"

    def summary(self) -> dict:
        lo, hi = self.aabb()
        return {"name": self.name, "label": self.label(), "top_centre_m": self.top_centre.round(4).tolist(),
                "height_m": round(self.height, 4), "aabb_m": [lo.round(4).tolist(), hi.round(4).tolist()]}


def _size(kind: str, rng) -> np.ndarray:
    if kind == "box":
        return np.array([rng.uniform(0.025, 0.045), rng.uniform(0.02, 0.035), rng.uniform(0.03, 0.06)])
    if kind == "cup":
        return np.array([rng.uniform(0.03, 0.04), rng.uniform(0.04, 0.055)])
    if kind == "ball":
        return np.array([rng.uniform(0.028, 0.038)])
    if kind == "bowl":
        return np.array([rng.uniform(0.055, 0.07), rng.uniform(0.02, 0.03)])
    return np.array([rng.uniform(0.022, 0.03), rng.uniform(0.07, 0.10)])        # bottle: tall and thin


def random_objects(rng: np.random.Generator, n: int, cam: CameraModel, *, front_y: float = -1.0,
                   r_range=(0.17, 0.34), theta_deg=(-45.0, 75.0), kinds=None, min_gap_m: float = 0.035,
                   fixed: list | None = None) -> list[SimObject]:
    """n objects on the desk in front of the robot, apart from each other and from the robot plate, all inside the
    camera image. theta is measured like targets.py (from the robot's front, towards +X). fixed: objects placed first."""
    from .frames import polar_to_floor
    out: list[SimObject] = list(fixed or [])
    colors = [c for c in PALETTE if c[0] not in {o.color for o in out}]
    rng.shuffle(colors)
    kinds = list(kinds or KINDS)
    tries = 0
    while len(out) < n + len(fixed or []):
        tries += 1
        if tries > 5000:
            raise RuntimeError("could not place the objects apart from each other")
        kind = kinds[int(rng.integers(len(kinds)))]
        size = _size(kind, rng)
        r, th = rng.uniform(*r_range), np.radians(rng.uniform(*theta_deg))
        xy = polar_to_floor(r, th, front_y)[:2]
        color, rgba = colors[len(out) % len(colors)]
        o = SimObject(f"obj{len(out)}", kind, color, rgba, xy, float(rng.uniform(0, np.pi)), size)
        if np.hypot(*xy) - o.radius_xy < 0.14:                     # the 18 cm plate (corner 12.7 cm) + room
            continue
        if any(np.hypot(*(xy - p.xy)) < o.radius_xy + p.radius_xy + min_gap_m for p in out):
            continue
        lo, hi = o.aabb()
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (0.0, hi[2])])
        uv, front = cam.project(corners)
        if not front.all() or uv[:, 0].min() < 20 or uv[:, 0].max() > cam.width - 20 or uv[:, 1].min() < 20 \
                or uv[:, 1].max() > cam.height - 20:
            continue
        out.append(o)
    return out


def camera_pose_from_calibration(R_cam2base, t_cam2base) -> tuple[np.ndarray, np.ndarray]:
    """(position, MuJoCo camera xmat) in world for a pac_vision cam2base (P_base = R P_cam + t, optical frame) and the
    robot pose currently set in canvas (set_robot_pose)."""
    from .camera_model import MJ_TO_OPTICAL
    from .canvas import cal_dir_to_world, cal_to_world
    R = np.asarray(R_cam2base, float)
    pos = np.asarray(cal_to_world(np.asarray(t_cam2base, float)), float).reshape(3)
    R_world_opt = np.column_stack([np.asarray(cal_dir_to_world(R[:, k]), float).reshape(3) for k in range(3)])
    return pos, R_world_opt @ MJ_TO_OPTICAL


def add_camera(spec: mujoco.MjSpec, pos, xmat, name: str = SIM_CAM, height: int = ASTRA_H, f: float = ASTRA_F):
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(xmat, float).reshape(9))
    spec.worldbody.add_camera(name=name, pos=list(map(float, pos)), quat=q.tolist(),
                              fovy=float(np.degrees(2 * np.arctan(0.5 * height / f))))


def add_objects(spec: mujoco.MjSpec, objects: list[SimObject]) -> None:
    for o in objects:
        b = spec.worldbody.add_body(name=o.name, pos=[float(o.xy[0]), float(o.xy[1]), o.height / 2],
                                    quat=[float(np.cos(o.yaw / 2)), 0.0, 0.0, float(np.sin(o.yaw / 2))])
        size = list(map(float, o.size)) + [0.0] * (3 - len(o.size))
        b.add_geom(name=o.name, type=o.geom_type, size=size, rgba=list(o.rgba))


@dataclass
class SimWorld:
    m: mujoco.MjModel
    idx: object
    cfg: dict
    objects: list
    cam: CameraModel                         # the "calibration" handed to the perception code
    d: mujoco.MjData = field(init=False)

    def __post_init__(self):
        self.d = mujoco.MjData(self.m)
        from .model import ready_q
        self.d.qpos[:] = ready_q(self.m)
        mujoco.mj_forward(self.m, self.d)

    def set_q(self, q) -> None:
        self.d.qpos[self.idx.qpos] = q
        mujoco.mj_forward(self.m, self.d)

    def object_geoms(self) -> dict:
        return {o.name: self.m.geom(o.name).id for o in self.objects}


def build_world(cfg: dict, objects: list[SimObject], cam_pos, cam_xmat) -> SimWorld:
    from .model import load_scene

    def edit(spec):
        add_camera(spec, cam_pos, cam_xmat)
        add_objects(spec, objects)
    m, idx, _ = load_scene(cfg, edit)
    w = SimWorld(m, idx, cfg, objects, None)
    w.cam = CameraModel.from_mujoco(m, w.d, SIM_CAM, ASTRA_W, ASTRA_H)
    return w


class Camera:
    """Colour / depth / segmentation renders of the simulated Astra (one renderer, reused)."""

    def __init__(self, world: SimWorld, min_m: float = 0.6, max_m: float = 4.0):
        self.w, self.min_m, self.max_m = world, min_m, max_m
        self.r = mujoco.Renderer(world.m, ASTRA_H, ASTRA_W)

    def colour(self) -> np.ndarray:
        self.r.disable_depth_rendering()
        self.r.disable_segmentation_rendering()
        self.r.update_scene(self.w.d, camera=SIM_CAM)
        return np.ascontiguousarray(self.r.render()[:, :, ::-1])         # RGB -> BGR like OpenCV / the monitor

    def depth_mm(self, rng: np.random.Generator | None = None, noise_k: float = 0.0025, drop: float = 0.01
                 ) -> np.ndarray:
        """uint16 mm optical Z; noise sigma = noise_k * Z^2 m (about 1.6 mm at 0.8 m), `drop` of pixels lost."""
        self.r.disable_segmentation_rendering()
        self.r.enable_depth_rendering()
        self.r.update_scene(self.w.d, camera=SIM_CAM)
        z = self.r.render().astype(np.float64)
        self.r.disable_depth_rendering()
        if rng is not None:
            z = z + rng.normal(0.0, 1.0, z.shape) * noise_k * z * z
        mm = np.round(z * 1000.0)
        mm[(z < self.min_m) | (z > self.max_m) | ~np.isfinite(z)] = 0
        if rng is not None and drop > 0:
            mm[rng.random(z.shape) < drop] = 0
        return mm.astype(np.uint16)

    def segmentation_truth(self) -> dict:
        """object name -> bool mask (ground truth for scoring only)."""
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.w.d, camera=SIM_CAM)
        seg = self.r.render()
        self.r.disable_segmentation_rendering()
        ids, types = seg[:, :, 0], seg[:, :, 1]
        out = {}
        for name, g in self.w.object_geoms().items():
            out[name] = (types == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids == g)
        return out

    def close(self) -> None:
        self.r.close()
