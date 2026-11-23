"""Masks + depth + calibration -> 3-D objects on the desk, their conservative boxes and a goal above one (stages 2-3).

Inputs, all from one moment: the colour frame's masks (gemini_seg.SegObject), the depth frame in the same pixel grid,
the camera calibration (a Deprojector) and the robot's joint state. No object pose from anywhere else is used.

1. Every depth pixel -> a world point (Deprojector). The robot, its base and the plate are removed with a mask rendered
   from the robot MODEL at the measured joint state, seen from the calibrated camera (KnownGeometry; the same on the
   real camera), dilated a few pixels - but only where the measured depth is not clearly IN FRONT of the model's
   surface (known_depth_tol_m): an object standing between the camera and the robot stays an object (without that,
   a bottle in front of the robot base lost its top 5 cm, measured 2026-11-23). The desk is removed by height.
2. Each mask (eroded by erode_px: its edge pixels are often the desk or a neighbour) -> the points above the desk.
   The point grid is first smoothed inside the object (smooth_px x smooth_px mean of the valid points of the same
   mask), which takes the depth noise (~2 mm at 1 m) out of heights and normals. top_z = the highest smoothed point
   (a high percentile of raw heights sits several mm under the top of a round object; measured on a ball).
   Top centre = the middle of the x, y extent (2nd..98th percentile) of the points on the TOP FACE: surface normal
   (from the smoothed grid) within top_normal_deg of vertical and within top_band_m of top_z. Geometry uses the whole
   mask (erosion only decides whether the depth inside is usable). A plain height band also catches the camera-facing
   side wall just under the rim and pulls the centre 1-2 cm towards the camera (measured 2026-11-23 on the simulated
   Astra); fewer than 10 top-face points -> the plain band of top_band_fallback_m. The band is narrow (5 mm): at
   1.2 m the normals are noisy enough to let 20-40 deg side points of a ball through, and only the camera-facing
   ones are seen (13 mm bias with a 15 mm band, measured).
   Conservative box: the visible extent (1st..99th percentile of x, y) united with its mirror image about the top
   centre (the side away from the camera is not seen; everyday objects - cups, bottles, boxes, balls, bowls - are
   about symmetric about their top centre), + margin_xy_m; z from the desk to top_z + margin_z_m.
3. Too few valid depth points in a mask (transparent, black, too close): status "measure_failed" and a tall column
   (unknown_height_m) over the mask's footprint on the desk plane, so nothing plans through it. Enough depth but
   nothing above min_height_m (a sheet of paper, a marker): status "flat", a low box (flat_height_m) over what the
   depth shows of it. Not removed: from depth alone a transparent object standing up can look flat (the desk is
   seen through it); the low box keeps the arm off it, it does not prove it flat.
   Named objects whose boxes overlap mostly (a bottle and its cap) become one: union box, the larger mask's name.
4. Depth blobs above the desk that no mask covers -> "unknown" obstacles (1 cm desk grid, connected cells). A wrong or
   missing Gemini mask never removes a physical obstacle. A blob whose box overlaps a named object's box is the rest
   of that object (a mask that covered only part of it): the named box grows to the union instead of a duplicate.
5. SceneSnapshot: the objects, a version (digest of the boxes, labels and the calibration) and the frame time. Every
   plan / validation is bound to that version.

The target point above an object: (top centre x, y, top_z + standoff_m). The TCP is the gripper tip, the lowest point
of the tool, so the standoff is the clearance of the whole tool; it must exceed margin_z_m + the planner's clearance,
or the goal itself would be inside the target's inflated box.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .camera_model import MJ_TO_OPTICAL, CameraModel


@dataclass(frozen=True)
class PerceptionConfig:
    min_height_m: float = 0.01
    erode_px: int = 2
    min_points: int = 30
    min_valid_ratio: float = 0.3          # of the (eroded) mask pixels that have depth
    top_percentile: float = 95.0
    top_band_m: float = 0.005          # 15 mm let noisy-normal side points of a ball in (bias towards the camera)
    top_normal_deg: float = 20.0
    top_band_fallback_m: float = 0.004
    smooth_px: int = 5
    margin_xy_m: float = 0.02
    margin_z_m: float = 0.01
    unknown_height_m: float = 0.35        # column for an object whose depth could not be measured
    flat_height_m: float = 0.02           # box over an object that shows no height (paper, markers)
    flat_min_points: int = 200            # this many depth points and none above the desk = flat (a black-and-white
                                          # board shows depth on its white parts only: ~25 % of it)
    far_m: float = 0.65                   # obstacles wholly farther than this from the robot base (horizontally)
                                          # cannot be touched by the arm: listed, not planned around
    known_dilate_px: int = 4
    known_depth_tol_m: float = 0.025
    cluster_grid_m: float = 0.01
    cluster_min_points: int = 40
    mask_dilate_px: int = 3               # depth pixels this close to a mask belong to it (not an extra unknown)
    standoff_m: float = 0.04              # TCP above the target's top (the gripper tip is the TCP)


@dataclass
class SceneObject:
    oid: str
    label: str
    source: str                           # gemini | depth
    status: str                           # ok | measure_failed
    n_points: int
    valid_ratio: float
    top_centre: np.ndarray | None         # world m
    box_lo: np.ndarray                    # conservative box, world m
    box_hi: np.ndarray
    mask_area_px: int = 0
    mask_format: str = ""                 # how Gemini gave the mask (polygon / png / box / partial)

    @property
    def top_z(self) -> float | None:
        return None if self.top_centre is None else float(self.top_centre[2])

    def summary(self) -> dict:
        return {"id": self.oid, "label": self.label, "source": self.source, "status": self.status,
                "n_points": self.n_points, "valid_ratio": round(self.valid_ratio, 3),
                "top_centre_m": None if self.top_centre is None else self.top_centre.round(4).tolist(),
                "box_m": [self.box_lo.round(4).tolist(), self.box_hi.round(4).tolist()], "mask_area_px": self.mask_area_px}


@dataclass
class SceneSnapshot:
    objects: list
    calibration_hash: str
    t_frame: float
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    @property
    def version(self) -> str:
        doc = {"cal": self.calibration_hash, "objects": [
            (o.label, o.status, np.round(o.box_lo, 3).tolist(), np.round(o.box_hi, 3).tolist()) for o in self.objects]}
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]

    far_m: float = 0.65

    def boxes(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Obstacle boxes for planning: all but those wholly beyond far_m from the robot base (out of reach)."""
        return [(o.oid, o.box_lo, o.box_hi) for o in self.objects if _near(o, self.far_m)]


def _near(o: "SceneObject", far_m: float) -> bool:
    """Some part of the box within far_m of the robot base (world x, y = 0) on the desk plane."""
    dx = max(o.box_lo[0], 0.0, -o.box_hi[0]) if o.box_lo[0] > 0 or o.box_hi[0] < 0 else 0.0
    dy = max(o.box_lo[1], 0.0, -o.box_hi[1]) if o.box_lo[1] > 0 or o.box_hi[1] < 0 else 0.0
    return float(np.hypot(dx, dy)) <= far_m


# ---------------------------------------------------------------------------------------------- geometry
class PinholeDeprojector:
    """Calibrated pinhole camera whose depth frame is registered to the colour frame (the simulated Astra). The real
    Astra needs pac_vision's RGB->depth registration instead (pac_calib.PacVisionCamera); not implemented here yet."""

    def __init__(self, cam: CameraModel, z_offset_m: float = 0.0):
        if np.any(np.abs(cam.dist) > 0):
            raise ValueError("PinholeDeprojector: lens distortion not supported")
        self.cam, self.z_offset_m = cam, z_offset_m

    def points(self, depth_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(H, W, 3) world points (NaN where no depth) and the valid mask."""
        K = self.cam.K
        h, w = depth_mm.shape
        valid = depth_mm > 0
        Z = depth_mm.astype(np.float64) / 1000.0 - self.z_offset_m
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        pc = np.stack([(u - K[0, 2]) / K[0, 0] * Z, (v - K[1, 2]) / K[1, 1] * Z, Z], axis=-1)
        P = (pc - self.cam.t_cw) @ self.cam.R_cw              # R_cw^T (p - t), row vectors
        P[~valid] = np.nan
        return P, valid


class KnownGeometry:
    """Pixels covered by what the model already knows (robot links at the given joints, the fixed base, the plate),
    rendered from the calibrated camera: these are not obstacles."""

    def __init__(self, cfg: dict, cam: CameraModel, dilate_px: int = 4):
        from .model import load_scene
        self.cam, self.dilate_px = cam, dilate_px
        pos = cam.center_world
        xmat = cam.R_cw.T @ MJ_TO_OPTICAL
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, xmat.reshape(9))
        fovy = float(np.degrees(2 * np.arctan(0.5 * cam.height / cam.K[1, 1])))

        def edit(spec):
            spec.worldbody.add_camera(name="known_geometry_cam", pos=pos.tolist(), quat=q.tolist(), fovy=fovy)
        self.m, self.idx, _ = load_scene(cfg, edit)
        self.d = mujoco.MjData(self.m)
        names = {self.m.geom(g).name for g in range(self.m.ngeom)}
        keep = set(self.idx.robot_geoms.tolist()) | {self.idx.base_geom}
        if "base_plate" in names:
            keep.add(self.m.geom("base_plate").id)
        # the robot's visual meshes too (collision hulls are hidden in group 3 on some bodies)
        robot_bodies = {int(self.m.geom_bodyid[g]) for g in self.idx.robot_geoms}
        keep |= {g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in robot_bodies
                 or (int(self.m.geom_bodyid[g]) == 0 and self.m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH)}
        self.keep = np.array(sorted(keep))
        self.r = mujoco.Renderer(self.m, cam.height, cam.width)
        self.r.enable_segmentation_rendering()
        self.opt = mujoco.MjvOption()
        for gi in range(len(self.opt.geomgroup)):
            self.opt.geomgroup[gi] = 1                       # draw hidden collision groups as well

    def mask(self, q, depth_mm: np.ndarray | None = None, tol_m: float = 0.025) -> np.ndarray:
        """Pixels of the robot / base / plate at joints q (dilated). With the measured depth: minus the pixels whose
        measured depth is more than tol_m nearer than the model's surface there (something in front of the robot)."""
        import cv2
        self.d.qpos[self.idx.qpos] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, camera="known_geometry_cam", scene_option=self.opt)
        seg = self.r.render()
        m = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], self.keep)
        k = 2 * self.dilate_px + 1
        if depth_mm is not None:
            self.r.disable_segmentation_rendering()
            self.r.enable_depth_rendering()
            self.r.update_scene(self.d, camera="known_geometry_cam", scene_option=self.opt)
            z_model = self.r.render().astype(np.float32)
            self.r.disable_depth_rendering()
            self.r.enable_segmentation_rendering()
            z_model[~m] = np.inf
            near = cv2.erode(z_model, np.ones((k, k), np.uint8)) if self.dilate_px > 0 else z_model   # nearest
        if self.dilate_px > 0:
            m = cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        if depth_mm is not None:
            z_meas = depth_mm.astype(np.float32) / 1000.0
            in_front = (depth_mm > 0) & (z_meas < near - tol_m)
            m &= ~in_front
        return m

    def close(self) -> None:
        self.r.close()


# ---------------------------------------------------------------------------------------------- objects
def _desk_footprint(cam: CameraModel, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """x, y range on the desk plane (z = 0) of the mask's pixels: rays through an object above the desk land behind
    it, so this covers the object's footprint (used when its depth is missing)."""
    v, u = np.nonzero(mask)
    if len(u) == 0:
        return None
    K = cam.K
    d_cam = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(len(u))], axis=-1)
    d_w = d_cam @ cam.R_cw
    c = cam.center_world
    ok = d_w[:, 2] < -1e-6
    t = -c[2] / d_w[ok, 2]
    xy = c[:2] + t[:, None] * d_w[ok, :2]
    if len(xy) == 0:
        return None
    return xy.min(axis=0), xy.max(axis=0)


def _smooth_inside(P: np.ndarray, sel: np.ndarray, k: int) -> np.ndarray:
    """k x k mean of the points of `sel` (NaN outside sel or where fewer than half the window is in sel)."""
    import cv2
    if k <= 1:
        out = np.full_like(P, np.nan)
        out[sel] = P[sel]
        return out
    w = sel.astype(np.float32)
    num = cv2.boxFilter(np.where(sel[..., None], P, 0.0).astype(np.float32), -1, (k, k), normalize=False)
    cnt = cv2.boxFilter(w, -1, (k, k), normalize=False)
    out = (num / np.maximum(cnt, 1e-6)[..., None]).astype(np.float64)
    out[~sel | (cnt < 0.5 * k * k)] = np.nan
    return out


def _normals(P: np.ndarray, step: int = 2) -> np.ndarray:
    """Unit surface normals of the point grid (H, W, 3) from central differences over `step` pixels (NaN at the
    border and where a neighbour has no depth)."""
    du = np.full_like(P, np.nan)
    dv = np.full_like(P, np.nan)
    du[:, step:-step] = P[:, 2 * step:] - P[:, :-2 * step]
    dv[step:-step, :] = P[2 * step:, :] - P[:-2 * step, :]
    n = np.cross(du, dv)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / np.linalg.norm(n, axis=-1, keepdims=True)


def extract(seg_objects: list, depth_mm: np.ndarray, deproj, known: np.ndarray | None, cfg: PerceptionConfig,
            calibration_hash: str = "", t_frame: float = 0.0) -> SceneSnapshot:
    import cv2
    from scipy import ndimage
    P, valid = deproj.points(depth_mm)
    z = P[:, :, 2]
    known = np.zeros(valid.shape, bool) if known is None else known
    above = valid & ~known & (np.nan_to_num(z, nan=-1.0) > cfg.min_height_m)
    out: list[SceneObject] = []
    covered = np.zeros(valid.shape, bool)
    k_er = np.ones((2 * cfg.erode_px + 1,) * 2, np.uint8)
    k_di = np.ones((2 * cfg.mask_dilate_px + 1,) * 2, np.uint8)
    for i, so in enumerate(seg_objects):
        m = so.mask & ~known
        fmt = str(getattr(so, "mask_format", ""))
        refine = fmt == "box" or fmt.endswith("_partial")
        if refine:
            # only a box (or a partial outline in it) from Gemini: the raised blob in the box that overlaps the
            # outline most (no outline: the largest) is the object
            n_lab, lab = cv2.connectedComponents((m & above).astype(np.uint8), connectivity=8)
            if n_lab > 1:
                hint = getattr(so, "hint", None)
                score = np.bincount(lab[hint].ravel(), minlength=n_lab)[1:] if hint is not None else \
                    np.bincount(lab.ravel())[1:]
                if score.max() == 0:
                    score = np.bincount(lab.ravel())[1:]
                m = lab == (1 + int(np.argmax(score)))
        # a refined item covers just its blob: other raised pixels in the box stay "unknown" obstacles
        covered |= cv2.dilate((m if refine else so.mask).astype(np.uint8), k_di).astype(bool)
        moved = bool(getattr(so, "rgb_area", 0))
        # a mask moved onto the depth grid is sparse (only pixels with depth) and was eroded on the colour image
        core = m if moved or cfg.erode_px <= 0 else cv2.erode(m.astype(np.uint8), k_er).astype(bool)
        if core.sum() < cfg.min_points:
            core = m
        n_mask = int(core.sum())
        ratio = float((core & valid).sum()) / max(n_mask, 1)
        if getattr(so, "rgb_area", 0):
            # a colour mask moved onto the depth grid holds only pixels WITH depth: compare with the colour area
            ratio = min(1.0, float((m & valid).sum()) / float(so.rgb_area))
        # geometry from the whole (un-eroded) mask: eroding it cuts the top face's far edge (the silhouette) but
        # not its near edge (it continues into the side wall), 3 mm towards the camera. Desk pixels at the edge are
        # out by height already; the erosion is only for deciding whether the depth inside is usable.
        sel = m & above
        pts = P[sel]
        Ps = _smooth_inside(P, sel, cfg.smooth_px)
        horiz = np.abs(_normals(Ps)[:, :, 2]) >= np.cos(np.radians(cfg.top_normal_deg))   # NaN -> False
        spts, shoriz = Ps[sel], horiz[sel]
        if int((core & above).sum()) < cfg.min_points and (ratio >= cfg.min_valid_ratio or
                                                           int((core & valid).sum()) >= cfg.flat_min_points):
            v = P[core & valid]                            # depth all over it, nothing standing up: flat on the desk
            lo_xy, hi_xy = v[:, :2].min(axis=0), v[:, :2].max(axis=0)
            out.append(SceneObject(f"g{i}", so.label, "gemini", "flat", int((core & above).sum()), ratio, None,
                                   np.array([lo_xy[0] - cfg.margin_xy_m, lo_xy[1] - cfg.margin_xy_m, 0.0]),
                                   np.array([hi_xy[0] + cfg.margin_xy_m, hi_xy[1] + cfg.margin_xy_m,
                                             cfg.flat_height_m]), int(so.mask.sum()), fmt))
            continue
        if int((core & above).sum()) < cfg.min_points or ratio < cfg.min_valid_ratio:
            fp = so.desk_xy if getattr(so, "desk_xy", None) is not None else _desk_footprint(deproj.cam, m)
            if fp is None:
                continue
            lo, hi = fp
            out.append(SceneObject(f"g{i}", so.label, "gemini", "measure_failed", len(pts), ratio, None,
                                   np.array([lo[0] - cfg.margin_xy_m, lo[1] - cfg.margin_xy_m, 0.0]),
                                   np.array([hi[0] + cfg.margin_xy_m, hi[1] + cfg.margin_xy_m, cfg.unknown_height_m]),
                                   int(so.mask.sum()), fmt))
            continue
        finite = np.isfinite(spts[:, 2])
        top = float(np.max(spts[finite, 2])) if finite.any() else float(np.percentile(pts[:, 2], cfg.top_percentile))
        face = finite & shoriz & (np.nan_to_num(spts[:, 2], nan=-1.0) >= top - cfg.top_band_m)
        band = spts[face] if face.sum() >= 10 else pts[pts[:, 2] >= top - cfg.top_band_fallback_m]
        # the middle of the top face's extent, not the median of its pixels: nearer parts of the face take more
        # pixels (perspective), which pulls a median 2-3 mm towards the camera even without noise
        lo_b, hi_b = np.percentile(band[:, :2], 2, axis=0), np.percentile(band[:, :2], 98, axis=0)
        centre = np.array([(lo_b[0] + hi_b[0]) / 2, (lo_b[1] + hi_b[1]) / 2, top])
        lo_xy, hi_xy = np.percentile(pts[:, :2], 1, axis=0), np.percentile(pts[:, :2], 99, axis=0)
        lo_xy, hi_xy = np.minimum(lo_xy, 2 * centre[:2] - hi_xy), np.maximum(hi_xy, 2 * centre[:2] - lo_xy)
        out.append(SceneObject(f"g{i}", so.label, "gemini", "ok", len(pts), ratio, centre,
                               np.array([lo_xy[0] - cfg.margin_xy_m, lo_xy[1] - cfg.margin_xy_m, 0.0]),
                               np.array([hi_xy[0] + cfg.margin_xy_m, hi_xy[1] + cfg.margin_xy_m,
                                         top + cfg.margin_z_m]), int(so.mask.sum()), fmt))
    # depth blobs nobody named: still obstacles
    rest = above & ~covered
    q = P[rest]
    if len(q) >= cfg.cluster_min_points:
        ij = np.floor(q[:, :2] / cfg.cluster_grid_m).astype(int)
        lo_ij = ij.min(axis=0)
        ij -= lo_ij
        occ = np.zeros(ij.max(axis=0) + 1, np.int32)
        np.add.at(occ, (ij[:, 0], ij[:, 1]), 1)
        labels, n = ndimage.label(occ > 0, structure=np.ones((3, 3), int))
        lab = labels[ij[:, 0], ij[:, 1]]
        for k in range(1, n + 1):
            c = q[lab == k]
            if len(c) < cfg.cluster_min_points:
                continue
            top = float(np.percentile(c[:, 2], cfg.top_percentile))
            lo_xy, hi_xy = c[:, :2].min(axis=0), c[:, :2].max(axis=0)
            band = c[c[:, 2] >= top - cfg.top_band_m]
            out.append(SceneObject(f"u{k}", "unknown", "depth", "ok", len(c), 1.0,
                                   np.array([np.median(band[:, 0]), np.median(band[:, 1]), top]),
                                   np.array([lo_xy[0] - cfg.margin_xy_m, lo_xy[1] - cfg.margin_xy_m, 0.0]),
                                   np.array([hi_xy[0] + cfg.margin_xy_m, hi_xy[1] + cfg.margin_xy_m,
                                             top + cfg.margin_z_m])))
    # named objects mostly on top of each other (a bottle and its cap): one object, union box, larger mask's name
    def xy_overlap(a, b) -> float:
        ix = min(a.box_hi[0], b.box_hi[0]) - max(a.box_lo[0], b.box_lo[0])
        iy = min(a.box_hi[1], b.box_hi[1]) - max(a.box_lo[1], b.box_lo[1])
        area = lambda o: max((o.box_hi[0] - o.box_lo[0]) * (o.box_hi[1] - o.box_lo[1]), 1e-9)   # noqa: E731
        return max(ix, 0.0) * max(iy, 0.0) / min(area(a), area(b))
    # the name of a whole outline wins over a box or a partial outline (e.g. "bottle" over "bottle cap")
    named = sorted([o for o in out if o.source == "gemini" and o.status == "ok"],
                   key=lambda o: (o.mask_format == "box" or o.mask_format.endswith("_partial"), -o.mask_area_px))
    gone = []
    for i, a in enumerate(named):
        if any(a is g for g in gone):
            continue
        for b in named[i + 1:]:
            if not any(b is g for g in gone) and xy_overlap(a, b) > 0.6:
                a.box_lo, a.box_hi = np.minimum(a.box_lo, b.box_lo), np.maximum(a.box_hi, b.box_hi)
                if b.top_centre is not None and (a.top_centre is None or b.top_centre[2] > a.top_centre[2]):
                    a.top_centre = b.top_centre               # the highest top of the two is the object's top
                a.n_points += b.n_points
                gone.append(b)
    out = [o for o in out if not any(o is g for g in gone)]
    named = [o for o in out if o.source == "gemini" and o.status == "ok"]   # blobs join measured objects only
    merged = []
    for u in [o for o in out if o.source == "depth"]:
        def overlap(g):
            ix = min(u.box_hi[0], g.box_hi[0]) - max(u.box_lo[0], g.box_lo[0])
            iy = min(u.box_hi[1], g.box_hi[1]) - max(u.box_lo[1], g.box_lo[1])
            return max(ix, 0.0) * max(iy, 0.0)
        best = max(named, key=overlap, default=None)
        if best is not None and overlap(best) > 0:
            best.box_lo, best.box_hi = np.minimum(best.box_lo, u.box_lo), np.maximum(best.box_hi, u.box_hi)
            best.n_points += u.n_points
            merged.append(u)
    out = [o for o in out if not any(o is u for u in merged)]
    snap = SceneSnapshot(out, calibration_hash, t_frame)
    snap.far_m = cfg.far_m
    return snap


def goal_above(obj: SceneObject, cfg: PerceptionConfig) -> np.ndarray:
    if obj.status != "ok" or obj.top_centre is None:
        raise ValueError(f"object {obj.oid} ({obj.label}) has no measured top: {obj.status}")
    return obj.top_centre + np.array([0.0, 0.0, cfg.standoff_m])


def choose(snapshot: SceneSnapshot, words: tuple[str, ...]) -> tuple[SceneObject | None, str]:
    """The one object whose label contains all the words (e.g. ("red",)). Several or none: no choice (never a guess)."""
    hits = [o for o in snapshot.objects if o.source == "gemini" and all(w in o.label.lower() for w in words)]
    if not hits:
        return None, "no_match"
    if len(hits) > 1:
        return None, "several_match"
    return hits[0], ""
