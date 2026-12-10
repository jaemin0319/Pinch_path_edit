"""Masks + depth + calibration -> 3-D objects on the desk, their conservative boxes and a goal above one (stages 2-3).

Inputs, all from one moment: the colour frame's masks (gemini_seg.SegObject), the depth frame in the same pixel grid,
the camera calibration (a Deprojector) and the robot's joint state. No object pose from anywhere else is used.

1. Every depth pixel -> a world point (Deprojector). The robot, its base and the plate are removed with a mask rendered
   from the robot MODEL at the measured joint state, seen from the calibrated camera (KnownGeometry; the same on the
   real camera), dilated a few pixels - but only where the measured depth is not clearly IN FRONT of the model's
   surface (known_depth_tol_m): an object standing between the camera and the robot stays an object (without that,
   a bottle in front of the robot base lost its top 5 cm, measured 2026-11-23). The desk is removed by height.
   With a desk area (desk_polygon, world x, y): points over anything else - the wall behind the desk, shelves, the
   floor, other tables - are not looked at (2026-11-23 user: "책상 위만 인식하고 책상 밖은 인식하지 마"; the wall
   behind the real desk came out as two 35 cm "unknown" columns). A named mask with most of its depth off the desk
   area is something off the desk and is left out (SceneSnapshot.dropped says so; 2026-12-07 user: "x=50cm이후꺼는
   인식 못하게": the laptop at x 0.72 showed up live; 30 points inside the area were enough before). Raised points
   of it inside the area are still seen, as an unknown object. With max_height_m, points higher than that are
   outside the area too (2026-12-07 user: "x=+-30cm y=+30cm z=25cm안에만 물체가 생긴다고 가정"; the robot's
   white links came out as objects).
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
   The robot itself (robot_zone: its model silhouette at the measured joints, dilated more than `known`): the real
   arm is thicker than its model in places, so some of its surface is measured several cm in front of the model and
   survives `known` (seen 2026-11-23: two 35-39 cm "unknown" columns at the shoulder). An unnamed blob lying mostly
   in robot_zone is the robot, and a named mask labelled as a robot lying partly in it is the robot too ("화면
   오른쪽 로봇은 세그멘테이션 하지 마"). A named object (a cup) in front of the robot stays an object.
5. SceneSnapshot: the objects, a version (digest of the boxes, tops, labels and the calibration) and the frame time.
   Every plan / validation is bound to that version.

The target point above an object: (top centre x, y, top_z + standoff_m). With live segmentation a named object with a
fitted shape (object_shapes) has the middle of that shape's top as its top centre (live_objects.shape_tops), so
"컵으로 가줘" ends standoff_m (the app: 2 cm, --object-standoff) above the drawn shape. The TCP is the gripper tip, the lowest point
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
    desk_polygon: tuple | None = None     # the desk top as world (x, y) corners; None = no limit (simulator)
    max_height_m: float | None = None     # nothing higher than this (world z) is an object: desk_area.yaml z_max_m
                                          # (2026-12-07: the robot's white links came out as objects); None = no limit
    robot_zone_dilate_px: int = 12        # robot_zone = model silhouette dilated this much (KnownGeometry.zone)
    robot_blob_overlap: float = 0.5       # an unnamed blob with this share of its pixels in robot_zone = the robot
    robot_label_overlap: float = 0.3      # a mask labelled "robot ..." with this share in robot_zone = the robot
    robot_known_share: float = 0.5        # a mask (any name) with this share of its depth on the robot model's
                                          # surface (`known`) = the robot (2026-12-07: the white arm as an object)
    # the depth camera does not see the thin top of a tall object (a bottle's neck and cap: 2026-11-23 the depth top
    # was 16.9 cm, the cap about 21.5 cm). A tall object (top >= tall_m) whose highest 1.5 cm holds less than
    # flat_top_share of its points (no flat top seen) gets unseen_top_frac of its height more (at most
    # unseen_top_max_m), box and top alike: the arm keeps clear of the cap and a stop above it is above the cap.
    tall_m: float = 0.10
    flat_top_share: float = 0.2
    unseen_top_frac: float = 0.3
    unseen_top_max_m: float = 0.06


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
    unseen_top_m: float = 0.0             # added above the measured top (a tall object's top depth does not see)
    shape: list = field(default_factory=list)   # display only: [(z0, z1, outline (K, 2) world x, y, seen)]
                                                #   bottom to top (shape_slices); planning uses the box
    top_from: str = "depth"               # where top_centre came from: "depth" (the measured top) or "shape ..." (the
                                          #   live fitted shape's top middle, live_objects.shape_tops)

    @property
    def top_z(self) -> float | None:
        return None if self.top_centre is None else float(self.top_centre[2])

    def summary(self) -> dict:
        return {"id": self.oid, "label": self.label, "source": self.source, "status": self.status,
                "n_points": self.n_points, "valid_ratio": round(self.valid_ratio, 3),
                "top_centre_m": None if self.top_centre is None else self.top_centre.round(4).tolist(),
                "box_m": [self.box_lo.round(4).tolist(), self.box_hi.round(4).tolist()], "mask_area_px": self.mask_area_px,
                "unseen_top_m": round(self.unseen_top_m, 4), "top_from": self.top_from}


@dataclass
class SceneSnapshot:
    objects: list
    calibration_hash: str
    t_frame: float
    created: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))

    @property
    def version(self) -> str:
        doc = {"cal": self.calibration_hash, "objects": [
            (o.label, o.status, np.round(o.box_lo, 3).tolist(), np.round(o.box_hi, 3).tolist(),
             None if o.top_centre is None else np.round(o.top_centre, 3).tolist()) for o in self.objects]}
        return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()[:16]

    far_m: float = 0.65
    dropped: list = field(default_factory=list)     # [(label, reason)] left out: off the desk, the robot itself

    def boxes(self) -> list[tuple[str, np.ndarray, np.ndarray]]:
        """Obstacle boxes for planning: all but those wholly beyond far_m from the robot base (out of reach)."""
        return [(o.oid, o.box_lo, o.box_hi) for o in self.objects if _near(o, self.far_m)]


def _near(o: "SceneObject", far_m: float) -> bool:
    """Some part of the box within far_m of the robot base (world x, y = 0) on the desk plane."""
    dx = max(o.box_lo[0], 0.0, -o.box_hi[0]) if o.box_lo[0] > 0 or o.box_hi[0] < 0 else 0.0
    dy = max(o.box_lo[1], 0.0, -o.box_hi[1]) if o.box_lo[1] > 0 or o.box_hi[1] < 0 else 0.0
    return float(np.hypot(dx, dy)) <= far_m


# ---------------------------------------------------------------------------------------------- geometry
def in_polygon(xy: np.ndarray, poly) -> np.ndarray:
    """(N, 2) points inside the polygon (even-odd rule; NaN points are outside)."""
    xy = np.asarray(xy, float).reshape(-1, 2)
    V = np.asarray(poly, float).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), bool)
    for (x0, y0), (x1, y1) in zip(V, np.roll(V, -1, axis=0)):
        with np.errstate(invalid="ignore", divide="ignore"):
            cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / (y1 - y0) + x0)
        inside ^= cross
    return inside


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
        self._q = self._sil = self._z = None             # the last render (joints, silhouette, model depth)
        self.opt = mujoco.MjvOption()
        for gi in range(len(self.opt.geomgroup)):
            self.opt.geomgroup[gi] = 1                       # draw hidden collision groups as well

    def _same_q(self, q) -> bool:
        """The last render was at these joints (to 1e-5 rad): live perception asks every frame, mostly unmoved."""
        return self._q is not None and np.allclose(self._q, np.asarray(q, float), rtol=0.0, atol=1e-5)

    def _silhouette(self, q) -> np.ndarray:
        if self._same_q(q) and self._sil is not None:
            return self._sil.copy()
        self.d.qpos[self.idx.qpos] = q
        mujoco.mj_forward(self.m, self.d)
        self.r.enable_segmentation_rendering()
        self.r.update_scene(self.d, camera="known_geometry_cam", scene_option=self.opt)
        seg = self.r.render()
        self._q, self._z = np.asarray(q, float).copy(), None
        self._sil = (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & np.isin(seg[:, :, 0], self.keep)
        return self._sil.copy()

    def _model_depth(self, q) -> np.ndarray:
        """Depth of the model's surface (m) at joints q, from the same camera (cached like the silhouette)."""
        if not (self._same_q(q) and self._z is not None):
            self._silhouette(q)                          # poses self.d at q (and caches the silhouette)
            self.r.disable_segmentation_rendering()
            self.r.enable_depth_rendering()
            self.r.update_scene(self.d, camera="known_geometry_cam", scene_option=self.opt)
            self._z = self.r.render().astype(np.float32)
            self.r.disable_depth_rendering()
            self.r.enable_segmentation_rendering()
        return self._z.copy()

    def zone(self, q, dilate_px: int = 12) -> np.ndarray:
        """Where the robot may be on the image: its silhouette at joints q dilated by dilate_px, whatever the depth
        says (extract: unnamed blobs mostly in here are the robot)."""
        import cv2
        m = self._silhouette(q).astype(np.uint8)
        if dilate_px > 0:
            m = cv2.dilate(m, np.ones((2 * dilate_px + 1,) * 2, np.uint8))
        return m.astype(bool)

    def mask(self, q, depth_mm: np.ndarray | None = None, tol_m: float = 0.025) -> np.ndarray:
        """Pixels of the robot / base / plate at joints q (dilated). With the measured depth: minus the pixels whose
        measured depth is more than tol_m nearer than the model's surface there (something in front of the robot)."""
        import cv2
        m = self._silhouette(q)
        k = 2 * self.dilate_px + 1
        if depth_mm is not None:
            z_model = self._model_depth(q)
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


NORMAL_STEP_PX = 2          # _normals' central-difference step


def _smoothed_top_normals(P: np.ndarray, sel: np.ndarray, cfg: PerceptionConfig) -> tuple[np.ndarray, np.ndarray]:
    """The smoothed points of `sel` and whether their normal is near vertical, in sel's pixel order (P[sel]).

    Computed on sel's bounding box plus the reach of the smoothing window and the normal step, not on the whole
    frame: every value used comes from inside that crop, so the result is the same as on the whole image at a small
    fraction of the cost (per object, 2026-12-07 for live perception: 190 -> ~30 ms a frame)."""
    rows, cols = np.flatnonzero(sel.any(axis=1)), np.flatnonzero(sel.any(axis=0))
    if len(rows) == 0:
        return np.empty((0, 3)), np.empty(0, bool)
    pad = max(cfg.smooth_px // 2, NORMAL_STEP_PX) + 2
    r0, r1 = max(rows[0] - pad, 0), min(rows[-1] + pad + 1, sel.shape[0])
    c0, c1 = max(cols[0] - pad, 0), min(cols[-1] + pad + 1, sel.shape[1])
    s = sel[r0:r1, c0:c1]
    Ps = _smooth_inside(P[r0:r1, c0:c1], s, cfg.smooth_px)
    horiz = np.abs(_normals(Ps, NORMAL_STEP_PX)[:, :, 2]) >= np.cos(np.radians(cfg.top_normal_deg))   # NaN -> False
    return Ps[s], horiz[s]


SHAPE_BAND_M = 0.02          # height of a shape slice
SHAPE_MAX_BANDS = 12
SHAPE_MIN_BANDS = 4          # a 5 cm ball still gets its rounding
SHAPE_MIN_POINTS = 15        # fewer points in a band: it takes the outline of the band above (hidden or cut)


def _hull(xy: np.ndarray) -> np.ndarray:
    import cv2
    return cv2.convexHull(np.asarray(xy, np.float32)).reshape(-1, 2).astype(float)


def _area(hull: np.ndarray) -> float:
    x, y = hull[:, 0], hull[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def shape_slices(pts: np.ndarray, centre_xy, top_z: float, band_m: float = SHAPE_BAND_M,
                 max_bands: int = SHAPE_MAX_BANDS) -> list:
    """The object's shape as outlines in height bands, seen from above: [(z0, z1, outline (K, 2) x, y, True)],
    bottom (the desk, z 0) to the measured top. For the display only (2026-12-07 user: "네모 말고 실제 형상");
    planning keeps the conservative box.

    The camera sees the near half of an object: each band's points are mirrored about its vertical axis through
    centre_xy (the same symmetry the box assumes) and the band's outline is the convex hull of both. The farthest
    2 % of a band's points from its middle are left out (flying pixels at the silhouette). A band with too few
    points (the bottom centimetre is cut with the desk; parts hidden behind the front edge) takes the outline of the
    nearest band above it. Neighbouring bands whose outlines are alike (area within 15 %, centres within 5 mm) are
    one slice: a bottle comes out as its body and its shoulder, a cup as one slice."""
    pts = np.asarray(pts, float)
    c = np.asarray(centre_xy, float)[:2]
    if len(pts) < SHAPE_MIN_POINTS or not np.isfinite(top_z) or top_z <= 0:
        return []
    n = int(np.clip(round(top_z / band_m), SHAPE_MIN_BANDS, max_bands))   # small objects: thinner bands
    edges = np.linspace(0.0, top_z, n + 1)
    hulls: list = []
    for k in range(n):
        xy = pts[(pts[:, 2] >= edges[k]) & (pts[:, 2] <= edges[k + 1] + 1e-9), :2]
        if len(xy) < SHAPE_MIN_POINTS:
            hulls.append(None)
            continue
        d = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
        xy = xy[d <= np.percentile(d, 98)]
        hulls.append(_hull(np.vstack([xy, 2 * c - xy])))
    for k in range(n - 2, -1, -1):                       # gaps take the band above (top-down)
        if hulls[k] is None:
            hulls[k] = hulls[k + 1]
    for k in range(1, n):                                # a gap at the top takes the band below
        if hulls[k] is None:
            hulls[k] = hulls[k - 1]
    if hulls[0] is None:
        return []
    out = [[edges[0], edges[1], hulls[0]]]
    for k in range(1, n):
        prev, h = out[-1][2], hulls[k]
        a0, a1 = _area(prev), _area(h)
        if abs(a1 - a0) <= 0.15 * max(a0, a1, 1e-9) and \
                np.linalg.norm(prev.mean(axis=0) - h.mean(axis=0)) <= 0.005:
            out[-1][1] = edges[k + 1]
            if a1 > a0:
                out[-1][2] = h                           # the larger outline of the merged bands
        else:
            out.append([edges[k], edges[k + 1], h])
    return [(float(z0), float(z1), h, True) for z0, z1, h in out]


def _unseen_top(o: "SceneObject", z: np.ndarray, cfg: PerceptionConfig) -> None:
    """Raise a tall object without a seen flat top (cfg.tall_m ...) by the part depth does not see. z: its points' heights."""
    if o.top_centre is None or len(z) == 0:
        return
    top = float(o.top_centre[2])
    if top < cfg.tall_m or float(np.mean(z >= top - 0.015)) >= cfg.flat_top_share:
        return
    extra = min(cfg.unseen_top_frac * top, cfg.unseen_top_max_m)
    o.top_centre = o.top_centre + [0.0, 0.0, extra]
    o.box_hi = o.box_hi + [0.0, 0.0, extra]
    o.unseen_top_m = extra
    if o.shape:          # the part depth does not see (a bottle's neck and cap): drawn as a guess, half as wide
        z1, h = o.shape[-1][1], o.shape[-1][2]
        mid = h.mean(axis=0)
        o.shape.append((z1, z1 + extra, mid + 0.5 * (h - mid), False))


def extract(seg_objects: list, depth_mm: np.ndarray, deproj, known: np.ndarray | None, cfg: PerceptionConfig,
            calibration_hash: str = "", t_frame: float = 0.0, robot_zone: np.ndarray | None = None,
            points: tuple | None = None) -> SceneSnapshot:
    """points: deproj.points(depth_mm) when the caller has it already (live perception: once a frame)."""
    import cv2
    from scipy import ndimage
    P, valid = points if points is not None else deproj.points(depth_mm)
    z = P[:, :, 2]
    known = np.zeros(valid.shape, bool) if known is None else known
    on_desk = valid.copy()
    if cfg.desk_polygon is not None:                 # points over the desk only (not the wall, shelves, floor)
        on_desk[valid] = in_polygon(P[valid][:, :2], cfg.desk_polygon)
    if cfg.max_height_m is not None:                 # and below the area's top (not the robot's upper links)
        on_desk &= np.nan_to_num(z, nan=np.inf) <= cfg.max_height_m
    limited = cfg.desk_polygon is not None or cfg.max_height_m is not None
    above = on_desk & ~known & (np.nan_to_num(z, nan=-1.0) > cfg.min_height_m)
    out: list[SceneObject] = []
    dropped: list = []
    covered = np.zeros(valid.shape, bool)
    k_er = np.ones((2 * cfg.erode_px + 1,) * 2, np.uint8)
    k_di = np.ones((2 * cfg.mask_dilate_px + 1,) * 2, np.uint8)
    for i, so in enumerate(seg_objects):
        m = so.mask & ~known
        fmt = str(getattr(so, "mask_format", ""))
        seen = so.mask & valid
        if robot_zone is not None and "robot" in so.label.lower() and seen.any() and \
                (seen & robot_zone).sum() >= cfg.robot_label_overlap * seen.sum():
            dropped.append((so.label, "the robot itself"))
            covered |= cv2.dilate(so.mask.astype(np.uint8), k_di).astype(bool)   # its pixels are not "unknown"
            continue
        n_seen = int(seen.sum())
        if n_seen >= cfg.min_points and int((seen & known).sum()) >= cfg.robot_known_share * n_seen:
            # its depth lies on the robot model's surface: the robot, whatever the name ("white bottle" on the arm).
            # An object in front of the robot is not `known` (its depth is nearer than the model) and stays.
            dropped.append((so.label, "the robot itself"))
            covered |= cv2.dilate(so.mask.astype(np.uint8), k_di).astype(bool)
            continue
        n_off = int((seen & ~on_desk).sum())
        if limited and n_off >= cfg.min_points and \
                int((seen & on_desk).sum()) < max(cfg.min_points, n_off):
            dropped.append((so.label, "off the desk"))
            continue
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
        spts, shoriz = _smoothed_top_normals(P, sel, cfg)
        if int((core & above).sum()) < cfg.min_points and (ratio >= cfg.min_valid_ratio or
                                                           int((core & valid).sum()) >= cfg.flat_min_points):
            v = P[core & on_desk]                          # depth all over it, nothing standing up: flat on the desk
            if len(v) == 0:
                dropped.append((so.label, "off the desk"))
                continue
            lo_xy, hi_xy = v[:, :2].min(axis=0), v[:, :2].max(axis=0)
            out.append(SceneObject(f"g{i}", so.label, "gemini", "flat", int((core & above).sum()), ratio, None,
                                   np.array([lo_xy[0] - cfg.margin_xy_m, lo_xy[1] - cfg.margin_xy_m, 0.0]),
                                   np.array([hi_xy[0] + cfg.margin_xy_m, hi_xy[1] + cfg.margin_xy_m,
                                             cfg.flat_height_m]), int(so.mask.sum()), fmt))
            if len(v) >= 3:                              # its outline on the desk, a thin slice
                out[-1].shape = [(0.0, min(cfg.flat_height_m, 0.005), _hull(v[:, :2]), True)]
            continue
        if int((core & above).sum()) < cfg.min_points or ratio < cfg.min_valid_ratio:
            raised = P[m & above]
            if len(raised) < cfg.min_points and refine:      # a box / partial outline: what stands up in the box
                raised = P[so.mask & ~known & above]
            if len(raised) >= cfg.min_points:
                # part of it does stand up from the desk (its depth was just too sparse for the mask): the column
                # stands where that part is. The mask's footprint on the desk plane runs far behind a tall object
                # (2026-11-23: a 35 cm column 87 cm long over the desk for the arm at the far end)
                fp = (np.percentile(raised[:, :2], 1, axis=0), np.percentile(raised[:, :2], 99, axis=0))
            else:
                fp = so.desk_xy if getattr(so, "desk_xy", None) is not None else _desk_footprint(deproj.cam, m)
            if fp is None:
                continue
            lo, hi = np.asarray(fp[0], float), np.asarray(fp[1], float)
            if cfg.desk_polygon is not None:             # the column stands on the desk, not behind it
                d_lo, d_hi = np.min(cfg.desk_polygon, axis=0), np.max(cfg.desk_polygon, axis=0)
                lo, hi = np.maximum(lo, d_lo), np.minimum(hi, d_hi)
                if np.any(lo >= hi):
                    dropped.append((so.label, "off the desk"))
                    continue
            out.append(SceneObject(f"g{i}", so.label, "gemini", "measure_failed", len(pts), ratio, None,
                                   np.array([lo[0] - cfg.margin_xy_m, lo[1] - cfg.margin_xy_m, 0.0]),
                                   np.array([hi[0] + cfg.margin_xy_m, hi[1] + cfg.margin_xy_m,
                                             min(cfg.unknown_height_m, cfg.max_height_m or np.inf)]),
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
        out[-1].shape = shape_slices(pts, centre[:2], top)
        _unseen_top(out[-1], pts[:, 2], cfg)
    # depth blobs nobody named: still obstacles
    rest = above & ~covered
    q = P[rest]
    q_in_zone = robot_zone[rest] if robot_zone is not None else np.zeros(len(q), bool)
    if len(q) >= cfg.cluster_min_points:
        ij = np.floor(q[:, :2] / cfg.cluster_grid_m).astype(int)
        lo_ij = ij.min(axis=0)
        ij -= lo_ij
        occ = np.zeros(ij.max(axis=0) + 1, np.int32)
        np.add.at(occ, (ij[:, 0], ij[:, 1]), 1)
        labels, n = ndimage.label(occ > 0, structure=np.ones((3, 3), int))
        lab = labels[ij[:, 0], ij[:, 1]]
        for k in range(1, n + 1):
            sel_k = lab == k
            c = q[sel_k]
            if len(c) < cfg.cluster_min_points:
                continue
            if q_in_zone[sel_k].mean() >= cfg.robot_blob_overlap:
                dropped.append(("unknown", "the robot itself"))
                continue
            top = float(np.percentile(c[:, 2], cfg.top_percentile))
            lo_xy, hi_xy = c[:, :2].min(axis=0), c[:, :2].max(axis=0)
            band = c[c[:, 2] >= top - cfg.top_band_m]
            out.append(SceneObject(f"u{k}", "unknown", "depth", "ok", len(c), 1.0,
                                   np.array([np.median(band[:, 0]), np.median(band[:, 1]), top]),
                                   np.array([lo_xy[0] - cfg.margin_xy_m, lo_xy[1] - cfg.margin_xy_m, 0.0]),
                                   np.array([hi_xy[0] + cfg.margin_xy_m, hi_xy[1] + cfg.margin_xy_m,
                                             top + cfg.margin_z_m])))
            out[-1].shape = shape_slices(c, out[-1].top_centre[:2], top)
            _unseen_top(out[-1], c[:, 2], cfg)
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
                a.shape = sorted(a.shape + b.shape, key=lambda sl: sl[0])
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
            best.shape = sorted(best.shape + u.shape, key=lambda sl: sl[0])
            merged.append(u)
    out = [o for o in out if not any(o is u for u in merged)]
    snap = SceneSnapshot(out, calibration_hash, t_frame)
    snap.far_m = cfg.far_m
    snap.dropped = dropped
    return snap


def goal_above(obj: SceneObject, cfg: PerceptionConfig) -> np.ndarray:
    if obj.status != "ok" or obj.top_centre is None:
        raise ValueError(f"object {obj.oid} ({obj.label}) has no measured top: {obj.status}")
    return obj.top_centre + np.array([0.0, 0.0, cfg.standoff_m])


def objects_under(snapshot: SceneSnapshot, p_m) -> list[str]:
    """Ids of the planning objects with a measured top that the point p (the TCP, world m) is above: inside the
    object's box on the desk plane and not below its measured top (where a route to it ends)."""
    p = np.asarray(p_m, float)
    by_id = {o.oid: o for o in snapshot.objects}
    out = []
    for oid, lo, hi in snapshot.boxes():
        o = by_id.get(oid)
        if o is None or o.status != "ok" or o.top_centre is None:
            continue
        if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] and p[2] >= float(o.top_centre[2]):
            out.append(oid)
    return out


def choose(snapshot: SceneSnapshot, words: tuple[str, ...]) -> tuple[SceneObject | None, str]:
    """The one object whose label contains all the words (e.g. ("red",)). Several or none: no choice (never a guess)."""
    hits = [o for o in snapshot.objects if o.source == "gemini" and all(w in o.label.lower() for w in words)]
    if not hits:
        return None, "no_match"
    if len(hits) > 1:
        return None, "several_match"
    return hits[0], ""
