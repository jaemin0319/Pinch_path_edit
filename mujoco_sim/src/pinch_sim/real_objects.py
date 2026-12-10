"""Objects on the real desk, seen by the Astra the simulator already runs (stages 2-3 on the real camera).

Colour and depth are two sensors here (unlike the simulated Astra). The pipeline works on the DEPTH pixel grid:
  - the depth camera is a calibrated pinhole: pac_vision's depth intrinsics (the image as pac_vision reads it:
    depth.flip, rotate_180) and cam2base (optical -> base_ref), then canvas.cal_to_world -> world;
    every depth pixel becomes a world point (scene_objects.PinholeDeprojector with depth.z_offset_m);
  - a Gemini mask lives on the COLOUR image: each depth point is projected into the colour image through
    pac_vision's own registration (PacVisionCamera.project = cam2base + rgb_to_depth with its distance term) and
    belongs to the mask the colour pixel it lands on belongs to. Depth pixels without depth cannot be placed, so the
    colour mask's area is kept to judge how much of the object has depth, and its footprint on the desk plane
    (pac_vision pixel_to_desk) stands in for an object without depth;
  - the robot, its base and the plate are removed with KnownGeometry rendered from the depth camera itself; what
    is left of the real robot around its model (it is thicker than the model in places) goes with the robot zone,
    and only what stands over the desk area (desk_area.yaml next to the calibration) is looked at.
Everything else (top face, conservative boxes, unknown blobs, the goal above) is scene_objects.extract.

ObjectScanner runs the Gemini call and the extraction in a worker thread: the main loop (real-arm pings, the
monitor) never waits on the network. The colour + depth pair, the joint state and the known-geometry mask are taken in
the main thread (one moment, one OpenGL context), then handed over. Each scan is written to logs/object_scans/<time>/
(colour, depth, Gemini's raw answer, the objects) for replay.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .camera_model import CameraModel
from .gemini_seg import DEFAULT_MODEL, SegObject, SegResult, parse, segment
from .scene_objects import PerceptionConfig, PinholeDeprojector, SceneSnapshot, extract


def depth_camera(conv) -> CameraModel:
    """The Astra's depth camera as a pinhole in world: pixel = K * (R_cw p_world + t_cw)."""
    from .canvas import world_to_cal
    c = conv.cam
    K = np.array([[c.fx, 0.0, c.cx], [0.0, c.fy, c.cy], [0.0, 0.0, 1.0]])
    b = np.asarray(world_to_cal(np.zeros(3)), float).reshape(3)
    A = np.column_stack([np.asarray(world_to_cal(e), float).reshape(3) - b for e in np.eye(3)])   # p_base = A p + b
    R_cw = conv.R.T @ A
    t_cw = conv.R.T @ (b - conv.t)
    return CameraModel(K, np.zeros(5), int(c.width), int(c.height), R_cw, t_cw, "astra-depth")


def area_top(path: str | Path) -> float | None:
    """desk_area.yaml z_max_m (m above the desk, base_ref z = world z): nothing higher is an object. None = no limit
    (no file or no key)."""
    path = Path(path)
    if not path.exists():
        return None
    import yaml
    v = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("z_max_m")
    if v is None:
        return None
    if not float(v) > 0.0:
        raise ValueError(f"{path}: z_max_m must be above the desk (m), got {v}")
    return float(v)


def desk_area(path: str | Path) -> tuple[tuple | None, str]:
    """The desk top for the object scan: desk_area.yaml next to the calibration (pac_vision base_ref frame, like
    robot_pose.yaml: x_m: [lo, hi], y_m: [lo, hi]) -> its four corners as world (x, y) and where they came from.
    No file -> (None, why): objects are looked for everywhere (as before)."""
    path = Path(path)
    if not path.exists():
        return None, f"no {path.name}"
    import yaml
    from .canvas import cal_to_world
    doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    try:
        (x0, x1), (y0, y1) = [float(v) for v in doc["x_m"]], [float(v) for v in doc["y_m"]]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{path}: x_m: [lo, hi] and y_m: [lo, hi] (m, base_ref)") from None
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"{path}: empty desk area x {x0}..{x1}, y {y0}..{y1}")
    corners = cal_to_world(np.array([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]]))
    return tuple(map(tuple, np.asarray(corners, float)[:, :2].round(4))), str(path)


def to_depth_grid(seg_objects: list, P: np.ndarray, valid: np.ndarray, rgb_cam, conv=None,
                  desk_step: int = 3, erode_px: int = 2) -> list[SegObject]:
    """Colour-image masks -> depth-grid masks (each depth point takes the mask value of the colour pixel it projects
    to). Keeps the colour area and the desk footprint of each mask (SegObject.rgb_area, desk_xy)."""
    h, w = valid.shape
    vi, ui = np.nonzero(valid)
    uv, front = rgb_cam.project(P[vi, ui])
    iu, iv = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
    inside = front & (iu >= 0) & (iu < rgb_cam.width) & (iv >= 0) & (iv < rgb_cam.height)
    import cv2
    k_er = np.ones((2 * erode_px + 1,) * 2, np.uint8)
    out = []
    for so in seg_objects:
        # the mask's edge pixels are often the desk or a neighbour: shrink it on the colour image (before the move)
        core = cv2.erode(so.mask.astype(np.uint8), k_er).astype(bool) if erode_px > 0 else so.mask
        if core.sum() < 30:
            core = so.mask

        def moved(mask_rgb):
            m = np.zeros((h, w), bool)
            sel = inside.copy()
            sel[inside] = mask_rgb[iv[inside], iu[inside]]
            m[vi[sel], ui[sel]] = True
            return m
        desk_xy = None
        if conv is not None:
            vv, uu = np.nonzero(so.mask[::desk_step, ::desk_step])
            if len(uu):
                from .canvas import cal_to_world
                base, _, _ = conv.pixel_to_desk(uu * desk_step, vv * desk_step, rgb_mirrored=rgb_cam.mirrored,
                                                rgb_size=(rgb_cam.width, rgb_cam.height))
                xy = np.asarray(cal_to_world(np.asarray(base, float).reshape(-1, 3)), float)[:, :2]
                xy = xy[np.all(np.isfinite(xy), axis=1)]
                if len(xy):
                    desk_xy = (xy.min(axis=0), xy.max(axis=0))
        out.append(replace(so, mask=moved(core), hint=None if so.hint is None else moved(so.hint),
                           rgb_area=int(core.sum() if so.mask_format in ("png", "polygon_yx", "polygon_xy")
                                        else (so.hint.sum() if so.hint is not None else core.sum())),
                           desk_xy=desk_xy))
    return out


CARRY_XY_M = 0.04          # a depth object this close (top centre, horizontally) to a named one of the last good
CARRY_Z_M = 0.03           #   scan, and this close in top height, gets its name when Gemini gives none
MOVED_XY_M = 0.12          # moved a little (2026-11-23: the user slid bottle, tape and cube 5-6 cm): as far as this,
MOVED_Z_M = 0.015          #   with the same height to 1.5 cm, and only when that pair is the one candidate both ways


def _measured_top(top, unseen) -> np.ndarray:
    """The top centre depth measured (without the unseen-top allowance): what two scans compare."""
    return np.asarray(top, float) - [0.0, 0.0, float(unseen or 0.0)]


def named_memory(snapshot) -> list[tuple[str, np.ndarray]]:
    """(label, measured top centre) of the measured named objects of a scan."""
    return [(o.label, _measured_top(o.top_centre, o.unseen_top_m)) for o in snapshot.objects
            if o.source == "gemini" and o.status == "ok" and o.top_centre is not None
            and o.mask_format != "previous_scan"]


def load_named_memory(log_dir: str | Path, not_before: float = 0.0) -> tuple[list, str]:
    """The named objects of the newest logged scan whose Gemini call worked, taken after `not_before` (the
    calibration file's time: positions from an older calibration do not match) -> ([(label, top)], folder)."""
    root = Path(log_dir)
    if not root.is_dir():
        return [], ""
    for folder in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True):
        f = folder / "scan.json"
        try:
            if f.stat().st_mtime < not_before:
                break                                    # older than the calibration: so are all before it
            doc = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (doc.get("gemini") or {}).get("error") or doc.get("error"):
            continue
        mem = [(str(o["label"]), _measured_top(o["top_centre_m"], o.get("unseen_top_m"))) for o in doc.get("objects", [])
               if o.get("source") == "gemini" and o.get("status") == "ok" and o.get("top_centre_m")]
        if mem:
            return mem, str(folder)
    return [], ""


def carry_names(snapshot, memory: list, xy_m: float = CARRY_XY_M, z_m: float = CARRY_Z_M,
                moved_xy_m: float = MOVED_XY_M, moved_z_m: float = MOVED_Z_M) -> list:
    """Gemini gave no names this scan (timeout, quota): an unnamed depth object standing where a named object of the
    last good scan stood (top centre within xy_m, top height within z_m) takes that name, the nearest pair first,
    each name once. Then one moved a little (within moved_xy_m) takes a name left over if its top height is the same
    to moved_z_m and the pair is unambiguous: that object has only that name as a candidate and that name only that
    object. Its geometry stays this scan's depth; it is marked mask_format "previous_scan" and renamed p<n>. Objects
    moved farther (or two alike) keep no name (a new scan with Gemini names them). Returns [(old id, new id, label)]."""
    objs = [o for o in snapshot.objects if o.source == "depth" and o.top_centre is not None]

    def near(o, top, lim_xy, lim_z):
        mine = _measured_top(o.top_centre, o.unseen_top_m)
        dxy = float(np.hypot(*(mine[:2] - top[:2])))
        return dxy if dxy <= lim_xy and abs(float(mine[2] - top[2])) <= lim_z else None
    pairs = [(d, o, k) for o in objs for k, (_, top) in enumerate(memory) if (d := near(o, top, xy_m, z_m)) is not None]
    used_o, used_k, out = set(), set(), []

    def name(o, k):
        used_o.add(id(o))
        used_k.add(k)
        old, label = o.oid, memory[k][0]
        o.oid, o.label, o.source, o.mask_format = "p" + old.lstrip("u"), label, "gemini", "previous_scan"
        out.append((old, o.oid, label))
    for _, o, k in sorted(pairs, key=lambda p: p[0]):
        if id(o) not in used_o and k not in used_k:
            name(o, k)
    rest_o = [o for o in objs if id(o) not in used_o]
    rest_k = [k for k in range(len(memory)) if k not in used_k]
    cand = {(id(o), k) for o in rest_o for k in rest_k if near(o, memory[k][1], moved_xy_m, moved_z_m) is not None}
    for o in rest_o:
        ks = [k for k in rest_k if (id(o), k) in cand]
        if len(ks) == 1 and sum((id(o2), ks[0]) in cand for o2 in rest_o) == 1:
            name(o, ks[0])
    return out


@dataclass
class ScanResult:
    seg: SegResult
    snapshot: SceneSnapshot | None
    q_rad: np.ndarray
    t_frame: float
    folder: str = ""
    error: str = ""
    summary: dict = field(default_factory=dict)
    carried: list = field(default_factory=list)     # [(old id, new id, label)] named from the last good scan


def perceive(rgb: np.ndarray, depth_mm: np.ndarray, known: np.ndarray | None, rgb_cam, conv, depth_cam: CameraModel,
             pc: PerceptionConfig, *, model: str = DEFAULT_MODEL, raw: str | None = None, calibration_hash: str = "",
             t_frame: float = 0.0, robot_zone: np.ndarray | None = None) -> tuple[SegResult, SceneSnapshot]:
    """One colour + depth pair -> (Gemini result, objects). raw: a recorded answer instead of a call."""
    if raw is None:
        seg = segment(rgb, model=model)
    else:
        objs, dropped = parse(raw, rgb.shape[1], rgb.shape[0])
        seg = SegResult(objs, model + " (recorded)", 0.0, raw, dropped)
    deproj = PinholeDeprojector(depth_cam, z_offset_m=float(conv.cam.z_offset_m))
    P, valid = deproj.points(depth_mm)
    moved = to_depth_grid(seg.objects, P, valid, rgb_cam, conv, erode_px=pc.erode_px)
    snap = extract(moved, depth_mm, deproj, known, pc, calibration_hash=calibration_hash, t_frame=t_frame,
                   robot_zone=robot_zone, points=(P, valid))
    return seg, snap


class ObjectScanner:
    """One scan at a time in a worker thread. start() in the main thread with the pair; poll() returns a result once."""

    def __init__(self, rgb_cam, conv, depth_cam: CameraModel, pc: PerceptionConfig, *, model: str = DEFAULT_MODEL,
                 calibration_hash: str = "", log_dir: str | Path | None = None, memory_not_before: float = 0.0):
        self.rgb_cam, self.conv, self.depth_cam, self.pc = rgb_cam, conv, depth_cam, pc
        self.model, self.calibration_hash = model, calibration_hash
        self.log_dir = Path(log_dir) if log_dir else None
        # the names of the last scan Gemini answered (also from the logs of an earlier run, same calibration)
        self.memory, self.memory_src = load_named_memory(self.log_dir, memory_not_before) if self.log_dir else ([], "")
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._result: ScanResult | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, rgb, depth_mm, q_rad, known, t_frame: float, robot_zone=None) -> bool:
        if self.busy:
            return False
        args = (np.array(rgb, copy=True), np.array(depth_mm, copy=True), np.asarray(q_rad, float).copy(),
                None if known is None else np.array(known, copy=True), float(t_frame),
                None if robot_zone is None else np.array(robot_zone, copy=True))
        self._thread = threading.Thread(target=self._run, args=args, name="object-scan", daemon=True)
        self._thread.start()
        return True

    def _run(self, rgb, depth_mm, q, known, t_frame, robot_zone=None) -> None:
        try:
            seg, snap = perceive(rgb, depth_mm, known, self.rgb_cam, self.conv, self.depth_cam, self.pc,
                                 model=self.model, calibration_hash=self.calibration_hash, t_frame=t_frame,
                                 robot_zone=robot_zone)
            res = ScanResult(seg, snap, q, t_frame, error=seg.error)
            if seg.error and self.memory:
                res.carried = carry_names(snap, self.memory)
            elif not seg.error and named_memory(snap):
                self.memory, self.memory_src = named_memory(snap), "this run"
        except Exception as exc:                  # noqa: BLE001 - a failed scan is reported, never raised
            res = ScanResult(SegResult([], self.model, 0.0, "", error=str(exc)), None, q, t_frame,
                             error=f"{type(exc).__name__}: {exc}"[:300])
        res.summary = {"gemini": res.seg.summary(), "error": res.error,
                       "objects": [o.summary() for o in res.snapshot.objects] if res.snapshot else [],
                       "left_out": [list(x) for x in res.snapshot.dropped] if res.snapshot else [],
                       "names_from_previous_scan": [list(x) + [self.memory_src] for x in res.carried],
                       "scene_version": res.snapshot.version if res.snapshot else ""}
        if self.log_dir is not None:
            try:
                import cv2
                folder = self.log_dir / time.strftime("%Y%m%d_%H%M%S")
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / "rgb.png"), rgb)
                np.save(folder / "depth_mm.npy", depth_mm)
                (folder / "gemini_raw.txt").write_text(res.seg.raw_text, encoding="utf-8")
                (folder / "scan.json").write_text(json.dumps(dict(res.summary, q_rad=q.round(6).tolist()),
                                                             ensure_ascii=False, indent=1, default=str),
                                                  encoding="utf-8")
                res.folder = str(folder)
            except OSError:
                pass
        with self._lock:
            self._result = res

    def poll(self) -> ScanResult | None:
        with self._lock:
            res, self._result = self._result, None
        return res
