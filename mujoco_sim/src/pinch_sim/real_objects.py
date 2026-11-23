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
  - the robot, its base and the plate are removed with KnownGeometry rendered from the depth camera itself.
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


@dataclass
class ScanResult:
    seg: SegResult
    snapshot: SceneSnapshot | None
    q_rad: np.ndarray
    t_frame: float
    folder: str = ""
    error: str = ""
    summary: dict = field(default_factory=dict)


def perceive(rgb: np.ndarray, depth_mm: np.ndarray, known: np.ndarray | None, rgb_cam, conv, depth_cam: CameraModel,
             pc: PerceptionConfig, *, model: str = DEFAULT_MODEL, raw: str | None = None, calibration_hash: str = "",
             t_frame: float = 0.0) -> tuple[SegResult, SceneSnapshot]:
    """One colour + depth pair -> (Gemini result, objects). raw: a recorded answer instead of a call."""
    if raw is None:
        seg = segment(rgb, model=model)
    else:
        objs, dropped = parse(raw, rgb.shape[1], rgb.shape[0])
        seg = SegResult(objs, model + " (recorded)", 0.0, raw, dropped)
    deproj = PinholeDeprojector(depth_cam, z_offset_m=float(conv.cam.z_offset_m))
    P, valid = deproj.points(depth_mm)
    moved = to_depth_grid(seg.objects, P, valid, rgb_cam, conv, erode_px=pc.erode_px)
    snap = extract(moved, depth_mm, deproj, known, pc, calibration_hash=calibration_hash, t_frame=t_frame)
    return seg, snap


class ObjectScanner:
    """One scan at a time in a worker thread. start() in the main thread with the pair; poll() returns a result once."""

    def __init__(self, rgb_cam, conv, depth_cam: CameraModel, pc: PerceptionConfig, *, model: str = DEFAULT_MODEL,
                 calibration_hash: str = "", log_dir: str | Path | None = None):
        self.rgb_cam, self.conv, self.depth_cam, self.pc = rgb_cam, conv, depth_cam, pc
        self.model, self.calibration_hash = model, calibration_hash
        self.log_dir = Path(log_dir) if log_dir else None
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._result: ScanResult | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, rgb, depth_mm, q_rad, known, t_frame: float) -> bool:
        if self.busy:
            return False
        args = (np.array(rgb, copy=True), np.array(depth_mm, copy=True), np.asarray(q_rad, float).copy(),
                None if known is None else np.array(known, copy=True), float(t_frame))
        self._thread = threading.Thread(target=self._run, args=args, name="object-scan", daemon=True)
        self._thread.start()
        return True

    def _run(self, rgb, depth_mm, q, known, t_frame) -> None:
        try:
            seg, snap = perceive(rgb, depth_mm, known, self.rgb_cam, self.conv, self.depth_cam, self.pc,
                                 model=self.model, calibration_hash=self.calibration_hash, t_frame=t_frame)
            res = ScanResult(seg, snap, q, t_frame, error=seg.error)
        except Exception as exc:                  # noqa: BLE001 - a failed scan is reported, never raised
            res = ScanResult(SegResult([], self.model, 0.0, "", error=str(exc)), None, q, t_frame,
                             error=f"{type(exc).__name__}: {exc}"[:300])
        res.summary = {"gemini": res.seg.summary(), "error": res.error,
                       "objects": [o.summary() for o in res.snapshot.objects] if res.snapshot else [],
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
