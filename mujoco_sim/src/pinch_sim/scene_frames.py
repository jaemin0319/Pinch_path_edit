"""Colour + depth of one moment from the real camera, saved for offline replay (stage 0 of the vision experiments).

Nothing here opens a camera. The simulator process owns the Astra (colour through HandCamera, depth through
AstraDepthSource, both started by app.py); capture() only takes the newest colour frame and the buffered depth frame
nearest to its capture time, with the same rule the 3-D pinch uses (hand_depth.pick_depth: refused when the two
stream times are more than max_skew_s apart or the depth stream stopped).

Image conventions are those of the running simulator, so a saved frame replays exactly like a live one:
  rgb       (H, W, 3) uint8 BGR as shown on the monitor: rotate_180 applied when the camera hangs upside down; the
            Astra colour image is not mirrored (HandConfig(mirror=False))
  depth_mm  (H, W) uint16 mm as pac_vision reads it: depth.flip (left-right) first, then rotate_180
  t_rgb, t_depth  host time.monotonic() right after each frame was read (no device timestamps, no hardware sync)
The calibration files in effect (pac_vision/config: cam2base, pose, camera, local, markers, robot_pose, stations) are
copied into the file with their sha256, so the frame can be turned into 3-D with the calibration it was taken with
even after a re-calibration. A JSON sidecar next to each file is for what only a person can measure (objects on the
desk and their sizes, a ruler check of the TCP); it starts as a template.

Recordings may show people and the room: they are kept out of git (mujoco_sim/recordings/, .gitignore).
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
CALIB_FILES = ("cam2base.yaml", "pose.yaml", "camera.yaml", "local.yaml", "markers.yaml", "robot_pose.yaml",
               "stations.yaml")
NOTES_TEMPLATE = {
    "objects": [{"label": "", "size_m": [None, None, None], "top_height_m": None, "base_xy_m": [None, None],
                 "how_measured": ""}],
    "tcp_check": {"ruler_tcp_base_m": [None, None, None], "how_measured": ""},
    "remarks": "",
}


@dataclass
class SceneFrame:
    rgb: np.ndarray
    depth_mm: np.ndarray
    t_rgb: float
    t_depth: float
    created: str = ""
    calibration: dict = field(default_factory=dict)     # file name -> {"sha256": .., "text": ..}
    camera: dict = field(default_factory=dict)          # rotate_180, depth.flip, sizes in effect
    robot: dict = field(default_factory=dict)           # q_rad, tcp_world_m at capture (sim twin / measured pose)
    meta: dict = field(default_factory=dict)

    @property
    def skew_s(self) -> float:
        return float(self.t_depth - self.t_rgb)

    def calibration_sha(self) -> str:
        """One digest of the copied calibration files (what SceneSnapshot.calibration_hash will compare)."""
        h = hashlib.sha256()
        for name in sorted(self.calibration):
            h.update(name.encode())
            h.update(str(self.calibration[name].get("sha256", "")).encode())
        return h.hexdigest()


def read_calibration(config_dir: str | Path | None) -> dict:
    out = {}
    if config_dir is None:
        return out
    for name in CALIB_FILES:
        p = Path(config_dir) / name
        if p.exists():
            data = p.read_bytes()
            out[name] = {"sha256": hashlib.sha256(data).hexdigest(), "text": data.decode("utf-8", errors="replace")}
    return out


def capture(hand_cam, depth_src, *, max_skew_s: float = 0.05, max_age_s: float = 0.15, now: float | None = None,
            calibration: dict | None = None, camera: dict | None = None, robot: dict | None = None
            ) -> tuple[SceneFrame | None, str]:
    """(frame, "") or (None, why): no_colour_frame / no_depth_frame / depth_stream_stopped / rgb_depth_out_of_sync.

    hand_cam: anything with latest() -> (landmarks, t_capture, w, h, frame) (HandCamera); depth_src: recent() ->
    [(depth_mm, t), ...] oldest first (AstraDepthSource). Both are already running; nothing is opened here."""
    from .hand_depth import DepthConfig, pick_depth
    _lm, t_rgb, _w, _h, rgb = hand_cam.latest()
    if rgb is None:
        return None, "no_colour_frame"
    now = time.monotonic() if now is None else now
    cfg = DepthConfig(max_skew_s=max_skew_s, max_age_s=max_age_s)
    frames = depth_src.recent()
    depth, why, skew = pick_depth(frames, t_rgb, now, cfg)
    if depth is None:
        return None, why
    t_depth = float(t_rgb + skew)
    return SceneFrame(np.array(rgb, copy=True), np.array(depth, copy=True), float(t_rgb), t_depth,
                      time.strftime("%Y-%m-%dT%H:%M:%S"), dict(calibration or {}), dict(camera or {}),
                      dict(robot or {}), {"depth_frames_buffered": len(frames)}), ""


def save(frame: SceneFrame, directory: str | Path, name: str | None = None) -> Path:
    """<directory>/<name>.npz (+ <name>.json notes template). Returns the npz path."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = name or time.strftime("scene_%Y%m%d_%H%M%S")
    path = directory / f"{name}.npz"
    k = 1
    while path.exists():
        path = directory / f"{name}_{k}.npz"
        k += 1
    if frame.rgb.dtype != np.uint8 or frame.rgb.ndim != 3:
        raise ValueError("rgb must be (H, W, 3) uint8")
    if frame.depth_mm.dtype != np.uint16 or frame.depth_mm.ndim != 2:
        raise ValueError("depth_mm must be (H, W) uint16 mm")
    header = {"version": FORMAT_VERSION, "t_rgb": frame.t_rgb, "t_depth": frame.t_depth, "created": frame.created,
              "calibration": frame.calibration, "camera": frame.camera, "robot": frame.robot, "meta": frame.meta}
    np.savez_compressed(path, rgb=frame.rgb, depth_mm=frame.depth_mm,
                        header=json.dumps(header, ensure_ascii=False, default=_json_default))
    notes = path.with_suffix(".json")
    if not notes.exists():
        notes.write_text(json.dumps(dict(NOTES_TEMPLATE, frame=path.name, skew_ms=round(frame.skew_s * 1000, 1),
                                         calibration_sha=frame.calibration_sha()), ensure_ascii=False, indent=1),
                         encoding="utf-8")
    return path


def load(path: str | Path) -> SceneFrame:
    with np.load(path, allow_pickle=False) as z:
        header = json.loads(str(z["header"]))
        if header.get("version") != FORMAT_VERSION:
            raise ValueError(f"{path}: scene frame version {header.get('version')} != {FORMAT_VERSION}")
        return SceneFrame(z["rgb"], z["depth_mm"], float(header["t_rgb"]), float(header["t_depth"]),
                          header.get("created", ""), header.get("calibration", {}), header.get("camera", {}),
                          header.get("robot", {}), header.get("meta", {}))


def load_notes(path: str | Path) -> dict:
    p = Path(path).with_suffix(".json")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


class ReplayColour:
    """HandCamera's read side (latest(), frame()) over saved frames; the capture time is moved to `clock()` so the
    simulator's freshness checks see a live frame. Advances one frame per next()."""

    def __init__(self, frames: list[SceneFrame], clock=time.monotonic):
        if not frames:
            raise ValueError("no frames to replay")
        self.frames, self.clock, self.i = frames, clock, 0
        self._t0 = clock()

    def next(self) -> None:
        self.i = (self.i + 1) % len(self.frames)
        self._t0 = self.clock()

    def latest(self):
        f = self.frames[self.i]
        h, w = f.rgb.shape[:2]
        return None, self._t0, w, h, f.rgb.copy()

    def frame(self):
        return self.frames[self.i].rgb.copy()

    def close(self) -> None:
        pass


class ReplayDepth:
    """AstraDepthSource's read side (latest(), recent()) paired with a ReplayColour: the saved depth frame, at the
    saved colour->depth time difference from the replayed colour frame."""

    def __init__(self, colour: ReplayColour):
        self.colour = colour

    def recent(self) -> list:
        f = self.colour.frames[self.colour.i]
        return [(f.depth_mm.copy(), self.colour._t0 + f.skew_s)]

    def latest(self):
        return self.recent()[-1]

    def close(self) -> None:
        pass


def _json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return str(x)
