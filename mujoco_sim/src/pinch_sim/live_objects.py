"""Live camera objects (--objects --seg yoloe): masks from a local model and 3-D boxes from depth, every frame.

The objects on the desk are followed while they move: the masks and the boxes are drawn on the camera image (and the
boxes in the 3-D view) about 8-10 times a second. Gemini (gemini_seg) answered a scan in ~8 s and failed 2 of 3 times
in a day (network, quota); this runs on the PC's GPU (2026-12-07 choice: YOLOE-26 L, text prompt, ~17 ms a frame on
the RTX 5060 laptop GPU; the 3-D part ~90 ms on the CPU).

One frame:
  main thread   a colour + depth pair of one moment (scene_frames.capture) and the robot's silhouette at the
                measured joints (KnownGeometry: rendered in the main thread, where its GL context lives) -> submit()
  live thread   colour frame -> SegWorker (another process, mujoco_sim/seg/yoloe_worker.py in .venv-seg) -> masks,
                track ids, names -> the same 3-D code as Gemini's masks (to_depth_grid, scene_objects.extract)
                -> SceneSnapshot; named objects get ids t<track> (stable while the tracker keeps the object)
  main thread   latest() -> overlay; a scan (key F / voice find_objects) takes the next live frame as the planning
                scene (LiveScanner: the same start() / poll() as real_objects.ObjectScanner)

A scan's named object with a fitted shape (object_shapes.ShapeTracker) gets that shape's top middle as its top
(shape_tops): a route to it ("컵으로 가줘") ends standoff_m (2 cm, --object-standoff) above the shape drawn on
the screen.

Planning keeps a frozen scan, as with Gemini: the live boxes move by millimetres from frame to frame, and a
validated path is bound to the scene it was checked against, so a live frame never replaces the planning objects by
itself. A new scan (the voice asks for one before every route) takes the newest live frame.
"""
from __future__ import annotations

import json
import os
import secrets
import subprocess
import threading
import time
from dataclasses import dataclass, field, replace
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

from .gemini_seg import SegObject, SegResult
from .real_objects import ScanResult, to_depth_grid
from .scene_objects import PerceptionConfig, PinholeDeprojector, SceneSnapshot, extract, in_polygon

REPO = Path(__file__).resolve().parents[3]
WORKER_SCRIPT = REPO / "mujoco_sim" / "seg" / "yoloe_worker.py"
DEFAULT_PYTHON = REPO / ".venv-seg" / "bin" / "python"
DEFAULT_MODEL = "yoloe-26l-seg"
# The text prompt: what can sit on the desk. Only these names come back (anything else stays an "unknown" depth box).
DEFAULT_VOCAB = ("bottle", "cup", "mug", "tape roll", "cube", "ball", "bowl", "box", "can", "plate", "laptop",
                 "phone", "marker", "pen", "scissors", "book", "computer mouse", "toy block", "straw")
PROTO = 1
TRACK_COLOURS = ((255, 160, 0), (0, 200, 255), (60, 220, 60), (255, 80, 200), (80, 120, 255), (0, 255, 200),
                 (200, 160, 255), (40, 180, 255))        # BGR, by track id


class SegWorkerError(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ names
def colour_name(bgr: np.ndarray, mask: np.ndarray, min_px: int = 30) -> str:
    """A plain colour word for the masked pixels ("green", "white", ...; "" when unsure): told apart by the voice
    ("초록 물병") as Gemini's names were. Hue of the saturated pixels if most are saturated, else by brightness."""
    import cv2
    m = mask
    if m.sum() > 4 * min_px:
        m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)   # edges are desk / neighbours
    if m.sum() < min_px:
        return ""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[m]
    h, s, v = hsv[:, 0].astype(int), hsv[:, 1].astype(int), hsv[:, 2].astype(int)
    vivid = (s >= 70) & (v >= 50)
    if vivid.mean() < 0.35:
        med_v = float(np.median(v))
        return "black" if med_v < 60 else "white" if med_v > 170 and float(np.median(s)) < 50 else "grey"
    hv = h[vivid]
    red = (hv < 8) | (hv >= 170)                               # red wraps around 0
    if red.mean() > 0.5:
        return "red"
    hue = float(np.median(hv[~red]))   # the median, not the most frequent bin: the tape and the green-tea bottle
    #                                    spread over 2-3 bins and the top bin changed with the mask's edge pixels
    # bounds (OpenCV hue = degrees / 2) set on the desk's objects (2026-12-07): the amber tape at 22 -> yellow, the
    # green-tea bottle at 30-34 -> green (Gemini's names for them)
    for top, name in ((8, "red"), (18, "orange"), (30, "yellow"), (85, "green"), (128, "blue"), (150, "purple"),
                      (170, "pink"), (180, "red")):
        if hue < top:
            return name
    return ""


# ------------------------------------------------------------------------------------------------ worker process
class SegWorker:
    """The segmentation process (its own Python with torch), over an AF_UNIX socket with a per-run key.

    Starts in the background: state "starting" -> "ready" (info: model, device, load time) or "failed" (error).
    infer() is for one thread at a time (the live thread)."""

    def __init__(self, python: str | Path = DEFAULT_PYTHON, model: str = DEFAULT_MODEL, vocab=DEFAULT_VOCAB,
                 conf: float = 0.25, weights_dir: str | Path | None = None, log_path: str | Path | None = None,
                 script: str | Path = WORKER_SCRIPT, timeout_s: float = 2.0, start_timeout_s: float = 180.0):
        self.model, self.vocab, self.timeout_s = model, tuple(vocab), timeout_s
        self.state, self.error, self.info = "starting", "", {}
        python = Path(python)
        if not python.exists():
            self.state, self.error = "failed", f"{python} not found (run mujoco_sim/scripts/setup_seg.sh)"
            self.proc = self.listener = self.conn = None
            return
        run_dir = Path(os.environ.get("XDG_RUNTIME_DIR") or "/tmp") / "pinch_sim"
        run_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.sock = run_dir / f"seg_{os.getpid()}.sock"
        if self.sock.exists():
            self.sock.unlink()
        key = secrets.token_hex(32)
        self.listener = Listener(str(self.sock), family="AF_UNIX", authkey=key.encode())
        os.chmod(self.sock, 0o600)
        args = [str(python), "-I", str(script), "--socket", str(self.sock), "--model", model,
                "--vocab", ",".join(self.vocab), "--conf", str(conf)]
        if weights_dir:
            args += ["--weights-dir", str(weights_dir)]
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
        env["PINCH_SEG_KEY"] = key
        log = open(log_path, "ab") if log_path else subprocess.DEVNULL
        # its own session: Ctrl+C in the terminal goes to the simulator, which tells the worker to quit (a dead
        # simulator closes the socket and the worker ends too)
        self.proc = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                     start_new_session=True)
        self.conn = None
        self._lock = threading.Lock()
        self._deadline = time.monotonic() + start_timeout_s
        threading.Thread(target=self._accept, name="seg-accept", daemon=True).start()
        threading.Thread(target=self._watch, name="seg-watch", daemon=True).start()

    def _accept(self) -> None:
        try:
            conn = self.listener.accept()
            hello = json.loads(conn.recv_bytes())
        except (OSError, EOFError, ValueError) as exc:
            if self.state == "starting":
                self.state, self.error = "failed", f"worker did not connect: {exc}"
            return
        if hello.get("error") or hello.get("proto") != PROTO:
            self.state, self.error = "failed", str(hello.get("error") or f"protocol {hello.get('proto')} != {PROTO}")
            conn.close()
            return
        self.conn, self.info, self.state = conn, hello, "ready"

    def _watch(self) -> None:
        """Fail (and unblock accept) when the process ends or does not come up in time."""
        while self.state == "starting":
            if self.proc.poll() is not None:
                self.state, self.error = "failed", f"worker exited with {self.proc.returncode} (see the worker log)"
            elif time.monotonic() > self._deadline:
                self.state, self.error = "failed", "worker did not become ready in time"
                self.proc.kill()
            else:
                time.sleep(0.2)
                continue
            try:
                self.listener.close()
            except OSError:
                pass
            return

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def infer(self, bgr: np.ndarray) -> tuple[list[dict], list[np.ndarray], float]:
        """BGR frame -> (objects [{track, label, conf, box}], their (h, w) bool masks, worker ms)."""
        if not self.ready:
            raise SegWorkerError(self.error or "segmentation worker not ready")
        img = np.ascontiguousarray(bgr, dtype=np.uint8)
        h, w = img.shape[:2]
        with self._lock:
            try:
                self.conn.send_bytes(json.dumps({"id": time.monotonic(), "w": w, "h": h}).encode())
                self.conn.send_bytes(img.tobytes())
                if not self.conn.poll(self.timeout_s):
                    raise TimeoutError(f"no answer in {self.timeout_s} s")
                res = json.loads(self.conn.recv_bytes())
                masks = [np.unpackbits(np.frombuffer(self.conn.recv_bytes(), np.uint8), count=h * w)
                         .reshape(h, w).astype(bool) for _ in res.get("objects", [])]
            except (OSError, EOFError, ValueError, TimeoutError) as exc:
                self.state, self.error = "failed", f"worker connection: {type(exc).__name__}: {exc}"
                raise SegWorkerError(self.error) from None
        return res.get("objects", []), masks, float(res.get("ms", 0.0))

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.send_bytes(json.dumps({"quit": True}).encode())
                self.conn.close()
            except OSError:
                pass
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.wait(2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.listener is not None:
            try:
                self.listener.close()
            except OSError:
                pass
        self.state = "closed" if self.state != "failed" else self.state


# ------------------------------------------------------------------------------------------------ one frame
@dataclass
class LiveItem:
    oid: str                              # the snapshot id (t<track>)
    label: str
    track: int | None
    conf: float
    contours: list                        # outline(s) on the colour image, cv2 contours (pixels)
    colour_bgr: tuple
    mask: np.ndarray | None = None        # the colour-image mask (object_shapes: the outline to fit)
    points: np.ndarray | None = None      # its depth points above the desk area, world m (object_shapes: the fit)


@dataclass
class LiveFrame:
    seq: int
    t_frame: float                        # colour capture time (monotonic)
    t_submit: float                       # when the main thread handed it over (monotonic)
    snapshot: SceneSnapshot
    items: list
    seg_ms: float
    geo_ms: float
    rgb: np.ndarray
    depth_mm: np.ndarray
    q_rad: np.ndarray
    seg_json: str = ""
    t_done: float = field(default_factory=time.monotonic)
    grid: tuple | None = None             # (world points (h, w, 3), valid (h, w)) of the depth image (object_shapes)

    def item(self, oid: str) -> LiveItem | None:
        return next((i for i in self.items if i.oid == oid), None)


def live_snapshot(rgb, depth_mm, known, robot_zone, objs: list[dict], masks: list[np.ndarray], rgb_cam, conv,
                  depth_cam, pc: PerceptionConfig, *, z_offset_m: float = 0.0, calibration_hash: str = "",
                  t_frame: float = 0.0, colour: bool = True, colour_votes: dict | None = None,
                  grid_out: dict | None = None) -> tuple[SceneSnapshot, list[LiveItem]]:
    """Masks of one colour frame + its depth -> the snapshot (scene_objects.extract, as for Gemini) and what to draw.
    Named objects are called t<track> (g<index> without a track), labels get a colour word ("green bottle").
    colour_votes {track: Counter}: a track keeps the colour word it got most often (the amber tape came out orange
    and yellow in turns, frame by frame)."""
    import collections

    import cv2
    segs = []
    for o, m in zip(objs, masks):
        x0, y0, x1, y1 = [int(round(v)) for v in o.get("box", (0, 0, 0, 0))]
        c = colour_name(rgb, m) if colour else ""
        tid = o.get("track")
        if colour and colour_votes is not None and tid is not None:
            votes = colour_votes.setdefault(tid, collections.Counter())
            if c:
                votes[c] += 1
            c = votes.most_common(1)[0][0] if votes else c
        label = f"{c} {o.get('label', 'object')}".strip()
        segs.append(SegObject(label, (x0, y0, x1 + 1, y1 + 1), m, "yoloe"))
    deproj = PinholeDeprojector(depth_cam, z_offset_m=z_offset_m)
    P, valid = deproj.points(depth_mm)
    if grid_out is not None:
        grid_out["P"], grid_out["valid"] = P, valid
    moved = to_depth_grid(segs, P, valid, rgb_cam, conv, erode_px=pc.erode_px)
    snap = extract(moved, depth_mm, deproj, known, pc, calibration_hash=calibration_hash, t_frame=t_frame,
                   robot_zone=robot_zone, points=(P, valid))
    above = valid & (np.nan_to_num(P[:, :, 2], nan=-1.0) > pc.min_height_m)
    if known is not None:
        above &= ~known
    if pc.desk_polygon is not None:          # the shapes see the desk area only, as the boxes do (desk_area.yaml)
        vi, ui = np.nonzero(above)
        above[vi, ui] = in_polygon(P[vi, ui][:, :2], pc.desk_polygon)
    if pc.max_height_m is not None:
        above &= np.nan_to_num(P[:, :, 2], nan=np.inf) <= pc.max_height_m
    items = []
    for ob in snap.objects:
        if ob.source != "gemini" or not ob.oid.startswith("g"):
            continue
        i = int(ob.oid[1:])
        tid = objs[i].get("track")
        ob.oid = f"t{tid}" if tid is not None else f"g{i}"
        cs, _ = cv2.findContours(masks[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        colour_bgr = TRACK_COLOURS[(tid if tid is not None else i) % len(TRACK_COLOURS)]
        items.append(LiveItem(ob.oid, ob.label, tid, float(objs[i].get("conf", 0.0)), list(cs), colour_bgr,
                              masks[i], P[moved[i].mask & above]))
    return snap, items


# ------------------------------------------------------------------------------------------------ live thread
class LivePerception:
    """The live thread: one frame at a time from submit(), the newest result in latest()."""

    def __init__(self, worker: SegWorker, rgb_cam, conv, depth_cam, pc: PerceptionConfig, *,
                 calibration_hash: str = "", z_offset_m: float = 0.0, min_period_s: float = 0.1, shapes=None):
        """shapes: object_shapes.ShapeTracker (or None): updated with every live frame."""
        # set by the app while the path is edited (2026-12-07 user: "경로수정과정에서는 세그멘테이션 인식 잠시 홀드해줄래?
        # 손이 자꾸 걸려서 방해된다"): no new frames are handed over, the last one stays drawn (masks, boxes, shapes)
        self.hold = False
        self.worker, self.rgb_cam, self.conv, self.depth_cam, self.pc = worker, rgb_cam, conv, depth_cam, pc
        self.shapes = shapes
        self.calibration_hash, self.z_offset_m, self.min_period_s = calibration_hash, z_offset_m, min_period_s
        self.error = ""
        self.frames = 0
        self.colour_votes: dict = {}       # track -> Counter of colour words (live_snapshot)
        self._job = None
        self._latest: LiveFrame | None = None
        self._busy = False
        self._last_submit = -1e9
        self._cv = threading.Condition()
        self._stop = False
        self._times: list[float] = []
        self._thread = threading.Thread(target=self._run, name="live-objects", daemon=True)
        self._thread.start()

    @property
    def ready(self) -> bool:
        return self.worker.ready

    def due(self, now: float | None = None) -> bool:
        """Worker ready, nothing in progress, and at least min_period_s since the last frame was handed over."""
        now = time.monotonic() if now is None else now
        return self.ready and not self._busy and now - self._last_submit >= self.min_period_s

    def wants_frame(self, now: float | None = None, scan_waiting: bool = False) -> bool:
        """Hand the next pair over now: due, and not held (the path being edited) unless a scan waits for a fresh
        frame (쿠옹이 asks for one before a route: it must see the desk as it is now)."""
        return self.due(now) and (not self.hold or scan_waiting)

    def submit(self, rgb, depth_mm, q_rad, known, robot_zone, t_frame: float) -> bool:
        with self._cv:
            if self._busy or not self.ready:
                return False
            self._busy = True
            self._last_submit = time.monotonic()
            self._job = (rgb, depth_mm, np.asarray(q_rad, float).copy(), known, robot_zone, float(t_frame),
                         self._last_submit)
            self._cv.notify()
        return True

    def latest(self) -> LiveFrame | None:
        with self._cv:
            return self._latest

    def rate_hz(self) -> float:
        t = self._times
        return 0.0 if len(t) < 2 or t[-1] == t[0] else (len(t) - 1) / (t[-1] - t[0])

    def _run(self) -> None:
        while True:
            with self._cv:
                while self._job is None and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                job, self._job = self._job, None
            rgb, depth, q, known, zone, t_frame, t_submit = job
            try:
                t0 = time.perf_counter()
                objs, masks, _worker_ms = self.worker.infer(rgb)
                t1 = time.perf_counter()
                if len(self.colour_votes) > 200:           # tracks long gone
                    keep = {o.get("track") for o in objs}
                    self.colour_votes = {k: v for k, v in self.colour_votes.items() if k in keep}
                grid: dict = {}
                snap, items = live_snapshot(rgb, depth, known, zone, objs, masks, self.rgb_cam, self.conv,
                                            self.depth_cam, self.pc, z_offset_m=self.z_offset_m,
                                            calibration_hash=self.calibration_hash, t_frame=t_frame,
                                            colour_votes=self.colour_votes, grid_out=grid)
                t2 = time.perf_counter()
                frame = LiveFrame(self.frames + 1, t_frame, t_submit, snap, items, 1000 * (t1 - t0), 1000 * (t2 - t1),
                                  rgb, depth, q, json.dumps(objs, ensure_ascii=False),
                                  grid=(grid["P"], grid["valid"]) if grid else None)
                if self.shapes is not None:
                    self.shapes.update(frame)
                with self._cv:
                    self._latest = frame
                    self.frames += 1
                    self.error = ""
                    self._times = (self._times + [frame.t_done])[-20:]
            except SegWorkerError as exc:
                self.error = str(exc)
            except Exception as exc:                 # noqa: BLE001 - one bad frame is reported, the thread goes on
                self.error = f"{type(exc).__name__}: {exc}"[:300]
            finally:
                with self._cv:
                    self._busy = False

    def close(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify()
        self.worker.close()
        if self.shapes is not None:
            self.shapes.close()


# ------------------------------------------------------------------------------------------------ scans
def shape_tops(snapshot: SceneSnapshot | None, frame: LiveFrame, shapes) -> SceneSnapshot | None:
    """The scan's named objects with a fitted shape get the middle of that shape's top as their top centre (2026-12-07
    user: "피팅된 도형 위 1cm위를 물체의 목표점으로 정의해줄래? 로봇한테 어떤 물체로 가줘 하면 거기로 갈 수 있도록"):
    scene_objects.goal_above puts the route's stop standoff_m above it. The shape is fitted to the object's whole
    outline and depth (a held one: where it was last seen whole), where the measured top is the highest depth point,
    off the middle on a slanted view. An object without a shape (not settled yet, cut by the image edge) keeps its
    measured top. A shape also gives a top to an object whose depth failed (measure_failed: then "ok"); its box stays
    the tall column, which the route lowers to the top for a target (session.cmd_object_route). The changed objects are
    copies: the live frame's own snapshot (the overlay draws it) stays as it was."""
    if snapshot is None or shapes is None:
        return snapshot
    out, changed = [], False
    for o in snapshot.objects:
        it = frame.item(o.oid) if o.source == "gemini" else None
        tm = shapes.get(it.track) if it is not None else None
        if tm is not None:
            sh = tm.shape
            top = np.array([float(sh.xy[0]), float(sh.xy[1]), float(sh.z0 + sh.height)])
            o = replace(o, top_centre=top, status="ok",
                        top_from=f"shape {sh.describe()}" + (" (held)" if tm.held else ""))
            changed = True
        out.append(o)
    return replace(snapshot, objects=out) if changed else snapshot


class LiveScanner:
    """A scan from the live frames (key F / voice find_objects): request() now, poll() returns the first live frame
    captured after the request as a ScanResult (same as ObjectScanner's), saved under logs/object_scans like a
    Gemini scan (rgb.png, depth_mm.npy, seg_raw.json, scan.json)."""

    def __init__(self, live: LivePerception, log_dir: str | Path | None = None, max_wait_s: float = 3.0):
        self.live, self.log_dir, self.max_wait_s = live, Path(log_dir) if log_dir else None, max_wait_s
        self.model = f"{live.worker.model} (live)"
        self.memory, self.memory_src = [], ""          # names carried over from Gemini scans: not used here
        self._since: float | None = None

    @property
    def busy(self) -> bool:
        return self._since is not None

    def request(self) -> bool:
        if not self.live.ready:
            return False
        self._since = time.monotonic()
        return True

    def poll(self) -> ScanResult | None:
        if self._since is None:
            return None
        f = self.live.latest()
        if f is None or f.t_submit < self._since:
            if time.monotonic() - self._since > self.max_wait_s:
                self._since = None
                why = self.live.error or self.live.worker.error or "no live frame"
                return ScanResult(SegResult([], self.model, 0.0, "", error=why), None, np.zeros(6), 0.0, error=why)
            return None
        self._since = None
        seg = SegResult([], self.model, f.seg_ms / 1000.0, f.seg_json)
        snap = shape_tops(f.snapshot, f, self.live.shapes)
        res = ScanResult(seg, snap, f.q_rad, f.t_frame)
        res.summary = {"gemini": dict(seg.summary(), live={"seg_ms": round(f.seg_ms, 1), "geo_ms": round(f.geo_ms, 1),
                                                           "frame": f.seq}),
                       "error": "", "objects": [o.summary() for o in snap.objects],
                       "left_out": [list(x) for x in snap.dropped], "names_from_previous_scan": [],
                       "scene_version": snap.version}
        if self.log_dir is not None:
            try:
                import cv2
                folder = self.log_dir / time.strftime("%Y%m%d_%H%M%S")
                folder.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(folder / "rgb.png"), f.rgb)
                np.save(folder / "depth_mm.npy", f.depth_mm)
                (folder / "seg_raw.json").write_text(f.seg_json, encoding="utf-8")
                (folder / "scan.json").write_text(json.dumps(dict(res.summary, q_rad=np.round(f.q_rad, 6).tolist()),
                                                             ensure_ascii=False, indent=1, default=str),
                                                  encoding="utf-8")
                res.folder = str(folder)
            except OSError:
                pass
        return res
