"""Live objects as simple shapes (2026-12-07 user: "그냥 실제 모습 따오지말고 최대한 비슷한 도형으로 피팅하는 방식으로
가자"): an upright cylinder, a box, a ball or a cylinder lying on its side, fitted once per object, then only moved
("처음보는 물체는 1회에 한하여 도형 피팅해주고, 피팅 완료되면 이후엔 바뀐 위치만 따라오게").

  fit_shape()    each of the four shapes, standing on the desk, fitted (Nelder-Mead) to the object's colour mask (its
                 outline on the colour image, IoU) and to its depth points (their distance to its surface): the depth
                 points alone miss the edges (slanted sides, shiny tape, the eroded mask: the SF3D meshes placed on
                 them alone came out 0.34 to 0.63 of the mask), the mask alone does not know the distance. The best
                 one wins; the object's name breaks near ties ("bottle": a cylinder, "box": a box, ...)
  follow()       slide it on the desk (x, y; a box or a lying cylinder also turns about the vertical) onto the
                 object's new depth points; its kind and size stay
  ShapeTracker   when to fit and what to keep, per track (live_objects):
                   a new object: fitted once it has stood still for a few frames, whole in the image (not while a
                     hand carries it in)
                   partly hidden (its mask under 60 % of the shape's outline): stays where it is
                   not detected: stays where it was (its name in grey) until its spot is seen empty: deleted
                   back after it was gone from the screen: a new object, fitted again ("화면에서 사라졌다가 다시
                     나타난 경우에도 새로보는 물체로 가정해"); a held shape where a new one is fitted goes
Display only (the camera image and the 3-D view): planning keeps the conservative boxes.
"""
from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

UP = np.array([0.0, 0.0, 1.0])
KINDS = ("cylinder", "box", "ball", "lying")
COLOUR_WORDS = {"red", "orange", "yellow", "green", "blue", "purple", "pink", "black", "white", "grey"}
# what the object's name says it is: a near tie goes to this kind
NAME_KIND = {"bottle": "cylinder", "cup": "cylinder", "mug": "cylinder", "tape roll": "cylinder", "can": "cylinder",
             "bowl": "cylinder", "plate": "cylinder", "box": "box", "cube": "box", "book": "box", "laptop": "box",
             "phone": "box", "toy block": "box", "computer mouse": "box", "scissors": "box", "ball": "ball",
             "pen": "lying", "marker": "lying", "straw": "lying"}
NAME_BONUS = 0.05            # the named kind wins unless another one scores this much better
DEPTH_WEIGHT = 0.3           # score: 1 - IoU + this per cm of the depth points' distance to the surface (rms)
MIN_SIZE_M = 0.004
FIT_POINTS = 1500


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _noun(label: str) -> str:
    """"yellow tape roll" -> "tape roll"."""
    first, _, rest = label.partition(" ")
    return rest if first in COLOUR_WORDS and rest else label


def _sized(cam, hw):
    """The camera for an image of this shape (h, w)."""
    if (int(cam.height), int(cam.width)) != tuple(hw[:2]) and hasattr(cam, "scaled_to"):
        return cam.scaled_to(int(hw[1]), int(hw[0]))
    return cam


def vertex_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


# ------------------------------------------------------------------------------------------------ unit meshes
def _grid(fn, nu: int, nv: int):
    """A surface patch fn(u, v) over an nu x nv grid on [0, 1]^2: vertices and two triangles per cell."""
    u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    V = fn(u.ravel(), v.ravel())
    i = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return V, np.vstack([np.c_[a, b, c], np.c_[a, c, d]])


def _join(parts):
    Vs, Fs, n = [], [], 0
    for V, F in parts:
        Vs.append(V)
        Fs.append(F + n)
        n += len(V)
    V, F = np.vstack(Vs), np.vstack(Fs)
    nf = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    flip = np.einsum("ij,ij->i", nf, V[F].mean(axis=1) - V.mean(axis=0)) < 0      # convex: wind outwards
    F[flip] = F[flip][:, ::-1]
    return V, F


def _ring(u):
    return np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)


def _unit_cylinder():
    """Radius 1 about the z axis, z 0 to 1."""
    side = _grid(lambda u, v: np.c_[(*_ring(u), v)], 33, 5)
    caps = [_grid(lambda u, v, z=z: np.c_[v * _ring(u)[0], v * _ring(u)[1], np.full_like(u, z)], 33, 3)
            for z in (0.0, 1.0)]
    return _join([side, *caps])


def _unit_box():
    """x, y -1 to 1, z 0 to 1."""
    parts = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            a, b = [k for k in range(3) if k != axis]

            def fn(u, v, axis=axis, sign=sign, a=a, b=b):
                p = np.zeros((len(u), 3))
                p[:, axis], p[:, a], p[:, b] = sign, 2 * u - 1, 2 * v - 1
                return p
            parts.append(_grid(fn, 5, 5))
    V, F = _join(parts)
    return V * [1.0, 1.0, 0.5] + [0.0, 0.0, 0.5], F


def _unit_ball():
    """Radius 1 about the origin."""
    return _join([_grid(lambda u, v: np.c_[np.sin(np.pi * v) * _ring(u)[0], np.sin(np.pi * v) * _ring(u)[1],
                                           np.cos(np.pi * v)], 25, 13)])


def _unit_lying():
    """Radius 1 about the x axis, x -1 to 1."""
    side = _grid(lambda u, v: np.c_[2 * v - 1, _ring(u)[0], _ring(u)[1]], 33, 5)
    caps = [_grid(lambda u, v, x=x: np.c_[np.full_like(u, x), v * _ring(u)[0], v * _ring(u)[1]], 33, 3)
            for x in (-1.0, 1.0)]
    return _join([side, *caps])


UNIT = {"cylinder": _unit_cylinder(), "box": _unit_box(), "ball": _unit_ball(), "lying": _unit_lying()}


# ------------------------------------------------------------------------------------------------ one shape
@dataclass(eq=False)
class Shape:
    kind: str                     # "cylinder" (upright), "box", "ball", "lying" (a cylinder on its side)
    xy: np.ndarray                # its middle, seen from above (world m)
    yaw: float                    # box: its x side; lying: its axis (rad, about the vertical)
    size: tuple                   # cylinder (r, h); box (half x, half y, h); ball (r,); lying (r, half length)
    z0: float = 0.0               # the desk under it
    rgb: tuple = (160, 160, 160)  # one colour (the object's median colour)
    rms_m: float = 0.0            # its depth points -> its surface (trimmed rms), last fit or follow
    iou: float = 0.0              # its outline vs the mask when fitted

    @property
    def height(self) -> float:
        s = self.size
        return s[1] if self.kind == "cylinder" else s[2] if self.kind == "box" else 2 * s[0]

    @property
    def radius_xy(self) -> float:
        """Half its widest extent seen from above."""
        s = self.size
        return float(np.hypot(s[0], s[1])) if self.kind in ("box", "lying") else s[0]

    def _rot(self) -> np.ndarray:
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    @cached_property
    def V(self) -> np.ndarray:
        """World vertices of its drawing mesh."""
        U = UNIT[self.kind][0]
        s, x, y = self.size, float(self.xy[0]), float(self.xy[1])
        if self.kind == "cylinder":
            return U * [s[0], s[0], s[1]] + [x, y, self.z0]
        if self.kind == "ball":
            return U * s[0] + [x, y, self.z0 + s[0]]
        local = U * ([s[0], s[1], s[2]] if self.kind == "box" else [s[1], s[0], s[0]])
        return local @ self._rot().T + [x, y, self.z0 + (0.0 if self.kind == "box" else s[0])]

    @property
    def F(self) -> np.ndarray:
        return UNIT[self.kind][1]

    @cached_property
    def N(self) -> np.ndarray:
        return vertex_normals(self.V, self.F)

    @property
    def face_rgb(self) -> np.ndarray:
        return np.tile(np.asarray(self.rgb, np.uint8), (len(self.F), 1))

    def sdf(self, P) -> np.ndarray:
        """Signed distance of world points to its surface (negative inside)."""
        P = np.asarray(P, float)
        d = P[:, :2] - self.xy
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        x, y, z = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], P[:, 2] - self.z0
        k = self.size
        if self.kind == "ball":
            return np.sqrt(x ** 2 + y ** 2 + (z - k[0]) ** 2) - k[0]
        if self.kind == "cylinder":
            q = np.c_[np.hypot(x, y) - k[0], np.abs(z - k[1] / 2) - k[1] / 2]
        elif self.kind == "box":
            q = np.c_[np.abs(x) - k[0], np.abs(y) - k[1], np.abs(z - k[2] / 2) - k[2] / 2]
        else:
            q = np.c_[np.hypot(y, z - k[0]) - k[0], np.abs(x) - k[1]]
        return np.linalg.norm(np.maximum(q, 0.0), axis=1) + np.minimum(q.max(axis=1), 0.0)

    def geom(self) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
        """(MuJoCo geom kind "cylinder" / "box" / "sphere", size, position, 3x3 rotation) for the 3-D view."""
        s, x, y = self.size, float(self.xy[0]), float(self.xy[1])
        if self.kind == "cylinder":
            return "cylinder", np.array([s[0], s[1] / 2, 0.0]), np.array([x, y, self.z0 + s[1] / 2]), np.eye(3)
        if self.kind == "box":
            return "box", np.array([s[0], s[1], s[2] / 2]), np.array([x, y, self.z0 + s[2] / 2]), self._rot()
        if self.kind == "ball":
            return "sphere", np.array([s[0], 0.0, 0.0]), np.array([x, y, self.z0 + s[0]]), np.eye(3)
        a = np.array([np.cos(self.yaw), np.sin(self.yaw), 0.0])                  # MuJoCo's cylinder axis is z
        return "cylinder", np.array([s[0], s[1], 0.0]), np.array([x, y, self.z0 + s[0]]), \
            np.column_stack([UP, np.cross(a, UP), a])

    def moved(self, dxy, dyaw: float = 0.0) -> "Shape":
        return replace(self, xy=np.asarray(self.xy, float) + np.asarray(dxy, float)[:2], yaw=self.yaw + dyaw)

    def describe(self) -> str:
        s = [v * 100 for v in self.size]
        if self.kind == "cylinder":
            what = f"d {2 * s[0]:.1f} h {s[1]:.1f}"
        elif self.kind == "box":
            what = f"{2 * s[0]:.1f} x {2 * s[1]:.1f} x {s[2]:.1f}"
        elif self.kind == "ball":
            what = f"d {2 * s[0]:.1f}"
        else:
            what = f"d {2 * s[0]:.1f} l {2 * s[1]:.1f}"
        return f"{self.kind} {what} cm"


def _make(kind: str, th, z0: float) -> Shape:
    e = lambda v: max(float(np.exp(v)), MIN_SIZE_M)                                # noqa: E731
    xy = np.array([th[0], th[1]], float)
    if kind == "cylinder":
        return Shape(kind, xy, 0.0, (e(th[2]), e(th[3])), z0)
    if kind == "box":
        return Shape(kind, xy, float(th[2]), (e(th[3]), e(th[4]), e(th[5])), z0)
    if kind == "ball":
        return Shape(kind, xy, 0.0, (e(th[2]),), z0)
    return Shape(kind, xy, float(th[2]), (e(th[3]), e(th[4])), z0)


def _trimmed_rms(d: np.ndarray, keep: float = 80.0) -> float:
    d = np.abs(d)
    if len(d) == 0:
        return np.inf
    d = d[d <= np.percentile(d, keep)]
    return float(np.sqrt(np.mean(d ** 2))) if len(d) else np.inf


# ------------------------------------------------------------------------------------------------ the mask
class MaskScore:
    """IoU of a convex shape's outline with the mask, in a window around the mask (pixels of other objects' masks,
    `ignore`, are not counted against it: something there may hide it)."""

    SHIFT = 2

    def __init__(self, mask: np.ndarray, cam, ignore: np.ndarray | None = None, pad: float = 0.6):
        self.cam = _sized(cam, mask.shape)
        ys, xs = np.nonzero(mask)
        h, w = mask.shape
        bw, bh = int(np.ptp(xs)) + 1, int(np.ptp(ys)) + 1
        self.x0, self.y0 = max(int(xs.min() - pad * bw), 0), max(int(ys.min() - pad * bh), 0)
        x1, y1 = min(int(xs.max() + 1 + pad * bw), w), min(int(ys.max() + 1 + pad * bh), h)
        self.m = mask[self.y0:y1, self.x0:x1]
        self.ign = None if ignore is None else (ignore[self.y0:y1, self.x0:x1] & ~self.m)
        self.area = int(len(xs))
        self.buf = np.zeros(self.m.shape, np.uint8)

    def outline_area(self, V: np.ndarray) -> float | None:
        """Pixels inside the outline of V (the whole image; None: behind the camera)."""
        import cv2
        uv, front = self.cam.project(V)
        if not front.all():
            return None
        return float(cv2.contourArea(cv2.convexHull(uv.astype(np.float32))))

    def iou(self, V: np.ndarray) -> float:
        import cv2
        uv, front = self.cam.project(V)
        if not front.all():
            return 0.0
        hull = cv2.convexHull(np.round((uv - [self.x0, self.y0]) * (1 << self.SHIFT)).astype(np.int32))
        total = cv2.contourArea(hull) / float(1 << (2 * self.SHIFT))
        self.buf[:] = 0
        cv2.fillConvexPoly(self.buf, hull, 1, cv2.LINE_8, self.SHIFT)
        s = self.buf.view(bool)
        inter = int(np.count_nonzero(s & self.m))
        union = self.area + max(total, float(np.count_nonzero(s))) - inter
        if self.ign is not None:
            union -= int(np.count_nonzero(s & self.ign))
        return inter / max(union, 1.0)


def _spans(mask: np.ndarray) -> tuple[float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) < 2:
        return 0.0, 0.0
    return float(np.ptp(np.percentile(xs, [1, 99]))), float(np.ptp(np.percentile(ys, [1, 99])))


# ------------------------------------------------------------------------------------------------ fitting
def _starts(kind: str, pts: np.ndarray, C: np.ndarray, width: float, top: float) -> list[np.ndarray]:
    """Starting parameters (see _make) from the depth points and the width across from the mask."""
    med = np.median(pts, axis=0)
    h = _unit(np.r_[(med - C)[:2], 0.0])[:2]                  # level, away from the camera
    c = med[:2]
    xy = pts[:, :2] - c
    w, U = np.linalg.eigh(np.cov(xy.T) if len(xy) > 2 else np.eye(2))
    major = U[:, 1]
    along = np.ptp(np.percentile(xy @ major, [2, 98]))
    lg = np.log
    if kind == "cylinder":
        r = width / 2
        return [np.r_[c + 0.5 * r * h, lg(r), lg(top)]]
    if kind == "ball":
        r = max(width, top) / 2
        return [np.r_[c + 0.5 * r * h, lg(r)]]
    if kind == "lying":
        r = top / 2
        L = max(along, width) / 2
        return [np.r_[c + 0.5 * r * h, np.arctan2(major[1], major[0]), lg(r), lg(max(L, r))]]
    half = width / 2
    cam_yaw = float(np.arctan2(h[1], h[0]))
    pca_yaw = float(np.arctan2(major[1], major[0]))
    minor = np.ptp(np.percentile(xy @ U[:, 0], [2, 98]))
    return [np.r_[c + 0.5 * half * h, cam_yaw, lg(half), lg(half), lg(top)],
            np.r_[c + 0.25 * half * h, pca_yaw, lg(max(along / 2, 0.01)), lg(max(minor / 2, 0.01)), lg(top)]]


def _simplex(x0: np.ndarray, kind: str) -> np.ndarray:
    step = {"cylinder": [0.01, 0.01, 0.15, 0.15], "ball": [0.01, 0.01, 0.15],
            "lying": [0.01, 0.01, 0.25, 0.15, 0.15], "box": [0.01, 0.01, 0.25, 0.15, 0.15, 0.15]}[kind]
    S = np.tile(x0, (len(x0) + 1, 1))
    for i, s in enumerate(step):
        S[i + 1, i] += s
    return S


def fit_shape(pts, C, *, mask=None, cam=None, label: str = "", ignore=None, rgb=(160, 160, 160),
              kinds=KINDS, z0: float = 0.0, maxfev: int = 300) -> Shape | None:
    """The shape most like the object: its depth points (world, the visible surface) and, with a camera, its colour
    mask. Every shape stands on the desk (z0). None: nothing fits (no mask overlap at all)."""
    from scipy.optimize import minimize
    pts = np.asarray(pts, float)
    if len(pts) > FIT_POINTS:
        pts = pts[np.linspace(0, len(pts) - 1, FIT_POINTS).astype(int)]
    C = np.asarray(C, float)
    top = max(float(np.percentile(pts[:, 2], 98)) - z0, 0.01)
    score = MaskScore(mask, cam, ignore) if mask is not None and cam is not None and np.any(mask) else None
    med = np.median(pts, axis=0)
    if score is not None:                                     # the width across, from the mask
        side = _unit(np.cross(UP, med - C))
        uv, _ = score.cam.project(np.vstack([med, med + 0.01 * side]))
        width = _spans(mask)[0] * 0.01 / max(float(np.linalg.norm(uv[1] - uv[0])), 1e-6)
    else:
        side = _unit(np.cross(UP, med - C))
        width = float(np.ptp(np.percentile(pts @ side, [2, 98])))
    width = max(width, 0.01)

    def cost(kind):
        def f(th):
            s = _make(kind, th, z0)
            dterm = DEPTH_WEIGHT * min(_trimmed_rms(s.sdf(pts)) / 0.01, 3.0)
            return (1.0 - score.iou(s.V) if score is not None else 0.0) + dterm
        return f

    named = NAME_KIND.get(_noun(label))
    best, best_key = None, np.inf
    for kind in kinds:
        f = cost(kind)
        for x0 in _starts(kind, pts, C, width, top):
            r = minimize(f, x0, method="Nelder-Mead",
                         options={"initial_simplex": _simplex(x0, kind), "xatol": 2e-4, "fatol": 1e-4,
                                  "maxfev": maxfev})
            s = _make(kind, r.x, z0)
            key = float(r.fun) - (NAME_BONUS if kind == named else 0.0)
            if key < best_key:
                best, best_key = s, key
    if best is None:
        return None
    best.rgb = tuple(int(v) for v in rgb)
    best.rms_m = _trimmed_rms(best.sdf(pts))
    best.iou = score.iou(best.V) if score is not None else 0.0
    if score is not None and best.iou < 0.2:
        return None
    return best


def follow(shape: Shape, pts, *, shift=None) -> Shape:
    """Slide it on the desk onto the object's new depth points (a box or a lying cylinder also turns about the
    vertical); shift: a first step (how the points' middle moved)."""
    from scipy.optimize import least_squares
    pts = np.asarray(pts, float)
    s0 = shape.moved(shift) if shift is not None else shape
    turn = s0.kind in ("box", "lying")

    def res(p):
        return s0.moved(p[:2], p[2] if turn else 0.0).sdf(pts)
    n = 3 if turn else 2
    r = least_squares(res, np.zeros(n), loss="soft_l1", f_scale=0.005, max_nfev=40,
                      x_scale=np.array([0.01, 0.01, 0.1])[:n])
    out = s0.moved(r.x[:2], r.x[2] if turn else 0.0)
    out.rms_m = _trimmed_rms(out.sdf(pts))
    return out


# ------------------------------------------------------------------------------------------------ per track
@dataclass(eq=False)
class TrackShape:
    track: int
    label: str
    shape: Shape
    t_fit: float                       # fitted, or last followed
    anchor: np.ndarray                 # its depth points' middle (x, y) then
    version: int = 1
    held: bool = False                 # not seen whole now: stays where it was last seen whole
    gone: int = 0                      # checks in a row that saw its spot empty
    t_check: float = 0.0


@dataclass(eq=False)
class _Request:
    track: int
    label: str
    pts: np.ndarray
    mask: np.ndarray | None
    ignore: np.ndarray | None
    rgb: tuple
    t: float


SETTLE_FRAMES = 3            # a new object is fitted after this many live frames in a row ...
SETTLE_M = 0.01              # ... its depth points' middle moving less than this ...
SETTLE_AREA = 0.15           # ... and its mask area changing less than this share (not carried in, not uncovered)
EDGE_PX = 3                  # a mask this close to the image edge is cut by it: not fitted yet
GONE_AFTER_S = 0.5           # not detected this long: gone from the screen (back later: a new object)
PARTIAL_SHARE = 0.6          # the mask is smaller than this share of the shape's outline: partly hidden, it stays
GONE_CHECK_S = 0.5           # a held shape's spot is looked at this often
MIN_GAP_M = 0.02             # a surface point tells "taken away" when the desk behind it is this much farther
GONE_SHARE = 0.6             # seen through over this share of its visible surface ...
GONE_CHECKS = 2              # ... this many checks in a row: the object was taken away, its shape goes
MAX_HELD = 12                # held shapes beyond this: the longest unseen goes
RETRY_S = 3.0                # a track whose fit found nothing is tried again after this


class ShapeTracker:
    """Shapes of the live tracks (live_objects.LivePerception calls update() with every live frame): fitted once in
    their own thread, then followed every track_period_s; held while hidden; deleted when their spot is seen empty;
    fitted again when the object comes back after it was gone."""

    def __init__(self, cam_centre, *, rgb_cam=None, depth_cam=None, track_period_s: float = 0.25,
                 min_points: int = 150, max_points: int = 2500):
        """rgb_cam: the colour image's camera (the mask: size, partly hidden); depth_cam: the depth image's (a held
        shape's spot seen empty). Either may be None: then that part is skipped."""
        self.C = np.asarray(cam_centre, float)
        self.rgb_cam, self.depth_cam = rgb_cam, depth_cam
        self.track_period_s, self.min_points, self.max_points = track_period_s, min_points, max_points
        self.shapes: dict[int, TrackShape] = {}
        self.error = ""
        self.made = 0
        self.last_ms = 0.0
        self.last = ""                     # the last fit, for the console
        self._history: dict[int, list] = {}
        self._last_seen: dict[int, float] = {}
        self._failed: dict[int, float] = {}
        self._pending: int | None = None
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="shape-fit", daemon=True)
        self._thread.start()

    def _sample(self, pts):
        pts = np.asarray(pts, float)
        if len(pts) > self.max_points:
            pts = pts[np.linspace(0, len(pts) - 1, self.max_points).astype(int)]
        return pts

    def update(self, frame) -> None:
        """One live frame (live_objects.LiveFrame)."""
        now = time.monotonic()
        items = [it for it in frame.items if it.track is not None]
        in_frame = {it.track for it in items}
        for it in items:                                       # back after it was gone: a new object
            last = self._last_seen.get(it.track)
            if last is not None and now - last >= GONE_AFTER_S:
                with self._lock:
                    self.shapes.pop(it.track, None)
                self._history.pop(it.track, None)
            self._last_seen[it.track] = now
        masks = [it.mask for it in items if it.mask is not None]
        every = np.logical_or.reduce(masks) if masks else None
        for it in items:
            if it.points is None or len(it.points) < self.min_points:
                continue
            with self._lock:
                tm = self.shapes.get(it.track)
            if tm is None:
                self._maybe_fit(it, frame, now, every)
                continue
            if now - tm.t_fit < self.track_period_s:
                continue
            share = self._share(tm, it)
            if share is not None and share < PARTIAL_SHARE:
                with self._lock:
                    tm.held, tm.t_fit = True, now
                continue
            pts = self._sample(it.points)
            anchor = np.median(pts[:, :2], axis=0)
            sh = follow(tm.shape, pts, shift=anchor - tm.anchor)
            with self._lock:
                tm.shape, tm.t_fit, tm.anchor, tm.version = sh, now, anchor, tm.version + 1
                tm.held, tm.gone, tm.label = False, 0, it.label
        self._hold_unseen(frame, in_frame, now)
        if len(self._last_seen) > 200:
            self._last_seen = {k: t for k, t in self._last_seen.items() if now - t < 60.0}

    def _maybe_fit(self, it, frame, now, every) -> None:
        """Fit a new object once it stands still, whole in the image (one fit at a time)."""
        pts = np.asarray(it.points, float)
        area = int(np.count_nonzero(it.mask)) if it.mask is not None else len(pts)
        hist = self._history.setdefault(it.track, [])
        hist.append((np.median(pts[:, :2], axis=0), area))
        del hist[:-SETTLE_FRAMES]
        if len(hist) < SETTLE_FRAMES or self._pending is not None:
            return
        if now - self._failed.get(it.track, -1e9) < RETRY_S:
            return
        mids = np.array([h[0] for h in hist])
        areas = np.array([h[1] for h in hist], float)
        if np.max(np.linalg.norm(mids - mids[-1], axis=1)) > SETTLE_M or areas.max() > (1 + SETTLE_AREA) * areas.min():
            return
        rgb = (160, 160, 160)
        ignore = None
        if it.mask is not None:
            ys, xs = np.nonzero(it.mask)
            h, w = it.mask.shape
            if xs.min() < EDGE_PX or ys.min() < EDGE_PX or xs.max() >= w - EDGE_PX or ys.max() >= h - EDGE_PX:
                return
            if frame.rgb is not None and frame.rgb.shape[:2] == it.mask.shape:
                rgb = tuple(int(v) for v in np.median(frame.rgb[it.mask], axis=0)[::-1])   # BGR -> RGB
            if every is not None:
                ignore = every & ~it.mask
        try:
            self._q.put_nowait(_Request(it.track, it.label, self._sample(pts), it.mask, ignore, rgb, now))
        except queue.Full:
            return
        self._pending = it.track

    def _share(self, tm: TrackShape, it) -> float | None:
        """The object's mask area / its shape's outline area on the colour image (None: cannot tell)."""
        if self.rgb_cam is None or it.mask is None:
            return None
        import cv2
        uv, front = _sized(self.rgb_cam, it.mask.shape).project(tm.shape.V)
        if not front.all():
            return None
        a = float(cv2.contourArea(cv2.convexHull(uv.astype(np.float32))))
        return float(np.count_nonzero(it.mask)) / a if a > 0 else None

    def _hold_unseen(self, frame, in_frame, now) -> None:
        grid = getattr(frame, "grid", None)
        with self._lock:
            unseen = [tm for tid, tm in self.shapes.items() if tid not in in_frame]
        for tm in unseen:
            tm.held = True
            if grid is None or self.depth_cam is None or now - tm.t_check < GONE_CHECK_S:
                continue
            tm.t_check = now
            tm.gone = tm.gone + 1 if self._spot_empty(tm, *grid) else 0
        with self._lock:
            for tm in unseen:
                if tm.gone >= GONE_CHECKS:
                    self.shapes.pop(tm.track, None)
            held = sorted((tm for tm in self.shapes.values() if tm.track not in in_frame), key=lambda t: t.t_fit)
            for tm in held[:max(0, len(held) - MAX_HELD)]:
                self.shapes.pop(tm.track, None)

    def _spot_empty(self, tm: TrackShape, P: np.ndarray, valid: np.ndarray) -> bool:
        """The depth camera sees through where the shape's visible surface should be (the desk behind it): the
        object was taken away. Something in front of it (a hand, the arm) or no depth there: not empty. Only points
        well above the desk tell: behind a point at height h the desk is h / sin(elevation) farther along the
        camera's ray; at the desk the two are the same (2026-12-07: a removed bottle's mesh stayed, its lower half
        never looked seen through)."""
        sh = tm.shape
        V = sh.V[np.einsum("ij,ij->i", sh.N, sh.V - self.C) < 0]
        d = V - self.C
        gap = (V[:, 2] - sh.z0) / np.clip(-d[:, 2] / np.linalg.norm(d, axis=1), 0.2, 1.0)
        V, gap = V[gap > MIN_GAP_M], gap[gap > MIN_GAP_M]
        if len(V) < 10:
            return False
        uv, front = self.depth_cam.project(V)
        h, w = valid.shape
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        ok[ok] = valid[v[ok], u[ok]]
        if ok.sum() < 10:
            return False
        seen = np.linalg.norm(P[v[ok], u[ok]] - self.C, axis=1)
        surf = np.linalg.norm(V[ok] - self.C, axis=1)
        return float(np.mean(seen > surf + 0.5 * gap[ok])) > GONE_SHARE

    def _run(self) -> None:
        while True:
            req = self._q.get()
            if req is None:
                return
            try:
                t0 = time.perf_counter()
                sh = fit_shape(req.pts, self.C, mask=req.mask, cam=self.rgb_cam, label=req.label, ignore=req.ignore,
                               rgb=req.rgb)
                ms = 1000 * (time.perf_counter() - t0)
                if sh is None:
                    self._failed[req.track] = time.monotonic()
                    self.error = f"no shape fits {req.label} (track {req.track})"
                    continue
                anchor = np.median(req.pts[:, :2], axis=0)
                with self._lock:
                    if self._last_seen.get(req.track, -1e9) < req.t:         # gone again while it was fitted
                        continue
                    for tid, tm in list(self.shapes.items()):              # a held shape where this one stands
                        if tm.held and tid != req.track and np.linalg.norm(tm.shape.xy - sh.xy) < \
                                0.8 * (tm.shape.radius_xy + sh.radius_xy):
                            self.shapes.pop(tid, None)
                    self.shapes[req.track] = TrackShape(req.track, req.label, sh, time.monotonic(), anchor)
                    self.made += 1
                    self.last_ms = ms
                    self.last = f"{req.label} (track {req.track}): {sh.describe()}, IoU {sh.iou:.2f}, " \
                                f"rms {sh.rms_m * 1000:.1f} mm, {ms:.0f} ms"
                    self.error = ""
            except Exception as exc:                 # noqa: BLE001 - reported on the console; the slices stay
                self.error = f"{type(exc).__name__}: {exc}"[:300]
                self._failed[req.track] = time.monotonic()
            finally:
                self._pending = None

    def get(self, track: int | None) -> TrackShape | None:
        if track is None:
            return None
        with self._lock:
            return self.shapes.get(track)

    def hidden(self, shown) -> list[TrackShape]:
        """Held shapes of objects not in the live frame (drawn where they were last seen)."""
        with self._lock:
            return [tm for tid, tm in self.shapes.items() if tid not in shown]

    def wait_idle(self, timeout_s: float = 10.0) -> bool:
        """Until no fit is running (tests)."""
        t_end = time.monotonic() + timeout_s
        while (self._pending is not None or not self._q.empty()) and time.monotonic() < t_end:
            time.sleep(0.01)
        return self._pending is None

    def close(self) -> None:
        try:
            self._q.put(None, timeout=1.0)
        except queue.Full:
            pass
