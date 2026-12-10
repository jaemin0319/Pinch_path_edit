"""Decorations drawn identically into any mjvScene (passive viewer user_scn and Renderer.scene).

One `Overlay` is built from the session + live MjData at a single instant and
added to both scenes, so marker, path and TCP use the same world coordinates.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import mujoco
import numpy as np

EDITED_COLOR = (1.0, 0.55, 0.0, 1)        # (unused since 2026-10-11: edit phase shows heights instead)
HEIGHT_STATES = ("GENERATED", "SELECTED", "VALIDATING")   # edit phase: path coloured by relative height
LOW_COLOR, HIGH_COLOR = np.array([0.1, 0.3, 1.0]), np.array([1.0, 0.1, 0.1])   # blue = low, red = high
REFERENCE_COLOR = (0.75, 0.75, 0.75, 0.45)  # the generated path before edits (thin, translucent)
SELECTED_COLOR = (1.0, 1.0, 1.0, 1)        # point being dragged (white; blue now means "low")
POINTED_COLOR = (1.0, 0.85, 0.0, 1)        # clicked point for voice edits (yellow)
OUTSIDE_COLOR = (1.0, 0.0, 0.0, 1)         # segment outside the workspace map (drawn with a white rim on the camera
                                           # image, so it does not read as the height colours' "high" red)
EDITABLE_STATES = ("GENERATED", "SELECTED", "PASSED", "FAILED")   # = session.EDITABLE (no import cycle)
PATH_COLOR = {"GENERATED": (1, 1, 1, 1), "SELECTED": (1, 0.85, 0, 1), "VALIDATING": (1, 0.85, 0, 1),
              "PASSED": (0.1, 0.9, 0.2, 1), "FAILED": (0.95, 0.1, 0.1, 1), "EXECUTING": (0.1, 0.9, 0.2, 1),
              "DONE": (0.4, 0.6, 1.0, 1), "ABORTED": (0.95, 0.4, 0.1, 1), "HOLD": (0.7, 0.7, 0.7, 1)}


@dataclass
class Overlay:
    state: str = "HOLD"
    floor_point: np.ndarray | None = None
    approach: np.ndarray | None = None
    tcp_goal: np.ndarray | None = None
    goal_axis: np.ndarray | None = None
    path: np.ndarray | None = None          # (N,3)
    tcp: np.ndarray | None = None
    failures: list = field(default_factory=list)   # [(xyz, kind)]
    reference: np.ndarray | None = None     # generated path before edits, shown only once edited
    edited: bool = False
    selected: np.ndarray | None = None      # point under drag
    pointed: np.ndarray | None = None       # clicked point that voice "here" refers to (edit phase only)
    height_from: int | None = None          # heights are coloured on path indices [height_from, height_until]
    height_until: int | None = None
    peak: np.ndarray | None = None          # highest point of the coloured part (edit phase only), world m
    stations: list = field(default_factory=list)   # demo stations: [(floor xyz, target xyz, rgba)] (stations.py)
    outside: np.ndarray | None = None       # (N-1,) bool per path segment: outside the workspace map (preview only)
    objects: list = field(default_factory=list)    # camera objects: [(lo xyz, hi xyz, label, kind)] kind target /
                                                   #   object / flat / failed / unknown
    route_goals: list = field(default_factory=list)   # goals of an object route, in order (world m)
    live: list = field(default_factory=list)       # live objects (--seg yoloe): [LiveDraw]


@dataclass
class LiveDraw:
    """One live object to draw: its mask outline (colour image), box, name, track colour, shape slices and, once
    fitted, its shape (object_shapes): as a mesh for the camera image (world vertices, faces, face colours, with the
    camera centre for back faces) and as one MuJoCo geom for the 3-D view."""
    contours: list | None
    lo: np.ndarray
    hi: np.ndarray
    label: str
    bgr: tuple
    shape: list
    mesh: tuple | None = None            # (V (N, 3), F (M, 3), face rgb (M, 3) uint8, camera centre (3,))
    prim: tuple | None = None            # (geom "cylinder" / "box" / "sphere", size, pos, 3x3 rotation, rgba)


HELD_BGR = (150, 150, 150)             # the name of a held shape (its object hidden now)
PRIM_GEOM = {"cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "box": mujoco.mjtGeom.mjGEOM_BOX,
             "sphere": mujoco.mjtGeom.mjGEOM_SPHERE}
LIVE_STALE_S = 1.0                     # a live frame older than this is not drawn (the worker stopped)
LIVE_HIDES_SCAN_STATES = ("HOLD", "DONE", "ABORTED")   # the frozen scan's boxes are drawn only while an object
#                                                        route planned over them is on (2026-12-07: the start-up
#                                                        target path kept them on screen as "old yellow boxes")


def build_overlay(session, d: mujoco.MjData) -> Overlay:
    ov = Overlay(state=session.state, tcp=d.site_xpos[session.idx.tcp_site].copy())
    if session.target is not None:
        ov.floor_point, ov.approach = session.target.floor_point_m, session.target.approach_m
    if session.goal is not None:
        ov.tcp_goal, ov.goal_axis = session.goal.p_m, session.goal.tool_axis
    if session.path is not None:
        ov.path = session.path.points_m
        ov.edited = session.path.source == "edited"
        ov.height_from, ov.height_until = height_range(session.path.points_m, session.path.waypoint_index)
        if ov.state in HEIGHT_STATES:
            ov.peak = peak_point(session.path.points_m, ov.height_from, ov.height_until)
    if getattr(session, "stations", None):
        from .stations import RGBA
        ov.stations = [(s.floor_m, s.tcp_goal_m, RGBA.get(n, (0.7, 0.7, 0.7, 1))) for n, s in session.stations.items()
                       if s.floor_m is not None]
    snap = getattr(session, "objects", None)
    lf = getattr(session, "live_objects", None)
    live_fresh = lf is not None and (getattr(session, "live_hold", False)       # held while editing: the last frame
                                     or time.monotonic() - lf.t_done < LIVE_STALE_S)
    shapes = getattr(session, "shape_tracker", None)

    def fitted(sh):
        kind, size, pos, R = sh.geom()
        return (sh.V, sh.F, sh.face_rgb, shapes.C), (kind, size, pos, R, (*(np.asarray(sh.rgb) / 255.0), 0.9))
    if live_fresh:
        near_live = {b[0] for b in lf.snapshot.boxes()}
        for o in lf.snapshot.objects:
            if o.oid not in near_live:
                continue
            it = lf.item(o.oid) if o.source == "gemini" else None
            if it is None:
                # a depth blob nobody named (the person's arm at the desk edge, a hand): not drawn live. A scan
                # still keeps it as an obstacle for planning (2026-12-07 user, on the grey layers: "이거 다 안보이게")
                continue
            tm = shapes.get(it.track) if shapes is not None else None
            ov.live.append(LiveDraw(it.contours, o.box_lo, o.box_hi, o.label, it.colour_bgr, o.shape,
                                    *(fitted(tm.shape) if tm is not None else (None, None))))
        if shapes is not None:               # hidden now: drawn where they were last seen whole, the name in grey
            shown = {it.track for it in lf.items if it.track is not None}
            for tm in shapes.hidden(shown):
                V = tm.shape.V
                ov.live.append(LiveDraw(None, V.min(axis=0), V.max(axis=0), tm.label, HELD_BGR, [],
                                        *fitted(tm.shape)))
    on_route = getattr(session, "target_label", "") == "objects" and getattr(session, "route", None) \
        and session.state not in LIVE_HIDES_SCAN_STATES
    if snap is not None and live_fresh and not on_route:
        snap = None          # no path over the scanned objects (the start-up target path is not one): live only
    if snap is not None:
        route = getattr(session, "route", None) or {}
        targets = set(route.get("ids", []))
        near = {b[0] for b in snap.boxes()}
        for o in snap.objects:
            if o.oid not in near:
                continue
            kind = ("target" if o.oid in targets else "unknown" if o.source == "depth" else
                    {"ok": "object", "flat": "flat"}.get(o.status, "failed"))
            ov.objects.append((o.box_lo, o.box_hi, o.label if o.source == "gemini" else "", kind))
        ov.route_goals = [np.asarray(g, float) for g in route.get("goals_m", [])]
    ws = session.workspace_check() if hasattr(session, "workspace_check") else None
    if ws is not None and not ws.inside and ov.path is not None:
        ov.outside = ~ws.seg_inside
    k = session.pointed_index() if session.state in EDITABLE_STATES else None
    if k is not None:
        ov.pointed = session.path.points_m[k].copy()
    if session.edit is not None and session.edit.edited:
        ov.reference = session.edit.base.points_m
        ov.selected = session.edit.selected_point()
    # where the last validation failed: kept by the session (not read from the newest event, which a click or a
    # cancelled booking right after the failure would hide) while the user fixes the path
    if session.state in ("FAILED", "GENERATED", "SELECTED"):
        ov.failures = list(getattr(session, "last_failures", []))
    return ov


def _vertical(points, i0: int, i1: int, tol: float = 1e-3) -> bool:
    """Segment between two stops is a pure vertical move (lift or descent): no x, y change."""
    return float(np.linalg.norm(points[i1, :2] - points[i0, :2])) < tol


def height_range(points, waypoint_index) -> tuple[int, int]:
    """Path indices [from, until] that get height colours: the transit between the waypoints.

    A vertical lift at the start (start -> lift waypoint, e.g. after picking an object) and a
    vertical descent at the end (approach waypoint -> work point) are excluded, so they stay white.
    Height-only edits keep x, y, so the classification does not change while editing.
    """
    wp = list(waypoint_index)
    lo, hi = 0, len(wp) - 1
    if hi - lo >= 2 and _vertical(points, wp[lo], wp[lo + 1]):
        lo += 1
    if hi - lo >= 2 and _vertical(points, wp[hi - 1], wp[hi]):
        hi -= 1
    return wp[lo], wp[hi]


def peak_point(points, a0: int, a1: int) -> np.ndarray:
    """Highest vertex (world m) of the height-coloured part points[a0..a1]."""
    seg = np.asarray(points)[a0:a1 + 1]
    return seg[int(np.argmax(seg[:, 2]))].copy()


def peak_text(ov: "Overlay") -> str:
    return "" if ov.peak is None else f"peak z = {ov.peak[2]:.3f} m"


def height_until(waypoint_index) -> int:
    """(kept for callers without points) the stop before the last one, or the end."""
    wp = list(waypoint_index)
    return wp[-2] if len(wp) >= 3 else wp[-1]


def height_colors(z: np.ndarray) -> np.ndarray:
    """(N,4) RGBA, blue at the lowest and red at the highest of these heights (relative)."""
    z = np.asarray(z, float)
    span = float(z.max() - z.min())
    u = (z - z.min()) / span if span > 1e-4 else np.full(len(z), 0.5)
    rgb = LOW_COLOR[None] * (1 - u[:, None]) + HIGH_COLOR[None] * u[:, None]
    return np.column_stack([rgb, np.ones(len(z))])


def segment_colors(ov: "Overlay", idx: np.ndarray) -> list:
    """Colour for each drawn segment idx[i] -> idx[i+1]."""
    base = PATH_COLOR.get(ov.state, (1, 1, 1, 1))
    if ov.state not in HEIGHT_STATES or ov.height_until is None:
        return _mark_outside(ov, idx, [base] * (len(idx) - 1))
    start = ov.height_from or 0
    end = ov.height_until
    mids = np.array([(ov.path[a, 2] + ov.path[b, 2]) / 2 for a, b in zip(idx[:-1], idx[1:])])
    inside = np.array([a >= start and b <= end for a, b in zip(idx[:-1], idx[1:])])
    out = [PATH_COLOR["GENERATED"]] * (len(idx) - 1)      # vertical lift / descent: plain white
    if inside.any():
        cols = height_colors(mids[inside])
        for k, c in zip(np.flatnonzero(inside), cols):
            out[k] = tuple(c)
    return _mark_outside(ov, idx, out)


def outside_segments(ov: "Overlay", idx: np.ndarray) -> np.ndarray:
    """(len(idx)-1,) bool: the drawn segment idx[i] -> idx[i+1] covers a path segment outside the workspace map."""
    if ov.outside is None or len(idx) < 2:
        return np.zeros(max(len(idx) - 1, 0), bool)
    return np.array([bool(ov.outside[a:max(b, a + 1)].any()) for a, b in zip(idx[:-1], idx[1:])])


def _mark_outside(ov: "Overlay", idx: np.ndarray, colors: list) -> list:
    for k in np.flatnonzero(outside_segments(ov, idx)):
        colors[k] = OUTSIDE_COLOR
    return colors


def _geom(scn: mujoco.MjvScene, gtype, size, pos, rgba, mat=None) -> mujoco.MjvGeom | None:
    if scn.ngeom >= scn.maxgeom:
        return None
    g = scn.geoms[scn.ngeom]
    mujoco.mjv_initGeom(g, gtype, np.asarray(size, float), np.asarray(pos, float),
                        (np.eye(3) if mat is None else np.asarray(mat)).reshape(9), np.asarray(rgba, np.float32))
    g.category = mujoco.mjtCatBit.mjCAT_DECOR
    scn.ngeom += 1
    return g


def _segment(scn, a, b, width, rgba, gtype=mujoco.mjtGeom.mjGEOM_CAPSULE):
    g = _geom(scn, gtype, [0, 0, 0], [0, 0, 0], rgba)
    if g is not None:
        mujoco.mjv_connector(g, gtype, width, np.asarray(a, float), np.asarray(b, float))


def _slice_geom(scn, z0: float, z1: float, outline: np.ndarray, rgba) -> None:
    """One shape slice as a MuJoCo decor geom: a box along its smallest enclosing rectangle when the outline fills
    that rectangle (a box, a laptop), else a cylinder of the outline's area (a bottle, a cup, a ball's band)."""
    import cv2
    pts = np.asarray(outline, np.float32)
    if len(pts) < 3 or z1 <= z0:
        return
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    area = float(cv2.contourArea(pts))
    hz, zc = (z1 - z0) / 2, (z0 + z1) / 2
    if w * h > 0 and area / (w * h) > 0.88:
        c, s = np.cos(np.radians(ang)), np.sin(np.radians(ang))
        mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        _geom(scn, mujoco.mjtGeom.mjGEOM_BOX, [w / 2, h / 2, hz], [cx, cy, zc], rgba, mat)
    else:
        m = cv2.moments(pts)
        mx, my = (m["m10"] / m["m00"], m["m01"] / m["m00"]) if m["m00"] > 0 else (cx, cy)
        _geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [np.sqrt(area / np.pi), hz, 0.0], [mx, my, zc], rgba)


OBJECT_RGBA = {"target": (1.0, 0.55, 0.0, 0.35), "object": (1.0, 0.85, 0.1, 0.22), "flat": (0.6, 0.8, 1.0, 0.2),
               "failed": (1.0, 0.2, 0.2, 0.25), "unknown": (0.7, 0.7, 0.7, 0.2)}


def add_overlay(scn: mujoco.MjvScene, ov: Overlay, max_segments: int = 120) -> None:
    for lo, hi, _label, kind in ov.objects:       # camera objects: their conservative boxes
        _geom(scn, mujoco.mjtGeom.mjGEOM_BOX, (np.asarray(hi) - lo) / 2, (np.asarray(hi) + lo) / 2,
              OBJECT_RGBA.get(kind, OBJECT_RGBA["unknown"]))
    for lv in ov.live:                            # live objects: a fitted shape as one geom in its colour, else
        if lv.prim is not None:                       # the shape slices in the track colour
            kind, size, pos, R, rgba = lv.prim
            _geom(scn, PRIM_GEOM[kind], size, pos, rgba, R)
            continue
        if lv.mesh is not None:
            continue                                  # (meshes are drawn last: they take many geoms)
        rgb = (lv.bgr[2] / 255, lv.bgr[1] / 255, lv.bgr[0] / 255)
        if not lv.shape:                              # no shape (depth could not measure it): its column
            _geom(scn, mujoco.mjtGeom.mjGEOM_BOX, (np.asarray(lv.hi) - lv.lo) / 2, (np.asarray(lv.hi) + lv.lo) / 2,
                  (*rgb, 0.2))
        for z0, z1, outline, seen in lv.shape:
            _slice_geom(scn, z0, z1, outline, (*rgb, 0.35 if seen else 0.15))
    for g in ov.route_goals:
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], g, (0.1, 0.9, 0.9, 1))
    for floor, goal, rgba in ov.stations:       # demo stations: a disc on the marker and its target point above it
        _geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.025, 0.002, 0], floor + [0, 0, 0.002], rgba)
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], goal, rgba)
        _segment(scn, floor, goal, 0.0015, (*rgba[:3], 0.5))
    if ov.floor_point is not None:
        _geom(scn, mujoco.mjtGeom.mjGEOM_CYLINDER, [0.022, 0.002, 0], ov.floor_point + [0, 0, 0.002],
              (1.0, 0.1, 0.6, 1))
        _segment(scn, ov.floor_point, ov.approach, 0.002, (1.0, 0.1, 0.6, 0.5))   # marker -> approach guide
    if ov.approach is not None:
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.010, 0, 0], ov.approach, (0.1, 0.9, 0.9, 1))
    if ov.tcp_goal is not None:
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], ov.tcp_goal, (1.0, 0.9, 0.1, 1))
        if ov.goal_axis is not None:
            g = _geom(scn, mujoco.mjtGeom.mjGEOM_ARROW, [0, 0, 0], [0, 0, 0], (1.0, 0.9, 0.1, 1))
            if g is not None:
                mujoco.mjv_connector(g, mujoco.mjtGeom.mjGEOM_ARROW, 0.004, ov.tcp_goal,
                                     ov.tcp_goal + 0.04 * np.asarray(ov.goal_axis))
    if ov.reference is not None and len(ov.reference) > 1:
        idx = np.unique(np.linspace(0, len(ov.reference) - 1, min(len(ov.reference), max_segments // 2 + 1)).astype(int))
        for i0, i1 in zip(idx[:-1], idx[1:]):
            _segment(scn, ov.reference[i0], ov.reference[i1], 0.002, REFERENCE_COLOR)
    if ov.path is not None and len(ov.path) > 1:
        idx = np.linspace(0, len(ov.path) - 1, min(len(ov.path), max_segments + 1)).astype(int)
        if ov.height_until is not None:
            a0 = ov.height_from or 0
            idx = np.union1d(idx, [a0, ov.height_until])   # colour boundaries exactly at the waypoints
            if ov.state in HEIGHT_STATES:                # keep the true highest/lowest vertices as boundaries
                z = ov.path[a0:ov.height_until + 1, 2]
                idx = np.union1d(idx, [a0 + int(np.argmax(z)), a0 + int(np.argmin(z))])
        idx = np.unique(idx)
        for (i0, i1), rgba in zip(zip(idx[:-1], idx[1:]), segment_colors(ov, idx)):
            _segment(scn, ov.path[i0], ov.path[i1], 0.005, rgba)
    if ov.peak is not None:                      # highest point: small red ball with its height as a label
        g = _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.006, 0, 0], ov.peak, (1.0, 0.1, 0.1, 1))
        if g is not None:
            g.label = f"z = {ov.peak[2]:.3f} m"
    if ov.selected is not None:
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.011, 0, 0], ov.selected, SELECTED_COLOR)
    if ov.pointed is not None and ov.selected is None:
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.010, 0, 0], ov.pointed, POINTED_COLOR)
    for p, _kind in ov.failures:
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], p, (1.0, 0.0, 0.0, 0.8))
    if ov.tcp is not None:
        _geom(scn, mujoco.mjtGeom.mjGEOM_SPHERE, [0.008, 0, 0], ov.tcp, (1.0, 0.5, 0.0, 1))
    for lv in ov.live:                            # live meshes: one triangle geom per face, its texture colour
        if lv.mesh is not None and lv.prim is None:
            _mesh_geoms(scn, *lv.mesh[:3])


def _mesh_geoms(scn, V: np.ndarray, F: np.ndarray, rgb: np.ndarray, alpha: float = 0.95) -> None:
    """A triangle geom draws pos, pos + mat[:, 0] * size[0], pos + mat[:, 1] * size[1] (checked 2026-12-07 on
    MuJoCo 3.15: a non-orthogonal mat is taken as it is), so the two edges go into mat's columns."""
    if len(F) == 0:
        return
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e1, e2 = b - a, c - a
    n = np.cross(e1, e2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    for k in range(len(F)):
        if scn.ngeom >= scn.maxgeom:
            return
        mat = np.column_stack([e1[k], e2[k], n[k]])
        _geom(scn, mujoco.mjtGeom.mjGEOM_TRIANGLE, [1.0, 1.0, 0.0], a[k],
              (rgb[k, 0] / 255, rgb[k, 1] / 255, rgb[k, 2] / 255, alpha), mat)


def project(m: mujoco.MjModel, d: mujoco.MjData, cam: str, points, width: int, height: int) -> np.ndarray:
    """Pinhole projection of world points (N,3) into pixel (u right, v down) for a fixed camera.

    MuJoCo camera frame: x right, y up, looking along -z; vertical field of view fovy.
    """
    c = m.camera(cam).id
    pos, R = d.cam_xpos[c], d.cam_xmat[c].reshape(3, 3)
    f = 0.5 * height / np.tan(np.radians(m.cam_fovy[c]) / 2)
    pc = (np.atleast_2d(points) - pos) @ R          # world -> camera coordinates
    u = width / 2 + f * pc[:, 0] / -pc[:, 2]
    v = height / 2 - f * pc[:, 1] / -pc[:, 2]
    return np.column_stack([u, v])
