"""Monitor (side_cam window): a camera frame with the path drawn as a 2-D graph.

Nothing of the planner is drawn into the 3-D scene that produces the frame. Every overlay item
(path, height colours, reference path, target marker, approach / goal points, peak label, drag
point, failure spots, TCP) is a world point projected with a calibrated `CameraModel` and drawn
with OpenCV, so the same code works on a real camera image given its calibration.

Frame sources:
  * SimFrameSource: MuJoCo render of a fixed sim camera (robot and floor only, no overlay)
  * VideoFrameSource: cv2.VideoCapture (device index or file); the camera model is rescaled to
    the actual frame size
"""
from __future__ import annotations

from dataclasses import replace

import cv2
import mujoco
import numpy as np

from .camera_model import CameraModel
from .overlay import OUTSIDE_COLOR, PATH_COLOR, REFERENCE_COLOR, Overlay, outside_segments, segment_colors

SHIFT = 4                       # sub-pixel drawing: coordinates * 2**SHIFT
_S = 1 << SHIFT


def _bgr(rgba) -> tuple:
    r, g, b = (np.clip(np.asarray(rgba[:3], float), 0, 1) * 255).astype(int)
    return int(b), int(g), int(r)


def _pt(uv) -> tuple:
    return int(round(uv[0] * _S)), int(round(uv[1] * _S))


class SimFrameSource:
    def __init__(self, m: mujoco.MjModel, renderer: mujoco.Renderer, camera: str):
        self.m, self.r, self.camera = m, renderer, camera

    def prepare(self, d: mujoco.MjData) -> None:
        """Copy the scene from d (call while d is not being stepped, e.g. under viewer.lock())."""
        self.r.update_scene(d, camera=self.camera)    # no user geoms: the path is NOT in the 3-D scene

    def frame(self) -> np.ndarray:
        return cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR)


class VideoFrameSource:
    def __init__(self, spec: str, rotate_180: bool = False):
        self.rotate_180 = rotate_180     # camera mounted upside down (pac_vision camera.rotate_180)
        self.cap = cv2.VideoCapture(int(spec) if str(spec).isdigit() else spec)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open video source {spec!r}")
        self.last = None

    def prepare(self, d) -> None:
        pass

    def frame(self) -> np.ndarray:
        ok, img = self.cap.read()
        if not ok and self.cap.get(cv2.CAP_PROP_FRAME_COUNT) > 0:      # file: loop
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, img = self.cap.read()
        if ok:
            self.last = np.ascontiguousarray(img[::-1, ::-1]) if self.rotate_180 else img
        if self.last is None:
            raise RuntimeError("no frame from video source")
        return self.last.copy()


def _polyline(img, cam: CameraModel, pts, colors, thickness: int, halo=None) -> None:
    """halo: dark rim under the line (thickness + 2) so white/green paths stay visible on the light desk."""
    uv, front = cam.project(pts)
    seg = [i for i in range(len(pts) - 1) if front[i] and front[i + 1]]
    if halo is not None:
        for i in seg:
            cv2.line(img, _pt(uv[i]), _pt(uv[i + 1]), halo, thickness + 2, cv2.LINE_AA, SHIFT)
    for i in seg:
        cv2.line(img, _pt(uv[i]), _pt(uv[i + 1]), colors[i], thickness, cv2.LINE_AA, SHIFT)


def _dot(img, cam, p, radius: int, bgr, outline=(0, 0, 0)) -> tuple | None:
    uv, front = cam.project(p)
    if not front[0]:
        return None
    c = _pt(uv[0])
    cv2.circle(img, c, radius * _S, bgr, -1, cv2.LINE_AA, SHIFT)
    cv2.circle(img, c, radius * _S, outline, 1, cv2.LINE_AA, SHIFT)
    return tuple(uv[0])


def _draw_meshes(img, cam: CameraModel, items: list, alpha: float = 0.85) -> None:
    """Live meshes on the image: the faces turned to the camera, far ones first (painter's order), each in its
    texture colour, lit from the camera; blended over the image."""
    layer = img.copy()
    drawn = np.zeros(img.shape[:2], np.uint8)
    for lv in items:
        V, F, rgb, C = lv.mesh
        uv, front = cam.project(V)
        if not front.all():
            continue
        a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(b - a, c - a)
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        mid = (a + b + c) / 3
        view = mid - np.asarray(C, float)
        dist = np.linalg.norm(view, axis=1)
        facing = np.einsum("ij,ij->i", n, view) < 0
        light = 0.45 + 0.55 * np.abs(np.einsum("ij,ij->i", n, view)) / np.maximum(dist, 1e-9)
        pix = np.round(uv * _S).astype(np.int32)
        for k in np.flatnonzero(facing)[np.argsort(-dist[facing])]:
            col = tuple(int(min(255, v * light[k])) for v in rgb[k][::-1])      # RGB -> BGR
            tri = pix[F[k]]
            cv2.fillConvexPoly(layer, tri, col, cv2.LINE_AA, SHIFT)
            cv2.fillConvexPoly(drawn, tri, 255, cv2.LINE_8, SHIFT)
    m = drawn > 0
    img[m] = (alpha * layer[m] + (1 - alpha) * img[m]).astype(np.uint8)


def _draw_shape(img, cam: CameraModel, shape: list, bgr) -> None:
    """Shape slices (scene_objects.shape_slices) on the image: each slice's silhouette (the hull of its bottom and
    top outlines, projected) and its top ring; the part depth does not see is drawn thin and darker."""
    for z0, z1, outline, seen in shape:
        o = np.asarray(outline, float)
        ring = np.vstack([np.column_stack([o, np.full(len(o), z0)]), np.column_stack([o, np.full(len(o), z1)])])
        uv, front = cam.project(ring)
        if not front.all():
            continue
        col = bgr if seen else tuple(int(v * 0.6) for v in bgr)
        sil = cv2.convexHull(np.round(uv * _S).astype(np.int32))
        cv2.polylines(img, [sil], True, col, 2 if seen else 1, cv2.LINE_AA, SHIFT)
        top = np.round(uv[len(o):] * _S).astype(np.int32)
        cv2.polylines(img, [top], True, col, 1, cv2.LINE_AA, SHIFT)


def draw_overlay_2d(img: np.ndarray, cam: CameraModel, ov: Overlay, line_px: int = 3,
                    minimal: bool = False) -> np.ndarray:
    """Draw the overlay in place on a BGR frame of size cam.width x cam.height.

    minimal (real camera image): only the path and what the user edits (reference path, picked / dragged
    point, highest point, failures); no target ring, approach / goal markers or the simulated TCP.
    """
    if minimal:
        ov = replace(ov, floor_point=None, approach=None, tcp_goal=None, goal_axis=None, tcp=None)
    obj_bgr = {"target": (0, 140, 255), "object": (0, 215, 255), "flat": (255, 200, 150), "failed": (60, 60, 255),
               "unknown": (170, 170, 170)}
    for lo, hi, label, kind in ov.objects:        # camera objects: wire boxes, names over the named ones
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        uv, front = cam.project(corners)
        if not front.all():
            continue
        col = obj_bgr.get(kind, obj_bgr["unknown"])
        for i in range(8):
            for j in range(i + 1, 8):
                if bin(i ^ j).count("1") == 1:
                    cv2.line(img, _pt(uv[i]), _pt(uv[j]), col, 1, cv2.LINE_AA, SHIFT)
        if label:
            top = cam.project(np.array([[(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, hi[2]]]))[0][0]
            org = (int(top[0]) - 30, int(top[1]) - 8)
            cv2.putText(img, label[:22], org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, label[:22], org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    if ov.live:                                   # live objects: masks see-through, then the mesh or the shape
        fill = img.copy()
        for lv in ov.live:
            if lv.contours:
                cv2.drawContours(fill, lv.contours, -1, lv.bgr, -1, cv2.LINE_AA)
        cv2.addWeighted(fill, 0.35, img, 0.65, 0, dst=img)
        meshes = [lv for lv in ov.live if lv.mesh is not None]
        if meshes:
            _draw_meshes(img, cam, meshes)
        for lv in ov.live:
            lo, hi = np.asarray(lv.lo, float), np.asarray(lv.hi, float)
            if lv.mesh is not None:
                pass
            elif lv.shape:
                _draw_shape(img, cam, lv.shape, lv.bgr)
            else:                                 # depth could not measure it: its column, as a wire box
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1])
                                    for z in (lo[2], hi[2])])
                uv, front = cam.project(corners)
                if not front.all():
                    continue
                for i in range(8):
                    for j in range(i + 1, 8):
                        if bin(i ^ j).count("1") == 1:
                            cv2.line(img, _pt(uv[i]), _pt(uv[j]), lv.bgr, 1, cv2.LINE_AA, SHIFT)
            if lv.label:
                if lv.mesh is not None:
                    V = lv.mesh[0]
                    top3 = np.r_[V[:, :2].mean(axis=0), V[:, 2].max()]
                elif lv.shape:
                    top3 = np.r_[lv.shape[-1][2].mean(axis=0), lv.shape[-1][1]]
                else:
                    top3 = np.r_[(lo[:2] + hi[:2]) / 2, hi[2]]
                top = cam.project(top3[None])[0][0]
                org = (int(top[0]) - 30, int(top[1]) - 8)
                cv2.putText(img, lv.label[:22], org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, lv.label[:22], org, cv2.FONT_HERSHEY_SIMPLEX, 0.45, lv.bgr, 1, cv2.LINE_AA)
    for k, g in enumerate(ov.route_goals):        # where the gripper tip stops above each object of the route
        c = _dot(img, cam, g, 6, (255, 255, 0))
        if c is not None:
            cv2.putText(img, str(k + 1), (int(c[0]) + 8, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3,
                        cv2.LINE_AA)
            cv2.putText(img, str(k + 1), (int(c[0]) + 8, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 0), 1, cv2.LINE_AA)
    if ov.floor_point is not None:                           # floor marker: projected circle on z = 0
        a = np.linspace(0, 2 * np.pi, 32)
        ring = ov.floor_point + 0.022 * np.column_stack([np.cos(a), np.sin(a), np.zeros_like(a)])
        uv, front = cam.project(ring)
        if front.all():
            cv2.fillPoly(img, [np.round(uv * _S).astype(np.int32)], (153, 26, 255), cv2.LINE_AA, SHIFT)
        if ov.approach is not None:
            _polyline(img, cam, np.vstack([ov.floor_point, ov.approach]), [(153, 26, 255)], 1)
    if ov.reference is not None and len(ov.reference) > 1:
        _polyline(img, cam, ov.reference, [_bgr(REFERENCE_COLOR)] * len(ov.reference), 1, halo=(60, 60, 60))
    if ov.path is not None and len(ov.path) > 1:
        idx = np.arange(len(ov.path))
        cols = [_bgr(c) for c in segment_colors(ov, idx)]
        _polyline(img, cam, ov.path, cols, line_px, halo=(35, 35, 35))
        bad = outside_segments(ov, idx)
        if bad.any():                           # outside the workspace map: red with a white rim (not "high")
            uv, front = cam.project(ov.path)
            seg = [i for i in np.flatnonzero(bad) if front[i] and front[i + 1]]
            for i in seg:
                cv2.line(img, _pt(uv[i]), _pt(uv[i + 1]), (255, 255, 255), line_px + 4, cv2.LINE_AA, SHIFT)
            for i in seg:
                cv2.line(img, _pt(uv[i]), _pt(uv[i + 1]), _bgr(OUTSIDE_COLOR), line_px + 1, cv2.LINE_AA, SHIFT)
    if ov.approach is not None:
        _dot(img, cam, ov.approach, 5, (230, 230, 25))
    if ov.tcp_goal is not None:
        _dot(img, cam, ov.tcp_goal, 6, (25, 230, 255))
        if ov.goal_axis is not None:
            uv, front = cam.project(np.vstack([ov.tcp_goal, ov.tcp_goal + 0.04 * np.asarray(ov.goal_axis)]))
            if front.all():
                cv2.arrowedLine(img, _pt(uv[0]), _pt(uv[1]), (25, 230, 255), 2, cv2.LINE_AA, SHIFT, 0.3)
    for p, _kind in ov.failures:
        _dot(img, cam, p, 9, (0, 0, 255))
    if ov.peak is not None:
        uv = _dot(img, cam, ov.peak, 5, (26, 26, 255), (255, 255, 255))
        if uv is not None:
            text, org = f"z = {ov.peak[2]:.3f} m", (int(uv[0]) + 8, int(uv[1]) - 8)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    if ov.selected is not None:
        _dot(img, cam, ov.selected, 6, (255, 255, 255))
    elif ov.pointed is not None:                 # clicked point for voice edits: yellow ring + dot
        uv = _dot(img, cam, ov.pointed, 4, (0, 215, 255))
        if uv is not None:
            cv2.circle(img, _pt(uv), 11 * _S, (0, 0, 0), 4, cv2.LINE_AA, SHIFT)
            cv2.circle(img, _pt(uv), 11 * _S, (0, 215, 255), 2, cv2.LINE_AA, SHIFT)
    if ov.tcp is not None:
        _dot(img, cam, ov.tcp, 4, (0, 128, 255))
    return img


__all__ = ["SimFrameSource", "VideoFrameSource", "draw_overlay_2d", "PATH_COLOR"]
