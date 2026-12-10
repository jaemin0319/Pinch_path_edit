"""Live objects as fitted shapes (object_shapes): the simulated desk (a box, a cup, a ball: true masks, depth with
noise) through live_snapshot into fit_shape and the ShapeTracker; the desk area limit (x <= 0.5 m); the depth of
the empty desk for an object taken away; drawing."""
import dataclasses

import mujoco
import numpy as np
import pytest

from pinch_sim import object_shapes
from pinch_sim import sim_scene as ss
from pinch_sim.frames import look_at_quat
from pinch_sim.live_objects import LiveFrame, live_snapshot
from pinch_sim.monitor import draw_overlay_2d
from pinch_sim.object_shapes import Shape, ShapeTracker, TrackShape, fit_shape, follow
from pinch_sim.overlay import HELD_BGR, add_overlay, build_overlay
from pinch_sim.scene_objects import KnownGeometry, PerceptionConfig, PinholeDeprojector, in_polygon
from pinch_sim.session import Session

CAM_POS = np.array([0.55, 0.75, 0.65])
KIND = {"box": "box", "cup": "cylinder", "ball": "ball"}


def _xmat():
    x = np.zeros(9)
    mujoco.mju_quat2Mat(x, np.asarray(look_at_quat(CAM_POS, [0.05, 0.22, 0.0]), float))
    return x.reshape(3, 3)


def _render(cfg, objs):
    w = ss.build_world(cfg, objs, CAM_POS, _xmat())
    cam = ss.Camera(w)
    depth = cam.depth_mm(np.random.default_rng(2))
    out = {"w": w, "rgb": cam.colour(), "depth": depth, "truth": cam.segmentation_truth(),
           "known": KnownGeometry(cfg, w.cam).mask(w.d.qpos[w.idx.qpos], depth)}
    cam.close()
    return out


@pytest.fixture(scope="module")
def desk(cfg):
    empty = ss.build_world(cfg, [], CAM_POS, _xmat())
    objs = ss.random_objects(np.random.default_rng(11), 3, empty.cam, front_y=1.0, kinds=("box", "cup", "ball"))
    away = objs[0].xy - np.mean([o.xy for o in objs[1:]], axis=0)       # slide the first one away from the others
    step = 0.04 * away / np.linalg.norm(away)
    moved = [dataclasses.replace(objs[0], xy=objs[0].xy + step)] + objs[1:]
    return {"objs": objs, "step": step, "a": _render(cfg, objs), "b": _render(cfg, moved), "empty": _render(cfg, [])}


def _frame(sc, objs, seq=1, pc=None, tracks=None, grid=False):
    """A live frame: track k+1 named by the object's kind (or `tracks`), the true masks."""
    w = sc["w"]
    tracks = tracks or [k + 1 for k in range(len(objs))]
    found = [{"track": t, "label": o.kind, "conf": 0.9, "box": [0, 0, 1, 1]} for t, o in zip(tracks, objs)]
    out: dict = {}
    snap, items = live_snapshot(sc["rgb"], sc["depth"], sc["known"], None, found, [sc["truth"][o.name] for o in objs],
                                w.cam, None, w.cam, pc or PerceptionConfig(), colour=False, grid_out=out)
    return LiveFrame(seq, 0.0, 0.0, snap, items, 1.0, 1.0, sc["rgb"], sc["depth"], np.zeros(6),
                     grid=(out["P"], out["valid"]) if grid else None)


def _no_objects(sc, seq, grid=None):
    return LiveFrame(seq, 0.0, 0.0, None, [], 1.0, 1.0, sc["rgb"], sc["depth"], np.zeros(6), grid=grid)


def _size_ok(fit: Shape, o) -> bool:
    s = o.size
    if o.kind == "box":
        got = sorted(2 * np.array(fit.size[:2]))
        want = sorted(2 * np.array(s[:2]))
        return np.allclose(got, want, atol=0.008) and abs(fit.size[2] - 2 * s[2]) < 0.008
    if o.kind == "cup":
        return abs(fit.size[0] - s[0]) < 0.005 and abs(fit.size[1] - 2 * s[1]) < 0.008
    return abs(fit.size[0] - s[0]) < 0.005


def _fitted(tr, frame, n=12):
    for _ in range(n):
        tr.update(frame)
        assert tr.wait_idle()


@pytest.fixture
def tracker(desk, monkeypatch):
    monkeypatch.setattr(object_shapes, "GONE_AFTER_S", 30.0)    # the test's own pauses are not "gone"
    monkeypatch.setattr(object_shapes, "GONE_CHECK_S", 0.0)
    cam = desk["a"]["w"].cam
    tr = ShapeTracker(cam.center_world, rgb_cam=cam, depth_cam=cam, track_period_s=0.0)
    yield tr
    tr.close()


def test_each_object_gets_the_shape_most_like_it(desk):
    """Without the name's help: the box a box, the cup a cylinder, the ball a ball, at its own size and place."""
    sc, objs = desk["a"], desk["objs"]
    f = _frame(sc, objs)
    cam = sc["w"].cam
    for o, it in zip(objs, sorted(f.items, key=lambda i: i.track)):
        fit = fit_shape(it.points, cam.center_world, mask=it.mask, cam=cam, label="")
        assert fit.kind == KIND[o.kind], (o.kind, fit.describe())
        assert _size_ok(fit, o), (o.kind, fit.describe(), o.size)
        assert np.linalg.norm(fit.xy - o.xy) < 0.008 and fit.iou > 0.85, (o.kind, fit.xy, o.xy, fit.iou)


def test_a_bottle_seen_only_in_the_middle_gets_its_full_size():
    """The real camera's points miss the edges and the top (2026-12-07: the SF3D meshes placed on them alone were
    0.34 to 0.63 of the mask): the surface's curve and the mask give the size back."""
    C = CAM_POS
    true = Shape("cylinder", np.array([0.1, 0.22]), 0.0, (0.035, 0.20))
    rng = np.random.default_rng(0)
    a = rng.uniform(0, 2 * np.pi, 4000)
    z = rng.uniform(0.01, 0.17, 4000)
    P = np.c_[0.1 + 0.035 * np.cos(a), 0.22 + 0.035 * np.sin(a), z]
    view = P - C
    side = np.cross(view.mean(axis=0), [0, 0, 1.0])
    side /= np.linalg.norm(side)
    keep = (np.einsum("ij,ij->i", P - np.r_[true.xy, 0] * [1, 1, 0], view) < 0) & \
        (np.abs((P - np.r_[true.xy, 0]) @ side) < 0.55 * 0.035)                     # the middle of the near side
    pts = P[keep] + rng.normal(0, 0.002, (keep.sum(), 3))
    from pinch_sim.camera_model import CameraModel
    f = (np.r_[true.xy, 0.1] - C) / np.linalg.norm(np.r_[true.xy, 0.1] - C)
    r = np.cross([0, 0, -1.0], f)
    r /= np.linalg.norm(r)
    R_cw = np.vstack([r, np.cross(f, r), f])
    cam = CameraModel(np.array([[570.0, 0, 320], [0, 570.0, 240], [0, 0, 1]]), np.zeros(5), 640, 480, R_cw,
                      -R_cw @ C, "test")
    import cv2
    uv, _ = cam.project(true.V)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(uv).astype(np.int32)), 1)
    fit = fit_shape(pts, C, mask=mask.astype(bool), cam=cam, label="green bottle")
    q = (pts - np.r_[true.xy, 0]) @ side
    assert np.ptp(np.percentile(q, [2, 98])) < 0.6 * 2 * 0.035         # the points span little of its width
    assert fit.kind == "cylinder" and abs(fit.size[0] - 0.035) < 0.003 and abs(fit.size[1] - 0.20) < 0.01, \
        fit.describe()


def test_follow_slides_and_turns_a_box():
    rng = np.random.default_rng(1)
    box = Shape("box", np.array([0.10, 0.22]), 0.3, (0.04, 0.025, 0.03))
    moved = box.moved([0.03, -0.02], np.radians(20))
    S = moved.V
    N = moved.N
    pts = S[np.einsum("ij,ij->i", N, S - CAM_POS) < 0]
    pts = np.repeat(pts, 4, axis=0) + rng.normal(0, 0.0015, (4 * len(pts), 3))
    got = follow(box, pts, shift=np.median(pts[:, :2], axis=0) - box.xy)
    assert np.linalg.norm(got.xy - moved.xy) < 0.004 and abs(got.yaw - moved.yaw) < np.radians(4)
    assert got.size == box.size and got.kind == "box"                    # only where it is changes


def test_a_new_object_is_fitted_once_and_then_only_followed(desk, tracker):
    objs = desk["objs"]
    fa = _frame(desk["a"], objs)
    tracker.update(fa)
    tracker.update(fa)
    assert tracker.wait_idle() and not tracker.shapes                    # not before it stood still for 3 frames
    _fitted(tracker, fa)
    assert set(tracker.shapes) == {1, 2, 3} and tracker.made == 3
    assert {tracker.get(k + 1).shape.kind for k in range(3)} == {KIND[o.kind] for o in objs}
    before = {k: tracker.get(k).shape for k in (1, 2, 3)}
    for seq in range(3):
        tracker.update(_frame(desk["b"], objs, seq=10 + seq))            # the first one slid 4 cm
    assert tracker.wait_idle() and tracker.made == 3                     # no second fit
    d = tracker.get(1).shape.xy - before[1].xy
    assert np.linalg.norm(d - desk["step"]) < 0.006, d
    assert tracker.get(1).shape.size == before[1].size                   # same size, same kind
    for k in (2, 3):
        assert np.linalg.norm(tracker.get(k).shape.xy - before[k].xy) < 0.003


def test_a_moving_object_is_not_fitted_until_it_stands_still(desk, tracker):
    objs = desk["objs"]
    fa, fb = _frame(desk["a"], objs), _frame(desk["b"], objs)
    for k in range(12):
        tracker.update(fa if k % 2 else fb)                               # carried back and forth
        assert tracker.wait_idle()
    assert 1 not in tracker.shapes and {2, 3} <= set(tracker.shapes)


def test_an_object_cut_by_the_image_edge_is_not_fitted(desk, tracker):
    objs = desk["objs"][:1]
    f = _frame(desk["a"], objs)
    it = f.items[0]
    m = it.mask.copy()
    ys, _ = np.nonzero(m)
    m[int(ys.mean()), 0:int(np.nonzero(m[int(ys.mean())])[0].min()) + 1] = True     # reaches the left edge
    _fitted(tracker, dataclasses.replace(f, items=[dataclasses.replace(it, mask=m)]))
    assert not tracker.shapes


def test_a_partly_hidden_object_stays_where_it_was(desk, tracker):
    objs = desk["objs"]
    _fitted(tracker, _frame(desk["a"], objs))
    before = tracker.get(1).shape.xy.copy()
    fb = _frame(desk["b"], objs, seq=20)
    it = next(i for i in fb.items if i.track == 1)
    half = it.mask.copy()
    half[:, int(np.nonzero(half)[1].mean()):] = False                    # a hand over its right half
    items = [dataclasses.replace(i, mask=half) if i.track == 1 else i for i in fb.items]
    tracker.update(dataclasses.replace(fb, items=items))
    assert tracker.get(1).held and np.allclose(tracker.get(1).shape.xy, before)
    tracker.update(fb)                                                    # whole again (and moved): followed
    assert not tracker.get(1).held and np.linalg.norm(tracker.get(1).shape.xy - before - desk["step"]) < 0.006


def test_an_unseen_object_is_held_until_its_spot_is_seen_empty(desk, tracker):
    objs = desk["objs"]
    _fitted(tracker, _frame(desk["a"], objs))
    sc = desk["a"]
    tracker.update(_no_objects(sc, 30))                                   # not detected, no depth: held
    assert len(tracker.hidden(set())) == 3 and all(tm.held for tm in tracker.hidden(set()))
    P, valid = PinholeDeprojector(desk["empty"]["w"].cam).points(desk["empty"]["depth"])
    C = sc["w"].cam.center_world
    ray = P - C
    hand = C + 0.2 * ray / np.maximum(np.linalg.norm(ray, axis=-1, keepdims=True), 1e-9)
    for k in range(3):                                                    # a hand in front of them: still held
        tracker.update(_no_objects(sc, 31 + k, grid=(hand, valid)))
    assert len(tracker.shapes) == 3
    tracker.update(_no_objects(sc, 40, grid=(P, valid)))
    assert len(tracker.shapes) == 3                                       # once is not enough
    tracker.update(_no_objects(sc, 41, grid=(P, valid)))
    assert not tracker.shapes                                             # the desk is seen through: taken away


def test_an_object_back_after_it_was_gone_is_fitted_again(desk, tracker):
    """2026-12-07 user: "화면에서 사라졌다가 다시 나타난 경우에도 새로보는 물체로 가정해"."""
    objs = desk["objs"]
    fa = _frame(desk["a"], objs)
    _fitted(tracker, fa)
    first = tracker.get(1)
    tracker._last_seen[1] -= 60.0                                         # gone from the screen for a minute
    tracker.update(fa)
    assert tracker.get(1) is None                                         # its old shape goes ...
    _fitted(tracker, fa)
    assert tracker.get(1) is not None and tracker.get(1) is not first and tracker.made == 4   # ... a new fit


def test_a_held_shape_where_a_new_object_is_fitted_goes(desk, tracker):
    objs = desk["objs"]
    _fitted(tracker, _frame(desk["a"], objs))
    assert tracker.made == 3
    again = _frame(desk["a"], objs, tracks=[9, 2, 3])                     # the first one found under a new track
    _fitted(tracker, again)
    assert tracker.get(9) is not None and tracker.get(1) is None and tracker.made == 4


def test_beyond_the_desk_area_nothing_is_seen(desk):
    """2026-12-07 user: "x=50cm이후꺼는 인식 못하게": an object mostly beyond the area's edge is left out; one mostly
    inside keeps only its points inside (the fit never sees the rest)."""
    objs = desk["objs"]
    cup = next(o for o in objs if o.kind == "cup")
    others = [o for o in objs if o is not cup]
    away = cup.xy - np.mean([o.xy for o in others], axis=0)
    away /= np.linalg.norm(away)
    across = np.array([-away[1], away[0]])

    def area_up_to(edge):                    # everything on the others' side of a line through the cup
        q = cup.xy + edge * away
        return tuple(map(tuple, [q + 3 * across, q - 3 * across, q - 3 * across - 3 * away, q + 3 * across - 3 * away]))
    r = cup.size[0]
    mostly_out = _frame(desk["a"], objs, pc=PerceptionConfig(desk_polygon=area_up_to(-0.5 * r)))
    assert "t2" not in {o.oid for o in mostly_out.snapshot.objects if o.source == "gemini"}
    assert ("cup", "off the desk") in mostly_out.snapshot.dropped
    assert {i.track for i in mostly_out.items} == {1, 3}
    poly = area_up_to(0.5 * r)
    mostly_in = _frame(desk["a"], objs, pc=PerceptionConfig(desk_polygon=poly))
    it = next(i for i in mostly_in.items if i.track == 2)
    assert len(it.points) > 100 and in_polygon(it.points[:, :2], poly).all()


def test_shapes_are_drawn_on_the_image_and_as_one_geom_each(desk, tracker, scene, cfg, data):
    objs = desk["objs"]
    fa = _frame(desk["a"], objs)
    _fitted(tracker, fa)
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.live_objects = dataclasses.replace(fa, t_done=__import__("time").monotonic())
    s.shape_tracker = tracker
    ov = build_overlay(s, data)
    assert len(ov.live) == 3 and all(e.prim is not None and e.mesh is not None for e in ov.live)
    bare = mujoco.MjvScene(m, maxgeom=500)
    add_overlay(bare, dataclasses.replace(ov, live=[]))                   # the rest (the TCP)
    scn = mujoco.MjvScene(m, maxgeom=500)
    add_overlay(scn, ov)
    assert scn.ngeom == bare.ngeom + 3                                    # one geom per shape, no slices
    kinds = sorted(int(scn.geoms[i].type) for i in range(3))
    assert kinds == sorted(int(g) for g in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER,
                                            mujoco.mjtGeom.mjGEOM_SPHERE))
    cam = desk["a"]["w"].cam
    img = np.zeros((cam.height, cam.width, 3), np.uint8)
    draw_overlay_2d(img, cam, ov)
    for it in fa.items:                                                   # each object's area is painted
        assert (img[it.mask].sum(axis=1) > 0).mean() > 0.8
    tracker.update(_no_objects(desk["a"], 50))                            # hidden now: drawn grey-named
    s.live_objects = dataclasses.replace(fa, items=[], t_done=__import__("time").monotonic())
    held = [e for e in build_overlay(s, data).live if e.bgr == HELD_BGR]
    assert len(held) == 3 and all(e.prim is not None for e in held)


def test_a_track_shape_keeps_its_label_kind_and_size_when_it_follows():
    sh = Shape("lying", np.array([0.0, 0.3]), 0.4, (0.006, 0.07))
    tm = TrackShape(5, "black pen", sh, 0.0, sh.xy.copy())
    g = sh.geom()
    assert g[0] == "cylinder" and np.allclose(g[3][:, 2], [np.cos(0.4), np.sin(0.4), 0])   # its axis lies flat
    assert abs(sh.height - 0.012) < 1e-9 and abs(sh.V[:, 2].min()) < 1e-9 and tm.label == "black pen"
    assert np.allclose(sh.sdf(np.array([[0.0, 0.3, 0.012], [0.0, 0.3, 0.006]])), [0.0, -0.006], atol=1e-9)
