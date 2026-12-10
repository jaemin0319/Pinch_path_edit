"""Live objects (--seg yoloe) without torch: a stand-in worker over the real socket protocol (fake_seg_worker.py),
the simulator's camera with true masks, an object moved between two frames."""
import dataclasses
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
import pytest

from pinch_sim import sim_scene as ss
from pinch_sim.frames import look_at_quat
from pinch_sim.live_objects import LiveFrame, LivePerception, LiveScanner, SegWorker, colour_name, live_snapshot
from pinch_sim.monitor import draw_overlay_2d
from pinch_sim.overlay import build_overlay
from pinch_sim.overlay import LiveDraw, add_overlay
from pinch_sim.scene_objects import (KnownGeometry, PerceptionConfig, PinholeDeprojector, _area, _normals,
                                     _smooth_inside, _smoothed_top_normals, shape_slices)
from pinch_sim.session import Session

FAKE = Path(__file__).with_name("fake_seg_worker.py")
CAM_POS = np.array([0.55, 0.75, 0.65])


def _xmat():
    x = np.zeros(9)
    mujoco.mju_quat2Mat(x, np.asarray(look_at_quat(CAM_POS, [0.05, 0.22, 0.0]), float))
    return x.reshape(3, 3)


def _frame(cfg, objs):
    w = ss.build_world(cfg, objs, CAM_POS, _xmat())
    cam = ss.Camera(w)
    depth = cam.depth_mm(np.random.default_rng(2))
    out = {"w": w, "rgb": cam.colour(), "depth": depth, "truth": cam.segmentation_truth(),
           "known": KnownGeometry(cfg, w.cam).mask(w.d.qpos[w.idx.qpos], depth)}
    cam.close()
    return out


@pytest.fixture(scope="module")
def scenes(cfg):
    empty = ss.build_world(cfg, [], CAM_POS, _xmat())
    objs = ss.random_objects(np.random.default_rng(11), 3, empty.cam, front_y=1.0, kinds=("box", "cup", "ball"))
    away = objs[0].xy - np.mean([o.xy for o in objs[1:]], axis=0)       # slide the first one away from the others
    step = 0.04 * away / np.linalg.norm(away)
    moved = [dataclasses.replace(objs[0], xy=objs[0].xy + step)] + objs[1:]
    return {"objs": objs, "step": step, "a": _frame(cfg, objs), "b": _frame(cfg, moved)}


def _seg(sc, objs):
    """What the worker would answer: track k+1, the object's kind as the name, the true mask."""
    return ([{"track": k + 1, "label": o.kind, "conf": 0.9, "box": [0, 0, 1, 1]} for k, o in enumerate(objs)],
            [sc["truth"][o.name] for o in objs])


def _snap(sc, objs):
    w = sc["w"]
    found, masks = _seg(sc, objs)
    return live_snapshot(sc["rgb"], sc["depth"], sc["known"], None, found, masks, w.cam, None, w.cam,
                         PerceptionConfig(), colour=False)


def test_the_crop_gives_the_same_smoothed_points_and_normals_as_the_whole_image(scenes):
    sc = scenes["a"]
    P, valid = PinholeDeprojector(sc["w"].cam).points(sc["depth"])
    cfg = PerceptionConfig()
    for o in scenes["objs"]:
        sel = sc["truth"][o.name] & valid & (np.nan_to_num(P[:, :, 2], nan=-1) > cfg.min_height_m)
        whole = _smooth_inside(P, sel, cfg.smooth_px)
        horiz = np.abs(_normals(whole)[:, :, 2]) >= np.cos(np.radians(cfg.top_normal_deg))
        spts, shoriz = _smoothed_top_normals(P, sel, cfg)
        assert np.allclose(spts, whole[sel], atol=1e-6, equal_nan=True)
        assert np.array_equal(shoriz, horiz[sel])
    empty = _smoothed_top_normals(P, np.zeros(valid.shape, bool), cfg)
    assert empty[0].shape == (0, 3) and empty[1].shape == (0,)


@pytest.mark.parametrize("bgr, name", [((30, 30, 220), "red"), ((40, 200, 40), "green"), ((220, 80, 30), "blue"),
                                       ((40, 220, 230), "yellow"), ((0, 140, 255), "orange"), ((235, 235, 235), "white"),
                                       ((25, 25, 25), "black"), ((128, 128, 128), "grey")])
def test_colour_words(bgr, name):
    img = np.zeros((60, 60, 3), np.uint8)
    img[10:50, 10:50] = bgr
    m = np.zeros((60, 60), bool)
    m[10:50, 10:50] = True
    assert colour_name(img, m) == name
    assert colour_name(img, np.zeros((60, 60), bool)) == ""


def test_a_track_keeps_its_most_frequent_colour_word(scenes):
    sc, o = scenes["a"], scenes["objs"][0]
    w, m = sc["w"], sc["truth"][o.name]
    found = [{"track": 7, "label": o.kind, "conf": 0.9, "box": [0, 0, 1, 1]}]
    votes, labels = {}, []
    for bgr in [(40, 220, 230)] * 3 + [(0, 140, 255)]:          # yellow three frames, then orange once
        rgb = sc["rgb"].copy()
        rgb[m] = bgr
        snap, _ = live_snapshot(rgb, sc["depth"], sc["known"], None, found, [m], w.cam, None, w.cam,
                                PerceptionConfig(), colour_votes=votes)
        labels.append(next(x.label for x in snap.objects if x.oid == "t7"))
    assert labels == [f"yellow {o.kind}"] * 4 and votes[7] == {"yellow": 3, "orange": 1}


def test_the_boxes_follow_a_moved_object_and_keep_their_ids(scenes):
    objs = scenes["objs"]
    a, _ = _snap(scenes["a"], objs)
    b, items = _snap(scenes["b"], objs)
    for snap in (a, b):
        assert sorted(o.oid for o in snap.objects if o.source == "gemini") == ["t1", "t2", "t3"]
        assert not [o for o in snap.objects if o.source == "depth"]
    by_a, by_b = {o.oid: o for o in a.objects}, {o.oid: o for o in b.objects}
    d = by_b["t1"].top_centre - by_a["t1"].top_centre
    assert np.linalg.norm(d[:2] - scenes["step"]) < 0.01 and abs(d[2]) < 0.004     # the moved one moved with it
    for oid in ("t2", "t3"):                                                        # the others stayed
        assert np.linalg.norm(by_b[oid].top_centre - by_a[oid].top_centre) < 0.004
    assert {i.oid for i in items} == {"t1", "t2", "t3"} and all(i.contours for i in items)
    assert [o.label for o in b.objects if o.oid == "t1"] == [objs[0].kind]


def test_the_worker_process_the_live_thread_and_a_scan(scenes, tmp_path, monkeypatch):
    sc, objs = scenes["b"], scenes["objs"]
    np.savez(tmp_path / "masks.npz", **{f"{k + 1}:{o.kind}": sc["truth"][o.name] for k, o in enumerate(objs)})
    monkeypatch.setenv("FAKE_SEG_MASKS", str(tmp_path / "masks.npz"))
    worker = SegWorker(sys.executable, model="fake", vocab=("box", "cup", "ball"), script=FAKE,
                       log_path=tmp_path / "worker.log", start_timeout_s=20)
    live = LivePerception(worker, sc["w"].cam, None, sc["w"].cam, PerceptionConfig(), calibration_hash="c0",
                          min_period_s=0.0)
    try:
        t_end = time.monotonic() + 20
        while not worker.ready and worker.state == "starting" and time.monotonic() < t_end:
            time.sleep(0.05)
        assert worker.ready, worker.error
        assert worker.info["device"] == "fake"
        scanner = LiveScanner(live, log_dir=tmp_path / "scans")
        assert scanner.poll() is None and scanner.request() and scanner.busy
        res = None
        while res is None and time.monotonic() < t_end:
            if live.due():
                assert live.submit(sc["rgb"], sc["depth"], np.zeros(6), sc["known"], None, time.monotonic())
            res = scanner.poll()
            time.sleep(0.01)
        assert res is not None and not res.error, res and res.error
        assert sorted(o.oid for o in res.snapshot.objects if o.source == "gemini") == ["t1", "t2", "t3"]
        assert res.snapshot.calibration_hash == "c0" and not scanner.busy
        folder = Path(res.folder)
        assert all((folder / f).exists() for f in ("rgb.png", "depth_mm.npy", "seg_raw.json", "scan.json"))
        f = live.latest()
        assert f.seq >= 1 and f.seg_ms > 0 and f.geo_ms > 0 and f.item("t2") is not None
    finally:
        live.close()
    assert worker.proc.wait(5) == 0                       # told to quit, it exited by itself


def test_a_worker_that_cannot_start_says_why(tmp_path, monkeypatch):
    missing = SegWorker(tmp_path / "no-python", script=FAKE)
    assert missing.state == "failed" and "setup_seg.sh" in missing.error
    monkeypatch.setenv("FAKE_SEG_FAIL", "1")
    w = SegWorker(sys.executable, script=FAKE, start_timeout_s=20)
    t_end = time.monotonic() + 20
    while w.state == "starting" and time.monotonic() < t_end:
        time.sleep(0.05)
    assert w.state == "failed" and "weights not found" in w.error
    w.close()


def test_the_live_boxes_are_drawn_and_hide_an_idle_scan(scenes, scene, cfg, data):
    sc, objs = scenes["a"], scenes["objs"]
    snap, items = _snap(sc, objs)
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.set_objects(snap)
    s.live_objects = LiveFrame(1, 0.0, 0.0, snap, items, 1.0, 1.0, sc["rgb"], sc["depth"], np.zeros(6))
    ov = build_overlay(s, data)
    assert s.state == "HOLD" and ov.objects == [] and len(ov.live) == 3          # idle: the live boxes only
    assert {tuple(e.bgr) for e in ov.live} == {i.colour_bgr for i in items}
    assert all(e.shape for e in ov.live) and not any(e.mesh for e in ov.live)     # shapes until a mesh
    img = np.zeros((sc["w"].cam.height, sc["w"].cam.width, 3), np.uint8)
    draw_overlay_2d(img, sc["w"].cam, ov)
    for it in items:
        assert np.all(img == it.colour_bgr, axis=-1).any() or \
            np.any(np.abs(img.astype(int) - it.colour_bgr).sum(axis=-1) < 30)
    s.live_objects = dataclasses.replace(s.live_objects, t_done=time.monotonic() - 5)
    stale = build_overlay(s, data)
    assert stale.live == [] and len(stale.objects) == 3                            # stopped: the scan again


def test_the_live_view_is_held_while_the_path_is_edited(scenes, scene, cfg, data):
    """2026-12-07 user: "경로수정과정에서는 세그멘테이션 인식 잠시 홀드해줄래? 손이 자꾸 걸려서 방해된다": while the path is
    edited the app hands no new frames over (live.hold) and the last live frame stays drawn however old it is."""
    from pinch_sim.webui import Alerts, ui_state
    sc, objs = scenes["a"], scenes["objs"]
    snap, items = _snap(sc, objs)
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.live_objects = LiveFrame(1, 0.0, 0.0, snap, items, 1.0, 1.0, sc["rgb"], sc["depth"], np.zeros(6),
                               t_done=time.monotonic() - 30)                  # the last frame, 30 s ago
    assert build_overlay(s, data).live == []                                   # not held: stale, not drawn
    s.live_hold = True
    assert len(build_overlay(s, data).live) == 3                               # held: still drawn
    st = ui_state(s, alerts=Alerts(lambda *a, **k: ""), chat=[], hint="", voice_connected=False, calib=None,
                  arm_badge="", tcp=None, frame_wh=(640, 480), enabled={})
    assert st["live_hold"] is True                                             # the page's 물체 인식 멈춤 chip
    from types import SimpleNamespace
    live = SimpleNamespace(due=lambda now=None: True, hold=True)
    assert not LivePerception.wants_frame(live)                                # held: no new frame ...
    assert LivePerception.wants_frame(live, scan_waiting=True)                 # ... but a scan gets a fresh one
    live.hold = False
    assert LivePerception.wants_frame(live)


def test_a_held_shape_is_drawn_where_its_object_was_last_seen(scenes, scene, cfg, data):
    """An object hidden now (not in the live frame) keeps its shape on screen, its name in grey."""
    from pinch_sim.object_shapes import Shape, TrackShape
    from pinch_sim.overlay import HELD_BGR
    sc, objs = scenes["a"], scenes["objs"]
    snap, items = _snap(sc, objs)
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.live_objects = LiveFrame(1, 0.0, 0.0, snap, items, 1.0, 1.0, sc["rgb"], sc["depth"], np.zeros(6))
    cup = Shape("cylinder", np.array([0.1, 0.2]), 0.0, (0.03, 0.08), rgb=(200, 30, 30))
    held = TrackShape(77, "red cup", cup, 0.0, cup.xy.copy(), held=True)

    class Tracker:                                   # ShapeTracker's drawing side
        C = np.array([0.5, 0.7, 0.6])

        def get(self, track):
            return None

        def hidden(self, shown):
            return [held] if 77 not in shown else []
    s.shape_tracker = Tracker()
    ov = build_overlay(s, data)
    drawn = [e for e in ov.live if e.mesh is not None]
    assert len(ov.live) == len(items) + 1 and len(drawn) == 1
    assert drawn[0].label == "red cup" and drawn[0].bgr == HELD_BGR and drawn[0].contours is None
    assert np.allclose(drawn[0].mesh[0], cup.V) and drawn[0].prim[0] == "cylinder"


def test_a_route_to_an_object_ends_2_cm_above_its_fitted_shape(scenes, scene, cfg, data, monkeypatch):
    """2026-12-07 user: "피팅된 도형 위 1cm위를 물체의 목표점으로 정의해줄래? 로봇한테 어떤 물체로 가줘 하면 거기로 갈 수
    있도록" (then "물체 2cm위를 목표위치로 수정할게": --object-standoff 0.02): a scan's object with a fitted shape has the
    shape's top middle as its top; one without keeps the depth top."""
    import threading
    from types import SimpleNamespace
    from pinch_sim.live_objects import shape_tops
    from pinch_sim.object_shapes import Shape, TrackShape
    from pinch_sim.scene_objects import goal_above
    sc, objs = scenes["a"], scenes["objs"]
    snap, items = _snap(sc, objs)
    frame = LiveFrame(3, 0.0, time.monotonic(), snap, items, 1.0, 1.0, sc["rgb"], sc["depth"], np.zeros(6))
    by = {o.oid: o for o in snap.objects}
    cup = Shape("cylinder", by["t2"].top_centre[:2] + [0.004, -0.003], 0.0, (0.03, 0.071))
    fitted = {2: TrackShape(2, by["t2"].label, cup, 0.0, cup.xy.copy())}

    class Tracker:
        def get(self, track):
            return fitted.get(track)
    out = shape_tops(snap, frame, Tracker())
    got = {o.oid: o for o in out.objects}
    assert np.allclose(got["t2"].top_centre, [cup.xy[0], cup.xy[1], 0.071])
    assert got["t2"].top_from == "shape cylinder d 6.0 h 7.1 cm" and got["t2"].status == "ok"
    assert got["t2"].summary()["top_from"].startswith("shape")
    for oid in ("t1", "t3"):                                       # no shape yet: the measured top
        assert got[oid].top_from == "depth" and np.array_equal(got[oid].top_centre, by[oid].top_centre)
    assert by["t2"].top_from == "depth" and out.version != snap.version      # the live frame's own snapshot kept
    assert shape_tops(snap, frame, None) is snap

    pc = PerceptionConfig(standoff_m=0.02)                          # the app's --object-standoff
    assert np.allclose(goal_above(got["t2"], pc), [cup.xy[0], cup.xy[1], 0.091])

    live = SimpleNamespace(worker=SimpleNamespace(model="fake", error=""), ready=True, error="", shapes=Tracker(),
                           latest=lambda: frame)
    scanner = LiveScanner(live)
    assert scanner.request()
    frame.t_submit = time.monotonic()
    res = scanner.poll()                                            # key F / voice find_objects
    assert res is not None and not res.error
    assert {o["id"]: o["top_from"] for o in res.summary["objects"]}["t2"].startswith("shape")

    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.object_pc = pc
    s.set_objects(res.snapshot)
    monkeypatch.setattr(threading, "Thread", lambda *a, **k: SimpleNamespace(start=lambda: None, is_alive=lambda: False))
    assert s.cmd_object_route(["t2"], data) == (True, "PLANNING")    # "컵으로 가줘" (the plan itself: not run here)
    assert np.allclose(s._route_request["goals"][0], [cup.xy[0], cup.xy[1], 0.091])
    assert s.objects_status()["objects"][[o["id"] for o in s.objects_status()["objects"]].index("t2")]["height_cm"] \
        == 7.1


def test_the_shape_follows_the_real_object_not_a_box(scenes):
    """Slices from the true masks of the simulated box, cup and ball: their outlines have the objects' own size and
    form (mirrored near half), the box stays a conservative box around them."""
    sc, objs = scenes["a"], scenes["objs"]
    snap, _ = _snap(sc, objs)
    by_kind = {o.kind: (o, next(x for x in snap.objects if x.label == o.kind)) for o in objs}
    for kind, (truth, ob) in by_kind.items():
        sl = ob.shape
        assert sl and all(seen for *_, seen in sl) and sl[0][0] == 0.0, kind
        assert abs(sl[-1][1] - truth.height) < 0.006, (kind, sl[-1][1], truth.height)     # up to its top
        lo, hi = ob.box_lo, ob.box_hi
        for _z0, _z1, outline, _ in sl:                                                  # inside the box
            assert np.all(outline >= lo[:2] - 1e-6) and np.all(outline <= hi[:2] + 1e-6), kind
    box, cup, ball = by_kind["box"], by_kind["cup"], by_kind["ball"]
    biggest = lambda ob: max(_area(o) for _, _, o, _ in ob.shape)               # noqa: E731
    hx, hy = box[0].size[:2]
    assert abs(biggest(box[1]) / (4 * hx * hy) - 1) < 0.3
    r = cup[0].size[0]
    assert abs(biggest(cup[1]) / (np.pi * r * r) - 1) < 0.3
    areas = [_area(o) for _, _, o, _ in ball[1].shape]
    assert len(areas) >= 2 and areas[-1] < 0.8 * max(areas)                     # round: narrower near the top


def test_shape_slices_of_a_cylinder_and_a_bottle_neck():
    rng = np.random.default_rng(0)
    def ring(r, z0, z1, n=600, c=(0.1, 0.2)):              # the camera's half (x >= centre) of a cylinder surface
        a = rng.uniform(-np.pi / 2, np.pi / 2, n)
        return np.column_stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a), rng.uniform(z0, z1, n)])
    pts = np.vstack([ring(0.035, 0.01, 0.16), ring(0.012, 0.16, 0.20, 200)])
    sl = shape_slices(pts, (0.1, 0.2), 0.20)
    assert [round(z1, 2) for _, z1, _, _ in sl][-1] == 0.20 and len(sl) <= 4
    body, neck = sl[0][2], sl[-1][2]
    assert abs(_area(body) / (np.pi * 0.035 ** 2) - 1) < 0.15          # the mirrored half makes the whole circle
    assert _area(neck) < 0.3 * _area(body)
    assert np.allclose(body.mean(axis=0), (0.1, 0.2), atol=0.003)
    assert shape_slices(pts[:5], (0.1, 0.2), 0.2) == [] and shape_slices(pts, (0.1, 0.2), 0.0) == []


def test_the_3d_view_gets_one_geom_per_slice(scenes):
    sc, objs = scenes["a"], scenes["objs"]
    snap, items = _snap(sc, objs)
    from pinch_sim.overlay import Overlay
    ov = Overlay(state="HOLD")
    for o in snap.objects:
        ov.live.append(LiveDraw(None, o.box_lo, o.box_hi, o.label, (0, 200, 255), o.shape))
    scn = mujoco.MjvScene(sc["w"].m, maxgeom=200)
    add_overlay(scn, ov)
    assert scn.ngeom == sum(len(o.shape) for o in snap.objects)
