"""Stages 2-4 without the network: Gemini output parsing, masks + depth -> 3-D objects (with the simulator's true
masks), whole-arm obstacle checks, validation bound to the scene, the detour planner, and the workspace-map revert
of an edit released outside the map."""
import base64
import json

import cv2
import mujoco
import numpy as np
import pytest

from pinch_sim import sim_scene as ss
from pinch_sim.detour import Planner
from pinch_sim.frames import DOWN, look_at_quat
from pinch_sim.gemini_seg import SegObject, parse
from pinch_sim.obstacles import EnvironmentChecker
from pinch_sim.scene_objects import PerceptionConfig, PinholeDeprojector, KnownGeometry, choose, extract, goal_above
from pinch_sim.session import Session
from pinch_sim.validation import Goal, validate

from test_workspace_map import grid_map


# ------------------------------------------------------------------------------------------ Gemini output
def _item(box, mask, label="red cup"):
    return {"box_2d": box, "mask": mask, "label": label}


def test_polygon_point_order_is_taken_from_the_box():
    box = [400, 100, 600, 200]                          # y0 x0 y1 x1 (0..1000)
    yx = [[400, 100], [400, 200], [600, 200], [600, 100]]  # [y, x], as gemini-3-flash-preview answered
    xy = [[100, 400], [200, 400], [200, 600], [100, 600]]
    for pts, fmt in ((yx, "polygon_yx"), (xy, "polygon_xy")):
        objs, dropped = parse(json.dumps([_item(box, pts)]), 1000, 1000)
        assert not dropped and objs[0].mask_format == fmt
        v, u = np.nonzero(objs[0].mask)
        assert 95 <= u.min() and u.max() <= 205 and 395 <= v.min() and v.max() <= 605


def test_png_mask_inside_the_box_and_fenced_json():
    m = np.zeros((50, 40), np.uint8)
    m[10:40, 5:35] = 255
    png = base64.b64encode(cv2.imencode(".png", m)[1].tobytes()).decode()
    text = "```json\n" + json.dumps({"boxes": [_item([100, 200, 600, 600], "data:image/png;base64," + png)]}) + "\n```"
    objs, dropped = parse(text, 200, 100)
    assert not dropped and objs[0].mask_format == "png"
    v, u = np.nonzero(objs[0].mask)
    assert 40 <= u.min() and u.max() < 120 and 10 <= v.min() and v.max() < 60


def test_flat_point_lists_and_box_only_items():
    box = [400, 100, 600, 200]
    flat = [400, 100, 400, 200, 600, 200, 600, 100]                       # [y, x, y, x, ...] (seen 2026-11-23)
    objs, dropped = parse(json.dumps([_item(box, flat), _item(box, list(box), "blue box")]), 1000, 1000)
    assert not dropped and [o.mask_format for o in objs] == ["polygon_yx", "box"]
    assert objs[1].mask[400:600, 100:200].all() and objs[1].area == 200 * 100    # the box, refined from depth later


def test_a_partial_outline_inside_its_box_is_kept_as_a_hint():
    box = [400, 100, 800, 200]                                   # the object; the outline covers its top part only
    top = [[400, 110], [400, 190], [480, 190], [480, 110]]
    objs, dropped = parse(json.dumps([_item(box, top)]), 1000, 1000)
    assert not dropped and objs[0].mask_format == "polygon_yx_partial"
    assert objs[0].mask[400:800, 100:200].all() and objs[0].hint[400:480, 110:190].all()
    assert not objs[0].hint[600, 150]


def test_a_partial_outline_picks_its_blob_in_the_box(sim):
    w, objs = sim["w"], sim["objs"]
    o = objs[0]
    v, u = np.nonzero(sim["truth"][o.name])
    box = np.zeros_like(sim["truth"][o.name])
    box[max(v.min() - 15, 0):v.max() + 15, max(u.min() - 15, 0):u.max() + 15] = True
    hint = sim["truth"][o.name] & (np.arange(box.shape[0])[:, None] < np.percentile(v, 30))   # its upper part
    seg = [SegObject(o.label(), (0, 0, 1, 1), box, "polygon_yx_partial", hint)]
    snap = extract(seg, sim["depth"], PinholeDeprojector(w.cam), sim["known"], PerceptionConfig())
    g = snap.objects[0]
    e = g.top_centre - o.top_centre
    assert g.source == "gemini" and np.hypot(e[0], e[1]) < 0.01 and abs(e[2]) < 0.004


@pytest.mark.parametrize("item, why", [
    (_item([0, 0, 10, 10], [5, 5, 9, 9]), "unknown form"),                       # 4 numbers that are not the box
    (_item([500, 500, 400, 600], [[500, 500], [400, 600], [450, 550]]), "box_2d"),
    (_item([100, 100, 200, 200], [[800, 800], [900, 800], [900, 900]]), "does not fit"),
    (_item([0, 0, 1000, 1000], [[0, 0], [0, 1000], [1000, 1000], [1000, 0]]), "covers"),
    (_item([100, 100, 200, 200], "not base64 png!!"), ""),
])
def test_bad_items_are_dropped_with_a_reason(item, why):
    objs, dropped = parse(json.dumps([item]), 640, 480)
    assert objs == [] and len(dropped) == 1 and why in dropped[0][1]


# ------------------------------------------------------------------------------------------ simulated scene
@pytest.fixture(scope="module")
def sim(cfg):
    pos = np.array([0.55, 0.75, 0.65])
    q = look_at_quat(pos, [0.05, 0.22, 0.0])
    xmat = np.zeros(9)
    mujoco.mju_quat2Mat(xmat, np.asarray(q, float))
    empty = ss.build_world(cfg, [], pos, xmat.reshape(3, 3))
    rng = np.random.default_rng(11)
    objs = ss.random_objects(rng, 3, empty.cam, front_y=1.0, kinds=("box", "cup", "ball"))
    w = ss.build_world(cfg, objs, pos, xmat.reshape(3, 3))
    cam = ss.Camera(w)
    depth = cam.depth_mm(np.random.default_rng(2))
    out = {"w": w, "objs": objs, "rgb": cam.colour(), "depth": depth, "truth": cam.segmentation_truth(),
           "known": KnownGeometry(cfg, w.cam).mask(w.d.qpos[w.idx.qpos], depth)}
    cam.close()
    return out


def test_depth_is_the_optical_z_of_the_calibrated_camera(sim):
    w = sim["w"]
    P, valid = PinholeDeprojector(w.cam).points(sim["depth"])
    desk = valid & ~np.any(np.stack(list(sim["truth"].values())), axis=0) & ~sim["known"] & \
        (np.abs(np.nan_to_num(P[:, :, 2], nan=9)) < 0.02)
    assert desk.sum() > 10000
    assert abs(float(np.median(P[desk][:, 2]))) < 0.002            # the desk comes out at z = 0


def test_true_masks_give_the_objects_within_a_centimetre_and_boxes_that_contain_them(sim):
    w, objs = sim["w"], sim["objs"]
    seg = [SegObject(o.label(), (0, 0, 1, 1), sim["truth"][o.name], "truth") for o in objs]
    snap = extract(seg, sim["depth"], PinholeDeprojector(w.cam), sim["known"], PerceptionConfig())
    assert [o.status for o in snap.objects if o.source == "gemini"] == ["ok"] * len(objs)
    for o, g in zip(snap.objects, objs):
        e = o.top_centre - g.top_centre
        assert np.hypot(e[0], e[1]) < 0.01 and abs(e[2]) < 0.004, (g.label(), e)
        lo, hi = g.aabb()
        assert np.all(o.box_lo <= lo) and np.all(o.box_hi >= hi), g.label()
    assert not [o for o in snap.objects if o.source == "depth"]     # robot and plate are not obstacles
    assert len(snap.version) == 16


def test_an_object_without_a_mask_stays_an_obstacle(sim):
    w, objs = sim["w"], sim["objs"]
    seg = [SegObject(o.label(), (0, 0, 1, 1), sim["truth"][o.name], "truth") for o in objs[1:]]
    snap = extract(seg, sim["depth"], PinholeDeprojector(w.cam), sim["known"], PerceptionConfig())
    unk = [o for o in snap.objects if o.source == "depth"]
    assert len(unk) == 1
    lo, hi = objs[0].aabb()
    assert np.all(unk[0].box_lo[:2] <= lo[:2] + 0.005) and np.all(unk[0].box_hi[:2] >= hi[:2] - 0.005)


def test_an_object_without_depth_becomes_a_tall_column(sim):
    w, objs = sim["w"], sim["objs"]
    depth = sim["depth"].copy()
    depth[sim["truth"][objs[0].name]] = 0                           # black / transparent: no depth at all
    seg = [SegObject(o.label(), (0, 0, 1, 1), sim["truth"][o.name], "truth") for o in objs]
    pc = PerceptionConfig()
    snap = extract(seg, depth, PinholeDeprojector(w.cam), sim["known"], pc)
    o = snap.objects[0]
    lo, hi = objs[0].aabb()
    assert o.status == "measure_failed" and o.box_hi[2] == pc.unknown_height_m
    assert np.all(o.box_lo[:2] <= lo[:2]) and np.all(o.box_hi[:2] >= hi[:2])
    with pytest.raises(ValueError, match="no measured top"):
        goal_above(o, pc)


def test_target_by_label_never_guesses():
    snap = type("S", (), {})()
    mk = lambda oid, label: type("O", (), {"oid": oid, "label": label, "source": "gemini"})()   # noqa: E731
    snap.objects = [mk("g0", "red cup"), mk("g1", "red ball"), mk("g2", "blue box")]
    assert choose(snap, ("blue",))[0].oid == "g2"
    assert choose(snap, ("red",)) == (None, "several_match")
    assert choose(snap, ("red", "ball"))[0].oid == "g1"
    assert choose(snap, ("green",)) == (None, "no_match")


# ------------------------------------------------------------------------------------------ whole arm vs obstacles
def _body_box(scene, q, body, half=0.02):
    """A small box around the middle of an arm body at joint values q (to put an obstacle under a link)."""
    m, idx, _ = scene
    d = mujoco.MjData(m)
    d.qpos[idx.qpos] = q
    mujoco.mj_forward(m, d)
    c = d.xipos[m.body(body).id]
    return ("trap", c - half, c + half)


def test_a_link_inside_an_obstacle_is_caught_by_name(scene, cfg, q_ready):
    env = EnvironmentChecker(cfg, [_body_box(scene, q_ready, "r_a__2__1")], clearance_m=0.01)
    r = env.check(q_ready)
    assert not r.ok() and r.body != "housing_1"
    far = EnvironmentChecker(cfg, [("far", [-0.40, -0.40, 0.0], [-0.35, -0.35, 0.10])], clearance_m=0.01)
    assert far.check(q_ready).ok()


@pytest.fixture
def blocked(scene, cfg, data):
    """A goal in front of the robot and a tall box on the straight line to it."""
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    start = s.kin.fk(s.q_ready)
    goal = np.array([0.0, 0.33, 0.10])
    mid = (start.p_m[:2] + goal[:2]) / 2
    # the tallest box on the midpoint that leaves the goal pose free but blocks the straight path (a tall one would
    # stand under the forearm at the goal: then there is no path at all, test_no_path_... covers that)
    for h in np.arange(0.30, 0.15, -0.02):
        env = EnvironmentChecker(cfg, [("blk", [mid[0] - 0.03, mid[1] - 0.03, 0.0], [mid[0] + 0.03, mid[1] + 0.03, h])],
                                 clearance_m=0.01, version="blk1")
        pl = Planner(cfg, s.kin, s.col, env)
        q_goal = s.kin.solve_ik(goal, DOWN, s.q_ready).q
        name, wps = next(pl.candidates(start, s.q_ready, goal))
        if env.check(q_goal).ok() and not pl.quick_check(pl._path(name, start, s.q_ready, wps), s.q_ready)["ok"]:
            return s, env, goal
    pytest.fail("no blocking box height found")


def test_validation_adds_environment_collision_and_binds_the_scene(blocked, ctx, data):
    s, env, goal = blocked
    planner = Planner(s.cfg, s.kin, s.col, env)
    start = s.kin.fk(s.q_ready)
    name, wps = next(planner.candidates(start, s.q_ready, goal))
    direct = planner._path(name, start, s.q_ready, wps)
    rep = validate(ctx, direct, data.qpos.copy(), data.qvel.copy(), data.time, Goal(goal, DOWN), env)
    kinds = [c.kind for c in rep.checks]
    assert "environment_collision" in kinds and rep.required[-1] == "environment_collision"
    c = rep.checks[kinds.index("environment_collision")]
    assert c.status == "FAIL" and not rep.execution_allowed and rep.summary().startswith("FAIL")
    assert rep.binding.scene_version == "blk1"
    plain = validate(ctx, direct, data.qpos.copy(), data.qvel.copy(), data.time, Goal(goal, DOWN))
    assert "environment_collision" not in [c.kind for c in plain.checks] and plain.summary().endswith("/12")


def test_the_planner_goes_around_and_the_result_passes(blocked, data):
    s, env, goal = blocked
    planner = Planner(s.cfg, s.kin, s.col, env)
    s.set_scene(env)
    ok, why = s.cmd_object_target(goal, data, planner, "test")
    assert ok, why
    plan = s.last_plan
    assert plan.chosen != "direct" and plan.candidates[0]["name"] == "direct" and not plan.candidates[0]["ok"]
    s.cmd_select()
    s.cmd_validate(data)
    assert s.state == "PASSED", s.report.blocking()
    assert s.report.summary() == "PASS 13/13" and s.report.binding.scene_version == "blk1"
    # a new scene drops the PASS: approval is refused until validated again
    s.set_scene(EnvironmentChecker(s.cfg, [], version="other"))
    assert s.report is None and s.state == "SELECTED"


def test_no_path_when_the_goal_is_inside_an_obstacle(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    env = EnvironmentChecker(cfg, [("wall", [-0.1, 0.25, 0.0], [0.1, 0.40, 0.20])], clearance_m=0.01)
    ok, why = s.cmd_object_target([0.0, 0.33, 0.15], data, Planner(cfg, s.kin, s.col, env), "inside")
    assert not ok and why == "NO_PATH" and s.state == "HOLD" and "goal pose" in s.last_plan.reason


# ------------------------------------------------------------------------------------------ edit released outside the map
@pytest.fixture
def editing(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.cmd_fixed_target(0.275, 10.0, data)
    s.workspace_map = grid_map(n=100, origin=(-0.5, -0.5, -0.1))
    return s


def _forbid_above(s, dz):
    w = s.workspace_map
    z_top = float(s.path.points_m[:, 2].max())
    w.cell_ok[:, :, int(np.floor((z_top + dz - w.origin[2]) / w.h)):] = False
    s._ws_cache = (None, None)
    return z_top


def test_a_drag_released_outside_the_map_is_reverted(editing, data):
    s = editing
    z_top = _forbid_above(s, 0.02)
    fp0, k = s.path.fingerprint, len(s.path.points_m) // 2
    p0 = s.path.points_m[k].copy()
    assert s.edit_begin(k, p0, free=True)
    s.edit_update(p0 + [0, 0, z_top - p0[2] + 0.06])
    s.update_workspace_notice()
    assert not s.workspace_check().inside                              # red while dragging
    assert [e.kind for e in s.events].count("workspace") == 1
    assert s.edit_end() is False                                       # released there: not kept
    assert s.path.fingerprint == fp0 and not s.edit.edited             # the path before this edit
    assert s.events[-1].kind == "workspace_revert" and s.state == "GENERATED"


def test_a_drag_released_inside_is_kept_and_a_later_outside_one_goes_back_to_it(editing, data):
    s = editing
    z_top = _forbid_above(s, 0.05)
    k = len(s.path.points_m) // 2
    p0 = s.path.points_m[k].copy()
    s.edit_begin(k, p0, free=True)
    s.edit_update(p0 + [0, 0, 0.02])
    assert s.edit_end() is True
    fp1 = s.path.fingerprint
    p1 = s.path.points_m[k].copy()
    s.edit_begin(k, p1, free=True)
    s.edit_update(p1 + [0, 0, z_top - p1[2] + 0.08])
    assert s.edit_end() is False and s.path.fingerprint == fp1          # back to after the first edit


def test_a_voice_nudge_that_leaves_the_map_changes_nothing(editing, data):
    s = editing
    s.screen_axes = {"up": np.array([0.0, 0.0, 1.0])}
    _forbid_above(s, 0.01)
    fp0 = s.path.fingerprint
    ok, code, moved = s.edit_nudge(len(s.path.points_m) // 2, "up", 0.08)
    assert (ok, code, moved) == (False, "OUTSIDE_WORKSPACE", 0.0) and s.path.fingerprint == fp0


def test_without_a_map_nothing_is_reverted(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.cmd_fixed_target(0.275, 10.0, data)
    k = len(s.path.points_m) // 2
    p0 = s.path.points_m[k].copy()
    s.edit_begin(k, p0, free=True)
    s.edit_update(p0 + [0, 0, 0.10])
    assert s.edit_end() is True


# ------------------------------------------------------------------------------------------ usage log (no network)
def test_a_429_is_logged_with_its_quota_and_retry(tmp_path, monkeypatch):
    import io
    import urllib.error

    from pinch_sim import gemini_seg as gs
    log = tmp_path / "usage.jsonl"
    monkeypatch.setenv("PINCH_KHU_GEMINI_LOG", str(log))
    body = json.dumps({"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
        {"@type": "type.googleapis.com/google.rpc.QuotaFailure", "violations": [
            {"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier", "quotaValue": "20",
             "quotaDimensions": {"model": "gemini-3-flash"}}]},
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "16228s"}]}}).encode()

    def refuse(req, timeout):
        assert "x-goog-api-key" in {k.lower() for k in req.headers}
        raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, io.BytesIO(body))
    monkeypatch.setattr(gs.urllib.request, "urlopen", refuse)
    res = gs.segment(np.zeros((8, 8, 3), np.uint8), key="test-key", retries=0)
    assert res.objects == [] and "limit 20" in res.error and "retry in 4.5 h" in res.error
    line = json.loads(log.read_text().splitlines()[-1])
    assert line["status"] == 429 and line["retry_s"] == 16228.0 and line["limit"] == "20"
    assert line["quota_id"].startswith("GenerateRequestsPerDay") and "test-key" not in log.read_text()


# ------------------------------------------------------------------------------------------ object routes (real-arm flow)
from pinch_sim.scene_objects import SceneObject, SceneSnapshot  # noqa: E402


def _obj(oid, label, xy, top, half=0.03):
    return SceneObject(oid, label, "gemini", "ok", 500, 0.9, np.array([xy[0], xy[1], top]),
                       np.array([xy[0] - half - 0.02, xy[1] - half - 0.02, 0.0]),
                       np.array([xy[0] + half + 0.02, xy[1] + half + 0.02, top + 0.01]), 900, "polygon_yx")


@pytest.fixture
def route_session(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.objects = SceneSnapshot([_obj("g0", "green bottle", (0.12, 0.24), 0.08), _obj("g1", "red cube", (-0.10, 0.27), 0.03),
                               _obj("g2", "yellow tape", (0.0, 0.33), 0.05)], "test", 0.0)
    s.objects_state = "ready"
    s.object_pc = PerceptionConfig(standoff_m=0.01)
    return s


def _plan(s, d, ids):
    ok, code = s.cmd_object_route(ids, d)
    assert ok and code == "PLANNING" and s.route_state == "planning"
    s._route_job.join(60)
    s.watch(d)                                                   # poll_route installs it
    return s


def test_a_route_stops_1cm_above_each_object_and_is_prevalidated(route_session, data):
    s = _plan(route_session, data, ["g0", "g1"])
    assert s.route_state == "ready" and s.state == "GENERATED" and s.edit_mode and s.prevalidate
    P, wp = s.path.points_m, s.path.waypoint_index
    stops = [P[k] for k in wp]
    for oid in ("g0", "g1"):
        o = next(x for x in s.objects.objects if x.oid == oid)
        assert min(np.linalg.norm(st - (o.top_centre + [0, 0, 0.01])) for st in stops) < 1e-3, oid
    assert np.linalg.norm(P[-1] - (s.objects.objects[1].top_centre + [0, 0, 0.01])) < 1e-6
    for _ in range(3):                                           # rests 0.4 s -> validated in the background
        s.watch(data)
        s._pv_since -= 1.0
    s.watch(data)
    assert s.state == "PASSED", s.report.blocking() if s.report else s.message
    assert s.report.summary() == "PASS 13/13" and s.edit_mode               # the pinch stays on
    env_c = next(c for c in s.report.checks if c.kind == "environment_collision")
    assert env_c.details["clearances_m"]["g0"] == 0.005 and env_c.details["clearance_m"] == 0.01
    from pinch_sim.voice_gateway import Dispatcher
    res = Dispatcher().handle(s, data, {"v": 1, "type": "command", "command": "use_current_path", "request_id": "go1",
                                        "expected_rev": s.rev, "auto_run": True})
    assert res["accepted"] and s.state == "EXECUTING"                        # "이대로 가자": no question, at once


def test_an_edit_during_prevalidation_drops_the_check_and_edits(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=True)
    s.objects = SceneSnapshot([_obj("g0", "green bottle", (0.12, 0.24), 0.08)], "test", 0.0)
    s.objects_state, s.object_pc = "ready", PerceptionConfig(standoff_m=0.01)
    _plan(s, data, ["g0"])
    s.cmd_select()
    s.cmd_validate(data)
    assert s.state == "VALIDATING"
    k = len(s.path.points_m) // 2
    assert s.edit_begin(k, s.path.points_m[k].copy(), free=True)            # a pinch: the check is dropped
    assert s.state == "GENERATED" and s.report is None and s.edit.dragging
    s.edit_cancel()
    s.close()


def test_route_refusals(route_session, data):
    s = route_session
    assert s.cmd_object_route(["nope"], data) == (False, "NO_SUCH_OBJECT")
    s.objects.objects[2].status = "flat"
    assert s.cmd_object_route(["g2"], data) == (False, "OBJECT_NOT_MEASURED")
    s.objects = None
    assert s.cmd_object_route(["g0"], data) == (False, "NO_OBJECTS")


def test_colour_masks_reach_the_depth_grid_through_the_registration(sim):
    """A pac_vision camera made from the simulated one (no RGB->depth offset): a mask moved onto the depth grid is
    the same object."""
    import sys
    from pinch_sim.model import ROOT
    from pinch_sim.pac_calib import PacVisionCamera
    from pinch_sim.canvas import world_to_cal
    from pinch_sim.real_objects import to_depth_grid
    sys.path.insert(0, str(ROOT.parent / "pac_vision" / "src"))
    from pac_vision.cam2base import Cam2Base, CameraModel as PacCam
    w = sim["w"]
    K = w.cam.K
    pcam = PacCam(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2], width=w.cam.width, height=w.cam.height,
                  z_offset_m=0.0, min_m=0.3, max_m=4.0, rgb_width=w.cam.width, rgb_height=w.cam.height, sx=1.0, sy=1.0,
                  dx_coef=(0.0, 0.0, 0.0, 0.0), dy_coef=(0.0, 0.0, 0.0, 0.0))
    b = np.asarray(world_to_cal(np.zeros(3)), float).reshape(3)
    A = np.column_stack([np.asarray(world_to_cal(e), float).reshape(3) - b for e in np.eye(3)])
    R_wc = w.cam.R_cw.T                                   # optical -> world
    R = A @ R_wc                                          # optical -> base
    t = A @ w.cam.center_world + b
    conv = Cam2Base(R, t, pcam)
    rgb_cam = PacVisionCamera(conv, w.cam.width, w.cam.height)
    P, valid = PinholeDeprojector(w.cam).points(sim["depth"])
    o = sim["objs"][0]
    truth = sim["truth"][o.name]
    moved = to_depth_grid([SegObject(o.label(), (0, 0, 1, 1), truth, "polygon_yx")], P, valid, rgb_cam, conv,
                          erode_px=0)[0]
    both = (moved.mask & truth).sum()
    assert both / max(truth[valid].sum(), 1) > 0.95 and (moved.mask & ~truth).sum() < 0.05 * truth.sum()
    assert moved.rgb_area == truth.sum() and moved.desk_xy is not None
