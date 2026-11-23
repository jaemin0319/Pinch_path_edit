"""Workspace map (stage 1): conservative point / segment queries, building on the real model, versioning, and the
editing preview (red segments + one notice) behind --workspace-map. Validation is not touched by the map."""
import dataclasses
import time

import cv2
import numpy as np
import pytest

from pinch_sim.camera_model import CameraModel
from pinch_sim.collision import CollisionChecker
from pinch_sim.frames import DOWN, angle_deg
from pinch_sim.kinematics import Kinematics
from pinch_sim.model import ready_q, with_overrides
from pinch_sim.monitor import draw_overlay_2d
from pinch_sim.overlay import OUTSIDE_COLOR, build_overlay, segment_colors
from pinch_sim.session import Session
from pinch_sim.ui import notice_text
from pinch_sim.voice_gateway import FORWARDED
from pinch_sim.workspace_map import (MapSpec, StaleMap, WorkspaceMap, build, load_for, map_digest, map_path,
                                     model_digest)


def grid_map(n=10, h=0.01, bad=(), origin=(0.0, 0.0, 0.0)) -> WorkspaceMap:
    """A synthetic map: n x n x n cells all inside except `bad` cell indices."""
    cell = np.ones((n, n, n), bool)
    for c in bad:
        cell[c] = False
    nodes = np.ones((n + 1,) * 3, bool)
    return WorkspaceMap(np.asarray(origin, float), h, nodes, cell, np.zeros((n + 1,) * 3 + (6,), np.float32), {},
                        "synthetic")


def at(*cells_units, h=0.01):
    """World point from coordinates in cell units."""
    return np.asarray(cells_units, float) * h


# ------------------------------------------------------------------------------------------ queries (synthetic)
def test_point_queries_are_conservative_at_faces_and_outside_the_grid():
    w = grid_map(bad=[(5, 5, 5)])
    assert w.points_inside([at(5.5, 5.5, 5.5)]).tolist() == [False]
    assert w.points_inside([at(4.5, 5.5, 5.5)]).tolist() == [True]
    assert w.points_inside([at(5.0, 5.5, 5.5)]).tolist() == [False]     # on the face shared with the bad cell
    assert w.points_inside([at(5.0, 5.0, 5.0)]).tolist() == [False]     # on its corner (8 cells touched)
    assert w.points_inside([at(4.0, 5.5, 5.5)]).tolist() == [True]      # a face between two good cells
    assert w.points_inside([at(-0.5, 5, 5), at(10.5, 5, 5), at(5, 5, 10.0)]).tolist() == [False, False, False]


def test_a_segment_through_a_thin_forbidden_wall_is_outside_although_both_ends_are_inside():
    wall = [(5, j, k) for j in range(10) for k in range(10)]           # one cell thick
    w = grid_map(bad=wall)
    P = np.array([at(4.5, 3.5, 3.5), at(6.5, 3.5, 3.5)])               # a single long segment
    assert w.points_inside(P).tolist() == [True, True]
    assert w.segments_inside(P).tolist() == [False]
    r = w.check_path(P)
    assert not r.inside and r.n_outside == 1 and r.first_outside == 0


def test_a_short_segment_clipping_a_bad_cell_corner_is_caught():
    # 2 mm long at h = 1 cm; it is inside cell (5, 5) only for a third of its length, between two plane crossings
    w = grid_map(bad=[(5, 5, 0)])
    clip = np.array([at(4.95, 5.90, 0.5), at(5.10, 6.05, 0.5)])        # (4,5) -> (5,5) -> (5,6)
    miss = np.array([at(4.90, 5.95, 0.5), at(5.05, 6.10, 0.5)])        # (4,5) -> (4,6) -> (5,6)
    assert w.points_inside(clip).all() and w.points_inside(miss).all()
    assert w.segments_inside(clip).tolist() == [False]
    assert w.segments_inside(miss).tolist() == [True]


def test_segments_along_a_good_region_are_inside_and_per_segment():
    w = grid_map(bad=[(8, 8, 8)])
    P = np.linspace(at(1, 1, 1), at(8.5, 8.5, 8.5), 60)
    seg = w.segments_inside(P)
    assert seg.shape == (59,) and seg[:40].all() and not seg[-1]
    assert w.check_path(P).first_outside == int(np.flatnonzero(~seg)[0])


def test_query_latency_for_a_long_path_is_far_below_the_100_ms_budget():
    w = grid_map(n=90, bad=[(40, 40, 40)])
    t = np.linspace(0, 1, 400)
    P = np.column_stack([0.05 + 0.6 * t, 0.3 + 0.2 * np.sin(6 * t), 0.1 + 0.2 * t])   # 400 points, ~0.8 m
    times = []
    for _ in range(40):
        t0 = time.perf_counter()
        w.check_path(P)
        times.append(time.perf_counter() - t0)
    assert np.percentile(times, 95) < 0.03


def test_save_load_round_trip_and_digest_mismatch(tmp_path):
    w = grid_map(bad=[(1, 2, 3)])
    w.meta = {"x": 1}
    p = w.save(tmp_path / "m.npz")
    back = WorkspaceMap.load(p, "synthetic")
    assert np.array_equal(back.cell_ok, w.cell_ok) and back.h == w.h and back.meta == {"x": 1}
    with pytest.raises(StaleMap):
        WorkspaceMap.load(p, "another digest")


# ------------------------------------------------------------------------------------------ the real model
SMALL = MapSpec(h_m=0.03, x_m=(-0.03, 0.24), y_m=(-0.03, 0.27), z_m=(0.0, 0.36))


@pytest.fixture(scope="module")
def small_map(scene, cfg):
    m, idx, _ = scene
    return build(m, idx, cfg, SMALL)


def test_built_nodes_hold_the_pose_with_the_margins(small_map, scene, cfg):
    m, idx, _ = scene
    w = small_map
    kin, col = Kinematics(m, idx, cfg["ik"]), CollisionChecker(m, idx)
    th = w.meta["thresholds"]
    ok = np.argwhere(w.node_ok)
    assert len(ok) > 50 and w.meta["cells_inside"] > 10
    for n in ok[np.linspace(0, len(ok) - 1, 25).astype(int)]:
        q = w.q[tuple(n)].astype(float)
        pose = kin.fk(q)
        assert np.linalg.norm(pose.p_m - (w.origin + w.h * n)) < 1e-4 + 1e-6      # float32 storage
        assert angle_deg(pose.tool_axis, DOWN) < 0.1 + 1e-3
        assert np.min(np.minimum(q - idx.lo, idx.hi - q)) >= th["joint_margin_rad"] - 1e-5
        assert kin.sigma_min(q) >= th["sigma_min"] - 1e-6
        c = col.check(q)
        assert not c.in_contact and c.floor_clearance_m >= th["floor_clearance_m"] - 1e-4


def test_nodes_below_the_tcp_floor_or_beyond_the_radius_are_never_inside(small_map, cfg):
    w = small_map
    z = w.origin[2] + w.h * np.arange(w.node_ok.shape[2])
    assert not w.node_ok[:, :, z < cfg["path"]["tcp_z_min_m"] - 1e-9].any()
    assert not w.points_inside([[0.10, 0.10, 0.01], [0.20, 0.45, 0.10]]).any()


def test_the_start_tcp_is_inside_and_cells_need_all_corners(small_map, scene, cfg):
    m, idx, _ = scene
    w = small_map
    p_ready = Kinematics(m, idx, cfg["ik"]).fk(ready_q(m)[idx.qpos]).p_m
    root = tuple(w.meta["root"])
    assert w.node_ok[root]
    c = np.argwhere(w.cell_ok)
    for i, j, k in c[:20]:
        assert w.node_ok[i:i + 2, j:j + 2, k:k + 2].all()
    assert np.linalg.norm(w.origin + w.h * np.asarray(root) - p_ready) <= w.h * np.sqrt(3) / 2 + 1e-9


def test_an_unreachable_start_is_refused(scene, cfg):
    m, idx, _ = scene
    with pytest.raises(RuntimeError, match="outside the grid"):       # the grid must hold the start TCP
        build(m, idx, cfg, dataclasses.replace(SMALL, x_m=(0.30, 0.36), y_m=(0.30, 0.36), z_m=(0.0, 0.06)))
    with pytest.raises(RuntimeError, match="start node"):             # ... and the start pose must pass
        build(m, idx, cfg, SMALL, start_q=ready_q(m)[idx.qpos] * 0.0)


def test_digest_follows_model_limits_config_spec_and_start(scene, cfg):
    m, idx, _ = scene
    q0 = ready_q(m)[idx.qpos]
    base = map_digest(m, idx, cfg, SMALL, q0)
    assert map_digest(m, idx, cfg, SMALL, q0) == base
    narrow = dataclasses.replace(idx, lo=idx.lo + 0.1, hi=idx.hi.copy())
    assert model_digest(m, narrow) != model_digest(m, idx)
    assert map_digest(m, narrow, cfg, SMALL, q0) != base
    stricter = with_overrides(cfg, validation={"floor_clearance_m": 0.02})
    assert map_digest(m, idx, stricter, SMALL, q0) != base
    assert map_digest(m, idx, cfg, dataclasses.replace(SMALL, h_m=0.02), q0) != base
    assert map_digest(m, idx, cfg, SMALL, q0 + 0.01) != base


def test_the_real_arm_profile_has_its_own_digest(scene, cfg):
    from pinch_sim.model import load_scene
    from pinch_sim.real_arm import RealArm, apply_profile
    m, idx, _ = scene
    rcfg = apply_profile(cfg, RealArm.load())
    rm, ridx, _ = load_scene(rcfg)
    assert model_digest(rm, ridx) != model_digest(m, idx)          # mirrored desk at load time, same XML file


def test_load_for_refuses_a_missing_or_stale_map(tmp_path, small_map, scene, cfg):
    m, idx, _ = scene
    with pytest.raises(FileNotFoundError, match="python -m pinch_sim.workspace_map"):
        load_for(m, idx, cfg, spec=SMALL, directory=tmp_path)
    small_map.save(map_path(small_map.digest, tmp_path))
    assert load_for(m, idx, cfg, spec=SMALL, directory=tmp_path).digest == small_map.digest
    stale = tmp_path / "stale"
    stricter = with_overrides(cfg, validation={"floor_clearance_m": 0.02})
    small_map.save(map_path(map_digest(m, idx, stricter, SMALL, ready_q(m)[idx.qpos]), stale))
    with pytest.raises(StaleMap):
        load_for(m, idx, stricter, spec=SMALL, directory=stale)


# ------------------------------------------------------------------------------------------ editing preview
@pytest.fixture
def session(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.cmd_fixed_target(0.275, 10.0, data)
    assert s.state == "GENERATED"
    return s


def _map_without(session, k: int) -> WorkspaceMap:
    """Everything inside except the cell under path point k (a grid that covers the whole path)."""
    w = grid_map(n=100, origin=(-0.5, -0.5, -0.1))
    c = tuple(np.floor((session.path.points_m[k] - w.origin) / w.h).astype(int))
    w.cell_ok[c] = False
    return w


def test_no_map_no_preview_no_events(session, data):
    n = len(session.events)
    assert session.workspace_check() is None
    session.update_workspace_notice()
    assert len(session.events) == n
    assert build_overlay(session, data).outside is None


def test_outside_segments_are_red_and_noticed_once(session, data):
    k = len(session.path.points_m) // 2
    session.workspace_map = _map_without(session, k)
    r = session.workspace_check()
    assert r is not None and not r.inside and 0 < r.n_outside <= 4
    for _ in range(5):
        session.update_workspace_notice()
    ev = [e for e in session.events if e.kind == "workspace"]
    assert len(ev) == 1 and ev[0].data["n_outside"] == r.n_outside
    assert "workspace" not in FORWARDED                            # the screen tells it; 쿠옹이 does not say it
    assert "닿을 수 없는" in notice_text(ev[0], session)
    ov = build_overlay(session, data)
    assert ov.outside is not None and ov.outside.sum() == r.n_outside
    cols = segment_colors(ov, np.arange(len(ov.path)))
    assert [i for i, c in enumerate(cols) if c == OUTSIDE_COLOR] == np.flatnonzero(ov.outside).tolist()


def test_back_inside_clears_and_leaving_again_notices_again(session, data):
    k = len(session.path.points_m) // 2
    session.workspace_map = _map_without(session, k)
    session.update_workspace_notice()
    session.workspace_map = grid_map(n=100, origin=(-0.5, -0.5, -0.1))     # e.g. the drag moved back inside
    session._ws_cache = (None, None)
    session.update_workspace_notice()
    assert build_overlay(session, data).outside is None
    session.workspace_map = _map_without(session, k)
    session._ws_cache = (None, None)
    session.update_workspace_notice()
    assert len([e for e in session.events if e.kind == "workspace"]) == 2


def test_a_drag_preview_is_checked_while_it_moves(session, data):
    session.workspace_map = grid_map(n=100, origin=(-0.5, -0.5, -0.1))
    w = session.workspace_map
    assert session.workspace_check().inside
    k = len(session.path.points_m) // 2
    p0 = session.path.points_m[k].copy()
    z_top = float(session.path.points_m[:, 2].max())
    w.cell_ok[:, :, int(np.floor((z_top + 0.02 - w.origin[2]) / w.h)):] = False   # nothing 2 cm above the path
    session._ws_cache = (None, None)
    assert session.workspace_check().inside
    assert session.edit_begin(k, p0)
    session.edit_update(p0 + [0, 0, z_top - p0[2] + 0.05])
    r = session.workspace_check()
    assert r is not None and not r.inside                                # the preview path, not the old one
    session.edit_cancel()


def test_passed_paths_are_not_coloured(session, data):
    session.workspace_map = _map_without(session, len(session.path.points_m) // 2)
    session.state = "PASSED"
    assert session.workspace_check() is None


def test_camera_image_shows_outside_segments_with_a_white_rim(session, data, scene, cfg):
    m, _, _ = scene
    session.workspace_map = _map_without(session, len(session.path.points_m) // 2)
    cam = CameraModel.from_mujoco(m, data, "side_cam", cfg["cameras"]["width_px"], cfg["cameras"]["height_px"])
    ov = build_overlay(session, data)
    img = np.zeros((cam.height, cam.width, 3), np.uint8)
    draw_overlay_2d(img, cam, ov, line_px=3)
    red = (img[:, :, 2] > 200) & (img[:, :, 1] < 60) & (img[:, :, 0] < 60)
    white = (img > 230).all(axis=2)
    k = int(np.flatnonzero(ov.outside)[0])
    u, v = (int(round(x)) for x in cam.project(ov.path[k:k + 2].mean(axis=0, keepdims=True))[0][0])
    patch = (slice(max(v - 8, 0), v + 9), slice(max(u - 8, 0), u + 9))
    assert red[patch].any() and white[patch].any()
    assert cv2.countNonZero(red.astype(np.uint8)) > 0
