"""쿠옹이 "경로 다 지워줘" (2026-12-07 user: "경로 다 지우고 처음으로 돌아가는 기능도 추가해줘. 경로 다 지워줘 이러면 다
지워지게"): every path goes and the screen is as the simulator starts; the arm does not move."""
from types import SimpleNamespace

import numpy as np

from pinch_sim.model import load_config
from pinch_sim.overlay import build_overlay
from pinch_sim.session import Session
from pinch_sim.voice_gateway import Dispatcher

_T = load_config()["target"]
RM = round((_T["r_min_m"] + _T["r_max_m"]) / 2, 3)


def _session(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.cmd_fixed_target(RM, 10.0, data)
    return s


def _run(s, d, limit=20000):
    for _ in range(limit):
        s.watch(d)
        if s.state != "EXECUTING" and s.auto_run is None:
            return
        s.physics_step(d)


def _empty(s, d):
    ov = build_overlay(s, d)
    return (s.state == "HOLD" and s.path is None and s.target is None and s.goal is None and s.last_exec is None
            and s.outbound_exec is None and s.route is None and s.report is None and s.auto_run is None
            and not s.edit_mode and ov.path is None and ov.tcp_goal is None and not ov.route_goals)


def test_nothing_to_clear_at_start(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    assert s.cmd_clear_paths(data) == (True, "NOTHING") and _empty(s, data)


def test_everything_goes_after_a_run_and_an_edit(scene, cfg, data):
    s = _session(scene, cfg, data)
    s.handle_key("S", data)
    s.handle_key("V", data)
    s.handle_key("Y", data)
    _run(s, data)
    assert s.state == "DONE" and s.cmd_edit_return(data)[0]
    k = s.path.waypoint_index[-1] // 2
    assert s.edit_begin(k, s.path.points_m[k])                   # even in the middle of a drag
    s.route, s.route_state = {"ids": ["t1"], "labels": ["cup"], "goals_m": [[0.1, 0.2, 0.1]]}, "ready"
    from pinch_sim.scene_objects import SceneSnapshot
    s.objects = snap = SceneSnapshot([], "c0", 0.0)
    q = data.qpos[s.idx.qpos].copy()
    assert s.cmd_clear_paths(data) == (True, "") and _empty(s, data)
    assert s.objects is snap and s.route_state == "none"               # the camera objects stay
    assert s.events[-1].kind == "paths_cleared" and s.message.startswith("all paths cleared")
    for _ in range(200):
        s.physics_step(data)
    assert np.max(np.abs(data.qpos[s.idx.qpos] - q)) < 2e-3           # the arm stays where it is
    assert s.cmd_return_reverse(data)[0] is False                      # no path left to go back along
    assert s.cmd_new_target(data) and s.path is not None               # a new start works as before


def test_a_validation_with_its_auto_run_goes_too(scene, cfg, data):
    s = _session(scene, cfg, data)
    s.handle_key("S", data)
    assert s.cmd_validate(data, auto_run_request="r1") and s.state == "PASSED" and s.auto_run is not None
    assert s.cmd_clear_paths(data) == (True, "") and _empty(s, data)
    _run(s, data)
    assert s.state == "HOLD"                                            # the booked run did not start


def test_a_run_is_stopped_first(scene, cfg, data):
    s = _session(scene, cfg, data)
    s.handle_key("S", data)
    s.handle_key("V", data)
    s.handle_key("Y", data)
    for _ in range(1500):
        s.physics_step(data)
    assert s.state == "EXECUTING"
    assert s.cmd_clear_paths(data) == (True, "")
    assert s.last_run["status"] == "ABORTED" and _empty(s, data)


def test_the_real_arm_stops_before_the_paths_go(scene, cfg, data):
    s = _session(scene, cfg, data)
    stops = []
    s.real_arm = SimpleNamespace(gate=lambda: "", up=True, fresh=lambda: True)
    s.executor = SimpleNamespace(request_stop=stops.append)
    s.state = "EXECUTING"
    assert s.cmd_clear_paths(data) == (True, "STOPPING") and stops == ["paths cleared"]
    s._maybe_after_stop(data)
    assert s.path is not None                                           # not confirmed yet: waits
    s.state, s.executor = "ABORTED", None                               # the arm confirmed the stop
    s._maybe_after_stop(data)
    assert _empty(s, data)


def test_voice_clears_whatever_the_state_and_revision(scene, cfg, data):
    s = _session(scene, cfg, data)
    s.handle_key("S", data)
    r = Dispatcher().handle(s, data, {"v": 1, "type": "command", "command": "clear_paths", "request_id": "c1",
                                      "expected_rev": s.rev - 3})
    assert r["accepted"] and r["detail"] == "" and _empty(s, data)
    r = Dispatcher().handle(s, data, {"v": 1, "type": "command", "command": "clear_paths", "request_id": "c2"})
    assert r["accepted"] and r["detail"] == "NOTHING"
