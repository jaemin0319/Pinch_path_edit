"""HOME in any state (2026-12-07 user: "홈자세로 돌아가는건 조건없이 언제든 돌아갈 수 있게 해줘"): H / the page's 홈으로 /
쿠옹이 "홈으로 가" stop a run, drop edits and checks, then the HOME path is validated and runs by itself if it passes."""
from types import SimpleNamespace

import numpy as np

from pinch_sim.model import load_config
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


def _home_err(s, d):
    return float(np.linalg.norm(s.kin.fk(d.qpos[s.idx.qpos]).p_m - s.ready_pose.p_m))


def _to_target(s, d):
    s.handle_key("S", d)
    s.handle_key("V", d)
    s.handle_key("Y", d)
    _run(s, d)
    assert s.state == "DONE" and _home_err(s, d) > 0.05


def test_at_home_nothing_moves(scene, cfg, data):
    s = _session(scene, cfg, data)
    st, path = s.state, s.path
    assert s.cmd_go_home(data) == (True, "AT_HOME")
    assert s.state == st and s.path is path


def test_home_while_editing_runs_without_s_v_y(scene, cfg, data):
    s = _session(scene, cfg, data)
    _to_target(s, data)
    assert s.cmd_edit_return(data)[0] and s.edit_mode         # editing the way back at the target ...
    k = s.path.waypoint_index[-1] // 2
    assert s.edit_begin(k, s.path.points_m[k])               # ... even in the middle of a drag
    s.handle_key("H", data)
    assert s.move_kind == "return_home" and s.auto_run is not None and s.state == "PASSED"
    _run(s, data)
    assert s.state == "DONE" and s.last_exec["kind"] == "return_home" and _home_err(s, data) < 0.003


def test_home_stops_a_run_first(scene, cfg, data):
    s = _session(scene, cfg, data)
    s.handle_key("S", data)
    s.handle_key("V", data)
    s.handle_key("Y", data)
    for _ in range(5000):                                    # under way to the target
        s.physics_step(data)
        if _home_err(s, data) > 0.03:
            break
    assert s.state == "EXECUTING" and _home_err(s, data) > 0.03
    assert s.cmd_go_home(data) == (True, "")
    assert s.last_run["status"] == "ABORTED" and s.move_kind == "return_home"
    assert s.cmd_go_home(data) == (True, "")                # asked again before it starts: a fresh HOME path
    _run(s, data)
    assert s.state == "DONE" and _home_err(s, data) < 0.003


def test_the_real_arm_stops_before_home(scene, cfg, data):
    """The real arm confirms a stop later: HOME follows once it is no longer running."""
    s = _session(scene, cfg, data)
    _to_target(s, data)
    stops = []
    s.real_arm = SimpleNamespace(gate=lambda: "", up=True, fresh=lambda: True)
    s.executor = SimpleNamespace(request_stop=stops.append)
    s.state, s.move_kind = "EXECUTING", "outbound"
    assert s.cmd_go_home(data, "r1") == (True, "STOPPING") and stops == ["HOME requested"]
    s._maybe_after_stop(data)
    assert s.state == "EXECUTING"                            # not confirmed yet: waits
    s.state, s.executor = "ABORTED", None                    # the arm confirmed the stop (_finish_execution)
    s._maybe_after_stop(data)
    assert s.move_kind == "return_home" and s.state == "PASSED" and s.auto_run.request_id == "r1"
    s.real_arm = SimpleNamespace(gate=lambda: "not armed", up=True, fresh=lambda: True)
    assert s.cmd_go_home(data) == (False, "ARM_NOT_ARMED")  # not armed: cannot move at all


def test_voice_home_needs_no_state_and_no_revision(scene, cfg, data):
    s = _session(scene, cfg, data)
    _to_target(s, data)
    assert s.cmd_edit_return(data)[0]
    disp = Dispatcher()
    r = disp.handle(s, data, {"v": 1, "type": "command", "command": "return_home", "request_id": "h1",
                              "expected_rev": s.rev - 5})       # decided on an older state: HOME anyway
    assert r["accepted"] and r["detail"] == "" and s.move_kind == "return_home"
    _run(s, data)
    assert s.state == "DONE" and _home_err(s, data) < 0.003
    r = disp.handle(s, data, {"v": 1, "type": "command", "command": "return_home", "request_id": "h2"})
    assert r["accepted"] and r["detail"] == "AT_HOME"


def test_home_is_one_straight_line_first(scene, cfg, data):
    """"홈포즈로 돌아가자 하면 다른곳 들르지말고 바로 홈으로 직선경로 만드는걸 우선으로"."""
    s = _session(scene, cfg, data)
    _to_target(s, data)
    start = s.kin.fk(data.qpos[s.idx.qpos]).p_m
    assert s.cmd_go_home(data) == (True, "")
    P = s.path.points_m
    assert s.path.meta["home"] == "straight" and s.path.waypoint_index == (0, len(P) - 1)
    line = s.ready_pose.p_m - start                              # every sample on the start -> HOME segment
    t = np.clip((P - start) @ line / (line @ line), 0.0, 1.0)
    assert np.max(np.linalg.norm(start + t[:, None] * line - P, axis=1)) < 1e-6
    _run(s, data)
    assert s.state == "DONE" and _home_err(s, data) < 0.003


def test_a_failed_straight_line_goes_up_and_over(scene, cfg, data, monkeypatch):
    """The straight HOME path fails its validation (here: a made-up collision): the up-and-over path is validated
    and run with the same booking, without a FAILED state in between."""
    import dataclasses
    import pinch_sim.session as session_mod
    real = session_mod.validate

    def validate(ctx, path, *rest):
        rep = real(ctx, path, *rest)
        if path.meta.get("home") == "straight":
            rep.checks = [dataclasses.replace(c, status="FAIL", message="test: blocked") if c.kind == "collision"
                          else c for c in rep.checks]
        return rep
    monkeypatch.setattr(session_mod, "validate", validate)
    s = _session(scene, cfg, data)
    _to_target(s, data)
    assert s.cmd_go_home(data, "r9") == (True, "")
    assert s.path.meta["home"] == "lift" and s.state == "PASSED" and s.auto_run.request_id == "r9"
    kinds = [e.kind for e in s.events]
    assert "home_fallback" in kinds and "auto_run_cancelled" not in kinds[kinds.index("home_fallback"):]
    assert not any(e.kind == "validation" and e.state == "FAILED" for e in s.events)
    _run(s, data)
    assert s.state == "DONE" and _home_err(s, data) < 0.003
