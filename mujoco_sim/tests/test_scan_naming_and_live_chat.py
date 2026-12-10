"""2026-11-23: a scan whose Gemini call hung (every object came back unnamed, "물체를 찾지 못했어요") and the user's
words in the chat while they speak (one bubble rewritten in place)."""
import json
from types import SimpleNamespace

import pinch_sim.gemini_seg as gs
from pinch_sim.scene_objects import SceneObject, SceneSnapshot
from pinch_sim.session import Session
from pinch_sim.ui import notice_text
from pinch_sim.voice_gateway import VoiceGateway
from pinch_sim.webui import TOAST_TITLE, WARN_KINDS

import numpy as np


def test_a_timed_out_request_is_tried_again(monkeypatch):
    answer = json.dumps([{"box_2d": [400, 100, 600, 200], "label": "red cube",
                          "mask": [[400, 100], [400, 200], [600, 200], [600, 100]]}])
    calls = []

    def request(img, **kw):
        calls.append(kw["timeout_s"])
        if len(calls) == 1:
            raise RuntimeError("Gemini request failed: The read operation timed out")
        return answer, 1.0
    monkeypatch.setattr(gs, "request", request)
    monkeypatch.setattr(gs.time, "sleep", lambda s: None)
    res = gs.segment(np.zeros((480, 640, 3), np.uint8))
    assert res.error == "" and [o.label for o in res.objects] == ["red cube"]
    assert calls == [30.0, 30.0]                     # 30 s a try (answers take 4-12 s), not one 90 s wait


def test_a_used_up_daily_quota_is_not_tried_again(monkeypatch):
    calls = []

    def request(img, **kw):
        calls.append(1)
        raise RuntimeError("Gemini HTTP 429 [quota GenerateRequestsPerDayPerProjectPerModel-FreeTier limit 20]")
    monkeypatch.setattr(gs, "request", request)
    res = gs.segment(np.zeros((48, 64, 3), np.uint8))
    assert len(calls) == 1 and "429" in res.error


def test_a_scan_without_names_is_said_on_screen(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    unk = SceneObject("u3", "unknown", "depth", "ok", 300, 1.0, np.array([0.1, -0.2, 0.05]),
                      np.array([0.08, -0.22, 0.0]), np.array([0.12, -0.18, 0.06]))
    s.set_objects(SceneSnapshot([unk], "t", 0.0), "Gemini request failed: The read operation timed out")
    ev = [e for e in s.events if e.kind == "objects_unnamed"][-1]
    assert ev.data["unknown"] == 1 and not ev.data["quota"]
    assert s.objects_status()["error"]                       # the voice side reads it (names_failed)
    assert "다시 찾아" in notice_text(ev, s) and "objects_unnamed" in TOAST_TITLE and "objects_unnamed" in WARN_KINDS
    s.set_objects(SceneSnapshot([unk], "t", 0.0), "")
    assert [e.kind for e in s.events].count("objects_unnamed") == 1   # a named scan says nothing more


def test_the_users_bubble_is_rewritten_while_they_speak(tmp_path):
    gw = VoiceGateway(str(tmp_path / "voice.sock"))
    gw._chat_keyed("u1", "user", "테이프에서", True, 10.0)
    gw._chat_keyed("u1", "user", "테이프에서 빨간 큐브로", True, 10.4)
    assert list(gw.chat) == [(10.0, "user", "테이프에서 빨간 큐브로")] and gw.chat_partial == {10.0}
    gw.chat.append((11.0, "kuong", "경로를 만들었어요."))
    gw._chat_keyed("u1", "user", "테이프에서 빨간 큐브로 가 줘", False, 11.5)   # finished: same place, same id
    assert list(gw.chat)[0] == (10.0, "user", "테이프에서 빨간 큐브로 가 줘") and gw.chat_partial == set()
    gw._chat_keyed("u2", "user", "이대로 가자", False, 12.0)
    assert [b[2] for b in gw.chat] == ["테이프에서 빨간 큐브로 가 줘", "경로를 만들었어요.", "이대로 가자"]


def test_a_hung_request_is_tried_only_once_more(monkeypatch):
    calls = []

    def request(img, **kw):
        calls.append(1)
        raise RuntimeError("Gemini request failed: The read operation timed out")
    monkeypatch.setattr(gs, "request", request)
    monkeypatch.setattr(gs.time, "sleep", lambda s: None)
    res = gs.segment(np.zeros((48, 64, 3), np.uint8))
    assert len(calls) == 2 and "timed out" in res.error      # a hung request still counts against 20 a day


def _o(oid, label, source, top):
    top = np.asarray(top, float)
    return SceneObject(oid, label, source, "ok", 300, 1.0, top, top - [0.03, 0.03, top[2]], top + [0.03, 0.03, 0.01],
                       900 if source == "gemini" else 0, "polygon_yx" if source == "gemini" else "")


def test_names_of_the_last_good_scan_go_to_objects_standing_in_the_same_place(tmp_path):
    from pinch_sim.real_objects import carry_names, load_named_memory, named_memory
    good = SceneSnapshot([_o("g0", "green bottle", "gemini", [0.038, -0.247, 0.169]),
                          _o("g1", "yellow tape", "gemini", [-0.102, -0.251, 0.046]),
                          _o("g2", "red cube", "gemini", [0.181, -0.234, 0.024])], "c", 0.0)
    now = SceneSnapshot([_o("u7", "unknown", "depth", [-0.097, -0.258, 0.043]),     # the tape, 0.8 cm away
                         _o("u10", "unknown", "depth", [0.046, -0.252, 0.163]),     # the bottle
                         _o("u14", "unknown", "depth", [0.30, -0.10, 0.025]),       # the cube was moved 15 cm
                         _o("u15", "unknown", "depth", [0.18, -0.23, 0.30])], "c", 0.0)   # tall: not the cube
    moved = carry_names(now, named_memory(good))
    assert sorted(moved) == [("u10", "p10", "green bottle"), ("u7", "p7", "yellow tape")]
    by = {o.oid: o for o in now.objects}
    assert by["p7"].source == "gemini" and by["p7"].mask_format == "previous_scan"
    assert by["u14"].label == "unknown" and by["u15"].label == "unknown"
    # from the logs of an earlier run: the newest scan Gemini answered, not older than the calibration
    for name, err, objs in (("20261123_172959", "", [o.summary() for o in good.objects]),
                            ("20261123_180533", "Gemini request failed", [o.summary() for o in now.objects])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "scan.json").write_text(json.dumps({"gemini": {"error": err}, "error": err,
                                                               "objects": objs}), encoding="utf-8")
    mem, src = load_named_memory(tmp_path)
    assert [m[0] for m in mem] == ["green bottle", "yellow tape", "red cube"] and src.endswith("20261123_172959")
    assert load_named_memory(tmp_path, not_before=9e18) == ([], "")          # all older than the calibration


def test_a_stop_beside_a_tall_neighbour_is_raised_and_the_blocker_named():
    """1 cm above the red cube the forearm came within ~1 cm of the bottle next to it (2026-11-23); higher it clears."""
    from pinch_sim.detour import lift_goal
    from pinch_sim.obstacles import EnvResult

    class Kin:
        def solve_ik(self, g, axis, q0):
            return SimpleNamespace(pos_err_m=0.0, q=np.asarray(g, float))       # "q" = the goal, for the fake env

    class Env:
        def __init__(self, clear_from_z):
            self.z = clear_from_z

        def check(self, q):
            ok = q[2] >= self.z - 1e-9
            return EnvResult(False, 0.02 if ok else -0.004, slack_m=0.004 if ok else -0.014, slack_obstacle="g12")
    goal = np.array([0.18, -0.23, 0.037])
    for clear_from, extra, blocker in ((0.0, 0.0, ""), (0.067, 0.03, "g12"), (0.2, 0.0, "g12")):
        planner = SimpleNamespace(kin=Kin(), env=Env(clear_from), ik_tol=(1e-3,), dc=SimpleNamespace(plan_margin_m=0.003))
        g, ex, b = lift_goal(planner, np.zeros(6), goal)
        assert abs(ex - extra) < 1e-9 and b == blocker
        assert np.allclose(g, goal + [0, 0, extra])                  # never higher than 4 cm more: then not moved


def test_names_follow_objects_moved_a_little_when_their_heights_tell_them_apart():
    from pinch_sim.real_objects import carry_names
    mem = [("green bottle", np.array([0.046, -0.252, 0.163])), ("yellow tape", np.array([-0.097, -0.258, 0.043])),
           ("red cube", np.array([0.179, -0.227, 0.026])), ("grey bowl", np.array([-0.569, -0.172, 0.057]))]
    now = SceneSnapshot([_o("u2", "unknown", "depth", [-0.569, -0.172, 0.057]),     # the bowl did not move
                         _o("u6", "unknown", "depth", [-0.117, -0.301, 0.042]),     # tape, bottle, cube slid 5-6 cm
                         _o("u11", "unknown", "depth", [0.047, -0.309, 0.165]),
                         _o("u15", "unknown", "depth", [0.200, -0.296, 0.024])], "c", 0.0)
    got = dict((new, label) for _, new, label in carry_names(now, mem))
    assert got == {"p2": "grey bowl", "p6": "yellow tape", "p11": "green bottle", "p15": "red cube"}
    # two alike (two cubes) near a moved cube: no guess
    two = SceneSnapshot([_o("u1", "unknown", "depth", [0.20, -0.30, 0.025]),
                         _o("u2", "unknown", "depth", [0.16, -0.30, 0.025])], "c", 0.0)
    assert carry_names(two, mem[2:3]) == []


def test_a_tall_object_without_a_seen_top_is_raised_by_what_depth_misses():
    """Bottle 2026-11-23: depth top 16.9 cm (shoulder), cap about 21.5 cm; a cube's top is seen and stays."""
    from pinch_sim.scene_objects import PerceptionConfig, _unseen_top
    pc = PerceptionConfig()
    bottle = _o("u1", "unknown", "depth", [0.04, -0.25, 0.169])
    z = np.concatenate([np.linspace(0.01, 0.15, 900), np.linspace(0.155, 0.169, 80)])   # 8 % in the top 1.5 cm
    _unseen_top(bottle, z, pc)
    assert abs(bottle.unseen_top_m - 0.3 * 0.169) < 1e-9 and bottle.top_centre[2] > 0.215
    assert bottle.box_hi[2] >= bottle.top_centre[2]
    box = _o("u2", "unknown", "depth", [0.2, -0.2, 0.15])                  # a tall box: its flat top is seen
    _unseen_top(box, np.concatenate([np.linspace(0.01, 0.13, 500), np.full(400, 0.149)]), pc)
    assert box.unseen_top_m == 0.0 and abs(box.top_centre[2] - 0.15) < 1e-9
    low = _o("u3", "unknown", "depth", [0.2, -0.2, 0.05])                  # not tall
    _unseen_top(low, np.linspace(0.0, 0.05, 100), pc)
    assert low.unseen_top_m == 0.0
