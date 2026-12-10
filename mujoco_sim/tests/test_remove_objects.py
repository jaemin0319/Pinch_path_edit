"""Voice "빨간 큐브, 초록 물병, 노랑 테이프 빼고 다 지워" / "회색 그릇 지워" / "하얀 상자 지워": camera objects removed from the
current scan's list (Session.cmd_remove_objects, gateway command remove_objects)."""
import numpy as np
import pytest

from pinch_sim.overlay import build_overlay
from pinch_sim.scene_objects import PerceptionConfig, SceneObject, SceneSnapshot
from pinch_sim.session import Session
from pinch_sim.voice_gateway import Dispatcher


def _obj(oid, label, xy, top, source="gemini", half=0.03):
    return SceneObject(oid, label, source, "ok", 500, 0.9, np.array([xy[0], xy[1], top]),
                       np.array([xy[0] - half - 0.02, xy[1] - half - 0.02, 0.0]),
                       np.array([xy[0] + half + 0.02, xy[1] + half + 0.02, top + 0.01]), 900,
                       "polygon_yx" if source == "gemini" else "")


def _snapshot():
    return SceneSnapshot([_obj("g0", "green bottle", (0.12, 0.24), 0.08), _obj("g1", "yellow tape", (0.0, 0.33), 0.05),
                          _obj("g2", "red cube", (-0.10, 0.27), 0.03), _obj("g3", "grey bowl", (-0.25, 0.20), 0.06),
                          _obj("u14", "unknown", (0.10, 0.05), 0.35, source="depth"),
                          _obj("u18", "unknown", (-0.15, 0.10), 0.10, source="depth")], "test", 0.0)


@pytest.fixture
def s(scene, cfg, data):
    m, idx, sha = scene
    s = Session(m, idx, sha, cfg, data, threaded=False)
    s.set_objects(_snapshot())                       # one scan: scan 1
    s.object_pc = PerceptionConfig(standoff_m=0.01)
    return s


def _ids(s):
    return [o.oid for o in s.objects.objects]


def _drawn(s, d):
    return len(build_overlay(s, d).objects)


def test_keep_only_named_objects_removes_every_other_one_and_the_unknown_ones(s, data):
    before, drawn = s.objects.version, _drawn(s, data)
    assert s.objects_status()["scan"] == 1 and drawn == 6
    assert s.cmd_remove_objects(keep=["g2", "g0", "g1"], scan=1) == (True, "")
    assert _ids(s) == ["g0", "g1", "g2"] and s.objects.version != before
    assert _drawn(s, data) == 3                              # the overlay (camera image, 3-D view) no longer draws them
    assert [b[0] for b in s.objects.boxes()] == ["g0", "g1", "g2"]   # routes planned from now on do not avoid them
    st = s.objects_status()
    assert st["removed"] == [{"id": "g3", "label": "grey bowl"}] and st["removed_unknown"] == 2
    assert st["unknown_obstacles"] == 0 and [o["id"] for o in st["objects"]] == ["g0", "g1", "g2"]
    ev = s.events[-1]
    assert ev.kind == "objects_removed" and ev.data["labels"] == ["grey bowl"] and ev.data["unknown"] == 2
    assert s.cmd_object_route(["g3"], data) == (False, "NO_SUCH_OBJECT")


def test_remove_named_and_unknown_separately_ids_stay_the_same(s):
    assert s.cmd_remove_objects(remove=["g3"]) == (True, "")
    assert _ids(s) == ["g0", "g1", "g2", "u14", "u18"]
    assert s.cmd_remove_objects(remove_unknown=True) == (True, "")
    assert _ids(s) == ["g0", "g1", "g2"]
    st = s.objects_status()
    assert [r["id"] for r in st["removed"]] == ["g3"] and st["removed_unknown"] == 2 and st["scan"] == 1
    assert s.cmd_remove_objects(remove_unknown=True) == (False, "NOTHING_TO_REMOVE")


def test_a_new_scan_brings_everything_back_and_old_ids_are_refused(s):
    assert s.cmd_remove_objects(keep=["g2"], scan=1)[0]
    s.set_objects(_snapshot())                       # "물체 다시 찾아": scan 2, ids renumbered by that scan
    assert len(s.objects.objects) == 6 and s.objects_status()["removed"] == [] and s.objects_status()["scan"] == 2
    n = len(s.objects.objects)
    assert s.cmd_remove_objects(keep=["g2"], scan=1) == (False, "STALE_OBJECTS")
    assert len(s.objects.objects) == n


def test_refusals_change_nothing(s):
    v = s.objects.version
    assert s.cmd_remove_objects(keep=["g0", "nope"]) == (False, "NO_SUCH_OBJECT")
    assert s.cmd_remove_objects() == (False, "BAD_OBJECTS")
    assert s.cmd_remove_objects(keep=["g0"], remove=["g1"]) == (False, "BAD_OBJECTS")
    s.objects_state = "scanning"                     # its result would replace the list right after
    assert s.cmd_remove_objects(remove=["g0"]) == (False, "SCANNING")
    s.objects_state = "ready"
    assert s.objects.version == v and len(s.objects.objects) == 6
    s.objects = None
    assert s.cmd_remove_objects(remove=["g0"]) == (False, "NO_OBJECTS")


def test_keep_with_remove_unknown_is_the_same_as_keep(s):
    assert s.cmd_remove_objects(keep=["g0"], remove_unknown=True) == (True, "")
    assert _ids(s) == ["g0"]


def _cmd(s, d, **fields):
    return Dispatcher().handle(s, d, {"v": 1, "type": "command", "command": "remove_objects", "request_id": "",
                                      **fields})


def test_gateway_command_reports_what_this_call_removed(s, data):
    rev = s.rev
    res = _cmd(s, data, remove_ids=["g3"], scan=1)
    assert res["accepted"] and res["detail"]["removed_now"] == [{"id": "g3", "label": "grey bowl"}]
    assert res["detail"]["removed_unknown_now"] == 0 and res["detail"]["unknown_obstacles"] == 2
    res = _cmd(s, data, keep_ids=["g0", "g1", "g2"], remove_unknown=False, scan=1)
    assert res["accepted"] and res["detail"]["removed_now"] == [] and res["detail"]["removed_unknown_now"] == 2
    assert [o["id"] for o in res["detail"]["objects"]] == ["g0", "g1", "g2"]
    assert s.rev == rev                              # the path, its edits and any validation are untouched


def test_gateway_command_refusals(s, data):
    assert _cmd(s, data, keep_ids=[], scan=1)["reason_code"] == "BAD_OBJECTS"        # empty = not said, never "all"
    assert _cmd(s, data, keep_ids="g0")["reason_code"] == "BAD_OBJECTS"
    assert _cmd(s, data, remove_ids=["g0"], scan=True)["reason_code"] == "BAD_OBJECTS"
    assert _cmd(s, data, remove_ids=["g0"], scan=7)["reason_code"] == "STALE_OBJECTS"
    assert _cmd(s, data, remove_ids=["zz"])["reason_code"] == "NO_SUCH_OBJECT"
    assert len(s.objects.objects) == 6
