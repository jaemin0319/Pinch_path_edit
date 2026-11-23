"""Stage 0: colour + depth of one moment from the simulator's own camera streams, saved and replayed."""
import ast
from pathlib import Path

import numpy as np
import pytest

from pinch_sim import scene_frames
from pinch_sim.hand_depth import DepthConfig, pick_depth
from pinch_sim.model import ROOT
from pinch_sim.scene_frames import ReplayColour, ReplayDepth, SceneFrame, capture, load, read_calibration, save


class FakeHandCam:
    def __init__(self, frame, t):
        self.frame_, self.t = frame, t

    def latest(self):
        h, w = (0, 0) if self.frame_ is None else self.frame_.shape[:2]
        return None, self.t, w, h, self.frame_


class FakeDepth:
    def __init__(self, frames):
        self.frames = frames

    def recent(self):
        return list(self.frames)


def rgb(v=10):
    return np.full((48, 64, 3), v, np.uint8)


def depth(v=800):
    return np.full((48, 64), v, np.uint16)


def test_capture_takes_the_depth_frame_nearest_the_colour_capture():
    cam = FakeHandCam(rgb(), 10.000)
    src = FakeDepth([(depth(700), 9.94), (depth(800), 9.99), (depth(900), 10.04)])
    fr, why = capture(cam, src, now=10.05)
    assert why == "" and fr is not None
    assert int(fr.depth_mm[0, 0]) == 800 and abs(fr.skew_s + 0.01) < 1e-9
    assert fr.rgb is not cam.frame_                                 # copies, not the live buffers


@pytest.mark.parametrize("cam_frame, frames, now, why", [
    (None, [(depth(), 10.0)], 10.0, "no_colour_frame"),
    (rgb(), [], 10.0, "no_depth_frame"),
    (rgb(), [(depth(), 9.5)], 10.0, "depth_stream_stopped"),
    (rgb(), [(depth(), 10.09)], 10.1, "rgb_depth_out_of_sync"),
])
def test_capture_refuses_what_is_not_one_moment(cam_frame, frames, now, why):
    fr, got = capture(FakeHandCam(cam_frame, 10.0), FakeDepth(frames), now=now)
    assert fr is None and got == why


def test_save_load_round_trip_with_calibration_and_notes(tmp_path):
    calib = read_calibration(ROOT.parent / "pac_vision" / "config")
    assert "cam2base.yaml" in calib and len(calib["cam2base.yaml"]["sha256"]) == 64
    fr = SceneFrame(rgb(33), depth(812), 5.0, 5.012, "2026-11-23T10:00:00", calib, {"rotate_180": True},
                    {"q_rad": [0.0] * 6})
    p = save(fr, tmp_path, "s1")
    p2 = save(fr, tmp_path, "s1")                                   # never overwrites
    assert p.name == "s1.npz" and p2.name == "s1_1.npz"
    back = load(p)
    assert back.rgb.dtype == np.uint8 and back.depth_mm.dtype == np.uint16
    assert np.array_equal(back.rgb, fr.rgb) and np.array_equal(back.depth_mm, fr.depth_mm)
    assert abs(back.skew_s - 0.012) < 1e-9 and back.camera == {"rotate_180": True}
    assert back.calibration_sha() == fr.calibration_sha()
    notes = scene_frames.load_notes(p)
    assert notes["frame"] == "s1.npz" and notes["objects"][0]["size_m"] == [None, None, None]
    with np.load(p, allow_pickle=False) as z:                       # plain arrays + JSON text, no pickles
        assert set(z.files) == {"rgb", "depth_mm", "header"}


def test_save_refuses_wrong_dtypes(tmp_path):
    with pytest.raises(ValueError, match="uint16"):
        save(SceneFrame(rgb(), depth().astype(np.float32), 0.0, 0.0), tmp_path)


def test_replayed_frames_pair_like_live_ones():
    frames = [SceneFrame(rgb(1), depth(700), 1.0, 1.02), SceneFrame(rgb(2), depth(710), 2.0, 1.97)]
    clock = [100.0]
    colour = ReplayColour(frames, clock=lambda: clock[0])
    dep = ReplayDepth(colour)
    for k in range(2):
        _lm, t_rgb, w, h, img = colour.latest()
        d, why, skew = pick_depth(dep.recent(), t_rgb, clock[0], DepthConfig())
        assert why == "" and (w, h) == (64, 48)
        assert int(img[0, 0, 0]) == k + 1 and int(d[0, 0]) == 700 + 10 * k
        assert abs(skew - frames[k].skew_s) < 1e-9
        clock[0] += 0.033
        colour.next()


def test_new_vision_modules_never_open_a_camera():
    """One program owns the Astra (the simulator). The stage modules take frames; they do not open devices."""
    src = ROOT / "src" / "pinch_sim"
    for name in ("scene_frames.py", "workspace_map.py"):
        tree = ast.parse((src / name).read_text(encoding="utf-8"))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | \
                {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        mods = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names} | \
               {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        assert not names & {"VideoCapture", "AstraDepth", "AstraDepthSource", "HandCamera", "open_any", "openni2"}, name
        assert not {m for m in mods if "openni" in m or m == "astra_depth"}, name
