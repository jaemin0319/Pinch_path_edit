"""The web page's 3-D panel (sim_view.py): its start view from a calibrated camera."""
import mujoco
import numpy as np

from pinch_sim.camera_model import CameraModel
from pinch_sim.overlay import Overlay
from pinch_sim.sim_view import SimView, camera_view


def test_the_panel_sees_the_scene_as_the_camera_does(scene, data):
    """2026-12-07 user: "무조코 화면 기본 보여지는 위치가 화면의 로봇 형상과 비슷하게". The free camera put by
    camera_view renders what the camera itself renders (side_cam has no roll), and stays put along a path."""
    m, idx, _ = scene
    mujoco.mj_forward(m, data)
    W, H = 480, 360
    cam = CameraModel.from_mujoco(m, data, "side_cam", W, H)
    look, dist, az, el, fovy = camera_view(cam)
    assert abs(fovy - float(m.cam_fovy[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "side_cam")])) < 0.05
    fwd = np.array([np.cos(np.radians(el)) * np.cos(np.radians(az)),
                    np.cos(np.radians(el)) * np.sin(np.radians(az)), np.sin(np.radians(el))])
    assert np.allclose(look - dist * fwd, cam.center_world, atol=1e-6)     # the eye is at the camera
    assert abs(look[2]) < 1e-9                                            # turning around a point on the desk
    fovy0 = float(m.vis.global_.fovy)
    try:
        m.vis.global_.fovy = fovy
        view = SimView(m, W, H)
        view.cam.lookat[:] = look
        view.cam.distance, view.cam.azimuth, view.cam.elevation = dist, az, el
        view.follow_path = False
        view.follow(np.array([[0.3, 0.3, 0.2], [0.4, 0.4, 0.3]]))
        assert np.allclose(view.cam.lookat, look)
        ov = Overlay(state="HOLD", tcp=data.site_xpos[idx.tcp_site].copy())
        panel = view.render(data, ov).astype(int)
        r = mujoco.Renderer(m, H, W)
        r.update_scene(data, camera="side_cam")
        same = r.render()[:, :, ::-1].astype(int)
        r.close()
        view.renderer.close()
    finally:
        m.vis.global_.fovy = fovy0
    assert np.abs(panel - same).mean() < 3.0, np.abs(panel - same).mean()
