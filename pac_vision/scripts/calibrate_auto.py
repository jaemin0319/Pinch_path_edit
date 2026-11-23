"""ArUco 보정판 캘리브레이션을 키 입력 없이 실행한다 (calibrate.py --layout aruco 와 같은 계산).

calibrate.py의 함수를 그대로 쓰고, 사람이 누르던 두 키만 대신한다:
  Enter (정지)  -> 노출이 안정된 뒤 thresholds.capture.average_frames 프레임을 평균한 정지 화면
  s (저장)      -> 검사 5가지가 **모두** 통과했을 때만 저장 (하나라도 실패하면 아무것도 바꾸지 않음)
저장하면 calibrate.py와 똑같이 config/cam2base.yaml (카메라 신원 포함)과 data/sessions/<시각>.npz를 쓴다.

    cd pac_vision && source ../mujoco_sim/scripts/env.sh
    python scripts/calibrate_auto.py [--frozen 정지화면.png] [--dry-run]

카메라는 한 프로그램만 연다: 시뮬레이터(pinch_sim.app)와 다른 pac_vision 창을 먼저 닫는다.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

import _ui
import calibrate as C
from pac_vision import AstraDepth
from pac_vision.cam2base import CameraModel, solve_calibration
from pac_vision.config import load_yaml
from pac_vision.markers import find_board


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config-dir", default=str(_ui.DEFAULT_CONFIG_DIR))
    ap.add_argument("--frozen", metavar="PNG", help="정지 화면(RGB)을 이 경로에 저장 (확인용)")
    ap.add_argument("--dry-run", action="store_true", help="검사가 모두 통과해도 저장하지 않음")
    a = ap.parse_args()

    cfg_dir = Path(a.config_dir).resolve()
    cfg = _ui.load_config_or_exit(cfg_dir, ("camera", "a4_layout", "thresholds"))
    cfg["a4_layout"] = load_yaml(cfg_dir / C.LAYOUT_FILES["aruco"])
    C.use_layout(cfg["a4_layout"])
    thr = cfg["thresholds"]
    cam = CameraModel.from_config(cfg["camera"])
    cap, rgb_size = _ui.open_rgb(cfg["camera"])
    dev = AstraDepth.from_config(cfg["camera"]).open()
    try:
        for _ in range(15):                              # 노출·자동 밝기가 자리 잡을 때까지 버린다
            cap.read()
            dev.read()
        d0 = dev.read()
        print(f"[열림] RGB {rgb_size[0]}x{rgb_size[1]}, depth {d0.shape[1]}x{d0.shape[0]}, /dev/video{_ui.opened_rgb_device}")
        for ko, _en, _c in C.placement_lines(d0, cam, thr)[:-1]:
            print("[배치]", ko)
        rgb, depth = C.freeze(cap, dev, thr)
        if a.frozen:
            cv2.imwrite(a.frozen, rgb)
        min_px = float(C.ARUCO.get("min_side_px", 30))
        det = find_board(rgb, C.ARUCO["ids"], C.ARUCO.get("dictionary", "DICT_4X4_50"), min_px)
        if det.points is None:
            for ko, _en in C.board_problems(det, min_px):
                print("[보정판] ⚠", ko)
            print("[저장 안 함] 보정판 마커 4개를 다 찾지 못했습니다")
            return 1
        clicks = [(float(p[0]), float(p[1])) for p in det.points]
        for name, k, p in zip(C.POINT_NAMES, C.ARUCO["ids"], det.points):
            print(f"[보정판] {name:<10} ID {k}  픽셀 ({p[0]:.1f}, {p[1]:.1f})")
        res = solve_calibration(depth, clicks, cam, cfg["a4_layout"], thr, mode="plane", rgb_size=rgb_size)
        C.log_result(res)
        n_ok = sum(c.ok for c in res.checks)
        print(f"[검사] {n_ok}/{len(res.checks)} 통과")
        if n_ok != len(res.checks):
            print("[저장 안 함] 통과 못 한 검사가 있습니다 (위 ▶ 안내). cam2base.yaml은 그대로입니다")
            return 1
        if a.dry_run:
            print("[저장 안 함] --dry-run")
            return 0
        configs = {k: cfg[k] for k in ("camera", "a4_layout", "thresholds")}
        C.save_all(cfg_dir, res, rgb, depth, rgb_size, configs, cfg["a4_layout"])
        return 0
    finally:
        cap.release()
        dev.close()


if __name__ == "__main__":
    sys.exit(main())
