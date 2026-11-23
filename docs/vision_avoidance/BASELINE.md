# 0단계 기준 기록 (feature/vision-avoidance-workspace-servo)

물체 인식·회피·작업영역·시각 피드백 실험을 시작하기 전의 상태다. 이후 단계마다 기본 시연이 이 기준과 같은지 회귀 시험으로 확인한다. 실제로 실행한 것만 적었고, 실행하지 않은 항목은 그렇게 표시했다.

## 1. 기준 버전과 컴퓨터

| 항목 | 값 |
|---|---|
| 분기 커밋 | `main` `3deef8d` (2026-11-23, origin/main과 같음) |
| 브랜치 | `feature/vision-avoidance-workspace-servo` |
| 컴퓨터 | 연구실 노트북: Intel i7-13650HX, NVIDIA RTX 5060 Laptop GPU, Ubuntu 24.04 (커널 7.0.0-42) |
| 파이썬·라이브러리 | Python 3.12.3, MuJoCo 3.15.0, numpy 1.26.4 (시뮬레이터 가상환경) |
| 하드웨어 연결 (2026-11-23 확인) | Astra Pro, U2D2 **연결 안 됨** (`lsusb`, `/dev/serial/by-id/`). 실기 시험과 물체 장면 녹화는 아직 하지 않았다 |

## 2. 회귀 기준 (2026-11-23 실행, 하드웨어 없이 도는 시험)

| 시험 | 명령 (저장소 폴더 기준) | 결과 | 시간 |
|---|---|---|---|
| 실물 제어 | `cd manipulator_control_ws && source scripts/env.sh && python -m pytest -q` | 153 passed | 35 s |
| 시뮬레이터 (가짜 서보 실물 연결 e2e 포함) | `cd mujoco_sim && source scripts/env.sh && python -m pytest -q` | 179 passed | 5분 51초 |
| 카메라·보정 | `cd pac_vision && source ../mujoco_sim/scripts/env.sh && python -m pytest -q` | 131 passed | 6 s |
| 경로 편집 | `cd "path 편집" && source ../mujoco_sim/scripts/env.sh && python -m pytest -q` | 110 passed | 6 s |
| 음성 | `source voice/env.sh && python -m pytest -q voice/tests` | 16 passed | 0.1 s |

시험 뒤 `git status`는 깨끗했다. 숫자는 `docs/SETUP.md` 2절의 값과 같다.

시연 실행(`./run_demo.sh real | check | rehearse | sim`)은 이 날 **실행하지 않았다**(하드웨어 미연결). 마지막 실기 기록은 README의 2026-10-29 시연이다.

## 3. 해시 (바뀌면 이전 검증·지도·녹화와 비교할 수 없다)

| 무엇 | 값 | 어디서 |
|---|---|---|
| 장면 XML (`models/generated/pinch_scene.xml`) = `model_sha` | `7ea30c3d53aa…` | 실물 제어기가 연결할 때 이 값을 비교한다. **장면 파일은 바꾸지 않는다** (장애물은 별도 계획용 모델로) |
| 시연 설정 `config_sha` | `f8652fc0ffb2…` | `configs/demo.json` |
| 실물 프로필 `config_sha` | `37e58371c1eb…` | demo.json + `configs/real_arm.json` + robot.yaml 값 |
| `robot_sha` (robot.yaml) | `52165787621b…` | `manipulator_control_ws/config/robot.yaml` |
| 보정 파일 sha256 앞 16자리 | cam2base `fa8370636a269f55`, pose `2f6936fcb37df19d`, local `96d24ac36771c9f7`, camera `d90906d1f1280072`, markers `bd4d39dc6d0f6c2e`, robot_pose `c7846efb8024ec59`, stations `e87fa14f9d66dc3c` | `pac_vision/config/` |

## 4. 카메라

- Orbbec Astra Pro, 거꾸로 매달림: `pac_vision/config/local.yaml`의 `camera.rotate_180: true`.
- 컬러 640×480 (OpenCV V4L2, 장치 이름 `Astra`로 찾음). 시뮬레이터 화면에서는 **좌우반전하지 않고** 180°만 돌린다 (`HandConfig(mirror=False, rotate_180=…)`).
- 깊이 640×480, uint16 mm (OpenNI2, Orbbec redist). 읽을 때 **좌우반전(`depth.flip: true`) 뒤 180° 회전**한다 (`pac_vision/astra_depth.py`). 내부 파라미터 fx = fy = 570, cx 320, cy 240, `z_offset_m` −0.021, 0.6 m보다 가까우면 0.
- RGB↔depth 정합(`pose.yaml`)과 `cam2base.yaml`은 돌린 좌표 기준이다. 시뮬레이터는 보정 사본의 flip·rotate_180이 지금 설정과 다르면 시작을 거부한다 (`pac_vision/session.py`).
- 보정 (`cam2base.yaml`, 2026-10-29 20:12): A4 점 rms 1.7 mm, 기준점(holdout) 오차 3.5 mm, 평면 rms 1.4 mm, 기울기 57°, 카메라는 base_ref (−0.77, 0.46, 0.64) m, `passed: true`.
- 5번 마커 확인: 마지막 기록(2026-10-28 01:46)은 `not_visible`. 허용 8 px, 10 mm.
- 컬러·깊이 동기화: 두 스트림, 두 스레드, 장치 타임스탬프·하드웨어 동기 없음. 각 프레임은 읽은 직후의 `time.monotonic()`. 손 입력은 `hand_depth.pick_depth`로 가장 가까운 깊이 프레임을 고르고 50 ms 넘게 떨어지면 거부한다. 2026-10-23 실측: 컬러 25 fps, 깊이 15.4 fps, 시간차 p50 8.3 / p95 22.7 / 최대 31.4 ms.
- 깊이 누락: 2026-10-28 보정 세션 프레임에서 유효 깊이 픽셀은 43 %였다. 깊이가 없는 곳은 빈 공간이 아니다.
- **카메라는 한 프로그램만 연다**: `$XDG_RUNTIME_DIR/pac_camera.lock`. 새 모듈(`scene_frames.py`, `workspace_map.py`)은 장치를 열지 않는다 (`tests/test_scene_frames.py::test_new_vision_modules_never_open_a_camera`).

## 5. 로봇

- XM430-W210-T × 6, U2D2 `usb-FTDI_USB__-__Serial_Converter_FTB8HROZ-if00-port0`.
- `robot.yaml` 관절 범위: 6축 모두 **±180°**. 2026-10-28 사용자 지정값이고 **실측이 아니다** (케이블 감김·간섭은 모델이 모른다). 작업영역 지도는 이 값을 해시에 넣으므로 범위를 좁히면 지도를 다시 만든다.
- HOME q (rad): `[0, -0.822469, -1.680318, 0.712947, 1.570796, 0.139769]` = 시뮬 ready의 −1배. 실물은 모델 −Y 쪽에서 일한다.
- `robot_pose.yaml`: x 0, y 0.003 m (J1 축이 base_link 원점보다 모델 +Y로 2.984 mm), yaw −90°. 로봇은 20 mm 판 위에 선다.
- ready TCP (world, m): 시연 `[0.0943, 0.1002, 0.22]`, 실물 프로필 `[0.0908, -0.0937, 0.22]`.
- 실물 추종 오차: 2026-10-29 하루 최대 2.43° (허용 3°).

## 6. 좌표계 (자세한 식: `docs/PINCH_KHU_SETUP.md` 6-④)

- `base_ref`: pac_vision 보정 좌표. 원점은 로봇 베이스 중심(J1 축), +Z 위, 책상 z = 0.
- `world`: MuJoCo. 원점은 base_link, z = 0은 책상면, 시연 모델의 앞은 +Y, 실물 프로필은 −Y.
- 변환: `p_world = R_z(90° − yaw) · (p_base − (x, y, 0))` (`canvas.cal_to_world`).
- 시각 피드백(5단계)의 오차는 이 world 좌표의 3D 차이 `e = p_goal − p_tcp,vision`으로 정한다 (2026-11-23 사용자 결정).

## 7. 재생 자료

- 형식: `mujoco_sim/src/pinch_sim/scene_frames.py`. 한 파일은 같은 순간의 컬러(BGR uint8, 화면과 같은 방향) + 깊이(uint16 mm, pac_vision과 같은 방향) + 두 시각 + 그때의 보정 파일 7개 사본과 sha256 + 로봇 관절값·TCP다. 옆의 `.json`은 사람이 잰 물체 크기·높이·위치와 TCP 자 측정을 적는 칸이다.
- 녹화: 시뮬레이터를 `--hand --depth --video auto --calib … --record-scenes recordings/<날짜>`로 켜고 **C 키**. 카메라를 새로 열지 않고, 시뮬레이터가 이미 읽는 두 스트림에서 같은 순간의 한 쌍(50 ms 이내)만 저장한다. `mujoco_sim/recordings/`는 git에서 뺀다(사람이 찍힐 수 있음).
- 재생: `ReplayColour`, `ReplayDepth`는 `HandCamera.latest()`, `AstraDepthSource.recent()`와 같은 읽기 방식이라 같은 코드(`pick_depth`)로 시험한다.
- 지금 있는 자료: `pac_vision/data/sessions/*.npz` 10개(2026-10-26, 10-28, 컬러 + 깊이 한 쌍씩, git 제외). **보정판 장면이라 일상 물체가 없다.** 2단계용 물체 장면은 카메라를 연결한 뒤 녹화해야 한다.

## 8. 가상 팔

실물 없이 실물 경로를 시험하는 길은 이미 있다: `manipulator_control_ws`의 가짜 서보(`fake_bus.py`, `config/fake_robot.yaml`)와 시뮬레이터의 실물 연결 e2e 시험(`mujoco_sim/tests/test_arm_link_e2e.py`, 위 179개에 포함). 새 단계는 이 위에서 먼저 시험한다.
