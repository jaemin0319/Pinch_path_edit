#!/usr/bin/env bash
# 실시간 물체 분할(YOLOE-26) 작업 환경. pinch_sim --objects --seg yoloe 가 이 환경의 파이썬으로 워커를 띄운다.
#
#   bash mujoco_sim/scripts/setup_seg.sh
#
# 만드는 것 (git 제외):
#   .venv-seg                      torch (CUDA 12.8, RTX 50 계열 sm_120 포함) + ultralytics + CLIP + lap
#   ~/.cache/pinch_khu/seg/        yoloe-26s-seg.pt, yoloe-26l-seg.pt, mobileclip2_b.ts (글자 프롬프트 인코더)
# 시뮬레이터의 .venv(고정 버전)에는 torch를 넣지 않는다: 워커가 따로 돌고 소켓으로 JSON + 바이트만 주고받는다.
# ultralytics의 사용 통계 전송(sync)은 끈다.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
VENV="${PINCH_SEG_VENV:-$ROOT/.venv-seg}"
WEIGHTS="${PINCH_SEG_WEIGHTS:-$HOME/.cache/pinch_khu/seg}"
PY="${PYTHON:-python3.12}"
TORCH_INDEX=https://download.pytorch.org/whl/cu128
PKGS=("ultralytics==8.4.229" "lap>=0.5.12" "git+https://github.com/ultralytics/CLIP.git")

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
UV="$(command -v uv || true)"

step "가상환경 $VENV"
if [ -n "$UV" ]; then
  [ -x "$VENV/bin/python" ] || env -u PYTHONPATH "$UV" venv -q -p "$PY" "$VENV"
  env -u PYTHONPATH "$UV" pip install -q -p "$VENV/bin/python" "torch==2.11.0" torchvision --index-url "$TORCH_INDEX"
  env -u PYTHONPATH "$UV" pip install -q -p "$VENV/bin/python" "${PKGS[@]}"
else
  [ -x "$VENV/bin/python" ] || env -u PYTHONPATH "$PY" -m venv "$VENV"
  env -u PYTHONPATH "$VENV/bin/pip" install -q "torch==2.11.0" torchvision --index-url "$TORCH_INDEX"
  env -u PYTHONPATH "$VENV/bin/pip" install -q "${PKGS[@]}"
fi

step "가중치 $WEIGHTS"
mkdir -p "$WEIGHTS"
cd "$WEIGHTS"
env -u PYTHONPATH "$VENV/bin/python" -I - <<'EOF'
from ultralytics.utils import SETTINGS
SETTINGS.update({"sync": False})
import torch
from ultralytics import YOLOE
for name in ("yoloe-26s-seg", "yoloe-26l-seg"):
    m = YOLOE(f"{name}.pt")              # downloads into the current folder
    m.set_classes(["bottle", "cup"])      # downloads the text encoder (mobileclip2_b.ts) once
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "(no GPU: the worker would be slow)")
EOF
ls -la "$WEIGHTS"
echo
echo "완료. 실행: python -u -m pinch_sim.app ... --objects --seg yoloe"
