#!/bin/bash
set -eu
cd "$HOME/b3_rescue/vision_final"
preview='(^|[[:space:]/])[p]review_b3(_416)?_web\.py([[:space:]]|$)'
if pgrep -u "$(id -u)" -f "$preview" >/dev/null; then
  pkill -u "$(id -u)" -f "$preview" || true
  for attempt in 1 2 3 4 5 6 7 8 9 10; do
    pgrep -u "$(id -u)" -f "$preview" >/dev/null || break
    sleep 0.2
  done
  if pgrep -u "$(id -u)" -f "$preview" >/dev/null; then
    echo '网页预览仍在退出，暂不打开摄像头。' >&2
    exit 1
  fi
fi
export OMP_WAIT_POLICY=PASSIVE
export PYTHONPATH=./arm-runtime/py
exec ../venv/bin/python rescue_vision.py --sequential-camera \
  --model b3_arm_yolo26n_480 --imgsz 480 --arm-runtime arm-runtime/lib/libarm-yolo26n.so.0 \
  --labels putong hexin shuangyuan danger --log-reports "$@"
