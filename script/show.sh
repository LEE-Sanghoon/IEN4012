#!/usr/bin/env bash

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_PATH="${PROJECT_DIR}/model"

exec python -m mujoco.studio.viewer \
    --model "${MODEL_PATH}/race_stadium.xml" \
    --gfx web \
    "$@"