#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
# Override these variables when moving to another machine.
export DASCO_RUN_ROOT="${DASCO_RUN_ROOT:-/root/autodl-tmp/LJEXP/openclaw/runs/tce_demo_20261204}"
export QWEN_PYTHON="${QWEN_PYTHON:-/root/autodl-tmp/envs/tce-qwen/bin/python}"
export QWEN_MODEL_PATH="${QWEN_MODEL_PATH:-/root/autodl-tmp/LJEXP/models/Qwen2.5-VL-3B-Instruct}"
DEMO_PYTHON="${DEMO_PYTHON:-/root/autodl-tmp/envs/dasco-eval/bin/python}"
exec "$DEMO_PYTHON" server.py --host "${DEMO_HOST:-127.0.0.1}" --port "${DEMO_PORT:-18765}"
