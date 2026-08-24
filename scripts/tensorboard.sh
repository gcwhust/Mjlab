#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/require_env.sh"
exec tensorboard --logdir runs --host 0.0.0.0 --port "${MJLAB_TENSORBOARD_PORT:-6010}"
