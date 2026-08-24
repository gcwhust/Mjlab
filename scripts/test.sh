#!/usr/bin/env bash
set -euo pipefail

source "$(dirname "$0")/require_env.sh"
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -m pytest -p pytest_cov --cov=mjlab --cov-report=term-missing "$@"
