#!/usr/bin/env bash
set -euo pipefail

if [[ "${CONDA_DEFAULT_ENV:-}" != "gcw_mjlab" ]]; then
  echo "Mjlab must run inside the gcw_mjlab Conda environment." >&2
  echo "Run: conda activate gcw_mjlab" >&2
  exit 2
fi
