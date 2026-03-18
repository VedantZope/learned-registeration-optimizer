#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="lopt"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found" >&2
  exit 1
fi

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"
echo "Activated ${ENV_NAME}"
