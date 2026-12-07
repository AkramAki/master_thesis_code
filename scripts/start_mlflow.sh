#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
exec python -m radio_diffusion.training.dashboards mlflow "$@"
