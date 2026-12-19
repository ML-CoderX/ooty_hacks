#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ $# == 0 ]]; then
  set -- --dataset demo
fi
exec "${PYTHON:-python}" -m src.pipeline "$@"
