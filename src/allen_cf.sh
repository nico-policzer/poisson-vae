#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config_path>"
  exit 1
fi

CFG="$1"

python scripts/train.py "$CFG"
python scripts/cfact/allen.py "$CFG"
python scripts/cfact/allen_decode_stimulus.py "$CFG"
