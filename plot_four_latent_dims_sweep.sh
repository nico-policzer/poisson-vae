#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <config_dir> [split] [batch_size] [point_size] [alpha]"
  echo "Example: $0 ./configs/allen_vc/beta_search val 4096 3.0 0.65"
  exit 1
fi

CONFIG_DIR="$1"
SPLIT="${2:-val}"
BATCH_SIZE="${3:-4096}"
POINT_SIZE="${4:-3.0}"
ALPHA="${5:-0.65}"

if [[ ! -d "$CONFIG_DIR" ]]; then
  echo "Error: config directory not found: $CONFIG_DIR"
  exit 1
fi

shopt -s nullglob
CONFIG_FILES=("$CONFIG_DIR"/*.yaml)
shopt -u nullglob

if [[ ${#CONFIG_FILES[@]} -eq 0 ]]; then
  echo "Error: no .yaml files found in: $CONFIG_DIR"
  exit 1
fi

for cfg in "${CONFIG_FILES[@]}"; do
  echo "Running plot_four_latent_dims.py for: $cfg"
  python ./scripts/plot_four_latent_dims.py "$cfg" \
    --split "$SPLIT" \
    --batch-size "$BATCH_SIZE" \
    --point-size "$POINT_SIZE" \
    --alpha "$ALPHA"
done

echo "Completed plotting for ${#CONFIG_FILES[@]} config(s)."
