#!/usr/bin/env bash
# Evaluate the trained GRU against mean and persistence baselines.
# Usage: bash scripts/evaluate.sh [config]
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
python -m src.evaluate --config "$CONFIG"
