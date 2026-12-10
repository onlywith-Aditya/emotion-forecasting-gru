#!/usr/bin/env bash
# Train the GRU. Usage: bash scripts/train.sh [config]
set -euo pipefail
CONFIG="${1:-configs/default.yaml}"
python -m src.train --config "$CONFIG"
