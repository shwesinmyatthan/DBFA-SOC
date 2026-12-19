#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python3 scripts/verify_manifests.py
python3 scripts/run_quick_demo.py
