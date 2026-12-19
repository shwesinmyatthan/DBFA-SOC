#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PIP_DISABLE_PIP_VERSION_CHECK=1
PY=python3
if ! "$PY" -c "import numpy, scipy, torch" >/dev/null 2>&1; then
  if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv || python3 -m venv --without-pip .venv
  fi
  PY=.venv/bin/python
  if ! "$PY" -m pip --version >/dev/null 2>&1; then
    tmp=$(mktemp -d)
    curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$tmp/get-pip.py"
    "$PY" "$tmp/get-pip.py" --quiet
    rm -rf "$tmp"
  fi
  "$PY" -m pip install --quiet --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-demo.txt
fi
"$PY" scripts/verify_manifests.py
"$PY" scripts/run_quick_demo.py
