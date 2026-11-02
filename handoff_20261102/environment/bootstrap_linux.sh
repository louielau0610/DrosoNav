#!/usr/bin/env bash
# Handoff bootstrap: Linux/macOS
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  python3.12 -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

python -m unittest research.dna_steering.test_replication research.dna_steering.test_coordination -v
python tools/verify_handoff.py
