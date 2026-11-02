#!/usr/bin/env bash
# Make WSLg use the D3D12 GPU backend by default (otherwise Mesa falls back to llvmpipe).
set -o pipefail

BASHRC="$HOME/.bashrc"
if ! grep -q 'MESA_LOADER_DRIVER_OVERRIDE' "$BASHRC" 2>/dev/null; then
  cat >> "$BASHRC" <<'EOF'

# WSLg: use the D3D12 GPU backend instead of the llvmpipe software renderer
export MESA_LOADER_DRIVER_OVERRIDE="${MESA_LOADER_DRIVER_OVERRIDE:-d3d12}"
EOF
  echo "added MESA_LOADER_DRIVER_OVERRIDE to ~/.bashrc"
else
  echo "~/.bashrc already sets MESA_LOADER_DRIVER_OVERRIDE"
fi

echo "== bashrc tail =="
tail -n 12 "$BASHRC"
