#!/usr/bin/env bash
# One-command setup for Linux/macOS:   ./setup.sh          (CPU)
#                                      ./setup.sh --cuda   (NVIDIA GPU on Linux, CUDA 12.4 wheels)
# Creates a Python 3.11 virtual environment with the exact versions in requirements.lock.
# Needs: python3 (to bootstrap uv) or uv already installed. uv downloads Python 3.11 itself.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
VENV="${SITETUNE_VENV:-$ROOT/.venv}"
export UV_NATIVE_TLS=1

uvx() { if command -v uv >/dev/null 2>&1; then uv "$@"; else python3 -m uv "$@"; fi; }

if ! command -v uv >/dev/null 2>&1 && ! python3 -m uv --version >/dev/null 2>&1; then
  echo "Installing uv (MIT/Apache-2.0) with pip..."
  python3 -m pip install --user --quiet "uv==0.9.5"
fi

uvx python install 3.11
uvx venv --python 3.11 --allow-existing "$VENV"
PY="$VENV/bin/python"
uvx pip install --python "$PY" -r "$ROOT/requirements.lock" --index-strategy unsafe-best-match
if [[ "${1:-}" == "--cuda" ]]; then
  uvx pip install --python "$PY" --reinstall "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" \
    --index-url https://download.pytorch.org/whl/cu124
fi
uvx pip install --python "$PY" --no-deps -e "$ROOT"
"$PY" -m sitetune.cli --help | head -n 1
echo
echo "Done. Activate with:  source $VENV/bin/activate"
echo "Then run the demo:    sitetune demo"
