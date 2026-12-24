#!/usr/bin/env bash
# Create the benchmark venv. Run from anywhere; uses the repo root.
set -euo pipefail
cd "$(dirname "$0")/.."

TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu132}"

for name in sc3s; do
  uv venv ".venv-$name" --python 3.12
  uv pip install --python ".venv-$name/bin/python" \
    --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match \
    torch -r "envs/$name.txt" -e .
done
