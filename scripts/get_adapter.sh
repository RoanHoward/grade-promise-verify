#!/bin/sh
# Get the trained add-on for the Mac (about 640 MB).
#
#   sh scripts/get_adapter.sh
#
# The add-on is too big for git, so it is kept as a file on this repo's Releases page.
set -e
cd "$(dirname "$0")/.."

URL="https://github.com/RoanHoward/grade-promise-verify/releases/download/promise-v1/promise_v1_mlx.tar"

if [ -f adapters/promise_v1_mlx/adapters.safetensors ]; then
  echo "The add-on is already here: adapters/promise_v1_mlx"
  exit 0
fi

# If the add-on is here the way the GPU saved it, turn that into the Mac form.
if [ -f adapters/promise_v1/adapter_model.safetensors ]; then
  echo "Found the add-on as the GPU saved it. Converting it for the Mac."
  .venv/bin/python scripts/convert_adapter_mlx.py
  exit 0
fi

mkdir -p adapters
curl -L --fail -o adapters/promise_v1_mlx.tar "$URL"
tar -xf adapters/promise_v1_mlx.tar -C adapters
rm adapters/promise_v1_mlx.tar
echo "Done: adapters/promise_v1_mlx"
