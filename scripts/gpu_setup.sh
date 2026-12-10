#!/bin/bash
# One-time setup on the rented GPU machine. Run from the project folder:
#     bash scripts/gpu_setup.sh
#
# It makes a Python environment in ~/venv, installs the model server (vLLM) and the
# training tools, and downloads the grader model (about 19 GB, free, no sign-in).
set -e

# The model server builds a small speed-up for the GPU when it first starts.
# That needs Python's build files, which a fresh machine does not have.
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3.12-dev build-essential

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

[ -d ~/venv ] || uv venv --python 3.12 ~/venv
# vLLM brings PyTorch and transformers with it. PEFT is the LoRA training library.
uv pip install --python ~/venv/bin/python "vllm>=0.34.0" peft anthropic

~/venv/bin/python - <<'EOF'
import torch, transformers, vllm, peft
print("torch", torch.__version__, "| GPU seen:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none")
print("transformers", transformers.__version__, "| vllm", vllm.__version__, "| peft", peft.__version__)
from huggingface_hub import snapshot_download
path = snapshot_download("Qwen/Qwen3.5-9B")
print("model downloaded to", path)
EOF
echo "setup done"
