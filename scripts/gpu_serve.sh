#!/bin/bash
# Start the model server on the rented GPU.
#
#   bash scripts/gpu_serve.sh                        the untrained grader only
#   bash scripts/gpu_serve.sh adapters/promise_v1    the grader plus the trained add-on,
#                                                    which is then served under the name "promise"
#
# The server listens on port 8000. It is ready when it prints "Application startup complete".
# Stop it with:  pkill -f "vllm serve"

MODEL="Qwen/Qwen3.5-9B"
ARGS=(
  "$MODEL"
  --dtype bfloat16
  --max-model-len 16384
  --language-model-only                 # text only: skip the part of the model that reads images
  --default-chat-template-kwargs '{"enable_thinking": false}'
  --gpu-memory-utilization 0.90
  --seed 0
  --port 8000
)

if [ -n "$1" ]; then
  ARGS+=(--enable-lora --max-lora-rank 64 --max-loras 1 --lora-modules "promise=$1")
fi

exec vllm serve "${ARGS[@]}"
