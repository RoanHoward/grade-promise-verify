#!/bin/bash
# Start the model server in the background and wait until it answers.
#
#   bash scripts/gpu_start.sh                        the untrained grader only
#   bash scripts/gpu_start.sh adapters/promise_v1    the grader plus the trained add-on
#
# Ends with code 0 when the server is ready, 1 if it stopped or took too long.
# The server's own messages go to run/server.log.
source ~/venv/bin/activate
mkdir -p run

# Stop a server that is already running. (The pattern is written "[v]llm" so that
# this command does not match, and stop, itself.)
if pgrep -f "[v]llm serve" >/dev/null; then
  pkill -f "[v]llm serve"
  sleep 15
fi

nohup bash scripts/gpu_serve.sh $1 > run/server.log 2>&1 &

for i in $(seq 1 120); do
  if curl -s -m 5 localhost:8000/v1/models | grep -q '"id"'; then
    echo "server ready after about $((i * 10)) seconds"
    exit 0
  fi
  if ! pgrep -f "[v]llm serve" >/dev/null; then
    echo "the server stopped while starting. Last lines of run/server.log:"
    grep -v -E "^\s*$" run/server.log | tail -15
    exit 1
  fi
  sleep 10
done
echo "the server did not answer within 20 minutes"
exit 1
