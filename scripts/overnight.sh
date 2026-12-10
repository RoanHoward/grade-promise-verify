#!/bin/bash
# The overnight chain on the rented GPU. Run from the project folder, inside tmux:
#     bash scripts/overnight.sh 3900
# The number is how many training essays to use.
#
# Stages, each one skipped if it already finished (so the script can be run again
# after a failure and picks up where it stopped):
#   1  the untrained grader on the 200 test essays
#   2  training data from the training essays
#   3  train the add-on (LoRA)
#   4  the trained grader on the same 200 test essays
#   5  the comparison report
# A stage that fails stops the chain and writes run/FAILED. The end writes run/ALL.done.
# The report (stage 5) cannot fail the chain: an error there is written into the report.
#
# In every stage the grader promises in steps of 0.05, each promise is also read as a
# weighted average, and all fixes of an essay are also scored together (see gpu_pipeline.py).

TRAIN_N=${1:-3900}
TEST_N=${2:-200}
WORKERS=${WORKERS:-16}                # essays worked on at once
HAIKU_WORKERS=${HAIKU_WORKERS:-24}    # Haiku calls at once
source ~/venv/bin/activate
mkdir -p run adapters data/train results
LOG=run/overnight.log
TRAIN_CSV=data/ellipse/download/ELLIPSE_Final_github_train.csv

say() { echo "=== $(date '+%H:%M:%S') $*" | tee -a "$LOG"; }
fail() { say "FAILED at stage: $1"; echo "$1" > run/FAILED; pkill -f "[v]llm serve"; exit 1; }

stop_server() { pkill -f "[v]llm serve" 2>/dev/null; sleep 15; }
start_server() {   # optional argument: the folder of a trained add-on
  bash scripts/gpu_start.sh $1 >> "$LOG" 2>&1
}
pipeline() {       # run it twice: the second pass only redoes essays that failed the first time
  python scripts/gpu_pipeline.py --workers "$WORKERS" --haiku-workers "$HAIKU_WORKERS" "$@" >> "$LOG" 2>&1 || return 1
  python scripts/gpu_pipeline.py --workers "$WORKERS" --haiku-workers "$HAIKU_WORKERS" "$@" >> "$LOG" 2>&1
}
enough() {         # enough FILE WANTED : at least half of the wanted essays must be in the file
  local have
  have=$(grep -c '"kind": "essay_done"' "$1" 2>/dev/null)
  say "$1 holds ${have:-0} essays (asked for $2)"
  [ "${have:-0}" -ge $(( $2 / 2 )) ]
}

rm -f run/FAILED
say "overnight chain started: $TRAIN_N training essays, $TEST_N test essays, $WORKERS essays at once"

if [ ! -f run/1.done ]; then
  say "stage 1: untrained grader on the test essays"
  start_server || fail "1 (server did not start)"
  pipeline --data data/ellipse/test_200.csv --n "$TEST_N" --out results/gpu_base.jsonl || fail 1
  enough results/gpu_base.jsonl "$TEST_N" || fail "1 (too few essays came through)"
  touch run/1.done
fi

if [ ! -f run/2.done ]; then
  say "stage 2: training data"
  curl -s -m 10 localhost:8000/v1/models 2>/dev/null | grep -q '"id"' || start_server || fail "2 (server did not start)"
  pipeline --data "$TRAIN_CSV" --n "$TRAIN_N" --out results/gpu_train.jsonl --no-placebo || fail 2
  enough results/gpu_train.jsonl "$TRAIN_N" || fail "2 (too few essays came through)"
  touch run/2.done
fi

if [ ! -f run/3.done ]; then
  say "stage 3: training"
  stop_server                                   # training needs the GPU to itself
  python scripts/build_train_data.py results/gpu_train.jsonl "$TRAIN_CSV" data/train/promise.jsonl >> "$LOG" 2>&1 || fail "3 (building the examples)"
  # One essay at a time, 16 essays per update: two at a time ran short of GPU memory in the rehearsal.
  python scripts/train_lora.py --train data/train/promise.jsonl --val data/train/promise.val.jsonl \
      --out adapters/promise_v1 --overwrite --batch-size 1 --grad-accum 16 >> "$LOG" 2>&1 || fail "3 (training)"
  [ -f adapters/promise_v1/adapter_config.json ] || fail "3 (no add-on was saved)"
  touch run/3.done
fi

if [ ! -f run/4.done ]; then
  say "stage 4: trained grader on the test essays"
  start_server adapters/promise_v1 || fail "4 (server did not start)"
  pipeline --data data/ellipse/test_200.csv --n "$TEST_N" --out results/gpu_trained.jsonl --suggest-model promise || fail 4
  enough results/gpu_trained.jsonl "$TEST_N" || fail "4 (too few essays came through)"
  touch run/4.done
fi

if [ ! -f run/5.done ]; then
  say "stage 5: report"
  BASE=results/gpu_base.jsonl
  TRAINED=results/gpu_trained.jsonl
  part() { echo; echo "##### $1"; shift; "$@" 2>&1 || echo "(this part of the report failed, see the lines above)"; }
  {
    part "UNTRAINED against TRAINED, same test essays" python scripts/compare_runs.py untrained="$BASE" trained="$TRAINED"
    part "SIMPLE RULES, learned on the training essays, tested on the untrained run" python scripts/simple_baselines.py results/gpu_train.jsonl "$BASE"
    part "UNTRAINED in detail" python scripts/baseline_report.py "$BASE"
    part "TRAINED in detail" python scripts/baseline_report.py "$TRAINED"
  } > results/overnight_report.txt 2>&1
  touch run/5.done
fi

stop_server
touch run/ALL.done
say "all stages finished"
