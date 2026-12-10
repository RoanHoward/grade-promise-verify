"""The promise test on the rented GPU, many essays at once.

It does exactly what the Mac run does for each essay (see run_essay in
design_test.py): score, three suggestions with promises, Haiku revises and
checks, score again, placebos. Many essays are worked on side by side, because
the GPU server can answer many requests at once.

Two additions since the overnight run of Dec 1 (both can be switched off):
  - The grader promises in steps of 0.05, and each promise is also read as a weighted
    average of the model's chances ("promise_avg" in the records).
  - All the fixes of an essay are also applied together and scored once ("bundle" records).

Run from the project folder, with the server already started (bash scripts/gpu_serve.sh):

    # the untrained grader on test essays 1 to 200
    python scripts/gpu_pipeline.py --data data/ellipse/test_200.csv --n 200 --out results/gpu_base.jsonl

    # training data: no placebos needed
    python scripts/gpu_pipeline.py --data data/ellipse/download/ELLIPSE_Final_github_train.csv \
        --n 4000 --out results/gpu_train.jsonl --no-placebo

    # the trained grader: the adapter writes the suggestions, the base model still scores
    python scripts/gpu_pipeline.py --data data/ellipse/test_200.csv --n 200 --out results/gpu_trained.jsonl \
        --suggest-model promise

Records go to the --out file, one line each, in the same form as the Mac runs.
If the run stops, run the same command again: finished essays are skipped. Running
again with a bigger --n adds the extra essays to the same file.
"""

import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import claude_roles as haiku
from common import ROOT, read_csv
from design_test import run_essay
from gpu_llm import GpuLLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--start", type=int, default=0, help="skip this many essays at the top of the file")
    ap.add_argument("--n", type=int, required=True, help="how many essays to run")
    ap.add_argument("--tag", default="gpu_run")
    ap.add_argument("--out", default=None, help="results file to write to and resume from (default: results/<tag>_<n>.jsonl)")
    ap.add_argument("--suggest-model", default=None, help="name of the served model that writes the suggestions (default: the base model)")
    ap.add_argument("--no-placebo", action="store_true")
    ap.add_argument("--promise-step", type=float, default=0.05,
                    help="steps the grader is asked to promise in; the promise is then also read as a weighted average. 0 = the old way (steps of 0.1, written number only)")
    ap.add_argument("--no-bundle", action="store_true", help="skip the extra scoring of all fixes applied together")
    ap.add_argument("--workers", type=int, default=16, help="essays worked on at once")
    ap.add_argument("--haiku-workers", type=int, default=24, help="Haiku calls at once")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    args = ap.parse_args()

    # Never run the six essays that the scorer is shown as examples.
    examples = {ex["id"] for ex in json.loads((ROOT / "prompts/score_examples.json").read_text(encoding="utf-8"))}
    essays = [r for r in read_csv(args.data) if r["text_id_kaggle"] not in examples][args.start: args.start + args.n]
    out_path = ROOT / (args.out or f"results/{args.tag}_{len(essays)}.jsonl")
    out_path.parent.mkdir(exist_ok=True)

    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "essay_done":
                done.add(r["essay_id"])
    todo = [r for r in essays if r["text_id_kaggle"] not in done]
    print(f"{len(essays)} essays, {len(done)} already done, {len(todo)} to do -> {out_path}", flush=True)

    llm = GpuLLM(args.url)                                        # the ruler: always the base model
    suggester = llm.with_model(args.suggest_model) if args.suggest_model else llm
    haiku_pool = ThreadPoolExecutor(max_workers=args.haiku_workers)
    placebos = () if args.no_placebo else ("reword", "synonym")
    write_lock = threading.Lock()
    t0, finished, failed = time.time(), 0, 0

    promise_step = args.promise_step or None

    def work(row):
        return run_essay(llm, suggester, haiku_pool, "fine", ["free"], row, placebos=placebos,
                         promise_step=promise_step, bundle=not args.no_bundle)

    with open(out_path, "a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(work, row): row for row in todo}
        for future in as_completed(futures):
            try:
                records = future.result()
            except Exception as e:           # one bad essay must not stop the night
                failed += 1
                print(f"   essay {futures[future]['text_id_kaggle']} failed: {e}", flush=True)
                continue
            with write_lock:
                for r in records:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
            finished += 1
            if finished % 10 == 0 or finished == len(todo):
                rate = (time.time() - t0) / finished
                left = (len(todo) - finished - failed) * rate / 60
                print(f"{finished}/{len(todo)} done, {failed} failed, {rate:.1f}s per essay, about {left:.0f} min left", flush=True)

    u = haiku.usage
    cost = u["input_tokens"] / 1e6 * 0.10 + u["output_tokens"] / 1e6 * 0.50
    print(f"\nHaiku: {u['calls']} calls, {u['failed']} failed, about ${cost:.2f}")
    print(f"Finished {finished} essays in {(time.time() - t0) / 60:.1f} min ({failed} failed). Saved to {out_path}")


if __name__ == "__main__":
    main()
