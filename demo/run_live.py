"""Run the real pipeline on ONE essay, on this Mac, and print every step as it happens.

From the project folder:
    .venv/bin/python demo/run_live.py                 the demo essay, untrained grader, small model
    .venv/bin/python demo/run_live.py --full          untrained grader, full-size model
    .venv/bin/python demo/run_live.py --trained       TRAINED grader, full-size model
    .venv/bin/python demo/run_live.py --essay <id>    another test essay (text_id_kaggle)

What really runs here:
  1. the grader (Qwen3.5-9B) scores the essay
  2. the grader suggests three fixes, each with a promise (the overnight prompt, steps of 0.05)
  3. Claude Haiku 5.5 applies ONE of the fixes and a second Haiku call checks the edits
  4. the grader scores the revised essay, blind
It uses the same code as the big run (scripts/common.py, scripts/design_test.py).

Three ways to run it:
  (no flag)   the small 4-bit copy of the model (about 6 GB). Quick, but its numbers differ
              from the saved results, which came from the full-size model.
  --full      the full-size copy (about 19 GB), the same weights the rented GPU ran.
  --trained   the full-size copy plus the trained add-on (adapters/promise_v1_mlx). The add-on
              writes the suggestions and promises in step 2. Steps 1 and 4, the scoring, always
              use the untrained model, exactly as in the big run.

Each promise is shown two ways: as the grader wrote it, and as the weighted reading (the average
of every number it considered, weighted by how likely it found each one).
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")   # no download bar on screen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

BOLD, DIM, BLUE, ORANGE, END = ("\033[1m", "\033[2m", "\033[1;34m", "\033[1;33m", "\033[0m") if sys.stdout.isatty() else ("",) * 5


def say(text=""):
    print(text, flush=True)


def step(number, text):
    say(f"\n{BOLD}{number}  {text}{END}")
    return time.time()


def took(t0):
    say(f"{DIM}   ({time.time() - t0:.0f} seconds){END}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--essay", default="A5326EDD0E3C", help="text_id_kaggle of a test essay")
    ap.add_argument("--trait", default="Grammar", help="which of the three fixes to apply, if the grader suggests it")
    ap.add_argument("--full", action="store_true", help="use the full-size model (about 19 GB), untrained")
    ap.add_argument("--trained", action="store_true", help="use the full-size model with the trained add-on")
    args = ap.parse_args()

    csv.field_size_limit(10 ** 9)
    rows = [r for r in csv.DictReader(open(ROOT / "data/ellipse/test_200.csv", encoding="utf-8")) if r["text_id_kaggle"] == args.essay]
    if not rows:
        sys.exit(f"No test essay with the id {args.essay}")
    topic, essay = rows[0]["prompt"], rows[0]["full_text"]
    words = essay.split()

    say(f"{BOLD}GRADE, PROMISE, VERIFY: one essay through the pipeline, live{END}")
    say(f"{DIM}essay {args.essay} from the ELLIPSE test set, topic: {topic}, {len(words)} words{END}")
    say("   " + " ".join(words[:45]) + " ...")

    from common import ADAPTER_MLX, LLM, MODEL_FULL, essay_message, parse_json, score_essay, suggest_system
    from design_test import prepare
    if args.trained:
        if not (ADAPTER_MLX / "adapters.safetensors").exists():
            sys.exit("The trained add-on is not on this Mac yet. Get it with:  sh scripts/get_adapter.sh")
        t0 = step(0, "Loading the grader: Qwen3.5-9B, full size, with the TRAINED add-on, on this Mac")
        llm = LLM(MODEL_FULL, adapter=ADAPTER_MLX)     # llm itself keeps the add-on off: the ruler
        grader = llm.trained()                         # the add-on on: writes the promises
    elif args.full:
        t0 = step(0, "Loading the grader: Qwen3.5-9B, full size, untrained, on this Mac")
        llm = grader = LLM(MODEL_FULL)
    else:
        t0 = step(0, "Loading the grader: Qwen3.5-9B, small copy, untrained, on this Mac")
        llm = grader = LLM()
    took(t0)

    t0 = step(1, "The grader scores the essay  (7 traits, temperature 0)")
    before, _ = score_essay(llm, topic, essay, scale="fine")
    if before is None:
        sys.exit("The grader's scores could not be read. Run it again.")
    say("   " + json.dumps(before))
    took(t0)

    who = "The TRAINED grader" if args.trained else "The grader"
    t0 = step(2, f"{who} suggests three fixes, each with a promise")
    messages = [{"role": "system", "content": suggest_system("free", "fine", 0.05)},
                {"role": "user", "content": essay_message(topic, essay) + "\n\nYour scores: " + json.dumps(before)}]
    reply, weighted = grader.chat_with_numbers(messages, max_tokens=900, key="promised_gain")
    data = parse_json(reply) or {}
    listed = data.get("suggestions") if isinstance(data.get("suggestions"), list) else []
    if len(weighted) != len(listed):          # cannot tell which reading belongs to which fix
        weighted = [None] * len(listed)
    fixes = [dict(s, weighted=w) for s, w in zip(listed, weighted)
             if isinstance(s, dict) and {"trait", "action", "promised_gain"} <= set(s)]
    if not fixes:
        say(reply)
        sys.exit("The grader's reply could not be read. Run it again.")
    for s in fixes:
        reading = f"{s['weighted']:+.2f}" if s["weighted"] is not None else " n/a "
        say(f"   {s['trait']:<12} promise as written {BLUE}{float(s['promised_gain']):+.2f}{END}, "
            f"weighted {BLUE}{reading}{END}   {s['action']}")
    took(t0)

    chosen = next((s for s in fixes if str(s["trait"]).strip().title() == args.trait), fixes[0])
    trait, promise = str(chosen["trait"]).strip().title(), float(chosen["promised_gain"])
    reading = chosen["weighted"]

    t0 = step(3, f"The reviser applies the {trait} fix only  (Claude Haiku 5.5; it sees no scores and no promise)")
    revised, notes = prepare("free", {"trait": trait, "changes": [str(chosen["action"]).strip()], "promised_gain": promise}, essay)
    if revised is None:
        sys.exit("   The fix could not be applied: " + str(notes.get("why")))
    for e in notes["edits"]:
        say("   " + json.dumps(e["old"], ensure_ascii=False) + "  ->  " + json.dumps(e["new"], ensure_ascii=False))
    say(f"{DIM}   validator: {notes['edits_kept']} of {notes['edits_listed']} edits kept, fix followed = {str(notes['followed']).lower()}{END}")
    took(t0)

    t0 = step(4, "The same grader scores the revised essay, blind  (no fix, no promise, no earlier scores)")
    after, _ = score_essay(llm, topic, revised, scale="fine")
    if after is None:
        sys.exit("The grader's scores could not be read. Run it again.")
    say("   " + json.dumps(after))
    took(t0)

    gain = after[trait] - before[trait]
    say(f"\n{BOLD}RESULT for the {trait} fix{END}")
    say(f"   promise as written  {BLUE}{promise:+.2f}{END}")
    if reading is not None:
        say(f"   promise, weighted   {BLUE}{reading:+.2f}{END}")
    say(f"   real gain           {ORANGE}{gain:+.2f}{END}   {DIM}({trait} {before[trait]} -> {after[trait]}){END}")
    if reading is not None:
        say(f"   gap between the weighted promise and the real gain: {abs(reading - gain):.2f}")
    if not args.trained:
        if gain > 0 and promise > gain:
            say(f"   The grader promised {promise / gain:.0f} times the gain it then gave.")
        elif promise > gain:
            say("   The grader promised a gain and gave none.")


if __name__ == "__main__":
    main()
