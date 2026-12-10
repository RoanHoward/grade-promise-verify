"""Print what went in and what came out for one test essay, from the saved run.

Run from the project folder:
    python3 demo/show.py          step by step: the input and the raw output of every step
    python3 demo/show.py raw      only the two untouched result records

Nothing is run again here. The numbers and replies are read from the files our run wrote
on Dec 1-2, 2026: results/gpu_base.jsonl (untrained grader) and results/gpu_trained.jsonl
(trained grader). The essay comes from data/ellipse/test_200.csv.
"""
import csv
import json
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ESSAY_ID = "A5326EDD0E3C"
TRAIT = "Grammar"
RUNS = [
    ("UNTRAINED GRADER", "results/gpu_base.jsonl",
     "python scripts/gpu_pipeline.py --data data/ellipse/test_200.csv --n 200 --out results/gpu_base.jsonl"),
    ("TRAINED GRADER (same essay, after fine-tuning the promise)", "results/gpu_trained.jsonl",
     "python scripts/gpu_pipeline.py --data data/ellipse/test_200.csv --n 200 --out results/gpu_trained.jsonl --suggest-model promise"),
]

COLOR = sys.stdout.isatty()
def bold(s):   return f"\033[1m{s}\033[0m" if COLOR else s
def blue(s):   return f"\033[1;34m{s}\033[0m" if COLOR else s
def orange(s): return f"\033[1;33m{s}\033[0m" if COLOR else s
def grey(s):   return f"\033[2m{s}\033[0m" if COLOR else s


def records(path):
    """The Grammar fix and the grader's full reply for our essay, from one result file."""
    fix = done = None
    for line in open(ROOT / path, encoding="utf-8"):
        r = json.loads(line)
        if r.get("essay_id") != ESSAY_ID:
            continue
        if r.get("kind") == "suggestion" and r.get("trait") == TRAIT:
            fix = r
        if r.get("kind") == "essay_done":
            done = r
    return fix, done


def essay_row():
    csv.field_size_limit(10 ** 9)
    for row in csv.DictReader(open(ROOT / "data/ellipse/test_200.csv", encoding="utf-8")):
        if row["text_id_kaggle"] == ESSAY_ID:
            return row


def raw():
    for name, path, _ in RUNS:
        fix, _ = records(path)
        print(bold(f"# {path}   ({name.lower()})"))
        print(json.dumps(fix, indent=2, ensure_ascii=False))
        print()


def steps():
    row = essay_row()
    essay = " ".join(row["full_text"].split())
    words = essay.split()
    print(bold("INPUT  one test essay") + grey(f"   ELLIPSE {ESSAY_ID}, topic: {row['prompt']}, {len(words)} words"))
    print(textwrap.indent(textwrap.fill(" ".join(words[:75]) + " ...", 96), "  "))
    print()
    for name, path, command in RUNS:
        fix, done = records(path)
        gain = fix["after"][TRAIT] - fix["before"][TRAIT]
        print(bold("=" * 98))
        print(bold(name))
        print(grey("$ " + command))
        print()
        print(bold("1  grader scores the essay"))
        print("   " + json.dumps(fix["before"]))
        print(bold("2  grader suggests three fixes, each with a promise") + grey("   (its reply, as written)"))
        print(textwrap.indent(done["suggest_reply"].strip(), "   "))
        print(bold(f"3  reviser applies the {TRAIT} fix") + grey(f"   ({len(fix['edits'])} edits, validator: followed = {str(fix['followed']).lower()})"))
        for e in fix["edits"]:
            print("   " + json.dumps(e["old"], ensure_ascii=False) + "  ->  " + json.dumps(e["new"], ensure_ascii=False))
        print(bold("4  same grader scores the revised essay, blind"))
        print("   " + json.dumps(fix["after"]))
        print()
        print("   promise as written  " + blue(f"{fix['promised_gain']:+.2f}"))
        print("   promise, weighted   " + blue(f"{fix['promise_avg']:+.2f}"))
        print("   real gain           " + orange(f"{gain:+.2f}") + grey(f"   ({TRAIT} {fix['before'][TRAIT]} -> {fix['after'][TRAIT]})"))
        print()


if __name__ == "__main__":
    print(grey("Saved output of our run of Dec 1-2, 2026. Nothing is run again here."))
    print()
    if len(sys.argv) > 1 and sys.argv[1] == "raw":
        raw()
    else:
        steps()
