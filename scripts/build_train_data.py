"""Build the training data that teaches the grader to keep its promises.

Run from the project folder:
    python3 scripts/build_train_data.py results/gpu_train.jsonl data/ellipse/download/ELLIPSE_Final_github_train.csv data/train/promise.jsonl
    python3 scripts/build_train_data.py <records.jsonl> <essays.csv> <out.jsonl> --val-share 0.05

The idea (from the CREDIT paper): keep the grader's own three suggestions word
for word, but replace each promised gain with the gain we actually measured
(score after the revision minus score before, on the suggested trait). Then we
fine-tune the grader on these corrected answers, so next time its promises are
closer to the truth.

For every essay whose three suggestions were all scored again, this writes ONE
chat example: the exact system and user messages the grader saw when it wrote
its suggestions, and the corrected answer as the assistant message.

The corrected answer is the grader's own reply, character for character, with
only the three promised numbers swapped (the pipeline saves that reply in the
"essay_done" record). If the reply is missing or does not line up with the three
suggestions, the answer is written out again in the layout the grader uses.

Promises are in steps of 0.05 with two decimals (0.00, 0.05, 0.10 ...), the same
form the grader is asked for in the overnight setup. Only the single fixes are
used; the "bundle" records (all fixes together) are ignored.

Output: <out.jsonl> (training) and <out>.val.jsonl (validation), one
{"essay_id", "messages": [...]} per line. Standard library only.
"""

import argparse
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from common import essay_message, parse_json, suggest_system

SEED = 42   # fixed, so the train / validation split is the same every time
NUMBER_AFTER_KEY = re.compile(r'("promised_gain"\s*:\s*)(-?[0-9]+(?:\.[0-9]+)?)')

csv.field_size_limit(10**9)


def measured_gain(record, step):
    """Real gain on the target trait, rounded to the promise step, never below 0."""
    trait = record["trait"]
    gain = record["after"][trait] - record["before"][trait]
    gain = round(round(gain / step) * step, 2)
    return max(0.0, gain) + 0.0   # "+ 0.0" turns -0.0 into 0.0


def show(gain, step):
    """The number as the grader is asked to write it."""
    return f"{gain:.2f}" if step < 0.1 else f"{gain:.1f}"


def relabel_reply(reply, records, gains, step):
    """The grader's own reply with only the promised numbers swapped. None if it does not line up."""
    if not reply:
        return None
    data = parse_json(reply)
    items = data.get("suggestions") if isinstance(data, dict) else None
    if not isinstance(items, list) or len(items) != len(records):
        return None
    for item, r in zip(items, records):
        try:
            if str(item["trait"]).strip().title() != r["trait"] or str(item["action"]).strip() != r["changes"][0]:
                return None
        except (KeyError, TypeError):
            return None
    if len(NUMBER_AFTER_KEY.findall(reply)) != len(records):
        return None
    labels = iter(gains)
    return NUMBER_AFTER_KEY.sub(lambda m: m.group(1) + show(next(labels), step), reply)


def rebuilt_answer(records, gains, step):
    """The answer written out again, in the layout the grader uses (one item per line, two spaces)."""
    marks = [f"@@GAIN{i}@@" for i in range(len(records))]
    body = {"suggestions": [{"trait": r["trait"], "action": r["changes"][0], "promised_gain": m}
                            for r, m in zip(records, marks)]}
    text = json.dumps(body, indent=2, ensure_ascii=False)
    for m, g in zip(marks, gains):
        text = text.replace(f'"{m}"', show(g, step))
    return text


def read_essays(path):
    """essay id -> (topic, essay text)"""
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return {row["text_id_kaggle"]: (row["prompt"], row["full_text"]) for row in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records", help="results file, e.g. results/gpu_train.jsonl")
    ap.add_argument("essays", help="CSV with text_id_kaggle, prompt, full_text")
    ap.add_argument("out", help="where to write the training examples (.jsonl)")
    ap.add_argument("--val-share", type=float, default=0.05, help="share of essays kept for validation")
    ap.add_argument("--zero-ratio", type=float, default=1.0,
                    help="keep at most this many no-gain essays per essay that has a gain (-1 keeps all)")
    ap.add_argument("--promise-step", type=float, default=0.05,
                    help="0.05: the overnight setup. 0.1: the setup up to Dec 1 (steps of 0.1, one decimal)")
    args = ap.parse_args()
    step = args.promise_step
    old_way = step >= 0.1

    essays = read_essays(args.essays)

    # 1. Collect the suggestions per essay, in the order they were written, and the
    #    grader's reply. Only the setup the prompt matches: fine scale, free design.
    by_essay, replies = {}, {}
    with open(args.records, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("kind") == "suggestion" and r.get("scale") == "fine" and r.get("design") == "free":
                by_essay.setdefault(r["essay_id"], []).append(r)
            elif r.get("kind") == "essay_done" and r.get("suggest_reply"):
                replies[r["essay_id"]] = r["suggest_reply"]

    # 2. Build one example per essay with three rescored suggestions.
    system = suggest_system("free", "fine", None if old_way else step)
    examples, skipped, missing, own_words = [], 0, 0, 0
    promised, relabelled = [], []
    for essay_id, records in by_essay.items():
        if len(records) != 3 or any(r["status"] != "rescored" for r in records):
            skipped += 1
            continue
        if essay_id not in essays:
            missing += 1
            continue
        topic, essay = essays[essay_id]
        before = records[0]["before"]   # the same first scores for all three suggestions
        user = essay_message(topic, essay) + "\n\nYour scores: " + json.dumps(before)

        gains = [measured_gain(r, step) for r in records]
        promised += [r["promised_gain"] for r in records]
        relabelled += gains
        answer = relabel_reply(replies.get(essay_id), records, gains, step)
        if answer is not None:
            own_words += 1
        else:
            answer = rebuilt_answer(records, gains, step)

        examples.append({"essay_id": essay_id, "gains": gains, "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]})

    # 2b. Balance. Many measured gains are 0. If nearly every example says "0, 0, 0",
    #     the grader could learn to always promise 0 and never look at the essay.
    #     So we keep every essay that has at least one real gain, and at most the
    #     same number of essays where all three gains are 0 (CREDIT balanced its data too).
    random.Random(SEED).shuffle(examples)
    some_gain = [e for e in examples if any(g > 0 for g in e["gains"])]
    all_zero = [e for e in examples if not any(g > 0 for g in e["gains"])]
    keep_zero = all_zero[: int(len(some_gain) * args.zero_ratio)] if args.zero_ratio >= 0 else all_zero
    print(f"Essays with at least one real gain: {len(some_gain)}. Essays with no gain at all: {len(all_zero)}, kept {len(keep_zero)}.")
    examples = some_gain + keep_zero

    # 3. Split by essay into train and validation, with a fixed seed.
    random.Random(SEED).shuffle(examples)
    n_val = round(len(examples) * args.val_share)
    if args.val_share > 0 and len(examples) > 1:
        n_val = max(1, n_val)
    val, train = examples[:n_val], examples[n_val:]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    val_path = out.with_suffix(".val.jsonl")
    for path, rows in ((out, train), (val_path, val)):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps({"essay_id": row["essay_id"], "messages": row["messages"]}, ensure_ascii=False) + "\n")

    # 4. Short summary.
    print(f"Essays with suggestions: {len(by_essay)}")
    print(f"Skipped (fewer than three rescored suggestions): {skipped}")
    if missing:
        print(f"Skipped (essay not found in the CSV): {missing}")
    print(f"Answers kept in the grader's own words, numbers swapped: {own_words}. Written out again: {len(some_gain) + len(all_zero) - own_words}.")
    print(f"Examples written: {len(train)} train -> {out}, {len(val)} validation -> {val_path}")
    if relabelled:
        print(f"Average original promise:  {sum(promised) / len(promised):+.3f}")
        print(f"Average relabelled gain:   {sum(relabelled) / len(relabelled):+.3f}")
        kept = [g for e in examples for g in e["gains"]]
        zero_all = sum(1 for g in relabelled if g == 0) / len(relabelled)
        zero_kept = sum(1 for g in kept if g == 0) / len(kept) if kept else float("nan")
        print(f"Share of zero labels: {zero_all:.0%} of all measured gains, {zero_kept:.0%} in the examples written")
        counts = Counter(kept)
        print("Labels in the examples written (value: count):")
        for value in sorted(counts):
            print(f"  {show(value, step)}: {counts[value]}")


if __name__ == "__main__":
    main()
