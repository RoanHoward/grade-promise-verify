"""The main loop: does the grader keep its promise?

Run from the project folder:
    .venv/bin/python scripts/loop.py --n 20

For each essay:
  1. Score it                       (job A, the ruler in common.py)
  2. Ask for three suggestions, each with a promised gain    (job B)
  3. For each suggestion:
       a. the reviser lists exact text changes (old text -> new text)
       b. the validator looks at every change, in one call for the whole list,
          and says keep (it does only what the suggestion asks) or drop
          (it fixes something else, or mixes in another kind of fix).
          It also says whether the kept changes, together, carry out the suggestion.
       c. this code applies only the kept changes; the rest of the essay stays untouched
       d. the ruler scores the revised essay.
          If no change was kept, the revision is saved as "no_valid_revision"
          and is not scored again: there is no fair test of the promise.
  4. Placebo: three sentences are reworded without making them better.
     It shows how much a score moves when nothing was meant to improve.
     The placebo has no validator step.

The reviser and the validator never see the scores or the promised gain.
Every record is saved as one line in results/loop_<tag>_<n>.jsonl.
If the run stops, run the same command again: finished essays are skipped.
"""

import argparse
import difflib
import json
import re
import time

from common import LLM, ROOT, SIX, essay_message, parse_json, parse_objects, read_csv, read_prompt, score_essay


def suggest(llm, topic, essay, scores):
    """Job B. Returns a list of {trait, action, promised_gain} and the raw reply."""
    system = read_prompt("suggest_system.txt").replace("{rubric}", read_prompt("rubric.md"))
    user = essay_message(topic, essay) + "\n\nYour scores: " + json.dumps(scores)
    reply = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}], max_tokens=400)
    data = parse_json(reply) or {}
    items = data.get("suggestions") if isinstance(data.get("suggestions"), list) else []
    good = []
    for s in items:
        try:
            trait = str(s["trait"]).strip().title()
            action = str(s["action"]).strip()
            gain = round(float(s["promised_gain"]) * 2) / 2
        except (KeyError, TypeError, ValueError):
            continue
        if trait in SIX and action and gain >= 0.5:
            good.append({"trait": trait, "action": action, "promised_gain": gain})
    return good[:3], reply


def get_edits(llm, system_file, user):
    """Ask the model for a list of {old, new} text changes."""
    reply = llm.chat([{"role": "system", "content": read_prompt(system_file)}, {"role": "user", "content": user}], max_tokens=1200)
    items = parse_objects(reply, "old")
    edits = []
    for e in items:
        if isinstance(e, dict) and isinstance(e.get("old"), str) and isinstance(e.get("new"), str):
            if e["old"] and e["old"] != e["new"]:
                edits.append({"old": e["old"], "new": e["new"]})
    return edits


def apply_edits(essay, edits):
    """Make each change once, only where the old text is found exactly. Returns the new essay and the changes that were made."""
    made = []
    for e in edits:
        if e["old"] in essay:
            essay = essay.replace(e["old"], e["new"], 1)
            made.append(e)
    return essay, made


def validate(llm, suggestion, changes):
    """One call for the whole list of changes.

    Returns (keep, followed, parsed, reply). keep[i] is True, False, or None when
    the reply gave no clear decision for change i; the caller treats None as drop.
    parsed is False when the reply was not one complete JSON object (cut off or broken).
    """
    # json.dumps adds the quotes and escapes any quote or line break inside the essay text.
    lines = "\n".join(f"[{i}] {json.dumps(c['old'], ensure_ascii=False)} -> {json.dumps(c['new'], ensure_ascii=False)}"
                      for i, c in enumerate(changes))
    user = f"Suggestion ({suggestion['trait']}): {suggestion['action']}\n\nChanges:\n{lines}"
    # A decision takes about 12 to 18 tokens. No cap on the number of changes: the room grows with the list,
    # with spare room in case the model spreads the JSON over several lines.
    reply = llm.chat([{"role": "system", "content": read_prompt("validate_system.txt")}, {"role": "user", "content": user}],
                     max_tokens=64 + 24 * len(changes))
    data = parse_json(reply)
    parsed = isinstance(data, dict) and isinstance(data.get("decisions"), list)
    if parsed:
        items = data["decisions"]
    else:
        items = parse_objects(reply, "index")   # the reply was cut off or broken: read each complete decision
    keep = [None] * len(changes)
    for d in items:
        if not isinstance(d, dict):
            continue
        i, k = d.get("index"), d.get("keep")
        # Small models sometimes write "0" for 0, or "true" / "keep" for true.
        if isinstance(i, str) and i.strip().isdigit():
            i = int(i)
        if isinstance(k, str) and k.strip().lower() in ("true", "keep", "false", "drop"):
            k = k.strip().lower() in ("true", "keep")
        # bool is a kind of int in Python, so rule it out for the index.
        if isinstance(i, int) and not isinstance(i, bool) and 0 <= i < len(changes) and keep[i] is None and isinstance(k, bool):
            keep[i] = k
    if isinstance(data, dict) and "followed" in data:
        followed = data["followed"] is True
    else:
        followed = re.search(r'"followed"\s*:\s*true', reply) is not None
    return keep, followed, parsed, reply


def how_similar(a, b):
    """Share of words the two texts have in common, in order. 1.0 means identical."""
    return round(difflib.SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio(), 3)


def revise_one(llm, topic, essay, before, s):
    """Reviser, then validator, then apply the kept changes, then score again. Returns one record."""
    edits = get_edits(llm, "revise_system.txt", f"Suggestion ({s['trait']}): {s['action']}\n\nEssay:\n{essay}")

    # A change whose old text is not in the essay cannot be applied, so the validator does not see it.
    found = [e for e in edits if e["old"] in essay]
    keep, followed, parsed, raw = validate(llm, s, found) if found else ([], False, None, None)

    changes, kept, n = [], [], 0
    for e in edits:
        c = {"old": e["old"], "new": e["new"], "found": e["old"] in essay}
        if c["found"]:
            c["index"] = n                      # the number the validator saw
            c["keep"] = keep[n] is True
            if keep[n] is None:
                c["no_decision"] = True         # no clear answer from the validator: dropped
            if c["keep"]:
                kept.append(e)
            n += 1
        changes.append(c)

    # "followed" is about the kept changes, so it cannot be true when none were kept.
    followed = followed and bool(kept)
    revised, made = apply_edits(essay, kept)
    made_ids = {id(e) for e in made}
    for c, e in zip(changes, edits):
        c["applied"] = id(e) in made_ids

    record = {
        "essay_id": None, "kind": "suggestion", **s,
        "edits_listed": len(edits), "n_not_found": len(edits) - len(found),
        "n_kept": len(kept), "n_dropped": len(found) - len(kept),
        "n_no_decision": sum(k is None for k in keep),
        "edits_made": len(made), "followed": followed, "validator_parsed": parsed,
        "similarity": how_similar(essay, revised), "before": before,
    }
    if made:
        record["after"], _ = score_essay(llm, topic, revised)
        record["status"] = "rescored" if record["after"] else "second_score_unusable"
    else:
        record["status"] = "no_valid_revision"
        record["why"] = ("the reviser listed no changes" if not edits
                         else "no listed change was found in the essay" if not found
                         else "the validator reply could not be read" if all(k is None for k in keep)
                         else "the validator kept no change" if not kept
                         else "no kept change could be applied")
        record["after"] = None
    record["changes"] = changes
    record["edits"] = made
    record["validate_raw"] = raw
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ellipse/test_200.csv")
    ap.add_argument("--n", type=int, default=20, help="how many essays to run")
    ap.add_argument("--tag", default="perchange", help="output file is results/loop_<tag>_<n>.jsonl")
    args = ap.parse_args()

    essays = read_csv(args.data)[: args.n]
    out_path = ROOT / f"results/loop_{args.tag}_{len(essays)}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    done = set()
    if out_path.exists():
        done = {json.loads(line)["essay_id"] for line in out_path.read_text(encoding="utf-8").splitlines() if line}

    llm = LLM()
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as out:
        for i, row in enumerate(essays, start=1):
            essay_id, topic, essay = row["text_id_kaggle"], row["prompt"], row["full_text"]
            if essay_id in done:
                continue
            records = []

            before, _ = score_essay(llm, topic, essay)
            if before is None:
                records.append({"essay_id": essay_id, "kind": "failed", "why": "first score unusable"})
            else:
                suggestions, raw = suggest(llm, topic, essay, before)
                if not suggestions:
                    records.append({"essay_id": essay_id, "kind": "failed", "why": "no usable suggestions", "raw": raw})

                for s in suggestions:
                    record = revise_one(llm, topic, essay, before, s)
                    record["essay_id"] = essay_id
                    records.append(record)

                edits = get_edits(llm, "placebo_system.txt", f"Essay:\n{essay}")
                revised, made = apply_edits(essay, edits)
                after = score_essay(llm, topic, revised)[0] if made else None
                records.append({
                    "essay_id": essay_id, "kind": "placebo",
                    "edits_listed": len(edits), "edits_made": len(made),
                    "similarity": how_similar(essay, revised),
                    "before": before, "after": after, "edits": made,
                })

            # Write all of an essay's records together, so a stopped run never leaves half an essay.
            for r in records:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()
            print(f"{i}/{len(essays)} done  ({time.time() - t0:.0f}s so far)", flush=True)

    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
