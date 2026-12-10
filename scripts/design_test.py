"""Design test: which way of asking for suggestions gives the clearest signal?

Run from the project folder:
    .venv/bin/python scripts/design_test.py --n 10
    python3 scripts/design_report.py results/design_test_10.jsonl

It compares, on the same essays:

  Suggestion designs
    free      one kind of change; the reviser makes as few edits as possible (at most 15)
    thorough  the same suggestions as free; the reviser fixes EVERY place they apply
    one       exactly ONE specific change
    three     exactly THREE specific changes

  Two score scales
    half     1 to 5 in half points (the ruler used so far)
    decimal  1 to 5 to one decimal place

Who does what
    Qwen (local, temperature 0): scores the essay, writes the suggestions and
        the promised gain, and scores the revised essay.
    Claude Haiku: makes the edits, checks the edits, and makes the placebo.
        Haiku never sees a score or a promised gain.

Rules
    free, thorough: Haiku lists edits, Haiku keeps or drops each one, the kept ones are applied.
    one, three:  all or nothing. Every named change must be made and pass the
                 check, or the suggestion is set aside and not scored again.

Essays come from data/ellipse/dev_10.csv, never from the 200 test essays.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor

import claude_roles as haiku
from common import LLM, ROOT, SCALES, SIX, STEP_RULE, essay_message, parse_json, read_csv, read_prompt, score_essay, suggest_system
from loop import apply_edits, how_similar

DESIGNS = ["free", "one", "three"]
def suggest(llm, design, scale, topic, essay, scores, promise_step=None):
    """Qwen writes three suggestions for one design. Returns a list of dicts."""
    return suggest_with_reply(llm, design, scale, topic, essay, scores, promise_step)[0]


def suggest_with_reply(llm, design, scale, topic, essay, scores, promise_step=None):
    """The suggestions, and the grader's reply exactly as it wrote it.

    promise_step=None is the setup used up to Dec 1: the promise uses the steps of
    the score scale and only the written number is kept.
    promise_step=0.05 is the overnight setup: the grader is asked for steps of 0.05
    with two decimals, and each suggestion also gets "promise_avg", the promise read
    as a weighted average of the model's chances (None if it could not be read).
    """
    # "thorough" asks for suggestions exactly as "free" does. Only the reviser differs.
    design = "free" if design == "thorough" else design
    system = suggest_system(design, scale, promise_step)
    user = essay_message(topic, essay) + "\n\nYour scores: " + json.dumps(scores)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    averages = None
    if promise_step is not None and hasattr(llm, "chat_with_numbers"):
        reply, averages = llm.chat_with_numbers(messages, max_tokens=900, key="promised_gain")
    else:
        reply = llm.chat(messages, max_tokens=900)
    data = parse_json(reply) or {}
    items = data.get("suggestions") if isinstance(data.get("suggestions"), list) else []
    # The weighted values are matched to the suggestions by position. If the two
    # counts differ we cannot tell which belongs to which, so none is used.
    if averages is None or len(averages) != len(items):
        averages = [None] * len(items)
    step = promise_step if promise_step is not None else SCALES[scale]["step"]
    good = []
    for s, average in zip(items, averages):
        try:
            trait = str(s["trait"]).strip().title()
            gain = round(round(float(s["promised_gain"]) / step) * step, 2)
            if design == "free":
                changes = [str(s["action"]).strip()]
            elif design == "one":
                changes = [str(s["change"]).strip()]
            else:
                changes = [str(c).strip() for c in s["changes"]]
        except (KeyError, TypeError, ValueError):
            continue
        right_count = len(changes) == (3 if design == "three" else 1)
        if trait in SIX and right_count and all(changes) and 0 <= gain <= 4:
            entry = {"trait": trait, "changes": changes, "promised_gain": gain}
            if promise_step is not None:
                entry["promise_avg"] = round(average, 4) if average is not None else None
                entry["promise_step"] = promise_step
            good.append(entry)
    return good[:3], reply


def prepare(design, s, essay):
    """Haiku revises and checks one suggestion. Returns the revised essay (or None) and notes."""
    if design in ("free", "thorough"):
        edits = haiku.revise_free(s["trait"], s["changes"][0], essay, thorough=(design == "thorough"))
        if edits is None:
            return None, {"why": "Haiku reviser call failed"}
        found = [e for e in edits if e["old"] in essay]
        if not found:
            return None, {"why": "no listed edit was found in the essay", "edits_listed": len(edits)}
        keep, followed = haiku.validate_free(s["trait"], s["changes"][0], found)
        if keep is None:
            return None, {"why": "Haiku validator call failed"}
        kept = [e for e, k in zip(found, keep) if k]
        revised, made = apply_edits(essay, kept)
        notes = {"edits_listed": len(edits), "edits_kept": len(kept), "edits_made": len(made),
                 "followed": bool(followed and made), "edits": made}
        if not made:
            return None, {**notes, "why": "the validator kept no edit"}
        return revised, notes

    # one / three: all or nothing
    changes = s["changes"]
    entries = haiku.revise_exact(changes, essay)
    if entries is None:
        return None, {"why": "Haiku reviser call failed"}
    by_number = {e["change"]: e for e in entries}
    edits = []
    for i in range(1, len(changes) + 1):
        e = by_number.get(i)
        if e is None or not e["possible"] or not e["old"] or e["old"] == e["new"]:
            return None, {"why": f"the reviser could not make change {i}"}
        if e["old"] not in essay:
            return None, {"why": f"the text for change {i} was not found in the essay"}
        edits.append({"old": e["old"], "new": e["new"]})
    keep = haiku.validate_exact(changes, edits)
    if keep is None:
        return None, {"why": "Haiku validator call failed"}
    if not all(keep):
        return None, {"why": "the validator rejected an edit", "edits": edits}
    revised, made = apply_edits(essay, edits)
    if len(made) != len(edits):
        return None, {"why": "an edit could not be applied after an earlier one", "edits": edits}
    return revised, {"edits_listed": len(edits), "edits_kept": len(edits), "edits_made": len(made),
                     "followed": True, "edits": made}


def run_essay(llm, suggester, pool, scale, designs, row, placebos=("reword", "synonym"), promise_step=None, bundle=False):
    """The whole loop for one essay. Returns its records, ending with an "essay_done" record.

    llm        scores the essay (the ruler). It is never the trained model.
    suggester  writes the suggestions and the promises. On the Mac this is the same
               model as llm. On the GPU it can be the trained version of the grader.
    pool       runs the Haiku calls for the essay's suggestions side by side.
    promise_step  None: promises as up to Dec 1. 0.05: the overnight setup (see suggest_with_reply).
    bundle     also apply ALL the fixes of the essay together and score that once.
    """
    essay_id, topic, essay = row["text_id_kaggle"], row["prompt"], row["full_text"]
    records, first_reply = [], None
    before, _ = score_essay(llm, topic, essay, scale=scale)
    if before is not None:
        # 1. The grader writes the suggestions for every design asked for.
        jobs = []
        for d in designs:
            good, reply = suggest_with_reply(suggester, d, scale, topic, essay, before, promise_step)
            first_reply = reply if first_reply is None else first_reply
            jobs += [(d, s) for s in good]
        # 2. Haiku revises and checks them, several at once. The placebos run alongside.
        prepared = list(pool.map(lambda job: prepare(job[0], job[1], essay), jobs))
        placebo_edits = {kind: haiku.placebo(essay, kind) for kind in placebos}
        # 3. The ruler scores each revised essay.
        for (design, s), (revised, notes) in zip(jobs, prepared):
            after = score_essay(llm, topic, revised, scale=scale)[0] if revised else None
            records.append({
                "scale": scale, "design": design, "essay_id": essay_id, "kind": "suggestion", **s,
                "status": "rescored" if after else "set_aside",
                "similarity": how_similar(essay, revised) if revised else None,
                "before": before, "after": after, **notes,
            })
        # 4. The bundle: every fix that was scored on its own, now all applied to the
        #    same essay, and scored once. No new Haiku calls. Needs at least two fixes.
        if bundle:
            parts = [r for r in records if r["design"] == designs[0] and r["status"] == "rescored"]
            if len(parts) >= 2:
                all_edits = [e for r in parts for e in r["edits"]]
                revised, made = apply_edits(essay, all_edits)
                after = score_essay(llm, topic, revised, scale=scale)[0] if made else None
                records.append({
                    "scale": scale, "design": "bundle", "essay_id": essay_id, "kind": "bundle",
                    "traits": [r["trait"] for r in parts],
                    "promised": [r["promised_gain"] for r in parts],
                    "promise_avg": [r.get("promise_avg") for r in parts],
                    "before": before, "after": after,
                    "edits_total": len(all_edits), "edits_made": len(made),
                    "similarity": how_similar(essay, revised) if made else None,
                })
        # Placebos: three sentences reworded, and three single words swapped for synonyms.
        for kind, edits in placebo_edits.items():
            revised, made = apply_edits(essay, edits or [])
            after = score_essay(llm, topic, revised, scale=scale)[0] if made else None
            records.append({
                "scale": scale, "design": "placebo", "placebo_kind": kind,
                "essay_id": essay_id, "kind": "placebo",
                "similarity": how_similar(essay, revised), "before": before, "after": after, "edits": made,
            })
    done = {"scale": scale, "essay_id": essay_id, "kind": "essay_done", "first_score_ok": before is not None}
    if promise_step is not None:
        # The grader's answer exactly as written. The training data is built from it,
        # so that only the promised numbers are changed and nothing else.
        done["suggest_reply"] = first_reply
    records.append(done)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ellipse/dev_10.csv")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--scales", default="half,fine", help="which score scales to run, separated by commas")
    ap.add_argument("--designs", default="free,one,three", help="which suggestion designs to run")
    ap.add_argument("--tag", default="design_test", help="output file is results/<tag>_<n>.jsonl")
    args = ap.parse_args()
    designs = args.designs.split(",")

    essays = read_csv(args.data)[: args.n]
    out_path = ROOT / f"results/{args.tag}_{len(essays)}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    done = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line:
                r = json.loads(line)
                if r["kind"] == "essay_done":
                    done.add((r["scale"], r["essay_id"]))

    llm = LLM()
    pool = ThreadPoolExecutor(max_workers=6)
    t0 = time.time()
    with open(out_path, "a", encoding="utf-8") as out:
        for scale in args.scales.split(","):
            for i, row in enumerate(essays, start=1):
                if (scale, row["text_id_kaggle"]) in done:
                    continue
                records = run_essay(llm, llm, pool, scale, designs, row)
                for r in records:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{scale} scale, essay {i}/{len(essays)} done  ({time.time() - t0:.0f}s so far)", flush=True)

    u = haiku.usage
    cost = u["input_tokens"] / 1e6 * 0.10 + u["output_tokens"] / 1e6 * 0.50
    print(f"\nHaiku: {u['calls']} calls, {u['failed']} failed, {u['input_tokens']} tokens in, "
          f"{u['output_tokens']} out, about ${cost:.2f}")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
