"""Ruler test: can the scorer be made to react more to real fixes, in an honest way?

Run on the rented GPU, from the project folder, with the server started:
    python scripts/ruler_test.py results/ruler_src.jsonl

The input file is a normal pipeline run on TRAINING essays, with placebos. This
script takes the essays and the revised essays from it and scores the very same
texts again with four versions of the scorer. Only the scorer differs.

    now        the scorer used so far: one call, seven scores
    wording    the same, plus rubric notes saying each trait depends on its own errors
    examples   the same, but the six example essays are ones whose traits differ a lot
    per_trait  seven calls, one per trait, each with only that trait's rubric

Every version is blind: it sees one essay and nothing about fixes or promises.
A version is only worth keeping if it passes two checks:
    1. it agrees with the human scores as well as "now" does
    2. a fake fix (three words swapped for synonyms) still moves the score by about 0
"""

import json
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import ROOT, SIX, TRAITS, essay_message, fine_rubric, parse_json, read_csv, read_prompt, score_messages, to_level, to_score
from gpu_llm import GpuLLM
from loop import apply_edits

TRAIN_CSV = "data/ellipse/download/ELLIPSE_Final_github_train.csv"
HUMAN_N = 100          # training essays used for the check against human scores
VARIANTS = ["now", "wording", "examples", "per_trait"]

WORDING = """How to weigh what you see:
- Judge each trait only on its own evidence. A strength or a weakness in one trait must not pull another trait's score up or down.
- Conventions is spelling, capitalization and punctuation. Errors of these kinds weigh heavily on Conventions: fewer of them means a higher level.
- Grammar is verb forms, agreement, articles, pronouns and word order. Errors of these kinds weigh heavily on Grammar.
- Syntax is how sentences are built: fragments, run-on sentences, and the variety of simple, compound and complex sentences.
- Vocabulary is the range and accuracy of single words.
- Phraseology is phrases, collocations and idioms: whether word combinations are natural and accurate.
- Cohesion is organization, linking words, reference and transitions between sentences and paragraphs.
- The number of errors matters. Fewer errors in a trait means a higher level for that trait."""


def pick_contrast_examples(rows, keep_out):
    """Six training essays, one per Overall level 2 to 4.5, whose trait scores differ a lot."""
    picked, been_low, been_high = [], set(), set()
    for level in ["2", "2.5", "3", "3.5", "4", "4.5"]:
        for need in (1.5, 1.0, 0.5):
            pool = []
            for r in rows:
                if r["Overall"] != level or r["text_id_kaggle"] in keep_out:
                    continue
                if not 150 <= len(r["full_text"].split()) <= 350:
                    continue
                six = {t: float(r[t]) for t in SIX}
                spread = max(six.values()) - min(six.values())
                if spread < need:
                    continue
                low, high = min(six, key=six.get), max(six, key=six.get)
                new = (low not in been_low) + (high not in been_high)
                pool.append((-new, -spread, r["text_id_kaggle"], r, low, high))
            if pool:
                break
        _, _, _, r, low, high = sorted(pool, key=lambda p: p[:3])[0]
        been_low.add(low)
        been_high.add(high)
        picked.append({"id": r["text_id_kaggle"], "topic": r["prompt"], "essay": r["full_text"],
                       "scores": {t: float(r[t]) for t in TRAITS}})
    # Mixed order, so the model does not copy the last one.
    order = [3, 0, 5, 1, 4, 2]
    return [picked[i] for i in order]


def with_examples(system, examples, topic, essay, traits=TRAITS):
    messages = [{"role": "system", "content": system}]
    for ex in examples:
        messages.append({"role": "user", "content": essay_message(ex["topic"], ex["essay"])})
        messages.append({"role": "assistant", "content": json.dumps({t: to_level(ex["scores"][t]) for t in traits})})
    messages.append({"role": "user", "content": essay_message(topic, essay)})
    return messages


def trait_rubric(trait):
    """Only this trait's part of the rubric."""
    parts = re.split(r"(?m)^## ", fine_rubric())
    for part in parts:
        if part.startswith(trait):
            return "## " + part.strip()
    raise ValueError(trait)


def trait_system(trait):
    return (
        "You are a trained rater of essays written by English language learners in grades 8 to 12.\n\n"
        f"Score the essay on ONE trait only: {trait}. Ignore everything that does not belong to this trait.\n\n"
        "Scores are levels from 1 to 9. The rubric describes levels 1, 3, 5, 7 and 9. "
        "Use level 2, 4, 6 or 8 when the essay falls between the two levels next to it.\n\n"
        f"{trait_rubric(trait)}\n\n"
        "Reply with only a JSON object in exactly this form, with one whole number from 1 to 9:\n"
        f'{{"{trait}": <level>}}'
    )


class Rulers:
    def __init__(self, llm, contrast_examples):
        self.llm = llm
        self.old_examples = json.loads(read_prompt("score_examples.json"))
        self.contrast = contrast_examples
        base = read_prompt("score_system_fine.txt").replace("{rubric}", fine_rubric())
        self.base_system = base
        self.wording_system = base.replace("Reply with only a JSON object", WORDING + "\n\nReply with only a JSON object")
        assert self.wording_system != base
        self.trait_systems = {t: trait_system(t) for t in TRAITS}

    def _seven(self, messages):
        reply, expected = self.llm.chat_with_levels(messages, max_tokens=120)
        data = parse_json(reply)
        if not isinstance(data, dict) or list(data.keys()) != TRAITS or len(expected) != len(TRAITS):
            return None
        return {t: round(to_score(e), 3) for t, e in zip(TRAITS, expected)}

    def score(self, variant, topic, essay):
        if variant == "now":
            return self._seven(score_messages(topic, essay, True, "fine"))
        if variant == "wording":
            return self._seven(with_examples(self.wording_system, self.old_examples, topic, essay))
        if variant == "examples":
            return self._seven(with_examples(self.base_system, self.contrast, topic, essay))
        if variant == "per_trait":
            out = {}
            for t in TRAITS:
                reply, expected = self.llm.chat_with_levels(
                    with_examples(self.trait_systems[t], self.old_examples, topic, essay, traits=[t]), max_tokens=12)
                data = parse_json(reply)
                if not isinstance(data, dict) or list(data.keys()) != [t] or len(expected) != 1:
                    return None
                out[t] = round(to_score(expected[0]), 3)
            return out
        raise ValueError(variant)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / len(xs)) ** 0.5 if xs else float("nan")


def corr(a, b):
    ma, mb = mean(a), mean(b)
    sa = sum((x - ma) ** 2 for x in a) ** 0.5
    sb = sum((y - mb) ** 2 for y in b) ** 0.5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa and sb else float("nan")


def main():
    src_path = ROOT / sys.argv[1]
    out_path = ROOT / "results/ruler_test_scores.jsonl"
    rows = read_csv(TRAIN_CSV)
    by_id = {r["text_id_kaggle"]: r for r in rows}
    old_example_ids = {ex["id"] for ex in json.loads(read_prompt("score_examples.json"))}

    records = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    fix_essays = sorted({r["essay_id"] for r in records if r["kind"] == "essay_done" and r.get("first_score_ok")})
    human_rows = [r for r in rows if r["text_id_kaggle"] not in old_example_ids][:HUMAN_N]
    keep_out = set(fix_essays) | {r["text_id_kaggle"] for r in human_rows} | old_example_ids
    contrast = pick_contrast_examples(rows, keep_out)
    (ROOT / "prompts/score_examples_contrast.json").write_text(json.dumps(contrast, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Contrast examples (human scores):")
    for ex in contrast:
        print("  ", ex["id"], ex["scores"])

    # Every text to score: key -> (topic, essay)
    texts, fixes, placebos, stored = {}, [], [], {}
    for essay_id in set(fix_essays) | {r["text_id_kaggle"] for r in human_rows}:
        texts[f"orig|{essay_id}"] = (by_id[essay_id]["prompt"], by_id[essay_id]["full_text"])
    counter = {}
    for r in records:
        if r["kind"] not in ("suggestion", "placebo") or not r.get("after") or r["essay_id"] not in by_id:
            continue
        n = counter[r["essay_id"]] = counter.get(r["essay_id"], 0) + 1
        revised, made = apply_edits(by_id[r["essay_id"]]["full_text"], r["edits"])
        key = f"rev|{r['essay_id']}|{n}"
        texts[key] = (by_id[r["essay_id"]]["prompt"], revised)
        stored[key] = r["after"]
        stored[f"orig|{r['essay_id']}"] = r["before"]
        if r["kind"] == "suggestion":
            fixes.append((r["essay_id"], key, r["trait"], r["promised_gain"]))
        else:
            placebos.append((r["essay_id"], key, r["placebo_kind"]))
    print(f"\n{len(fix_essays)} essays, {len(fixes)} real fixes, {len(placebos)} placebos, {len(human_rows)} essays for the human check, {len(texts)} texts to score per version")

    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done[(r["variant"], r["key"])] = r["scores"]
            except ValueError:
                pass

    rulers = Rulers(GpuLLM(), contrast)
    lock = threading.Lock()
    seconds = {}
    with open(out_path, "a", encoding="utf-8") as out:
        for variant in VARIANTS:
            todo = [k for k in texts if (variant, k) not in done]
            t0 = time.time()

            def work(key, variant=variant):
                try:
                    scores = rulers.score(variant, *texts[key])
                except Exception as e:
                    print("   failed:", variant, key, e, flush=True)
                    scores = None
                with lock:
                    done[(variant, key)] = scores
                    out.write(json.dumps({"variant": variant, "key": key, "scores": scores}) + "\n")
                    out.flush()

            with ThreadPoolExecutor(max_workers=32) as pool:
                list(pool.map(work, todo))
            seconds[variant] = time.time() - t0
            print(f"{variant}: scored {len(todo)} texts in {seconds[variant]:.0f}s", flush=True)

    # Did rebuilding the texts work? "now" must give back the scores the pipeline saved.
    diffs = [abs(done[("now", k)][t] - stored[k][t]) for k in stored if done.get(("now", k)) for t in TRAITS]
    print(f"\nRebuild check: 'now' against the scores saved by the pipeline, average difference {mean(diffs):.3f}, biggest {max(diffs):.2f}")

    print(f"\n{'':<11}{'--- real fix, target trait ---':^34}{'--- synonym swap ---':^24}{'reword':>8}{'signal':>8}{'-- humans --':^22}{'traits':>8}")
    print(f"{'version':<11}{'avg gain':>9}{'median':>8}{'>= +0.1':>9}{'<= -0.1':>8}{'avg':>9}{'spread':>8}{'>= +0.1':>7}{'avg':>8}{'':>8}{'Overall':>8}{'all 7':>7}{'off by':>7}{'apart':>8}")
    for variant in VARIANTS:
        S = lambda key: done.get((variant, key))
        gains = [S(k)[t] - S(f"orig|{e}")[t] for e, k, t, _ in fixes if S(k) and S(f"orig|{e}")]
        syn = [S(k)[t] - S(f"orig|{e}")[t] for e, k, kind in placebos if kind == "synonym" and S(k) and S(f"orig|{e}") for t in SIX]
        rew = [S(k)[t] - S(f"orig|{e}")[t] for e, k, kind in placebos if kind == "reword" and S(k) and S(f"orig|{e}") for t in SIX]
        ok = [r for r in human_rows if S(f"orig|{r['text_id_kaggle']}")]
        m_overall = [S(f"orig|{r['text_id_kaggle']}")["Overall"] for r in ok]
        h_overall = [float(r["Overall"]) for r in ok]
        m_all = [S(f"orig|{r['text_id_kaggle']}")[t] for r in ok for t in TRAITS]
        h_all = [float(r[t]) for r in ok for t in TRAITS]
        apart = mean([sd([S(f"orig|{r['text_id_kaggle']}")[t] for t in SIX]) for r in ok])
        share = lambda xs, f: f"{round(100 * sum(1 for x in xs if f(x)) / len(xs))}%" if xs else "n/a"
        signal = (mean(gains) - mean(syn)) / sd(syn) if syn and sd(syn) else float("nan")
        print(f"{variant:<11}{mean(gains):>+9.3f}{sorted(gains)[len(gains) // 2]:>+8.3f}{share(gains, lambda x: x >= 0.1):>9}{share(gains, lambda x: x <= -0.1):>8}"
              f"{mean(syn):>+9.3f}{sd(syn):>8.3f}{share(syn, lambda x: x >= 0.1):>7}{mean(rew):>+8.3f}{signal:>+8.2f}"
              f"{corr(m_overall, h_overall):>8.2f}{corr(m_all, h_all):>7.2f}{mean([abs(a - b) for a, b in zip(m_all, h_all)]):>7.2f}{apart:>8.2f}")
        print(f"{'':<11}n fixes {len(gains)}, synonym changes {len(syn)}, human-check essays {len(ok)}, failed scorings {sum(1 for k in texts if not S(k))}")

    print("\nBy trait, average real gain on the target trait (number of fixes):")
    print(f"{'version':<11}" + "".join(f"{t[:11]:>14}" for t in SIX))
    for variant in VARIANTS:
        S = lambda key: done.get((variant, key))
        cells = []
        for t in SIX:
            g = [S(k)[t] - S(f"orig|{e}")[t] for e, k, tr, _ in fixes if tr == t and S(k) and S(f"orig|{e}")]
            cells.append(f"{mean(g):+.3f} ({len(g)})" if g else "n/a")
        print(f"{variant:<11}" + "".join(f"{c:>14}" for c in cells))
    print("\nHuman scores for comparison: how far apart the six traits are within one essay:",
          f"{mean([sd([float(r[t]) for t in SIX]) for r in human_rows]):.2f}")


if __name__ == "__main__":
    main()
