"""Job A on its own: score essays and save the scores next to the human scores.

Run from the project folder:
    .venv/bin/python scripts/grade.py --n 20                 (with scored examples)
    .venv/bin/python scripts/grade.py --n 20 --no-examples   (rubric only)

Then compare with the human scores:
    python3 scripts/compare.py results/scores_examples_20.csv
"""

import argparse
import csv
import time

from common import LLM, ROOT, TRAITS, read_csv, score_essay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/ellipse/test_200.csv")
    ap.add_argument("--n", type=int, default=20, help="how many essays to score")
    ap.add_argument("--no-examples", action="store_true", help="rubric only, no scored examples")
    args = ap.parse_args()

    essays = read_csv(args.data)[: args.n]
    kind = "base" if args.no_examples else "examples"
    out_path = ROOT / f"results/scores_{kind}_{len(essays)}.csv"
    out_path.parent.mkdir(exist_ok=True)

    llm = LLM()
    fields = ["text_id_kaggle"] + [f"model_{t}" for t in TRAITS] + [f"human_{t}" for t in TRAITS] + ["raw_reply"]
    failed = 0
    t0 = time.time()
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for i, row in enumerate(essays, start=1):
            scores, reply = score_essay(llm, row["prompt"], row["full_text"], use_examples=not args.no_examples)
            failed += scores is None
            record = {"text_id_kaggle": row["text_id_kaggle"], "raw_reply": reply}
            for t in TRAITS:
                record[f"model_{t}"] = "" if scores is None else scores[t]
                record[f"human_{t}"] = row[t]
            writer.writerow(record)
            f.flush()
            print(f"{i}/{len(essays)} done", flush=True)

    print(f"\nScored {len(essays)} essays in {time.time() - t0:.0f}s. Unusable replies: {failed}.")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
