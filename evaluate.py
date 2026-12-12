"""Recompute the paper metrics from one file of released answers."""

import argparse
import gzip
import json
from math import fsum
from pathlib import Path

from src.eval.evaluate_results_corrected import (
    eval_f1,
    eval_hit,
    eval_hit_any,
    eval_precision,
    eval_recall,
)

DEFAULT = Path(__file__).parent / "results/answers/Qwen3-8B/webqsp/Relation.jsonl.gz"
METRICS = ("hit", "hit_at_1", "f1", "em")


def score(row):
    # The released answers already include the evaluator's date handling.
    inputs = row["prediction"], row["gold"], row["double_check"]
    precision, _, _ = eval_precision(*inputs)
    recall, _, _ = eval_recall(*inputs)
    f1 = eval_f1(precision, recall)
    return {
        "hit": eval_hit_any(*inputs),
        "hit_at_1": eval_hit(*inputs),
        "f1": f1,
        "em": int(f1 == 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path, nargs="?", default=DEFAULT, help="Path to a .jsonl.gz file")
    args = parser.parse_args()

    groups = {"all": [], "subset": []}
    with gzip.open(args.answers, "rt", encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            scores = score(row)
            for key, value in scores.items():
                if value != row[key]:
                    raise SystemExit(f"{row['id']} {key}: computed {value}, stored {row[key]}")
            groups["all"].append(scores)
            if row["subset"]:
                groups["subset"].append(scores)

    print("Split     N     Hit (%)   Hit@1 (%)      F1 (%)      EM (%)")
    for split, rows in groups.items():
        n = len(rows)
        if not n:
            raise SystemExit(f"No answers in {split}")
        means = [100 * fsum(row[key] for row in rows) / n for key in METRICS]
        print(f"{split:<7}{n:4d}" + "".join(f"{value:12.4f}" for value in means))


if __name__ == "__main__":
    main()
