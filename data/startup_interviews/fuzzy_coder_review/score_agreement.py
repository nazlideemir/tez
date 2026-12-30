"""Summarize two completed coding sheets, matched by blind review ID."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

ORDINAL = ("0", "0.33", "0.67", "1")
LABELS = {"label_ip": "IP", "label_ceo": "CE_O"}


def normalize(value):
    if value is None:
        return ""
    score = str(value).strip().replace(",", ".").upper()
    return {"0.0": "0", "1.0": "1"}.get(score, score)


def load_key(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return {row["review_id"]: (row["sample_id"], LABELS[row["focus_label"]])
                for row in csv.DictReader(handle)}


def load_ratings(path, key):
    from openpyxl import load_workbook

    ratings = {}
    invalid = []
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        for row in workbook["Kodlama"].iter_rows(min_row=2, max_col=7, values_only=True):
            review_id, label, _, _, binary, degree, _ = row
            if review_id is None and all(value is None for value in row):
                continue
            if review_id not in key or review_id in ratings or key[review_id][1] != label:
                raise ValueError(f"{path.name}: invalid ID, duplicate or wrong label: {review_id}")
            binary, degree = normalize(binary), normalize(degree)
            if binary not in {"0", "1", "U"} or degree not in (*ORDINAL, "U"):
                invalid.append(review_id)
            ratings[review_id] = binary, degree
    finally:
        workbook.close()
    if missing := set(key).difference(ratings):
        raise ValueError(f"{path.name}: missing IDs: {', '.join(sorted(missing))}")
    if invalid:
        raise ValueError(f"{path.name}: missing or invalid scores: {', '.join(invalid)}")
    return ratings


def agreement(pairs, levels):
    both_scored = [(a, b) for a, b in pairs if a != "U" and b != "U"]
    n = len(both_scored)
    counts = Counter(pairs)
    rank = {level: i for i, level in enumerate(levels)}
    left, right = Counter(a for a, _ in both_scored), Counter(b for _, b in both_scored)
    observed = sum(abs(rank[a] - rank[b]) for a, b in both_scored)
    expected = sum(abs(rank[a] - rank[b]) * left[a] * right[b] for a in levels for b in levels)
    return {
        "rows": len(pairs),
        "matched_including_U": sum(a == b for a, b in pairs),
        "both_scorable": n,
        "matched_among_scorable": sum(a == b for a, b in both_scored),
        "both_U": counts["U", "U"],
        "one_U": sum((a == "U") != (b == "U") for a, b in pairs),
        "linear_weighted_kappa": 1 - observed * n / expected if expected else None,
        "ratings_A_by_B": {
            a: {b: counts[a, b] for b in (*levels, "U")} for a in (*levels, "U")
        },
    }


def evaluate(key, first, second):
    by_label = {}
    differences = []
    for label in LABELS.values():
        ids = [review_id for review_id, (_, target) in key.items() if target == label]
        binary = [(first[i][0], second[i][0]) for i in ids]
        ordinal = [(first[i][1], second[i][1]) for i in ids]
        middle_pair = sum({a, b} == {"0.33", "0.67"} for a, b in ordinal)
        by_label[label] = {"binary": agreement(binary, ("0", "1")),
                           "ordinal": agreement(ordinal, ORDINAL),
                           "crossed_0.33_vs_0.67": middle_pair}
        differences.extend(
            {"review_id": i, "sample_id": key[i][0], "label": label,
             "coder_A": {"binary": first[i][0], "ordinal": first[i][1]},
             "coder_B": {"binary": second[i][0], "ordinal": second[i][1]}}
            for i in ids if first[i] != second[i]
        )
    return {"by_label": by_label, "disagreements": differences,
            "method": "Kappa uses only pairs with two scorable ratings. U is reported separately."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("coder_a", type=Path)
    parser.add_argument("coder_b", type=Path)
    parser.add_argument("--key", type=Path, default=Path(__file__).with_name("review_key.csv"))
    args = parser.parse_args()
    if args.coder_a.resolve() == args.coder_b.resolve():
        parser.error("Provide two separate completed workbooks.")
    try:
        key = load_key(args.key)
        first, second = load_ratings(args.coder_a, key), load_ratings(args.coder_b, key)
    except ImportError:
        parser.exit(2, "Install openpyxl to read .xlsx files.\n")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(evaluate(key, first, second), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
