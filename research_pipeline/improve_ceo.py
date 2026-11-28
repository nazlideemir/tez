"""Compare the saved baseline with a CE_O SVM trained on additional examples."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from research_pipeline.train_baseline import binary_metrics, normalize, read_labeled_rows


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_experiment(data, baseline):
    original = data / "annotation_template.csv"
    additions = data / "ce_o_expansion_v1.csv"
    manifest = json.loads((baseline / "split_manifest.json").read_text())
    bundle = joblib.load(baseline / "startup_interviews_svm.joblib")
    fingerprint = hashlib.sha256(original.read_bytes()).hexdigest()
    if fingerprint != manifest["input_sha256"] or fingerprint != bundle["input_sha256"]:
        raise ValueError("The original CSV does not match the saved baseline.")
    if tuple(bundle["text_fields"]) != ("output",):
        raise ValueError("This experiment compares models using only output text.")
    marked = {r["record_id"]: r for r in manifest["rows"]}
    dropped = {r["record_id"] for r in manifest["duplicates_removed"]}
    original_rows, _ = read_labeled_rows(original)
    if {r["_record_id"] for r in original_rows} != set(marked):
        raise ValueError("Baseline split does not cover the annotated rows.")

    def format_original(row):
        return {"sample_id": row["_record_id"], "source_group": row["title"],
                "origin": "original", "output": row["output"], "label_ceo": row["label_ceo"]}

    parts = {
        side: [format_original(r) for r in original_rows
               if r["_record_id"] not in dropped and marked[r["_record_id"]]["split"] == side]
        for side in ("train", "test")
    }
    extra = read_csv(additions)
    if any(r["split"] not in parts or r["label_ceo"] not in {"0", "1"} for r in extra):
        raise ValueError("Invalid expansion split or label.")
    if any(r["split"] == "test" and r["origin"] != "founder_quote" for r in extra):
        raise ValueError("New held-out examples must be real founder quotes.")
    extra_train = [r for r in extra if r["split"] == "train"]
    extra_test = [r for r in extra if r["split"] == "test"]
    if not extra_train or not extra_test:
        raise ValueError("Expansion must contain both training and test examples.")
    synthetic = [dict(r, source_group=r["title"]) for r in read_csv(data / "ce_o_synthetic_test.csv")]
    held_out = parts["test"] + extra_test + synthetic
    training = parts["train"] + extra_train
    all_rows = training + held_out
    if len({r["sample_id"] for r in all_rows}) != len(all_rows):
        raise ValueError("Repeated sample IDs.")
    for field in ("output", "source_group"):
        if {normalize(r[field]) for r in training} & {normalize(r[field]) for r in held_out}:
            raise ValueError(f"Training and test overlap in {field}.")

    return training, parts["test"], extra_test, synthetic, manifest, bundle


def run(data, baseline, destination):
    training, original_test, extra_test, synthetic, manifest, bundle = load_experiment(data, baseline)
    additions = data / "ce_o_expansion_v1.csv"
    extra_train = [r for r in read_csv(additions) if r["split"] == "train"]
    improved = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=100_000),
        LinearSVC(class_weight="balanced", random_state=manifest["seed"], max_iter=10000, C=1.0),
    )
    improved.fit([r["output"] for r in training], [int(r["label_ceo"]) for r in training])
    label_index = list(bundle["label_fields"]).index("label_ceo")
    report = {
        "baseline": str(baseline.resolve()), "original_sha256": manifest["input_sha256"],
        "expansion_sha256": hashlib.sha256(additions.read_bytes()).hexdigest(),
        "training_rows": len(training),
        "training_positive_before": sum(r["label_ceo"] == "1" and r["origin"] == "original" for r in training),
        "training_positive_after": sum(r["label_ceo"] == "1" for r in training),
        "training_added_real": sum(r["origin"] == "founder_quote" for r in extra_train),
        "training_added_synthetic_negatives": sum(r["origin"] == "synthetic" for r in extra_train),
        "test_results": {},
    }
    rows = []
    sets = {
        "original": original_test, "new_founder_quotes": extra_test,
        "real_combined": original_test + extra_test, "prior_synthetic": synthetic,
    }
    for name, cases in sets.items():
        texts = [r["output"] for r in cases]
        expected = [int(r["label_ceo"]) for r in cases]
        before = bundle["model"].predict(texts)[:, label_index].tolist()
        after = improved.predict(texts).tolist()
        report["test_results"][name] = {
            "rows": len(cases), "baseline": binary_metrics(expected, before),
            "expanded_svm": binary_metrics(expected, after),
        }
        if name != "real_combined":
            rows.extend({
                "test_set": name, "sample_id": r["sample_id"], "source_group": r["source_group"],
                "expected_ce_o": gold, "baseline": old, "expanded_svm": new,
            } for r, gold, old, new in zip(cases, expected, before, after))
    destination.mkdir(parents=True, exist_ok=False)
    (destination / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    with (destination / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    joblib.dump({"model": improved, "label": "label_ceo", "text_fields": ("output",)}, destination / "ce_o_svm.joblib")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/startup_interviews"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/startup_interviews_svm_v4"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ce_o_expansion_v1"))
    args = parser.parse_args()
    print(json.dumps(run(args.data_dir, args.baseline_dir, args.output_dir), indent=2, allow_nan=False))
