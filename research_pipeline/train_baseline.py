"""Train and evaluate a grouped TF-IDF + linear SVM multi-label baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from research_pipeline.prepare_startup_interviews import (
    DATASET_REVISION,
    DATA_DIR,
    PROJECT_ROOT,
)


LABEL_FIELDS = ("label_ip", "label_go", "label_ceo")
TEXT_FIELDS = ("instruction", "input", "output")


def combine_text(row: dict[str, str]) -> str:
    return "\n".join(
        f"{field}: {row[field].strip()}"
        for field in TEXT_FIELDS
        if row.get(field, "").strip()
    )


def read_labeled_rows(path: Path) -> tuple[list[dict[str, str]], int]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"title", *TEXT_FIELDS, *LABEL_FIELDS}
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")

        labeled: list[dict[str, str]] = []
        skipped = 0
        for line_number, row in enumerate(reader, start=2):
            values = [row[field].strip() for field in LABEL_FIELDS]
            invalid = [value for value in values if value not in ("", "0", "1")]
            if invalid:
                raise ValueError(
                    f"Labels must be blank, 0, or 1 (CSV line {line_number})"
                )
            text = combine_text(row)
            if not text:
                raise ValueError(f"No text to classify on CSV line {line_number}")
            if "" in values:
                skipped += 1
                continue
            labeled.append({**row, "_model_text": text})
    return labeled, skipped


def evaluate(input_path: Path, output_dir: Path, test_size: float, seed: int) -> dict[str, Any]:
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.multioutput import MultiOutputClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.svm import LinearSVC
        import joblib
    except ImportError as error:
        raise RuntimeError(
            "scikit-learn is required. Install research_pipeline/requirements.txt."
        ) from error

    rows, skipped = read_labeled_rows(input_path)
    if len(rows) < 4:
        raise ValueError("At least four fully annotated rows are required.")

    texts = [row["_model_text"] for row in rows]
    labels = [[int(row[field]) for field in LABEL_FIELDS] for row in rows]
    groups = [row["title"] or row.get("sample_id", "") for row in rows]
    if len(set(groups)) < 2:
        raise ValueError("At least two distinct source titles are required for grouped split.")

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_indices, test_indices = next(splitter.split(texts, labels, groups))
    y_train = [labels[index] for index in train_indices]
    y_test = [labels[index] for index in test_indices]

    for label_index, label in enumerate(LABEL_FIELDS):
        if {row[label_index] for row in y_train} != {0, 1}:
            raise ValueError(
                f"Training split for {label} must contain both 0 and 1; "
                "annotate more sources or use a different --seed."
            )

    model = MultiOutputClassifier(
        Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=100_000)),
                ("classifier", LinearSVC(class_weight="balanced", random_state=seed)),
            ]
        )
    )
    model.fit([texts[index] for index in train_indices], y_train)
    predictions = model.predict([texts[index] for index in test_indices]).tolist()

    per_label: dict[str, dict[str, float]] = {}
    top_terms: dict[str, dict[str, list[str]]] = {}
    for label_index, label in enumerate(LABEL_FIELDS):
        truth = [row[label_index] for row in y_test]
        predicted = [row[label_index] for row in predictions]
        per_label[label] = {
            "precision": float(precision_score(truth, predicted, zero_division=0)),
            "recall": float(recall_score(truth, predicted, zero_division=0)),
            "f1": float(f1_score(truth, predicted, zero_division=0)),
            "accuracy": float(accuracy_score(truth, predicted)),
        }

        fitted_pipeline = model.estimators_[label_index]
        vectorizer = fitted_pipeline.named_steps["tfidf"]
        classifier = fitted_pipeline.named_steps["classifier"]
        terms = vectorizer.get_feature_names_out()
        weights = classifier.coef_[0]
        top_terms[label] = {
            "positive": [str(terms[i]) for i in weights.argsort()[-15:][::-1]],
            "negative": [str(terms[i]) for i in weights.argsort()[:15]],
        }

    report: dict[str, Any] = {
        "dataset_revision": DATASET_REVISION,
        "input_file": str(input_path),
        "rows_annotated": len(rows),
        "rows_skipped_incomplete": skipped,
        "train_rows": len(train_indices),
        "test_rows": len(test_indices),
        "train_sources": len({groups[index] for index in train_indices}),
        "test_sources": len({groups[index] for index in test_indices}),
        "split_group": "title",
        "seed": seed,
        "subset_accuracy": float(accuracy_score(y_test, predictions)),
        "per_label": per_label,
        "top_terms": top_terms,
        "caution": "Exploratory baseline only; metrics depend on human annotation quality.",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "label_fields": LABEL_FIELDS, "dataset_revision": DATASET_REVISION},
        output_dir / "startup_interviews_svm.joblib",
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DATA_DIR / "annotation_template.csv",
        help="Completed annotation CSV",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "startup_interviews",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    report = evaluate(args.input, args.output_dir, args.test_size, args.seed)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
