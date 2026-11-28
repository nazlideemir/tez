"""Train and evaluate a source-grouped TF-IDF + linear SVM baseline.

Run with python -m research_pipeline.train_baseline in the original project.
Only output text is used by default. U and blank labels are never made negative.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import unicodedata
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from research_pipeline.prepare_startup_interviews import DATASET_REVISION, DATA_DIR, PROJECT_ROOT
except ModuleNotFoundError as error:
    if error.name not in {"research_pipeline", "research_pipeline.prepare_startup_interviews"}:
        raise
    PROJECT_ROOT = Path(__file__).resolve().parents[1]
    DATA_DIR = PROJECT_ROOT / "data" / "startup_interviews"
    DATASET_REVISION = None  # Standalone copy: do not invent upstream provenance.

LABEL_FIELDS = ("label_ip", "label_go", "label_ceo")
TEXT_FIELDS = ("output",)
ALLOWED_TEXT_FIELDS = ("instruction", "input", "output")


def normalize(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def combine_text(row: dict[str, str], text_fields=TEXT_FIELDS) -> str:
    return "\n".join(row.get(field, "").strip() for field in text_fields if row.get(field, "").strip())


def _read_rows(content: bytes, text_fields, group_field):
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    headers = reader.fieldnames or []
    if len(set(headers)) != len(headers):
        raise ValueError("Duplicate CSV column names.")
    missing = {group_field, *text_fields, *LABEL_FIELDS}.difference(headers)
    if missing:
        raise ValueError(f"Missing required CSV columns: {', '.join(sorted(missing))}")
    rows, excluded, sample_ids = [], [], set()
    for record_index, raw in enumerate(reader, start=1):
        if None in raw or any(v is None for v in raw.values()):
            raise ValueError(f"Malformed CSV record {record_index}: wrong number of cells.")
        row = {k: v.strip() for k, v in raw.items()}
        values = [row[label].upper() for label in LABEL_FIELDS]
        if any(v not in {"", "0", "1", "U"} for v in values):
            raise ValueError(f"Labels must be blank, U, 0 or 1 (record {record_index}).")
        row.update(zip(LABEL_FIELDS, values))
        record_id = row.get("sample_id") or f"csv_record_{record_index}"
        if record_id in sample_ids:
            raise ValueError(f"Duplicate sample identifier: {record_id}")
        sample_ids.add(record_id)
        if "" in values or "U" in values:
            excluded.append({"record_id": record_id, "record_index": record_index,
                             "reason": "incomplete_or_uncertain",
                             "unresolved_labels": [label for label, v in zip(LABEL_FIELDS, values) if v in {"", "U"}]})
            continue
        if not row[group_field]:
            raise ValueError(f"Blank {group_field} in annotated record {record_index}; provide a source identifier.")
        text = combine_text(row, text_fields)
        if not text:
            raise ValueError(f"No selected text in annotated record {record_index}.")
        rows.append({**row, "_record_id": record_id, "_record_index": record_index,
                     "_model_text": text, "_source_group": normalize(row[group_field])})
    return rows, excluded


def read_labeled_rows(path: Path, text_fields=TEXT_FIELDS, group_field="title"):
    """Compatibility helper returning rows and number excluded."""
    rows, excluded = _read_rows(Path(path).read_bytes(), text_fields, group_field)
    return rows, len(excluded)


def deduplicate_and_group(rows):
    """Keep one normalized-text copy and unite all sources linked by copies.

    This is label-blind grouping. Conflicting annotations are rejected rather
    than silently choosing one. Near duplicates are not detected by this check.
    """
    parent = {row["_source_group"]: row["_source_group"] for row in rows}

    def find(group):
        while parent[group] != group:
            parent[group] = parent[parent[group]]
            group = parent[group]
        return group

    unique, duplicates = {}, []
    for row in rows:
        key = normalize(row["_model_text"])
        if key in unique:
            first = unique[key]
            if any(row[label] != first[label] for label in LABEL_FIELDS):
                raise ValueError(f"Conflicting labels for duplicate text: {first['_record_id']} and {row['_record_id']}")
            a, b = find(first["_source_group"]), find(row["_source_group"])
            parent[max(a, b)] = min(a, b)
            duplicates.append({"record_id": row["_record_id"], "kept_record_id": first["_record_id"]})
        else:
            unique[key] = row
    for row in rows:
        row["_split_group"] = find(row["_source_group"])
    return list(unique.values()), duplicates


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def binary_metrics(truth, predicted):
    tn = sum(t == 0 and p == 0 for t, p in zip(truth, predicted))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, predicted))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, predicted))
    tp = sum(t == 1 and p == 1 for t, p in zip(truth, predicted))
    support = tp + fn
    return {
        "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, support),
        # Absence of test positives cannot establish positive-class performance.
        "f1": _ratio(2 * tp, 2 * tp + fp + fn) if support else None,
        "accuracy": _ratio(tp + tn, len(truth)),
        "balanced_accuracy": ((_ratio(tp, support) + _ratio(tn, tn + fp)) / 2) if support and tn + fp else None,
        "support_positive": support, "support_negative": tn + fp,
        "predicted_positive": tp + fp,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "positive_class_evaluable": bool(support),
    }


def summarize(truth, predictions):
    per_label = {label: binary_metrics([r[i] for r in truth], [r[i] for r in predictions]) for i, label in enumerate(LABEL_FIELDS)}
    valid = [label for label in LABEL_FIELDS if per_label[label]["f1"] is not None]
    flattened = binary_metrics([x for r in truth for x in r], [x for r in predictions for x in r])
    mismatches = sum(t != p for a, b in zip(truth, predictions) for t, p in zip(a, b))
    return {
        "subset_accuracy": sum(a == b for a, b in zip(truth, predictions)) / len(truth),
        "hamming_loss": mismatches / (len(truth) * len(LABEL_FIELDS)),
        "micro_precision": flattened["precision"], "micro_recall": flattened["recall"], "micro_f1": flattened["f1"],
        "macro_f1_supported_labels": sum(per_label[l]["f1"] for l in valid) / len(valid) if valid else None,
        "macro_f1_included_labels": valid,
        "macro_f1_all_labels_zero_division_0": sum(per_label[l]["f1"] or 0 for l in LABEL_FIELDS) / len(LABEL_FIELDS),
        "per_label": per_label,
    }


def read_ceo_test(path: Path, source_rows, text_fields):
    content = path.read_bytes()
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig"), newline=""))
    required = {"sample_id", "title", "output", "label_ceo", "origin", "split"}
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError(f"Missing required synthetic test columns in {path}.")
    source_ids = {row["_record_id"] for row in source_rows}
    source_texts = {normalize(row.get("output", "")) for row in source_rows}
    rows = []
    for line, row in enumerate(reader, start=2):
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f"Malformed synthetic test row {line}.")
        row = {key: value.strip() for key, value in row.items()}
        if (row["origin"], row["split"]) != ("synthetic", "test") or row["label_ceo"] not in {"0", "1"}:
            raise ValueError(f"Synthetic test row {line} requires origin=synthetic, split=test, and label_ceo=0 or 1.")
        text = normalize(row["output"])
        if not row["sample_id"] or not text or row["sample_id"] in source_ids or text in source_texts:
            raise ValueError(f"Missing or duplicate synthetic test ID or text on row {line}.")
        row["_model_text"] = combine_text(row, text_fields)
        if not row["_model_text"]:
            raise ValueError(f"No selected model input on synthetic test row {line}. Include output in --text-fields.")
        source_ids.add(row["sample_id"])
        source_texts.add(text)
        rows.append(row)
    if not rows:
        raise ValueError(f"Synthetic test CSV is empty: {path}")
    return rows, hashlib.sha256(content).hexdigest()


def evaluate(input_path: Path, output_dir: Path, test_size: float, seed: int,
             *, text_fields=TEXT_FIELDS, group_field="title", c=1.0, max_iter=10000,
             ceo_test_path: Path | None = None) -> dict[str, Any]:
    if not math.isfinite(test_size) or not 0 < test_size < 1:
        raise ValueError("--test-size must be between 0 and 1.")
    if not math.isfinite(c) or c <= 0 or max_iter <= 0:
        raise ValueError("C and max_iter must be positive.")
    if not text_fields or len(set(text_fields)) != len(text_fields) or set(text_fields) - set(ALLOWED_TEXT_FIELDS):
        raise ValueError("Select unique text fields from instruction, input, output.")
    input_path, output_dir = Path(input_path), Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Output directory is not empty; choose a new --output-dir to preserve previous results.")
    try:
        import joblib
        import numpy as np
        import sklearn
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.model_selection import GroupShuffleSplit
        from sklearn.multioutput import MultiOutputClassifier
        from sklearn.pipeline import Pipeline
        from sklearn.svm import LinearSVC
    except ImportError as error:
        raise RuntimeError("Install scikit-learn and joblib using research_pipeline/requirements.txt.") from error

    content = input_path.read_bytes()
    all_rows, excluded = _read_rows(content, text_fields, group_field)
    synthetic_rows, synthetic_sha = read_ceo_test(ceo_test_path, all_rows, text_fields) if ceo_test_path is not None else ([], None)
    rows, duplicates = deduplicate_and_group(all_rows)
    if len(rows) < 4:
        raise ValueError("At least four distinct fully annotated texts are required.")
    texts = [r["_model_text"] for r in rows]
    labels = [[int(r[field]) for field in LABEL_FIELDS] for r in rows]
    groups = [r["_split_group"] for r in rows]
    group_count = len(set(groups))
    if group_count < 2 or math.ceil(group_count * test_size) >= group_count:
        raise ValueError("Not enough independent groups for this split after duplicate-source merging.")
    train_indices, test_indices = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(texts, labels, groups))
    y_train = [labels[i] for i in train_indices]
    y_test = [labels[i] for i in test_indices]
    for j, label in enumerate(LABEL_FIELDS):
        counts = Counter(r[j] for r in y_train)
        if set(counts) != {0, 1}:
            raise ValueError(f"Training split for {label} needs both classes: negatives={counts[0]}, positives={counts[1]}. Add independently sourced annotations; do not select a seed by test performance.")
    if set(groups[i] for i in train_indices) & set(groups[i] for i in test_indices):
        raise AssertionError("Training/test groups overlap.")

    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=100_000)),
        ("classifier", MultiOutputClassifier(LinearSVC(C=c, class_weight="balanced", random_state=seed, max_iter=max_iter))),
    ])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        try:
            model.fit([texts[i] for i in train_indices], y_train)
        except ConvergenceWarning as error:
            raise RuntimeError("SVM did not converge; increase --max-iter before interpreting results.") from error
    predictions = model.predict([texts[i] for i in test_indices]).tolist()
    summary = summarize(y_test, predictions)
    majority = [int(sum(r[j] for r in y_train) > len(y_train) / 2) for j in range(len(LABEL_FIELDS))]
    baselines = {
        "all_zero": summarize(y_test, [[0] * len(LABEL_FIELDS) for _ in y_test]),
        "train_majority": summarize(y_test, [majority[:] for _ in y_test]),
    }
    notes = ["Exploratory held-out baseline; no hyperparameter tuning or independent construct validation performed.",
             "Source groups and normalized exact-text duplicates are isolated. Near duplicates and founder identity across different titles are not verified.",
             "Dataset revision identifies the upstream source only. input_sha256 identifies the actual annotated CSV including manual additions."]
    if group_field == "title":
        notes.append("Title grouping does not guarantee founder independence. Use --group-field founder_id if that column is verified.")
    if tuple(text_fields) != TEXT_FIELDS:
        notes.append("Context/prompt fields are enabled explicitly; results are not directly comparable with output-only runs.")
    terms = model.named_steps["tfidf"].get_feature_names_out()
    top_terms = {}
    x_test = model.named_steps["tfidf"].transform([texts[i] for i in test_indices])
    scores = []
    for j, label in enumerate(LABEL_FIELDS):
        metrics = summary["per_label"][label]
        metrics["train_support_positive"] = sum(r[j] for r in y_train)
        metrics["train_support_negative"] = len(y_train) - metrics["train_support_positive"]
        for name, indices in (("train", train_indices), ("test", test_indices)):
            metrics[f"{name}_positive_groups"] = len({groups[i] for i in indices if labels[i][j] == 1})
        if not metrics["positive_class_evaluable"]:
            notes.append(f"{label}: no test positives; recall and positive-class F1 are null, not evidence of success.")
        elif not metrics["support_negative"]:
            notes.append(f"{label}: no test negatives; false-positive behavior and balanced accuracy cannot be assessed.")
        if metrics["train_positive_groups"] < 2:
            notes.append(f"{label}: training positives come from fewer than two independent groups.")
        estimator = model.named_steps["classifier"].estimators_[j]
        weights = estimator.coef_[0]
        positive = [int(i) for i in np.argsort(weights)[::-1] if weights[i] > 0][:15]
        negative = [int(i) for i in np.argsort(weights) if weights[i] < 0][:15]
        top_terms[label] = {"positive": [{"term": str(terms[i]), "weight": float(weights[i])} for i in positive],
                            "negative": [{"term": str(terms[i]), "weight": float(weights[i])} for i in negative]}
        scores.append(estimator.decision_function(x_test).tolist())

    report = {
        "schema_version": 2, "dataset_revision": DATASET_REVISION,
        "input_file": str(input_path.resolve()), "input_sha256": hashlib.sha256(content).hexdigest(),
        "rows_annotated": len(all_rows), "rows_used": len(rows),
        "rows_skipped_incomplete": len(excluded), "rows_removed_duplicate": len(duplicates),
        "train_rows": len(train_indices), "test_rows": len(test_indices),
        "train_sources": len({r["_source_group"] for r in all_rows if r["_split_group"] in {groups[i] for i in train_indices}}),
        "test_sources": len({r["_source_group"] for r in all_rows if r["_split_group"] in {groups[i] for i in test_indices}}),
        "train_split_groups": len({groups[i] for i in train_indices}),
        "test_split_groups": len({groups[i] for i in test_indices}),
        "split_group": group_field, "split_method": "GroupShuffleSplit; exact-duplicate-linked sources merged",
        "requested_test_group_fraction": test_size, "actual_test_row_fraction": len(test_indices) / len(rows),
        "text_fields": list(text_fields), "seed": seed,
        "parameters": {"C": c, "max_iter": max_iter, "class_weight": "balanced", "decision_threshold": 0.0, "ngram_range": [1, 2], "max_features": 100000},
        "software": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__, "joblib": joblib.__version__},
        **summary, "baselines": baselines, "top_terms": top_terms, "warnings": notes,
        "metric_policy": "Undefined precision/recall are null. Positive-class F1 is null when test support is zero. Supported macro-F1 lists included labels; the all-label zero-division variant is reported separately.",
    }
    assignments = {}
    for split, indices in (("train", train_indices), ("test", test_indices)):
        for i in indices:
            assignments[groups[i]] = split
    manifest = {"input_sha256": report["input_sha256"], "seed": seed,
                "rows": [{"record_id": r["_record_id"], "record_index": r["_record_index"],
                          "source_group": r["_source_group"], "split_group": r["_split_group"],
                          "split": assignments[r["_split_group"]]} for r in all_rows],
                "duplicates_removed": duplicates, "excluded": excluded}
    prediction_rows = []
    for k, index in enumerate(test_indices):
        item = {"record_id": rows[index]["_record_id"], "source_group": rows[index]["_source_group"], "split_group": groups[index], "test_set": "original"}
        for j, label in enumerate(LABEL_FIELDS):
            item.update({f"{label}_true": y_test[k][j], f"{label}_pred": predictions[k][j], f"{label}_score": scores[j][k]})
        item["all_labels_correct"] = int(y_test[k] == predictions[k])
        prediction_rows.append(item)
    if synthetic_rows:
        j = LABEL_FIELDS.index("label_ceo")
        synthetic_texts = [r["_model_text"] for r in synthetic_rows]
        all_predictions = model.predict(synthetic_texts).tolist()
        predicted = [row[j] for row in all_predictions]
        truth = [int(r["label_ceo"]) for r in synthetic_rows]
        estimator = model.named_steps["classifier"].estimators_[j]
        matrix = model.named_steps["tfidf"].transform(synthetic_texts)
        margins = estimator.decision_function(matrix).tolist()
        report["synthetic_ce_o_test"] = {
            "input_file": str(ceo_test_path.resolve()), "input_sha256": synthetic_sha,
            "test_rows": len(synthetic_rows), "metrics": binary_metrics(truth, predicted),
        }
        report["combined_ce_o_test"] = {
            "original_rows": len(y_test), "synthetic_rows": len(synthetic_rows),
            "metrics": binary_metrics([r[j] for r in y_test] + truth, [r[j] for r in predictions] + predicted),
            "interpretation": "Mixed original and synthetic test. Positive support may come entirely from synthetic rows.",
        }
        for row, target, pred, margin in zip(synthetic_rows, truth, predicted, margins):
            prediction_rows.append({"record_id": row["sample_id"], "source_group": normalize(row["title"]),
                                    "test_set": "synthetic", "label_ceo_true": target,
                                    "label_ceo_pred": pred, "label_ceo_score": margin})
    # Validate JSON before creating any files (NaN/Infinity are not valid metrics).
    report_json = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"schema_version": 2, "model": model, "label_fields": LABEL_FIELDS,
                 "text_fields": tuple(text_fields), "dataset_revision": DATASET_REVISION,
                 "input_sha256": report["input_sha256"]}, output_dir / "startup_interviews_svm.joblib")
    (output_dir / "metrics.json").write_text(report_json, encoding="utf-8")
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (output_dir / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(prediction_rows[0]))
        writer.writeheader()
        writer.writerows(prediction_rows)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA_DIR / "annotation_template.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "startup_interviews_svm_v2")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction of independent groups, not rows")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--text-fields", nargs="+", choices=ALLOWED_TEXT_FIELDS, default=list(TEXT_FIELDS))
    parser.add_argument("--group-field", default="title", help="Use founder_id when verified founder identifiers exist")
    parser.add_argument("--c", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=10000)
    ceo_options = parser.add_mutually_exclusive_group()
    ceo_options.add_argument("--ceo-test-csv", type=Path, help="Synthetic CE_O test CSV. By default uses ce_o_synthetic_test.csv next to --input if present.")
    ceo_options.add_argument("--no-ceo-test", action="store_true", help="Skip supplementary synthetic evaluation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ceo_test_path = args.ceo_test_csv
    if ceo_test_path is None and not args.no_ceo_test:
        sibling = args.input.with_name("ce_o_synthetic_test.csv")
        if sibling.is_file():
            ceo_test_path = sibling
    report = evaluate(args.input, args.output_dir, args.test_size, args.seed,
                      text_fields=tuple(args.text_fields), group_field=args.group_field,
                      c=args.c, max_iter=args.max_iter, ceo_test_path=ceo_test_path)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
