"""Evaluate the saved model settings on a source-disjoint external pilot."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from bert_ceo import BERT_MAX_LENGTH, BERT_MODEL, BERT_REVISION, encode_bert, load_bert
from compare_models import load_split, model_candidates, write_csv
from group_sources import source_group
from train_baseline import LABEL_FIELDS, binary_metrics, normalize
from tune_ceo import model_scores


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_external(path, previous):
    rows = read_csv(path)
    required = {"sample_id", "entity", "focus_label", "source_url", "output", "split",
                "annotation_origin", *LABEL_FIELDS}
    if not rows or not required <= rows[0].keys():
        raise ValueError("The external CSV must contain source URLs, text and all three labels.")
    previous_groups = {normalize(source_group(row)) for row in previous}
    previous_ids = {row["_record_id"] for row in previous}
    previous_text = {normalize(row["_model_text"]) for row in previous}
    seen_ids, seen_text = set(), set()
    for row in rows:
        if None in row or None in row.values() or not all(row[field].strip() for field in required):
            raise ValueError("Malformed or incomplete external record.")
        name, text = row["sample_id"], normalize(row["output"])
        group = normalize(source_group({**row, "title": row["entity"]}))
        if row["split"] != "external_test" or any(row[label] not in {"0", "1"} for label in LABEL_FIELDS):
            raise ValueError(f"Invalid split or label on {name}.")
        if name in previous_ids or text in previous_text or group in previous_groups:
            raise ValueError(f"External row overlaps the reference data: {name}.")
        if name in seen_ids or text in seen_text:
            raise ValueError(f"Repeated external ID or excerpt: {name}.")
        row["source_group_id"] = group
        seen_ids.add(name)
        seen_text.add(text)
    return rows


def run(input_path, reference, external_path, output, checkpoint):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    split_path = reference / "split_manifest.json"
    metrics_path = reference / "metrics.json"
    original = json.loads(metrics_path.read_text(encoding="utf-8"))
    train, test, split = load_split(input_path, split_path)
    if (original["input_sha256"] != split["input_sha256"]
            or original["split_manifest_sha256"] != fingerprint(split_path)
            or original["text_fields"] != ["output"]
            or original["bert"]["max_tokens"] != BERT_MAX_LENGTH
            or original["bert"]["base_model"] != BERT_MODEL
            or original["bert"]["default_revision"] != BERT_REVISION):
        raise ValueError("Reference settings do not match the dataset, split or encoder.")
    external = load_external(external_path, train + test)
    original_rows = read_csv(reference / "test_predictions.csv")
    saved = {(row["label"], row["model"], row["sample_id"]): row for row in original_rows}
    if len(saved) != len(original_rows):
        raise ValueError("Duplicate reference prediction.")
    print(f"Verified {len(train)} training rows and {len(external)} external rows.", flush=True)

    tokenizer, encoder = load_bert(checkpoint)
    arrays = []
    for label, rows, field in (("training", train, "_model_text"), ("reference", test, "_model_text"),
                               ("external", external, "output")):
        print(f"Encoding {label} passages with frozen BERT.", flush=True)
        texts = np.array([row[field].strip() for row in rows])
        arrays.append({"svm": texts, "random_forest": texts,
                       "bert": encode_bert(texts.tolist(), tokenizer, encoder, BERT_MAX_LENGTH)})
    train_x, reference_x, external_x = arrays

    comparisons, predictions = [], []
    max_delta = 0.0
    for label in LABEL_FIELDS:
        selected = original["validation"][label]["selected"]
        configs = {name: estimator for name, settings, estimator in model_candidates(
                   train_x["svm"], [(np.arange(len(train)), [])], split["seed"])
                   if settings == selected[name]["settings"]}
        if configs.keys() != selected.keys():
            raise ValueError(f"Could not restore all selected settings for {label}.")
        train_y = [int(row[label]) for row in train]
        expected = [int(row[label]) for row in external]
        for name, model in configs.items():
            threshold = selected[name]["threshold"]
            model.fit(train_x[name], train_y)
            reference_scores = model_scores(model, reference_x[name])
            old = [saved[label, name, row["_record_id"]] for row in test]
            if any(float(row["threshold"]) != threshold for row in old):
                raise ValueError(f"Saved threshold mismatch for {label}/{name}.")
            old_scores = np.array([float(row["score"]) for row in old])
            max_delta = max(max_delta, float(np.max(np.abs(reference_scores - old_scores))))
            if (not np.allclose(reference_scores, old_scores, atol=1e-5, rtol=1e-5)
                    or (reference_scores >= threshold).astype(int).tolist()
                    != [int(row["predicted"]) for row in old]):
                raise ValueError(f"Refit did not reproduce the reference predictions for {label}/{name}.")
            scores = model_scores(model, external_x[name])
            predicted = (scores >= threshold).astype(int).tolist()
            metrics = binary_metrics(expected, predicted)
            counts = metrics["confusion_matrix"]
            comparisons.append({
                "label": label, "model": name, "f1": metrics["f1"], "precision": metrics["precision"],
                "recall": metrics["recall"], "true_positives": counts["tp"],
                "test_positives": metrics["support_positive"], "false_positives": counts["fp"],
                "false_negatives": counts["fn"], "true_negatives": counts["tn"],
            })
            predictions.extend({
                "sample_id": row["sample_id"], "entity": row["entity"], "focus_label": row["focus_label"],
                "source_url": row["source_url"], "label": label, "model": name,
                "expected": target, "predicted": prediction, "score": float(score), "threshold": threshold,
            } for row, target, prediction, score in zip(external, expected, predicted, scores, strict=True))
        print(f"Verified reference and evaluated external predictions for {label}.", flush=True)

    go_focus = [row for row in predictions if row["label"] == "label_go" and row["focus_label"] == "GO"]
    go_cases = {name: {
        "growth_intentions_found": sum(row["expected"] == row["predicted"] == 1 for row in go_focus if row["model"] == name),
        "growth_intentions": sum(row["expected"] == 1 for row in go_focus if row["model"] == name),
        "historical_growth_false_positives": sum(row["expected"] == 0 and row["predicted"] == 1 for row in go_focus
                                                if row["model"] == name),
        "historical_growth_cases": sum(row["expected"] == 0 for row in go_focus if row["model"] == name),
    } for name in train_x}
    report = {
        "reference_input_sha256": split["input_sha256"],
        "reference_split_sha256": fingerprint(split_path),
        "reference_metrics_sha256": fingerprint(metrics_path),
        "external_input": str(external_path),
        "external_input_sha256": fingerprint(external_path),
        "seed": split["seed"], "train_rows": len(train), "reference_test_rows": len(test),
        "external_test_rows": len(external),
        "external_source_groups": len({row["source_group_id"] for row in external}),
        "annotation_origins": sorted({row["annotation_origin"] for row in external}),
        "reproduced_reference_predictions": len(test) * len(comparisons),
        "max_absolute_reference_score_difference": max_delta,
        "selection": "Reused v9 model settings and per-label thresholds; fit only on its original training rows.",
        "external_role": "Source-disjoint exploratory pilot with AI-coded reference labels.",
        "go_focus_cases": go_cases, "test_results": comparisons,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "model_comparison.csv", comparisons)
    write_csv(output / "test_predictions.csv", predictions)
    write_csv(output / "go_focus_predictions.csv", go_focus)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, required=True)
    parser.add_argument("--external-input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bert-checkpoint", default=BERT_MODEL)
    args = parser.parse_args()
    run(args.input, args.reference_dir, args.external_input, args.output_dir, args.bert_checkpoint)
