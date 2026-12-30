"""Compare SVM, Random Forest and frozen BERT on a saved multi-label split."""

import argparse
import csv
import hashlib
import json
import platform
import shutil
from pathlib import Path

import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from bert_ceo import BERT_MAX_LENGTH, BERT_MODEL, BERT_REVISION, encode_bert, load_bert
from train_baseline import LABEL_FIELDS, binary_metrics, deduplicate_and_group, read_labeled_rows
from tune_ceo import candidates, grouped_folds, model_scores, select_threshold


def load_split(input_path, manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(input_path.read_bytes()).hexdigest()
    if fingerprint != manifest["input_sha256"]:
        raise ValueError("The dataset does not match the saved split fingerprint.")
    annotated, excluded = read_labeled_rows(input_path, group_field=manifest.get("group_field", "title"))
    rows, duplicates = deduplicate_and_group(annotated)
    if duplicates != manifest["duplicates_removed"] or excluded != len(manifest["excluded"]):
        raise ValueError("The saved exclusions or duplicate assignments disagree with the dataset.")
    saved_rows = manifest["rows"]
    assignments = {item["record_id"]: item for item in saved_rows}
    if len(assignments) != len(saved_rows) or assignments.keys() != {row["_record_id"] for row in annotated}:
        raise ValueError("The split manifest must cover every labeled row exactly once.")

    partitions = {"train": [], "test": []}
    groups = {}
    for row in annotated:
        item = assignments[row["_record_id"]]
        if any(item[field] != row[f"_{field}"] for field in ("source_group", "split_group", "record_index")):
            raise ValueError(f"Saved group or row index differs for {row['_record_id']}.")
        if item["split"] not in partitions or groups.setdefault(row["_split_group"], item["split"]) != item["split"]:
            raise ValueError("The manifest has an invalid split or assigns a source group to both sides.")
    for row in rows:
        partitions[assignments[row["_record_id"]]["split"]].append(row)
    return partitions["train"], partitions["test"], manifest


def model_candidates(train_text, folds, seed):
    defaults = {
        "svm": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), max_features=100_000),
            LinearSVC(class_weight="balanced", random_state=seed, max_iter=10_000),
        ),
        "random_forest": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), max_features=100_000),
            RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=4),
        ),
    }
    capacity = min(min(len(fit), TfidfVectorizer(ngram_range=(1, 2)).fit_transform(
        train_text[fit]).shape[1]) for fit, _ in folds)
    yield from candidates(seed, [150] if capacity > 150 else [], defaults)
    for c in (0.01, 0.1, 1.0, 10.0, 100.0):
        yield "bert", {"C": c, "class_weight": "balanced"}, LogisticRegression(
            C=c, class_weight="balanced", max_iter=2000,
        )


def tune_label(label, features, train, groups, seed):
    truth = np.array([int(row[label]) for row in train])
    folds, fold_seed = grouped_folds(features["svm"], truth, groups, seed)
    validation_indices = sorted(int(index) for _, valid in folds for index in valid)
    if validation_indices != list(range(len(train))):
        raise ValueError("Every training row must be validated in exactly one fold.")
    fold_rows = []
    for fit, valid in folds:
        if set(groups[fit]) & set(groups[valid]):
            raise ValueError("Source groups overlap inside a validation fold.")
        fold_rows.append({
            "training_rows": len(fit),
            "validation_rows": len(valid),
            "validation_positives": int(truth[valid].sum()),
            "validation_ids": [train[index]["_record_id"] for index in valid],
        })
    report = {"fold_seed": fold_seed, "folds": fold_rows, "candidates": {}, "selected": {}}
    winners = {}
    for name, settings, candidate in model_candidates(features["svm"], folds, seed):
        x = features[name]
        scores = np.empty(len(train))
        for fit, valid in folds:
            fitted = clone(candidate).fit(x[fit], truth[fit])
            scores[valid] = model_scores(fitted, x[valid])
        default = 0.5 if name == "random_forest" else 0.0
        rank, threshold, metrics = select_threshold(truth.tolist(), scores, default)
        result = {"settings": settings, "threshold": threshold, "oof_metrics": metrics}
        report["candidates"].setdefault(name, []).append(result)
        if name not in winners or rank > winners[name][0]:
            winners[name] = rank, candidate, threshold
            report["selected"][name] = result

    fitted = {name: (clone(candidate).fit(features[name], truth), threshold)
              for name, (_, candidate, threshold) in winners.items()}
    return fitted, report


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(input_path, split_path, output, checkpoint):
    import torch
    import transformers

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    train, test, manifest = load_split(input_path, split_path)
    print(f"Verified saved split: {len(train)} training, {len(test)} test", flush=True)
    seed = manifest["seed"]
    train_text = np.array([row["_model_text"] for row in train])
    test_text = np.array([row["_model_text"] for row in test])
    groups = np.array([row["_split_group"] for row in train])
    tokenizer, encoder = load_bert(checkpoint)
    print("Encoding training answers with pretrained BERT", flush=True)
    train_x = {"svm": train_text, "random_forest": train_text,
               "bert": encode_bert(train_text.tolist(), tokenizer, encoder, BERT_MAX_LENGTH)}
    fitted, validation = {}, {}
    for label in LABEL_FIELDS:
        print(f"Selecting {label} settings in grouped training folds", flush=True)
        fitted[label], validation[label] = tune_label(label, train_x, train, groups, seed)

    print("Settings and thresholds fixed; scoring the saved test set", flush=True)
    test_x = {"svm": test_text, "random_forest": test_text,
              "bert": encode_bert(test_text.tolist(), tokenizer, encoder, BERT_MAX_LENGTH)}
    summary, predictions = [], []
    for label in LABEL_FIELDS:
        truth = [int(row[label]) for row in test]
        for name, (model, threshold) in fitted[label].items():
            scores = model_scores(model, test_x[name])
            predicted = (scores >= threshold).astype(int).tolist()
            metrics = binary_metrics(truth, predicted)
            summary.append({
                "label": label, "model": name, "f1": metrics["f1"], "precision": metrics["precision"],
                "recall": metrics["recall"], "true_positives": metrics["confusion_matrix"]["tp"],
                "test_positives": metrics["support_positive"],
                "false_positives": metrics["confusion_matrix"]["fp"],
                "false_negatives": metrics["confusion_matrix"]["fn"],
                "true_negatives": metrics["confusion_matrix"]["tn"],
            })
            predictions.extend({
                "sample_id": row["_record_id"], "split_group": row["_split_group"],
                "label": label, "model": name, "expected": expected, "predicted": prediction,
                "score": float(score), "threshold": threshold,
            } for row, expected, prediction, score in zip(test, truth, predicted, scores, strict=True))

    report = {
        "input_sha256": manifest["input_sha256"], "input_file": str(input_path),
        "split_manifest_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        "seed": seed, "train_rows": len(train), "test_rows": len(test),
        "train_source_groups": len(set(groups)), "test_source_groups": len({row["_split_group"] for row in test}),
        "text_fields": ["output"], "source_group_field": manifest.get("group_field", "title"),
        "bert": {"checkpoint": str(checkpoint), "base_model": BERT_MODEL, "default_revision": BERT_REVISION,
                 "max_tokens": BERT_MAX_LENGTH,
                 "method": "Frozen pretrained encoder, attention-masked mean pooling with L2 normalization, logistic regression"},
        "selection": "Per-label F1 on pooled grouped out-of-fold training scores; ties favor fewer false positives, then threshold closer to the model default.",
        "test_role": "Previously inspected holdout; exploratory comparison on the main annotation table only.",
        "software": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "numpy": np.__version__, "torch": torch.__version__, "transformers": transformers.__version__},
        "validation": validation, "test_results": summary,
    }
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "model_comparison.csv", summary)
    write_csv(output / "test_predictions.csv", predictions)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    shutil.copyfile(split_path, output / "split_manifest.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bert-checkpoint", default=BERT_MODEL)
    args = parser.parse_args()
    run(args.input, args.split_manifest, args.output_dir, args.bert_checkpoint)
