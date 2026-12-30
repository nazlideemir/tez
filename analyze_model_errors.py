"""Audit test errors and explain selected SVM and fine-tuned BERT predictions."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from bert_ceo import BERT_MAX_LENGTH
from compare_models import load_split, model_candidates, write_csv
from finetune_multilabel import grouped_partitions
from train_baseline import LABEL_FIELDS, binary_metrics
from tune_ceo import select_threshold


# Illustrative cases chosen from the original comparison before scoring fine-tuned BERT.
CASES = (
    ("label_ip", "external_mid_ip_005"),
    ("label_ip", "external_mid_ip_009"),
    ("label_go", "external_go_007"),
    ("label_go", "startup_interviews_000430"),
    ("label_ceo", "external_ceo_017"),
    ("label_ceo", "pilot_interviews_000023"),
)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def score_contributions(sparse_row, estimator, names):
    weights = estimator.coef_[0]
    values = [(names[i], value * weights[i]) for i, value in zip(sparse_row.indices, sparse_row.data)]
    return values


def masked_contributions(text, tokenizer, model, label_index, device):
    import torch

    encoded = tokenizer(text, truncation=True, max_length=BERT_MAX_LENGTH,
                        return_offsets_mapping=True, return_tensors="pt")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    words = {}
    for match in re.finditer(r"\w+(?:['’\-]\w+)*", text):
        positions = [i for i, (start, end) in enumerate(offsets)
                     if end > start and match.start() < end and start < match.end()]
        if positions and offsets[positions[-1]][1] >= match.end():
            words[match.start()] = (match.group(), positions)
    encoded = dict(encoded.to(device))
    contributions = []
    with torch.inference_mode():
        original = model(**encoded).logits[0, label_index].item()
        items = list(words.items())
        for start in range(0, len(items), 8):
            group = items[start:start + 8]
            batch = {name: value.repeat(len(group), 1) for name, value in encoded.items()}
            for i, (_, (_, positions)) in enumerate(group):
                batch["input_ids"][i, positions] = tokenizer.mask_token_id
            masked = model(**batch).logits[:, label_index].cpu().tolist()
            contributions.extend((f"{word} [offset {offset}]", original - score)
                                 for (offset, (word, _)), score in zip(group, masked, strict=True))
    return original, contributions


def contribution_summary(items):
    ranked = sorted(items, key=lambda item: item[1])
    return {"increases_score": [(name, float(value)) for name, value in reversed(ranked[-3:]) if value > 0],
            "decreases_score": [(name, float(value)) for name, value in ranked[:3] if value < 0]}


def length_diagnostic(train, test, train_tokens, test_tokens, seed):
    train_x, test_x = (np.log1p(lengths).reshape(-1, 1) for lengths in (train_tokens, test_tokens))
    labels = np.array([[int(row[label]) for label in LABEL_FIELDS] for row in train])
    groups = np.array([row["_split_group"] for row in train])
    folds, fold_seed = grouped_partitions(labels, groups, seed)
    per_label = {}
    for index, label in enumerate(LABEL_FIELDS):
        y = labels[:, index]
        out_of_fold = np.empty(len(train))
        for fit, valid in folds:
            model = LogisticRegression(class_weight="balanced").fit(train_x[fit], y[fit])
            out_of_fold[valid] = model.decision_function(train_x[valid])
        _, threshold, cv = select_threshold(y.tolist(), out_of_fold, default=0.0)
        model = LogisticRegression(class_weight="balanced").fit(train_x, y)
        truth = [int(row[label]) for row in test]
        predicted = (model.decision_function(test_x) >= threshold).astype(int).tolist()
        per_label[label] = {
            "train_cv": cv, "threshold": threshold, "test": binary_metrics(truth, predicted),
            "train_tokens_above_256_by_label": dict(Counter(map(int, y[train_tokens > BERT_MAX_LENGTH]))),
            "test_tokens_above_256_by_label": dict(Counter(
                target for target, length in zip(truth, test_tokens, strict=True) if length > BERT_MAX_LENGTH)),
        }
    return {"scope": "Only log token count as a feature, with thresholds selected in grouped training folds.",
            "train_rows": len(train), "test_rows": len(test), "fold_seed": fold_seed, "labels": per_label}


def source_overlap_candidates(train, test):
    partitions = []
    for rows in (train, test):
        prefixes = {}
        for row in rows:
            prefix, separator, _ = row["_source_group"].partition(" - ")
            if separator and row["_record_id"].startswith("startup_interviews_"):
                prefixes.setdefault(prefix, []).append(row["_record_id"])
        partitions.append(prefixes)
    left, right = partitions
    return [{
        "shared_title_prefix": prefix,
        "train_rows": len(left[prefix]),
        "test_rows": len(right[prefix]),
        "train_ids": "|".join(left[prefix]),
        "test_ids": "|".join(right[prefix]),
    } for prefix in sorted(left.keys() & right.keys())]


def run(input_path, split_path, comparison_dir, finetuned_dir, output, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    train, test, manifest = load_split(input_path, split_path)
    fingerprint = hashlib.sha256(split_path.read_bytes()).hexdigest()
    for directory in (comparison_dir, finetuned_dir):
        report = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        if report["split_manifest_sha256"] != fingerprint:
            raise ValueError(f"Split mismatch in {directory}.")
    reference = json.loads((comparison_dir / "metrics.json").read_text(encoding="utf-8"))
    baseline = read_csv(comparison_dir / "test_predictions.csv")
    fine = read_csv(finetuned_dir / "test_predictions.csv")
    indexed = {(row["label"], row["sample_id"], row["model"]): row for row in baseline + fine}
    test_rows = {row["_record_id"]: row for row in test}
    torch.set_num_threads(4)
    checkpoint = finetuned_dir / "finetuned_bert"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, use_safetensors=True, local_files_only=True,
    ).to(device).eval()
    if tuple(model.config.id2label.values()) != LABEL_FIELDS:
        raise ValueError("Unexpected label order in the BERT checkpoint.")
    def lengths(rows):
        ids = tokenizer([row["_model_text"] for row in rows], truncation=False, verbose=False)["input_ids"]
        return np.array([len(tokens) for tokens in ids])

    train_tokens, test_tokens = lengths(train), lengths(test)
    tokens_by_id = {row["_record_id"]: int(length) for row, length in zip(test, test_tokens, strict=True)}
    diagnostic = length_diagnostic(train, test, train_tokens, test_tokens, manifest["seed"])

    errors = []
    for (label, sample_id, name), result in indexed.items():
        sample = test_rows[sample_id]
        if result["expected"] != sample[label]:
            raise ValueError(f"Prediction labels differ from the dataset for {sample_id}.")
        if result["expected"] == result["predicted"]:
            continue
        errors.append({
            "label": label, "model": name, "sample_id": sample_id,
            "error": "FN" if result["expected"] == "1" else "FP",
            "score": result["score"], "threshold": result["threshold"],
            "token_count": tokens_by_id[sample_id], "bert_input_truncated": tokens_by_id[sample_id] > BERT_MAX_LENGTH,
            "label_origin": sample.get(f"{label}_origin", ""), "source_title": sample["title"],
        })

    train_text = np.array([row["_model_text"] for row in train])
    explanations = []
    for label in LABEL_FIELDS:
        cases = [sample_id for target, sample_id in CASES if target == label]
        settings = reference["validation"][label]["selected"]["svm"]["settings"]
        candidates = model_candidates(train_text, [(np.arange(len(train_text)), [])], manifest["seed"])
        svm = next(model for name, config, model in candidates if name == "svm" and config == settings)
        svm.fit(train_text, [int(row[label]) for row in train])
        vectorizer, estimator = (step[1] for step in svm.steps)
        names = vectorizer.get_feature_names_out()
        for sample_id in cases:
            text = test_rows[sample_id]["_model_text"]
            case_info = {"label": label, "sample_id": sample_id, "tokens": tokens_by_id[sample_id]}
            stored_svm = indexed[label, sample_id, "svm"]
            terms = score_contributions(vectorizer.transform([text]), estimator, names)
            margin = sum(value for _, value in terms) + estimator.intercept_[0]
            if not np.isclose(margin, float(stored_svm["score"]), atol=1e-5):
                raise ValueError(f"Reconstructed SVM does not match the recorded score for {sample_id}.")
            explanations.append({**case_info, "model": "svm", "expected": int(stored_svm["expected"]),
                                 "predicted": int(stored_svm["predicted"]), "score": float(margin),
                                 **contribution_summary(terms)})
            stored_bert = indexed[label, sample_id, "bert_finetuned"]
            logit, effects = masked_contributions(text, tokenizer, model, LABEL_FIELDS.index(label), device)
            if not np.isclose(logit, float(stored_bert["score"]), atol=2e-3):
                raise ValueError(f"Reloaded BERT does not match the recorded logit for {sample_id}.")
            explanations.append({**case_info, "model": "bert_finetuned", "expected": int(stored_bert["expected"]),
                                 "predicted": int(stored_bert["predicted"]), "score": logit,
                                 **contribution_summary(effects)})
    write_csv(output / "error_analysis.csv", errors)
    source_candidates = source_overlap_candidates(train, test)
    if source_candidates:
        write_csv(output / "source_overlap_candidates.csv", source_candidates)
    report = {
        "methods": {"svm": "Signed, additive TF-IDF feature contributions to the decision margin.",
                    "bert_finetuned": "Local sensitivity: change in logit after masking one word and its wordpieces; not causal evidence."},
        "source_overlap": {"method": "Shared upstream title prefix before the first spaced hyphen. Candidate only; no video IDs available.",
                           "shared_prefixes": len(source_candidates),
                           "test_rows_with_shared_prefix": sum(row["test_rows"] for row in source_candidates)},
        "test_rows_truncated_at_256": sum(n > BERT_MAX_LENGTH for n in tokens_by_id.values()),
        "error_totals": [{"label": label, "model": name, "error": error, "rows": n}
                         for (label, name, error), n in sorted(Counter(
                             (row["label"], row["model"], row["error"]) for row in errors).items())],
        "examples": explanations,
    }
    (output / "token_length_diagnostic.json").write_text(
        json.dumps(diagnostic, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "explanations.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--finetuned-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    run(args.input, args.split_manifest, args.comparison_dir, args.finetuned_dir, args.output_dir, args.device)
