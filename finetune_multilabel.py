"""Fine-tune three BERT labels with training-only grouped validation and thresholds."""

import argparse
import gc
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from bert_ceo import BERT_MAX_LENGTH, BERT_MODEL, BERT_REVISION
from compare_models import load_split, write_csv
from train_baseline import LABEL_FIELDS, binary_metrics
from tune_ceo import select_threshold


def grouped_partitions(labels, groups, seed):
    for offset in range(32):
        splitter = GroupKFold(n_splits=3, shuffle=True, random_state=seed + offset)
        folds = list(splitter.split(labels, groups=groups))
        if all(np.all((0 < labels[index].sum(axis=0)) &
                      (labels[index].sum(axis=0) < len(index)))
               for fold in folds for index in fold):
            return folds, seed + offset
    raise ValueError("Could not make three grouped folds with both classes for every label.")


def encode(rows, tokenizer):
    columns = tokenizer([row["_model_text"] for row in rows], truncation=True, max_length=BERT_MAX_LENGTH)
    return [dict(zip(columns, values)) for values in zip(*columns.values(), strict=True)]


def make_batches(indices, encoded, random, batch_size):
    order = random.permutation(indices)
    batches = []
    for start in range(0, len(order), batch_size * 8):
        bucket = sorted(order[start:start + batch_size * 8], key=lambda i: len(encoded[i]["input_ids"]))
        batches.extend(bucket[i:i + batch_size] for i in range(0, len(bucket), batch_size))
    return [batches[i] for i in random.permutation(len(batches))]


def predict(model, tokenizer, encoded, indices, device):
    import torch

    model.eval()
    results = []
    with torch.inference_mode():
        for start in range(0, len(indices), 8):
            batch = tokenizer.pad([encoded[i] for i in indices[start:start + 8]], return_tensors="pt").to(device)
            results.append(model(**batch).logits.cpu().numpy())
    return np.concatenate(results).astype(np.float64)


def fit(checkpoint, tokenizer, encoded, labels, indices, validation, epochs, seed, device, microbatch):
    import torch
    from transformers import AutoModelForSequenceClassification, set_seed

    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, revision=BERT_REVISION, use_safetensors=True, num_labels=len(LABEL_FIELDS),
        problem_type="multi_label_classification",
        id2label=dict(enumerate(LABEL_FIELDS)), label2id={name: i for i, name in enumerate(LABEL_FIELDS)},
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, foreach=False)
    positives = labels[indices].sum(axis=0)
    weights = torch.as_tensor((len(indices) - positives) / positives, dtype=torch.float32, device=device)
    random = np.random.default_rng(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        batches = make_batches(indices, encoded, random, batch_size=8)
        for step, batch_indices in enumerate(batches, start=1):
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(batch_indices), microbatch):
                chunk = batch_indices[start:start + microbatch]
                batch = tokenizer.pad([encoded[i] for i in chunk], return_tensors="pt",
                                      pad_to_multiple_of=16).to(device)
                logits = model(**batch).logits
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits, torch.as_tensor(labels[chunk], dtype=torch.float32, device=device),
                    pos_weight=weights, reduction="sum",
                )
                (loss / (len(batch_indices) * len(LABEL_FIELDS))).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % 20 == 0:
                print(f"Epoch {epoch}/{epochs}: training batch {step}/{len(batches)}", flush=True)
        if validation is not None:
            history.append(predict(model, tokenizer, encoded, validation, device))
        print(f"Epoch {epoch}/{epochs} complete", flush=True)
    return model, history


def select_epochs(labels, out_of_fold):
    history = []
    for epoch, logits in enumerate(out_of_fold, start=1):
        per_label = {}
        for i, label in enumerate(LABEL_FIELDS):
            _, threshold, metrics = select_threshold(labels[:, i].tolist(), logits[:, i], default=0.0)
            per_label[label] = {"threshold_logit": threshold, "metrics": metrics}
        history.append({
            "epochs": epoch, "per_label": per_label,
            "macro_f1": sum(value["metrics"]["f1"] for value in per_label.values()) / len(LABEL_FIELDS),
        })
    return max(history, key=lambda item: (item["macro_f1"], -item["epochs"])), history


def run(input_path, split_path, comparison_dir, output, checkpoint, device, microbatch):
    import torch
    import transformers
    from transformers import AutoTokenizer

    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    train, test, manifest = load_split(input_path, split_path)
    fingerprint = hashlib.sha256(split_path.read_bytes()).hexdigest()
    comparison = json.loads((comparison_dir / "metrics.json").read_text(encoding="utf-8"))
    if fingerprint != comparison["split_manifest_sha256"]:
        raise ValueError("The reference model comparison must use exactly the same saved split.")
    seed = manifest["seed"]
    torch.set_num_threads(4)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    microbatch = microbatch or (2 if device == "mps" else 8)
    print(f"Verified split: {len(train)} training and {len(test)} test rows; device {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=BERT_REVISION)
    training_inputs = encode(train, tokenizer)
    labels = np.array([[int(row[label]) for label in LABEL_FIELDS] for row in train])
    groups = np.array([row["_split_group"] for row in train])
    folds, fold_seed = grouped_partitions(labels, groups, seed)
    epochs = 2
    out_of_fold = np.full((epochs, *labels.shape), np.nan)
    fold_details = []
    for number, (fitting, validation) in enumerate(folds, start=1):
        print(f"Grouped fold {number}/{len(folds)}", flush=True)
        model, history = fit(checkpoint, tokenizer, training_inputs, labels, fitting, validation,
                             epochs, seed, device, microbatch)
        out_of_fold[:, validation, :] = np.stack(history)
        fold_details.append({
            "rows_fit": len(fitting), "rows_validation": len(validation),
            "validation_ids": [train[i]["_record_id"] for i in validation],
            "validation_positives": dict(zip(LABEL_FIELDS, labels[validation].sum(axis=0).tolist())),
        })
        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
    if not np.isfinite(out_of_fold).all():
        raise ValueError("Missing or invalid grouped validation logits.")
    selected, history = select_epochs(labels, out_of_fold)
    print(f"Selected {selected['epochs']} epoch(s) and locked label thresholds; refitting", flush=True)
    model, _ = fit(checkpoint, tokenizer, training_inputs, labels, np.arange(len(train)), None,
                   selected["epochs"], seed, device, microbatch)

    test_inputs = encode(test, tokenizer)
    logits = predict(model, tokenizer, test_inputs, np.arange(len(test)), device)
    if not np.isfinite(logits).all():
        raise ValueError("Invalid test logits.")
    summary, predictions = [], []
    for i, label in enumerate(LABEL_FIELDS):
        threshold = selected["per_label"][label]["threshold_logit"]
        truth = [int(row[label]) for row in test]
        predicted = (logits[:, i] >= threshold).astype(int).tolist()
        metrics = binary_metrics(truth, predicted)
        summary.append({
            "label": label, "model": "bert_finetuned", "f1": metrics["f1"],
            "precision": metrics["precision"], "recall": metrics["recall"],
            "true_positives": metrics["confusion_matrix"]["tp"], "test_positives": metrics["support_positive"],
            "false_positives": metrics["confusion_matrix"]["fp"], "false_negatives": metrics["confusion_matrix"]["fn"],
            "true_negatives": metrics["confusion_matrix"]["tn"],
        })
        predictions.extend({
            "sample_id": row["_record_id"], "split_group": row["_split_group"], "label": label,
            "model": "bert_finetuned", "expected": expected, "predicted": prediction,
            "score": float(score), "threshold": threshold,
        } for row, expected, prediction, score in zip(test, truth, predicted, logits[:, i], strict=True))

    report = {
        "input_sha256": manifest["input_sha256"], "split_manifest_sha256": fingerprint,
        "train_rows": len(train), "test_rows": len(test), "seed": seed, "fold_seed": fold_seed,
        "folds": fold_details, "checkpoint": str(checkpoint), "default_revision": BERT_REVISION,
        "text_fields": ["output"], "max_tokens": BERT_MAX_LENGTH, "device": device,
        "learning_rate_fixed": 2e-5, "batch_size": 8, "microbatch_size": microbatch,
        "parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "loss": "Binary cross-entropy with logits; label-specific positive weights computed in each fit partition.",
        "selection": "Per-label thresholds maximize pooled out-of-fold F1. Epoch count maximizes mean label F1.",
        "validation_by_epoch": history, "selected": selected, "test_results": summary,
        "test_role": "Previously inspected, exploratory holdout.",
        "software": {"torch": torch.__version__, "transformers": transformers.__version__},
    }
    output.mkdir(parents=True, exist_ok=False)
    all_models = comparison["test_results"] + summary
    all_models.sort(key=lambda row: LABEL_FIELDS.index(row["label"]))
    write_csv(output / "model_comparison.csv", all_models)
    write_csv(output / "test_predictions.csv", predictions)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    model.save_pretrained(output / "finetuned_bert")
    tokenizer.save_pretrained(output / "finetuned_bert")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bert-checkpoint", default=BERT_MODEL)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--microbatch", type=int, choices=[1, 2, 4, 8])
    args = parser.parse_args()
    run(args.input, args.split_manifest, args.comparison_dir, args.output_dir,
        args.bert_checkpoint, args.device, args.microbatch)
