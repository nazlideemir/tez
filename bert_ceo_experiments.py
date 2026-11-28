"""Measure the effect of question context or end-to-end BERT fine-tuning on CE_O."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from bert_ceo import BERT_MAX_LENGTH, BERT_MODEL, BERT_REVISION
from improve_ceo import load_experiment
from train_baseline import binary_metrics, normalize
from tune_ceo import grouped_folds


def fit_bert(checkpoint, tokenizer, encoded, labels, fit, validation, epochs, seed, device):
    import torch
    from transformers import AutoModelForSequenceClassification, set_seed

    set_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, revision=BERT_REVISION, use_safetensors=True, num_labels=2,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, foreach=False)
    microbatch_size = 2 if device == "mps" else 8
    counts = np.bincount(labels[fit], minlength=2)
    weights = torch.tensor(len(fit) / (2 * counts), dtype=torch.float32, device=device)
    random = np.random.default_rng(seed)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = random.permutation(fit)
        # Length buckets reduce padding while preserving shuffled minibatch order.
        batches = []
        for start in range(0, len(order), 64):
            bucket = sorted(order[start:start + 64], key=lambda i: len(encoded[i]["input_ids"]))
            batches.extend(bucket[i:i + 8] for i in range(0, len(bucket), 8))
        for index in random.permutation(len(batches)):
            indices = batches[index]
            optimizer.zero_grad(set_to_none=True)
            for start in range(0, len(indices), microbatch_size):
                microbatch = indices[start:start + microbatch_size]
                batch = tokenizer.pad([encoded[i] for i in microbatch], return_tensors="pt",
                                      pad_to_multiple_of=32).to(device)
                targets = torch.tensor(labels[microbatch], device=device)
                logits = model(**batch).logits
                loss = torch.nn.functional.cross_entropy(logits, targets, weight=weights, reduction="sum")
                (loss / len(indices)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        if validation is not None:
            probabilities = predict_bert(model, tokenizer, encoded, validation, device)
            history.append(binary_metrics(labels[validation].tolist(), classify(probabilities)))
        suffix = f", validation F1 {history[-1]['f1']:.3f}" if history else ""
        print(f"Fine-tuning seed {seed}, epoch {epoch}/{epochs}{suffix}", flush=True)
    return model, history


def predict_bert(model, tokenizer, encoded, indices, device):
    import torch

    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(indices), 8):
            batch = tokenizer.pad([encoded[i] for i in indices[start:start + 8]], return_tensors="pt").to(device)
            probabilities.extend(model(**batch).logits.softmax(dim=1)[:, 1].cpu().tolist())
    return probabilities


def classify(probabilities):
    return [int(score > 0.5) for score in probabilities]


def finetune_experiment(training, cases, seed, checkpoint, output, save_model, device="auto"):
    import torch
    from transformers import AutoTokenizer

    torch.set_num_threads(6)
    if device == "auto":
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=BERT_REVISION)
    rows = training + cases
    columns = tokenizer([row["output"] for row in rows], truncation=True, max_length=BERT_MAX_LENGTH)
    encoded = [dict(zip(columns, values)) for values in zip(*columns.values())]
    labels = np.array([int(row["label_ceo"]) for row in training])
    texts = [row["output"] for row in training]
    groups = np.array([normalize(row["source_group"]) for row in training])
    other_origins = [i for i, row in enumerate(training) if row["origin"] == "synthetic"]
    folds, fold_seed = grouped_folds(texts, labels, groups, seed)
    # Choose a fold with the most positives; ties use fold order.
    def validation_size(fold):
        return int(labels[fold[1]].sum())

    fit, validation = max(folds, key=validation_size)
    # Synthetic negatives from validation sources do not participate in epoch selection.
    validation = np.array([i for i in validation if i not in other_origins], dtype=int)
    if len(set(labels[validation])) != 2:
        raise ValueError("Fine-tuning validation requires both classes after removing synthetic rows.")
    selector, history = fit_bert(
        checkpoint, tokenizer, encoded, labels, fit, validation, 3, seed, device,
    )
    del selector
    if device == "mps":
        torch.mps.empty_cache()
    epochs = max(range(1, 4), key=lambda i: (history[i - 1]["f1"], -i))
    print(f"Selected {epochs} epoch(s) on source-disjoint validation; refitting on all training rows.", flush=True)
    predictions = {}
    for refit_seed in (seed, seed + 1):
        model, _ = fit_bert(checkpoint, tokenizer, encoded, labels, np.arange(len(training)),
                            None, epochs, refit_seed, device)
        indices = np.arange(len(training), len(rows))
        predictions[f"finetuned_seed_{refit_seed}"] = predict_bert(model, tokenizer, encoded, indices, device)
        if save_model and refit_seed == seed:
            model.save_pretrained(output / "finetuned_bert")
            tokenizer.save_pretrained(output / "finetuned_bert")
        del model
    details = {
        "device": device, "learning_rate": 2e-5, "batch_size": 8, "max_tokens": BERT_MAX_LENGTH,
        "microbatch_size": 2 if device == "mps" else 8,
        "fold_seed": fold_seed, "validation_rows": len(validation),
        "validation_positive_sources": len(set(groups[validation][labels[validation] == 1])),
        "selection_train_sources": len(set(groups[fit])),
        "validation_sources": len(set(groups[validation])),
        "validation_by_epoch": history, "selected_epochs": epochs, "refit_seeds": [seed, seed + 1],
        "loss": "Class-weighted cross-entropy; weights computed from each fit partition.",
    }
    return predictions, details


def context_experiment(training, original, fresh, synthetic, seed, data, checkpoint, output):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from bert_ceo import encode_bert, load_bert
    from train_baseline import read_labeled_rows

    rows = training + original + fresh + synthetic
    texts = [row["output"] for row in rows]
    train_count = len(training)
    labels = [int(row["label_ceo"]) for row in training]
    annotations, _ = read_labeled_rows(data / "annotation_template.csv")
    questions_by_id = {row["_record_id"]: row.get("instruction", "").strip() for row in annotations}
    questions = [questions_by_id.get(row["sample_id"], "") if row.get("origin") == "original" else ""
                 for row in rows]
    paired = [i for i, question in enumerate(questions) if question]
    if not paired:
        raise ValueError("No interview questions are available in instruction.")

    tokenizer, encoder = load_bert(checkpoint)
    question_inputs = [questions[i] for i in paired]
    offsets = tokenizer(question_inputs, add_special_tokens=False, truncation=True, max_length=48,
                        return_offsets_mapping=True)["offset_mapping"]
    question_inputs = [question[:spans[-1][1]] if spans else "" for question, spans in zip(question_inputs, offsets)]
    base = encode_bert(texts, tokenizer, encoder, BERT_MAX_LENGTH)
    contextual = base.copy()
    contextual[paired] = encode_bert([texts[i] for i in paired], tokenizer, encoder,
                                     BERT_MAX_LENGTH, questions=question_inputs)
    predictions = {}
    for name, embeddings in (("frozen_answer", base), ("frozen_question_answer", contextual)):
        classifier = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
        classifier.fit(embeddings[:train_count], labels)
        predictions[name] = classifier.predict_proba(embeddings[train_count:])[:, 1].tolist()
        joblib.dump({"model": classifier, "bert_revision": BERT_REVISION, "checkpoint": str(checkpoint),
                     "max_tokens": BERT_MAX_LENGTH, "question_max_tokens": 48 if name.endswith("question_answer") else None,
                     "label": "label_ceo"}, output / f"{name}.joblib")

    # A paired-input effect is interpretable only where a question was available.
    paired_test = [i - train_count for i in paired if i >= train_count]
    cases = rows[train_count:]
    truth = [int(cases[i]["label_ceo"]) for i in paired_test]
    details = {
        "max_tokens": BERT_MAX_LENGTH, "max_question_content_tokens": 48,
        "questions_train": sum(i < train_count for i in paired), "questions_test": len(paired_test),
        "positive_train_rows_with_question": sum(labels[i] for i in paired if i < train_count),
        "positive_test_rows_with_question": sum(truth),
        "test_rows_with_question": {
            name: binary_metrics(truth, classify([scores[i] for i in paired_test]))
            for name, scores in predictions.items()
        },
    }
    return predictions, details


def write_results(output, training, original, fresh, synthetic, manifest, predictions, details):
    cases = original + fresh + synthetic
    sections = ["original"] * len(original) + ["new_founder_quotes"] * len(fresh)
    sections += ["prior_synthetic"] * len(synthetic)
    truth = [int(row["label_ceo"]) for row in cases]
    decisions = {name: classify(scores) for name, scores in predictions.items()}
    test_results = {}
    for section in ("original", "new_founder_quotes", "real_combined", "prior_synthetic"):
        indices = [i for i, name in enumerate(sections)
                   if name == section or (section == "real_combined" and name != "prior_synthetic")]
        test_results[section] = {
            name: binary_metrics([truth[i] for i in indices], [values[i] for i in indices])
            for name, values in decisions.items()
        }
    with (output / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test_set", "sample_id", "source_group", "expected_ce_o",
                         *(col for name in predictions for col in (name, f"{name}_probability"))])
        for i, row in enumerate(cases):
            writer.writerow([sections[i], row["sample_id"], row["source_group"], truth[i],
                             *(v for name in predictions for v in (decisions[name][i], predictions[name][i]))])
    report = {
        "bert_revision": BERT_REVISION, "original_sha256": manifest["input_sha256"],
        "training_rows": len(training), "training_positives": sum(int(r["label_ceo"]) for r in training),
        "test_role": "Previously inspected development test.", "experiment": details,
        "test_results": test_results,
    }
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("finetune", "context"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/startup_interviews"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/startup_interviews_svm_v4"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bert-checkpoint", default=BERT_MODEL)
    parser.add_argument("--save-model", action="store_true", help="Save the first full-training refit checkpoint.")
    parser.add_argument("--device", choices=("auto", "cpu", "mps"), default="auto")
    args = parser.parse_args()
    training, original, fresh, synthetic, manifest, _ = load_experiment(args.data_dir, args.baseline_dir)
    output = args.output_dir or Path(f"outputs/ce_o_bert_{args.experiment}")
    output.mkdir(parents=True, exist_ok=False)
    cases = original + fresh + synthetic
    if args.experiment == "finetune":
        predictions, details = finetune_experiment(
            training, cases, manifest["seed"], args.bert_checkpoint, output, args.save_model, args.device,
        )
    else:
        predictions, details = context_experiment(
            training, original, fresh, synthetic, manifest["seed"], args.data_dir, args.bert_checkpoint, output,
        )
    report = write_results(output, training, original, fresh, synthetic, manifest, predictions, details)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
