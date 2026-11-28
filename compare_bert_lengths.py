"""Compare answer length strategies with frozen BERT and a row-level classifier."""

import csv
import hashlib
import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression

from bert_ceo import BERT_REVISION, encode_bert, load_bert, token_lengths
from improve_ceo import load_experiment
from train_baseline import binary_metrics

STRATEGIES = {"bert_256": (256, None), "bert_512": (512, None), "bert_chunked": (256, 64)}


def run_length_study(data: Path, baseline: Path, output: Path, checkpoint: str):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    training, original, fresh, synthetic, manifest, _ = load_experiment(data, baseline)
    cases = original + fresh + synthetic
    texts = [row["output"] for row in training + cases]
    train_count = len(training)
    train_labels = [int(row["label_ceo"]) for row in training]
    truth = [int(row["label_ceo"]) for row in cases]
    test_sets = ["original"] * len(original) + ["new_founder_quotes"] * len(fresh)
    test_sets += ["prior_synthetic"] * len(synthetic)
    tokenizer, encoder = load_bert(checkpoint)
    lengths = token_lengths(tokenizer, texts)
    test_lengths = lengths[train_count:]
    over_256 = [i for i, length in enumerate(lengths) if length > 256]
    long_texts = [texts[i] for i in over_256]
    features_256 = encode_bert(texts, tokenizer, encoder, 256)
    sections = {
        "original": [i for i, section in enumerate(test_sets) if section == "original"],
        "new_founder_quotes": [i for i, section in enumerate(test_sets) if section == "new_founder_quotes"],
        "real_combined": list(range(len(original) + len(fresh))),
        "real_above_256": [i for i in range(len(original) + len(fresh)) if test_lengths[i] > 256],
        "prior_synthetic": [i for i, section in enumerate(test_sets) if section == "prior_synthetic"],
    }
    report = {
        "seed": manifest["seed"],
        "original_sha256": manifest["input_sha256"],
        "expansion_sha256": hashlib.sha256((data / "ce_o_expansion_v1.csv").read_bytes()).hexdigest(),
        "training_rows": train_count,
        "training_positives": sum(train_labels),
        "test_role": "Previously inspected development test.",
        "models": {},
        "test_results": {section: {} for section in sections},
    }
    bundles, scores, predictions = {}, {}, {}
    for name, (limit, stride) in STRATEGIES.items():
        features = features_256
        if name != "bert_256" and over_256:
            # Any answer that fits in 256 tokens has the same encoder input in all three strategies.
            features = features_256.copy()
            features[over_256] = encode_bert(long_texts, tokenizer, encoder, limit, stride)
        classifier = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=manifest["seed"])
        classifier.fit(features[:train_count], train_labels)
        test_features = features[train_count:]
        scores[name] = classifier.predict_proba(test_features)[:, 1].tolist()
        predictions[name] = classifier.predict(test_features).tolist()
        metadata = {
            "checkpoint": str(checkpoint), "revision": BERT_REVISION, "max_tokens": limit,
            "stride_tokens": stride,
            "window_pooling": "attention-masked mean pooling, L2 normalization",
            "answer_pooling": "mean of normalized window vectors, L2 normalization" if stride else None,
            "classifier": "class-weighted logistic regression",
        }
        report["models"][name] = metadata
        bundles[name] = {"model": classifier, "label": "label_ceo", "text_fields": ("output",),
                         "feature_extractor": metadata}
        for section, indices in sections.items():
            report["test_results"][section][name] = binary_metrics(
                [truth[i] for i in indices], [predictions[name][i] for i in indices])

    output.mkdir(parents=True, exist_ok=False)
    with (output / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test_set", "sample_id", "source_group", "tokens", "expected_ce_o",
                         *(column for name in STRATEGIES for column in (name, f"{name}_probability"))])
        for i, row in enumerate(cases):
            writer.writerow([test_sets[i], row["sample_id"], row["source_group"], test_lengths[i], truth[i],
                             *(value for name in STRATEGIES for value in (predictions[name][i], scores[name][i]))])
    for name, bundle in bundles.items():
        joblib.dump(bundle, output / f"{name}.joblib")
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report
