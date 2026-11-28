"""Compare CE_O classifiers on the same saved train/test assignment."""

import argparse
import csv
import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from research_pipeline.improve_ceo import load_experiment
from research_pipeline.train_baseline import binary_metrics

BERT_MODEL = "google-bert/bert-base-uncased"
BERT_REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
BERT_MAX_LENGTH = 256


def bert_features(texts, checkpoint):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, revision=BERT_REVISION)
    model = AutoModel.from_pretrained(checkpoint, revision=BERT_REVISION, use_safetensors=True)
    model.eval()
    embeddings = []
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            inputs = tokenizer(texts[start:start + 8], padding=True, truncation=True,
                               max_length=BERT_MAX_LENGTH, return_tensors="pt")
            hidden = model(**inputs).last_hidden_state
            mask = inputs.attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            embeddings.append(torch.nn.functional.normalize(pooled).numpy())
    return np.concatenate(embeddings)


def run(data, baseline, output, checkpoint=None):
    training, original, fresh, synthetic, manifest, _ = load_experiment(data, baseline)
    seed = manifest["seed"]
    cases = original + fresh + synthetic
    train_text = [r["output"] for r in training]
    test_text = [r["output"] for r in cases]
    train_y = [int(r["label_ceo"]) for r in training]
    test_y = [int(r["label_ceo"]) for r in cases]
    classifiers = {
        "svm": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=100_000),
                             LinearSVC(C=1.0, max_iter=10000, class_weight="balanced", random_state=seed)),
        "random_forest": make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=100_000),
                                       RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                              random_state=seed, n_jobs=4)),
    }
    predictions = {}
    for name, classifier in classifiers.items():
        classifier.fit(train_text, train_y)
        predictions[name] = classifier.predict(test_text).tolist()
    if checkpoint:
        embeddings = bert_features(train_text + test_text, checkpoint)
        classifier = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
        classifier.fit(embeddings[:len(training)], train_y)
        predictions["bert"] = classifier.predict(embeddings[len(training):]).tolist()
        classifiers["bert"] = classifier

    first = len(original)
    second = first + len(fresh)
    sections = {
        "original": slice(0, first), "new_founder_quotes": slice(first, second),
        "real_combined": slice(0, second), "prior_synthetic": slice(second, len(cases)),
    }
    report = {
        "training_rows": len(training), "training_positives": sum(train_y), "seed": seed,
        "original_sha256": manifest["input_sha256"],
        "bert": {"checkpoint": BERT_MODEL, "revision": BERT_REVISION,
                 "features": "frozen BERT, attention-masked mean pooling, L2 normalization",
                 "classifier": "class-weighted logistic regression", "max_tokens": BERT_MAX_LENGTH} if checkpoint else None,
        "test_results": {section: {
            name: binary_metrics(test_y[indices], pred[indices]) for name, pred in predictions.items()
        } for section, indices in sections.items()},
    }
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test_set", "sample_id", "source_group", "expected_ce_o", *predictions])
        for i, row in enumerate(cases):
            section = "original" if i < first else "new_founder_quotes" if i < second else "prior_synthetic"
            writer.writerow([section, row["sample_id"], row["source_group"], test_y[i],
                             *(p[i] for p in predictions.values())])
    for name, classifier in classifiers.items():
        bundle = {"model": classifier, "label": "label_ceo", "text_fields": ("output",)}
        if name == "bert":
            bundle["feature_extractor"] = report["bert"]
        joblib.dump(bundle, output / f"{name}.joblib")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/startup_interviews"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/startup_interviews_svm_v4"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ce_o_model_comparison"))
    parser.add_argument("--bert-checkpoint", default=BERT_MODEL, help="Official BERT identifier or local checkpoint directory.")
    parser.add_argument("--skip-bert", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.data_dir, args.baseline_dir, args.output_dir,
                         None if args.skip_bert else args.bert_checkpoint), indent=2, allow_nan=False))
