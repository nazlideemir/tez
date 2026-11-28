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

from bert_ceo import BERT_MAX_LENGTH, BERT_MODEL, BERT_REVISION, encode_bert, load_bert, token_lengths
from improve_ceo import load_experiment
from train_baseline import binary_metrics
from tune_ceo import model_scores, tune_models


def bert_features(texts, checkpoint, audit=None):
    tokenizer, model = load_bert(checkpoint)
    if audit is not None:
        for section, section_texts in audit.items():
            lengths = token_lengths(tokenizer, section_texts)
            audit[section] = {"rows": len(lengths), "max_tokens": max(lengths, default=0),
                              "above_256": sum(n > 256 for n in lengths),
                              "above_512": sum(n > 512 for n in lengths)}
    return encode_bert(texts, tokenizer, model, BERT_MAX_LENGTH)


def run(data, baseline, output, checkpoint=None, tune=False):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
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
    tuned, cv_report = tune_models(training, seed, classifiers) if tune else ({}, None)
    predictions = {}
    for name, classifier in classifiers.items():
        classifier.fit(train_text, train_y)
        predictions[name] = classifier.predict(test_text).tolist()
    scores = {}
    for name, (classifier, threshold) in tuned.items():
        scores[name] = model_scores(classifier, test_text)
        predictions[name] = (scores[name] >= threshold).astype(int).tolist()
        classifiers[name] = classifier
    token_audit = {"train": train_text, "real_test": test_text[:len(original) + len(fresh)],
                   "synthetic_test": test_text[len(original) + len(fresh):]} if tune else None
    if checkpoint:
        embeddings = bert_features(train_text + test_text, checkpoint, token_audit)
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
    if tune:
        report["grouped_cv"] = cv_report
        report["test_role"] = "Previously inspected development test; not an independent final evaluation."
        if checkpoint:
            report["bert"]["token_lengths"] = token_audit
    output.mkdir(parents=True, exist_ok=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    with (output / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["test_set", "sample_id", "source_group", "expected_ce_o", *predictions])
        for i, row in enumerate(cases):
            section = "original" if i < first else "new_founder_quotes" if i < second else "prior_synthetic"
            writer.writerow([section, row["sample_id"], row["source_group"], test_y[i],
                             *(p[i] for p in predictions.values())])
    if tune:
        with (output / "error_analysis.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["test_set", "sample_id", "source_group", "model", "error",
                             "expected_ce_o", "predicted_ce_o", "score", "threshold", "output"])
            for i, row in enumerate(cases):
                section = "original" if i < first else "new_founder_quotes" if i < second else "prior_synthetic"
                for name, pred in predictions.items():
                    if pred[i] != test_y[i]:
                        writer.writerow([section, row["sample_id"], row["source_group"], name,
                                         "FP" if pred[i] else "FN", test_y[i], pred[i],
                                         scores[name][i] if name in tuned else "",
                                         tuned[name][1] if name in tuned else "", row["output"]])
    for name, classifier in classifiers.items():
        bundle = {"model": classifier, "label": "label_ceo", "text_fields": ("output",)}
        if name == "bert":
            bundle["feature_extractor"] = report["bert"]
        if name in tuned:
            bundle["decision_threshold"] = tuned[name][1]
            bundle["score_method"] = "decision_function" if name.startswith("svm") else "predict_proba[:, 1]"
        joblib.dump(bundle, output / f"{name}.joblib")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/startup_interviews"))
    parser.add_argument("--baseline-dir", type=Path, default=Path("outputs/startup_interviews_svm_v4"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--bert-checkpoint", default=BERT_MODEL, help="Official BERT identifier or local checkpoint directory.")
    parser.add_argument("--skip-bert", action="store_true")
    parser.add_argument("--tune", action="store_true", help="Tune SVM and Random Forest on grouped training folds.")
    parser.add_argument("--bert-length-study", action="store_true",
                        help="Compare BERT 256, BERT 512 and overlapping 256-token windows.")
    args = parser.parse_args()
    if args.bert_length_study:
        if args.skip_bert or args.tune:
            parser.error("--bert-length-study cannot be combined with --skip-bert or --tune.")
        from compare_bert_lengths import run_length_study

        destination = args.output_dir or Path("outputs/ce_o_bert_lengths")
        report = run_length_study(args.data_dir, args.baseline_dir, destination, args.bert_checkpoint)
        print(json.dumps(report, indent=2, allow_nan=False))
        raise SystemExit(0)
    destination = args.output_dir or Path("outputs/ce_o_model_comparison")
    print(json.dumps(run(args.data_dir, args.baseline_dir, destination,
                         None if args.skip_bert else args.bert_checkpoint, tune=args.tune), indent=2, allow_nan=False))
