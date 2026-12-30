"""Compare the frozen fuzzy rules and fuzzy-augmented models with the saved v9 models.

Arms per label: fuzzy (rules alone, fixed 0.5 cutoff), svm / random_forest / bert (saved v9 settings,
refit and checked against the saved predictions) and the same three with fuzzy features added.
Augmented models search the same candidates on the same grouped training folds as v9 did.
"""

import argparse
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.pipeline import FeatureUnion, make_pipeline

from bert_ceo import BERT_MAX_LENGTH, BERT_MODEL, encode_bert, load_bert
from compare_models import load_split, model_candidates, write_csv
from evaluate_external_test import fingerprint, load_external, read_csv
from fuzzy_rules import CUTOFF, FuzzyFeatures, explain
from train_baseline import LABEL_FIELDS, binary_metrics
from tune_ceo import grouped_folds, model_scores, select_threshold

BASE = ("svm", "random_forest", "bert")
RESAMPLES = 2000


def augment(estimator, label):
    """Append fuzzy features to the text branch, just before the final classifier."""
    *features, (_, classifier) = estimator.steps
    return make_pipeline(FeatureUnion([
        ("text", make_pipeline(*(step for _, step in features))),
        ("fuzzy", FuzzyFeatures(label)),
    ]), classifier)


def fit_label(label, train, partitions, reference_scores, saved, seed):
    y = np.array([int(row[label]) for row in train])
    groups = np.array([row["_split_group"] for row in train])
    inputs = {name: dict(part) for name, part in partitions.items()}
    for part in inputs.values():
        part["bert+fuzzy"] = np.hstack([part["bert"], FuzzyFeatures(label).transform(part["svm"])])
        for name in ("svm", "random_forest"):
            part[name + "+fuzzy"] = part[name]
    x = inputs["train"]
    folds, fold_seed = grouped_folds(x["svm"], y, groups, seed)
    if fold_seed != saved["fold_seed"]:
        raise ValueError(f"Training folds differ from the reference for {label}.")

    best, fitted, report = {}, {}, {}
    for name, settings, estimator in model_candidates(x["svm"], folds, seed):
        if settings == saved["selected"][name]["settings"]:
            fitted[name] = clone(estimator).fit(x[name], y), saved["selected"][name]["threshold"]
            report[name] = saved["selected"][name]
        arm = name + "+fuzzy"
        candidate = estimator if name == "bert" else augment(estimator, label)
        scores = np.empty(len(y))
        for fit, valid in folds:
            scores[valid] = model_scores(clone(candidate).fit(x[arm][fit], y[fit]), x[arm][valid])
        rank, threshold, metrics = select_threshold(
            y.tolist(), scores, 0.5 if name == "random_forest" else 0.0)
        if arm not in best or rank > best[arm][0]:
            best[arm] = rank, candidate, threshold
            report[arm] = {"settings": settings, "threshold": threshold, "oof_metrics": metrics}
    for arm, (_, candidate, threshold) in best.items():
        fitted[arm] = clone(candidate).fit(x[arm], y), threshold

    for name in BASE:
        model, threshold = fitted[name]
        scores = model_scores(model, inputs["test"][name])
        old = np.array(reference_scores[name])
        if not np.array_equal(scores >= threshold, old >= threshold):
            raise ValueError(f"Refit did not reproduce the saved {label}/{name} predictions.")
        report[name] = {**report[name], "max_score_difference": float(np.abs(scores - old).max())}
    scored = {part: {"fuzzy": (FuzzyFeatures(label).transform(values["svm"])[:, 0], CUTOFF),
                     **{arm: (model_scores(model, values[arm]), threshold)
                        for arm, (model, threshold) in fitted.items()}}
              for part, values in inputs.items() if part != "train"}
    rules = FuzzyFeatures(label).transform(x["svm"])[:, 0]
    report["fuzzy"] = {"threshold": CUTOFF, "training_metrics": binary_metrics(
        y.tolist(), (rules >= CUTOFF).astype(int).tolist()),
        "note": "Cue lists were revised once on these rows, so this is not an out-of-fold estimate."}
    return label, scored, report, {arm: value for arm, value in fitted.items() if arm not in BASE}


def f1(truth, predicted):
    hits = (truth & predicted).sum()
    return 2 * hits / max(truth.sum() + predicted.sum(), 1)


def bootstrap_difference(truth, first, second, groups, seed):
    """95% interval of F1(first) - F1(second), resampling whole sources."""
    members = [np.flatnonzero(groups == group) for group in np.unique(groups)]
    rng = np.random.default_rng(seed)
    differences = []
    while len(differences) < RESAMPLES:
        rows = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        if truth[rows].any():
            differences.append(f1(truth[rows], first[rows]) - f1(truth[rows], second[rows]))
    return [float(value) for value in np.percentile(differences, [2.5, 97.5])]


def run(input_path, reference, external_paths, output, checkpoint):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    saved = json.loads((reference / "metrics.json").read_text(encoding="utf-8"))
    train, test, split = load_split(input_path, reference / "split_manifest.json")
    external = []
    for path in external_paths:
        external += load_external(path, train + test + external)
        for row in external:
            row.setdefault("_model_text", row["output"].strip())
            row.setdefault("_record_id", row["sample_id"])
            row.setdefault("_split_group", row["source_group_id"])
            row.setdefault("title", row["entity"])
    rows = {"train": train, "test": test, "external": external}

    tokenizer, encoder = load_bert(checkpoint)
    partitions = {}
    for part, items in rows.items():
        print(f"Encoding {len(items)} {part} passages", flush=True)
        texts = np.array([row["_model_text"] for row in items])
        partitions[part] = {"svm": texts, "random_forest": texts,
                            "bert": encode_bert(texts.tolist(), tokenizer, encoder, BERT_MAX_LENGTH)}
    old = {(row["label"], row["model"], row["sample_id"]): float(row["score"])
           for row in read_csv(reference / "test_predictions.csv")}
    with ProcessPoolExecutor(len(LABEL_FIELDS)) as pool:
        results = list(pool.map(fit_label, LABEL_FIELDS, *zip(*[
            (train, partitions, {name: [old[label, name, row["_record_id"]] for row in test] for name in BASE},
             saved["validation"][label], split["seed"]) for label in LABEL_FIELDS])))

    summary, predictions, evidence = [], [], []
    for label, scored, _, _ in results:
        for part, arms in scored.items():
            items = rows[part]
            truth = np.array([row[label] == "1" for row in items])
            groups = np.array([row["_split_group"] for row in items])
            hits = {arm: scores >= threshold for arm, (scores, threshold) in arms.items()}
            for arm in ("fuzzy", *(name + suffix for name in BASE for suffix in ("", "+fuzzy"))):
                metrics = binary_metrics(truth.astype(int).tolist(), hits[arm].astype(int).tolist())
                counts = metrics["confusion_matrix"]
                base = arm.removesuffix("+fuzzy")
                low, high = (bootstrap_difference(truth, hits[arm], hits[base], groups, split["seed"])
                             if base != arm else ("", ""))
                summary.append({
                    "test_set": part, "label": label, "model": arm, "f1": metrics["f1"],
                    "precision": metrics["precision"], "recall": metrics["recall"],
                    "true_positives": counts["tp"], "test_positives": metrics["support_positive"],
                    "false_positives": counts["fp"], "false_negatives": counts["fn"],
                    "f1_change_low95": low, "f1_change_high95": high})
                scores, threshold = arms[arm]
                predictions += [{"test_set": part, "sample_id": row["_record_id"], "label": label,
                                 "model": arm, "expected": int(row[label]), "predicted": int(hit),
                                 "score": float(score), "threshold": threshold}
                                for row, hit, score in zip(items, hits[arm], scores, strict=True)]
            for row in items:
                found = explain(label, row["_model_text"])
                evidence.append({"test_set": part, "sample_id": row["_record_id"], "label": label,
                                 "expected": row[label], "degree": round(found["degree"], 3),
                                 "memberships": json.dumps(found["memberships"]), "sentence": found["sentence"]})
    output.mkdir(parents=True)
    write_csv(output / "model_comparison.csv", summary)
    write_csv(output / "test_predictions.csv", predictions)
    write_csv(output / "fuzzy_evidence.csv", evidence)
    joblib.dump({label: models for label, _, _, models in results}, output / "fuzzy_models.joblib", compress=3)
    (output / "metrics.json").write_text(json.dumps({
        "input_sha256": fingerprint(input_path), "fuzzy_rules_sha256": fingerprint(Path(__file__).with_name("fuzzy_rules.py")),
        "external_inputs": {str(path): fingerprint(path) for path in external_paths},
        "rows": {part: len(items) for part, items in rows.items()}, "seed": split["seed"],
        "bert": {"base_model": BERT_MODEL, "max_tokens": BERT_MAX_LENGTH},
        "selection": "Grouped out-of-fold training F1; test and external rows never used for rules, settings or thresholds.",
        "f1_change": f"95% source-level bootstrap of F1 with minus without fuzzy features, {RESAMPLES} resamples.",
        "test_role": "Previously inspected holdout and external pilots with AI-coded labels; exploratory.",
        "software": {"python": platform.python_version(), "scikit_learn": sklearn.__version__, "numpy": np.__version__},
        "validation": {label: report for label, _, report, _ in results}, "test_results": summary,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    data = Path("data/startup_interviews")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=data / "annotation_template_v9.csv")
    parser.add_argument("--reference-dir", type=Path, default=Path("outputs/model_comparison_v9"))
    parser.add_argument("--external-input", type=Path, nargs="+", default=[
        data / "independent_test_pilot_v1/test_external_ai_labeled_v2.csv",
        data / "independent_test_followup_v1/test_external_followup_merged_v2.csv"])
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/fuzzy_v9"))
    parser.add_argument("--bert-checkpoint", default=BERT_MODEL)
    args = parser.parse_args()
    run(args.input, args.reference_dir, args.external_input, args.output_dir, args.bert_checkpoint)
