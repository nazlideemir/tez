"""Select CE_O model settings and thresholds using grouped training folds."""

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from train_baseline import binary_metrics, normalize


def grouped_folds(texts, labels, groups, seed):
    positive_groups = set(groups[labels == 1])
    negative_groups = set(groups[labels == 0])
    for count in range(min(5, len(positive_groups), len(negative_groups)), 1, -1):
        for offset in range(32):
            # Choose a partition using class coverage alone, before fitting any model.
            splitter = StratifiedGroupKFold(count, shuffle=True, random_state=seed + offset)
            folds = list(splitter.split(texts, labels, groups))
            if all(len(set(labels[fit])) == len(set(labels[valid])) == 2
                   for fit, valid in folds):
                return folds, seed + offset
    raise ValueError("Grouped tuning requires both classes in every training and validation fold.")


def candidates(seed, svd_components, defaults):
    def word(min_df=1):
        return TfidfVectorizer(ngram_range=(1, 2), max_features=100_000,
                               min_df=min_df, sublinear_tf=True)

    def word_and_char(min_df):
        return FeatureUnion([
            ("word", word(min_df)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                     min_df=min_df, sublinear_tf=True, max_features=100_000)),
        ])

    yield "svm", {"features": "baseline", "C": 1.0}, defaults["svm"]
    for feature_name, vectorizer, min_df in [
        ("word", word(2), 2), ("word+char", word_and_char(2), 2),
        ("word+char", word_and_char(3), 3),
    ]:
        for c in (0.01, 0.1, 0.5, 1.0, 5.0):
            yield "svm", {"features": feature_name, "min_df": min_df, "C": c}, make_pipeline(
                vectorizer, LinearSVC(C=c, max_iter=10000, class_weight="balanced", random_state=seed))

    yield "random_forest", {"features": "baseline"}, defaults["random_forest"]
    for depth in (10, 15):
        for components in (None, *svd_components):
            steps = [word()]
            if components is not None:
                steps.append(TruncatedSVD(n_components=components, random_state=seed))
            steps.append(RandomForestClassifier(n_estimators=300, max_depth=depth,
                                                min_samples_leaf=3, class_weight="balanced",
                                                random_state=seed, n_jobs=4))
            yield "random_forest", {"features": "word", "svd": components,
                                    "max_depth": depth, "min_samples_leaf": 3}, make_pipeline(*steps)


def model_scores(model, texts):
    if hasattr(model, "decision_function"):
        return model.decision_function(texts)
    return model.predict_proba(texts)[:, 1]


def select_threshold(labels, scores, default):
    thresholds = np.unique(np.r_[scores, default, np.nextafter(scores.max(), np.inf)])
    choices = []
    for threshold in thresholds:
        metrics = binary_metrics(labels, (scores >= threshold).tolist())
        key = (metrics["f1"], -metrics["confusion_matrix"]["fp"], -abs(threshold - default))
        choices.append((key, float(threshold), metrics))
    return max(choices, key=lambda choice: choice[0])


def tune_models(training, seed, defaults):
    texts = np.array([row["output"] for row in training])
    labels = np.array([int(row["label_ceo"]) for row in training])
    groups = np.array([normalize(row["source_group"]) for row in training])
    text_groups = {}
    for text, group in zip(texts, groups):
        if text_groups.setdefault(normalize(text), group) != group:
            raise ValueError("Identical training texts must share a source group for grouped tuning.")
    folds, fold_seed = grouped_folds(texts, labels, groups, seed)
    # Keep candidate dimensions below every fold's sample and default word-feature counts.
    capacity = min(min(len(fit), TfidfVectorizer(ngram_range=(1, 2)).fit_transform(texts[fit]).shape[1])
                   for fit, _ in folds)
    dimensions = [size for size in (150, 300) if size < capacity]
    report = {
        "selection": "Pooled out-of-fold CE_O F1, ties favor fewer false positives then threshold closer to default",
        "positive_source_groups": len(set(groups[labels == 1])),
        "fold_seed": fold_seed,
        "folds": [{"training_rows": len(fit), "validation_rows": len(valid),
                   "validation_sources": len(set(groups[valid])),
                   "validation_positives": int(labels[valid].sum())} for fit, valid in folds],
        "candidates": {},
        "selected": {},
    }
    best = {}
    for name, settings, candidate in candidates(seed, dimensions, defaults):
        scores = np.empty(len(texts))
        for fit, valid in folds:
            fitted = clone(candidate).fit(texts[fit], labels[fit])
            scores[valid] = model_scores(fitted, texts[valid])
        default = 0.0 if name == "svm" else 0.5
        key, threshold, metrics = select_threshold(labels.tolist(), scores, default)
        result = {"settings": settings, "threshold": threshold, "oof_metrics": metrics,
                  "default_threshold_oof_metrics": binary_metrics(labels.tolist(), (scores >= default).tolist())}
        report["candidates"].setdefault(name, []).append(result)
        if name not in best or key > best[name][0]:
            best[name] = key, candidate, threshold
            report["selected"][name] = result

    fitted_models = {f"{name}_tuned": (clone(model).fit(texts, labels), threshold)
                     for name, (_, model, threshold) in best.items()}
    return fitted_models, report
