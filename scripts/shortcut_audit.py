"""Content-blind shortcut audit for EmoPrefer preference data.

The script reproduces the metadata probes, out-of-fold generator prior,
length-matched and counter-stereotypical slices, source-style classifier, and
optional evaluation of saved judge predictions used in the paper.  Fold
assignment is performed on the complete table before ``same`` labels are
removed, matching the protocol in the manuscript.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold


REQUIRED_COLUMNS = {"name", "a1", "a2", "model1", "model2", "preference"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the content-blind shortcut audit.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_csv", required=True, help="EmoPrefer CSV with generator names")
    parser.add_argument(
        "--predictions_dir",
        default="",
        help="optional directory containing <experiment>_f<fold>_probs.npz files",
    )
    parser.add_argument("--output", default="outputs/shortcut_audit.json")
    parser.add_argument("--nfold", type=int, default=5)
    parser.add_argument("--fold_seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap_seed", type=int, default=0)
    parser.add_argument("--length_threshold", type=float, default=0.15)
    return parser.parse_args()


def validate(df: pd.DataFrame) -> None:
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"missing required CSV columns: {sorted(missing)}")
    invalid = sorted(set(df["preference"].dropna()) - {"a1", "a2", "same"})
    if invalid:
        raise ValueError(f"unknown preference labels: {invalid}")


def generator_win_rates(
    df: pd.DataFrame, train_indices: np.ndarray, non_tie: np.ndarray, labels: np.ndarray
) -> dict[str, float]:
    wins: dict[str, int] = {}
    appearances: dict[str, int] = {}
    for index in train_indices:
        if not non_tie[index]:
            continue
        g1 = str(df.at[index, "model1"])
        g2 = str(df.at[index, "model2"])
        winner = g1 if labels[index] == 0 else g2
        wins[winner] = wins.get(winner, 0) + 1
        appearances[g1] = appearances.get(g1, 0) + 1
        appearances[g2] = appearances.get(g2, 0) + 1
    return {g: wins.get(g, 0) / n for g, n in appearances.items()}


def metric_with_ci(
    p_a1: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    n_bootstrap: int,
    rng: np.random.RandomState,
) -> dict[str, float | int] | None:
    indices = np.flatnonzero(mask)
    if len(indices) < 8:
        return None
    gold = labels[indices]
    pred = (p_a1[indices] <= 0.5).astype(int)
    waf = f1_score(gold, pred, average="weighted") * 100
    samples: list[float] = []
    for _ in range(n_bootstrap):
        draw = rng.choice(len(indices), len(indices), replace=True)
        if len(np.unique(gold[draw])) < 2:
            continue
        samples.append(f1_score(gold[draw], pred[draw], average="weighted") * 100)
    low, high = np.percentile(samples, [2.5, 97.5]) if samples else (np.nan, np.nan)
    return {
        "waf": round(float(waf), 1),
        "ci_low": round(float(low), 1),
        "ci_high": round(float(high), 1),
        "accuracy": round(float(np.mean(gold == pred) * 100), 1),
        "n": int(len(indices)),
    }


def experiment_prefix(path: str) -> str:
    return re.sub(r"_f\d+_probs$", "", Path(path).stem)


def main() -> None:
    args = parse_args()
    data_path = Path(args.data_csv).expanduser()
    df = pd.read_csv(data_path).dropna(
        subset=["name", "a1", "a2", "model1", "model2", "preference"]
    ).reset_index(drop=True)
    validate(df)

    folds = list(
        KFold(args.nfold, shuffle=True, random_state=args.fold_seed).split(
            np.arange(len(df))
        )
    )
    non_tie = df["preference"].to_numpy() != "same"
    labels = (df["preference"].to_numpy() == "a2").astype(int)
    len1 = df["a1"].astype(str).str.len().to_numpy(dtype=float)
    len2 = df["a2"].astype(str).str.len().to_numpy(dtype=float)
    relative_gap = np.abs(len1 - len2) / np.maximum(len1, len2)
    length_matched = relative_gap < args.length_threshold
    within_generator = df["model1"].to_numpy() == df["model2"].to_numpy()

    generators = sorted(
        set(df["model1"].astype(str)).union(df["model2"].astype(str))
    )
    generator_to_index = {name: index for index, name in enumerate(generators)}

    def one_hot(name: str) -> np.ndarray:
        vector = np.zeros(len(generators), dtype=float)
        vector[generator_to_index[str(name)]] = 1.0
        return vector

    fold_priors = [
        generator_win_rates(df, train, non_tie, labels) for train, _ in folds
    ]
    prior_prediction = np.full(len(df), -1, dtype=int)
    for fold, (_, test) in enumerate(folds):
        priors = fold_priors[fold]
        for index in test:
            g1 = str(df.at[index, "model1"])
            g2 = str(df.at[index, "model2"])
            p1, p2 = priors.get(g1, 0.5), priors.get(g2, 0.5)
            if g1 != g2 and p1 != p2:
                prior_prediction[index] = 0 if p1 > p2 else 1

    counter = non_tie & (prior_prediction >= 0) & (prior_prediction != labels)
    stereotypical = non_tie & (prior_prediction >= 0) & (prior_prediction == labels)
    slices = {
        "full": non_tie,
        "length_matched": non_tie & length_matched,
        "within_generator": non_tie & within_generator,
        "counter_stereotypical": counter,
    }

    def length_features(index: int) -> np.ndarray:
        return np.asarray(
            [
                len1[index] / 1000,
                len2[index] / 1000,
                (len1[index] - len2[index]) / 1000,
                np.log((len1[index] + 1) / (len2[index] + 1)),
            ]
        )

    def generator_features(index: int) -> np.ndarray:
        return np.concatenate(
            [one_hot(df.at[index, "model1"]), one_hot(df.at[index, "model2"])]
        )

    def cross_validated_probe(feature_fn) -> np.ndarray:
        probabilities = np.full(len(df), 0.5)
        for train, test in folds:
            train_non_tie = train[non_tie[train]]
            x_train = np.stack([feature_fn(i) for i in train_non_tie])
            classifier = LogisticRegression(max_iter=2000, C=1.0)
            classifier.fit(x_train, labels[train_non_tie])
            x_test = np.stack([feature_fn(i) for i in test])
            probabilities[test] = 1 - classifier.predict_proba(x_test)[:, 1]
        return probabilities

    probe_probabilities = {
        "length_lr": cross_validated_probe(length_features),
        "generator_lr": cross_validated_probe(generator_features),
        "length_and_generator_lr": cross_validated_probe(
            lambda i: np.concatenate([length_features(i), generator_features(i)])
        ),
        "generator_win_rate_rule": np.where(
            prior_prediction < 0, 0.5, 1 - prior_prediction.astype(float)
        ),
    }

    rng = np.random.RandomState(args.bootstrap_seed)

    def evaluate(probabilities: np.ndarray, coverage: np.ndarray | None = None):
        if coverage is None:
            coverage = np.ones(len(df), dtype=bool)
        return {
            name: metric_with_ci(
                probabilities, labels, mask & coverage, args.bootstrap, rng
            )
            for name, mask in slices.items()
        }

    report: dict = {
        "dataset": {
            "path": data_path.name,
            "pairs": int(len(df)),
            "non_tie_pairs": int(non_tie.sum()),
            "generators": int(len(generators)),
            "within_generator": int((within_generator & non_tie).sum()),
            "length_matched": int((length_matched & non_tie).sum()),
            "stereotypical": int(stereotypical.sum()),
            "counter_stereotypical": int(counter.sum()),
        },
        "probes": {name: evaluate(values) for name, values in probe_probabilities.items()},
        "judges": {},
    }

    if args.predictions_dir:
        prediction_files = glob.glob(str(Path(args.predictions_dir) / "*_f*_probs.npz"))
        prefixes = sorted({experiment_prefix(path) for path in prediction_files})
        name_to_index = {str(name): index for index, name in enumerate(df["name"])}
        for prefix in prefixes:
            probabilities = np.full(len(df), np.nan)
            pattern = str(Path(args.predictions_dir) / f"{prefix}_f*_probs.npz")
            for path in glob.glob(pattern):
                arrays = np.load(path, allow_pickle=True)
                for name, probability in zip(arrays["name"], arrays["p_a1"]):
                    index = name_to_index.get(str(name))
                    if index is not None:
                        probabilities[index] = float(probability)
            coverage = ~np.isnan(probabilities)
            if (coverage & non_tie).sum() >= 8:
                report["judges"][prefix] = evaluate(
                    np.nan_to_num(probabilities, nan=0.5), coverage
                )

    texts: list[str] = []
    source_labels: list[int] = []
    pair_ids: list[int] = []
    for index, row in df.iterrows():
        texts.extend([str(row["a1"]), str(row["a2"])])
        source_labels.extend(
            [generator_to_index[str(row["model1"])], generator_to_index[str(row["model2"])]]
        )
        pair_ids.extend([index, index])
    texts_array = np.asarray(texts, dtype=object)
    source_array = np.asarray(source_labels)
    pair_array = np.asarray(pair_ids)
    fold_accuracies: list[float] = []
    for train, test in folds:
        train_mask = np.isin(pair_array, train)
        test_mask = np.isin(pair_array, test)
        vectorizer = TfidfVectorizer(
            max_features=20000, ngram_range=(1, 2), sublinear_tf=True
        )
        x_train = vectorizer.fit_transform(texts_array[train_mask])
        classifier = LogisticRegression(max_iter=2000)
        classifier.fit(x_train, source_array[train_mask])
        prediction = classifier.predict(vectorizer.transform(texts_array[test_mask]))
        fold_accuracies.append(float(np.mean(prediction == source_array[test_mask]) * 100))
    report["source_recovery"] = {
        "accuracy_mean": round(float(np.mean(fold_accuracies)), 1),
        "accuracy_std": round(float(np.std(fold_accuracies)), 1),
        "chance": round(100 / len(generators), 1),
        "fold_accuracies": [round(value, 2) for value in fold_accuracies],
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved audit report to {output_path}")


if __name__ == "__main__":
    main()
