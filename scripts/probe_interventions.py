"""Counterfactual and permutation tests for the content-blind probe.

These binary-decision interventions are run after removing ``same`` labels,
as in the analysis reported in the paper.  They establish that generator
metadata controls the fitted probe's decisions; they do not by themselves
establish that generator identity causally determines the human annotations.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run generator-identity and length interventions on the combined probe.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data_csv", required=True)
    parser.add_argument("--output", default="outputs/probe_interventions.json")
    parser.add_argument("--nfold", type=int, default=5)
    parser.add_argument("--fold_seed", type=int, default=42)
    parser.add_argument("--permutations", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.data_csv).dropna(
        subset=["a1", "a2", "model1", "model2", "preference"]
    ).reset_index(drop=True)
    required = {"a1", "a2", "model1", "model2", "preference"}
    if not required.issubset(df.columns):
        raise ValueError(f"missing required columns: {sorted(required - set(df.columns))}")

    df = df[df["preference"] != "same"].reset_index(drop=True)
    non_tie = np.ones(len(df), dtype=bool)
    labels = (df["preference"].to_numpy() == "a2").astype(int)
    len1 = df["a1"].astype(str).str.len().to_numpy(dtype=float)
    len2 = df["a2"].astype(str).str.len().to_numpy(dtype=float)
    generators = sorted(
        set(df["model1"].astype(str)).union(df["model2"].astype(str))
    )
    generator_to_index = {name: index for index, name in enumerate(generators)}
    model1 = df["model1"].astype(str).map(generator_to_index).to_numpy()
    model2 = df["model2"].astype(str).map(generator_to_index).to_numpy()
    n_generators = len(generators)
    folds = list(
        KFold(args.nfold, shuffle=True, random_state=args.fold_seed).split(
            np.arange(len(df))
        )
    )

    def features(m1, m2, l1, l2):
        n = len(m1)
        values = np.zeros((n, 4 + 2 * n_generators), dtype=float)
        values[:, 0] = l1 / 1000
        values[:, 1] = l2 / 1000
        values[:, 2] = (l1 - l2) / 1000
        values[:, 3] = np.log((l1 + 1) / (l2 + 1))
        values[np.arange(n), 4 + m1] = 1
        values[np.arange(n), 4 + n_generators + m2] = 1
        return values

    real = np.full(len(df), np.nan)
    generator_swap = np.full(len(df), np.nan)
    length_swap = np.full(len(df), np.nan)
    for train, test in folds:
        train = train[non_tie[train]]
        test_non_tie = test[non_tie[test]]
        classifier = LogisticRegression(max_iter=2000, C=1.0).fit(
            features(model1[train], model2[train], len1[train], len2[train]),
            labels[train],
        )
        real[test_non_tie] = classifier.predict_proba(
            features(
                model1[test_non_tie], model2[test_non_tie], len1[test_non_tie], len2[test_non_tie]
            )
        )[:, 1]
        generator_swap[test_non_tie] = classifier.predict_proba(
            features(
                model2[test_non_tie], model1[test_non_tie], len1[test_non_tie], len2[test_non_tie]
            )
        )[:, 1]
        length_swap[test_non_tie] = classifier.predict_proba(
            features(
                model1[test_non_tie], model2[test_non_tie], len2[test_non_tie], len1[test_non_tie]
            )
        )[:, 1]

    indices = np.flatnonzero(non_tie)
    base_decision = real[indices] > 0.5
    generator_flips = base_decision != (generator_swap[indices] > 0.5)
    length_flips = base_decision != (length_swap[indices] > 0.5)
    discordant_generator_only = int(np.sum(generator_flips & ~length_flips))
    discordant_length_only = int(np.sum(~generator_flips & length_flips))
    discordant_total = discordant_generator_only + discordant_length_only
    mcnemar_p = (
        float(
            binomtest(
                min(discordant_generator_only, discordant_length_only),
                discordant_total,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        )
        if discordant_total
        else 1.0
    )

    def generator_probe_waf(m1: np.ndarray, m2: np.ndarray) -> float:
        probabilities = np.full(len(df), np.nan)
        for train, test in folds:
            train = train[non_tie[train]]
            test_non_tie = test[non_tie[test]]
            x_train = np.zeros((len(train), 2 * n_generators))
            x_train[np.arange(len(train)), m1[train]] = 1
            x_train[np.arange(len(train)), n_generators + m2[train]] = 1
            classifier = LogisticRegression(max_iter=2000).fit(x_train, labels[train])
            x_test = np.zeros((len(test_non_tie), 2 * n_generators))
            x_test[np.arange(len(test_non_tie)), m1[test_non_tie]] = 1
            x_test[np.arange(len(test_non_tie)), n_generators + m2[test_non_tie]] = 1
            probabilities[test_non_tie] = classifier.predict_proba(x_test)[:, 1]
        prediction = (probabilities[indices] > 0.5).astype(int)
        return float(f1_score(labels[indices], prediction, average="weighted") * 100)

    permutation_scores: list[float] = []
    for seed in range(args.permutations):
        permutation = np.random.RandomState(seed).permutation(len(df))
        permutation_scores.append(
            generator_probe_waf(model1[permutation], model2[permutation])
        )

    report = {
        "combined_probe_waf": round(
            float(
                f1_score(
                    labels[indices], base_decision.astype(int), average="weighted"
                )
                * 100
            ),
            1,
        ),
        "generator_identity_swap_flip_rate": round(float(generator_flips.mean() * 100), 1),
        "length_swap_flip_rate": round(float(length_flips.mean() * 100), 1),
        "paired_mcnemar": {
            "generator_only_discordant": discordant_generator_only,
            "length_only_discordant": discordant_length_only,
            "exact_p_value": mcnemar_p,
        },
        "generator_probe_real_waf": round(generator_probe_waf(model1, model2), 1),
        "generator_probe_permuted_waf_mean": round(float(np.mean(permutation_scores)), 1),
        "generator_probe_permuted_waf_std": round(float(np.std(permutation_scores)), 1),
        "generator_probe_permutation_scores": [round(value, 2) for value in permutation_scores],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved intervention report to {output}")


if __name__ == "__main__":
    main()
