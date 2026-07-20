from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold

from feature_extractor import build_feature_table
from modeling import make_models, positive_score, rank_average
from scoring_adapter import run_official_scorer


def shuffled_group_folds(groups: pd.Series, n_splits: int, seed: int):
    unique = np.array(pd.unique(groups))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    group_to_fold = {g: i % n_splits for i, g in enumerate(unique)}
    fold_id = groups.map(group_to_fold).to_numpy()
    for fold in range(n_splits):
        test = np.flatnonzero(fold_id == fold)
        train = np.flatnonzero(fold_id != fold)
        yield train, test


def evaluate_language(
    language_dir: Path,
    score_py: Path,
    seeds=(11, 23, 47),
    n_splits=5,
):
    labels = pd.read_csv(language_dir / "labels.csv")
    X = build_feature_table(labels, language_dir / "audio")
    y = labels["label"].eq("eot").astype(int).to_numpy()
    groups = labels["turn_id"].astype(str)

    all_results = []
    for seed in seeds:
        model_defs = make_models(seed)
        oof = {name: np.zeros(len(labels), dtype=float) for name in model_defs}

        for train_idx, valid_idx in shuffled_group_folds(groups, n_splits, seed):
            for name, model in model_defs.items():
                fitted = clone(model)
                fitted.fit(X.iloc[train_idx], y[train_idx])
                oof[name][valid_idx] = positive_score(fitted, X.iloc[valid_idx])

        oof["rank_ensemble"] = rank_average([oof[k] for k in ("logreg", "histgb", "rf")])
        for name, scores in oof.items():
            pred = labels[["turn_id", "audio_file", "pause_start"]].copy()
            pred["score"] = scores
            with tempfile.TemporaryDirectory() as tmp:
                labels_path = Path(tmp) / "labels.csv"
                pred_path = Path(tmp) / "predictions.csv"
                labels.to_csv(labels_path, index=False)
                pred.to_csv(pred_path, index=False)
                score = run_official_scorer(labels_path, pred_path, score_py)
            all_results.append({"seed": seed, "model": name, "score": score})

    result = pd.DataFrame(all_results)
    summary = result.groupby("model")["score"].agg(["mean", "std"]).sort_values("mean")
    # Assumes lower metric is better (delay in seconds/ms). Reverse manually if score.py says higher is better.
    return result, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--score_py", default="score.py")
    parser.add_argument("--out", default="selfscore_results.csv")
    args = parser.parse_args()

    root = Path(args.data_dir)
    rows = []
    for language in ("english", "hindi"):
        language_dir = root / language
        if not (language_dir / "labels.csv").exists():
            continue
        detailed, summary = evaluate_language(language_dir, Path(args.score_py))
        detailed.insert(0, "language", language)
        rows.append(detailed)
        print(f"\n{language}\n{summary.to_string()}")

    if rows:
        pd.concat(rows, ignore_index=True).to_csv(args.out, index=False)
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
