from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import pandas as pd

from feature_extractor import build_feature_table
from modeling import make_models


def train_one(language_dir: Path, seed: int = 47):
    labels = pd.read_csv(language_dir / "labels.csv")
    X = build_feature_table(labels, language_dir / "audio")
    y = labels["label"].eq("eot").astype(int).to_numpy()

    models = make_models(seed)
    fitted = {}
    for name, model in models.items():
        model.fit(X, y)
        fitted[name] = model

    return {
        "feature_columns": list(X.columns),
        "models": fitted,
        "language": language_dir.name,
        "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--model_out", default="models/model_bundle.pkl")
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()

    root = Path(args.data_dir)
    bundle = {"version": 1, "languages": {}}
    for language in ("english", "hindi"):
        language_dir = root / language
        if (language_dir / "labels.csv").exists():
            print(f"Training {language}...")
            bundle["languages"][language] = train_one(language_dir, args.seed)

    if not bundle["languages"]:
        raise FileNotFoundError("No english/labels.csv or hindi/labels.csv found.")

    out = Path(args.model_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(bundle, f)
    print(f"Saved pretrained model bundle to {out}")


if __name__ == "__main__":
    main()
