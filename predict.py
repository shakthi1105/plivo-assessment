from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from feature_extractor import build_feature_table
from modeling import positive_score, rank_average


def find_language_dirs(root: Path):
    found = []
    for language in ("english", "hindi"):
        p = root / language
        if (p / "labels.csv").exists():
            found.append((language, p))
    if found:
        return found
    if (root / "labels.csv").exists():
        language = root.name.lower()
        return [(language if language in {"english", "hindi"} else "english", root)]
    raise FileNotFoundError(
        "Expected <data_dir>/english/labels.csv and/or <data_dir>/hindi/labels.csv, "
        "or a single folder containing labels.csv and audio/."
    )


def predict_language(language: str, language_dir: Path, language_bundle: dict) -> pd.DataFrame:
    pauses = pd.read_csv(language_dir / "labels.csv")
    X = build_feature_table(pauses, language_dir / "audio")
    columns = language_bundle["feature_columns"]
    X = X.reindex(columns=columns, fill_value=0.0)

    model_scores = [
        positive_score(language_bundle["models"][name], X)
        for name in ("logreg", "histgb", "rf")
    ]
    scores = rank_average(model_scores)

    identity_cols = [c for c in ("turn_id", "audio_file", "pause_start") if c in pauses.columns]
    out = pauses[identity_cols].copy()
    out["score"] = scores
    out.insert(0, "language", language)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--out", default="predictions.csv")
    parser.add_argument(
        "--model",
        default=str(Path(__file__).resolve().parent / "models" / "model_bundle.pkl"),
    )
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(
            f"Pretrained model not found at {model_path}. Run train.py on the provided "
            "training data before submission, then commit models/model_bundle.pkl."
        )
    with model_path.open("rb") as f:
        bundle = pickle.load(f)

    outputs = []
    for language, language_dir in find_language_dirs(Path(args.data_dir)):
        if language not in bundle["languages"]:
            raise KeyError(f"No pretrained model for language '{language}'.")
        outputs.append(
            predict_language(language, language_dir, bundle["languages"][language])
        )

    result = pd.concat(outputs, ignore_index=True)
    result.to_csv(args.out, index=False)
    print(f"Wrote {len(result)} rows to {args.out}")


if __name__ == "__main__":
    main()
