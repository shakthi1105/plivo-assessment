from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from scoring_adapter import run_official_scorer


DEFAULT_DELAYS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def describe_language(df: pd.DataFrame, language: str, score_py: Path) -> None:
    x = df.copy()
    x["duration"] = x["pause_end"] - x["pause_start"]
    print(f"\n{'=' * 72}\nLANGUAGE: {language}\n{'=' * 72}")

    for label in ("hold", "eot"):
        d = x.loc[x["label"].eq(label), "duration"]
        print(f"\n{label.upper()} duration distribution (seconds)")
        print(d.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).to_string())

    print("\nLong-hold cutoff budget by candidate delay")
    print("delay_s  long_hold_pauses  distinct_turns")
    for delay in DEFAULT_DELAYS:
        mask = x["label"].eq("hold") & x["duration"].gt(delay)
        print(f"{delay:7.2f}  {int(mask.sum()):16d}  {x.loc[mask, 'turn_id'].nunique():14d}")

    oracle = x[["turn_id", "audio_file", "pause_start"]].copy()
    oracle["score"] = x["label"].map({"hold": 0.0, "eot": 1.0})
    with tempfile.TemporaryDirectory() as tmp:
        labels_path = Path(tmp) / "labels.csv"
        pred_path = Path(tmp) / "predictions.csv"
        x.drop(columns=["duration"]).to_csv(labels_path, index=False)
        oracle.to_csv(pred_path, index=False)
        try:
            oracle_score = run_official_scorer(labels_path, pred_path, score_py)
            print(f"\nOfficial-scorer ORACLE ceiling: {oracle_score:.6f}")
        except Exception as exc:
            print(f"\nORACLE scorer could not run: {exc}")

    n_turns = x["turn_id"].nunique()
    n_eot = int(x["label"].eq("eot").sum())
    print("\nRun-the-numbers table")
    print(
        "For each delay, 'suppressible turns' is the number of turns containing "
        "a hold longer than that delay. Those are the only turns where a false "
        "cutoff can be charged at that operating delay. 'Turn-ends that must fire' "
        "is shown for target recalls; a miss costs the full 1.6 s timeout."
    )
    print("delay_s  suppressible_turns  fire@95%recall  fire@98%recall  fire@100%")
    for delay in DEFAULT_DELAYS:
        mask = x["label"].eq("hold") & x["duration"].gt(delay)
        suppressible = x.loc[mask, "turn_id"].nunique()
        print(
            f"{delay:7.2f}  {suppressible:18d}  "
            f"{int(np.ceil(0.95*n_eot)):14d}  {int(np.ceil(0.98*n_eot)):14d}  {n_eot:9d}"
        )

    print("\nBinding diagnosis:")
    print(
        "1) Holds shorter than the selected delay are free even when ranked above "
        "threshold, because they cannot trigger before speech resumes.\n"
        "2) The false-cutoff budget is concentrated in distinct turns containing "
        "long holds, not in all hold rows.\n"
        "3) A missed EOT costs 1.6 s, usually several times a practical delay, so "
        "EOT recall is normally the binding constraint unless long holds occur in "
        "a very large fraction of turns.\n"
        "4) The scorer sweeps threshold and delay, so optimize ranking only."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--score_py", default="score.py")
    args = parser.parse_args()

    root = Path(args.data_dir)
    for language in ("english", "hindi"):
        labels_path = root / language / "labels.csv"
        if labels_path.exists():
            describe_language(pd.read_csv(labels_path), language, Path(args.score_py))


if __name__ == "__main__":
    main()
