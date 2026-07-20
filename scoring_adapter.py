from __future__ import annotations

import importlib.util
import inspect
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd


def _load_module(score_py: str | Path):
    score_py = Path(score_py)
    spec = importlib.util.spec_from_file_location("official_score", score_py)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {score_py}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_official_scorer(
    labels_csv: str | Path,
    predictions_csv: str | Path,
    score_py: str | Path = "score.py",
) -> float:
    """
    Attempts common official-scorer Python APIs first, then common CLI forms.
    Because the assessment's score.py was not supplied with this package,
    inspect its exact interface and adjust only this adapter if necessary.
    """
    score_py = Path(score_py)
    if not score_py.exists():
        raise FileNotFoundError(
            f"{score_py} not found. Place the official score.py beside these scripts."
        )

    module = _load_module(score_py)
    for name in ("score", "evaluate", "compute_score", "main_score"):
        fn = getattr(module, name, None)
        if not callable(fn):
            continue
        sig = inspect.signature(fn)
        attempts = [
            (str(labels_csv), str(predictions_csv)),
            (pd.read_csv(labels_csv), pd.read_csv(predictions_csv)),
        ]
        for args in attempts:
            try:
                result = fn(*args)
                if isinstance(result, dict):
                    for key in ("score", "mean_delay_ms", "metric"):
                        if key in result:
                            return float(result[key])
                return float(result)
            except Exception:
                pass

    commands = [
        [sys.executable, str(score_py), "--labels", str(labels_csv), "--predictions", str(predictions_csv)],
        [sys.executable, str(score_py), "--truth", str(labels_csv), "--pred", str(predictions_csv)],
        [sys.executable, str(score_py), str(labels_csv), str(predictions_csv)],
    ]
    for command in commands:
        proc = subprocess.run(command, capture_output=True, text=True)
        if proc.returncode == 0:
            text = proc.stdout + "\n" + proc.stderr
            numbers = re.findall(r"[-+]?\d*\.\d+|\d+", text)
            if numbers:
                return float(numbers[-1])

    raise RuntimeError(
        "Could not infer the official scorer interface. Open score.py and modify "
        "run_official_scorer() in scoring_adapter.py to call its actual function."
    )
