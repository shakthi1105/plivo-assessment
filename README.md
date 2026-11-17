# Audio ML Assessment — Feature Engineering, Training & Diagnostics

A Python audio machine-learning workflow covering **feature extraction, model training, prediction, scoring, and diagnostics**.

> **Reproducibility:** This repository does not include a pretrained model artifact. Reproducing training requires the assessment audio and labels, which should only be used or distributed with permission. No performance metric is claimed here without an accompanying verified experiment.

## Pipeline

1. Extract audio features with `feature_extractor.py`.
2. Train a model using `train.py` and `modeling.py`.
3. Generate predictions with `predict.py`.
4. Inspect results with `scoring_adapter.py`, `selfscore.py`, and `diagnose.py`.

## Quick start

Create an environment and install the dependencies:

```bash
python -m venv .venv
# Activate the environment for your operating system
pip install -r requirements.txt
```

With the required data available at `eot_data`, the original training command is:

```bash
python train.py --data_dir eot_data --model_out models/model_bundle.pkl
```

The command depends on access to the appropriate dataset and has **not** been re-run as part of this documentation update. Do not treat a missing model artifact as evidence that training has already succeeded.

## Code and experiments

| File | Purpose |
| --- | --- |
| `feature_extractor.py` | Audio preprocessing and feature extraction |
| `train.py`, `modeling.py` | Training and model definition |
| `predict.py` | Inference |
| `scoring_adapter.py`, `selfscore.py` | Evaluation and scoring |
| `diagnose.py` | Diagnostic investigation |
| [`RUNLOG.md`](RUNLOG.md) | Execution notes |
| [`NOTES.md`](NOTES.md) | Implementation notes |
| [`SUMMARY.html`](SUMMARY.html) | Project summary |

## Current limitations

- A reusable trained model is **not bundled**.
- Reproduction requires the original audio and labels (and permission to use them).
- Scores should be interpreted only alongside a documented dataset, split, and experiment configuration.

## Next steps

- Verify the training and scoring commands in a clean environment.
- Add a distributable, synthetic test fixture where compatible and permitted.
- Add automated smoke tests and CI after confirming the required inputs.

*This README documents the existing workflow rather than making unverified benchmark or deployment claims.*
