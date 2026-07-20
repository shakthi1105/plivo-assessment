from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import pandas as pd
import soundfile as sf


EPS = 1e-8
SCALES_S = (0.4, 0.8, 1.6)


@dataclass(frozen=True)
class AudioCacheItem:
    y: np.ndarray
    sr: int


def _safe_stats(x: np.ndarray) -> tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    mean = float(np.mean(x))
    std = float(np.std(x))
    return mean, max(std, EPS)


def _linear_slope(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    mask = np.isfinite(x)
    x = x[mask]
    if x.size < 2:
        return 0.0
    t = np.linspace(0.0, 1.0, x.size)
    return float(np.polyfit(t, x, 1)[0])


def _frame_rms(y: np.ndarray, frame_length: int = 400, hop_length: int = 160) -> np.ndarray:
    if y.size == 0:
        return np.zeros(1, dtype=np.float32)
    if y.size < frame_length:
        y = np.pad(y, (0, frame_length - y.size))
    return librosa.feature.rms(
        y=y.astype(np.float32, copy=False),
        frame_length=frame_length,
        hop_length=hop_length,
        center=False,
    )[0]


def _pitch_track(y: np.ndarray, sr: int, hop_length: int = 160) -> np.ndarray:
    if y.size < int(0.08 * sr):
        return np.full(1, np.nan, dtype=np.float32)
    frame_length = min(2048, max(512, 2 ** int(np.ceil(np.log2(max(256, int(0.04 * sr)))))))
    try:
        f0, voiced_flag, _ = librosa.pyin(
            y.astype(np.float32, copy=False),
            fmin=65.0,
            fmax=450.0,
            sr=sr,
            frame_length=frame_length,
            hop_length=hop_length,
            center=False,
        )
        if f0 is None:
            return np.full(1, np.nan, dtype=np.float32)
        f0 = np.asarray(f0, dtype=np.float32)
        if voiced_flag is not None:
            f0[~np.asarray(voiced_flag, dtype=bool)] = np.nan
        return f0
    except Exception:
        return np.full(1, np.nan, dtype=np.float32)


def _tail(x: np.ndarray, n: int) -> np.ndarray:
    return x[-n:] if n < x.size else x


def _fadeout_duration(rms: np.ndarray, hop_s: float, baseline_mean: float, baseline_std: float) -> float:
    threshold = max(EPS, baseline_mean - 0.75 * baseline_std)
    below = rms < threshold
    count = 0
    for value in below[::-1]:
        if not value:
            break
        count += 1
    return float(count * hop_s)


def load_audio(path: str | Path, target_sr: int = 16000) -> AudioCacheItem:
    y, sr = sf.read(str(path), always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    y = np.asarray(y, dtype=np.float32)
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
        sr = target_sr
    return AudioCacheItem(y=y, sr=sr)


def extract_features_for_pause(
    y: np.ndarray,
    sr: int,
    pause_start_s: float,
    earlier_closed_pauses: list[tuple[float, float]],
) -> dict[str, float]:
    """
    Causal feature extraction.

    IMPORTANT: This function may use only audio[0:pause_start] for the current
    candidate pause. It deliberately does NOT accept or use the current
    pause_end, current pause duration, pause_index, or number of pauses in the
    turn, because the true EOT pause is always the last pause and those fields
    would leak the label. Durations/end-times of pauses that closed earlier in
    the same turn are legal because they were already observed.
    """
    end_sample = int(max(0.0, pause_start_s) * sr)
    prefix = np.asarray(y[:end_sample], dtype=np.float32)
    if prefix.size == 0:
        prefix = np.zeros(1, dtype=np.float32)

    hop_length = 160
    hop_s = hop_length / sr

    full_rms = _frame_rms(prefix, hop_length=hop_length)
    full_log_rms = np.log(full_rms + EPS)
    e_mean, e_std = _safe_stats(full_log_rms)

    full_f0 = _pitch_track(prefix, sr=sr, hop_length=hop_length)
    voiced_full = full_f0[np.isfinite(full_f0)]
    if voiced_full.size:
        log_f0_full = np.log(voiced_full)
        f_mean, f_std = _safe_stats(log_f0_full)
        f_min = float(np.min(log_f0_full))
        f_max = float(np.max(log_f0_full))
    else:
        f_mean, f_std, f_min, f_max = 0.0, 1.0, 0.0, 0.0

    out: dict[str, float] = {
        "elapsed_turn_s": float(pause_start_s),
        "full_energy_mean": e_mean,
        "full_energy_std": e_std,
        "full_f0_mean": f_mean,
        "full_f0_std": f_std,
        "full_voiced_fraction": float(np.mean(np.isfinite(full_f0))) if full_f0.size else 0.0,
        "earlier_pause_count": float(len(earlier_closed_pauses)),
    }

    earlier_durations = [max(0.0, e - s) for s, e in earlier_closed_pauses]
    out.update({
        "earlier_pause_mean": float(np.mean(earlier_durations)) if earlier_durations else 0.0,
        "earlier_pause_max": float(np.max(earlier_durations)) if earlier_durations else 0.0,
        "earlier_pause_last": float(earlier_durations[-1]) if earlier_durations else 0.0,
        "time_since_earlier_pause": (
            float(max(0.0, pause_start_s - earlier_closed_pauses[-1][1]))
            if earlier_closed_pauses else float(pause_start_s)
        ),
    })

    scale_vectors = {}
    for scale_s in SCALES_S:
        n_samples = max(1, int(scale_s * sr))
        seg = prefix[-n_samples:]
        rms = _frame_rms(seg, hop_length=hop_length)
        log_rms = np.log(rms + EPS)
        n_half = max(1, int(round(0.5 / hop_s)))
        recent = _tail(log_rms, n_half)
        previous = log_rms[-2 * n_half:-n_half] if log_rms.size > n_half else log_rms[:0]

        energy_final = float(np.mean(_tail(log_rms, max(1, int(round(0.10 / hop_s))))))
        energy_recent = float(np.mean(recent)) if recent.size else energy_final
        energy_previous = float(np.mean(previous)) if previous.size else energy_recent
        energy_decay = energy_recent - energy_previous
        energy_slope = _linear_slope(log_rms)
        fade_s = _fadeout_duration(log_rms, hop_s, e_mean, e_std)

        f0 = _pitch_track(seg, sr=sr, hop_length=hop_length)
        log_f0 = np.where(np.isfinite(f0), np.log(np.maximum(f0, EPS)), np.nan)
        finite = log_f0[np.isfinite(log_f0)]
        final_f0 = float(finite[-1]) if finite.size else f_mean
        final_tail = finite[-max(1, min(8, finite.size)):] if finite.size else np.array([f_mean])
        f0_slope = _linear_slope(final_tail)
        f0_z = (final_f0 - f_mean) / f_std
        f0_range_pos = (
            (final_f0 - f_min) / max(f_max - f_min, EPS)
            if voiced_full.size else 0.5
        )

        prefix_name = f"s{str(scale_s).replace('.', '_')}"
        vals = {
            f"{prefix_name}_energy_final_z": (energy_final - e_mean) / e_std,
            f"{prefix_name}_energy_decay": energy_decay,
            f"{prefix_name}_energy_slope": energy_slope,
            f"{prefix_name}_fadeout_s": fade_s,
            f"{prefix_name}_f0_final_z": f0_z,
            f"{prefix_name}_f0_slope": f0_slope,
            f"{prefix_name}_f0_range_pos": f0_range_pos,
            f"{prefix_name}_voiced_fraction": float(np.mean(np.isfinite(f0))) if f0.size else 0.0,
        }
        out.update(vals)
        scale_vectors[scale_s] = vals

    for small, large in ((0.4, 0.8), (0.8, 1.6), (0.4, 1.6)):
        p_small = f"s{str(small).replace('.', '_')}"
        p_large = f"s{str(large).replace('.', '_')}"
        for metric in (
            "energy_final_z", "energy_decay", "energy_slope", "fadeout_s",
            "f0_final_z", "f0_slope", "f0_range_pos", "voiced_fraction",
        ):
            out[f"delta_{p_small}_{p_large}_{metric}"] = (
                out[f"{p_small}_{metric}"] - out[f"{p_large}_{metric}"]
            )

    for key, value in list(out.items()):
        if not np.isfinite(value):
            out[key] = 0.0
    return out


def build_feature_table(
    labels: pd.DataFrame,
    audio_dir: str | Path,
    audio_cache: dict[str, AudioCacheItem] | None = None,
) -> pd.DataFrame:
    required = {"turn_id", "audio_file", "pause_start"}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    audio_dir = Path(audio_dir)
    cache = audio_cache if audio_cache is not None else {}
    rows = []

    work = labels.copy()
    work["_row_order"] = np.arange(len(work))
    # Sorting by observed pause_start is causal; pause_index is intentionally unused.
    work = work.sort_values(["turn_id", "pause_start", "_row_order"])

    earlier_by_turn: dict[str, list[tuple[float, float]]] = {}
    for _, row in work.iterrows():
        turn_id = str(row["turn_id"])
        audio_file = str(row["audio_file"])
        path = audio_dir / audio_file
        if audio_file not in cache:
            cache[audio_file] = load_audio(path)
        item = cache[audio_file]

        earlier = earlier_by_turn.setdefault(turn_id, [])
        feats = extract_features_for_pause(
            item.y, item.sr, float(row["pause_start"]), list(earlier)
        )
        feats["_row_order"] = int(row["_row_order"])
        rows.append(feats)

        # The current pause becomes legal context only after it has closed.
        if "pause_end" in row.index and pd.notna(row["pause_end"]):
            earlier.append((float(row["pause_start"]), float(row["pause_end"])))

    features = pd.DataFrame(rows).sort_values("_row_order").drop(columns="_row_order")
    features.index = labels.index
    return features
