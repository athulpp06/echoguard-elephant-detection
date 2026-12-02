"""Shared audio loading, mel-spectrogram rendering, and SPL distance estimation."""

from pathlib import Path
from typing import Any

import librosa
import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_audio(source: Any, sr: int = 8000) -> tuple[np.ndarray, int]:
    """Load an audio path or file-like object at the target sample rate."""
    return librosa.load(source, sr=sr)


def save_mel_spectrogram(y: np.ndarray, sr: int, out_path: Path) -> Path:
    """Render a pre-emphasized mel-spectrogram (0-500 Hz, 128 mels) to PNG."""
    mel = librosa.feature.melspectrogram(
        y=librosa.effects.preemphasis(y),
        sr=sr,
        n_mels=128,
        fmax=500,
    )
    plt.figure(figsize=(3, 3))
    librosa.display.specshow(librosa.power_to_db(mel, ref=np.max))
    plt.axis("off")
    plt.savefig(str(out_path), bbox_inches="tight", pad_inches=0)
    plt.close()
    return out_path


def estimate_distance(y: np.ndarray) -> int:
    """Estimate elephant distance (50-1000 m) using inverse-square-law SPL."""
    rms = np.sqrt(np.mean(y**2))
    # Reference: 115 dB source level (standard elephant rumble)
    db_heard = 20 * np.log10(rms + 1e-9) + 105
    source_db = 115
    raw_dist = 10 ** ((source_db - db_heard) / 20)
    # Forest attenuation factor (trees dampen sound)
    dist_m = raw_dist * 0.8
    return int(max(50, min(1000, dist_m)))
