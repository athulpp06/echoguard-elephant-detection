import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import load_audio, save_mel_spectrogram
from src.config import DATA_DIR, PROCESSED_DIR


def process():
    mapping = {
        "Elephant_Positive/Rumble_Calm": "calm",
        "Elephant_Positive/Rumble_Aggressive": "aggressive",
        "Elephant_Positive/Herd": "herd",
        "Noise_Negative/Forest": "noise",
    }

    for rel_path, label in mapping.items():
        src = DATA_DIR / rel_path
        if not src.exists():
            continue
        for f in os.listdir(src):
            if f.endswith(".wav"):
                # Extract count from filename if it exists, otherwise use 1 (or 0 for noise)
                count = (
                    f.split("count_")[1].split(".")[0]
                    if "count_" in f
                    else ("0" if label == "noise" else "1")
                )
                dst = PROCESSED_DIR / f"{label}_{count}"
                os.makedirs(dst, exist_ok=True)

                y, sr = load_audio(src / f, sr=8000)
                save_mel_spectrogram(y, sr, dst / f.replace(".wav", ".png"))
    print("✅ Spectrograms organized by Class and Count.")


if __name__ == "__main__":
    process()
