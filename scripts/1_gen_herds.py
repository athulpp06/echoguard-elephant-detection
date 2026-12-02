import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import load_audio
from src.config import DATA_DIR

CALM_DIR = DATA_DIR / "Elephant_Positive" / "Rumble_Calm"
HERD_OUT = DATA_DIR / "Elephant_Positive" / "Herd"


def create_herds(num_samples=50):
    if not CALM_DIR.exists():
        print(f"❌ Calm rumble folder not found: {CALM_DIR}")
        return

    files = [f for f in os.listdir(CALM_DIR) if f.endswith(".wav")]
    if not files:
        print(f"❌ No .wav files found in: {CALM_DIR}")
        return

    os.makedirs(HERD_OUT, exist_ok=True)
    print(f"🐘 Generating {num_samples} herd files with random counts...")
    for i in range(num_samples):
        count = np.random.randint(1, 9)  # Randomly 1 to 8 elephants
        chosen = np.random.choice(files, count)
        mixed = None
        for f in chosen:
            y, _ = load_audio(CALM_DIR / f, sr=8000)
            if mixed is None:
                mixed = y
            else:
                # Layering the audio
                maxlen = max(len(mixed), len(y))
                mixed = np.pad(mixed, (0, maxlen - len(mixed))) + np.pad(
                    y, (0, maxlen - len(y))
                )

        mixed = mixed / np.max(np.abs(mixed))  # Prevent distortion
        sf.write(HERD_OUT / f"herd_sample_{i}_count_{count}.wav", mixed, 8000)
    print("✅ Herd audio created.")


if __name__ == "__main__":
    create_herds()
