import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR, ESC50_AUDIO_DIR

# --- PATH SETUP ---
# Path where the ESC-50 .wav files are located (override via ECHOGUARD_ESC50_AUDIO_DIR)
source_folder = ESC50_AUDIO_DIR

# Destination folders matching the project data/ layout
natural_dir = DATA_DIR / "Noise_Negative" / "Forest"
human_dir = DATA_DIR / "Noise_Negative" / "Human"

# Map ESC-50 class IDs to project categories:
# 15: rain, 16: wind -> Forest; 40: helicopter, 44: engine -> Human
natural_ids = ["15", "16"]
human_ids = ["40", "44"]


def sort_by_filename():
    if not source_folder.exists():
        print(f"❌ Source folder not found: {source_folder}")
        print("   Set ECHOGUARD_ESC50_AUDIO_DIR or place ESC-50 audio in data/esc50/audio (see data/README.md).")
        return

    os.makedirs(natural_dir, exist_ok=True)
    os.makedirs(human_dir, exist_ok=True)

    count = 0
    files = [f for f in os.listdir(source_folder) if f.endswith(".wav")]

    print(f"Scanning {len(files)} files...")

    for filename in files:
        # Extract the class ID (the part right before .wav)
        # Example: 1-100032-A-0.wav -> '0'
        parts = filename.replace(".wav", "").split("-")
        if len(parts) < 4:
            continue

        class_id = parts[-1]

        if class_id in natural_ids:
            shutil.copy(source_folder / filename, natural_dir / filename)
            count += 1
        elif class_id in human_ids:
            shutil.copy(source_folder / filename, human_dir / filename)
            count += 1

    print("--- SUCCESS ---")
    print(f"Identified and copied {count} noise files.")
    print(f"Wind/Rain saved to: {natural_dir}")
    print(f"Engines/Helicopters saved to: {human_dir}")


if __name__ == "__main__":
    sort_by_filename()
