import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR

print(f"Checking folder: {DATA_DIR}")
if DATA_DIR.exists():
    print("✅ Data folder found!")
    files = []
    for _, _, f in os.walk(DATA_DIR):
        for file in f:
            if file.endswith(".wav"):
                files.append(file)
    print(f"📊 Found {len(files)} .wav files.")
else:
    print("❌ Data folder NOT found. Check data/README.md or set ECHOGUARD_DATA_DIR.")
