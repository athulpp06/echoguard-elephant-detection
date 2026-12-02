import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR, PROCESSED_DIR

# Generated artifact folders only (models/ and results/ are preserved)
TARGETS = [
    PROCESSED_DIR,
    DATA_DIR / "Elephant_Positive" / "Herd",
]


def reset():
    print("The following generated artifact folders will be wiped and recreated:")
    for path in TARGETS:
        print(f"  - {path}")

    confirm = input('Type "yes" to confirm deletion: ').strip()
    if confirm != "yes":
        print("Aborted. Nothing was deleted.")
        return

    print("🧹 Cleaning generated artifacts...")
    for path in TARGETS:
        if path.exists():
            shutil.rmtree(path)
        os.makedirs(path, exist_ok=True)
    print("✅ Workspace artifacts cleared. Ready for Step 1.")


if __name__ == "__main__":
    reset()
