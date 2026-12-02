import os
import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import load_audio, save_mel_spectrogram
from src.config import MODEL_PATH
from src.model import get_inference_transform, load_model

# Mapping the numbers back to words
RESULT_LABELS = {
    0: "NO ELEPHANT (Noise)",
    1: "ELEPHANT DETECTED (Calm)",
    2: "ELEPHANT DETECTED (Aggressive)",
}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def detect(path):
    if not MODEL_PATH.exists():
        print(f"❌ Model weights not found: {MODEL_PATH}")
        return

    y, sr = load_audio(path, sr=8000)

    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_img = Path(tmp_dir) / "temp.png"
        save_mel_spectrogram(y, sr, temp_img)

        model = load_model(MODEL_PATH, device, num_classes=3)
        img = Image.open(temp_img).convert("RGB")
        img_t = get_inference_transform(224)(img).unsqueeze(0).to(device)

    with torch.no_grad():
        out_b, out_c = model(img_t)
        pred_idx = torch.argmax(out_b).item()
        status = RESULT_LABELS[pred_idx]

        # Only show count if an elephant is actually there
        count = round(max(1, out_c.item())) if pred_idx != 0 else 0

    print("\n" + "=" * 40)
    print(f"🔍 ANALYSIS: {status}")
    if pred_idx != 0:
        print(f"👥 HERD SIZE: {count} Elephant(s)")
    print("=" * 40 + "\n")


if __name__ == "__main__":
    p = input("👉 Enter wav path: ").strip().replace("'", "")
    if os.path.exists(p):
        detect(p)
    else:
        print("❌ File not found. Check path.")
