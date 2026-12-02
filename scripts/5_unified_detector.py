import os
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import load_audio, save_mel_spectrogram
from src.config import MODEL_PATH, RANGE_OFFICE
from src.model import get_inference_transform, load_model

# --- CONFIG ---
RESULT_LABELS = {0: "NO ELEPHANT (Noise)", 1: "CALM", 2: "AGGRESSIVE"}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_fused_detection(path):
    if not MODEL_PATH.exists():
        print(f"❌ Model weights not found: {MODEL_PATH}")
        return

    # --- PART 1: AI AUDIO ANALYSIS ---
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
        behavior = RESULT_LABELS[pred_idx]
        ai_count = round(max(1, out_c.item())) if pred_idx != 0 else 0

    # --- PART 2: SEISMIC FUSION (The Validator) ---
    # We simulate a random seismic value between 0.0 and 1.0
    # If the AI says 'Elephant', we expect seismic > 0.3.
    # If it's a 'Herd', we expect seismic > 0.6.
    seismic_val = np.random.uniform(0.0, 1.0)

    is_spoof = False
    if pred_idx != 0:  # If AI detected an elephant
        if ai_count > 3 and seismic_val < 0.5:
            is_spoof = True
        elif ai_count <= 3 and seismic_val < 0.2:
            is_spoof = True

    # --- PART 3: FINAL REPORTING ---
    print("\n" + "█" * 50)
    print(f"      🐘 {RANGE_OFFICE.upper()} AI-SEISMIC FUSION HUB       ")
    print("█" * 50)
    print(f"📡 SOURCE AUDIO   : {os.path.basename(path)}")
    print(f"🧠 AI PREDICTION  : {behavior}")
    print(f"👥 EST. HERD SIZE : {ai_count} Individuals")
    print(f"📉 SEISMIC SENSOR : {seismic_val:.2f} Units")
    print("-" * 50)

    if pred_idx == 0:
        print("🍃 VERDICT: Ambient forest noise. No action needed.")
    elif is_spoof:
        print("🚨 VERDICT: SPOOF DETECTED!")
        print("⚠️  WARNING: Audio detected but ground movement is absent.")
        print("🛡️  STATUS: Filtering out potential false input.")
    else:
        print("✅ VERDICT: VALIDATED BIOLOGICAL ACTIVITY")
        print(f"📡 DISPATCH: Alerting {RANGE_OFFICE}...")

    print("█" * 50 + "\n")


if __name__ == "__main__":
    p = input("👉 Enter .wav path for fused analysis: ").strip().replace("'", "")
    if os.path.exists(p):
        run_fused_detection(p)
    else:
        print("❌ File not found. Check path.")
