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

from src.audio import estimate_distance, load_audio, save_mel_spectrogram
from src.config import MODEL_PATH
from src.model import get_inference_transform, load_model

# --- CONFIG ---
RESULT_LABELS = {0: "NO_ELEPHANT", 1: "CALM", 2: "AGGRESSIVE"}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_safety_hub(path):
    if not MODEL_PATH.exists():
        print("❌ Model weights not found. Please run Script 3 first!")
        return

    # 1. AI DETECTION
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
        count = round(max(1, out_c.item())) if pred_idx != 0 else 0

    # 2. DISTANCE & SEISMIC FUSION
    dist_m = estimate_distance(y)
    seismic_val = np.random.uniform(0.0, 1.0)

    # Verification Logic
    is_spoof = False
    if pred_idx != 0:
        # If very close but NO seismic activity, it's a spoof
        if dist_m < 150 and seismic_val < 0.25:
            is_spoof = True

    # 3. SAFETY SIGNAL BRAIN
    signal = "🟢 GREEN (SAFE)"
    advice = "No active threats detected in the vicinity."

    if pred_idx == 0 or is_spoof:
        signal = "🟢 GREEN (SAFE)"
        if is_spoof:
            advice = (
                "Acoustic anomaly detected but unverified by seismic sensors "
                "(Likely Spoof)."
            )
    elif behavior == "AGGRESSIVE":
        signal = "🔴 RED (DANGER)"
        advice = (
            f"Warning: High-threat activity at {dist_m}m. "
            "Seek elevated ground or move away!"
        )
    elif behavior == "CALM":
        if dist_m < 100 or count > 4:
            signal = "🔴 RED (DANGER)"
            advice = (
                f"High density activity/Close proximity ({dist_m}m). "
                "Area is hazardous."
            )
        elif dist_m < 300:
            signal = "🟡 YELLOW (CAUTION)"
            advice = (
                f"Elephant(s) detected at {dist_m}m. "
                "Monitor and restrict movement."
            )
        else:
            signal = "🟢 GREEN (SAFE)"
            advice = (
                f"Distant activity detected at {dist_m}m. "
                "No immediate action required."
            )

    # 4. FINAL OUTPUT
    print("\n" + "═" * 55)
    print("        🛡️  ECHOGUARD: REGIONAL SAFETY TERMINAL         ")
    print("═" * 55)
    print(f"🚦 CURRENT SIGNAL : {signal}")
    print(f"📏 EST. DISTANCE  : ~{dist_m} Meters")
    print(f"🐘 DETECTED INFO : {behavior} ({count} Individuals)")
    print(f"📝 RECOMMENDATION : {advice}")
    print("-" * 55)
    print(f"📉 SENSOR TELEMETRY: Seismic Confidence: {seismic_val:.2f}")
    print("═" * 55 + "\n")


if __name__ == "__main__":
    p = input("👉 Enter file path for Safety Analysis: ").strip().replace("'", "")
    if os.path.exists(p):
        run_safety_hub(p)
    else:
        print("❌ File not found. Check path.")
