# EchoGuard — Acoustic & Simulated Seismic Wild Elephant Detection

EchoGuard is a Python/PyTorch bioacoustic prototype that detects wild elephants from `.wav` audio, classifies behavior (`NO_ELEPHANT` / `CALM` / `AGGRESSIVE`), estimates herd size, estimates distance using an inverse-square-law sound pressure level (SPL) model, cross-checks detections against a simulated seismic spoof filter, and raises `GREEN` / `YELLOW` / `RED` safety alerts.

> **Award:** 1st Place Winner — **AI for Social Good Hackathon**, Digital University Kerala.

---

## Problem

Human–elephant conflict along forest fringes often escalates when communities and forest range offices lack timely warning of approaching or agitated elephants. EchoGuard explores low-cost passive acoustic monitoring focused on low-frequency elephant rumbles (`<= 500 Hz`), paired with distance estimation and seismic cross-verification logic to reduce false alarms and spoofed triggers.

---

## How It Works

```mermaid
flowchart LR
    A["Audio Input (.wav, 8 kHz)"] --> B["Pre-emphasis & Mel-Spectrogram (0-500 Hz, 128 mels)"]
    B --> C["MultiTaskResNet (ResNet-18)"]
    C --> D["Behavior Head (NO_ELEPHANT / CALM / AGGRESSIVE)"]
    C --> E["Herd Count Head (Estimated Individuals)"]
    A --> F["Inverse-Square-Law SPL Estimator (50-1000 m)"]
    G["Simulated Seismic Sensor / UI Slider (0.0-1.0)"] --> H["Spoof & Safety Rule Engine"]
    D --> H
    E --> H
    F --> H
    H --> I["Alert Level (GREEN / YELLOW / RED) & Range Office Dispatch"]
```

1. **Spectrogram Extraction (`src/audio.py`)**: Loads audio at `8000 Hz`, applies pre-emphasis, computes a `128`-band mel-spectrogram capped at `500 Hz`, and renders it as an RGB spectrogram image.
2. **Multi-Task Inference (`src/model.py`)**: A ResNet-18 backbone (`MultiTaskResNet`) with two linear heads predicts both behavior class (`0: NO_ELEPHANT`, `1: CALM`, `2: AGGRESSIVE`) and estimated herd size.
3. **Distance Estimation (`src/audio.py`)**: Computes RMS amplitude, converts to relative dB against a `115 dB` reference source with a `0.8` forest attenuation factor, and clamps the estimate to `50–1000 m`.
4. **Seismic Spoof Check & Alerting (`scripts/5_unified_detector.py`, `scripts/6_safety_monitor.py`, `app/app.py`)**: Combines predicted behavior, herd count, estimated distance, and a simulated seismic confidence value to flag unverified detections (`SPOOF`) or issue `GREEN` / `YELLOW` / `RED` alerts.

---

## Features

- **Multi-task ResNet-18 model** (`models/elephant_v2.pth`) predicting behavior class and herd count simultaneously.
- **Synthetic herd generator** (`scripts/1_gen_herds.py`) layering calm rumble clips into 1–8 elephant mixes.
- **Numbered CLI pipeline** from data preparation through safety terminal alerting (`scripts/0_*` to `scripts/6_*`).
- **Interactive Streamlit dashboard** (`app/app.py`) with audio upload, Expert Analysis Mode, spectrogram preview, and an interactive seismic verification slider.
- **Configurable paths and range office label** via environment variables or `.env`.

---

## Tech Stack

- **Deep Learning:** PyTorch, Torchvision (`resnet18`)
- **Audio Processing:** Librosa, SoundFile, NumPy
- **Visualization & UI:** Matplotlib, Pillow, Streamlit

---

## Folder Structure

```text
echoguard-elephant-detection/
├── .env.example                # Optional environment-variable overrides
├── .gitignore
├── LICENSE                     # MIT License
├── README.md
├── requirements.txt
├── app/
│   └── app.py                  # Streamlit dashboard
├── assets/
│   └── logo.png                # Dashboard header logo
├── data/
│   └── README.md               # Dataset structure, ESC-50 link, and audio TODOs
├── models/
│   └── elephant_v2.pth         # Pretrained MultiTaskResNet weights
├── results/
│   ├── accuracy_curve.png      # 5-fold stability plot
│   └── confusion_matrix.png    # Behavior classification confusion matrix
├── scripts/
│   ├── 0_data_fixing.py        # Sorts ESC-50 rain/wind/engine/helicopter clips
│   ├── 0_reset_system.py       # Clears generated artifacts (with "yes" prompt)
│   ├── 1_gen_herds.py          # Generates synthetic multi-elephant herd .wav files
│   ├── 2_audio_to_images.py    # Converts .wav clips to mel-spectrogram PNGs
│   ├── 3_expert_trainer.py     # Trains MultiTaskResNet with class weights
│   ├── 4_advanced_detector.py  # CLI single-file behavior & herd count detector
│   ├── 5_unified_detector.py   # CLI acoustic + simulated seismic spoof check
│   ├── 6_safety_monitor.py     # CLI safety terminal (SPL distance + GREEN/YELLOW/RED)
│   └── check_paths.py          # Verifies local data directory and .wav count
└── src/
    ├── __init__.py
    ├── audio.py                # Audio loading, mel-spectrogram rendering, SPL distance
    ├── config.py               # Pathlib paths, .env loading, and ECHOGUARD_RANGE_OFFICE
    └── model.py                # MultiTaskResNet definition and checkpoint loader
```

---

## Setup & Usage

### 1. Install Dependencies

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Inference with the Included Model (`models/elephant_v2.pth`)

No training data is required to run inference on your own `.wav` files:

**Streamlit Dashboard:**
```bash
streamlit run app/app.py
```

**CLI Tools:**
```bash
python scripts/4_advanced_detector.py
python scripts/5_unified_detector.py
python scripts/6_safety_monitor.py
```

### 3. Re-training Pipeline (Optional — Requires Audio Data)

See [data/README.md](data/README.md) to populate `data/` first, then run in order:

```bash
python scripts/check_paths.py
python scripts/0_data_fixing.py
python scripts/1_gen_herds.py
python scripts/2_audio_to_images.py
python scripts/3_expert_trainer.py
```

To clear generated `processed_spectrograms/` and `data/Elephant_Positive/Herd/` artifacts (preserving `models/` and `results/`):

```bash
python scripts/0_reset_system.py
```

---

## Configuration

Copy `.env.example` to `.env` (optional) or export any of these environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `ECHOGUARD_DATA_DIR` | `data` | Root dataset directory |
| `ECHOGUARD_ESC50_AUDIO_DIR` | `data/esc50/audio` | Raw ESC-50 `.wav` folder for `0_data_fixing.py` |
| `ECHOGUARD_PROCESSED_DIR` | `processed_spectrograms` | Output directory for generated spectrograms |
| `ECHOGUARD_MODEL_PATH` | `models/elephant_v2.pth` | Path to `MultiTaskResNet` weights |
| `ECHOGUARD_RESULTS_DIR` | `results` | Results directory |
| `ECHOGUARD_LOGO_PATH` | `assets/logo.png` | Header logo path for the Streamlit dashboard |
| `ECHOGUARD_RANGE_OFFICE` | `Forest Range Office` | Dispatch office label printed by `5_unified_detector.py` |

---

## Results

The repository includes two evaluation plots from hackathon development:

![5-Stack Training Stability](results/accuracy_curve.png)

![Behavior Classification Confusion Matrix](results/confusion_matrix.png)

Observed directly from the plots above:
- **5-Stack Training Stability (`results/accuracy_curve.png`):** Shows fold accuracies across 5 folds (roughly 85%, 92.5%, 81%, 90%, and 62.5%).
- **Behavior Classification Confusion Matrix (`results/confusion_matrix.png`):** Evaluates 400 samples across `Noise` (28 correct, 1 predicted Calm, 9 predicted Aggressive), `Calm` (117 correct, 0 predicted Noise, 39 predicted Aggressive), and `Aggressive` (184 correct, 5 predicted Noise, 17 predicted Calm).

> **TODO:** The training/evaluation script that generated `results/accuracy_curve.png` and `results/confusion_matrix.png` (using 5-fold cross-validation) is missing from the repository. `scripts/3_expert_trainer.py` performs a single full-dataset training run without plotting.

---

## Limitations & Known TODOs

- **Simulated seismic telemetry:** Ground-vibration readings in `scripts/5_unified_detector.py` and `scripts/6_safety_monitor.py` are randomly sampled (`np.random.uniform(0.0, 1.0)`), and `app/app.py` uses a manual UI slider. No hardware geophone/seismic integration is implemented.
- **Synthetic herd audio:** Multi-elephant `Herd` training samples are synthetically mixed by layering single-elephant calm rumbles (`scripts/1_gen_herds.py`).
- **Missing audio sources:** **TODO** — No `.wav` files are shipped; elephant audio provenance/licence is unrecorded, and ESC-50 carries a non-commercial licence (see [data/README.md](data/README.md)).
- **Missing results-generation script:** **TODO** — Recreate or locate the 5-fold evaluation script that produced `results/accuracy_curve.png` and `results/confusion_matrix.png`.
- **Train vs. inference resize mismatch:** **TODO** — `scripts/3_expert_trainer.py` resizes spectrograms to `256x256` during training, whereas `scripts/4_advanced_detector.py`, `scripts/5_unified_detector.py`, `scripts/6_safety_monitor.py`, and `app/app.py` resize to `224x224` at inference (ResNet-18's adaptive pooling allows both sizes to run, but the scale mismatch is preserved as-is pending retraining/validation).
- **Unmapped data folders:** **TODO** — `data/Noise_Negative/Human` and `data/Synthetic` exist in the expected data layout but are not mapped in `scripts/2_audio_to_images.py` (kept as-is to match the 400-sample behavior distribution).
