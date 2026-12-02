import base64
import sys
import tempfile
import warnings
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.audio import estimate_distance, load_audio, save_mel_spectrogram
from src.config import LOGO_PATH, MODEL_PATH
from src.model import get_inference_transform, load_model as load_echoguard_model

# --- 1. SETTINGS & PATHS ---
RESULT_LABELS = {0: "NO_ELEPHANT", 1: "CALM", 2: "AGGRESSIVE"}
device = torch.device("cpu")

st.set_page_config(
    page_title="EchoGuard Terminal",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def get_base64_logo(path: Path):
    if path.exists():
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None


logo_data = get_base64_logo(LOGO_PATH)

# --- 2. CSS: SYMMETRY & PADDING ---
st.markdown(
    """
    <style>
    .stApp { background-color: #0A0A0A; color: #FFFFFF; overflow-x: hidden; }

    .header-container {
        display: flex;
        justify-content: center;
        align-items: center;
        width: 100%;
        padding-top: 80px;
        margin-bottom: 70px;
    }

    .header-img {
        width: 30%;
        height: auto;
        object-fit: contain;
    }

    .result-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 25px;
        margin-top: 10px;
    }

    .block-container { padding-top: 0rem; }

    [data-testid="stFileUploadDropzone"] {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 10px;
    }

    /* Make the slider slightly more compact */
    .stSlider {
        padding-left: 10%;
        padding-right: 10%;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return load_echoguard_model(MODEL_PATH, device, num_classes=3)
    return None


# --- 4. BRANDED HEADER ---
if logo_data:
    st.markdown(
        f"""
        <div class="header-container">
            <img src="data:image/png;base64,{logo_data}" class="header-img">
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- 5. MAIN CONTENT ---
_, main_col, _ = st.columns([1, 3, 1])

with main_col:
    uploaded_file = st.file_uploader("", type=["wav"], label_visibility="collapsed")

    if uploaded_file:
        expert_mode = st.toggle("🔬 Expert Analysis Mode")

        # Logic for the Slider: Default to 0.45 unless in Expert Mode
        seismic_val = 0.45

        y, sr = load_audio(uploaded_file, sr=8000)
        dist_m = estimate_distance(y)

        model = load_model()
        if model is None:
            st.error(f"Model weights not found at `{MODEL_PATH}`.")
            st.stop()

        with tempfile.TemporaryDirectory() as tmp_dir:
            temp_img = Path(tmp_dir) / "temp.png"

            # Analyze
            with st.spinner("🔄 Synchronizing Streams..."):
                save_mel_spectrogram(y, sr, temp_img)
                img = Image.open(temp_img).convert("RGB")
                img_t = get_inference_transform(224)(img).unsqueeze(0).to(device)

                with torch.no_grad():
                    out_b, out_c = model(img_t)
                    pred_idx = torch.argmax(out_b).item()
                    behavior = RESULT_LABELS[pred_idx]
                    count = round(max(1, out_c.item())) if pred_idx != 0 else 0

            # Dynamic Layout Shift
            if expert_mode:
                col_res, col_spec = st.columns([1.5, 1])
            else:
                _, col_res, _ = st.columns([0.1, 10, 0.1])
                col_spec = None

            with col_res:
                # Add slider here if in Expert Mode
                if expert_mode:
                    seismic_val = st.slider("Seismic Verification (G)", 0.0, 1.0, 0.45)

                # Recalculate spoof with current seismic_val
                is_spoof = pred_idx != 0 and dist_m < 150 and seismic_val < 0.25

                if pred_idx == 0:
                    st.success("**🟢 SAFE: NO ELEPHANT**")
                    advice = "Signal matches ambient forest noise."
                elif is_spoof:
                    st.success("**🟢 SAFE: UNVERIFIED**")
                    advice = (
                        "Acoustic rumble detected but unverified by seismic sensors."
                    )
                elif behavior == "AGGRESSIVE":
                    st.error("**🔴 DANGER: AGGRESSIVE**")
                    advice = f"High-threat elephant at {dist_m}m."
                else:
                    st.warning("**🟡 CAUTION: CALM**")
                    advice = f"Elephant monitored at {dist_m}m."

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div style="display: flex; justify-content: space-between; text-align: center;">
                            <div><div style="color:#8b949e; font-size:0.75rem;">DISTANCE</div><div style="font-size:1.4rem; font-weight:bold;">~{dist_m if pred_idx != 0 else '--'}m</div></div>
                            <div><div style="color:#8b949e; font-size:0.75rem;">STATUS</div><div style="font-size:1.4rem; font-weight:bold;">{behavior if not is_spoof else 'SPOOF'}</div></div>
                            <div><div style="color:#8b949e; font-size:0.75rem;">HERD COUNT</div><div style="font-size:1.4rem; font-weight:bold;">{count if not is_spoof else '0'}</div></div>
                        </div>
                        <hr style="border-top: 1px solid #30363d; margin: 15px 0;">
                        <div style="font-size: 0.95rem;"><b>🛡️ ADVICE:</b> {advice}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.audio(uploaded_file)

            if col_spec:
                with col_spec:
                    st.image(str(temp_img), use_container_width=True)
                    st.caption(
                        f"Infrasonic Spectrum | Seismic Confidence: {seismic_val:.2f}"
                    )
    else:
        st.info("System Ready. Awaiting acoustic telemetry...")
