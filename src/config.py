"""Centralized path and environment-variable configuration for EchoGuard."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(env_path: Path) -> None:
    """Populate os.environ from a local .env file without overriding set variables."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)


_load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default_relative: str) -> Path:
    """Resolve an optional environment-variable path override relative to PROJECT_ROOT."""
    override = os.environ.get(env_var, "").strip()
    if override:
        candidate = Path(override).expanduser()
        return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve()
    return (PROJECT_ROOT / default_relative).resolve()


DATA_DIR: Path = _resolve_path("ECHOGUARD_DATA_DIR", "data")
ESC50_AUDIO_DIR: Path = _resolve_path("ECHOGUARD_ESC50_AUDIO_DIR", "data/esc50/audio")
PROCESSED_DIR: Path = _resolve_path("ECHOGUARD_PROCESSED_DIR", "processed_spectrograms")
MODEL_PATH: Path = _resolve_path("ECHOGUARD_MODEL_PATH", "models/elephant_v2.pth")
RESULTS_DIR: Path = _resolve_path("ECHOGUARD_RESULTS_DIR", "results")
LOGO_PATH: Path = _resolve_path("ECHOGUARD_LOGO_PATH", "assets/logo.png")

RANGE_OFFICE: str = (
    os.environ.get("ECHOGUARD_RANGE_OFFICE", "Forest Range Office").strip()
    or "Forest Range Office"
)
