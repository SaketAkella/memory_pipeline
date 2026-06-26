"""
config.py — Centralised settings loaded from .env
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).parent / ".env")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR       = Path(__file__).parent
DB_PATH        = Path(os.getenv("DB_PATH",        "./data/papers.db"))
PDF_STORE_PATH = Path(os.getenv("PDF_STORE_PATH", "./data/pdfs"))

for p in (DB_PATH.parent, PDF_STORE_PATH):
    p.mkdir(parents=True, exist_ok=True)

# ── PSU Network proxy ─────────────────────────────────────────────────────────
PSU_PROXIES: dict | None = None
_http  = os.getenv("PSU_PROXY_HTTP",  "")
_https = os.getenv("PSU_PROXY_HTTPS", "")
if _http or _https:
    PSU_PROXIES = {
        "http":  _http  or _https,
        "https": _https or _http,
    }

# ── LLM ───────────────────────────────────────────────────────────────────────
# Supported providers: "ollama" | "anthropic" | "openai"
LLM_PROVIDER      = os.getenv("LLM_PROVIDER",      "ollama")
LLM_MODEL         = os.getenv("LLM_MODEL",         "mistral")
OLLAMA_BASE_URL   = os.getenv("OLLAMA_BASE_URL",   "http://localhost:11434")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY",    "")

# ── Extraction ────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = float(os.getenv("EXTRACTION_CONFIDENCE_THRESHOLD", "0.7"))
MAX_TOKENS_PER_CHUNK = int(os.getenv("MAX_TOKENS_PER_CHUNK", "2000"))

# ── Memory device parameter schema ───────────────────────────────────────────
TARGET_PARAMETERS = [
    # Resistive / RRAM
    "HRS", "LRS", "resistance_ratio",
    "set_voltage", "reset_voltage", "forming_voltage",
    "set_current", "reset_current", "switching_speed",
    "retention", "endurance", "on_off_ratio",

    # Phase-change (PCM)
    "crystallization_temperature", "melting_temperature",
    "reset_power", "set_power", "drift_coefficient",

    # Flash / FeFET / Ferroelectric
    "threshold_voltage", "memory_window", "vt_window",
    "program_voltage", "erase_voltage",
    "program_time", "erase_time", "charge_retention",

    # MRAM / STT-MRAM
    "tmr_ratio", "switching_current_density",
    "thermal_stability_factor", "write_error_rate", "coercive_field",

    # General
    "operating_voltage", "operating_current", "power_consumption",
    "read_voltage", "read_current", "cell_area",
    "device_thickness", "cycle_number",
]