"""
AI Data Scientist Agent - Global Configuration & Constants
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_DATA_DIR = DATA_DIR / "sample"
UPLOADS_DIR = DATA_DIR / "uploads"
PROCESSED_DIR = DATA_DIR / "processed"
SAVED_MODELS_DIR = BASE_DIR / "models" / "saved_models"
REPORTS_DIR = BASE_DIR / "reports"

# Ensure all directories exist
for p in [SAMPLE_DATA_DIR, UPLOADS_DIR, PROCESSED_DIR, SAVED_MODELS_DIR, REPORTS_DIR]:
    p.mkdir(parents=True, exist_ok=True)

# Application Metadata
APP_NAME = "🤖 AI Data Scientist Agent"
APP_VERSION = "2.0.0"
APP_TAGLINE = "Autonomous End-to-End Data Science, AutoML, GenAI Analysis & Model Intelligence"

# Security & Upload Limits
MAX_UPLOAD_SIZE_MB = 100
ALLOWED_EXTENSIONS = [".csv", ".xlsx", ".xls", ".parquet", ".json"]

# AutoML Settings
RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2
MAX_MODELS_TO_COMPARE = 8
DEFAULT_CV_FOLDS = 5

# Color Palettes for Plotly Visualization
CYBER_PALETTE = [
    "#00f0ff",  # Cyber Cyan
    "#7928ca",  # Electric Purple
    "#ff007f",  # Neon Pink
    "#00ff88",  # Cyber Mint Green
    "#ffb703",  # Amber Gold
    "#3a86ff",  # Electric Blue
    "#ff477e",  # Coral Pink
    "#06d6a0",  # Emerald Teal
]

HEATMAP_COLORSCALE = [
    [0.0, "#0b0e14"],
    [0.25, "#1f2937"],
    [0.5, "#3b82f6"],
    [0.75, "#8b5cf6"],
    [1.0, "#00f0ff"],
]
