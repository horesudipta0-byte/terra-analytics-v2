"""
Centralized settings for Terra Analytics V2.
Reads from environment / .env.  No database, no Redis, no Celery.
"""

import os
from pathlib import Path

# Ensure GDAL/PROJ environment variables are set for Anaconda geo-env
_geo_env_lib = Path(r"C:\ProgramData\anaconda3\envs\geo-env\Library\share")
if _geo_env_lib.exists():
    os.environ.setdefault("GDAL_DATA", str(_geo_env_lib / "gdal"))
    os.environ.setdefault("PROJ_LIB", str(_geo_env_lib / "proj"))

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    APP_NAME: str = "Terra Analytics V2"
    APP_VERSION: str = "2.0.0"
    DEBUG: bool = True

    # ── Storage ──────────────────────────────────────────────────────────
    STORAGE_BASE_DIR: Path = Path("E:/Terra_analytics_v2/data/storage")
    STORAGE_RAW_DIR: Path = Path("E:/Terra_analytics_v2/data/storage/raw")
    STORAGE_PROCESSED_DIR: Path = Path("E:/Terra_analytics_v2/data/storage/processed")
    STORAGE_DELIVERABLES_DIR: Path = Path("E:/Terra_analytics_v2/data/storage/deliverables")

    # ── Upload ───────────────────────────────────────────────────────────
    MAX_UPLOAD_SIZE_BYTES: int = 2_147_483_648  # 2 GB
    ALLOWED_EXTENSIONS: set[str] = {".tif", ".tiff", ".geotiff", ".las", ".laz", ".jpg", ".jpeg", ".png"}

    # ── Gemini API (cloud, optional) ────────────────────────────────────
    GEMINI_API_KEY: str = ""

    # ── llama.cpp / Gemma4 (local vision model) ──────────────────────────
    LLAMACPP_BASE_URL: str = "http://localhost:8080"
    LLAMACPP_MODEL: str = "gemma4"

    # ── Vision classification settings ───────────────────────────────────
    VISION_TILE_GRID_ROWS: int = 5
    VISION_TILE_GRID_COLS: int = 5
    VISION_MAX_RESOLUTION: int = 4000   # max pixels on longest side
    VISION_PROVIDER: str = "llamacpp"    # "llamacpp" or "gemini"

    # ── Contour defaults ─────────────────────────────────────────────────
    CONTOUR_INTERVAL_MAJOR: float = 5.0   # meters
    CONTOUR_INTERVAL_MINOR: float = 1.0   # meters

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


settings = Settings()
