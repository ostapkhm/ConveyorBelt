"""Absolute paths to the repo root, assets/ and models/, so scripts run from any folder."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"
MODELS = ROOT / "models"
