"""CMAM Malnutrition Relapse Early Warning System.

Shared project paths, Sphere humanitarian standards, directory bootstrap, and
deterministic random seed.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
DATA_RAW_DIR: Path = DATA_DIR / "raw"
DATA_PROCESSED_DIR: Path = DATA_DIR / "processed"
ASSETS_DIR: Path = PROJECT_ROOT / "assets"
DOCS_DIR: Path = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

RANDOM_SEED: int = 42

# Sphere Humanitarian Standards for CMAM / Outpatient Therapeutic Programs (OTP)
SPHERE_CURE_TARGET: float = 0.75
SPHERE_DEFAULT_MAX: float = 0.15
SPHERE_MORTALITY_MAX: float = 0.10


def ensure_directories() -> None:
    """Create required project directories if they do not exist."""
    for path in (DATA_RAW_DIR, DATA_PROCESSED_DIR, ASSETS_DIR, DOCS_DIR, NOTEBOOKS_DIR):
        path.mkdir(parents=True, exist_ok=True)
