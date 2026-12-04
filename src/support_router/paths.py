"""Project paths for model artifacts and optional encoder assets."""
from __future__ import annotations

import os
from pathlib import Path


def project_root() -> Path:
    """Корень проекта: SUPPORT_ROUTER_HOME, иначе репозиторий (src/support_router), иначе текущая папка."""
    env = os.environ.get("SUPPORT_ROUTER_HOME")
    if env:
        return Path(env).resolve()
    package_dir = Path(__file__).resolve().parent
    if package_dir.parent.name == "src":
        return package_dir.parent.parent
    return Path.cwd().resolve()


def models_dir() -> Path:
    """Folder with intent_classifier.joblib and its metadata."""
    env = os.environ.get("SUPPORT_ROUTER_MODELS_DIR")
    return Path(env).resolve() if env else project_root() / "models"


def encoder_dir() -> Path:
    """Resolve shared encoder assets or an encoder stored beside a custom classifier."""
    env = os.environ.get("SUPPORT_ENCODER_DIR")
    if env:
        return Path(env)
    adjacent = models_dir() / "encoder"
    return adjacent if adjacent.is_dir() else project_root() / "models/encoder"
