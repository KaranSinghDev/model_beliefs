"""Locate study inputs in a checkout or an externally supplied data directory."""
import os
from pathlib import Path


def study_dir(name: str) -> Path:
    root = os.environ.get("MODEL_BELIEFS_DATA")
    return (Path(root).expanduser() if root else Path(__file__).resolve().parents[1] / "datasets") / name
