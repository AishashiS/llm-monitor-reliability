"""Seeding, configuration and logging helpers."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

import yaml


def uniform(*parts: object) -> float:
    """Deterministic pseudo-uniform draw in [0, 1) keyed by ``parts``.

    Used instead of a stateful RNG so that parameter sweeps share random numbers.
    """
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file, resolving an optional ``extends`` key."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    config = yaml.safe_load(path.read_text()) or {}
    if not isinstance(config, dict):
        raise ValueError(f"config must be a mapping: {path}")
    parent = config.pop("extends", None)
    if parent:
        config = {**load_config(path.parent / parent), **config}
    return config


def get_logger(name: str) -> logging.Logger:
    """Return a logger with a structured single-line format."""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    return logging.getLogger(name)
