"""Shared fixtures: a small dataset and a fitted bench."""
from pathlib import Path

import pytest

from monitor_reliability.experiments.pipeline import build
from monitor_reliability.utils.common import load_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config():
    return load_config(ROOT / "configs" / "quickstart.yaml")


@pytest.fixture(scope="session")
def bench(config):
    return build(config)
