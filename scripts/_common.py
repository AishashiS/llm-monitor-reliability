"""Shared command-line handling."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parser(default_config: str, description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(ROOT / "configs" / default_config))
    p.add_argument("--output", default=str(ROOT), help="directory receiving data/ and results/")
    return p
