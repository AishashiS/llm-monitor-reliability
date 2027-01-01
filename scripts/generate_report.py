"""Fill report templates with the executed results."""
from pathlib import Path

from monitor_reliability.reporting.report import render

print("\n".join(render(Path(__file__).resolve().parents[1])))
