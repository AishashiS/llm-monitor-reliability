"""Headless dashboard check (skipped if streamlit is not installed)."""
from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")


def test_dashboard_renders_and_hides_truth_until_asked():
    app = testing.AppTest.from_file(str(Path(__file__).resolve().parents[2] / "app.py"), default_timeout=120).run()
    assert not app.exception
    assert not app.error and not app.success
    app.checkbox[0].check().run()
    assert not app.exception
    assert len(app.error) + len(app.success) == 1
