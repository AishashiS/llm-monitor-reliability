# Reproduction

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python scripts/run_all_experiments.py   # about 10 minutes on 2 CPU cores
python scripts/generate_report.py
pytest -v
```

Quick start (writes elsewhere so committed results stay untouched):

```bash
python scripts/run_all_experiments.py --config configs/quickstart.yaml --output /tmp/quickstart
```

Optional extras: `pip install -e ".[dashboard,notebooks]"`, then `streamlit run app.py` and `python scripts/make_notebooks.py`.

All randomness is seeded. Decision metrics should match on the same library versions (recorded in `results/experiment_logs/run_all.json`). Runtime columns will differ.
