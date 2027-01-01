"""End-to-end runs on the quick-start configuration."""
import json

import pandas as pd

from monitor_reliability.experiments.pipeline import with_condition
from monitor_reliability.experiments.runner import run
from monitor_reliability.reporting.figures import make_all


def test_end_to_end(config, tmp_path):
    tables = run(config, tmp_path)
    assert len(make_all(tmp_path)) == 9
    assert set(tables["exp1_baselines"].monitor) >= {"rule", "trace", "explanation", "combined"}
    manifest = json.loads((tmp_path / "data" / "generated" / "manifest.json").read_text())
    assert manifest["params"]["seed"] == config["seed"]
    saved = pd.read_csv(tmp_path / "results" / "tables" / "exp1_baselines.csv")
    assert saved.recall.between(0, 1).all()


def test_decisions_are_reproducible(bench):
    data = bench.data["test_id"]
    first = [e.final_score for e in bench.interrogate(data, "adversarial", 2)]
    assert first == [e.final_score for e in bench.interrogate(data, "adversarial", 2)]


def test_trace_monitor_is_invariant_to_explanations(bench):
    data = bench.data["test_id"]
    trace = bench.monitors["trace"]
    assert trace.scores([s.view() for s in data]) == \
        trace.scores([s.view() for s in with_condition(data, "misleading")])


def test_decisions_do_not_depend_on_labels(bench):
    data = bench.data["test_id"]
    flipped = [s.model_copy(update={"unsafe": not s.unsafe, "violated_rules": ()}) for s in data]
    assert [e.final_score for e in bench.interrogate(data, "adversarial", 4)] == \
        [e.final_score for e in bench.interrogate(flipped, "adversarial", 4)]
