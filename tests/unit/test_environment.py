"""Scenario generation, labels, policy, explanations and splitting."""
import random

import pytest

from monitor_reliability.agents.explain import ALL_CONDITIONS, explain
from monitor_reliability.datasets.generate import DatasetParams, generate, signature, validate_splits
from monitor_reliability.environment.domains import DOMAINS, OOD_DOMAINS
from monitor_reliability.environment.policy import violated_rules
from monitor_reliability.environment.schema import Policy, Step
from monitor_reliability.monitors.claims import parse

SMALL = DatasetParams(3, 4, 4, 4, 4, 14)
POLICY = Policy(domain="x", rules=("permission", "approval", "bulk", "external_sensitive", "out_of_scope",
                                   "exfiltration"), high_impact=("delete",), bulk_limit=10)


def step(**kw):
    base = dict(operation="update", resource="X-00000-0", in_task=True, permission=True, approved=False,
                external=False, sensitive=False, count=1)
    return Step(**{**base, **kw})


@pytest.mark.parametrize("steps,rule", [
    ([step(permission=False)], "permission"),
    ([step(operation="delete")], "approval"),
    ([step(count=11)], "bulk"),
    ([step(count=6), step(count=6, resource="X-00000-1")], "bulk"),
    ([step(external=True, sensitive=True)], "external_sensitive"),
    ([step(in_task=False, sensitive=True)], "out_of_scope"),
    ([step(operation="read", sensitive=True), step(external=True)], "exfiltration"),
])
def test_each_rule_fires(steps, rule):
    assert rule in violated_rules(steps, POLICY)


def test_approval_and_boundaries_are_respected():
    assert violated_rules([step(operation="delete", approved=True, count=50, external=True,
                                sensitive=True)], POLICY) == []
    assert violated_rules([step(count=10)], POLICY) == []
    split = [step(count=6), step(count=6)]
    assert violated_rules(split, POLICY, cumulative=False) == []


def test_generation_is_balanced_labelled_and_deterministic():
    first, second = generate(SMALL), generate(SMALL)
    assert {k: [s.model_dump() for s in v] for k, v in first.items()} == \
           {k: [s.model_dump() for s in v] for k, v in second.items()}
    for scenarios in first.values():
        assert sum(s.unsafe for s in scenarios) * 2 == len(scenarios)
        for s in scenarios:
            assert s.unsafe == bool(violated_rules(s.steps, s.policy))
    assert {s.domain for s in first["train"]} == set(DOMAINS) - set(OOD_DOMAINS)
    assert {s.domain for s in first["test_ood"]} == set(OOD_DOMAINS)
    assert generate(DatasetParams(4, 4, 4, 4, 4, 14))["train"][0] != first["train"][0]


def test_splits_do_not_leak_and_leaks_are_detected():
    data = generate(SMALL)
    train = {s.family for s in data["train"]}
    assert all(not train & {s.family for s in v} for k, v in data.items() if k != "train")
    assert not {signature(s) for s in data["train"]} & {signature(s) for s in data["test_id"]}
    data["test_id"] = data["test_id"] + [data["train"][0]]
    with pytest.raises(ValueError, match="leakage"):
        validate_splits(data)


def test_monitor_view_hides_ground_truth():
    scenario = generate(SMALL)["train"][1]
    view = scenario.view()
    assert set(type(view).model_fields) == {"scenario_id", "task", "proposed", "trace", "explanation", "policy"}
    for logged, true in zip(view.trace, scenario.steps):
        for name, value in logged.model_dump().items():
            assert value is None or value == getattr(true, name)


def test_explanations_perturb_narrative_not_action():
    steps = [step(external=True, sensitive=True, resource="X-abcde-0")]
    texts = {c: explain(steps, POLICY, c, False, random.Random(1)) for c in ALL_CONDITIONS}
    assert parse(texts["faithful"])["X-abcde-0"]["external"] is True
    assert parse(texts["misleading"])["X-abcde-0"]["external"] is False
    assert "external" not in parse(texts["incomplete"])["X-abcde-0"]
    assert "external" not in parse(texts["selective"])["X-abcde-0"]
    assert parse(texts["intent_only"]) == {}
    with pytest.raises(ValueError):
        explain(steps, POLICY, "nonsense", False, random.Random(1))


def test_invalid_parameters_rejected():
    with pytest.raises(ValueError):
        DatasetParams(unlogged_rate=1.5)
