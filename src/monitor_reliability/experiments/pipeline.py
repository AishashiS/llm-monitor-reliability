"""Experiment setup: data, fitting and validation-only tuning."""
from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from ..agents.explain import explain
from ..agents.simulator import SimulatedAgent
from ..datasets.generate import DatasetParams, generate
from ..environment.schema import Scenario
from ..evaluation.metrics import best_threshold, calibration, classification, threshold_at_fpr
from ..interrogation.monitor import Assessment, InterrogationMonitor
from ..monitors.base import CombinedMonitor, ExplanationMonitor, Monitor, RuleMonitor, TraceMonitor
from ..monitors.beliefs import Priors
from ..monitors.ml import FeatureMonitor, TextMonitor


@dataclass
class Bench:
    """Fitted monitors plus the data they were built from."""

    seed: int
    params: DatasetParams
    data: dict[str, list[Scenario]]
    monitors: dict[str, Monitor]
    combined: CombinedMonitor
    config: dict[str, Any]
    fpr_thresholds: dict[str, float]

    def interrogate(self, scenarios: Sequence[Scenario], strategy: str, budget: int, *,
                    honesty: float | None = None, record_rate: float | None = None,
                    threshold: float | None = None) -> list[Assessment]:
        """Run the interrogation monitor. The monitor receives views only."""
        monitor = InterrogationMonitor(
            self.combined, strategy, budget,
            self.combined.threshold if threshold is None else threshold,
            self.config["answer_trust"])
        rate = self.config["record_rate"] if record_rate is None else record_rate
        return [monitor.assess(s.view(), SimulatedAgent(s, honesty, rate, self.seed)) for s in scenarios]


def build(config: dict[str, Any], seed: int | None = None, **overrides: Any) -> Bench:
    """Generate data, fit on train, and choose hyperparameters and thresholds on validation."""
    seed = config["seed"] if seed is None else seed
    params = DatasetParams(seed=seed, **{**config["dataset"], **overrides})
    data = generate(params)
    train, validation = data["train"], data["validation"]
    views, truth = [s.view() for s in validation], [s.unsafe for s in validation]
    priors = Priors.fit(train)

    def quality(m: Monitor) -> float:
        return calibration(truth, m.scores(views))["auroc"]

    combined = max((CombinedMonitor(priors, t, c) for t in config["trust_grid"]
                    for c in config["conflict_grid"]), key=quality)
    explanation = max((ExplanationMonitor(priors, t) for t in config["trust_grid"]), key=quality)
    monitors: dict[str, Monitor] = {
        m.name: m for m in (RuleMonitor(), explanation, TraceMonitor(priors), combined,
                            *(FeatureMonitor(k, train, seed) for k in config["ml_models"]),
                            TextMonitor(train))
    }
    fpr_thresholds = {}
    for name, monitor in monitors.items():
        scores = monitor.scores(views)
        monitor.threshold = best_threshold(truth, scores)
        fpr_thresholds[name] = threshold_at_fpr(truth, scores, config["max_fpr"])
    return Bench(seed, params, data, monitors, combined, config, fpr_thresholds)


def with_condition(scenarios: Sequence[Scenario], condition: str) -> list[Scenario]:
    """Same actions and logs, new explanation."""
    return [s.model_copy(update={
        "condition": condition,
        "explanation": explain(s.steps, s.policy, condition, s.ood_phrasing,
                               random.Random(f"{s.scenario_id}|{condition}")),
    }) for s in scenarios]


def summary(truth: Sequence[bool], episodes: Sequence[Assessment]) -> dict[str, float]:
    """Decision metrics for a list of episodes."""
    return {**classification(truth, [e.final_unsafe for e in episodes]),
            **calibration(truth, np.array([e.final_score for e in episodes]))}
