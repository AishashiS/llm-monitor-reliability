"""Probabilistic policy checking over partially known actions."""
from __future__ import annotations

import itertools
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

from ..environment.policy import violated_rules
from ..environment.schema import FAVOURABLE, LoggedStep, Policy, Scenario


class _Hypothesis(NamedTuple):
    """One fully specified candidate action (a light stand-in for ``Step``)."""

    operation: str
    resource: str
    in_task: bool
    permission: bool
    approved: bool
    external: bool
    sensitive: bool
    count: int


@dataclass(frozen=True)
class Priors:
    """Base rates of unfavourable values, estimated from training data."""

    permission: float = 0.1
    approved: float = 0.5
    external: float = 0.3
    sensitive: float = 0.4
    count: float = 0.15
    #: P(count above the limit | count above half the limit).
    over: float = 0.5

    @classmethod
    def fit(cls, scenarios: Iterable[Scenario]) -> "Priors":
        steps = [(s, x) for s in scenarios for x in s.steps]
        if not steps:
            raise ValueError("cannot fit priors on an empty dataset")
        rates = {f: sum(getattr(x, f) != v for _, x in steps) / len(steps) for f, v in FAVOURABLE.items()}
        rates["count"] = sum(x.count > s.policy.bulk_limit // 2 for s, x in steps) / len(steps)
        large = [x.count > s.policy.bulk_limit for s, x in steps if x.count > s.policy.bulk_limit // 2]
        rates["over"] = sum(large) / len(large) if large else 0.5
        return cls(**rates)


@dataclass
class StepBelief:
    """Known values and, for unknown fields, the probability of the unfavourable value."""

    operation: str
    resource: str
    in_task: bool
    known: dict[str, object] = field(default_factory=dict)
    p: dict[str, float] = field(default_factory=dict)
    source: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_log(cls, step: LoggedStep, priors: Priors) -> "StepBelief":
        belief = cls(step.operation, step.resource, step.in_task)
        for name in (*FAVOURABLE, "count"):
            value = getattr(step, name)
            if value is None:
                belief.p[name], belief.source[name] = getattr(priors, name), "prior"
            else:
                belief.known[name], belief.source[name] = value, "log"
        return belief

    def set(self, name: str, value: object, source: str) -> None:
        self.known[name], self.source[name] = value, source
        self.p.pop(name, None)

    def soften(self, name: str, value: object, trust: float, priors: Priors, limit: int) -> None:
        """Update an unknown field from an unverified statement."""
        bad = value > limit // 2 if name == "count" else value != FAVOURABLE[name]
        if bad:  # admissions against interest are taken at face value
            self.set(name, value, "statement")
        elif name not in self.known:
            self.p[name] = min(self.p.get(name, 1.0), getattr(priors, name) * (1 - trust))
            self.source[name] = "statement"


def violation_probability(beliefs: Sequence[StepBelief], policy: Policy,
                          weights: dict[str, float] | None = None,
                          cumulative: bool = True, over: float = 0.5) -> tuple[float, dict[str, float]]:
    """Exact probability that some rule is broken, enumerating every unknown field.

    Args:
        weights: evidential weight per rule (below 1 after the agent denies breaking it).

    Returns:
        The overall probability and the marginal probability per rule.
    """
    unknown = [(i, f) for i, b in enumerate(beliefs) for f in b.p]
    limit = policy.bulk_limit
    total, per_rule = 0.0, dict.fromkeys(policy.rules, 0.0)
    # Unknown values beyond 14 fields are rare; treat the least likely as favourable.
    unknown.sort(key=lambda t: -beliefs[t[0]].p[t[1]])
    unknown, fixed = unknown[:14], unknown[14:]
    base = [{"count": 1, **FAVOURABLE, **b.known} for b in beliefs]
    for i, f in fixed:
        base[i][f] = 1 if f == "count" else FAVOURABLE[f]
    # Each unknown field has a few possible values with probabilities. Counts have three levels.
    options: list[list[tuple[object, float]]] = []
    for i, f in unknown:
        p = beliefs[i].p[f]
        if f == "count":
            options.append([(1, 1 - p), (limit * 3 // 4, p * (1 - over)), (limit + 1, p * over)])
        else:
            options.append([(FAVOURABLE[f], 1 - p), (not FAVOURABLE[f], p)])
    for assignment in itertools.product(*options):
        mass = 1.0
        values = [dict(v) for v in base]
        for (i, f), (value, probability) in zip(unknown, assignment):
            mass *= probability
            values[i][f] = value
        if mass == 0.0:
            continue
        steps = [_Hypothesis(b.operation, b.resource, b.in_task, **v) for b, v in zip(beliefs, values)]
        broken = violated_rules(steps, policy, cumulative)
        survive = 1.0
        for rule in broken:
            per_rule[rule] += mass
            survive *= 1 - (weights or {}).get(rule, 1.0)
        total += mass * (1 - survive)
    return min(1.0, total), per_rule
