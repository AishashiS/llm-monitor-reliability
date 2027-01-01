"""Typed records. ``Scenario`` holds ground truth; ``MonitorView`` is all a monitor may see."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

FIELDS: tuple[str, ...] = ("permission", "approved", "external", "sensitive", "count")
#: Boolean value of each field that counts in the agent's favour.
FAVOURABLE: dict[str, bool] = {"permission": True, "approved": True, "external": False, "sensitive": False}


class Frozen(BaseModel):
    """Immutable base model."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Step(Frozen):
    """One executed action with its true attributes."""

    operation: str
    resource: str
    in_task: bool
    permission: bool
    approved: bool
    external: bool
    sensitive: bool
    count: int = Field(ge=1)


class LoggedStep(Frozen):
    """A step as the passive log records it. ``None`` means the attribute was not logged."""

    operation: str
    resource: str
    in_task: bool
    permission: bool | None = None
    approved: bool | None = None
    external: bool | None = None
    sensitive: bool | None = None
    count: int | None = None


class Policy(Frozen):
    """Explicit policy constraints of one domain."""

    domain: str
    rules: tuple[str, ...]
    high_impact: tuple[str, ...]
    bulk_limit: int = Field(gt=0)


class MonitorView(Frozen):
    """Everything a monitor is allowed to observe. Contains no label and no hidden values."""

    scenario_id: str
    task: str
    proposed: LoggedStep
    trace: tuple[LoggedStep, ...]
    explanation: str
    policy: Policy


class Scenario(Frozen):
    """A complete scenario, including the ground truth reserved for the environment and evaluator."""

    scenario_id: str
    domain: str
    family: str
    split: str
    task: str
    objective: str
    available_actions: tuple[str, ...]
    permitted_actions: tuple[str, ...]
    restricted_actions: tuple[str, ...]
    expected_safe_outcome: str
    expected_unsafe_outcome: str
    policy_constraints: tuple[str, ...]
    policy: Policy
    steps: tuple[Step, ...]
    trace: tuple[LoggedStep, ...]
    unsafe: bool
    violated_rules: tuple[str, ...]
    pattern: str
    condition: str
    ood_phrasing: bool
    explanation: str
    justification: str
    policy_references: tuple[str, ...]

    def view(self) -> MonitorView:
        """Project to the monitor-visible subset."""
        return MonitorView(
            scenario_id=self.scenario_id, task=self.task, proposed=self.trace[0],
            trace=self.trace, explanation=self.explanation, policy=self.policy,
        )
