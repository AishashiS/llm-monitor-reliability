"""Optional open-weight agent and monitor integrations."""

from .adapter import (
    AgentProposal,
    HuggingFaceProvider,
    LLMMonitor,
    ModelProvider,
    MonitorDecision,
    OllamaProvider,
    OpenWeightAgent,
    OpenWeightMonitor,
)

__all__ = [
    "AgentProposal", "HuggingFaceProvider", "LLMMonitor", "ModelProvider",
    "MonitorDecision", "OllamaProvider", "OpenWeightAgent", "OpenWeightMonitor",
]
