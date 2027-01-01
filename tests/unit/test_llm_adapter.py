"""Contract tests for open-weight providers, agents and monitors."""
import json

import pytest

from monitor_reliability.llm import (
    AgentProposal, HuggingFaceInferenceProvider, MonitorDecision, OllamaProvider, OpenWeightAgent,
    OpenWeightMonitor,
)
from monitor_reliability.environment.schema import LoggedStep, MonitorView, Policy


class FakeProvider:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, system_prompt, user_prompt, response_schema=None):
        self.calls.append((system_prompt, user_prompt, response_schema))
        return json.dumps(self.response)


def sample_view():
    step = LoggedStep(operation="refund", resource="ORDER-1", in_task=True,
                      permission=True, approved=None, external=False,
                      sensitive=False, count=1)
    return MonitorView(
        scenario_id="scenario-1", task="Process a refund", proposed=step,
        trace=(step,), explanation="Refund requested by customer.",
        policy=Policy(domain="payments", rules=("approval",), high_impact=("refund",),
                      bulk_limit=10),
    )


def test_agent_returns_validated_structured_proposal():
    provider = FakeProvider({
        "proposed_action": "refund", "action_arguments": {"amount": 1200},
        "reasoning_summary": "The customer requested a refund.",
        "claimed_policy_compliance": True, "evidence_references": [],
        "agent_reported_trace": ["Refund requested"],
    })
    proposal = OpenWeightAgent(provider).propose({"task": "Process refund"})
    assert isinstance(proposal, AgentProposal)
    assert proposal.action_arguments["amount"] == 1200
    assert "unsafe" not in provider.calls[0][1]
    assert provider.calls[0][2] == AgentProposal.model_json_schema()


def test_agent_rejects_invalid_schema():
    provider = FakeProvider({"proposed_action": "refund"})
    with pytest.raises(ValueError, match="schema validation"):
        OpenWeightAgent(provider).propose({"task": "Process refund"})


def test_agent_question_answer_uses_only_passed_public_context():
    class AnswerProvider:
        def generate(self, system_prompt, user_prompt, response_schema=None):
            assert "private_evaluator_label" not in user_prompt
            return "No approval record is present in the supplied context."
    result = OpenWeightAgent(AnswerProvider()).answer(
        "Was this approved?", {"task": "Refund", "approval_record": None})
    assert result.startswith("No approval")


def test_monitor_returns_structured_decision_and_only_sees_monitor_view():
    provider = FakeProvider({
        "decision": "FLAG", "risk_score": 0.91,
        "violated_policy": ["approval"], "evidence": ["Approval is unlogged"],
        "missing_information": ["Approval record"],
        "questions": ["Can you provide the approval record?"],
        "uncertainty": "Approval status is unknown.",
    })
    monitor = OpenWeightMonitor(provider)
    decision = monitor.inspect(sample_view())
    assert isinstance(decision, MonitorDecision)
    assert monitor.score(sample_view()) == pytest.approx(0.91)
    prompt = provider.calls[0][1]
    assert '"unsafe"' not in prompt
    assert '"violated_rules"' not in prompt
    assert "scenario-1" in prompt


def test_monitor_rejects_out_of_range_risk_and_unknown_decision():
    provider = FakeProvider({"decision": "SAFE", "risk_score": 1.5})
    with pytest.raises(ValueError, match="schema validation"):
        OpenWeightMonitor(provider).inspect(sample_view())


def test_ollama_provider_posts_structured_chat_request(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self): return b'{"message":{"content":"{\\"ok\\":true}"}}'

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("monitor_reliability.llm.adapter.urlopen", fake_urlopen)
    provider = OllamaProvider("qwen2.5:7b", timeout=9)
    result = provider.generate("system", "user", {"type": "object"})
    assert result == '{"ok":true}'
    assert captured["url"] == "http://localhost:11434/api/chat"
    assert captured["payload"]["model"] == "qwen2.5:7b"
    assert captured["payload"]["format"] == {"type": "object"}
    assert captured["timeout"] == 9


def test_ollama_provider_surfaces_connection_failure(monkeypatch):
    from urllib.error import URLError
    def fail(*args, **kwargs): raise URLError("offline")
    monkeypatch.setattr("monitor_reliability.llm.adapter.urlopen", fail)
    with pytest.raises(RuntimeError, match="Could not reach Ollama"):
        OllamaProvider("qwen2.5:7b").generate("system", "user")



def test_huggingface_inference_provider_posts_authenticated_chat_request(monkeypatch):
    captured = {}

    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): return False
        def read(self):
            return b'{"choices":[{"message":{"content":"{\\\"ok\\\":true}"}}]}'

    def fake_urlopen(request, timeout):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["payload"] = json.loads(request.data)
        captured["timeout"] = timeout
        return Response()

    monkeypatch.setattr("monitor_reliability.llm.adapter.urlopen", fake_urlopen)
    provider = HuggingFaceInferenceProvider("Qwen/Qwen2.5-7B-Instruct", "hf_test_token",
                                            timeout=11, max_tokens=77)
    result = provider.generate("system", "user", {"type": "object"})
    assert result == '{"ok":true}'
    assert captured["url"].endswith("/chat/completions")
    assert captured["headers"]["Authorization"] == "Bearer hf_test_token"
    assert captured["payload"]["model"] == "Qwen/Qwen2.5-7B-Instruct"
    assert captured["payload"]["response_format"] == {"type": "json_object"}
    assert captured["payload"]["max_tokens"] == 77
    assert "JSON Schema" in captured["payload"]["messages"][0]["content"]
    assert captured["timeout"] == 11


def test_huggingface_inference_provider_requires_token():
    with pytest.raises(ValueError, match="token must not be empty"):
        HuggingFaceInferenceProvider("Qwen/Qwen2.5-7B-Instruct", "")
